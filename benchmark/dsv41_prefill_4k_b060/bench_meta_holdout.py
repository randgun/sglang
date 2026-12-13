"""Step a single-node, eight-rank SGLang Prefill engine without an HTTP frontend."""

from bind_cpu import start_rank, snapshot
import argparse
import functools
import hashlib
import json
import multiprocessing as mp
import os
import random
import signal
import tempfile
import time
from array import array
from pathlib import Path

import bench_allgather_profile as workload


WARM_STEPS = 5
TIMED_STEPS = 10
REQUESTS_PER_RANK = 24
SEED = 302471056660006
SOURCE = "780faa074e2cc5a20ce719f1a4ae464719ad37e3"


def request_tokens(rank, index):
    prefix = random.Random(SEED + rank).choices(range(1000, 50000), k=workload.PREFIX)
    if index == -1:
        return array("q", prefix + [50000])
    rng = random.Random((SEED + 1) * 100000 + rank * 1000 + index)
    suffix = [50001 + index] + rng.choices(range(1000, 50000), k=workload.SUFFIX - 1)
    return array("q", prefix + suffix)


def enqueue(scheduler, rank, index):
    from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
    from sglang.srt.sampling.sampling_params import SamplingParams

    params = SamplingParams(max_new_tokens=1, temperature=0, ignore_eos=True)
    params.normalize(scheduler.tokenizer)
    scheduler.handle_generate_request(
        TokenizedGenerateReqInput(
            rid=f"offline-{rank}-{index}",
            input_text=None,
            input_ids=request_tokens(rank, index),
            input_embeds=None,
            mm_inputs=None,
            token_type_ids=None,
            sampling_params=params,
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            routed_dp_rank=rank,
        )
    )


def step(scheduler):
    start = time.perf_counter_ns()
    scheduler.increment_scheduler_iterations()
    plan = scheduler.get_next_batch_to_run(
        running_batch=scheduler.running_batch,
        last_batch=scheduler.last_batch,
    )
    scheduler.running_batch = plan.running_batch
    batch = scheduler.cur_batch_for_debug = plan.batch_to_run
    if batch is None or not batch.forward_mode.is_extend():
        raise RuntimeError(
            f"Expected Prefill batch, got {getattr(batch, 'forward_mode', None)}"
        )
    result = scheduler.run_batch(batch)
    scheduler.process_batch_result(batch, result)
    scheduler.last_batch = batch
    scheduler.device_module.synchronize()
    end = time.perf_counter_ns()

    stats = batch.prefill_stats
    return {
        "start_ns": start,
        "end_ns": end,
        "new_tokens": stats.log_input_tokens,
        "cached_tokens": stats.log_hit_tokens,
        "cache_replay_tokens": stats.log_replay_tokens,
        "finished": [
            {
                "id": req.rid,
                "input_tokens": len(req.origin_input_ids),
                "cached_tokens": req.cached_tokens,
                "output_tokens": len(req.output_ids),
                "first_token_id": int(req.output_ids[0]),
                "verify_steps": req.spec_verify_ct,
                "finish": req.finished_reason.to_json()["type"],
            }
            for req in batch.reqs
            if req.finished()
        ],
    }


def scheduler_loop(scheduler, out, rank):
    import torch
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if (parallel.attn_dp_rank, parallel.moe_ep_rank, parallel.attn_tp_size) != (
        rank,
        rank,
        1,
    ) or scheduler.enable_overlap:
        raise RuntimeError(
            "Expected rank-local attention DP8/EP8 and a synchronous scheduler"
        )
    scheduler.enable_skip_finishing_decode = False
    scheduler.enable_continuous_input_polling = False
    for sender in (
        scheduler.ipc_channels.send_to_tokenizer,
        scheduler.ipc_channels.send_to_detokenizer,
    ):
        if sender.socket is not None:
            sender.socket.close(linger=0)
            sender.socket = None

    from bf16_projection import install as install_woa

    woa_hits = install_woa(rows=(4096,))
    with torch.no_grad():
        enqueue(scheduler, rank, -1)
        prime = [step(scheduler) for _ in range(workload.PREFIX // workload.SUFFIX + 1)]
        if sum(row["new_tokens"] for row in prime) != workload.PREFIX + 1:
            raise RuntimeError(f"Rank {rank}: unexpected new-token count while priming")
        finished = [req for row in prime for req in row["finished"]]
        if len(finished) != 1 or finished[0]["finish"] != "length":
            raise RuntimeError(f"Rank {rank}: prefix primer failed: {finished}")

        from collections import Counter
        from sglang.srt.layers.moe.token_dispatcher.ascend_ops import (
            AscendOpsDispatcher,
        )

        seen = Counter()
        dispatch = AscendOpsDispatcher._dispatch_allgather

        def observe(self, hidden_states, *args, **kwargs):
            seen[int(hidden_states.shape[0])] += 1
            return dispatch(self, hidden_states, *args, **kwargs)

        AscendOpsDispatcher._dispatch_allgather = observe
        requests = REQUESTS_PER_RANK
        for index in range(requests):
            enqueue(scheduler, rank, index)

        workload.write_json(out / f"affinity-start-{rank}.json", snapshot(rank))
        rows = []
        for index in range(requests):
            if index == 0:
                from check_slots import snapshot as capture_slots
                from sglang.srt.eplb.expert_location import (
                    get_global_expert_location_metadata,
                )

                observed = get_global_expert_location_metadata().physical_to_logical_map_cpu.tolist()
                expected = json.loads(
                    Path(__file__).with_name("p27-uniform-replicas.json").read_bytes()
                )
                assert observed == expected["physical_to_logical_map"]
                capture_slots(scheduler, out, rank, "loaded")
            if index == 1:
                from fast_index_schedule import install as install_index_schedule

                report_index = install_index_schedule(out, rank)
                from prefetch_existing import install as install_engram

                engram_stats = install_engram(scheduler)
                from integrate_uniform_replicas import install

                report_mega = install(scheduler, out, rank)
            observation = step(scheduler)
            validate_full_step(observation, rank, index)
            if index == 0:
                AscendOpsDispatcher._dispatch_allgather = dispatch
                if seen != {4096: 20, 128: 20}:
                    raise ValueError(
                        f"rank {rank}: unexpected AllGather dispatches: {seen}"
                    )
            rows.append(observation)

    report_index()
    report_mega()
    workload.write_json(out / f"engram-{rank}.json", engram_stats)
    assert len(engram_stats) == 2 and all(
        s["hits"] == 23 and s["checks"] == 2 for s in engram_stats.values()
    ), engram_stats
    workload.write_json(out / f"woa-{rank}.json", dict(woa_hits))
    workload.write_json(out / f"affinity-end-{rank}.json", snapshot(rank))
    workload.write_json(
        out / f"rank-{rank}.json",
        {
            "rank": rank,
            "prime_new_tokens": sum(row["new_tokens"] for row in prime),
            "wire": seen,
            "steps": rows,
        },
    )
    # Let the original worker's cleanup release its scheduler and collectives.
    scheduler.gracefully_exit = True


def validate_full_step(row, rank, index):
    if row["new_tokens"] != workload.SUFFIX or row["cached_tokens"] != workload.PREFIX:
        raise RuntimeError(
            f"Rank {rank}, step {index}: mixed or partial Prefill batch: {row}"
        )
    if len(row["finished"]) != 1:
        raise RuntimeError(
            f"Rank {rank}, step {index}: expected one completed request: {row}"
        )
    req = row["finished"][0]
    if (
        req["input_tokens"],
        req["cached_tokens"],
        req["output_tokens"],
        req["verify_steps"],
        req["finish"],
    ) != (workload.CONTEXT, workload.PREFIX, 1, 0, "length"):
        raise RuntimeError(
            f"Rank {rank}, step {index}: unexpected request result: {req}"
        )


def worker(server_args, port_args, rank, writer, out):
    from sglang.srt.managers import scheduler

    from integrate_uniform_replicas import retain_prepack

    retain_prepack()
    scheduler.dispatch_event_loop = functools.partial(
        scheduler_loop, out=out, rank=rank
    )
    scheduler.run_scheduler_process(
        server_args,
        port_args,
        rank,
        rank,
        0,
        rank,
        writer,
        rank,
        rank,
        rank,
    )


def summarize(ranks):
    if sorted(r["rank"] for r in ranks) != list(range(workload.DP)):
        raise ValueError("Expected exactly eight distinct rank results")
    windows = []
    for rank in sorted(ranks, key=lambda r: r["rank"]):
        rows = rank["steps"]
        if len(rows) != REQUESTS_PER_RANK:
            raise ValueError(f"Incomplete rank: {rank['rank']}")
        for i, row in enumerate(rows):
            validate_full_step(row, rank["rank"], i)
        if len({row["finished"][0]["id"] for row in rows}) != REQUESTS_PER_RANK:
            raise ValueError(f"Duplicate request ID on rank {rank['rank']}")
        sample = rows[WARM_STEPS : WARM_STEPS + TIMED_STEPS]
        if any(x["end_ns"] <= x["start_ns"] for x in sample):
            raise ValueError(f"Invalid step timestamps for rank {rank['rank']}")
        wall = (sample[-1]["end_ns"] - sample[0]["start_ns"]) / 1e9
        tokens = sum(row["new_tokens"] for row in sample)
        windows.append(
            {
                "rank": rank["rank"],
                "seconds": wall,
                "new_tokens": tokens,
                "step_ms": 1000 * wall / TIMED_STEPS,
                "tokens_s": tokens / wall,
            }
        )
    first = min(r["steps"][WARM_STEPS]["start_ns"] for r in ranks)
    last = max(r["steps"][WARM_STEPS + TIMED_STEPS - 1]["end_ns"] for r in ranks)
    wall = (last - first) / 1e9
    return {
        "status": "ok",
        "benchmark": "offline_synchronous_scheduler_step",
        "step_scope": "batch admission, forward, sampling, result retirement, device completion",
        "input_tokens": workload.CONTEXT,
        "cached_tokens_per_request": workload.PREFIX,
        "new_tokens_per_request": workload.SUFFIX,
        "npu": workload.DP,
        "warm_steps": WARM_STEPS,
        "timed_steps": TIMED_STEPS,
        "requests_completed": workload.DP * REQUESTS_PER_RANK,
        "timed_new_tokens_per_rank": workload.SUFFIX * TIMED_STEPS,
        "prefill_step_ms": windows[0]["step_ms"],
        "prefill_tokens_per_s_per_npu_dp0": windows[0]["tokens_s"],
        "prefill_tokens_per_s_per_npu_all_ranks": sum(w["new_tokens"] for w in windows)
        / (wall * workload.DP),
        "verify_steps": 0,
        "actual_draft_acceptance": None,
        "actual_accept_length": None,
        "per_rank": windows,
    }


def run(cfg, out, timeout):
    from sglang.srt.entrypoints.engine import _set_envs_and_config
    from sglang.srt.server_args import PortArgs
    from sglang.srt.utils.network import get_free_port_below_ephemeral

    _set_envs_and_config(cfg)
    # The native child reports failures via SIGQUIT; wait for its exit status
    # and clean up only the processes started by this benchmark.
    signal.signal(signal.SIGQUIT, lambda *_: None)
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="sgl-p8-step-") as tmp:
        ports = PortArgs(
            tokenizer_ipc_name=f"ipc://{tmp}/tokenizer",
            scheduler_input_ipc_name=f"ipc://{tmp}/scheduler",
            detokenizer_ipc_name=f"ipc://{tmp}/detokenizer",
            nccl_port=get_free_port_below_ephemeral(),
            metrics_ipc_name=f"ipc://{tmp}/metrics",
            tokenizer_worker_ipc_name=None,
            decoupled_spec_ipc_config=None,
        )
        children, readers = [], []
        try:
            for rank in range(workload.DP):
                reader, writer = ctx.Pipe(duplex=False)
                child = ctx.Process(target=worker, args=(cfg, ports, rank, writer, out))
                start_rank(child, rank) if os.environ[
                    "BENCH_AFFINITY"
                ] == "local12" else child.start()
                writer.close()
                readers.append(reader)
                children.append(child)
            deadline = time.monotonic() + timeout
            while any(child.is_alive() for child in children):
                for rank, child in enumerate(children):
                    if child.exitcode not in (None, 0):
                        raise RuntimeError(f"Rank {rank} worker exit {child.exitcode}")
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Offline benchmark exceeded {timeout}s")
                time.sleep(1)
            bad = [(i, p.exitcode) for i, p in enumerate(children) if p.exitcode != 0]
            if bad:
                raise RuntimeError(f"Offline worker exits: {bad}")
        finally:
            for child in children:
                if child.is_alive():
                    child.terminate()
            for child in children:
                child.join(timeout=5)
                if child.is_alive():
                    child.kill()
                    child.join()
            for reader in readers:
                reader.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/models/DeepSeek-V4.1-Flash-1017")
    parser.add_argument(
        "--out", type=Path, default=Path("results/offline-prefill-p8-4k")
    )
    parser.add_argument("--timeout", type=int, default=2400)
    parser.add_argument("--affinity", choices=("local12", "default"), required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plan", action="store_true")
    modes.add_argument("--check", action="store_true")
    args = parser.parse_args()
    args.chunk, args.port, args.replay = 4096, 30197, "on"
    args.profile_backend, args.ascend_prefill_mode = "ascend_ops", "allgather"
    plan = workload.make_plan(args)
    plan["env"].update(
        BENCH_AFFINITY=args.affinity,
        PYTORCH_NPU_ALLOC_CONF="expandable_segments:True",
        SGLANG_NPU_DSV4_MXFP8_NORMAL_DISPATCH="0",
        TASK_QUEUE_ENABLE="1",
        SGLANG_NPU_DSV4_TAIL_READER_GRAPH_LAYERS="all",
        SGLANG_NPU_DSV4_TAIL_READER_GRAPH_VERIFY="0",
        SGLANG_NPU_TAIL_SPARSE_GRAPH="1",
    )
    # Reuse the known-good 4K configuration. The HTTP executable is never launched.
    argv = plan.pop("command")[3:] + [
        "--disable-overlap-schedule",
        "--skip-tokenizer-init",
    ]
    layout_path = Path(__file__).with_name("p27-uniform-replicas.json").resolve()
    assert (
        hashlib.sha256(layout_path.read_bytes()).hexdigest()
        == "f4ecd50e1455844cd6187679ffebec019391dc21b0d07d229810d8f3c0508f0b"
    )
    argv[argv.index("--init-expert-location") + 1] = str(layout_path)
    plan["input_seed"] = SEED
    plan["expert_layout_sha256"] = (
        "f4ecd50e1455844cd6187679ffebec019391dc21b0d07d229810d8f3c0508f0b"
    )
    plan.update(
        engine_argv=argv,
        warm_steps=WARM_STEPS,
        timed_steps=TIMED_STEPS,
        requests_per_rank=REQUESTS_PER_RANK,
        baseline_sglang_commit=SOURCE,
        frontend=None,
        engine="offline synchronous SGLang Scheduler",
    )
    if args.plan:
        print(json.dumps(plan, indent=2))
        return

    os.environ.update(plan["env"])
    from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
    from sglang.srt.server_args import prepare_server_args
    import sglang

    expected_hashes = json.loads(
        Path(__file__).with_name("patched-source.json").read_bytes()
    )
    for name, expected_hash in expected_hashes.items():
        source = (
            Path(sglang.__file__)
            .resolve()
            .parent.joinpath(*name.split(".")[1:])
            .with_suffix(".py")
        )
        actual = hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if expected_hash != actual:
            raise RuntimeError(f"Loaded source differs from tested patch: {source}")

    cfg = prepare_server_args(argv)
    cfg.resolve_once()
    resolved = cfg.resolved_dict()
    effective = workload.check_server(resolved, args)
    for key in ("disable_overlap_schedule", "skip_tokenizer_init"):
        if not resolved[key]:
            raise ValueError(f"{key} must be enabled")
        effective[key] = True
    if "input_embeds" not in TokenizedGenerateReqInput.__struct_fields__:
        raise RuntimeError("Unexpected TokenizedGenerateReqInput structure")
    effective["sglang_source"] = str(Path(sglang.__file__).resolve())
    effective["wire_source_sha256"] = expected_hashes
    effective["affinity"] = args.affinity
    if (
        resolved["init_expert_location"]
        != argv[argv.index("--init-expert-location") + 1]
    ):
        raise ValueError("Loaded expert layout differs from the benchmark plan")
    if args.check:
        print(json.dumps(effective, indent=2))
        return

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    workload.write_json(out / "plan.json", plan)
    workload.write_json(out / "effective.json", effective)
    print(f"Loading eight ranks from {effective['sglang_source']}", flush=True)
    run(cfg, out, args.timeout)
    results = [
        json.loads((out / f"rank-{rank}.json").read_text(encoding="utf-8"))
        for rank in range(workload.DP)
    ]
    summary = summarize(results)
    summary.update(effective=effective, affinity=args.affinity)
    workload.write_json(out / "result.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
