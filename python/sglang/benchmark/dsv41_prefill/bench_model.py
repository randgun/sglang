"""Measure multiple pure-prefill workloads through one native SGLang startup."""

import argparse
from array import array
from collections import Counter
import functools
import json
import os
from pathlib import Path
import random
import statistics
from time import perf_counter_ns

from offline_runtime import ASCEND_DEFAULTS, measured_step, run, write


def load_suite(path):
    suite = json.loads(path.read_bytes())
    cases = suite["cases"]
    if suite["warm"] < 1 or suite["measure"] < 1 or not cases:
        raise ValueError("Cases, warm bursts, and measured bursts are required")
    names = [case["name"] for case in cases]
    low, high = suite["token_range"]
    if len(set(names)) != len(names) or not 0 <= low < high:
        raise ValueError(
            "Case names must be unique and the token range must be nonempty"
        )
    for case in cases:
        if (
            case["chunk"] <= 0
            or not case["burst"]
            or any(prefix < 0 or suffix <= 0 for prefix, suffix in case["burst"])
        ):
            raise ValueError(f"Invalid request geometry for {case['name']}")
    return suite


def run_loop(scheduler, out, rank):
    import torch
    import torch.distributed as dist
    from sglang.srt.environ import envs
    from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.sampling.sampling_params import SamplingParams

    plan = json.loads((Path(out) / "plan.json").read_bytes())
    suite = plan["suite"]
    parallel = get_parallel()
    if parallel.attn_tp_size != 1 or parallel.attn_dp_rank != rank:
        raise RuntimeError(
            "The offline harness runs one attention-DP worker per device"
        )
    if (
        envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS.get()
        or envs.SGLANG_SIMULATE_UNIFORM_EXPERTS.get()
    ):
        raise RuntimeError("Real model routing is required")
    if (
        scheduler.enable_overlap
        or scheduler.is_mixed_chunk
        or scheduler.dynamic_chunk_sizer is not None
    ):
        raise RuntimeError(
            "The measurement requires synchronous pure prefill with the configured budget"
        )
    scheduler.enable_skip_finishing_decode = False
    scheduler.enable_continuous_input_polling = False
    cpu_group = parallel.tp_group.cpu_group
    for sender in (
        scheduler.ipc_channels.send_to_tokenizer,
        scheduler.ipc_channels.send_to_detokenizer,
    ):
        if sender.socket is not None:
            sender.socket.close(linger=0)
            sender.socket = None

    vocab = scheduler.tp_worker.model_runner.model_config.vocab_size
    low, high = suite["token_range"]
    warm, measure = suite["warm"], suite["measure"]
    needed_markers = 1 + (warm + measure) * sum(
        len(case["burst"]) for case in suite["cases"]
    )
    profile_bursts = plan.get("profile_bursts", 0)
    needed_markers += profile_bursts * sum(
        len(case["burst"]) for case in suite["cases"]
    ) + len(suite["cases"])
    if high + needed_markers > vocab:
        raise ValueError("The token range leaves too few distinct request markers")

    rng = random.Random(f"{suite['seed']}:{rank}")

    def enqueue(rid, ids):
        params = SamplingParams(max_new_tokens=1, temperature=0, ignore_eos=True)
        params.normalize(scheduler.tokenizer)
        scheduler.handle_generate_request(
            TokenizedGenerateReqInput(
                rid=rid,
                input_text=None,
                input_ids=ids,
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

    def burst(items):
        progress = {rid: 0 for rid, _, _ in items}
        pending = {rid for rid, _, _ in items}
        prefixes_expected = {rid: prefix for rid, prefix, _ in items}
        suffixes = {rid: len(ids) - prefix for rid, prefix, ids in items}
        for rid, _, ids in items:
            enqueue(rid, ids)
        observations = []
        while pending:
            if len(observations) >= sum(suffixes.values()):
                raise RuntimeError("Scheduler did not complete the burst")
            step = measured_step(scheduler)
            if (
                not step["scheduled"]
                or step["new"] <= 0
                or step["new"] != sum(r["new"] for r in step["scheduled"])
            ):
                raise RuntimeError(f"Unaccounted prefill tokens on rank {rank}: {step}")
            for row in step["scheduled"]:
                rid = row["rid"]
                if (
                    rid not in pending
                    or row["prefix"] != prefixes_expected[rid] + progress[rid]
                ):
                    raise RuntimeError(
                        f"Unexpected live cache prefix on rank {rank}: {row}"
                    )
                progress[rid] += row["new"]
            for row in step["finished"]:
                rid = row["rid"]
                actual = (
                    progress[rid],
                    row["reported_cached"],
                    row["tokens"],
                    row["verify"],
                    row["reason"],
                )
                expected = (suffixes[rid], prefixes_expected[rid], 1, 0, "length")
                if actual != expected:
                    raise RuntimeError(
                        f"Unexpected completed request {rid}: {actual} != {expected}"
                    )
                pending.remove(rid)
            observations.append(step)
        return observations

    report = {}
    with torch.no_grad():
        marker = high + 1
        extra_counts = Counter()
        if "P8_ROW_TILE_ROWS" in os.environ:
            from bounded_prefill_workspaces import install as bound_workspace

            extra_counts = bound_workspace(
                int(os.environ["P8_ROW_TILE_ROWS"]), plan["index_directory"]
            )
        initial_prime = int(os.environ.get("P8_PRIME_CHUNK", "0"))
        prefixes = {}
        for case_index, case in enumerate(suite["cases"]):
            scheduler.chunked_prefill_size = case["chunk"]
            prefixes = {}
            missing = sorted({prefix for prefix, _ in case["burst"]} - prefixes.keys())
            for n in missing:
                prefixes[n] = array("q", rng.choices(range(low, high), k=n))
            if rank == 0:
                print(f"CASE_PRIME {case['name']} chunk={case['chunk']}", flush=True)
            for n in missing:
                ids = prefixes[n]
                if n:
                    if initial_prime:
                        scheduler.chunked_prefill_size = min(
                            initial_prime, case["chunk"]
                        )
                    burst([(f"prime-{case_index}-{n}", 0, ids + array("q", [high]))])
                    scheduler.chunked_prefill_size = case["chunk"]
            groups = []
            for group_index in range(warm + measure):
                items = []
                for request_index, (prefix, suffix) in enumerate(case["burst"]):
                    rid = f"{case['name']}-{rank}-{group_index}-{request_index}"
                    ids = prefixes[prefix] + array("q", [marker])
                    ids.extend(rng.choices(range(low, high), k=suffix - 1))
                    items.append((rid, prefix, ids))
                    marker += 1
                groups.append(items)
            if rank == 0:
                print(f"CASE_BEGIN {case['name']} chunk={case['chunk']}", flush=True)
            for items in groups[:warm]:
                burst(items)
            dist.barrier(group=cpu_group)
            start = perf_counter_ns()
            records = [burst(items) for items in groups[warm:]]
            end = perf_counter_ns()
            report[case["name"]] = dict(start_ns=start, end_ns=end, records=records)
            dist.barrier(group=cpu_group)
            write(Path(out) / f"rank-{rank}.json", dict(rank=rank, cases=report))
            if profile_bursts:
                from torch_npu import profiler as nprof

                trace_dir = Path(out) / "mindstudio" / f"rank-{rank}"
                with nprof.profile(
                    activities=[nprof.ProfilerActivity.CPU, nprof.ProfilerActivity.NPU],
                    record_shapes=False,
                    with_stack=False,
                    profile_memory=False,
                    experimental_config=nprof._ExperimentalConfig(
                        profiler_level=nprof.ProfilerLevel.Level1
                    ),
                    on_trace_ready=nprof.tensorboard_trace_handler(str(trace_dir)),
                ):
                    for profile_idx in range(profile_bursts):
                        inputs = []
                        for request_idx, (prefix, suffix) in enumerate(case["burst"]):
                            rid = f"profile-{case_index}-{profile_idx}-{rank}-{request_idx}"
                            ids = prefixes[prefix] + array("q", [marker])
                            ids.extend(rng.choices(range(low, high), k=suffix - 1))
                            inputs.append((rid, prefix, ids))
                            marker += 1
                        with torch.profiler.record_function(
                            f"prefill_burst_{profile_idx}"
                        ):
                            burst(inputs)
                dist.barrier(group=cpu_group)
    scheduler.gracefully_exit = True


def worker(cfg, ports, rank, writer, out):
    from sglang.srt.managers import scheduler

    scheduler.dispatch_event_loop = functools.partial(run_loop, out=out, rank=rank)
    scheduler.run_scheduler_process(
        cfg, ports, rank, rank, 0, rank, writer, rank, rank, rank
    )


def summarize(records, suite):
    summary = {}
    for case in suite["cases"]:
        name = case["name"]
        ranks = [r["cases"][name] for r in records]
        earliest = min(r["start_ns"] for r in ranks)
        latest = max(r["end_ns"] for r in ranks)
        steps = [step for r in ranks for burst in r["records"] for step in burst]
        total = sum(step["new"] for step in steps)
        finished = [request for step in steps for request in step["finished"]]
        expected = (
            sum(suffix for _, suffix in case["burst"]) * suite["measure"] * len(ranks)
        )
        if total != expected or len(finished) != len(case["burst"]) * suite[
            "measure"
        ] * len(ranks):
            raise RuntimeError(f"Incomplete formal window for {name}")
        per_rank_steps = [sum(map(len, rank["records"])) for rank in ranks]
        if len(set(per_rank_steps)) != 1 or any(
            step["new"] != case["chunk"] for step in steps
        ):
            raise RuntimeError(
                f"Formal window did not sustain {case['chunk']} new tokens per rank and step"
            )
        geometries = Counter(
            f"{len(step['scheduled'])} req / {step['new']} new" for step in steps
        )
        latencies = []
        for r in ranks:
            for group in r["records"]:
                starts = {}
                for step in group:
                    for request in step["scheduled"]:
                        starts.setdefault(request["rid"], step["start_ns"])
                    for request in step["finished"]:
                        latencies.append(
                            (step["end_ns"] - starts.pop(request["rid"])) / 1e6
                        )
        summary[name] = dict(
            chunk=case["chunk"],
            new_tokens=total,
            finished=len(finished),
            measured_steps=per_rank_steps[0],
            mean_common_step_ms=(latest - earliest) / 1e6 / per_rank_steps[0],
            input_tps_per_card=total * 1e9 / (latest - earliest) / len(ranks),
            first_token_p50_ms=statistics.median(latencies),
            geometries=dict(geometries),
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--affinity", choices=("default", "local12"), default="default")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--profile-bursts", type=int, choices=range(0, 6), default=0)
    parser.add_argument("engine", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    suite = load_suite(args.suite)
    argv = args.engine[1:] if args.engine[:1] == ["--"] else args.engine
    if not any(
        arg == "--random-seed" or arg.startswith("--random-seed=") for arg in argv
    ):
        engine_seed = int(os.environ.get("P8_ENGINE_SEED", suite["seed"]))
        argv = [*argv, "--random-seed", str(engine_seed)]

    for key, value in ASCEND_DEFAULTS.items():
        os.environ.setdefault(key, value)
    os.environ.update(
        SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS="0",
        SGLANG_SIMULATE_UNIFORM_EXPERTS="0",
        SGLANG_NPU_DSV4_TAIL_READER_GRAPH_LAYERS="",
        SGLANG_NPU_TAIL_SPARSE_GRAPH="0",
        BENCH_AFFINITY=args.affinity,
        TASK_QUEUE_ENABLE="1",
        PYTORCH_NPU_ALLOC_CONF=os.environ.get(
            "P8_ALLOC_CONF", "expandable_segments:True"
        ),
    )
    from sglang.srt.server_args import prepare_server_args

    cfg = prepare_server_args(argv)
    cfg.resolve_once()
    effective = cfg.resolved_dict()
    if (
        not effective["disable_overlap_schedule"]
        or effective["speculative_algorithm"]
        or effective["attn_dp_size"] != effective["tp_size"]
    ):
        parser.error(
            "Use synchronous prefill with one attention-DP worker per device and no speculation"
        )
    page_size = effective["page_size"]
    for case in suite["cases"]:
        if case["chunk"] < page_size or any(
            prefix % page_size for prefix, _ in case["burst"]
        ):
            parser.error(
                f"Case {case['name']} needs a page-aligned cached prefix and at least one page per step"
            )
        if case["chunk"] > effective["max_prefill_tokens"]:
            parser.error(
                f"Case {case['name']} exceeds the configured maximum prefill budget"
            )
    plan = dict(
        suite=suite,
        engine_argv=argv,
        allocator_config=os.environ["PYTORCH_NPU_ALLOC_CONF"],
        profile_bursts=args.profile_bursts,
    )
    if args.check:
        print(
            json.dumps(
                dict(
                    plan=plan,
                    dp=effective["attn_dp_size"],
                    runtime_chunk=effective["chunked_prefill_size"],
                    page_size=page_size,
                    route="model",
                )
            )
        )
        return
    out = args.out.resolve()
    out.mkdir(parents=True)
    write(out / "plan.json", plan)
    write(out / "effective.json", effective)
    world_size = effective["attn_dp_size"]
    run(cfg, out, 2400, world_size=world_size, worker=worker)
    records = [
        json.loads((out / f"rank-{rank}.json").read_bytes())
        for rank in range(world_size)
    ]
    result = summarize(records, suite)
    write(out / "result.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
