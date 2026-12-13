"""Offline DeepSeek-V4.1 decode benchmark. Run with SGLang's Engine environment."""

import argparse
import asyncio
import json
import os
import random
import time
from pathlib import Path


def measured_scheduler(*args, **kwargs):
    """Install the observer inside benchmark worker processes only."""
    from sglang.srt.managers.scheduler import Scheduler, run_scheduler_process
    from sglang.srt.runtime_context import get_parallel

    folder = Path(os.environ["DSV41_DECODE_RUN_DIR"])
    target = int(os.environ["DSV41_DECODE_BATCH"])
    original = Scheduler._on_step_processed
    samples = []
    finished_ids = set()
    batch_histogram = {}
    profile_steps = int(os.environ["DSV41_BENCH_PROFILE_STEPS"])
    profile_rank = int(os.environ["DSV41_BENCH_PROFILE_RANK"])
    skip = int(os.environ["DSV41_BENCH_PROFILE_SKIP"])
    launches = 0
    captured = 0
    profiler = None
    host_timing = None
    run_batch = Scheduler.run_batch

    def profile_batch(self, batch, *args, **kwargs):
        nonlocal launches, captured, profiler
        if captured == profile_steps or get_parallel().attn_dp_rank != profile_rank:
            return run_batch(self, batch, *args, **kwargs)
        full = (batch.forward_mode.is_decode() and len(batch.reqs) == target
                and all(req.rid.startswith("bench-") for req in batch.reqs))
        if not full and profiler is None:
            launches = 0
            return run_batch(self, batch, *args, **kwargs)
        if not full:
            profiler.stop()
            raise RuntimeError(f"Decode profile lost full batch after {captured}/{profile_steps} steps")
        launches += 1
        if launches <= skip:
            return run_batch(self, batch, *args, **kwargs)
        import torch_npu
        if profiler is None:
            output = folder / "profile" / f"dp{profile_rank}"
            output.mkdir(parents=True, exist_ok=True)
            torch_npu.npu.synchronize()
            p = torch_npu.profiler
            profiler = p.profile(
                activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
                on_trace_ready=p.tensorboard_trace_handler(str(output)),
                experimental_config=p._ExperimentalConfig(profiler_level=p.ProfilerLevel.Level1),
            )
            profiler.start()
        if host_timing is None:
            result = run_batch(self, batch, *args, **kwargs)
        else:
            from torch.profiler import record_function

            with record_function(f"steady_decode/profile_step_{captured + 1}"):
                result = run_batch(self, batch, *args, **kwargs)
            host_timing.profile_steps[batch.forward_iter] = captured + 1
        captured += 1
        if captured == profile_steps:
            torch_npu.npu.synchronize()
            profiler.stop()
            (folder / f"profile-dp{profile_rank}.done").write_text(str(captured))
        return result

    def observe(self, batch, result):
        original(self, batch, result)
        if not batch.forward_mode.is_decode() or not batch.reqs:
            return
        rank = get_parallel().attn_dp_rank
        # All timed requests have this prefix; the one-token cache seeds do not.
        if not batch.reqs[0].rid.startswith("bench-"):
            return
        size = len(batch.reqs)
        batch_histogram[size] = batch_histogram.get(size, 0) + 1
        finishing = [req.rid for req in batch.reqs if req.finished()]
        if finishing:
            finished_ids.update(finishing)
        elif size == target:
            now = time.perf_counter()
            lengths = [len(req.origin_input_ids) + len(req.output_ids) for req in batch.reqs]
            samples.append((batch.forward_iter, now, min(lengths), max(lengths)))
        if finishing and len(finished_ids) >= target:
            path = folder / f"rank-{rank}.json"
            if host_timing is not None and not path.exists():
                host_timing.write(folder, rank)
            pending = path.with_suffix(".partial")
            pending.write_text(json.dumps(samples))
            pending.replace(path)
            print(f"steady-decode DP{rank}: target_bs={target}, decode_bs_counts={batch_histogram}, eligible={len(samples)}", flush=True)

    Scheduler._on_step_processed = observe
    if os.environ.get("DSV41_BENCH_HOST_TIMING") == "1":
        from sglang.benchmark.steady_decode_host_timing import HostTiming

        event_loop = Scheduler.run_event_loop

        def timed_event_loop(self):
            nonlocal host_timing, run_batch
            # Backend imports and hooks belong after rank/device init and graph capture.
            host_timing = HostTiming(Scheduler, target, self.tree_cache)
            run_batch = Scheduler.run_batch
            if profile_steps:
                Scheduler.run_batch = profile_batch
            return event_loop(self)

        Scheduler.run_event_loop = timed_event_loop
    elif profile_steps:
        Scheduler.run_batch = profile_batch
    run_scheduler_process(*args, **kwargs)


def summarize(traces, warmup, steps, batch, nextn, acceptance):
    # Rank-local clocks need no cross-host synchronization. Intersect scheduler
    # iteration numbers so a partial DP batch on any node invalidates that step.
    ranks = [{row[0]: row[1:] for row in trace} for trace in traces]
    common = sorted(set.intersection(*(set(rank) for rank in ranks)))
    required = warmup + steps + 1
    consecutive = 0
    longest = 0
    for index, iteration in enumerate(common):
        consecutive = consecutive + 1 if index and iteration == common[index - 1] + 1 else 1
        longest = max(longest, consecutive)
        if consecutive >= required:
            start = iteration - steps
            break
    else:
        raise ValueError(
            f"No common steady window: need {required} consecutive full-batch timestamps "
            f"across all ranks, found {len(common)} shared, longest streak {longest}. "
            f"Eligible timestamps per rank: {[len(r) for r in ranks]}"
        )
    seconds = [r[iteration][0] - r[start][0] for r in ranks]
    if min(seconds) <= 0:
        raise ValueError("Non-increasing completion timestamps")
    sps = steps / seconds[0]  # DeepInfer reports DP rank 0 normalized by CP (here CP=1).
    tau = 1 + nextn * acceptance
    return dict(
        first_iter=start, last_iter=iteration, decode_window_steps=steps,
        window_seconds_per_rank=seconds, decode_avg_sps=sps,
        start_context_range=[min(r[start][1] for r in ranks), max(r[start][2] for r in ranks)],
        decode_tokens_per_s_per_device=sps * batch * (1 + nextn),
        plot_tokens_per_s_per_device=sps * batch * tau,
        plot_tokens_per_s_per_user=sps * tau,
    )


async def workload(engine, args, dp, nextn, vocabulary):
    prefix_len = args.input_len - args.suffix_len
    limit = (
        args.warmup_steps + args.measure_steps + args.bench_profile_steps
        + args.bench_extra_decode_steps
    ) * (1 + nextn)
    sampling = dict(temperature=0, top_k=1, ignore_eos=True)
    if args.bench_sampling == "deepinfer":
        sampling.update(temperature=0.3, top_k=1024, top_p=0.95)

    async def seed_rank(rank):
        rng = random.Random(args.bench_seed + rank)
        prefix = rng.choices(vocabulary, k=prefix_len)
        if prefix:
            seed_output = await engine.async_generate(
                input_ids=prefix, routed_dp_rank=rank,
                sampling_params={**sampling, "max_new_tokens": 1},
            )
            if seed_output["meta_info"]["finish_reason"]["type"] != "length":
                raise RuntimeError(f"Prefix seed failed on DP rank {rank}")
        return rng, prefix

    async def run_rank(rank, rng, prefix):
        requests = [prefix + rng.choices(vocabulary, k=args.suffix_len)
                    for _ in range(args.decode_batch_size_per_dp)]
        outputs = await engine.async_generate(
            input_ids=requests, routed_dp_rank=rank,
            rid=[f"bench-{rank}-{i}" for i in range(len(requests))],
            sampling_params={**sampling, "max_new_tokens": limit},
            return_logprob=args.bench_return_logprob,
            top_logprobs_num=args.bench_top_logprobs_num if args.bench_return_logprob else 0,
        )
        for out in outputs if isinstance(outputs, list) else [outputs]:
            meta = out["meta_info"]
            if meta["finish_reason"]["type"] != "length" or meta.get("num_retractions", 0):
                raise RuntimeError(f"Invalid benchmark completion: {meta['finish_reason']}, "
                                   f"retractions={meta.get('num_retractions')}")

    seeds = await asyncio.gather(*(seed_rank(rank) for rank in range(dp)))
    await asyncio.gather(*(run_rank(rank, *seed) for rank, seed in enumerate(seeds)))


class _PeerNodeFailed(RuntimeError):
    """A different benchmark node published the original failure."""


def _check_node_failures(folder: Path) -> None:
    if failure := next(folder.glob("launch-node-*.failed"), None):
        node_rank = failure.stem.removeprefix("launch-node-")
        error = failure.read_text(encoding="utf-8").strip()
        raise _PeerNodeFailed(f"Decode benchmark node {node_rank} failed: {error}")


async def _run_workload(work, folder: Path) -> None:
    task = asyncio.create_task(work)
    try:
        while not task.done():
            _check_node_failures(folder)
            await asyncio.wait((task,), timeout=1)
        await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def _run_node(folder: Path, node_rank: int, start_engine, run_driver) -> None:
    engine = None
    try:
        _check_node_failures(folder)
        engine = start_engine()
        if node_rank == 0:
            run_driver(engine)
            _check_node_failures(folder)
            (folder / "finished").touch()
        else:
            while True:
                _check_node_failures(folder)
                if (folder / "finished").exists():
                    return
                time.sleep(1)
    except _PeerNodeFailed:
        # Keep the first node's error as the diagnosis on its peers.
        raise
    except BaseException as error:
        failed = folder / f"launch-node-{node_rank}.failed"
        pending = failed.with_suffix(".failed.tmp")
        try:
            pending.write_text(f"{type(error).__name__}: {error}\n", encoding="utf-8")
            pending.replace(failed)
        except OSError as report_error:
            error.add_note(f"Could not report node failure to peers: {report_error}")
        raise
    finally:
        if engine is not None:
            engine.shutdown()


def main(argv=None):
    from sglang.benchmark.utils import get_tokenizer
    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.server_args import ServerArgs

    parser = argparse.ArgumentParser(description=__doc__)
    ServerArgs.add_cli_args(parser)
    parser.add_argument("--decode-batch-size-per-dp", type=int, required=True)
    parser.add_argument("--input-len", type=int, default=131072)
    parser.add_argument("--suffix-len", type=int, default=4096)
    parser.add_argument("--warmup-steps", type=int, default=110)
    parser.add_argument("--measure-steps", type=int, default=60)
    parser.add_argument("--bench-profile-steps", type=int, default=0)
    parser.add_argument("--bench-profile-dp-rank", type=int, default=0)
    parser.add_argument(
        "--bench-host-timing", action="store_true",
        help="Write per-DP host timestamps for full decode batches to host-timing-dp<RANK>.csv.",
    )
    parser.add_argument(
        "--bench-extra-decode-steps", type=int, default=8,
        help="Extend the per-request output budget by this many full-acceptance steps "
             "to allow DP ranks to reach full batch at different times (default: 8).",
    )
    parser.add_argument("--assumed-acceptance", type=float, default=0.75)
    parser.add_argument(
        "--bench-sampling", choices=("greedy", "deepinfer"), default="greedy",
        help="Use greedy target sampling (default) or DeepInfer's temperature=0.3, top_k=1024, top_p=0.95.",
    )
    parser.add_argument("--bench-seed", type=int, default=42)
    parser.add_argument(
        "--bench-return-logprob", action="store_true",
        help="Request token logprobs for the measured workload (default: off).",
    )
    parser.add_argument(
        "--bench-top-logprobs-num", type=int, default=5,
        help="Top logprobs per token with --bench-return-logprob; 0 requests only the selected token.",
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="Fresh shared directory per launch")
    args = parser.parse_args(argv)
    if not (0 < args.suffix_len <= args.input_len and args.measure_steps > 0
            and args.warmup_steps >= 0 and args.bench_extra_decode_steps >= 0
            and args.decode_batch_size_per_dp > 0
            and 0 <= args.assumed_acceptance <= 1
            and args.bench_top_logprobs_num >= 0):
        parser.error("Invalid workload or measurement window")
    server = ServerArgs.from_cli_args(args)
    server.resolve_once()
    from sglang.srt.server_args import resolving_view
    cfg = resolving_view(server)
    dp = cfg.attn_dp_size
    if args.bench_profile_steps < 0 or not 0 <= args.bench_profile_dp_rank < dp:
        parser.error("Invalid benchmark profile step count or DP rank")
    if cfg.tp_size != dp or cfg.pp_size != 1 or cfg.attn_cp_size != 1:
        parser.error("Use attention DP=TP, CP=1 and PP=1 for the DeepInfer decode comparison")
    if cfg.speculative_algorithm not in (None, "DSPARK"):
        parser.error("Use DSPARK or disable speculative decoding")
    if cfg.max_running_requests and cfg.max_running_requests < dp * args.decode_batch_size_per_dp:
        parser.error("--max-running-requests must cover the requested batch across all DP ranks")
    nextn = cfg.speculative_num_draft_tokens - 1 if cfg.speculative_algorithm else 0
    folder = args.run_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"launch-node-{cfg.node_rank}").touch(exist_ok=False)
    os.environ["DSV41_DECODE_RUN_DIR"] = str(folder)
    os.environ["DSV41_DECODE_BATCH"] = str(args.decode_batch_size_per_dp)
    os.environ["DSV41_BENCH_PROFILE_STEPS"] = str(args.bench_profile_steps)
    os.environ["DSV41_BENCH_PROFILE_RANK"] = str(args.bench_profile_dp_rank)
    os.environ["DSV41_BENCH_HOST_TIMING"] = "1" if args.bench_host_timing else "0"
    os.environ["DSV41_BENCH_PROFILE_SKIP"] = str(args.warmup_steps + args.measure_steps + 1)
    os.environ["SGLANG_BLOCK_NONZERO_RANK_CHILDREN"] = "0"
    Engine.run_scheduler_process_func = staticmethod(measured_scheduler)

    def run_driver(engine):
        tokenizer = get_tokenizer(cfg.tokenizer_path or cfg.model_path)
        excluded = set(tokenizer.all_special_ids) | set(tokenizer.added_tokens_decoder)
        vocabulary = sorted(set(tokenizer.get_vocab().values()) - excluded)
        engine.loop.run_until_complete(
            _run_workload(workload(engine, args, dp, nextn, vocabulary), folder)
        )
        paths = [folder / f"rank-{r}.json" for r in range(dp)]
        required_paths = paths
        if args.bench_profile_steps:
            profile_done = folder / f"profile-dp{args.bench_profile_dp_rank}.done"
            required_paths = [*paths, profile_done]
        deadline = time.monotonic() + 30
        while missing := [p.name for p in required_paths if not p.is_file()]:
            _check_node_failures(folder)
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Decode benchmark files missing: {missing}; check the shared run directory"
                )
            time.sleep(0.1)
        traces = [json.loads(path.read_text()) for path in paths]
        data = summarize(traces, args.warmup_steps, args.measure_steps,
                         args.decode_batch_size_per_dp, nextn, args.assumed_acceptance)
        data.update(input_len=args.input_len, suffix_len=args.suffix_len, dp=dp,
                    batch_per_dp=args.decode_batch_size_per_dp, nextn=nextn,
                    assumed_acceptance=args.assumed_acceptance, bench_sampling=args.bench_sampling,
                    bench_extra_decode_steps=args.bench_extra_decode_steps,
                    return_logprob=args.bench_return_logprob,
                    top_logprobs_num=args.bench_top_logprobs_num if args.bench_return_logprob else 0)
        output = json.dumps(data, indent=2)
        (folder / "result.json").write_text(output)
        print(output, flush=True)

    _run_node(folder, cfg.node_rank, lambda: Engine(server_args=server), run_driver)


if __name__ == "__main__":
    main()
