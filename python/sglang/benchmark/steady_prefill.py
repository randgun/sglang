"""Offline DeepSeek-V4.1 prefill benchmark. Run with SGLang's Engine environment.

This mirrors ``steady_decode.py`` (PR #42) for the prefill stage, and the
prefill form of ``randgun/sglang#47``:

  * every attention-DP rank seeds one cached prefix of
    ``input_len - suffix_len`` tokens;
  * the benchmark then submits ``K`` requests of ``prefix + unique suffix`` per
    rank with ``max_new_tokens=1``, so each request finishes at the end of its
    own prefill and the run contains no decode steps;
  * chunked prefill splits the ``K * suffix`` non-cached tokens into steps of
    ``--chunked-prefill-size / attn-dp-size`` tokens per rank using SGLang's
    native ``Scheduler`` event loop (including Overlap Schedule when enabled);
  * the scheduler observer records, per extend step, the step launch time, the
    completion time and the number of extend tokens;
  * when profiling is enabled (``--profile`` / ``PROFILE=1`` /
    ``--bench-profile-steps N``), throughput is measured strictly over the first
    31 unperturbed chunks before the profiler starts, and then ``N`` full-chunk
    overlap cycles are captured cleanly without disturbing SGLang's scheduler.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
from pathlib import Path
import random
import time
from typing import Any

# PR #47 sizes its prefill batch for 31 chunks (5 warmup + 2 * (10 + 1) + 2 * 2);
# every unprofiled prefill step is measured across the wall-clock span.
PREFILL_TOTAL_CHUNKS = 31
MAX_PREFILL_REQUESTS = 512


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on", "y")


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    idx = (len(ordered) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def add_profile_cli_args(parser: argparse.ArgumentParser) -> None:
    """Add unified NPU profiling CLI options shared by steady-prefill & steady-decode."""
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Enable NPU profiling (equivalent to PROFILE=1)",
    )
    parser.add_argument(
        "--profile-lite",
        "--profile_lite",
        dest="profile_lite",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Pure NPU hardware kernel timeline preset: activities=npu + level0 + with_stack=False (also reads PROFILE_LITE=1)",
    )
    parser.add_argument(
        "--profile-npu-only",
        "--profile_npu_only",
        dest="profile_npu_only",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Collect NPU device stream only, omitting CPU/Python call-stack tracks (also reads PROFILE_NPU_ONLY=1)",
    )
    parser.add_argument(
        "--profile-with-stack",
        "--profile_with_stack",
        "--profile-stack",
        dest="profile_with_stack",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Capture Python/Module call stacks in trace_view.json (default: False; also reads PROFILE_WITH_STACK=0|1)",
    )
    parser.add_argument(
        "--profile-record-shapes",
        "--profile_record_shapes",
        dest="profile_record_shapes",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Record operator input tensor shapes (default: False; also reads PROFILE_RECORD_SHAPES=0|1)",
    )
    parser.add_argument(
        "--profile-activities",
        "--profile_activities",
        dest="profile_activities",
        default=None,
        help="Comma-separated activities from {cpu,npu} (also reads PROFILE_ACTIVITIES)",
    )
    parser.add_argument(
        "--profiler-level",
        "--profiler_level",
        dest="profiler_level",
        default=None,
        help="CANN ProfilerLevel: level0, level1, level2, or level_none (also reads PROFILER_LEVEL)",
    )


def sync_profile_cli_to_env(args: argparse.Namespace) -> None:
    """Propagate optional CLI profiling overrides into environment for spawned workers."""
    if getattr(args, "profile_lite", None) is not None:
        os.environ["PROFILE_LITE"] = "1" if args.profile_lite else "0"
    if getattr(args, "profile_npu_only", None) is not None:
        os.environ["PROFILE_NPU_ONLY"] = "1" if args.profile_npu_only else "0"
    if getattr(args, "profile_with_stack", None) is not None:
        val = "1" if args.profile_with_stack else "0"
        os.environ["PROFILE_WITH_STACK"] = val
        os.environ["SGLANG_PROFILE_WITH_STACK"] = val
    else:
        os.environ.setdefault("SGLANG_PROFILE_WITH_STACK", "1" if _env_bool("PROFILE_WITH_STACK", False) else "0")
    if getattr(args, "profile_record_shapes", None) is not None:
        val = "1" if args.profile_record_shapes else "0"
        os.environ["PROFILE_RECORD_SHAPES"] = val
        os.environ["SGLANG_PROFILE_RECORD_SHAPES"] = val
    else:
        os.environ.setdefault("SGLANG_PROFILE_RECORD_SHAPES", "1" if _env_bool("PROFILE_RECORD_SHAPES", False) else "0")
    if getattr(args, "profile_activities", None):
        os.environ["PROFILE_ACTIVITIES"] = args.profile_activities
    if getattr(args, "profiler_level", None):
        os.environ["PROFILER_LEVEL"] = args.profiler_level


def build_npu_profiler(output_dir: Path):
    """Create a daemon-safe torch_npu profiler honoring stack-free env knobs."""
    import torch_npu

    p = torch_npu.profiler
    lite = _env_bool("PROFILE_LITE", False)
    npu_only = lite or _env_bool("PROFILE_NPU_ONLY", False)
    raw_acts = "npu" if npu_only else os.environ.get("PROFILE_ACTIVITIES", "cpu,npu")
    act_names = [a.strip().lower() for a in raw_acts.split(",") if a.strip()]
    acts = []
    if "cpu" in act_names:
        acts.append(p.ProfilerActivity.CPU)
    if any(a in ("npu", "gpu", "cuda") for a in act_names) or not acts:
        acts.append(p.ProfilerActivity.NPU)

    has_cpu = p.ProfilerActivity.CPU in acts
    with_stack = (not lite) and has_cpu and _env_bool("PROFILE_WITH_STACK", False)
    record_shapes = (not lite) and has_cpu and _env_bool("PROFILE_RECORD_SHAPES", False)
    profile_memory = _env_bool("PROFILE_MEMORY", False)

    raw_level = "level0" if lite else os.environ.get("PROFILER_LEVEL", "level1").strip().lower()
    level_map = {
        "0": "Level0",
        "level0": "Level0",
        "l0": "Level0",
        "1": "Level1",
        "level1": "Level1",
        "l1": "Level1",
        "2": "Level2",
        "level2": "Level2",
        "l2": "Level2",
        "none": "Level_none",
        "level_none": "Level_none",
    }
    level_attr = level_map.get(raw_level, "Level1")
    level_enum = getattr(p.ProfilerLevel, level_attr, p.ProfilerLevel.Level1)

    exp_sig = inspect.signature(p._ExperimentalConfig)
    cand_exp: dict[str, Any] = {"profiler_level": level_enum}
    if hasattr(p, "ExportType"):
        cand_exp["export_type"] = [p.ExportType.Text]
    if level_attr in ("Level0", "Level_none") and hasattr(p, "AiCMetrics") and hasattr(p.AiCMetrics, "AiCoreNone"):
        cand_exp["aic_metrics"] = p.AiCMetrics.AiCoreNone
    if not with_stack:
        cand_exp.update(
            data_simplification=True,
            record_op_args=False,
            op_attr=False,
            l2_cache=False,
        )
    exp_kwargs = {k: v for k, v in cand_exp.items() if k in exp_sig.parameters}

    # Scheduler workers in Engine are daemon=True and cannot spawn msprof child
    # processes during stop(); defer analyse() to the non-daemon parent process.
    handler_sig = inspect.signature(p.tensorboard_trace_handler)
    handler_kwargs = {"analyse_flag": False} if "analyse_flag" in handler_sig.parameters else {}

    prof_sig = inspect.signature(p.profile)
    cand_prof: dict[str, Any] = {
        "activities": acts,
        "record_shapes": record_shapes,
        "with_stack": with_stack,
        "with_modules": with_stack,
        "profile_memory": profile_memory,
        "experimental_config": p._ExperimentalConfig(**exp_kwargs),
        "on_trace_ready": p.tensorboard_trace_handler(str(output_dir), **handler_kwargs),
    }
    prof_kwargs = {k: v for k, v in cand_prof.items() if k in prof_sig.parameters}
    return p.profile(**prof_kwargs)


def finalize_npu_profiles(profile_root: Path) -> list[str]:
    """Run offline msprof/torch_npu analysis in the non-daemon main process."""
    if not profile_root.is_dir():
        return []
    try:
        from torch_npu.profiler.profiler import analyse
    except Exception:
        analyse = None

    with_stack = (not _env_bool("PROFILE_LITE", False)) and _env_bool("PROFILE_WITH_STACK", False)
    rank_dirs = sorted(d for d in profile_root.iterdir() if d.is_dir() and d.name.startswith("dp"))
    for rank_dir in rank_dirs:
        if not list(rank_dir.rglob("trace_view.json")) and analyse is not None:
            try:
                analyse(str(rank_dir), max_process_number=1)
            except TypeError:
                analyse(str(rank_dir))
            except Exception as exc:
                print(f"[Profile] WARNING: analyse({rank_dir}) failed: {exc}", flush=True)
        if not with_stack:
            _strip_residual_stack_events(rank_dir)
    return [str(p.resolve()) for p in sorted(profile_root.rglob("trace_view.json"))]


def _strip_residual_stack_events(trace_dir: Path) -> None:
    for json_path in trace_dir.rglob("trace_view.json"):
        try:
            has_stack = False
            with json_path.open("rb") as f:
                prev = b""
                while chunk := f.read(4 * 1024 * 1024):
                    buf = prev + chunk
                    if b'"python_function"' in buf or b'"Call stack"' in buf or b'"Call Stack"' in buf:
                        has_stack = True
                        break
                    prev = chunk[-64:]
            if not has_stack:
                continue
            data = json.loads(json_path.read_text(encoding="utf-8"))
            events = data if isinstance(data, list) else data.get("traceEvents")
            if not isinstance(events, list):
                continue
            filtered = []
            for ev in events:
                if isinstance(ev, dict):
                    if ev.get("cat") == "python_function":
                        continue
                    ev_args = ev.get("args")
                    if isinstance(ev_args, dict):
                        ev_args.pop("Call stack", None)
                        ev_args.pop("Call Stack", None)
                filtered.append(ev)
            out_obj = filtered if isinstance(data, list) else {**data, "traceEvents": filtered}
            json_path.write_text(json.dumps(out_obj, ensure_ascii=False), encoding="utf-8")
        except Exception as exc:
            print(f"[Profile] WARNING: failed to strip stack from {json_path}: {exc}", flush=True)


def _parse_profile_ranks(raw: str, dp: int) -> set[int]:
    val = raw.strip().lower()
    if val == "all":
        return set(range(dp))
    return {int(x) for x in val.split(",") if x.strip()}


def measured_scheduler(*args, **kwargs):
    """Install the passive observer inside benchmark worker processes only."""
    if raw_bisheng := os.environ.get("BENCH_BISHENG_ENV_JSON"):
        for k, v in json.loads(raw_bisheng).items():
            if v:
                os.environ[k] = v
            else:
                os.environ.pop(k, None)

    from sglang.srt.managers.scheduler import Scheduler, run_scheduler_process
    from sglang.srt.runtime_context import get_parallel

    folder = Path(os.environ["DSV41_PREFILL_RUN_DIR"])
    target = int(os.environ["DSV41_PREFILL_REQUESTS"])
    target_chunk = int(os.environ["DSV41_PREFILL_CHUNK"])
    profile_steps = int(os.environ.get("DSV41_BENCH_PROFILE_STEPS", "0"))
    profile_skip = int(os.environ.get("DSV41_BENCH_PROFILE_SKIP", str(PREFILL_TOTAL_CHUNKS)))
    raw_ranks = os.environ.get("DSV41_BENCH_PROFILE_RANKS", "0")

    original = Scheduler._on_step_processed
    run_batch = Scheduler.run_batch
    samples: list[list[Any]] = []
    ttft_pairs: list[list[float]] = []
    req_first_ts: dict[str, float] = {}
    seen: set[str] = set()
    finished: set[str] = set()
    histogram: dict[int, int] = {}
    written = False

    launches = 0
    captured = 0
    profiler = None
    profiler_active = False
    profiler_done = False
    profile_start_iter: int | None = None

    def _stop_profiler_cleanly(dp_rank: int) -> None:
        nonlocal profiler, profiler_active, profiler_done
        if not profiler_active or profiler is None:
            return
        import torch_npu

        torch_npu.npu.synchronize()
        profiler.stop()
        profiler_active = False
        profiler_done = True
        (folder / f"profile-dp{dp_rank}.done").write_text(str(captured), encoding="utf-8")

    def profile_batch(self, batch, *b_args, **b_kwargs):
        nonlocal launches, captured, profiler, profiler_active, profile_start_iter
        dp_size = get_parallel().attn_dp_size
        dp_rank = get_parallel().attn_dp_rank
        target_ranks = _parse_profile_ranks(raw_ranks, dp_size)

        if profiler_done or dp_rank not in target_ranks:
            return run_batch(self, batch, *b_args, **b_kwargs)

        # Once `profile_steps` full overlap iterations have completed (including
        # pop_and_process & launch_batch_sample_if_needed between run_batch calls),
        # stop the profiler at the boundary before the next batch launches.
        if profiler_active and captured >= profile_steps:
            _stop_profiler_cleanly(dp_rank)
            return run_batch(self, batch, *b_args, **b_kwargs)

        is_bench_extend = (
            batch.forward_mode.is_extend()
            and bool(batch.reqs)
            and all(req.rid.startswith("bench-") for req in batch.reqs)
        )
        if not is_bench_extend:
            return run_batch(self, batch, *b_args, **b_kwargs)

        tokens = int(batch.extend_num_tokens or 0)
        full = abs(tokens - target_chunk) < 128
        if not full and not profiler_active:
            return run_batch(self, batch, *b_args, **b_kwargs)
        if not full and profiler_active:
            _stop_profiler_cleanly(dp_rank)
            raise RuntimeError(
                f"Prefill profile lost full chunk ({tokens} vs {target_chunk}) after {captured}/{profile_steps} steps"
            )

        launches += 1
        if launches <= profile_skip:
            return run_batch(self, batch, *b_args, **b_kwargs)

        import torch_npu

        if not profiler_active:
            output = folder / "profile" / f"dp{dp_rank}"
            output.mkdir(parents=True, exist_ok=True)
            # Next forward_iter will be self.forward_ct + 1 inside run_batch
            profile_start_iter = int(getattr(self, "forward_ct", 0)) + 1
            torch_npu.npu.synchronize()
            profiler = build_npu_profiler(output)
            profiler.start()
            profiler_active = True

        res = run_batch(self, batch, *b_args, **b_kwargs)
        captured += 1
        return res

    def observe(self, batch, result):
        nonlocal written
        original(self, batch, result)
        if written or not batch.forward_mode.is_extend() or not batch.reqs:
            return
        if not all(req.rid.startswith("bench-") for req in batch.reqs):
            return
        tokens = int(batch.extend_num_tokens or 0)
        if tokens <= 0:
            return
        now = time.monotonic()
        launch_ts = getattr(batch, "launch_ts", None)
        f_iter = int(batch.forward_iter)
        seen.update(req.rid for req in batch.reqs)
        for req in batch.reqs:
            t0 = req_first_ts.setdefault(req.rid, launch_ts if launch_ts is not None else now)
            if req.finished():
                finished.add(req.rid)
                ttft_pairs.append([f_iter, (now - t0) * 1000.0])
                req_first_ts.pop(req.rid, None)

        samples.append([f_iter, launch_ts, now, tokens])
        histogram[tokens] = histogram.get(tokens, 0) + 1

        if len(seen) >= target and len(finished) >= target:
            rank = get_parallel().attn_dp_rank
            if profiler_active and captured >= profile_steps:
                _stop_profiler_cleanly(rank)
            path = folder / f"rank-{rank}.json"
            pending = path.with_suffix(".partial")
            pending.write_text(
                json.dumps(
                    {
                        "samples": samples,
                        "histogram": histogram,
                        "ttft_pairs": ttft_pairs,
                        "profile_start_iter": profile_start_iter,
                    }
                ),
                encoding="utf-8",
            )
            pending.replace(path)
            written = True

    Scheduler._on_step_processed = observe
    if profile_steps > 0:
        Scheduler.run_batch = profile_batch
    run_scheduler_process(*args, **kwargs)


def summarize(
    traces: list[list[list[Any]]],
    ttft_pairs: list[list[float]],
    devices_per_rank: int,
    *,
    cutoff_iter: int | None = None,
) -> dict[str, Any]:
    steps, tokens, spans = [], [], []
    step_ms_rank0: list[float] = []
    for index, raw_trace in enumerate(traces):
        trace = (
            [row for row in raw_trace if int(row[0]) < cutoff_iter]
            if cutoff_iter is not None
            else raw_trace
        )
        if not trace:
            raise ValueError(f"No prefill steps observed on DP rank {index}")
        first = trace[0]
        if first[1] is None:
            start, rows = first[2], trace[1:]
        else:
            start, rows = first[1], trace
        if not rows:
            raise ValueError(f"Only one prefill step on DP rank {index}")
        span = rows[-1][2] - start
        if span <= 0:
            raise ValueError(f"Non-increasing timestamps on DP rank {index}")
        steps.append(len(rows))
        tokens.append(sum(row[3] for row in rows))
        spans.append(span)
        if index == 0:
            prev_end = start
            for r in rows:
                t_start = r[1] if (r[1] is not None and r[1] >= prev_end) else prev_end
                step_ms_rank0.append(max(0.0, (r[2] - t_start) * 1000.0))
                prev_end = r[2]

    per_rank = [token / span for token, span in zip(tokens, spans)]
    avg_step_ms = max(span / step * 1000.0 for span, step in zip(spans, steps))
    per_device_tps = min(per_rank) / devices_per_rank

    ttfts_ms = [
        float(ms)
        for it, ms in ttft_pairs
        if (cutoff_iter is None or int(it) < cutoff_iter)
    ]

    out: dict[str, Any] = {
        "prefill_steps_per_rank": steps,
        "prefill_tokens_per_rank": tokens,
        "prefill_seconds_per_rank": spans,
        "prefill_avg_step_ms": avg_step_ms,
        "prefill_step_p50_ms": _percentile(step_ms_rank0, 0.50) if step_ms_rank0 else avg_step_ms,
        "prefill_step_max_ms": max(step_ms_rank0) if step_ms_rank0 else avg_step_ms,
        "prefill_tokens_per_s_per_rank": per_rank,
        # Conservative (PR #47): slowest rank's rate, per device in its attention group.
        "prefill_tokens_per_s_per_device": per_device_tps,
        "prefill_tokens_per_s_per_gpu": per_device_tps,
    }
    if ttfts_ms:
        out.update(
            prefill_ttft_count=len(ttfts_ms),
            prefill_ttft_avg_ms=sum(ttfts_ms) / len(ttfts_ms),
            prefill_ttft_p50_ms=_percentile(ttfts_ms, 0.50),
            prefill_ttft_p99_ms=_percentile(ttfts_ms, 0.99),
            prefill_ttft_max_ms=max(ttfts_ms),
        )
    return out


async def workload(engine, args, dp: int, requests_per_rank: int, vocabulary: list[int]):
    prefix_len = args.input_len - args.suffix_len
    sampling = dict(temperature=0.3, top_p=0.95, top_k=1024, ignore_eos=True)

    async def seed_rank(rank: int):
        rng = random.Random(args.bench_seed + rank)
        prefix = rng.choices(vocabulary, k=prefix_len) if prefix_len else []
        if not prefix:
            return rng, prefix
        output = await engine.async_generate(
            input_ids=prefix,
            routed_dp_rank=rank,
            rid=f"seed-{rank}",
            sampling_params={**sampling, "max_new_tokens": 1},
        )
        meta = output["meta_info"]
        if meta["finish_reason"]["type"] != "length":
            raise RuntimeError(
                f"Prefix seed failed on DP rank {rank}: {meta['finish_reason']}"
            )
        return rng, prefix

    async def run_rank(rank: int, rng: random.Random, prefix: list[int]):
        requests = [
            prefix + rng.choices(vocabulary, k=args.suffix_len)
            for _ in range(requests_per_rank)
        ]
        outputs = await engine.async_generate(
            input_ids=requests,
            routed_dp_rank=rank,
            rid=[f"bench-{rank}-{i}" for i in range(len(requests))],
            sampling_params={**sampling, "max_new_tokens": 1},
        )
        for output in outputs if isinstance(outputs, list) else [outputs]:
            meta = output["meta_info"]
            if meta["finish_reason"]["type"] != "length" or meta.get(
                "num_retractions", 0
            ):
                raise RuntimeError(
                    f"Invalid benchmark completion on DP rank {rank}: "
                    f"{meta['finish_reason']}, "
                    f"retractions={meta.get('num_retractions')}"
                )
            prompt_tokens = meta.get("prompt_tokens")
            if prompt_tokens is not None and prompt_tokens != args.input_len:
                raise RuntimeError(
                    f"DP rank {rank}: prompt_tokens={prompt_tokens} "
                    f"!= input_len={args.input_len}"
                )

    seeds = await asyncio.gather(*(seed_rank(rank) for rank in range(dp)))
    await asyncio.gather(
        *(run_rank(rank, *seed) for rank, seed in enumerate(seeds))
    )


def main(argv=None):
    from sglang.benchmark.utils import get_tokenizer
    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.server_args import ServerArgs, resolving_view

    parser = argparse.ArgumentParser(description=__doc__)
    ServerArgs.add_cli_args(parser)
    parser.add_argument(
        "--prefill-batch-size",
        type=int,
        default=None,
        help="Non-cached tokens per DP rank per prefill step; sets "
        "--chunked-prefill-size to this times --attn-dp-size.",
    )
    parser.add_argument("--input-len", type=int, default=131072)
    parser.add_argument("--suffix-len", type=int, default=4096)
    parser.add_argument(
        "--decode-num-requests",
        type=int,
        default=64,
        help="Minimum requests per DP rank (floor for max(prefill_num_requests, "
        "decode_num_requests), 0 defaults to 64); every request uses "
        "max_new_tokens=1 so no decode steps occur.",
    )
    parser.add_argument("--bench-profile-steps", type=int, default=None)
    parser.add_argument("--bench-profile-dp-rank", type=int, default=0)
    parser.add_argument("--bench-profile-ranks", type=str, default=None)
    add_profile_cli_args(parser)
    parser.add_argument("--bench-seed", type=int, default=42)
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Fresh shared directory per launch",
    )
    parser.add_argument(
        "--result-jsonl",
        type=Path,
        default=None,
        help="Append the summary as one JSON line, for sweeps",
    )
    args = parser.parse_args(argv)
    if not 0 < args.suffix_len <= args.input_len:
        parser.error("Invalid workload")
    if args.decode_num_requests < 0:
        parser.error("--decode-num-requests must be non-negative")
    decode_floor = args.decode_num_requests if args.decode_num_requests > 0 else 64

    sync_profile_cli_to_env(args)
    prof_requested = args.profile or _env_bool("PROFILE", False)
    bench_profile_steps = (
        args.bench_profile_steps
        if args.bench_profile_steps is not None
        else (2 if prof_requested else 0)
    )

    server = ServerArgs.from_cli_args(args)
    if args.prefill_batch_size is not None:
        if args.prefill_batch_size <= 0:
            parser.error("--prefill-batch-size must be positive")
        attn_dp = max(1, int(server.attn_dp_size))
        global_budget = args.prefill_batch_size * attn_dp
        if server.chunked_prefill_size is None:
            server.chunked_prefill_size = global_budget
        elif server.chunked_prefill_size != global_budget:
            parser.error(
                "--chunked-prefill-size must equal --prefill-batch-size x "
                f"--attn-dp-size ({args.prefill_batch_size} x {attn_dp} = "
                f"{global_budget}), got {server.chunked_prefill_size}"
            )
        if (server.max_prefill_tokens or 0) < args.prefill_batch_size:
            server.max_prefill_tokens = args.prefill_batch_size
    if server.mem_fraction_static is None and (server.chunked_prefill_size or 0) > (
        65536
    ):
        print(
            "WARNING: the automatic memory heuristic reads --chunked-prefill-size "
            "before the attention-DP division; pass --mem-fraction-static "
            "explicitly for chunks this large.",
            flush=True,
        )
    server.resolve_once()
    cfg = resolving_view(server)

    chunk = cfg.chunked_prefill_size
    if not chunk or chunk <= 0:
        parser.error("Chunked prefill must be enabled (--chunked-prefill-size > 0)")
    if args.prefill_batch_size is not None and chunk != args.prefill_batch_size:
        parser.error(
            f"--prefill-batch-size={args.prefill_batch_size} but the resolved "
            f"per-DP-rank chunk is {chunk}; pass --attn-dp-size explicitly"
        )
    if cfg.pp_size != 1:
        parser.error("Use PP=1 for steady-prefill benchmark")
    if cfg.dp_size != 1:
        parser.error(
            "Use one data-parallel replica (--dp-size 1) and express the "
            "DP/EP width with --attn-dp-size"
        )
    dp = cfg.attn_dp_size
    devices_per_rank = cfg.tp_size // (cfg.attn_dp_size * cfg.attn_cp_size)
    if dp <= 0 or devices_per_rank <= 0:
        parser.error("Invalid DP or attention-TP width")
    if bench_profile_steps < 0 or not 0 <= args.bench_profile_dp_rank < dp:
        parser.error("Invalid benchmark profile step count or DP rank")

    total_chunks = PREFILL_TOTAL_CHUNKS + (bench_profile_steps + 8 if bench_profile_steps > 0 else 0)
    prefill_num_requests = min(
        max(
            1,
            (total_chunks * chunk + args.suffix_len - 1) // args.suffix_len,
        ),
        MAX_PREFILL_REQUESTS,
    )
    requests_per_rank = max(prefill_num_requests, decode_floor)
    actual_full_chunks = (requests_per_rank * args.suffix_len) // chunk
    if bench_profile_steps > 0 and actual_full_chunks < bench_profile_steps + 4:
        parser.error(
            f"Total non-cached tokens per DP rank ({requests_per_rank * args.suffix_len}) "
            f"only fill {actual_full_chunks} chunks of {chunk}, need at least "
            f"{bench_profile_steps + 4} for profiling; increase --suffix-len or reduce chunk size"
        )
    profile_skip = min(PREFILL_TOTAL_CHUNKS, max(2, actual_full_chunks - bench_profile_steps - 3))
    profile_ranks_str = args.bench_profile_ranks or os.environ.get("PROFILE_RANKS") or str(args.bench_profile_dp_rank)
    expected_prof_ranks = sorted(_parse_profile_ranks(profile_ranks_str, dp))

    folder = args.run_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"launch-node-{cfg.node_rank}").touch(exist_ok=False)
    os.environ["DSV41_PREFILL_RUN_DIR"] = str(folder)
    os.environ["DSV41_PREFILL_REQUESTS"] = str(requests_per_rank)
    os.environ["DSV41_PREFILL_CHUNK"] = str(chunk)
    os.environ["DSV41_BENCH_PROFILE_STEPS"] = str(bench_profile_steps)
    os.environ["DSV41_BENCH_PROFILE_SKIP"] = str(profile_skip)
    os.environ["DSV41_BENCH_PROFILE_RANKS"] = profile_ranks_str
    os.environ["SGLANG_BLOCK_NONZERO_RANK_CHILDREN"] = "0"
    Engine.run_scheduler_process_func = staticmethod(measured_scheduler)
    print(
        f"steady-prefill: input_len={args.input_len}, suffix_len={args.suffix_len}, "
        f"dp={dp}, devices_per_rank={devices_per_rank}, chunk={chunk}, "
        f"requests_per_dp={requests_per_rank}, "
        f"overlap={not cfg.disable_overlap_schedule}, "
        f"profile_steps={bench_profile_steps}, "
        f"spec={cfg.speculative_algorithm}",
        flush=True,
    )
    engine = Engine(server_args=server)
    is_driver_node = cfg.node_rank == 0
    payloads: list[dict[str, Any]] = []
    try:
        if not is_driver_node:
            while not (folder / "finished").exists():
                time.sleep(1)
            return
        tokenizer = get_tokenizer(cfg.tokenizer_path or cfg.model_path)
        excluded = set(tokenizer.all_special_ids) | set(tokenizer.added_tokens_decoder)
        vocabulary = sorted(set(tokenizer.get_vocab().values()) - excluded)
        engine.loop.run_until_complete(
            workload(engine, args, dp, requests_per_rank, vocabulary)
        )
        if bench_profile_steps > 0:
            missing_prof = [
                r for r in expected_prof_ranks if not (folder / f"profile-dp{r}.done").exists()
            ]
            if missing_prof:
                raise RuntimeError(
                    f"Requested full-chunk NPU profile did not complete on DP ranks {missing_prof}"
                )
        paths = [folder / f"rank-{rank}.json" for rank in range(dp)]
        deadline = time.monotonic() + 30
        while missing := [p.name for p in paths if not p.is_file()]:
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"No completed prefill trace for {missing}; check the shared "
                    "run directory and that each rank received its requests"
                )
            time.sleep(0.1)
        payloads = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    finally:
        if is_driver_node:
            (folder / "finished").touch()
        engine.shutdown()

    if not is_driver_node:
        return

    # Engine workers have exited and closed raw profiler files; run offline
    # msprof / torch_npu analysis cleanly in the non-daemon main process.
    trace_files = (
        finalize_npu_profiles(folder / "profile")
        if bench_profile_steps > 0
        else []
    )

    traces = [p["samples"] for p in payloads]
    histogram: dict[int, int] = {}
    for p in payloads:
        for tok_str, count in p["histogram"].items():
            histogram[int(tok_str)] = histogram.get(int(tok_str), 0) + count

    start_iters = [
        int(p["profile_start_iter"])
        for p in payloads
        if p.get("profile_start_iter") is not None
    ]
    cutoff_iter = min(start_iters) if start_iters else None
    ttft_pairs = payloads[0].get("ttft_pairs", [])

    data = summarize(traces, ttft_pairs, devices_per_rank, cutoff_iter=cutoff_iter)
    observed_total_tokens = sum(tok * cnt for tok, cnt in histogram.items())
    mean_tokens = observed_total_tokens / (dp * requests_per_rank)
    if not (args.suffix_len - 1 <= mean_tokens <= args.suffix_len + 1024):
        raise RuntimeError(
            f"Unexpected extend tokens per request ({mean_tokens:.0f} vs "
            f"suffix {args.suffix_len}): the cached prefix was evicted or "
            "partially recomputed; enlarge the KV pool "
            "(--max-total-tokens / --mem-fraction-static)"
        )
    data.update(
        input_len=args.input_len,
        suffix_len=args.suffix_len,
        prefix_len=args.input_len - args.suffix_len,
        context_length=args.input_len,
        non_cached_tokens=args.suffix_len,
        cached_tokens=args.input_len - args.suffix_len,
        dp=dp,
        dp_size=dp,
        devices_per_rank=devices_per_rank,
        requests_per_dp=requests_per_rank,
        prefill_num_requests=prefill_num_requests,
        decode_num_requests=args.decode_num_requests,
        chunked_prefill_size=cfg.chunked_prefill_size,
        chunked_prefill_size_per_dp=chunk,
        prefill_batch_size=chunk,
        chunksize=chunk,
        max_prefill_tokens=cfg.max_prefill_tokens,
        speculative_algorithm=cfg.speculative_algorithm,
        speculative_num_draft_tokens=cfg.speculative_num_draft_tokens,
        nextn=(
            cfg.speculative_num_draft_tokens - 1
            if cfg.speculative_algorithm
            else 0
        ),
        tp_size=cfg.tp_size,
        attn_dp_size=cfg.attn_dp_size,
        ep_size=cfg.ep_size,
        zos=not cfg.disable_overlap_schedule,
        profile=bench_profile_steps > 0,
        bench_profile_steps=bench_profile_steps,
        mean_extend_tokens_per_request=mean_tokens,
        tokens_per_step_histogram={
            str(key): value for key, value in sorted(histogram.items())
        },
        trace_files=trace_files,
    )
    output = json.dumps(data, indent=2)
    (folder / "result.json").write_text(output, encoding="utf-8")
    if args.result_jsonl is not None:
        args.result_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.result_jsonl.open("a", encoding="utf-8") as file:
            file.write(json.dumps(data, default=str) + "\n")
    print(output, flush=True)


if __name__ == "__main__":
    main()
