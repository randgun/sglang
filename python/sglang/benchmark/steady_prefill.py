"""Offline DeepSeek-V4.1 prefill benchmark. Run with SGLang's Engine environment.

This mirrors ``steady_decode.py`` (PR #42) for the prefill stage, and the
prefill form of DeepInfer's ``examples/benchmark.py``:

  * every attention-DP rank seeds one cached prefix of
    ``input_len - suffix_len`` tokens;
  * the benchmark then submits ``K`` requests of ``prefix + unique suffix`` per
    rank with ``max_new_tokens=1``, so each request finishes at the end of its
    own prefill and the run contains no decode steps;
  * chunked prefill splits the ``K * suffix`` non-cached tokens into steps of
    ``--chunked-prefill-size / attn-dp-size`` tokens per rank;
  * the scheduler observer records, per extend step, the step launch time, the
    completion time and the number of extend tokens.

Every prefill step of the run is measured: there is no warmup window and no
fixed measurement window. The rate is the total non-cached tokens over the
wall-clock span from the first benchmark step's launch to the last one's
completion, and the slowest rank sets the reported per-device rate:

    prefill_tokens_per_s_per_device =
        total tokens per rank / span / devices per rank
    prefill_avg_step_ms = span / steps * 1000

``K`` follows DeepInfer's prefill batch sizing: ``prefill_num_requests`` is
enough requests to fill ``PREFILL_TOTAL_CHUNKS`` chunks (DeepInfer uses 31),
capped at 512, and the batch is at least ``--decode-num-requests`` (64 in the
DeepInfer reproduction command). Every prefill step of the resulting batch is
measured. In this prefill-only benchmark every request uses
``max_new_tokens=1``, so the flag only sets the batch-size floor. The total
extend tokens are checked against ``K * suffix`` so a KV-cache eviction fails
loudly instead of silently inflating the number.

SGLang treats ``--chunked-prefill-size`` as a global budget divided by
``--attn-dp-size``. ``--prefill-batch-size`` is the per-DP-rank convenience:
it sets the global value to ``prefill_batch_size * attn_dp_size``. Because the
automatic memory heuristic runs before that division and reserves activations
from the pre-division value, pass ``--mem-fraction-static`` explicitly for
large chunks.

Usage (per DP rank 32768 tokens, 8 rank single node):

    python -m sglang.benchmark.offline_throughput steady-prefill \
        --model-path deepseek-ai/DeepSeek-V4.1-Flash \
        --trust-remote-code \
        --tp 8 --attn-dp-size 8 --ep-size 8 \
        --mem-fraction-static 0.85 \
        --prefill-batch-size 32768 --decode-num-requests 64 \
        --input-len 131072 --suffix-len 4096 \
        --run-dir /tmp/dsv41-prefill-32768

Sweep, one launch per point like DeepInfer's ``run_sweep.sh``:

    for n in 2048 4096 8192 16384 32768; do
        python -m sglang.benchmark.offline_throughput steady-prefill \
            --model-path deepseek-ai/DeepSeek-V4.1-Flash \
            --trust-remote-code --tp 8 --attn-dp-size 8 --ep-size 8 \
            --mem-fraction-static 0.85 \
            --prefill-batch-size "${n}" --decode-num-requests 64 \
            --run-dir "/tmp/dsv41-prefill-${n}" \
            --result-jsonl /tmp/dsv41-prefill.jsonl
    done

Add ``--speculative-algorithm DSPARK --speculative-dspark-block-size 5`` to
include the draft head; DeepInfer's published prefill curve kept the default
speculative width (5) and therefore also pays the DFlash main-cache write during
prefill. Under DP attention DSpark also needs ``--enable-dp-lm-head``. Leave the
flags unset to measure the bare backbone.
"""

import argparse
import asyncio
import json
import os
import random
import time
from pathlib import Path

# DeepInfer sizes its prefill batch for this many chunks (5 warmup + 2 * (10 + 1)
# + 2 * 2); with no measurement window every one of them is measured here.
PREFILL_TOTAL_CHUNKS = 31
MAX_PREFILL_REQUESTS = 512


def measured_scheduler(*args, **kwargs):
    """Install the observer inside benchmark worker processes only."""
    from sglang.srt.managers.scheduler import Scheduler, run_scheduler_process
    from sglang.srt.runtime_context import get_parallel

    folder = Path(os.environ["DSV41_PREFILL_RUN_DIR"])
    target = int(os.environ["DSV41_PREFILL_REQUESTS"])
    original = Scheduler._on_step_processed
    samples = []
    seen = set()
    finished = set()
    histogram = {}
    written = False

    def observe(self, batch, result):
        nonlocal written
        original(self, batch, result)
        if written or not batch.forward_mode.is_extend() or not batch.reqs:
            return
        # Only benchmark requests: the one-token prefix seeds do not match.
        if not all(req.rid.startswith("bench-") for req in batch.reqs):
            return
        tokens = int(batch.extend_num_tokens or 0)
        if tokens <= 0:
            return
        seen.update(req.rid for req in batch.reqs)
        samples.append(
            [
                batch.forward_iter,
                getattr(batch, "launch_ts", None),
                time.monotonic(),
                tokens,
            ]
        )
        histogram[tokens] = histogram.get(tokens, 0) + 1
        finished.update(req.rid for req in batch.reqs if req.finished())
        if len(seen) >= target and len(finished) >= target:
            rank = get_parallel().attn_dp_rank
            path = folder / f"rank-{rank}.json"
            pending = path.with_suffix(".partial")
            pending.write_text(
                json.dumps({"samples": samples, "histogram": histogram})
            )
            pending.replace(path)
            written = True

    Scheduler._on_step_processed = observe
    run_scheduler_process(*args, **kwargs)


def summarize(traces, devices_per_rank):
    steps, tokens, spans = [], [], []
    for index, trace in enumerate(traces):
        if not trace:
            raise ValueError(f"No prefill steps observed on DP rank {index}")
        first = trace[0]
        if first[1] is None:
            # No launch timestamp (unexpected): time from the first completion
            # and drop that step so tokens and time cover the same steps.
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
    per_rank = [token / span for token, span in zip(tokens, spans)]
    return {
        "prefill_steps_per_rank": steps,
        "prefill_tokens_per_rank": tokens,
        "prefill_seconds_per_rank": spans,
        "prefill_avg_step_ms": max(
            span / step * 1000 for span, step in zip(spans, steps)
        ),
        "prefill_tokens_per_s_per_rank": per_rank,
        # Conservative: the slowest rank's rate, per device in its attention group.
        "prefill_tokens_per_s_per_device": min(per_rank) / devices_per_rank,
    }


async def workload(engine, args, dp, requests_per_rank, vocabulary):
    prefix_len = args.input_len - args.suffix_len
    sampling = dict(temperature=0.3, top_p=0.95, top_k=1024, ignore_eos=True)

    async def seed_rank(rank):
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

    async def run_rank(rank, rng, prefix):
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
        help="Minimum requests per DP rank, matching DeepInfer's prefill "
        "command: DeepInfer uses max(prefill_num_requests, "
        "decode_num_requests). There is no decode stage here, so it only sets "
        "the batch-size floor.",
    )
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
    if args.decode_num_requests <= 0:
        parser.error("--decode-num-requests must be positive")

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
    if cfg.pp_size != 1 or cfg.attn_cp_size != 1:
        parser.error(
            "Use PP=1 and attention CP=1 for the DeepInfer prefill comparison"
        )
    if cfg.dp_size != 1:
        parser.error(
            "Use one data-parallel replica (--dp-size 1) and express the "
            "DP/EP width with --attn-dp-size, as in the DeepInfer comparison"
        )
    dp = cfg.attn_dp_size
    devices_per_rank = cfg.tp_size // (cfg.attn_dp_size * cfg.attn_cp_size)
    if dp <= 0 or devices_per_rank <= 0:
        parser.error("Invalid DP or attention-TP width")
    # Same request sizing as DeepInfer: enough for 31 chunks, at least
    # --decode-num-requests. DeepInfer calls the floor decode_num_requests
    # because its first N requests are decode-capable; here every request is
    # prefill-only, so only the batch-size floor matters.
    prefill_num_requests = min(
        max(
            1,
            (PREFILL_TOTAL_CHUNKS * chunk + args.suffix_len - 1)
            // args.suffix_len,
        ),
        MAX_PREFILL_REQUESTS,
    )
    requests_per_rank = max(prefill_num_requests, args.decode_num_requests)

    folder = args.run_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"launch-node-{cfg.node_rank}").touch(exist_ok=False)
    os.environ["DSV41_PREFILL_RUN_DIR"] = str(folder)
    os.environ["DSV41_PREFILL_REQUESTS"] = str(requests_per_rank)
    os.environ["SGLANG_BLOCK_NONZERO_RANK_CHILDREN"] = "0"
    Engine.run_scheduler_process_func = staticmethod(measured_scheduler)
    print(
        f"steady-prefill: input_len={args.input_len}, suffix_len={args.suffix_len}, "
        f"dp={dp}, devices_per_rank={devices_per_rank}, chunk={chunk}, "
        f"requests_per_dp={requests_per_rank}, "
        f"spec={cfg.speculative_algorithm}",
        flush=True,
    )
    engine = Engine(server_args=server)
    try:
        if cfg.node_rank:
            while not (folder / "finished").exists():
                time.sleep(1)
            return
        tokenizer = get_tokenizer(cfg.tokenizer_path or cfg.model_path)
        excluded = set(tokenizer.all_special_ids) | set(tokenizer.added_tokens_decoder)
        vocabulary = sorted(set(tokenizer.get_vocab().values()) - excluded)
        engine.loop.run_until_complete(
            workload(engine, args, dp, requests_per_rank, vocabulary)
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
        traces, histogram = [], {}
        for path in paths:
            payload = json.loads(path.read_text())
            traces.append(payload["samples"])
            for tokens, count in payload["histogram"].items():
                histogram[int(tokens)] = histogram.get(int(tokens), 0) + count
        data = summarize(traces, devices_per_rank)
        total_tokens = sum(row[3] for trace in traces for row in trace)
        mean_tokens = total_tokens / (dp * requests_per_rank)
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
            dp=dp,
            devices_per_rank=devices_per_rank,
            requests_per_dp=requests_per_rank,
            prefill_num_requests=prefill_num_requests,
            decode_num_requests=args.decode_num_requests,
            chunked_prefill_size=cfg.chunked_prefill_size,
            chunked_prefill_size_per_dp=chunk,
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
            mean_extend_tokens_per_request=mean_tokens,
            tokens_per_step_histogram={
                str(key): value for key, value in sorted(histogram.items())
            },
        )
        output = json.dumps(data, indent=2)
        (folder / "result.json").write_text(output)
        if args.result_jsonl is not None:
            args.result_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with args.result_jsonl.open("a", encoding="utf-8") as file:
                file.write(json.dumps(data, default=str) + "\n")
        print(output, flush=True)
    finally:
        if cfg.node_rank == 0:
            (folder / "finished").touch()
        engine.shutdown()


if __name__ == "__main__":
    main()
