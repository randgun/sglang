"""Recompute the formal Prefill window from eight rank records."""

import argparse
import json
import math
from pathlib import Path
import re


CACHED_TOKENS = 126_976
SUFFIX_TOKENS = 4_096
REQUESTS_PER_RANK = 160
RANKS = 8
WARMUP = 5
MEASURE = 10
ADMISSION = re.compile(
    r"\bDP(\d+)\b[^\n]*Prefill batch[^\n]*#new-seq:\s*(\d+)"
    r"[^\n]*#new-token:\s*(\d+)[^\n]*#cached-token:\s*(\d+)"
)


def count_cache_hits(log: Path, chunk: int) -> list[int]:
    """Count first admissions with the expected prefix hit on each DP rank."""
    matched = [0] * RANKS
    with log.open(encoding="utf-8", errors="replace") as lines:
        for line in lines:
            # A batched admission may account for several requests. The
            # first step of a 2K request processes half of its 4K suffix.
            for event in ADMISSION.finditer(line):
                rank, count, new, cached = map(int, event.groups())
                if rank >= RANKS:
                    raise ValueError(f"Unexpected DP rank {rank} in {log.name}")
                if new == min(chunk, SUFFIX_TOKENS) * count and cached == CACHED_TOKENS * count:
                    matched[rank] += count
    if matched != [REQUESTS_PER_RANK] * RANKS:
        raise ValueError(f"Expected {REQUESTS_PER_RANK} true cache hits per rank, got {matched}")
    return matched


def measure_rank(path: Path, chunk: int) -> float:
    data = json.loads(path.read_text(encoding="utf-8"))
    # A sample is [iteration, dispatch timestamp, completion timestamp, new tokens].
    full_steps = [sample[2] for sample in data["samples"] if sample[3] == chunk]
    expected_steps = REQUESTS_PER_RANK * SUFFIX_TOKENS // chunk
    if len(full_steps) != expected_steps:
        raise ValueError(f"{path.name} recorded {len(full_steps)} full steps, expected {expected_steps}")
    if len(data["ttft_pairs"]) != REQUESTS_PER_RANK:
        raise ValueError(f"{path.name} did not record {REQUESTS_PER_RANK} completed requests")
    # Completion of step 5 anchors the interval. Completion of step 15
    # closes it, so all ten measured steps contribute to the elapsed time.
    elapsed = full_steps[WARMUP + MEASURE - 1] - full_steps[WARMUP - 1]
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError(f"{path.name} has invalid formal-window completion times")
    return elapsed


def verify(folder: Path, chunk: int) -> dict:
    if (folder / "exit").read_text().strip() != "0":
        raise ValueError("Benchmark exited with an error. See terminal.log.")
    payload = json.loads((folder / "result.jsonl").read_text(encoding="utf-8"))
    expected = {
        "mode": "prefill",
        "total_requests": RANKS * REQUESTS_PER_RANK,
        "input_len": CACHED_TOKENS + SUFFIX_TOKENS,
        "cached_tokens": CACHED_TOKENS,
        "non_cached_tokens": SUFFIX_TOKENS,
        "attn_dp_size": RANKS,
        "ep_size": RANKS,
        "devices_per_rank": 1,
        "cp": 1,
        "chunksize": chunk,
        "enable_deepmegamoe": True,
        "enable_eplb": False,
        "num_extra_experts": 0,
        "force_load_balance": True,
        "engram_offload": False,
        "speculative_algorithm": None,
        "yoco_clip": 140,
        "prefill_warmup_steps": WARMUP,
        "prefill_steps_per_rank": [MEASURE] * RANKS,
        "prefill_tokens_per_rank": [chunk * MEASURE] * RANKS,
        "profile": False,
    }
    for field, value in expected.items():
        if field not in payload or payload[field] != value:
            raise ValueError(f"result.jsonl {field}: expected {value!r}, got {payload.get(field)!r}")

    matched = count_cache_hits(folder / "terminal.log", chunk)
    rank_seconds = [measure_rank(folder / "raw" / f"rank-{rank}.json", chunk) for rank in range(RANKS)]
    slowest = max(rank_seconds)
    tps = chunk * MEASURE / slowest
    step_ms = slowest * 1000 / MEASURE
    for field, value in (
        ("prefill_tokens_per_s_per_device", tps),
        ("prefill_avg_step_ms", step_ms),
    ):
        if not math.isclose(value, payload[field]):
            raise ValueError(f"{field}: rank records give {value}, result.jsonl reports {payload[field]}")
    return {
        "chunk": chunk,
        "new_tps_per_npu": tps,
        "formal_ms_per_step": step_ms,
        "formal_full_steps": [WARMUP + 1, WARMUP + MEASURE],
        "cache_hit_requests_per_rank": matched,
        "new_tokens_total": sum(matched) * SUFFIX_TOKENS,
        "formal_new_tokens_total": RANKS * chunk * MEASURE,
        "formal_seconds_per_rank": rank_seconds,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("chunk", type=int, choices=(2048, 4096, 8192, 16384, 32768))
    args = parser.parse_args()
    try:
        result = verify(args.run_directory, args.chunk)
    except (OSError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"Prefill verification failed in {args.run_directory}: {exc}") from exc
    print(json.dumps(result, indent=2))
