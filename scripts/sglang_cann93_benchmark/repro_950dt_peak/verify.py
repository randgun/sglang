"""Recompute the formal Prefill window from eight rank records."""

import argparse
import json
import math
from pathlib import Path
import re


CACHES = 126_976
NEW = 4_096
REQUESTS = 160
RANKS = 8
WARMUP = 5
MEASURE = 10
ADMISSION = re.compile(
    r"\bDP(\d+)\b[^\n]*Prefill batch[^\n]*#new-seq:\s*(\d+)"
    r"[^\n]*#new-token:\s*(\d+)[^\n]*#cached-token:\s*(\d+)"
)


def verify(folder: Path, chunk: int) -> dict:
    payload = json.loads((folder / "result.jsonl").read_text(encoding="utf-8"))
    log = (folder / "terminal.log").read_text(encoding="utf-8", errors="replace")
    assert (folder / "exit").read_text().strip() == "0"
    assert payload["total_requests"] == RANKS * REQUESTS
    assert payload["cached_tokens"] == CACHES and payload["non_cached_tokens"] == NEW
    assert payload["prefill_warmup_steps"] == WARMUP
    assert payload["prefill_steps_per_rank"] == [MEASURE] * RANKS
    assert payload["prefill_tokens_per_rank"] == [chunk * MEASURE] * RANKS
    assert payload["profile"] is False

    matched = [0] * RANKS
    for rank, count, new, cached in (tuple(map(int, event)) for event in ADMISSION.findall(log)):
        if count and new == min(chunk, NEW) * count and cached == CACHES * count:
            matched[rank] += count
    assert matched == [REQUESTS] * RANKS, matched

    rank_seconds = []
    for rank in range(RANKS):
        data = json.loads((folder / "raw" / f"rank-{rank}.json").read_text(encoding="utf-8"))
        full = [event for event in data["samples"] if event[3] == chunk]
        assert len(full) == REQUESTS * NEW // chunk, (rank, len(full), data["histogram"])
        assert len(data["ttft_pairs"]) == REQUESTS
        rank_seconds.append(full[WARMUP + MEASURE - 1][2] - full[WARMUP - 1][2])
    slowest = max(rank_seconds)
    tps = chunk * MEASURE / slowest
    assert math.isclose(tps, payload["prefill_tokens_per_s_per_device"])
    assert math.isclose(slowest * 1000 / MEASURE, payload["prefill_avg_step_ms"])
    return {
        "chunk": chunk,
        "new_tps_per_npu": tps,
        "formal_ms_per_step": slowest * 1000 / MEASURE,
        "formal_full_steps": [WARMUP + 1, WARMUP + MEASURE],
        "cache_hit_requests_per_rank": matched,
        "new_tokens_total": sum(matched) * NEW,
        "formal_new_tokens_total": RANKS * chunk * MEASURE,
        "formal_seconds_per_rank": rank_seconds,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("chunk", type=int, choices=(2048, 4096, 8192, 16384, 32768))
    args = parser.parse_args()
    print(json.dumps(verify(args.run_directory, args.chunk), indent=2))
