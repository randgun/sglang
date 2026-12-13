"""Recompute the archived 4K results from the two eight-rank recordings."""

import argparse
import json
from math import isclose
from pathlib import Path
from statistics import median

from bench_uniform_metadata import TIMED_STEPS, WARM_STEPS, summarize


def read_json(path):
    return json.loads(path.read_bytes())


def check_metrics(run_dir, reported):
    ranks = [read_json(run_dir / f"rank-{rank}.json") for rank in range(8)]
    physical = summarize(ranks)
    original = read_json(run_dir / "result.json")
    for field in (
        "requests_completed",
        "verify_steps",
        "prefill_tokens_per_s_per_npu_all_ranks",
    ):
        if physical[field] != original[field]:
            raise ValueError(f"{run_dir.name}: mismatched {field}")

    windows = [rank["steps"][WARM_STEPS : WARM_STEPS + TIMED_STEPS] for rank in ranks]
    start = min(steps[0]["start_ns"] for steps in windows)
    end = max(steps[-1]["end_ns"] for steps in windows)
    rows = [step for steps in windows for step in steps]
    result = {
        "common_ms": (end - start) / 1e6 / TIMED_STEPS,
        "new_tokens_per_s_per_npu": sum(row["new_tokens"] for row in rows)
        * 1e9
        / (end - start)
        / 8,
        "finished_all": physical["requests_completed"],
        "request_first_count": len(rows),
        "request_first_ms_p50": median(row["end_ns"] - row["start_ns"] for row in rows)
        / 1e6,
        "verify_steps": physical["verify_steps"],
    }
    for field in result.keys() & reported.keys():
        if not isclose(result[field], reported[field], rel_tol=1e-12, abs_tol=1e-9):
            raise ValueError(f"{run_dir.name}: mismatched {field}")
    return {"tag": run_dir.name, **result}


def check_operators(run_dir):
    checked = {"megamoe": 0, "engram": 0, "indexer_metadata": 0}
    for rank in range(8):
        mega = read_json(run_dir / f"mega-{rank}.json")
        if len(mega) != 40 or any(
            not v["accepted"] or v["hits"] != 23 for v in mega.values()
        ):
            raise ValueError(f"{run_dir.name} rank {rank}: incomplete MegaMoE checks")
        checked["megamoe"] += len(mega)
        engram = read_json(run_dir / f"engram-{rank}.json")
        indexer = read_json(run_dir / f"index-meta-{rank}.json")
        checked["engram"] += sum(layer["checks"] for layer in engram.values())
        checked["indexer_metadata"] += sum(
            mode["checks"] for kind in indexer.values() for mode in kind.values()
        )
    expected = {"megamoe": 320, "engram": 32, "indexer_metadata": 64}
    if checked != expected:
        raise ValueError(f"{run_dir.name}: unexpected operator check counts {checked}")
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "evidence", type=Path, help="Directory of extracted per-rank records"
    )
    args = parser.parse_args()
    reported = Path(__file__).resolve().parent / "evidence/4k-reported.json"
    for row in read_json(reported):
        run = args.evidence / row["tag"]
        verified = check_metrics(run, row)
        verified["operator_checks"] = check_operators(run)
        print(json.dumps(verified, sort_keys=True))


if __name__ == "__main__":
    main()
