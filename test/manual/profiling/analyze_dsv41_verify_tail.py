#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare Ascend DSpark verify tails without counting waits as compute.

    python test/manual/profiling/analyze_dsv41_verify_tail.py \
        --before /path/to/ASCEND_PROFILER_OUTPUT --after /path/to/new/profile \
        --output /tmp/verify-tail.json

Only Python's standard library is needed. Input may be a trace JSON (list or
traceEvents object), JSON.gz, or profile directory. An adjacent kernel_details.csv
supplies shapes for CANN kernels. DeepGEMM BF16/FP8 symbols supply GEMM N/K.
Default geometry is DSV4.1-Flash; stream/model selectors and marker expressions
can override inference. To compare different stream/model IDs, run each input
separately with its own selectors and retain the JSON reports.

The target tail is the target LM-head lane after that GEMM, up to the last
compute kernel preceding the next draft entry. Cross-stream metadata is reported
separately. Tail shrinkage alone is NOT end-to-end improvement: moving KV work
before LM head leaves that work in the cycle. Compare complete cycles with the
same workload, sampling policy, logprob request, accepted-token counts and graph
settings; this trace alone cannot verify those conditions or output correctness.
"""

import argparse
import csv
import gzip
import json
import re
import statistics
from decimal import Decimal
from pathlib import Path

COMPUTE_TYPES = {"AI_CORE", "AI_VECTOR_CORE", "MIX_AIC", "MIX_AIV"}
TARGET_MARKER = (
    r"get_accept_result|finalize_accept_lens|fused_correct_drafts_and_bonus"
    r"|_static_accept_tail_kernel"
)
DRAFT_MARKER = r"get_fused_dflash_get_input|Embedding"
CAUTION = (
    "Device sums include overlapping streams; use the interval union for wall coverage. "
    "The verify-to-draft interval includes device preparation, not just host launch delay. "
    "Moving KV projection before LM head is not eliminated work. Tail differences are "
    "observations, not measured end-to-end speedups; compare complete cycles and "
    "accepted tokens under identical request and graph settings."
)


def resolve_trace(path):
    path = Path(path)
    if path.is_file():
        return path
    candidates = [
        path / "trace_view.json",
        path / "ASCEND_PROFILER_OUTPUT" / "trace_view.json",
    ]
    found = [p for p in candidates if p.is_file()]
    if len(found) != 1:
        raise ValueError(f"Specify one trace file or profile directory: {path}")
    return found[0]


def parse_shapes(value):
    if isinstance(value, (list, tuple)):
        return [tuple(int(d) for d in shape) for shape in value]
    if not value or value == "N/A":
        return []
    try:
        return [
            tuple(int(d.strip()) for d in shape.split(",") if d.strip())
            for shape in str(value).strip('"').split(";")
        ]
    except ValueError:
        return []


def load_kernels(path, hardware_pid=None):
    trace = resolve_trace(path)
    opener = gzip.open if trace.suffix == ".gz" else open
    with opener(trace, "rt") as f:
        data = json.load(f)
    events = data["traceEvents"] if isinstance(data, dict) else data
    pids = {
        str(e["pid"])
        for e in events
        if e.get("name") == "process_name"
        and e.get("args", {}).get("name") == "Ascend Hardware"
    }
    if hardware_pid is not None:
        pids = {str(hardware_pid)}
    if len(pids) > 1:
        raise ValueError("Multiple Ascend Hardware processes; select --hardware-pid")
    shapes = {}
    csv_path = trace.parent / "kernel_details.csv"
    if csv_path.is_file():
        with csv_path.open() as f:
            for row in csv.DictReader(f):
                key = tuple(
                    row.get(k, "").strip() for k in ("Stream ID", "Task ID", "Model ID")
                )
                shapes[key] = parse_shapes(row.get("Input Shapes"))
    selected = []
    for e in events:
        args = e.get("args", {})
        task_type = args.get("Task Type", "")
        if e.get("ph") != "X" or not (
            task_type in COMPUTE_TYPES or task_type.startswith("KERNEL")
        ):
            continue
        if pids and str(e.get("pid")) not in pids:
            continue
        selected.append(e)
    if not selected:
        raise ValueError(f"No Ascend compute kernels in {trace}")
    # Subtract before converting to float: epoch microseconds lose sub-us precision.
    origin = min(Decimal(str(e["ts"])) for e in selected)
    kernels = []
    for e in selected:
        args = e.get("args", {})
        stream = str(args.get("Physic Stream Id", e["tid"]))
        model = str(args.get("Model Id", ""))
        key = (stream, str(args.get("Task Id", "")), model)
        shape = shapes.get(key, parse_shapes(args.get("Input Shapes")))
        start = float(Decimal(str(e["ts"])) - origin)
        kernels.append(
            dict(
                name=e["name"],
                start_us=start,
                duration_us=float(e["dur"]),
                end_us=start + float(e["dur"]),
                stream=stream,
                model=model,
                shapes=shape,
            )
        )
    return trace, sorted(kernels, key=lambda k: k["start_us"])


def gemm_matches(kernel, n, k):
    name = kernel["name"]
    if not re.search(r"gemm|matmul", name, re.I):
        return False
    shapes = kernel["shapes"]
    if len(shapes) >= 2 and len(shapes[0]) == len(shapes[1]) == 2:
        return shapes[0][-1] == k and shapes[1] in ((n, k), (k, n))
    # Ascend's mangled template: major(A), major(B), M specialization, N, K.
    match = re.search(r"(?:bf16|fp8)_gemm_impl.*?ELj\d+ELj(\d+)ELj(\d+)", name)
    if match:
        return tuple(map(int, match.groups())) == (n, k)
    match = re.search(
        r"(?:bf16|fp8)_gemm_impl<[^,]+,[^,]+,\s*\d+,\s*(\d+),\s*(\d+)", name
    )
    return bool(match and tuple(map(int, match.groups())) == (n, k))


def interval_union_us(kernels, lo, hi):
    intervals = sorted(
        (max(lo, e["start_us"]), min(hi, e["end_us"]))
        for e in kernels
        if e["start_us"] < hi and e["end_us"] > lo
    )
    end, total = lo, 0.0
    for a, b in intervals:
        total += max(0, b - max(a, end))
        end = max(end, b)
    return total


def metrics(kernels, lo, hi):
    selected = [e for e in kernels if lo <= e["start_us"] < hi]
    return {
        "kernel_count": len(selected),
        "device_sum_us": sum(e["duration_us"] for e in selected),
        "compute_union_us": interval_union_us(kernels, lo, hi),
        "wall_us": hi - lo,
    }


def analyze(
    kernels,
    *,
    vocab=129280,
    hidden=5120,
    main_input=15360,
    target_stream=None,
    target_model=None,
    target_marker=TARGET_MARKER,
    draft_marker=DRAFT_MARKER,
):
    heads = [e for e in kernels if gemm_matches(e, vocab, hidden)]
    targets = []
    for index, head in enumerate(heads):
        if target_stream is not None and head["stream"] != str(target_stream):
            continue
        if target_model is not None and head["model"] != str(target_model):
            continue
        stop = heads[index + 1]["start_us"] if index + 1 < len(heads) else float("inf")
        lane = [
            e
            for e in kernels
            if head["end_us"] <= e["start_us"] < stop and e["stream"] == head["stream"]
        ]
        if any(re.search(target_marker, e["name"]) for e in lane):
            targets.append(head)
    if not targets:
        raise ValueError(
            "No target LM heads matched geometry and accept marker; "
            "check --vocab/--hidden/--target-marker and selectors"
        )
    windows, incomplete = [], 0
    for i, head in enumerate(targets):
        stop = targets[i + 1]["start_us"] if i + 1 < len(targets) else float("inf")
        draft = next(
            (
                e
                for e in kernels
                if head["end_us"] <= e["start_us"] < stop
                and re.search(draft_marker, e["name"])
            ),
            None,
        )
        if draft is None:
            incomplete += 1
            continue
        lo, hi = head["end_us"], draft["start_us"]
        tail = [
            e
            for e in kernels
            if lo <= e["start_us"] < hi and e["stream"] == head["stream"]
        ]
        if not tail:
            incomplete += 1
            continue
        end = max(e["end_us"] for e in tail)
        if end > hi:
            raise ValueError("Draft entry overlaps target tail; refine --draft-marker")
        argmax = [e for e in tail if re.search("argmax", e["name"], re.I)]
        gathers = [e for e in tail if re.search("gather|indexselect", e["name"], re.I)]
        large_gathers = [e for e in gathers if any(vocab in s for s in e["shapes"])]
        # IndexSelect materializes selected vocabulary rows in this verify path;
        # GatherElements for requested token logprobs has a different contract.
        large_index_selects = [
            e for e in large_gathers if "indexselect" in e["name"].lower()
        ]
        cycle = [e for e in kernels if head["start_us"] <= e["start_us"] < stop]
        row = {
            "iteration": i,
            "target_stream": head["stream"],
            "target_model": head["model"],
            "lm_head_us": head["duration_us"],
            "tail": metrics(tail, lo, end),
            "tail_to_draft": metrics(kernels, end, hi),
            "lm_end_to_draft_us": hi - lo,
            "logsoftmax_count": sum("logsoftmax" in e["name"].lower() for e in tail),
            "argmax_count": len(argmax),
            "second_argmax_present": len(argmax) > 1,
            "large_vocab_gather_count": len(large_gathers),
            "large_vocab_index_select_count": len(large_index_selects),
            "large_vocab_index_select_us": sum(
                e["duration_us"] for e in large_index_selects
            ),
            "unknown_shape_gather_count": sum(not e["shapes"] for e in gathers),
            "tail_main_proj_count": sum(
                gemm_matches(e, hidden, main_input) for e in tail
            ),
            "cycle_main_proj_count": (
                sum(gemm_matches(e, hidden, main_input) for e in cycle)
                if i + 1 < len(targets)
                else None
            ),
            "cycle_us": stop - head["start_us"] if i + 1 < len(targets) else None,
            "operators": [
                {
                    "name": e["name"],
                    "duration_us": e["duration_us"],
                    "offset_from_lm_end_us": e["start_us"] - lo,
                    "shapes": e["shapes"],
                }
                for e in tail
            ],
        }
        windows.append(row)
    if not windows:
        raise ValueError("No complete LM-head-to-draft windows; check --draft-marker")
    return {
        "target_heads": len(targets),
        "incomplete_windows": incomplete,
        "windows": windows,
        "summary": summarize(windows),
        "interpretation": CAUTION,
    }


def summarize(windows):
    fields = {
        "tail_kernel_count": lambda w: w["tail"]["kernel_count"],
        "tail_device_sum_us": lambda w: w["tail"]["device_sum_us"],
        "tail_wall_us": lambda w: w["tail"]["wall_us"],
        "tail_to_draft_us": lambda w: w["tail_to_draft"]["wall_us"],
        "lm_end_to_draft_us": lambda w: w["lm_end_to_draft_us"],
        "cycle_us": lambda w: w["cycle_us"],
        "logsoftmax_count": lambda w: w["logsoftmax_count"],
        "argmax_count": lambda w: w["argmax_count"],
        "large_vocab_gather_count": lambda w: w["large_vocab_gather_count"],
        "large_vocab_index_select_count": lambda w: w["large_vocab_index_select_count"],
        "large_vocab_index_select_us": lambda w: w["large_vocab_index_select_us"],
        "unknown_shape_gather_count": lambda w: w["unknown_shape_gather_count"],
        "tail_main_proj_count": lambda w: w["tail_main_proj_count"],
        "cycle_main_proj_count": lambda w: w["cycle_main_proj_count"],
    }
    summary = {}
    for name, get in fields.items():
        values = [get(w) for w in windows if get(w) is not None]
        summary[name] = (
            {
                "samples": len(values),
                "mean": statistics.mean(values),
                "min": min(values),
                "max": max(values),
            }
            if values
            else None
        )
    return summary


def compare(before, after):
    # Signed after-before deltas, deliberately not labeled speedup/savings.
    return {
        key: after["summary"][key]["mean"] - value["mean"]
        for key, value in before["summary"].items()
        if value is not None and after["summary"].get(key) is not None
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", help="Analyze one trace/profile directory")
    parser.add_argument("--before", help="Baseline trace/profile directory")
    parser.add_argument("--after", help="Changed trace/profile directory")
    parser.add_argument("--output", type=Path, help="Save complete per-iteration JSON")
    parser.add_argument("--hardware-pid")
    parser.add_argument("--target-stream")
    parser.add_argument("--target-model")
    parser.add_argument("--vocab", type=int, default=129280)
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--main-input", type=int, default=15360)
    parser.add_argument("--target-marker", default=TARGET_MARKER)
    parser.add_argument("--draft-marker", default=DRAFT_MARKER)
    args = parser.parse_args()
    if bool(args.input) == bool(args.before or args.after) or bool(args.before) != bool(
        args.after
    ):
        parser.error("Use --input, or both --before and --after")
    options = {
        k: getattr(args, k)
        for k in (
            "vocab",
            "hidden",
            "main_input",
            "target_stream",
            "target_model",
            "target_marker",
            "draft_marker",
        )
    }
    report = {}
    for label, path in (
        ("input", args.input),
        ("before", args.before),
        ("after", args.after),
    ):
        if path is None:
            continue
        try:
            trace, kernels = load_kernels(path, args.hardware_pid)
            result = analyze(kernels, **options)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        result["trace"] = str(trace.resolve())
        report[label] = result
        print(
            f"\n{label}: {trace}\ncomplete windows={len(result['windows'])}; incomplete={result['incomplete_windows']}"
        )
        for key, value in result["summary"].items():
            if value is not None:
                print(
                    f"  {key}: mean={value['mean']:.3f}, range={value['min']:.3f}..{value['max']:.3f}, n={value['samples']}"
                )
    if args.before:
        report["after_minus_before"] = compare(report["before"], report["after"])
        print("\nafter - before:", json.dumps(report["after_minus_before"], indent=2))
    print("\n" + CAUTION)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
