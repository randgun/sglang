"""Compare the supplied DSV4.1 BS8 Ascend profiler exports.

Usage:
    python test/manual/kernels/analyze_dsv41_indexer_profiles.py \
        --vllm /path/to/BS8 --sglang /path/to/ASCEND_PROFILER_OUTPUT \
        --output /tmp/dsv41-indexer

Only Python's standard library is required. Device durations are accumulated
task time, not wall time. CANN API scopes are inclusive and can nest. The
scenario has eight index selections and three C2 compressors per cycle; both
counts are checked. Unknown scenarios fail instead of silently normalizing.
Native kernel shapes absent from CSV are not reconstructed from names.
"""

import argparse
import collections
import csv
import json
import statistics
from pathlib import Path


def stats(values, cycles):
    return {
        "calls": len(values),
        "total_us": round(sum(values), 3),
        "mean_us": round(statistics.mean(values), 6) if values else 0,
        "median_us": round(statistics.median(values), 6) if values else 0,
        "calls_per_cycle": len(values) / cycles,
        "sum_us_per_cycle": round(sum(values) / cycles, 6),
    }


def family(name):
    if name == "_scores_and_bounds" or name.startswith("_candidate_block_max_kernel"):
        return "candidate block max"
    if "paged_sparse_mqa_logits_metadata" in name:
        return "sparse MQA metadata"
    if "paged_sparse_mqa_logits_impl" in name:
        return "sparse MQA logits"
    if "paged_mqa_logits_metadata" in name:
        return "dense MQA metadata"
    if "paged_mqa_logits_impl" in name:
        return "dense MQA logits"
    if "topk_select_ascend18" in name:
        return "candidate topk" if "ELj4096" in name else "token topk"
    if "IndexerPrologueQwKernel" in name:
        return "fused index Q+weight prologue (vllm)"
    if "bf16_gemm_impl" in name and "ELj1024ELj5120" in name:
        return "C2 packed BF16 GEMM"
    return {
        "_prepare_mqa_inputs": "scale/weight/cache preparation (sglang)",
        "_token_rows": "index row/page metadata (sglang)",
        "_c2_mqa_rows": "C2 MQA rows (vllm)",
        "_lengths": "candidate compact lengths",
        "_get_candidate_compact_lens_kernel": "candidate compact lengths",
        "_restore": "candidate token restoration",
        "_convert_kv_index_kernel": "physical index conversion (sglang)",
        "_flashmla_map_shared_long_rows": "shared-row index mapping (vllm)",
        "_FusedPostScatterKernel___call__": "index K epilogue/store (sglang)",
        "_write_mxfp4_indexer_cache_kernel": "index K cache write (vllm)",
        "_pool_c2": "C2 pooling",
        "_pool_kernel": "C2 pooling",
        "_write_c2_tail": "C2 ring write",
        "_cache_update_kernel": "C2 ring write",
        "_build_c2_ring_metadata_kernel": "C2 ring metadata (vllm)",
    }.get(name)


def known_shape_family(row):
    """Exact observed shapes, not a generic gather/scatter semantic guess."""
    name, shape = row["Name"], row["Input Shapes"].strip('"')
    if name == "aclnnIndexSelect_GatherV2AiCore_GatherV2":
        return {
            "2688,528;1024;1": "window history gather",
            "3712,528;32;1": "window commit gather",
            "1048576,64;24;1": "RoPE table gather",
            "1048576,64;32;1": "RoPE table gather",
        }.get(shape)
    if name == "aclnnInplaceIndexCopy_ScatterUpdateAiCore_ScatterUpdate":
        return {
            "3712,528;1024;1024,528": "window history scatter",
            "2688,528;32;32,528": "window commit scatter",
            "2688;32;32": "window tag scatter",
        }.get(shape)
    return None


def analyze(framework, root):
    with (root / "kernel_details.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    pools = sum(family(row["Name"]) == "C2 pooling" for row in rows)
    selections = sum(family(row["Name"]) == "token topk" for row in rows)
    if not pools or pools % 3 or selections != (pools // 3) * 8:
        raise ValueError(
            f"{framework}: expected BS8 scenario's 3 C2 pools and 8 index "
            f"selections per cycle; found {pools} pools/{selections} selections"
        )
    cycles = pools // 3
    groups, families, shapes = (collections.defaultdict(list) for _ in range(3))
    for row in rows:
        name, duration = row["Name"], float(row["Duration(us)"])
        groups[name].append(duration)
        for label in (family(name), known_shape_family(row)):
            if label:
                families[label].append(duration)
        key = (
            name,
            row["Input Shapes"],
            row["Output Shapes"],
            row["Input Data Types"],
        )
        shapes[key].append(duration)

    # The same matrix shape also implements C1. Identify C2's two FP32 GEMMs
    # from the adjacent pooling consumer, and reject ambiguous neighborhoods.
    if framework == "vllm":
        ordered = sorted(rows, key=lambda row: float(row["Start Time(us)"]))
        consumed = set()
        for index, row in enumerate(ordered):
            if row["Name"] != "_pool_kernel":
                continue
            preceding = [
                i
                for i in range(max(0, index - 5), index)
                if ordered[i]["Name"] == "aclnnMatmul_MatMulV3Common_MatMulV3"
                and ordered[i]["Input Shapes"].strip('"') == "32,5120;512,5120"
                and ordered[i]["Input Data Types"] == "FLOAT;FLOAT"
            ]
            if len(preceding) != 2 or any(i in consumed for i in preceding):
                raise ValueError(f"Ambiguous vLLM C2 GEMMs before row {index}")
            consumed.update(preceding)
            families["C2 two FP32 GEMMs"].extend(
                float(ordered[i]["Duration(us)"]) for i in preceding
            )

    raw = json.loads((root / "trace_view.json").read_text())
    events = raw if isinstance(raw, list) else raw["traceEvents"]
    processes = {
        event["pid"]: event["args"]["name"]
        for event in events
        if event.get("name") == "process_name"
    }
    cpu = collections.defaultdict(list)
    graph_models = collections.Counter()
    device_models = collections.defaultdict(collections.Counter)
    for event in events:
        if event.get("ph") != "X":
            continue
        name, args = event.get("name", ""), event.get("args", {})
        if processes.get(event.get("pid")) == "CANN":
            cpu[name].append(float(event.get("dur", 0)))
        if name == "MODEL_EXECUTE":
            graph_models[args["Model Id"]] += 1
        if family(name) and "Task Type" in args:
            device_models[name][args.get("Model Id")] += 1

    kernels = [
        {"framework": framework, "kernel": name, **stats(values, cycles)}
        for name, values in groups.items()
    ]
    report = {
        "root": str(root),
        "cycles": cycles,
        "cycle_evidence": "3 C2 pools and 8 index selections per cycle, checked",
        "kernel_calls": len(rows),
        "sum_device_task_us": round(sum(float(r["Duration(us)"]) for r in rows), 3),
        "families": {name: stats(values, cycles) for name, values in families.items()},
        "shape_breakdown": [
            {
                "kernel": key[0],
                "input": key[1],
                "output": key[2],
                "input_dtype": key[3],
                **stats(values, cycles),
            }
            for key, values in shapes.items()
        ],
        "cpu_apis": {name: stats(values, cycles) for name, values in cpu.items()},
        "graph_replays_by_model": dict(graph_models),
        "selected_kernel_trace_model_ids": {
            name: dict(values) for name, values in device_models.items()
        },
        "python_scope_available": any(e.get("cat") == "cpu_op" for e in events),
    }
    return report, kernels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm", type=Path, required=True)
    parser.add_argument("--sglang", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report, kernels = {}, []
    for framework, root in (("vllm", args.vllm), ("sglang", args.sglang)):
        data, per_kernel = analyze(framework, root)
        report[framework] = data
        kernels.extend(per_kernel)
        print(
            framework,
            "cycles",
            data["cycles"],
            "graph replays",
            data["graph_replays_by_model"],
        )
        for label, values in sorted(
            data["families"].items(), key=lambda item: -item[1]["sum_us_per_cycle"]
        ):
            print(label, values)
    with (args.output / "all_kernel_stats.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(kernels[0]))
        writer.writeheader()
        writer.writerows(
            sorted(kernels, key=lambda row: (row["framework"], -row["total_us"]))
        )
    (args.output / "indexer_stats.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        "Saved",
        args.output / "indexer_stats.json",
        "and",
        args.output / "all_kernel_stats.csv",
    )


if __name__ == "__main__":
    main()
