"""Validate native-page K writes against the exact vLLM-Ascend writer.

Download the public source at the printed pinned URL, then run on Ascend 950:

    PYTHONPATH=python python test/manual/kernels/validate_npu_dsv41_index_k_writer.py \
        --upstream-source /path/to/quantize_mxfp4_indexer.py --compare-old-fused \
        --output /tmp/k-writer.json

Checks whole-cache bytes against the original coordinate-based writer and the
CPU rounding reference, including changed-input graph replays. Reports writer
latency and complete BF16 projection + RMSNorm + RoPE + write latency. The
upstream and adapted paths use identical preceding operations in this fixture.
--compare-old-fused also times the complete old SGLang DSL K path and reports
its byte differences separately; only the pinned writer parity is asserted.
"""

import argparse
import ast
import hashlib
import json
import statistics
import sys
import types
from pathlib import Path

import torch

PIN = "d5b83dd35b76a0a30457439ad1f1e5eadf328042"
SOURCE_URL = (
    f"https://raw.githubusercontent.com/linfeng-yuan/vllm-ascend/{PIN}/"
    "vllm_ascend/ops/triton/quantize_mxfp4_indexer.py"
)
SOURCE_SHA256 = "2dcd0a2079af7df28a66b0e0c36bb0dadaa04a42291ef060c24f3864267f869d"


def load_upstream(path):
    """Execute only upstream functions, without importing a vLLM server."""
    import triton
    import triton.language as tl

    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError(f"source differs from the fixed version: {SOURCE_URL}")
    module = types.ModuleType("dsv41_fixed_vllm_index_writer")
    module.__file__ = str(path)
    module.__dict__.update(torch=torch, triton=triton, tl=tl)
    sys.modules[module.__name__] = module
    # Original function line numbers and source path preserve Triton's source
    # inspection. The omitted imports only supply torch/triton and folded-cache
    # helpers, which are unused when folded=None (as in this comparison).
    tree = ast.parse(source, filename=str(path))
    tree.body = [
        node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.Assign))
    ]
    exec(compile(tree, str(path), "exec"), module.__dict__)
    return module.write_mxfp4_indexer_cache


def page_views(cache):
    pages, rows = cache.shape[:2]
    return (
        cache.as_strided((pages, rows, 1, 64), (rows * 68, 64, 64, 1)),
        cache.as_strided((pages, rows, 1, 4), (rows * 68, 4, 4, 1), rows * 64),
    )


def latency(graph, repeats, rounds):
    result = []
    for _ in range(rounds):
        start, end = (
            torch.npu.Event(enable_timing=True),
            torch.npu.Event(enable_timing=True),
        )
        start.record()
        for _ in range(repeats):
            graph.replay()
        end.record()
        end.synchronize()
        result.append(start.elapsed_time(end) * 1000 / repeats)
    return {"median_us": statistics.median(result), "min_us": min(result)}


def run_case(rows, page_rows, upstream, args):
    import torch_npu
    from sgl_kernel_npu.operators.rope import inplace_partial_rotary_mul

    from sglang.kernels.ops.kvcache.dsv41_npu_index_writer import (
        write_dsv41_index_k_cache,
    )

    torch.manual_seed(81)
    device = args.device
    pages = (rows + page_rows - 1) // page_rows + 2
    source = torch.randn((rows, 128), device=device).bfloat16()
    # Exact midpoint cases with amax=6 make rounding disagreements visible.
    source[0] = torch.tensor(
        [
            0.25,
            -0.25,
            0.75,
            -0.75,
            1.25,
            -1.25,
            1.75,
            -1.75,
            2.5,
            -2.5,
            3.5,
            -3.5,
            5.0,
            -5.0,
            6.0,
            -6.0,
        ],
        device=device,
        dtype=torch.bfloat16,
    ).repeat(8)
    slots_cpu = torch.arange(rows, dtype=torch.int32) + page_rows - 1
    if rows > 1:
        slots_cpu[-1] = -1
    slots = slots_cpu.to(device)
    coordinates = torch.stack((slots_cpu // page_rows, slots_cpu % page_rows), -1).to(
        device
    )
    latent = torch.randn((rows, 512), device=device).bfloat16()
    wk = (torch.randn((128, 512), device=device) * 0.025).bfloat16()
    norm_weight = torch.randn((128,), device=device).bfloat16()
    angle = torch.randn((rows, 32), device=device).repeat_interleave(2, -1)
    cos, sin = angle.cos().reshape(rows, 1, 1, 64), angle.sin().reshape(rows, 1, 1, 64)

    def project():
        key = torch.nn.functional.linear(latent, wk)
        key = torch_npu.npu_rms_norm(key, norm_weight, epsilon=1e-6)[0]
        inplace_partial_rotary_mul(
            key.reshape(rows, 1, 1, 128),
            cos,
            sin,
            rotary_mode="interleave",
            partial_slice=[64, 128],
        )
        return key

    caches, functions, graphs = {}, {}, {}
    for scope in ("writer", "full_k"):
        for implementation in ("adapted", "upstream"):
            name = f"{scope}_{implementation}"
            cache = torch.full(
                (pages, page_rows, 1, 68), 219, dtype=torch.uint8, device=device
            )
            caches[name] = cache
            data, sf = page_views(cache)

            def run(
                scope=scope,
                implementation=implementation,
                cache=cache,
                data=data,
                sf=sf,
            ):
                values = source if scope == "writer" else project()
                if implementation == "adapted":
                    write_dsv41_index_k_cache(values, slots, cache)
                else:
                    upstream(values, coordinates, data, sf)

            functions[name] = run
            for _ in range(3):
                run()
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                run()
            graphs[name] = graph

    if args.compare_old_fused:
        from sgl_kernel_npu.operators.indexer import indexer_prologue_k_dsl

        old_cache = torch.full_like(caches["full_k_adapted"], 219)
        caches["full_k_old_fused"] = old_cache
        old_slots = slots.to(torch.int64)

        def old_fused():
            # Match the previous backend: NZ and norm-weight casts are traced.
            indexer_prologue_k_dsl(
                latent=latent,
                wk=torch_npu.npu_format_cast(wk, torch_npu.Format.FRACTAL_NZ),
                norm_weight=norm_weight.float(),
                rope_sin=sin.reshape(rows, 64),
                rope_cos=cos.reshape(rows, 64),
                cache_index=old_slots,
                norm_eps=1e-6,
                k_cache=old_cache,
                k_scale_cache=None,
                storage_mode=1,
                combined_block_size=page_rows,
            )

        functions["full_k_old_fused"] = old_fused
        for _ in range(3):
            old_fused()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            old_fused()
        graphs["full_k_old_fused"] = graph

    def check():
        for scope in ("writer", "full_k"):
            torch.testing.assert_close(
                caches[f"{scope}_adapted"].cpu(),
                caches[f"{scope}_upstream"].cpu(),
                rtol=0,
                atol=0,
            )
            reference = torch.full_like(caches[f"{scope}_adapted"], 219, device="cpu")
            values = source if scope == "writer" else project()
            write_dsv41_index_k_cache(values.cpu(), slots.cpu(), reference)
            torch.testing.assert_close(
                caches[f"{scope}_adapted"].cpu(), reference, rtol=0, atol=0
            )

    check()
    for _ in range(3):
        source.mul_(-0.75)
        latent.add_(0.125)
        sin.neg_()
        for graph in graphs.values():
            graph.replay()
        torch.npu.synchronize()
        check()
    return {
        "rows": rows,
        "page_rows": page_rows,
        "exact_cache_checks": 16,
        "old_fused_whole_cache_byte_difference_fraction": (
            (caches["full_k_old_fused"].cpu() != caches["full_k_adapted"].cpu())
            .float()
            .mean()
            .item()
            if args.compare_old_fused
            else None
        ),
        "graph_latency": {
            name: latency(graph, args.repeats, args.rounds)
            for name, graph in graphs.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=f"Pinned source: {SOURCE_URL}\nSHA256: {SOURCE_SHA256}",
    )
    parser.add_argument("--upstream-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 32, 33, 128, 257])
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--compare-old-fused", action="store_true")
    args = parser.parse_args()
    if min(args.rows) <= 0:
        parser.error("rows must be positive")
    import torch_npu  # noqa: F401

    torch.npu.set_device(args.device)
    upstream = load_upstream(args.upstream_source.resolve())
    report = {"source": SOURCE_URL, "source_sha256": SOURCE_SHA256, "cases": []}
    for page_rows in (64, 128):
        for rows in args.rows:
            result = run_case(rows, page_rows, upstream, args)
            report["cases"].append(result)
            print(json.dumps(result))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
