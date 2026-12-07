"""Numerical and full-Q-side latency checks for the pinned vLLM QW kernel.

    PYTHONPATH=python python test/manual/kernels/validate_npu_dsv41_indexer_prologue.py \
        --rows 1 32 33 128 256 --output /tmp/qw.json --profile-dir /tmp/qw-trace

Requires Ascend 950, cannbotdsl==0.8.2 and cannbot-arena-net-ops==0.3.0.
Times MXFP8 input quantization, Q projection, RoPE, MXFP4 quantization, head
weights and MQA input packing, in graphs. It does not time the model's upstream
QKV projection, whose loss of fusion must also be checked in an end-to-end run.
"""

import argparse
import json
import statistics
from pathlib import Path

import torch


def decode_fp4(packed, scale):
    packed = packed.cpu().to(torch.int64)
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    levels = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
    )
    sf = torch.exp2(scale.cpu().reshape(*packed.shape[:2], 4).float() - 127)
    return levels[codes] * sf.repeat_interleave(32, -1)


def compare(got, want, args):
    q, sf, w, paired, mqa_w = got
    rq, rsf, rw, rpaired, rmqa_w = want
    values, reference = decode_fp4(q, sf), decode_fp4(rq, rsf)
    relative_rmse = (
        (values - reference).square().mean().sqrt()
        / reference.square().mean().sqrt().clamp_min(1e-20)
    ).item()
    mismatch = (q.cpu() != rq.cpu()).float().mean().item()
    scale_mismatch = (sf.cpu() != rsf.cpu()).float().mean().item()
    if relative_rmse > args.max_relative_rmse or mismatch > args.max_byte_mismatch:
        raise AssertionError(
            f"Q mismatch: relative_rmse={relative_rmse}, byte_fraction={mismatch}"
        )
    torch.testing.assert_close(w.cpu(), rw.cpu(), rtol=0.02, atol=0.02)
    torch.testing.assert_close(mqa_w.cpu(), rmqa_w.cpu(), rtol=0.02, atol=0.02)
    # Packing must preserve scale bytes, independent of GEMM rounding drift.
    expected = sf.reshape(-1, 4).contiguous().view(torch.int16)
    torch.testing.assert_close(paired.cpu(), expected.cpu(), rtol=0, atol=0)
    rexpected = rsf.reshape(-1, 4).contiguous().view(torch.int16)
    torch.testing.assert_close(rpaired.cpu(), rexpected.cpu(), rtol=0, atol=0)
    return {
        "relative_q_rmse": relative_rmse,
        "q_byte_mismatch_fraction": mismatch,
        "q_scale_mismatch_fraction": scale_mismatch,
        "weights_max_abs_error": (w.cpu() - rw.cpu()).abs().max().item(),
    }


def latency(graph, repeats, rounds):
    samples = []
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
        samples.append(start.elapsed_time(end) * 1000 / repeats)
    return {"median_us": statistics.median(samples), "min_us": min(samples)}


def run_case(rows, args):
    import torch_npu
    from sgl_kernel_npu.operators.rope import inplace_partial_rotary_mul

    from sglang.kernels.ops.attention.dsv4.ascend_mqa_prepare import prepare_mqa_inputs
    from sglang.srt.hardware_backend.npu.dsv4.dsv41_indexer_prologue import (
        prepare_indexer_qw,
        run_indexer_qw,
    )
    from sglang.srt.hardware_backend.npu.quantization.dtype_utils import (
        _get_float8_e8m0fnu_dtype,
    )

    torch.manual_seed(17)
    device = args.device
    layer = torch.nn.Module()
    layer.n_heads, layer.index_head_dim, layer.rope_head_dim = 32, 128, 64
    layer.head_weight_scale = 0.3  # Non-power-of-two exposes accidental double scaling.
    layer.wq_b, layer.weights_proj = torch.nn.Module(), torch.nn.Module()
    weight, weight_scale = torch_npu.npu_dynamic_mx_quant(
        (torch.randn((4096, 1280), device=device) * 0.02).bfloat16(),
        dst_type=torch.float8_e4m3fn,
    )
    layer.wq_b.register_buffer("weight", weight)
    layer.wq_b.register_buffer("weight_scale_inv", weight_scale)
    layer.weights_proj.register_buffer(
        "weight", (torch.randn((32, 5120), device=device) * 0.02).bfloat16()
    )
    if not prepare_indexer_qw(layer):
        raise AssertionError("QW fixture must select the vendor implementation")
    x = torch.randn((rows, 5120), device=device).bfloat16()
    qr = torch.randn((rows, 1280), device=device).bfloat16()
    angle = torch.randn((rows, 32), device=device).repeat_interleave(2, -1)
    # These exact BF16-representable tables let the staged CANN reference and
    # the FP32 vendor table ABI describe the same rotation.
    cos, sin = angle.cos().bfloat16().float(), angle.sin().bfloat16().float()
    e8m0 = _get_float8_e8m0fnu_dtype()

    def complete(outputs):
        q, sf, w = outputs
        sf = sf.view(torch.uint8).reshape(rows, 32, 2, 2)
        q = q.view(torch.uint8).reshape(rows, 32, 64)
        paired, mqa_w = prepare_mqa_inputs(sf, w, 1.0, dense=True)
        return q, sf, w, paired, mqa_w

    def fused():
        return complete(run_indexer_qw(layer, x, qr, cos, sin))

    def separate():
        quantized, qs = torch_npu.npu_dynamic_mx_quant(qr, dst_type=torch.float8_e4m3fn)
        q = torch_npu.npu_quant_matmul(
            quantized,
            weight.T,
            weight_scale.transpose(0, 1),
            scale_dtype=e8m0,
            pertoken_scale=qs,
            pertoken_scale_dtype=e8m0,
            output_dtype=torch.bfloat16,
            group_sizes=[1, 1, 32],
        ).reshape(rows, 32, 128)
        inplace_partial_rotary_mul(
            q.unsqueeze(1),
            cos.bfloat16().reshape(rows, 1, 1, 64),
            sin.bfloat16().reshape(rows, 1, 1, 64),
            rotary_mode="interleave",
            partial_slice=[64, 128],
        )
        packed, sf = torch_npu.npu_dynamic_mx_quant(
            q, dst_type=torch_npu.float4_e2m1fn_x2
        )
        w = (x @ layer.weights_proj.weight.T).float() * layer.head_weight_scale
        return complete((packed, sf, w))

    functions, graphs, outputs = {"vendor_qw": fused, "separate": separate}, {}, {}
    if args.torch_compile:
        from sglang.srt.utils import get_compiler_backend

        functions = {
            name: torch.compile(
                fn,
                fullgraph=False,
                dynamic=False,
                backend=get_compiler_backend("npugraph_ex"),
            )
            for name, fn in functions.items()
        }
    formats = {
        name: torch_npu.get_npu_format(getattr(layer, name))
        for name in ("_npu_indexer_qw_weight", "_npu_indexer_qw_head")
    }
    if set(formats.values()) != {29}:
        raise AssertionError(f"Post-load QW weights must remain NZ: {formats}")
    for name, fn in functions.items():
        for _ in range(3):
            outputs[name] = fn()
        torch.npu.synchronize()
    checks = [compare(outputs["vendor_qw"], outputs["separate"], args)]
    for name, fn in functions.items():
        graphs[name] = torch.npu.NPUGraph()
        with torch.npu.graph(graphs[name]):
            outputs[name] = fn()
    for step in range(3):
        x.add_(0.125 * (step + 1))
        qr.mul_(0.75)
        sin.neg_()
        for graph in graphs.values():
            graph.replay()
        torch.npu.synchronize()
        checks.append(compare(outputs["vendor_qw"], outputs["separate"], args))
    return (
        {
            "rows": rows,
            "checks": checks,
            "weight_formats": formats,
            "torch_compile": args.torch_compile,
            "graph_latency": {
                name: latency(graph, args.repeats, args.rounds)
                for name, graph in graphs.items()
            },
        },
        graphs,
        (layer, x, qr, cos, sin, weight, weight_scale, outputs, functions),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=[1, 32, 33, 128, 256])
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--max-relative-rmse", type=float, default=0.02)
    parser.add_argument("--max-byte-mismatch", type=float, default=0.01)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile-dir", type=Path)
    parser.add_argument(
        "--torch-compile",
        action="store_true",
        help="Also exercise SGLang's optional npugraph_ex compilation path",
    )
    args = parser.parse_args()
    import torch_npu

    torch.npu.set_device(args.device)
    report = {
        "numerical_limits": {
            "relative_q_rmse": args.max_relative_rmse,
            "q_byte_mismatch": args.max_byte_mismatch,
        },
        "cases": [],
    }
    retained_graphs = []
    for rows in args.rows:
        if rows <= 0:
            parser.error("rows must be positive; empty rows are checked by CPU tests")
        result, graphs, keepalive = run_case(rows, args)
        report["cases"].append(result)
        # A graph records external input pointers; keep each shape's static
        # weights and inputs alive for the later profiler replay as well.
        retained_graphs.append((graphs, keepalive))
        print(json.dumps(result))
    if args.profile_dir:
        with torch_npu.profiler.profile(
            activities=[
                torch_npu.profiler.ProfilerActivity.CPU,
                torch_npu.profiler.ProfilerActivity.NPU,
            ],
            record_shapes=True,
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
                str(args.profile_dir)
            ),
        ):
            for graphs, _ in retained_graphs:
                for graph in graphs.values():
                    graph.replay()
            torch.npu.synchronize()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
