"""Check the real NPU MegaGate routing override in eager and NPUGraph modes.

Run on a DeepGEMM-Ascend host (one NPU; no model weights or process group):
    python test/manual/layers/moe/test_npu_balanced_routing_stream.py
Add --benchmark-iters 100 for router-only eager/graph A/B timings.
Add --share-aux-stream to use the production shared auxiliary stream and check
that routing, split-DSA KV and Engram prefetch lease the same stream handle.
The alias check initializes stream handles; kernel coverage remains routing-only.

The lightweight MoE owns real device tensors. Its buffer exposes the two
SymmBuffer routing fields, so this checks direct writes and reuse, not peer
communication. Both paths run real gate/simulation kernels. The production
run_mega_gate owns the fork-before-gate, gate, side simulation, and join order.
"""

import argparse
import time
from itertools import product
from types import SimpleNamespace


def run(args):
    try:
        import torch
        import torch_npu  # noqa: F401
    except ImportError as exc:
        raise SystemExit(f"NPU validation requires torch and torch_npu: {exc}")
    if not torch.npu.is_available():
        raise SystemExit("NPU validation requires an available Ascend device")
    try:
        import deep_gemm
    except ImportError as exc:
        raise SystemExit(f"DeepGEMM-Ascend is required: {exc}")

    if not callable(getattr(deep_gemm, "bf16_mega_gate", None)):
        raise SystemExit("DeepGEMM-Ascend with bf16_mega_gate is required")

    from sglang.srt.environ import envs
    from sglang.srt.hardware_backend.npu.dsv4.aux_stream import get_dsv41_aux_stream
    from sglang.srt.layers.moe import topk as topk_runtime
    from sglang.srt.layers.moe.mega_gate import run_mega_gate
    from sglang.srt.layers.moe.topk import TopKConfig
    from sglang.srt.runtime_context import get_context, get_parallel

    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")
    torch.manual_seed(42)
    layers = (3, 4, 7)
    seed = 73
    previous_seed = topk_runtime._simulate_uniform_seed

    def exact(actual, expected):
        for actual_layer, expected_layer in zip(actual, expected, strict=True):
            for actual_tensor, expected_tensor in zip(
                actual_layer, expected_layer, strict=True
            ):
                torch.testing.assert_close(
                    actual_tensor, expected_tensor, rtol=0, atol=0
                )

    def properties(outputs, live_rows, in_buffer, fused_scale, uniform):
        for ids, weights in outputs:
            ids, weights = ids.cpu(), weights.cpu()
            assert ((ids[:live_rows] >= 0) & (ids[:live_rows] < args.experts)).all()
            assert (ids[live_rows:] == -1).all()
            assert (weights[live_rows:] == 0).all()
            scale = 1.5 if in_buffer and not fused_scale else 1.0
            torch.testing.assert_close(
                weights[:live_rows],
                torch.full_like(weights[:live_rows], scale / args.topk),
                rtol=0,
                atol=0,
            )
            if live_rows:
                sorted_ids = ids[:live_rows].sort(dim=1).values
                assert (sorted_ids[:, 1:] != sorted_ids[:, :-1]).all()
            if not uniform:
                counts = torch.bincount(
                    ids[:live_rows].flatten().long() // (args.experts // args.ep_size),
                    minlength=args.ep_size,
                )
                assert int(counts.max() - counts.min()) <= 1, counts

    def capture(fn):
        # All streams exist before capture. Warm up on the capture stream so
        # compilation/allocation is complete before NPUGraph begins.
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        graph = torch.npu.NPUGraph()
        with torch.npu.stream(stream):
            for _ in range(3):
                fn()
        torch.npu.current_stream().wait_stream(stream)
        torch.npu.synchronize()
        with torch.npu.graph(graph, stream=stream):
            output = fn()
        torch.npu.current_stream().wait_stream(stream)
        return graph, output

    def measure(label, fn):
        for _ in range(5):
            fn()
        torch.npu.synchronize()
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        wall_start = time.perf_counter()
        start.record()
        for _ in range(args.benchmark_iters):
            fn()
        end.record()
        end.synchronize()
        wall_us = (time.perf_counter() - wall_start) * 1e6 / args.benchmark_iters
        event_us = start.elapsed_time(end) * 1000 / args.benchmark_iters
        print(f"  {label}: event={event_us:.2f} us, wall={wall_us:.2f} us/call")

    try:
        with (
            envs.SGLANG_OPT_NPU_DSV41_SHARE_AUX_STREAM.override(args.share_aux_stream),
            get_context().override_server_args(
                model_path="dummy",
                device="npu",
                enable_deterministic_inference=False,
            ),
            get_parallel().override(
                moe_ep_size=args.ep_size,
                moe_ep_rank=0,
                attn_dp_size=1,
                attn_dp_rank=0,
                attn_tp_size=1,
                attn_tp_rank=0,
                dwdp_size=1,
            ),
        ):
            side = get_dsv41_aux_stream("balanced_routing")
            if args.share_aux_stream:
                from sglang.srt.hardware_backend.npu.dsv4.dsv41_dsa_projection import (
                    initialize_dsa_projection_stream,
                )
                from sglang.srt.hardware_backend.npu.modules.engram_offload import (
                    EngramOffloadManager,
                )

                # Resolve all three production leases before graph capture.
                # This manager only owns a stream handle; no pool is opened.
                projection = SimpleNamespace()
                with envs.SGLANG_NPU_DSV41_DSA_KV_SIDE_STREAM.override(True):
                    initialize_dsa_projection_stream(projection)
                offload = EngramOffloadManager(
                    entity=None,
                    world_size=1,
                    rank=0,
                    slot=0,
                    tables=[],
                    owner_ranks=[0],
                )
                assert side is projection._dsa_kv_stream is offload.prefetch_stream()
                print("PASS stream alias: routing, split-DSA KV and Engram prefetch")
            for rows in args.rows:
                hidden = torch.randn(
                    (rows, args.hidden), device=device, dtype=torch.bfloat16
                )
                bound = torch.full((1,), rows, device=device, dtype=torch.int32)
                moe = SimpleNamespace(
                    is_hash=False,
                    layer_id=layers[0],
                    balanced_routing_stream=None,
                    routed_scaling_factor=1.5,
                    config=SimpleNamespace(num_experts_per_tok=args.topk),
                    gate=SimpleNamespace(
                        weight=torch.randn(
                            (args.experts, args.hidden),
                            device=device,
                            dtype=torch.bfloat16,
                        )
                        * 0.001,
                        e_score_correction_bias=torch.zeros(
                            args.experts, device=device, dtype=torch.float32
                        ),
                        e_score_correction_bias_vl=None,
                    ),
                    topk=SimpleNamespace(
                        routing_inputs=lambda: (bound, None),
                        topk_config=TopKConfig(
                            top_k=args.topk,
                            scoring_func="sqrtsoftplus",
                            allow_routed_experts_capture=False,
                        ),
                    ),
                )
                buffer = SimpleNamespace(
                    topk_idx=torch.empty(
                        (rows, args.topk), device=device, dtype=torch.int64
                    ),
                    topk_weights=torch.empty(
                        (rows, args.topk), device=device, dtype=torch.float32
                    ),
                )
                for uniform, in_buffer, fused_scale in product((False, True), repeat=3):
                    with (
                        envs.SGLANG_SIMULATE_UNIFORM_EXPERTS.override(uniform),
                        envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS.override(not uniform),
                    ):
                        moe.routed_scaling_factor_fused_in_topk = fused_scale
                        moe.topk.topk_config.apply_routed_scaling_factor_on_output = (
                            fused_scale
                        )

                        def call():
                            result = run_mega_gate(
                                moe, hidden, None, buffer if in_buffer else None
                            )
                            assert result is not None
                            assert result.in_buffer == in_buffer
                            return (
                                (buffer.topk_idx, buffer.topk_weights)
                                if in_buffer
                                else (result.topk_ids, result.topk_weights)
                            )

                        def chain():
                            # Freeze the existing eager seed counter so
                            # uniform uses the same seeds as graph replay.
                            topk_runtime._simulate_uniform_seed = seed
                            outputs = []
                            for layer_id in layers:
                                moe.layer_id = layer_id
                                ids, weights = call()
                                # Read each layer before the next writer
                                # reuses this buffer; the read is on main.
                                outputs.append((ids.clone(), weights.clone()))
                            return outputs

                        graphs, captured = [], []
                        for routing_stream in (None, side):
                            moe.balanced_routing_stream = routing_stream
                            graph, output = capture(chain)
                            graphs.append(graph)
                            captured.append(output)

                        for iteration in range(args.repeats):
                            live = (rows, rows // 2, 0, 1, rows - 1)[iteration % 5]
                            bound.fill_(live)
                            hidden.normal_()
                            hidden[live:] = float("nan")
                            moe.balanced_routing_stream = None
                            expected = chain()
                            moe.balanced_routing_stream = side
                            exact(chain(), expected)
                            for graph, output in zip(graphs, captured, strict=True):
                                graph.replay()
                                exact(output, expected)
                            properties(expected, live, in_buffer, fused_scale, uniform)
                        label = (
                            f"rows={rows}, uniform={uniform}, "
                            f"in_buffer={in_buffer}, fused_scale={fused_scale}"
                        )
                        print(f"PASS {label}: eager, capture/replay, buffer reuse")
                        if args.benchmark_iters:
                            bound.fill_(rows)
                            hidden.normal_()
                            print(f"Router-only A/B ({label}; excludes full model):")
                            for routing_stream in (None, side):
                                moe.balanced_routing_stream = routing_stream
                                mode = "serial" if routing_stream is None else "dual"
                                measure(f"{mode} eager", call)
                                bench_graph, bench_output = capture(call)
                                measure(f"{mode} graph", bench_graph.replay)
                                del bench_graph, bench_output
                        torch.npu.synchronize()
                        del graphs, captured, graph, output, expected
    finally:
        topk_runtime._simulate_uniform_seed = previous_seed


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 17, 128])
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--ep-size", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--benchmark-iters", type=int, default=0)
    parser.add_argument(
        "--share-aux-stream",
        action="store_true",
        help="Use the shared auxiliary stream and verify all three stream leases",
    )
    args = parser.parse_args()
    if (
        min(args.rows) < 1
        or args.hidden <= 0
        or args.hidden % 256
        or not 0 < args.experts <= 512
        or args.experts % 4
        or args.ep_size <= 0
        or args.experts % args.ep_size
        or not 0 < args.topk <= min(32, args.experts)
        or args.repeats < 5
        or args.benchmark_iters < 0
    ):
        parser.error("invalid shape, EP geometry, or iteration count")
    run(args)


if __name__ == "__main__":
    main()
