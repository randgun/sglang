"""Replay an actual SGLang routed-expert layer on DeepGEMM-Ascend fd5d22d."""

import argparse
import json
import os
import statistics
from pathlib import Path


def common_times(samples):
    if len(samples) != 8 or any(len(s) != 15 for s in samples):
        raise ValueError("Incomplete 8-rank timing window")
    return [
        (max(rank[i][1] for rank in samples) - min(rank[i][0] for rank in samples))
        / 1e6
        for i in range(15)
    ]


def error_metrics(actual, reference):
    import torch

    x, y = actual.float(), reference.float()
    if (
        x.shape != y.shape
        or not torch.isfinite(x).all()
        or not torch.isfinite(y).all()
        or y.abs().max() == 0
    ):
        raise ValueError("Invalid captured or replayed output")
    diff = (x - y).square().sum(dim=1)
    norm = (x.square() + y.square()).sum(dim=1).clamp_min(1e-30)
    return float(diff.sum() / norm.sum()), float((diff / norm).max())


def run(args):
    from bind_cpu import cpus

    rank = int(os.environ["LOCAL_RANK"])
    if (
        int(os.environ["WORLD_SIZE"]) != 8
        or int(os.environ["RANK"]) != rank
        or not cpus(rank) <= os.sched_getaffinity(0)
    ):
        raise ValueError("One 8-NPU node with the benchmark CPU mapping is required")
    os.sched_setaffinity(0, cpus(rank))
    import torch
    import torch_npu
    import torch.distributed as dist
    import deep_gemm
    from layer_capture import timed_calls

    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    group = dist.group.WORLD
    try:
        case = torch.load(
            args.case / f"case-{rank}.pt", map_location="cpu", weights_only=True
        )
        raw = torch.load(
            args.case / f"weights-{rank}.pt", map_location="cpu", weights_only=True
        )
        if case["rank"] != rank or raw["rank"] != rank or raw["layer"] != case["layer"]:
            raise ValueError("Mismatched captured rank/layer")
        if raw["w13_weight"].shape != (
            52,
            2 * raw["w2_weight"].shape[-1] * 2,
            2560,
        ) or raw["w2_weight"].shape[:2] != (52, 5120):
            raise ValueError("Invalid EP8 packed weight geometry")

        def pair(weights, prefix):
            w = weights[prefix + "_weight"].to("npu").view(torch.int8)
            sf = weights[prefix + "_weight_scale_inv"].to("npu").view(torch.int16)
            return w, sf

        l1, l2 = deep_gemm.transform_weights_for_mega_moe(
            pair(raw, "w13"), pair(raw, "w2")
        )
        inter = raw["w2_weight"].shape[-1] * 2
        del raw
        sym = deep_gemm.SymmBuffer(
            group, 416, 4096, 6, 5120, inter, num_shared_experts=0
        )
        x, ids, weights = [case[k].to("npu") for k in ("x", "ids", "weights")]

        def candidate():
            q, s = torch.ops.npu.npu_dynamic_mx_quant(
                x,
                axis=1,
                round_mode="rint",
                dst_type=torch.float8_e4m3fn,
                block_size=32,
                scale_alg=None,
            )
            sym.x[:4096].copy_(q)
            sf = s.contiguous().view(torch.uint8).reshape(4096, 160).view(torch.int16)
            sym.x_sf[:4096].copy_(sf)
            sym.topk_idx[:4096].copy_(ids)
            sym.topk_weights[:4096].copy_(weights)
            y = torch.empty_like(x)
            deep_gemm.fp8_fp4_mega_moe(
                y, l1, l2, sym, activation_clamp=case["clamp"], fast_math=True
            )
            return y

        with torch.inference_mode():
            y, windows = timed_calls(candidate)
            diff, worst = error_metrics(y.cpu(), case["y"])
            if args.check_weight_order:
                saved = weights.clone()
                projected = torch.zeros_like(x, dtype=torch.float32)
                for slot in range(ids.size(1)):
                    weights.zero_()
                    weights[:, slot] = 1
                    expert_y = candidate()
                    projected.add_(expert_y.float() * saved[:, slot : slot + 1].float())
                weights.copy_(saved)
                late_diff, late_worst = error_metrics(
                    projected.bfloat16().cpu(), case["y"]
                )
        metrics = dict(
            rank=rank,
            layer=case["layer"],
            base=case["windows"],
            candidate=windows,
            global_diff=diff,
            max_token_diff=worst,
            torch=str(torch.__version__),
            torch_npu=str(torch_npu.__version__),
            vendor=str(deep_gemm.__file__),
            workspace_bytes=sym.num_bytes,
        )
        if args.check_weight_order:
            metrics.update(late_global_diff=late_diff, late_max_token_diff=late_worst)
        (args.out / f"rank-{rank}.json").write_text(json.dumps(metrics, indent=2))
        dist.barrier()
        sym.destroy()
        if rank == 0:
            rows = [
                json.loads((args.out / f"rank-{i}.json").read_bytes()) for i in range(8)
            ]
            if max(r["max_token_diff"] for r in rows) >= 5e-6:
                raise RuntimeError(
                    "Output mismatch against captured SGLang output. Inspect per-rank errors before using timings."
                )
            base = statistics.median(common_times([r["base"] for r in rows]))
            new = statistics.median(common_times([r["candidate"] for r in rows]))
            print(
                f"Routed layer, 4096 rows, eight-rank common wall time: SGLang {base:.3f} ms, MegaMoE {new:.3f} ms, delta {base - new:+.3f} ms"
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check-weight-order", action="store_true")
    a = p.parse_args()
    run(a)
