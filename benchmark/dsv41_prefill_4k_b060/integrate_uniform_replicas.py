"""Experimental integration for the fixed 128K/4K synchronous Prefill benchmark."""

from pathlib import Path
import json
import torch
import torch.distributed as dist

NAMES = ("w13_weight", "w13_weight_scale_inv", "w2_weight", "w2_weight_scale_inv")


def retain_prepack():
    from sglang.srt.hardware_backend.npu.quantization.fp4_moe_methods import (
        NPUW4A8MXFP4FusedMoEMethod,
    )

    old = NPUW4A8MXFP4FusedMoEMethod.process_weights_after_loading

    def keep(method, layer):
        if 0 <= layer.layer_id < 40 and layer.w13_weight.shape[0] == 52:
            if getattr(method, "load_up_proj_weight_first", False):
                raise ValueError("Expected gate-first weights")
            layer._p8_raw = [
                getattr(layer, key).detach().cpu().contiguous() for key in NAMES
            ]
        return old(method, layer)

    NPUW4A8MXFP4FusedMoEMethod.process_weights_after_loading = keep


def install(scheduler, out, rank):
    import os, sys

    sys.path.insert(0, os.environ["VENDOR_DIR"])
    import deep_gemm as dg

    if (
        Path(dg.__file__).resolve().parent.parent
        != Path(os.environ["VENDOR_DIR"]).resolve()
    ):
        raise RuntimeError("Unexpected MegaMoE module path")
    from replay_mega import error_metrics
    from storage_swap import map_weights
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().tp_group.device_group
    assert dist.get_world_size(group) == 8 and dist.get_rank(group) == rank
    buffers = {n: dg.SymmBuffer(group, 416, n, 6, 5120, 2304) for n in (4096, 128)}
    stats = {}
    trace_enabled = os.getenv("P8_MEGA_TRACE") == "1"
    if trace_enabled:
        import time

        trace = []
        events = {}
        for step_id in range(15, 24):
            for layer_id in range(20):
                events[step_id, layer_id] = tuple(
                    torch.npu.Event(enable_timing=True) for _ in range(3)
                )
    model = scheduler.tp_worker.model_runner.model
    occupied = []
    for layer in model.model.layers[:40]:
        for key in NAMES:
            t = getattr(layer.mlp.experts, key)
            st = t.untyped_storage()
            occupied.append((st.data_ptr(), st.data_ptr() + st.nbytes()))
    occupied.sort()
    if any(prev[1] > nxt[0] for prev, nxt in zip(occupied, occupied[1:])):
        raise ValueError("Shared expert-weight storage across target layers")

    def attach(module):
        layer = module.layer_id
        rows = 4096 if layer < 20 else 128
        sym = buffers[rows]
        raw = module._p8_raw
        del module._p8_raw
        original = module.forward
        params = None

        def forward(hidden_states, topk_output, *args, **kwargs):
            nonlocal params, raw
            x, topk = hidden_states, topk_output
            if (
                x.shape != (rows, 5120)
                or x.dtype != torch.bfloat16
                or topk.topk_ids.shape != (rows, 6)
                or args
                or any(v is not None for v in kwargs.values())
            ):
                raise ValueError(f"Unexpected offline P8 contract at layer {layer}")
            first = params is None
            call_idx = 1 if first else stats[layer]["hits"] + 1
            if trace_enabled:
                triplet = events.get((call_idx, layer))
                if triplet:
                    triplet[0].record()
                t0 = time.perf_counter_ns()
            if first:
                if not bool(((topk.topk_ids >= 0) & (topk.topk_ids < 416)).all()):
                    raise ValueError("Invalid dense physical routes")
                if layer in (2, 8, 17, 21):
                    local_counts = torch.bincount(
                        topk.topk_ids.detach().cpu().long().flatten(), minlength=416
                    )
                    (Path(out) / f"hist-layer{layer}-src{rank}.json").write_text(
                        json.dumps(local_counts.tolist())
                    )
                reference = original(x, topk)
                w13, s13, w2, s2 = raw
                packed = dg.transform_weights_for_mega_moe(
                    (w13.view(torch.int8), s13.view(torch.int16)),
                    (w2.view(torch.int8), s2.view(torch.int16)),
                )
                values = [t for pair in packed for t in pair]
                views = map_weights([getattr(module, k) for k in NAMES], values)
                torch.npu.synchronize()
                backup = [t.cpu() for t in views]
                for v, value in zip(views, values):
                    v.copy_(value)
                params = (tuple(views[:2]), tuple(views[2:]))
                raw = None
            q, s = torch.ops.npu.npu_dynamic_mx_quant(
                x,
                axis=1,
                round_mode="rint",
                dst_type=torch.float8_e4m3fn,
                block_size=32,
                scale_alg=None,
            )
            sym.x.copy_(q)
            sym.x_sf.copy_(
                s.contiguous().view(torch.uint8).reshape(rows, 160).view(torch.int16)
            )
            sym.topk_idx.copy_(topk.topk_ids)
            sym.topk_weights.copy_(topk.topk_weights)
            y = torch.empty_like(x)
            if trace_enabled:
                if triplet:
                    triplet[1].record()
                tc = time.perf_counter_ns()
            dg.fp8_fp4_mega_moe(
                y,
                *params,
                sym,
                activation_clamp=10.0,
                low_latency=True if rows == 128 else None,
            )
            if trace_enabled:
                te = time.perf_counter_ns()
                if triplet:
                    triplet[2].record()
                trace.append((call_idx, layer, t0, tc, te))
            if first:
                diff, worst = error_metrics(y, reference)
                error = torch.tensor(worst, device=x.device, dtype=torch.float32)
                dist.all_reduce(error, op=dist.ReduceOp.MAX, group=group)
                match = torch.tensor(
                    int(
                        torch.equal(
                            y.view(torch.int16),
                            reference.contiguous().view(torch.int16),
                        )
                    ),
                    device=x.device,
                )
                dist.all_reduce(match, op=dist.ReduceOp.MIN, group=group)
                accepted = error.item() < 5e-6 and bool(match.item())
                stats[layer] = dict(
                    global_diff=diff, max_token_diff=worst, accepted=accepted, hits=0
                )
                print(
                    f"P8 MegaMoE rank={rank} layer={layer} accepted={accepted} worst={error.item():.6g}",
                    flush=True,
                )
                if not accepted:
                    for v, saved in zip(views, backup):
                        v.copy_(saved)
                    params = None
                    module.forward = original
                    return reference
                # module's Parameters continue to own the backing memory of all four views.
            stats[layer]["hits"] += 1
            return y

        module.forward = forward

    for layer in model.model.layers[:40]:
        attach(layer.mlp.experts)

    def report():
        if trace_enabled:
            devices = {}
            for key, ev in events.items():
                idx, lid = key
                if stats[lid]["accepted"]:
                    devices[f"{idx}/{lid}"] = [
                        ev[0].elapsed_time(ev[1]),
                        ev[1].elapsed_time(ev[2]),
                        events[idx, 0][0].elapsed_time(ev[0])
                        if stats[0]["accepted"]
                        else None,
                    ]
            (Path(out) / f"stages-{rank}.json").write_text(
                json.dumps(dict(host_ns=trace, device_ms=devices))
            )
        if len(stats) != 40 or any(
            not v["accepted"] or v["hits"] != 23 for v in stats.values()
        ):
            raise RuntimeError(
                f"Incomplete per-layer benchmark coverage at rank {rank}"
            )
        (Path(out) / f"mega-{rank}.json").write_text(json.dumps(stats, indent=2))

    return report
