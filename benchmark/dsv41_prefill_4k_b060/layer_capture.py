"""One routed-layer measurement, from BF16 + selected routes to combined BF16."""

import os
import time

import torch
import torch.distributed as dist


def layer_id():
    value = int(os.environ["P8_CAPTURE_ROUTED_LAYER"])
    if not 0 <= value < 20:
        raise ValueError("Select a 4096-row layer (0..19)")
    return value


def save_tensor_file(data, file):
    temporary = file.with_suffix(".part")
    torch.save(data, temporary)
    temporary.replace(file)


def install_weight_capture(out, rank):
    from sglang.srt.hardware_backend.npu.quantization.fp4_moe_methods import (
        NPUW4A8MXFP4FusedMoEMethod,
    )

    original = NPUW4A8MXFP4FusedMoEMethod.process_weights_after_loading

    def before_repack(method, module):
        if module.layer_id == layer_id() and module.w13_weight.shape[0] == 52:
            file = out / f"weights-{rank}.pt"
            if file.exists():
                raise RuntimeError(f"Duplicate layer capture: {file}")
            names = (
                "w13_weight",
                "w2_weight",
                "w13_weight_scale_inv",
                "w2_weight_scale_inv",
            )
            raw = {
                name: getattr(module, name).detach().cpu().contiguous()
                for name in names
            }
            if any(t.dtype != torch.uint8 for t in raw.values()) or getattr(
                method, "load_up_proj_weight_first", False
            ):
                raise ValueError("Expected gate-first packed FP4 and raw E8M0")
            save_tensor_file(dict(rank=rank, layer=module.layer_id, **raw), file)
        return original(method, module)

    NPUW4A8MXFP4FusedMoEMethod.process_weights_after_loading = before_repack


def timed_calls(call):
    if dist.get_world_size() != 8:
        raise ValueError("EP8 required")
    for _ in range(5):
        call()
    windows = []
    for _ in range(15):
        torch.npu.synchronize()
        dist.barrier()
        torch.npu.synchronize()
        start = time.monotonic_ns()
        result = call()
        torch.npu.synchronize()
        windows.append([start, time.monotonic_ns()])
    return result, windows


def capture_next_forward(scheduler, out, rank):
    model = scheduler.tp_worker.model_runner.model
    experts = model.model.layers[layer_id()].mlp.experts
    original = experts.forward

    def measure(hidden_states, topk_output, *args, **kwargs):
        experts.forward = original
        if args or any(v is not None for v in kwargs.values()):
            raise ValueError("Unexpected prequantized routed input")
        ids, weights = topk_output.topk_ids, topk_output.topk_weights
        if (
            hidden_states.dtype != torch.bfloat16
            or hidden_states.shape != (4096, 5120)
            or ids.shape != (4096, 6)
        ):
            raise ValueError("Unexpected sampled MoE inputs")
        x = hidden_states.detach().cpu()
        ids_cpu = ids.detach().cpu()
        weights_cpu = weights.detach().cpu()
        if (
            not (0 <= ids_cpu.min() <= ids_cpu.max() < 416)
            or not torch.isfinite(weights_cpu).all()
        ):
            raise ValueError("Invalid physical routing")
        y, windows = timed_calls(lambda: original(hidden_states, topk_output))
        if (
            not torch.equal(hidden_states.cpu(), x)
            or not torch.equal(ids.cpu(), ids_cpu)
            or not torch.equal(weights.cpu(), weights_cpu)
        ):
            raise ValueError("Input modified during repeated layer replay")
        if (
            y.dtype != torch.bfloat16
            or y.shape != x.shape
            or not torch.isfinite(y).all()
        ):
            raise ValueError("Invalid DeepEP reference output")
        if not (out / f"weights-{rank}.pt").is_file():
            raise RuntimeError("Missing pre-NZ expert weights")
        save_tensor_file(
            dict(
                rank=rank,
                layer=layer_id(),
                x=x,
                ids=ids_cpu,
                weights=weights_cpu,
                y=y.detach().cpu(),
                clamp=experts.moe_runner_config.swiglu_limit,
                windows=windows,
            ),
            out / f"case-{rank}.pt",
        )
        return y

    experts.forward = measure
