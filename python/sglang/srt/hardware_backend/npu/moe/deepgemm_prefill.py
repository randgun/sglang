# SPDX-License-Identifier: Apache-2.0
"""DeepGEMM-Ascend weight packing and execution for routed FP4 Prefill."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher.ascend_ops import _MegaMoEState


@lru_cache(maxsize=1)
def get_deepgemm_ascend():
    """Resolve the optional Ascend provider only when it is requested."""
    try:
        import deep_gemm
        from deep_gemm.mega import inference
    except ImportError as exc:
        raise RuntimeError("Install DeepGEMM-Ascend for AscendOps DeepGEMM") from exc
    if (
        getattr(deep_gemm, "SymmBuffer", None)
        is not getattr(inference, "SymmBuffer", None)
        or not callable(getattr(deep_gemm, "SymmBuffer", None))
        or not callable(getattr(deep_gemm, "transform_weights_for_mega_moe", None))
        or not callable(getattr(deep_gemm, "fp8_fp4_mega_moe", None))
    ):
        raise RuntimeError("The installed DeepGEMM lacks the Ascend MegaMoE API")
    return deep_gemm


def _expert_pair(
    layer: torch.nn.Module, prefix: str
) -> tuple[torch.nn.Parameter, torch.nn.Parameter]:
    return getattr(layer, f"{prefix}_weight"), getattr(
        layer, f"{prefix}_weight_scale_inv"
    )


def prepare_deepgemm_prefill_weights(layer: torch.nn.Module, *, up_first: bool) -> None:
    """Pack checkpoint bytes directly, without retaining a second weight layout."""
    if up_first:
        raise ValueError("DeepGEMM Prefill requires gate-first FP4 checkpoint weights")
    if getattr(layer, "_deepgemm_prefill_weights_ready", False):
        raise RuntimeError("DeepGEMM Prefill weights can only be packed once")
    gate_up = _expert_pair(layer, "w13")
    down = _expert_pair(layer, "w2")
    for weight, scale in (gate_up, down):
        if (
            weight.ndim != 3
            or weight.dtype != torch.uint8
            or scale.dtype != torch.uint8
            or weight.device != scale.device
            or scale.shape[:-1] != weight.shape[:-1]
            or weight.shape[-1] != scale.shape[-1] * 16
            or scale.shape[-1] % 2
        ):
            raise ValueError("Invalid packed FP4 weights or block-32 E8M0 scales")

    def as_vendor_pair(pair):
        weight, scale = pair
        return (
            weight.detach().contiguous().view(torch.int8),
            scale.detach().contiguous().view(torch.int16),
        )

    l1, l2 = get_deepgemm_ascend().transform_weights_for_mega_moe(
        as_vendor_pair(gate_up), as_vendor_pair(down)
    )
    for original, packed in ((gate_up, l1), (down, l2)):
        for param, tensor in zip(original, packed, strict=True):
            param.data = tensor
    layer._deepgemm_prefill_weights_ready = True
    layer._derived_weight_cache_error = (
        "Online weight updates are unsupported for packed Ascend DeepGEMM weights. "
        "Restart the Prefill worker to load a different checkpoint."
    )


def _stage_tile(x, topk_ids, topk_weights, sym_buffer) -> None:
    rows = x.shape[0]
    if rows:
        quant, scales = torch.ops.npu.npu_dynamic_mx_quant(
            x.contiguous(),
            axis=1,
            round_mode="rint",
            dst_type=torch.float8_e4m3fn,
            block_size=32,
            scale_alg=None,
        )
        sym_buffer.x[:rows].copy_(quant)
        scale_dst = sym_buffer.x_sf[:rows]
        scale_dst.copy_(scales.contiguous().view(scale_dst.dtype).view_as(scale_dst))
        # MegaGate may already have written these rows in place.
        if topk_ids.data_ptr() != sym_buffer.topk_idx.data_ptr():
            sym_buffer.topk_idx[:rows].copy_(topk_ids)
        if topk_weights.data_ptr() != sym_buffer.topk_weights.data_ptr():
            sym_buffer.topk_weights[:rows].copy_(topk_weights)
    else:
        # A rank with no local tokens must still serve remote expert traffic.
        sym_buffer.x[:1].zero_()
        sym_buffer.x_sf[:1].zero_()
        sym_buffer.topk_idx[:1].fill_(-1)
        sym_buffer.topk_weights[:1].zero_()


def allocate_secondary_workspace(primary):
    """Create a separate vendor registration with the primary's geometry."""
    # Allocation is collective. Invoke this before launching tiles, when all
    # ranks in the group have selected the same number of workspaces.
    secondary = get_deepgemm_ascend().SymmBuffer(
        primary.group,
        num_experts=primary.num_experts,
        num_max_tokens_per_rank=primary.num_max_tokens_per_rank,
        num_topk=primary.num_topk,
        hidden=primary.hidden,
        intermediate_hidden=primary.intermediate_hidden,
        num_shared_experts=primary.num_shared_experts,
    )
    primary_start = primary.buffer.data_ptr()
    secondary_start = secondary.buffer.data_ptr()
    if (
        primary_start < secondary_start + secondary.num_bytes
        and secondary_start < primary_start + primary.num_bytes
    ):
        raise RuntimeError("DeepGEMM Prefill workspaces overlap")
    logging.getLogger(__name__).info(
        "DeepGEMM Prefill registered a second workspace (%d bytes)",
        secondary.num_bytes,
    )
    return secondary


def run_deepgemm_mega_moe(
    x: torch.Tensor,
    config: MoeRunnerConfig,
    state: _MegaMoEState,
    sym_buffer,
    *,
    secondary_workspace=None,
) -> torch.Tensor:
    rows = x.shape[0]
    if x.dtype != torch.bfloat16 or x.shape != (rows, config.hidden_size):
        raise ValueError("DeepGEMM Prefill requires token-major BF16 activations")
    output = x.new_empty((max(rows, 1), config.hidden_size))
    mega_moe = get_deepgemm_ascend().fp8_fp4_mega_moe
    layer = config.layer
    gate_up = (layer.w13_weight, layer.w13_weight_scale_inv)
    down = (layer.w2_weight, layer.w2_weight_scale_inv)

    def run_tile(activations, ids, weights, out, workspace) -> None:
        _stage_tile(activations, ids, weights, workspace)
        mega_moe(
            out,
            gate_up,
            down,
            workspace,
            activation_clamp=config.swiglu_limit,
            low_latency=state.low_latency,
        )

    if state.tile_count == 1:
        run_tile(x, state.topk_ids, state.topk_weights, output, sym_buffer)
        return output if rows else output[:0]

    workspaces = (
        (sym_buffer, secondary_workspace)
        if secondary_workspace is not None
        else (sym_buffer,)
    )
    workspace_count = len(workspaces)
    stream = torch.npu.current_stream(x.device)
    rows_per_tile = state.buffer_capacity
    idle_output = None
    for first_tile in range(0, state.tile_count, workspace_count):
        # Each workspace gets one launch before the group-wide fence.
        for tile, workspace in zip(range(first_tile, state.tile_count), workspaces):
            start = tile * rows_per_tile
            if start < rows:
                part = slice(start, start + rows_per_tile)
                run_tile(
                    x[part],
                    state.topk_ids[part],
                    state.topk_weights[part],
                    output[part],
                    workspace,
                )
            else:
                # Idle ranks still serve peer experts. Reuse a sentinel output
                # and an empty activation view for all remaining calls.
                if idle_output is None:
                    idle_output = (
                        output if rows == 0 else x.new_empty((1, config.hidden_size))
                    )
                    empty_x = x[:0] if rows else x
                run_tile(
                    empty_x, state.topk_ids, state.topk_weights, idle_output, workspace
                )
        # Finish local device work before announcing completion to peers.
        # This also fences the final (possibly unpaired) tile before the next layer.
        stream.synchronize()
        dist.barrier(group=state.tile_cpu_group)
    return output if rows else output[:0]
