# SPDX-License-Identifier: Apache-2.0
"""Ascend 950 prefill: share native K32 activations, not projection weights."""

import torch

from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
    npu_mxfp8_matmul_from_activation,
    npu_w8a8_mxfp8_linear,
)
from sglang.srt.layers.linear import ColumnParallelLinear, ReplicatedLinear
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod


def _native_k32(linear, kind):
    method = linear.quant_method
    return (
        type(linear) is kind
        and type(method) is Fp8LinearMethod
        and method.block_quant
        and not method.use_marlin
        and not method.use_mxfp8
        and not method.use_npu_block_fp8
        and not (method.block_fp8_as_mxfp8 and linear.block_fp8_mxfp8_ready)
        and method.w8a8_block_fp8_linear is npu_w8a8_mxfp8_linear
        and linear.weight.dtype == torch.float8_e4m3fn
        and linear.bias is None
        and not getattr(linear, "mxfp8_tp_padding", None)
        and not linear._forward_hooks
        and not linear._forward_pre_hooks
    )


def prepare_qb(layer, raw, *, fuse_norm, share_index):
    """Return (BF16 normalized Q, main Q-B, optional index Q-B), or decline."""
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
    from sglang.srt.layers.quantization.mxfp8_input import batch_invariant_or_deterministic

    main = layer.wq_b
    if (
        not is_npu_arch35()
        or layer.attn_tp_size != 1
        or raw.ndim != 2
        or raw.shape[1] != 1280
        or not raw.shape[0]
        or raw.stride(-1) != 1
        or raw.dtype != torch.bfloat16
        or layer.q_norm.weight.dtype != torch.bfloat16
        or layer.q_norm.weight.shape != (raw.shape[1],)
        or layer.q_norm.weight.stride(0) != 1
        or main.gather_output
        or torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks
        or layer.q_norm._forward_hooks
        or layer.q_norm._forward_pre_hooks
        or torch.are_deterministic_algorithms_enabled()
        or batch_invariant_or_deterministic()
        or not _native_k32(main, ColumnParallelLinear)
    ):
        return None
    share_index = (
        share_index
        and layer.indexer is not None
        and _native_k32(layer.indexer.wq_b, ReplicatedLinear)
    )
    if not (share_index or fuse_norm):
        return None

    if fuse_norm:
        from sglang.srt.hardware_backend.npu.dsv4.prefill_qnorm import rmsnorm_mx

        normed, values, scales = rmsnorm_mx(
            raw, layer.q_norm.weight, layer.q_norm.variance_epsilon
        )
    else:
        normed = layer.q_norm(raw)
        values, scales = torch.ops.npu.npu_dynamic_mx_quant(
            normed.contiguous(), dst_type=torch.float8_e4m3fn
        )

    def project(linear):
        return npu_mxfp8_matmul_from_activation(
            values, scales, linear.weight, linear.weight_scale_inv, normed.dtype
        )

    q = project(main)
    # Reuse ONLY the native MXFP8 input. Leave the indexer's BF16 GEMM output,
    # BF16 RoPE, OCP FP4 quantization and head-weight rounding unchanged.
    index_q = project(layer.indexer.wq_b) if share_index else None
    return normed, q, index_q
