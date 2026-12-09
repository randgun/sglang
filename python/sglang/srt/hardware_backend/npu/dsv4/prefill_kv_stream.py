# SPDX-License-Identifier: Apache-2.0
"""Overlap head-1 KV vector operations with the full-length Q-B projection."""

from functools import lru_cache

import torch

from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE


@lru_cache(maxsize=None)
def kv_stream(device_index):
    # Create once, after worker device selection and outside graph capture.
    return torch.npu.Stream(device=device_index)


def prepare_kv(attn, x, qkv_a, mx_input, batch, positions):
    # Keep both GEMMs on the original stream: their provider can reuse a
    # mutable workspace. Only norm + partial RoPE run on the auxiliary stream.
    if qkv_a is not None:
        projected = qkv_a[..., attn.q_lora_rank :]
    elif mx_input is not None:
        projected = attn._project_native_mx_activation(attn.wkv, mx_input)
    else:
        projected, _ = attn.wkv(x)
    cos, sin = attn._get_npu_rope_position_cache(
        batch, positions, projected.dtype, inverse=False
    )
    main = torch.npu.current_stream(x.device)
    aux = attn._prefill_kv_stream
    aux.wait_stream(main)
    with torch.npu.stream(aux):
        kv = attn.kv_norm(projected)
        Dsv4NpuRoPE.apply_rotary_mul_inplace(
            kv.unsqueeze(1), None, cos, sin, qk_nope_dim=attn.qk_nope_head_dim
        )
        for tensor in (projected, cos, sin):
            tensor.record_stream(aux)
    kv.record_stream(main)
    return kv, cos, sin
