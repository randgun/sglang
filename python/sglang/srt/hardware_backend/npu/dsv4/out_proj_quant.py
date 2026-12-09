"""A5 V4.1 WoA input: inverse RoPE and group-32 quantization in one pass.

Numerical core from AndyLi429's randgun/sglang#94 (668c8cf). That
experiment used 128-row tails; this caller targets full-length prefill.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _inverse_rope_half(
    x_ptr,
    cos_ptr,
    sin_ptr,
    rows,
    cols,
    valid_rows,
    x_base,
):
    mask = valid_rows[:, None]
    x = tl.load(x_ptr + x_base[:, None] + cols[None, :], mask, other=0).to(tl.float32)
    rotary = cols[None, :] >= 448
    partner = tl.load(
        x_ptr + x_base[:, None] + (cols[None, :] ^ 1),
        mask & rotary,
        other=0,
    ).to(tl.float32)
    rope_offset = rows[:, None] * 64 + (cols[None, :] - 448)
    cos = tl.load(cos_ptr + rope_offset, mask & rotary, other=0).to(tl.float32)
    sin = tl.load(sin_ptr + rope_offset, mask & rotary, other=0).to(tl.float32)
    rotated = x * cos + tl.where((cols[None, :] & 1) == 0, -partner, partner) * sin
    # The original rotary kernel writes BF16 before DynamicMxQuant reads it.
    return tl.where(rotary, rotated.to(tl.bfloat16).to(tl.float32), x)


@triton.jit
def _quant_half(x, TILE_M: tl.constexpr):
    blocks = x.reshape(TILE_M, 8, 32)
    # Reducing exponent bits also propagates nonfinite values; a float
    # maximum can otherwise discard a NaN alongside finite lanes.
    exponent = tl.max((blocks.to(tl.int32, bitcast=True) >> 23) & 255, axis=2)
    # DynamicMxQuant scale_alg=0 uses floor(log2(amax)) - 8 for E4M3.
    scale = tl.maximum(exponent - 8, 0)
    inverse = ((254 - scale) << 23).to(tl.float32, bitcast=True)
    normalized = blocks * inverse[:, :, None]
    clamped = tl.where(
        tl.abs(normalized) > 448.0, tl.clamp(normalized, -448.0, 448.0), normalized
    )
    nan = tl.full((), float("nan"), tl.float32)
    payload = tl.where(exponent[:, :, None] == 255, nan, clamped)
    return payload.reshape(TILE_M, 256), tl.where(exponent == 255, 255, scale)


@triton.jit
def _dsv41_inverse_rope_mxfp8_mn_major(
    x_ptr,
    cos_ptr,
    sin_ptr,
    q_ptr,
    scale_ptr,
    num_tokens,
    x_stride_t,
    x_stride_h,
    HEADS: tl.constexpr,
    TILE_M: tl.constexpr,
):
    m = tl.program_id(0) * TILE_M + tl.arange(0, TILE_M)
    head = tl.program_id(1)
    valid_m = m < num_tokens
    lane = tl.arange(0, 256)
    cols = lane + lane // 32 * 32
    x_base = m * x_stride_t + head * x_stride_h
    even = _inverse_rope_half(x_ptr, cos_ptr, sin_ptr, m, cols, valid_m, x_base)
    odd = _inverse_rope_half(x_ptr, cos_ptr, sin_ptr, m, cols + 32, valid_m, x_base)
    q_even, s_even = _quant_half(even, TILE_M)
    q_odd, s_odd = _quant_half(odd, TILE_M)
    q_base = (m * HEADS + head) * 512
    tl.store(q_ptr + q_base[:, None] + cols[None, :], q_even, valid_m[:, None])
    tl.store(q_ptr + q_base[:, None] + cols[None, :] + 32, q_odd, valid_m[:, None])
    sf_idx = (head * 8 + tl.arange(0, 8)[None, :]) * num_tokens + m[:, None]
    packed = (s_even | (s_odd << 8)).to(tl.int16)
    tl.store(scale_ptr + sf_idx, packed, valid_m[:, None])


def inverse_rope_mxfp8_mn_major(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_groups: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16 [T,H,512] with already sign-adjusted inverse RoPE tables."""
    tokens, heads, _ = x.shape
    group_width = heads // num_groups * 512
    payload = torch.empty(
        (tokens, num_groups, group_width), device=x.device, dtype=torch.float8_e4m3fn
    )
    blocks = group_width // 64
    scales = torch.empty_strided(
        (tokens, num_groups, blocks),
        (1, blocks * tokens, tokens),
        device=x.device,
        dtype=torch.int16,
    )
    # A 16-row tile exceeded the Ascend 950 UB budget during BiSheng lowering.
    tile_m = 8
    _dsv41_inverse_rope_mxfp8_mn_major[(triton.cdiv(tokens, tile_m), heads)](
        x,
        cos,
        sin,
        payload,
        scales,
        tokens,
        x.stride(0),
        x.stride(1),
        heads,
        tile_m,
        num_warps=1,
    )
    return payload, scales
