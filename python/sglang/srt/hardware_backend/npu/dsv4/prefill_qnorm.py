# SPDX-License-Identifier: Apache-2.0
"""Fused BF16 RMSNorm and OCP MXFP8 for the 1280-wide A5 Q-B input.

Based on the OCP grouping in randgun/sglang#68. The vLLM TileKernels
round-up-scale variant is not interchangeable with the CANN linear's
default scale algorithm. Round to BF16 *before* finding the block maxima.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_mx(X, W, Y, Q, S, stride, eps: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 2048)
    x = tl.load(X + row * stride + col, mask=col < K, other=0).to(tl.float32)
    w = tl.load(W + col, mask=col < K, other=0).to(tl.float32)
    y = (x * tl.rsqrt(tl.sum(x * x, axis=0) / K + eps) * w).to(tl.bfloat16)
    tl.store(Y + row * K + col, y, mask=col < K)

    groups = tl.reshape(y, (64, 32))
    # Reduce exponent bits instead of FP absmax: NaN must poison the entire
    # 32-lane block, even when there are finite values in the same block.
    exponent = tl.max((groups.to(tl.uint16, bitcast=True) >> 7) & 255, axis=1).to(tl.int32)
    # E4M3 Emax=8; E8M0 biased exponent, including byte 0 for zero blocks.
    byte = tl.maximum(exponent - 8, 0)
    inv = ((254 - byte) << 23).to(tl.float32, bitcast=True)
    quant = tl.clamp(groups.to(tl.float32) * inv[:, None], -448.0, 448.0)
    payload = quant.to(Q.dtype.element_ty).to(tl.uint8, bitcast=True)
    payload = tl.where(exponent[:, None] == 255, 0x7F, payload)
    q_bytes = Q.to(tl.pointer_type(tl.uint8))
    tl.store(q_bytes + row * K + col, tl.reshape(payload, (2048,)), mask=col < K)
    g = tl.arange(0, 64)
    tl.store(S + row * (K // 32) + g, tl.where(exponent == 255, 255, byte), mask=g < K // 32)


def rmsnorm_mx(x, weight, eps):
    rows, width = x.shape
    assert width == 1280 and x.stride(-1) == weight.stride(0) == 1
    y = torch.empty((rows, width), device=x.device, dtype=torch.bfloat16)
    q = torch.empty_like(y, dtype=torch.float8_e4m3fn)
    s = torch.empty((rows, width // 64, 2), device=x.device, dtype=torch.uint8)
    _rmsnorm_mx[(rows,)](x, weight, y, q, s, x.stride(0), eps, width)
    return y, q, s
