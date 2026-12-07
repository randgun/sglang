# MIT License
#
# Copyright (c) 2025 sgl-project
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Reuse the sgl-kernel-npu eager reference FP32 workspace."""

import torch
import torch.nn.functional as F


def mhc_pre_reuse_fp32(
    x: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    hc_mult: int,
    sinkhorn_iters: int,
    hc_eps: float,
    rms_norm_eps: float,
    pre_mix: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Preserve the full GEMM and the native FP32 reduction order."""
    # The caller passes contiguous BF16 so this cast owns its storage.
    flat = x.flatten(1).float()
    mixes = F.linear(flat, fn.float())
    # The same stream has already consumed flat for the projection.
    flat.square_()
    mixes = mixes * torch.rsqrt(flat.mean(-1, keepdim=True) + rms_norm_eps)
    n = hc_mult
    pre = torch.sigmoid(mixes[:, :n] * scale[0] + base[:n]) + hc_eps
    post = 2 * torch.sigmoid(mixes[:, n : 2 * n] * scale[1] + base[n : 2 * n])
    comb = (mixes[:, 2 * n :] * scale[2] + base[2 * n :]).reshape(-1, n, n)
    comb = comb.softmax(-1) + hc_eps
    comb = comb / (comb.sum(-2, keepdim=True) + hc_eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(-2, keepdim=True) + hc_eps)
    # Mix with the previous sublayer's coefficients. Return the new pre-mix
    # to the next sublayer along with the post and combine coefficients.
    weights = pre_mix.float()
    # The fused sum matches CANN's FP32 reduction order for the V4.1 Flash
    # residual layout (four mHC streams, 5120 hidden elements per stream).
    if x.shape[1:] == (4, 5120):
        from sglang.srt.hardware_backend.npu.prefill_mhc_premix_kernel import (
            prefill_mhc_premix,
        )

        y = prefill_mhc_premix(x, weights)
    else:
        flat.copy_(x.flatten(1))
        weighted = flat.view_as(x)
        weighted.mul_(weights.unsqueeze(-1))
        y = weighted.sum(1).to(x.dtype)
    return y, post.float(), comb.float(), pre.float()
