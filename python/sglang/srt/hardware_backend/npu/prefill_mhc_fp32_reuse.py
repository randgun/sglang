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

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.dsv4.decode_diagnostics import (
    decode_fast_path_enabled,
)


def mhc_pre_reuse_fp32(
    x: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    hc_mult: int,
    sinkhorn_iters: int,
    hc_eps: float,
    rms_norm_eps: float,
    pre_mix: torch.Tensor | None,
    *,
    fused_sinkhorn: bool = False,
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
    if fused_sinkhorn:
        from tile_kernels.mhc.sinkhorn_kernel import mhc_sinkhorn_fwd

        # Includes row softmax + eps, the first column normalization, and
        # the remaining row/column pairs. The iteration count is unchanged.
        normalized = torch.empty_like(comb)
        mhc_sinkhorn_fwd(comb, normalized, sinkhorn_iters, hc_eps)
        comb = normalized
    else:
        comb = comb.softmax(-1) + hc_eps
        comb = comb / (comb.sum(-2, keepdim=True) + hc_eps)
        for _ in range(sinkhorn_iters - 1):
            comb = comb / (comb.sum(-1, keepdim=True) + hc_eps)
            comb = comb / (comb.sum(-2, keepdim=True) + hc_eps)
    weights = pre if pre_mix is None else pre_mix.float()
    # This vector reduction has been checked against CANN for the V4.1 Flash
    # four-stream layout. Other layouts keep the native FP32 sum.
    if x.shape[1:] == (4, 5120) and (
        not fused_sinkhorn
        or (
            envs.SGLANG_NPU_DSV41_DECODE_POSTOPS.get()
            and decode_fast_path_enabled(envs.SGLANG_NPU_DSV41_DECODE_FUSED_PREMIX)
        )
    ):
        from sglang.srt.hardware_backend.npu.prefill_mhc_premix_kernel import (
            prefill_mhc_premix,
        )

        y = prefill_mhc_premix(x, weights)
    elif fused_sinkhorn:
        y = (x.float() * weights.unsqueeze(-1)).sum(1).to(x.dtype)
    else:
        flat.copy_(x.flatten(1))
        weighted = flat.view_as(x)
        weighted.mul_(weights.unsqueeze(-1))
        y = weighted.sum(1).to(x.dtype)
    return y, post.float(), comb.float(), pre.float()
