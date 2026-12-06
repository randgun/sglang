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

"""Bound the weighted residual reduction in the sgl-kernel-npu eager reference."""

import torch
import torch.nn.functional as F


def mhc_pre_with_bounded_premix(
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
    """Preserve native FP32 statistics and limit the workspace for the output mix."""
    if x.ndim != 3 or x.shape[1] != hc_mult:
        raise ValueError("x must be [tokens, hc_mult, hidden]")
    if sinkhorn_iters < 1:
        raise ValueError("sinkhorn_iters must be positive")
    if pre_mix.shape != x.shape[:-1] or pre_mix.dtype != torch.float32:
        raise ValueError("pre_mix must be fp32 with shape x.shape[:-1]")
    flat = x.flatten(1).float()
    mixes = F.linear(flat, fn.float()) * torch.rsqrt(
        flat.square().mean(-1, keepdim=True) + rms_norm_eps
    )
    del flat
    n = hc_mult
    pre = torch.sigmoid(mixes[:, :n] * scale[0] + base[:n]) + hc_eps
    post = 2 * torch.sigmoid(mixes[:, n : 2 * n] * scale[1] + base[n : 2 * n])
    comb = (mixes[:, 2 * n :] * scale[2] + base[2 * n :]).reshape(-1, n, n)
    comb = comb.softmax(-1) + hc_eps
    comb = comb / (comb.sum(-2, keepdim=True) + hc_eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(-2, keepdim=True) + hc_eps)
    tile_rows = 4096
    y = x.new_empty((x.shape[0], x.shape[-1]))
    for start in range(0, x.shape[0], tile_rows):
        tile = slice(start, start + tile_rows)
        y[tile].copy_(
            (x[tile].float() * pre_mix[tile].unsqueeze(-1)).sum(1).to(x.dtype)
        )
    return y, post.float(), comb.float(), pre.float()
