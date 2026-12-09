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

"""Ascend eager prefill implementations of the materialized mHC boundary."""

import logging
from functools import lru_cache

import torch
import torch.nn.functional as F


@lru_cache(maxsize=1)
def _recipes_premix_op():
    """Bind the optional Recipes entry for the A5 CANN 9.3 candidate."""
    try:
        from sgl_kernel_npu.operators.utils.cann import detect_cann_version

        release = detect_cann_version()
    except (ImportError, OSError, RuntimeError, ValueError):
        release = getattr(torch.version, "cann", None)
    if not (release or "").startswith("9.3."):
        return None
    try:
        from sgl_kernel_npu._third_party.sgl_cann_recipes_infer import npu_hc_pre_v2
    except (ImportError, OSError):
        logging.getLogger(__name__).warning(
            "A5 prefill boundary mHC: Recipes npu_hc_pre_v2 unavailable; "
            "keeping the existing implementation."
        )
        return None
    logging.getLogger(__name__).info(
        "A5 prefill boundary mHC: using Recipes npu_hc_pre_v2"
    )
    return npu_hc_pre_v2


def try_recipes_premix(hc, x, previous_pre):
    """Collapse with the previous pre, but compute all three new coefficients."""
    cfg = hc.cfg
    if (
        x.shape[1:] != (4, 5120)
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or cfg.mult != 4
        or cfg.sinkhorn_iters != 20
        or previous_pre.shape != x.shape[:2]
        or hc.fn.shape != (24, 4 * 5120)
        or hc.scale.shape != (3,)
        or hc.base.shape != (24,)
        or any(
            t.dtype != torch.float32 or t.device != x.device or not t.is_contiguous()
            for t in (previous_pre, hc.fn, hc.base, hc.scale)
        )
    ):
        return None
    op = _recipes_premix_op()
    if op is None:
        return None
    # Same public Recipes call convention as sgl-kernel-npu's ARCH35
    # cann_recipes_infer_cann920 wrapper; call the packaged 9.3 implementation.
    y, post, comb, pre = op(
        x,
        hc.fn,
        hc.scale,
        hc.base,
        previous_pre,
        hc_mult=cfg.mult,
        hc_sinkhorn_iters=cfg.sinkhorn_iters,
        hc_eps=cfg.eps,
        norm_eps=cfg.rms_eps,
    )
    return y.to(x.dtype), post, comb, pre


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
    weights = pre if pre_mix is None else pre_mix.float()
    # This vector reduction has been checked against CANN for the V4.1 Flash
    # four-stream layout. Other layouts keep the native FP32 sum.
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
