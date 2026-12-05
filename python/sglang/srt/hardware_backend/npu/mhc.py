# SPDX-License-Identifier: Apache-2.0
"""Ascend pre-mix bindings for DeepSeek V4.1 hyper-connections."""

from collections.abc import Callable
from functools import lru_cache

import torch


_CANN930_RECIPES = "cann_recipes_infer_cann930"


def _is_cann_93() -> bool:
    try:
        from sgl_kernel_npu.operators.utils.cann import detect_cann_version

        version = detect_cann_version()
    except (ImportError, OSError, RuntimeError, ValueError):
        # Prefer the active SDK. Older detectors can reject a beta suffix in
        # version.cfg, leaving the torch build version as our only hint.
        version = getattr(torch.version, "cann", None) or ""
    return version.startswith("9.3.")


def _bind_cann930_recipes() -> Callable:
    from sgl_kernel_npu._third_party.sgl_cann_recipes_infer import npu_hc_pre_v2

    def premix(hc, x, previous_pre):
        cfg = hc.cfg
        y, post, comb, pre = npu_hc_pre_v2(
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
        # Residual activations follow x.dtype. Keep the mixing coefficients
        # in the precision returned by the kernel for the next sublayer.
        return y.to(x.dtype), post, comb, pre

    return premix


@lru_cache(maxsize=1)
def resolve_premix(override: str | None, select_default: Callable[[], str]) -> Callable:
    """Bind the mHC pre-mix calling convention once per worker configuration."""
    impl = override or select_default()
    if impl == _CANN930_RECIPES:
        return _bind_cann930_recipes()
    # Only try the 9.3 Recipes binding when automatic selection found no
    # fused op. Some 9.3 packages omit it, so check the import as well.
    if not override and impl in ("auto", "torch_native") and _is_cann_93():
        try:
            return _bind_cann930_recipes()
        except ImportError:
            impl = "torch_native"

    from sgl_kernel_npu.operators.hyper_conn import mhc_pre_dpskv4

    def registered(hc, x, previous_pre):
        cfg = hc.cfg
        return mhc_pre_dpskv4(
            x,
            hc.fn,
            hc.scale,
            hc.base,
            cfg.mult,
            cfg.sinkhorn_iters,
            cfg.eps,
            cfg.rms_eps,
            pre_mix=previous_pre,
            return_pre=True,
            impl=impl,
        )

    return registered
