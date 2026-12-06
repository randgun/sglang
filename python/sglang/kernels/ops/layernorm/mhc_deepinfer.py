"""DeepInfer implementation of the mHC "pre" step, replacing ``mhc_pre_dpskv4``.

This is the implementation used by the NPU model path
(``deepseek_v4_mhc._npu_combine_premix``); sglang's fused CANN kernel is no longer
called there.  DeepInfer splits the same math into four kernels:

    mhc_pre_norm_fn      (1) ``fn @ x^T`` and (2) the ``rsqrt(mean(x^2) + eps)`` scaling
                             -> ``mixes [T, m*(m+2)]`` in fp32
    mhc_pre_split_mixes  (3) ``pre  = sigmoid(z * scale[0] + base) + eps``
                         (4) ``post = 2 * sigmoid(z * scale[1] + base)``
                         (5) the ``comb`` matrix ``z * scale[2] + base``
    sinkhorn_normalize   (6) softmax + the alternating row/column normalisation
    mhc_pre_apply_mix    (7) ``y = sum_c pre[c] * x[c]``

``mhc_pre_deepinfer`` exposes those behind the exact signature and return contract of
``mhc_pre_dpskv4`` (``(y, post, comb[, pre])`` with fp32 coefficients).

The DeepInfer package must be importable in the same process; when it is not, a
checkout pointed at by ``DEEPINFER_ROOT`` is loaded file-by-file (so the package
``__init__`` chain is not required).  There is no fallback to the fused CANN kernel:
a missing dependency raises instead of silently changing the numerics.

Numerics: the split between ``mhc_pre_split_mixes`` and ``sinkhorn_normalize`` is where
DeepInfer's decomposition can differ from sglang's fused kernel (which applies the
softmax and the first column normalisation itself).  Validate against the fused kernel
when comparing outputs; a mismatch shows up as a ``comb`` difference, not as a wrong
``y`` shape.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
from pathlib import Path
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)

# sglang's fused kernel multiplies the post coefficients by this constant
# (deepseek_v4_mhc.py: MHC_POST_MULT_VALUE).
MHC_POST_MULT_VALUE = 2.0

_MHC_OPS: Any | None = None
_MHC_OPS_SOURCE = ""
_NORM_FN_MODE: Optional[str] = None  # "flat" ([T, m, H]) or "batched" ([1, T, m, H])


def _load_mhc_ops() -> Any:
    """Import DeepInfer's ``mhc_ops`` module once, by package name or by file path."""
    global _MHC_OPS, _MHC_OPS_SOURCE
    if _MHC_OPS is not None:
        return _MHC_OPS

    try:
        from deepinfer.model_executor.models.v4_modules import mhc_ops

        _MHC_OPS, _MHC_OPS_SOURCE = mhc_ops, "deepinfer.mhc_ops"
        return _MHC_OPS
    except Exception as error:  # noqa: BLE001 - fall back to the file route
        package_error = f"{type(error).__name__}: {error}"

    root = os.environ.get("DEEPINFER_ROOT", "")
    path = Path(root).expanduser() / "deepinfer/model_executor/models/v4_modules/mhc_ops.py" if root else None
    if path is None or not path.is_file():
        raise RuntimeError(
            "cannot import deepinfer.mhc_ops "
            f"({package_error}); set DEEPINFER_ROOT to the DeepInfer checkout root"
        )

    sys.path.insert(0, str(path.parents[4]))  # parents[4] is the root that holds `deepinfer/`
    spec = importlib.util.spec_from_file_location("_deepinfer_mhc_ops", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot create an import spec for {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _MHC_OPS, _MHC_OPS_SOURCE = module, f"file:{path}"
    logger.info("mHC pre: loaded DeepInfer operators from %s", path)
    return _MHC_OPS


def _norm_fn(x: torch.Tensor, fn: torch.Tensor, eps: float) -> torch.Tensor:
    """``mhc_pre_norm_fn`` -> ``mixes [T, m3]``, resolving the batch-dim convention once."""
    global _NORM_FN_MODE
    ops = _load_mhc_ops()
    num_mix = int(fn.shape[0])

    if _NORM_FN_MODE == "batched":
        return ops.mhc_pre_norm_fn(x.unsqueeze(0), fn, None, eps).reshape(-1, num_mix)
    if _NORM_FN_MODE == "flat":
        return ops.mhc_pre_norm_fn(x, fn, None, eps).reshape(-1, num_mix)

    try:
        out = ops.mhc_pre_norm_fn(x, fn, None, eps)
        _NORM_FN_MODE = "flat"
    except Exception:  # noqa: BLE001 - production passes the leading batch dim
        out = ops.mhc_pre_norm_fn(x.unsqueeze(0), fn, None, eps)
        _NORM_FN_MODE = "batched"
        logger.info("mHC pre: mhc_pre_norm_fn needs a leading batch dim; unsqueezing")
    return out.reshape(-1, num_mix)


def mhc_pre_deepinfer(
    x: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    hc_mult: int,
    sinkhorn_iters: int,
    hc_eps: float,
    rms_norm_eps: float,
    *,
    pre_mix: Optional[torch.Tensor] = None,
    return_pre: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Drop-in replacement for ``mhc_pre_dpskv4`` (same arguments and outputs).

    ``x`` is ``[T, hc_mult, H]`` bf16 and ``fn`` is ``[hc_mult*(hc_mult+2), hc_mult*H]``
    fp32.  Returns ``(y, post, comb)``, or ``(y, post, comb, pre)`` when ``return_pre``
    is set: ``y [T, H]`` in ``x``'s dtype, the coefficients fp32 as ``[T, hc_mult]`` /
    ``[T, hc_mult, hc_mult]``.
    """
    ops = _load_mhc_ops()
    tokens = x.shape[0]

    if tokens == 0:
        empty = x.new_empty((0, hc_mult), dtype=torch.float32)
        empty_comb = x.new_empty((0, hc_mult, hc_mult), dtype=torch.float32)
        outputs = (x[:, 0, :], empty, empty_comb)
        return (*outputs, empty) if return_pre else outputs

    mixes = _norm_fn(x, fn, rms_norm_eps)  # [T, m3] fp32
    pre_raw, post_raw, comb_raw = ops.mhc_pre_split_mixes(
        mixes.unsqueeze(0),  # the kernel takes [1, T, m3]
        scale,
        base,
        hc_mult,
        MHC_POST_MULT_VALUE,
        hc_eps,
    )
    comb_raw = ops.sinkhorn_normalize(comb_raw, sinkhorn_iters, hc_eps)

    pre = pre_raw.reshape(tokens, hc_mult)
    post = post_raw.reshape(tokens, hc_mult)
    comb = comb_raw.reshape(tokens, hc_mult, hc_mult)

    weights = pre if pre_mix is None else pre_mix.float()
    y = ops.mhc_pre_apply_mix(x, weights.unsqueeze(-1))
    return (y, post, comb, pre) if return_pre else (y, post, comb)
