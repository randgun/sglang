"""Row-wise top-k of a score matrix, resolved once per platform."""

from __future__ import annotations

from functools import cache

import torch

from sglang._lazy_import import LazyImport
from sglang.srt.utils import is_flashinfer_available

if is_flashinfer_available():
    # Resolved on first call, like the renorm kernels.
    _flashinfer_top_k = LazyImport("flashinfer", "top_k")
else:
    _flashinfer_top_k = None


def radix_topk(scores: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``k`` largest values of each row of ``scores`` and their int64 ids,
    sorted descending.

    FlashInfer's radix select reads each row once and is several times faster
    than ``torch.topk`` on a large vocabulary. It runs in deterministic mode:
    when values tie at the k-th place, which of the tied ids are returned is
    fixed for a given input, but it may differ from ``torch.topk``'s choice.
    Compatible NPU score matrices use DeepSelect. Other inputs use
    ``torch.topk`` when no accelerated implementation applies.
    """
    if _flashinfer_top_k is not None and scores.is_cuda:
        # FlashInfer only reads dense rows.
        return _flashinfer_top_k(
            scores.contiguous(), k, sorted=True, deterministic=True
        )
    if scores.device.type == "npu":
        return _npu_topk(scores, k)
    return torch.topk(scores, k, dim=-1)


@cache
def _get_npu_deep_select():
    try:
        import deep_select
    except ImportError:
        return None
    return deep_select


def _npu_topk(scores: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    # Ascend DeepSelect supports sorted int64 output for FP32 score matrices.
    if scores.dtype != torch.float32 or scores.ndim != 2 or scores.numel() == 0:
        return torch.topk(scores, k, dim=-1)
    vocab_size = scores.shape[-1]
    if not (0 < k <= min(4096, vocab_size) and vocab_size < 2**21):
        return torch.topk(scores, k, dim=-1)
    deep_select = _get_npu_deep_select()
    if deep_select is None:
        return torch.topk(scores, k, dim=-1)
    scores = scores.contiguous()
    input_alignment, _ = deep_select.get_stride_requirement()
    if scores.stride(0) * scores.element_size() % input_alignment:
        return torch.topk(scores, k, dim=-1)
    return deep_select.topk(scores, k, sorted=True, indices_type=torch.int64)


__all__ = ["radix_topk"]
