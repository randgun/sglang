"""Temporary FlashMLA accuracy debugging helpers (A5 / arch35).

Dumps per-forward checksums of the sparse-attention pipeline (QLI topk,
physicalized indices, window layout, gathered KV, quantized writes, kernel
outputs) so a divergence between two identical requests can be localized to
one stage by diffing the ``FMDBG`` log lines.

Every dump costs a host sync, so it is gated behind ``SGLANG_DSV41_FM_DEBUG``
(off by default) and skipped while a graph capture is in flight; run the
debug battery on the no-graph stack so decode-side dumps also fire. The tag
count in the log ordering identifies the forward sequence.
TODO(dsv41): remove before merge.
"""

import logging

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_FMDBG_TAG_COUNTS: dict = {}
_FMDBG_ONCE: set = set()


_FMDBG_EXTEND: bool = False


def fmdbg_set_extend(v: bool) -> None:
    """FMDBG(dsv41, temporary): record the current forward mode so probes that
    live below call sites without a ForwardBatch (e.g. mhc.post) can gate."""
    global _FMDBG_EXTEND
    _FMDBG_EXTEND = bool(v)


def fmdbg_is_extend() -> bool:
    return _FMDBG_EXTEND


def fmdbg_once(tag: str, msg: str) -> None:
    """Log a one-time path marker (which kernel variant is live)."""
    if not envs.SGLANG_DSV41_FM_DEBUG.get() or tag in _FMDBG_ONCE:
        return
    _FMDBG_ONCE.add(tag)
    logger.info("FMDBG once %s: %s", tag, msg)


def fmdbg_active(tag: str, budget: int = 512, every: int = 0) -> bool:
    """Whether this call should dump, throttled per tag.

    ``budget`` lines per tag fire first, then every ``every``-th call.
    Returns False while a graph capture is in flight (host syncs would abort
    it) and whenever the env flag is unset.
    """
    if not envs.SGLANG_DSV41_FM_DEBUG.get():
        return False
    try:
        capturing = torch.npu.is_current_stream_capturing()
    except Exception:
        capturing = False
    if capturing:
        return False
    n = _FMDBG_TAG_COUNTS.get(tag, 0) + 1
    _FMDBG_TAG_COUNTS[tag] = n
    return n <= budget or (every and n % every == 0)


def fmdbg_sum(t: torch.Tensor) -> float:
    """Cheap content checksum; host-syncing, debug only."""
    if t.dtype.is_floating_point:
        return float(t.to(torch.float32).sum().item())
    return float(t.to(torch.int64).sum().item())
