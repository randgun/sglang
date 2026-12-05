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


def fmdbg_stat(t: torch.Tensor) -> tuple:
    """FMDBG(dsv41, temporary): (sum, absmax, min) content stats.

    A plain sum can mask localized corruption through sign cancellation, so
    every cross-version diff site also records absmax (hard-zero stomps show
    absmax == 0) and min. Host-syncing, debug only.
    """
    if t.dtype.is_floating_point:
        f = t.to(torch.float32)
        return (
            float(f.sum().item()),
            float(f.abs().max().item()),
            float(f.min().item()),
        )
    i = t.to(torch.int64)
    return (
        float(i.sum().item()),
        float(i.abs().max().item()),
        float(i.min().item()),
    )


_FMDBG_CANARIES: list = []


def fmdbg_canary(tag: str) -> None:
    """FMDBG(dsv41, temporary): wild-write canary.

    Lazily allocates 8 x 256MB int32 sentinels that no legitimate code ever
    touches, then re-verifies their exact sums at every probe call. A flip
    proves something in this process wrote through a wild / garbage-offset
    device address landing in a large live allocation; no flip while the
    stomps continue means the writer used valid-but-stale or aliased
    pointers (allocator-reuse race) instead. Call only from probe sites
    (same host-sync cost class as the checksum dumps themselves).
    """
    global _FMDBG_CANARIES
    if not _FMDBG_CANARIES:
        try:
            for i in range(8):
                t = torch.empty(
                    64 * 1024 * 1024, dtype=torch.int32, device="npu"
                )
                t.fill_(i + 1)
                _FMDBG_CANARIES.append((i, t, i + 1))
            torch.npu.synchronize()
            logger.info("FMDBG canary init: 8 x 256MB int32 sentinels live")
        except Exception as e:  # out of memory: disable quietly
            logger.info("FMDBG canary init failed, disabled: %r", e)
            _FMDBG_CANARIES = []
            return
    for i, t, magic in _FMDBG_CANARIES:
        got = int(t.sum().item())
        want = magic * t.numel()
        if got != want:
            logger.error(
                "FMDBG canary FLIP tag=%s idx=%d want=%d got=%d delta=%d",
                tag, i, want, got, got - want,
            )
            t.fill_(magic)  # re-arm so the next probe sees a clean slate
    torch.npu.synchronize()


_FMDBG_CANARY_BROKEN: set = set()


def fmdbg_canary_safe(tag: str) -> None:
    """fmdbg_canary with one-shot failure isolation for probe sites that must
    never break serving."""
    if tag in _FMDBG_CANARY_BROKEN:
        return
    try:
        fmdbg_canary(tag)
    except Exception as e:
        _FMDBG_CANARY_BROKEN.add(tag)
        logger.info("FMDBG canary %s disabled after: %r", tag, e)


_FMDBG_STACK: list = []


def fmdbg_set_stack(t) -> None:
    """FMDBG(dsv41, temporary): publish the current residual-stack tensor so the
    per-kernel attention probes can re-checksum the SAME object between stages.
    The content changing mid-attention names the writer kernel."""
    if _FMDBG_STACK:
        _FMDBG_STACK[0] = t
    else:
        _FMDBG_STACK.append(t)


def fmdbg_stack_sum() -> float:
    if not _FMDBG_STACK:
        return float("nan")
    try:
        return fmdbg_sum(_FMDBG_STACK[0])
    except Exception:
        return float("nan")


_FMDBG_BARRIER_OK: list = []


def fmdbg_acl_barrier() -> tuple:
    """FMDBG(dsv41, temporary): sample the published stack, run an ACL device
    barrier that torch's synchronize may not cover (the flash_mla wheel ships
    AIV sections on a private stream), then sample again.

    Returns (pre, post); (nan, nan) when FMDBG is disabled. pre != post names a
    pending write that only the ACL barrier releases -- the red-handed catch
    and, if placed before the post consumes the stack, the fix candidate."""
    from sglang.srt.environ import envs

    if not envs.SGLANG_DSV41_FM_DEBUG.get():
        return (float("nan"), float("nan"))
    pre = fmdbg_stack_sum()
    try:
        import acl

        acl.rt.synchronize_device()
    except Exception:
        torch.npu.synchronize()
    post = fmdbg_stack_sum()
    return (pre, post)
