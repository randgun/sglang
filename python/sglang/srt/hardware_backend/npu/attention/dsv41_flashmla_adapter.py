"""FlashMLA attention for DeepSeek-V4.1 NPU (A5 / arch35).

The A5 attention body calls FlashMLA's quantized sparse kernels directly:

* decode / target-verify flatten every query row into the paged decode API,
  feeding the window pool (528 B FP8 + UE8M0) as ``k_cache`` and the
  compressed pool (288 B FP4 + E4M3) as ``extra_k_cache`` with already
  physicalized sparse indices and per-row real lengths;
* prefill gathers both sides into one BF16 buffer and calls the varlen
  sparse API (``flash_mla_sparse_fwd``).

The scheduler metadata follows DeepInfer's production contract: a default
``FlashMLASchedMeta`` (both fields None) per config key, so FlashMLA plans
its own tile schedule. ``flash_mla`` / ``tilelang`` / ``tile_kernels`` are
hard dependencies of this module; imports stay lazy so other paths never
pay for them.
"""

from typing import Optional

import logging

import torch

logger = logging.getLogger(__name__)

# FlashMLA's supported per-CTA query-head counts.
_FLASHMLA_HEAD_CHOICES = (64, 128)


def _flash_mla():
    """(module, FlashMLASchedMeta) of the flash_mla wheel, imported lazily."""
    import flash_mla
    from flash_mla.flash_mla_interface import FlashMLASchedMeta

    return flash_mla, FlashMLASchedMeta


def flashmla_sched_meta() -> tuple:
    """A default-constructed FlashMLASchedMeta ((None, None)).

    DeepInfer's production runtime hands FlashMLA one of these per layer
    config key; the empty namedtuple makes the kernel plan its own schedule
    per call, which is both graph-safe (no addresses) and length-agnostic.
    """
    _, FlashMLASchedMeta = _flash_mla()
    return FlashMLASchedMeta()


def _pad_attention_heads(
    tensor: torch.Tensor, head_dim: int, attn_sink: Optional[torch.Tensor]
) -> tuple:
    """Pad heads to FlashMLA's supported sizes, retaining the original count."""
    num_heads = tensor.shape[head_dim]
    if num_heads in _FLASHMLA_HEAD_CHOICES:
        return tensor, attn_sink, num_heads
    if num_heads > _FLASHMLA_HEAD_CHOICES[-1]:
        raise ValueError(
            f"FlashMLA supports head counts up to {_FLASHMLA_HEAD_CHOICES[-1]}, "
            f"got {num_heads}"
        )
    padded_heads = next(choice for choice in _FLASHMLA_HEAD_CHOICES if choice > num_heads)
    pad_shape = list(tensor.shape)
    pad_shape[head_dim] = padded_heads - num_heads
    tensor = torch.cat((tensor, tensor.new_zeros(pad_shape)), dim=head_dim)
    if attn_sink is not None:
        attn_sink = torch.cat(
            (attn_sink, attn_sink.new_zeros(padded_heads - num_heads))
        )
    return tensor, attn_sink, num_heads


def dsv41_flashmla_decode(
    q: torch.Tensor,
    *,
    k_cache: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor,
    extra_k_cache: Optional[torch.Tensor] = None,
    extra_indices: Optional[torch.Tensor] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
    sinks: Optional[torch.Tensor],
    softmax_scale: float,
    live_rows: Optional[torch.Tensor],
    head_dim_v: int = 512,
) -> torch.Tensor:
    """Decode-API attention over the quantized double pool.

    Args:
        q: [T, H, head_dim] bf16, already roped.
        k_cache: window pool [pages, page_size, 1, 528] uint8.
        indices: [T, 1, K] int32 physical window slots; -1 masks a column.
        topk_length: [T] int32 valid prefix per row, 0 skips the side.
        extra_*: the compressed pool (288 B rows) in the same shapes, or None.
        sinks: [H] fp32 attention sinks, or None.
        live_rows: [T] bool; dead rows read zeros (both-length-0 rows always
            read zeros regardless).

    Returns:
        [T, H, head_dim_v] bf16.
    """
    module, FlashMLASchedMeta = _flash_mla()
    q, sinks, num_heads = _pad_attention_heads(q, 1, sinks)
    from sglang.srt.hardware_backend.npu.attention.dsv41_fm_debug import (
        fmdbg_active,
        fmdbg_sum,
    )

    dump = None
    if fmdbg_active("sdec", budget=240, every=61):
        dump = (
            int(q.shape[0]),
            int(indices.shape[-1]),
            int((indices == -1).sum().item()),
            float(topk_length.to(torch.int64).sum().item()),
            int(topk_length.min().item()),
            int(topk_length.max().item()),
            fmdbg_sum(k_cache),
            (
                int((extra_indices == -1).sum().item())
                if extra_indices is not None
                else -1
            ),
            (
                float(extra_topk_length.to(torch.int64).sum().item())
                if extra_topk_length is not None
                else -1.0
            ),
        )
    output, _ = module.flash_mla_with_kvcache(
        q=q[:, None].contiguous(),
        k_cache=k_cache,
        block_table=None,
        cache_seqlens=None,
        indices=indices,
        topk_length=topk_length,
        head_dim_v=head_dim_v,
        softmax_scale=softmax_scale,
        tile_scheduler_metadata=FlashMLASchedMeta(),
        num_splits=None,
        causal=False,
        is_fp8_kvcache=True,
        enable_batch_invariant=False,
        attn_sink=sinks,
        extra_k_cache=extra_k_cache,
        extra_indices_in_kvcache=extra_indices,
        extra_topk_length=extra_topk_length,
    )
    from sglang.srt.environ import envs as _envs

    if _envs.SGLANG_DSV41_FM_DEBUG.get():
        # FMDBG(dsv41, temporary): same device-wide drain as the sparse-prefill
        # path -- see the comment there.
        torch.npu.synchronize()
    out = output[:, 0]
    if dump is not None:
        from sglang.srt.hardware_backend.npu.attention.dsv41_fm_debug import (
            fmdbg_stack_sum,
        )

        logger.info(
            "FMDBG sdec t=%d width=%d win_neg1=%d wlen(s,min,max)=%.0f,%d,%d "
            "kcachesum=%.6e ex_neg1=%d ex_len=%.0f outsum=%.6e stk=%.6e",
            *dump,
            fmdbg_sum(out),
            fmdbg_stack_sum(),
        )
    # A row with no live KV on either side has an undefined softmax; zero it
    # so padded / idle rows never leak NaNs into the projection. The mask
    # stays a device op (no host sync) so aclgraph can capture the call.
    dead = topk_length.reshape(-1) == 0
    if extra_topk_length is not None:
        dead = dead & (extra_topk_length.reshape(-1) == 0)
    if live_rows is not None:
        dead = dead | ~live_rows.reshape(-1)
    out = out.masked_fill(dead[:, None, None], 0)
    return out[:, :num_heads]


def dsv41_flashmla_sparse_prefill(
    q: torch.Tensor,
    kv: torch.Tensor,
    kv_index: torch.Tensor,
    *,
    sinks: Optional[torch.Tensor],
    softmax_scale: float,
    head_dim_v: int = 512,
) -> torch.Tensor:
    """Varlen sparse prefill attention over a gathered BF16 KV buffer.

    Args:
        q: [total_q, H, head_dim] bf16, already roped.
        kv: [total_kv, 1, head_dim] bf16 gathered dequantized rows.
        kv_index: [total_q, W + K] int32 rows of ``kv``; -1 masks a column.
        sinks: [H] fp32 attention sinks, or None.

    Returns:
        [total_q, H, head_dim_v] bf16.
    """
    module, _ = _flash_mla()
    q, sinks, num_heads = _pad_attention_heads(q, 1, sinks)
    # The sparse kernel requires the index width padded to a multiple of 128.
    padding = (-kv_index.shape[1]) % 128
    if padding:
        kv_index = torch.nn.functional.pad(kv_index, (0, padding), value=-1)
    from sglang.srt.hardware_backend.npu.attention.dsv41_fm_debug import (
        fmdbg_active,
        fmdbg_sum,
    )

    dump = None
    if fmdbg_active("spre", budget=1500):
        dump = (
            int(kv_index.shape[0]),
            int(kv_index.shape[1]),
            int((kv_index == -1).sum().item()),
            int((kv_index == -1).any(-1).sum().item()),
            int(kv_index.shape[0]),  # FMDBG(dsv41, temporary): total rows for %d/%d
            fmdbg_sum(kv),
        )
    output, _, _ = module.flash_mla_sparse_fwd(
        q,
        kv,
        kv_index.unsqueeze(1).contiguous(),
        sm_scale=softmax_scale,
        attn_sink=sinks,
        topk_length=None,
    )
    from sglang.srt.environ import envs as _envs

    if _envs.SGLANG_DSV41_FM_DEBUG.get():
        # FMDBG(dsv41, temporary): the wheel runs AscendC AIV sections on a
        # private stream behind an event handshake. Drain the whole device so
        # any still-in-flight internal-stream work lands before the caller
        # frees / recycles tensor storage it may still address.
        torch.npu.synchronize()
    if dump is not None:
        from sglang.srt.hardware_backend.npu.attention.dsv41_fm_debug import (
            fmdbg_stack_sum,
        )

        logger.info(
            "FMDBG spre t=%d width=%d neg1=%d rows_with=%d/%d kvsum=%.6e "
            "outsum=%.6e outabsmax=%.6e stk=%.6e",
            *dump,
            fmdbg_sum(output),
            float(output.to(torch.float32).abs().max().item()),
            fmdbg_stack_sum(),
        )
    return output[:, :num_heads]


def segments_from_sorted(selected: torch.Tensor, page_size: int) -> torch.Tensor:
    """Coalesce a sorted, unique, physical slot list into load segments.

    A segment cannot cross a page boundary, so runs break at page changes and
    at slot discontinuities. Each int32 row is [block, begin, end, dst] with
    dst addressing the compact destination list in ``selected`` order.

    Boundary compaction uses fixed-shape cumsum + scatter, not
    ``torch.nonzero``: on NPU the data-dependent op resolves to
    ``aclnnNonzeroV2``, which aborts graph capture and has also raised
    vector core exceptions in eager prefill. Non-boundary lanes scatter 0
    into sink position 0, which the preset ``starts[0] = 0`` reserves
    (real boundary positions carry ``seg >= 1`` and never collide with it).
    """
    n = int(selected.numel())
    device = selected.device
    if n == 0:
        return torch.empty((0, 4), dtype=torch.int32, device=device)
    boundary = (selected[1:] != selected[:-1] + 1) | (
        selected[1:] // page_size != selected[:-1] // page_size
    )
    if boundary.numel():
        seg = torch.cumsum(boundary.to(torch.int64), dim=0)
        count = int(seg[-1].item()) + 1
        element = torch.arange(1, n, dtype=torch.int64, device=device)
        starts = torch.zeros(count, dtype=torch.int64, device=device)
        starts.scatter_(
            0,
            torch.where(boundary, seg, torch.zeros_like(seg)),
            torch.where(boundary, element, torch.zeros_like(element)),
        )
    else:
        starts = torch.zeros(1, dtype=torch.int64, device=device)
    ends = torch.cat((starts[1:], torch.full((1,), n, dtype=torch.int64, device=device)))
    source = selected[starts]
    offset = source % page_size
    return torch.stack(
        (source // page_size, offset, offset + ends - starts, starts), -1
    ).to(torch.int32).contiguous()


def dedup_slots(
    indices: torch.Tensor, scratch: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deduplicate physical slots (with -1 holes) into a gather plan.

    Returns ``(unique_slots, remapped)`` where ``unique_slots`` is the sorted
    unique slot list and ``remapped`` mirrors ``indices`` with each valid
    entry replaced by its position in ``unique_slots`` (-1 holes kept). Uses
    a pool-wide mark buffer instead of a full sort of the selected entries;
    ``scratch`` is a persistent int32 zeroed buffer sized to the pool, and is
    returned zeroed.

    The compaction is fixed-shape cumsum + scatter, not ``torch.nonzero`` /
    boolean advanced indexing: on NPU those resolve to ``aclnnNonzeroV2``,
    which aborts graph capture and has also raised vector core exceptions in
    eager prefill. Holes clamp onto slot 0 and would spuriously mark it, so a
    scalar fixup restores slot 0's mark to "some entry legitimately targets
    it"; the observable contract matches the previous boolean-index version.

    Out-of-range physical slots are treated as holes (-1): an OOB scatter
    into the pool-wide mark buffer would either corrupt a neighbouring
    tensor (silent garbage downstream) or fault the vector core at the next
    stream sync. Neither should ever happen -- the physicalized indices are
    bounded by the pool -- so OOB entries are counted and logged loudly.
    """
    numel = scratch.numel()
    valid = (indices >= 0) & (indices < numel)
    oob = int((indices >= numel).sum().item())
    if oob:
        logger.warning(
            "dedup_slots: %d of %d physical slots exceed the %d-row pool "
            "(max=%d); treating them as holes -- the QLI physicalize pass "
            "produced out-of-pool indices",
            oob,
            indices.numel(),
            numel,
            int(indices.max().item()),
        )
    flat = indices.clamp(0, numel - 1).flatten().to(torch.int64)
    scratch.scatter_(0, flat, torch.ones(flat.shape, dtype=torch.int32, device=scratch.device))
    # Duplicate-index scatter lanes are order-undefined, so slot 0's mark is
    # settled by a scalar write instead of mixing 0/1 sources above. The
    # clamp maps holes and OOB entries onto slot 0 / the last row; the
    # ``valid`` fixup and the hole-masked ``remapped`` below neutralize both.
    scratch[0] = (valid & (indices == 0)).any().to(torch.int32)
    rank = torch.cumsum(scratch, dim=0) - scratch
    count = int(scratch.sum().item())
    dst = torch.where(
        scratch != 0,
        rank.to(torch.int64),
        torch.full((numel,), numel - 1, dtype=torch.int64, device=scratch.device),
    )
    compact = torch.empty(numel, dtype=torch.int64, device=scratch.device)
    compact.scatter_(0, dst, torch.arange(numel, dtype=torch.int64, device=scratch.device))
    unique_slots = compact[:count]
    scratch.zero_()
    remapped = torch.where(
        valid, rank[flat].reshape(indices.shape), torch.full_like(indices, -1)
    ).to(torch.int32)
    return unique_slots, remapped
