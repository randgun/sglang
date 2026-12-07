"""Ascend DSV4.1 MXFP4 MQA and logical compressed-token selection.

Targets DeepGEMM-Ascend v0.1.6 and Ascend DeepSelect. A5 only at runtime;
CPU tensor helpers also serve the unit tests. No CUDA DeepGEMM is accepted.
"""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F

from .ascend_candidate_blocks import (
    candidate_block_scores,
    candidate_compact_lengths,
    restore_candidate_indices_,
)
from .ascend_deepinfer import load_deep_gemm
from .ascend_mqa_prepare import prepare_mqa_inputs


@functools.cache
def load_topk():
    from deep_select.interface import topk

    return topk


def prepare_dense_mqa_schedule(visible, owners, heads):
    """Make a K-independent schedule reusable for one batch's query geometry."""
    return load_deep_gemm().get_paged_mqa_logits_metadata(
        visible[:, None], heads, owners
    )


def prepare_sparse_mqa_schedule(
    visible, owners, pages, page_size, candidates, block_size
):
    """Create FIRST state; later consumers reuse its gathered K snapshot."""
    return load_deep_gemm().get_paged_sparse_mqa_logits_metadata(
        visible, pages, owners, page_size, candidates, torch.int8, block_size
    )


def prepare_mqa_rows(
    kv_lens,
    cu_q,
    positions,
    slots,
    pages,
    *,
    ratio,
    page_size,
    min_slot,
    native_page_size=None,
    query_start=0,
):
    """Causal bounds, request IDs and page rows for packed variable-length Q.

    ``kv_lens`` counts uncompressed tokens. ``slots`` uses the full KV pool;
    slots below ``min_slot`` belong to its reserved page. Page IDs refer to
    the index cache, with ``page_size`` compressed tokens per page.
    On NPU only the visible request's final-length page prefix is initialized;
    dead rows and unused page capacity are never read by DeepGEMM.
    """
    if ratio not in (1, 2) or page_size <= 0:
        raise ValueError("MQA requires ratio 1/2 and a positive page size")
    rows, requests = positions.numel(), kv_lens.numel()
    if cu_q.numel() != requests + 1 or pages.ndim != 2 or pages.shape[0] != requests:
        raise ValueError("MQA needs one page-table row and query range per request")
    native_page_size = page_size if native_page_size is None else native_page_size
    if native_page_size % page_size or native_page_size < page_size or query_start < 0:
        raise ValueError(
            "MQA needs divisible native pages and a nonnegative query offset"
        )
    if slots.numel() > rows or pages.shape[1] == 0:
        raise ValueError(
            "MQA slot count cannot exceed query rows; page table must be nonempty"
        )
    factor = native_page_size // page_size
    if positions.device.type != "cpu":
        from .ascend_mqa_triton import prepare_rows

        return prepare_rows(
            kv_lens,
            cu_q,
            positions,
            slots,
            pages,
            ratio,
            page_size,
            min_slot,
            factor,
            query_start,
        )
    if requests == 0:
        return (
            torch.zeros(rows, dtype=torch.int32),
            torch.arange(rows, dtype=torch.int32),
            torch.zeros((rows, pages.shape[1] * factor), dtype=torch.int32),
        )
    row = torch.arange(rows, device=positions.device)
    owner = torch.searchsorted(cu_q[1:].contiguous(), row + query_start, right=True)
    safe_owner = owner.clamp(max=requests - 1)
    final = kv_lens[safe_owner].clamp(min=0) // ratio
    visible = torch.minimum((positions + 1).clamp(min=0) // ratio, final)
    if slots.numel() < rows:
        slots = F.pad(slots, (0, rows - slots.numel()), value=-1)
    live = (owner < requests) & (slots >= min_slot) & (visible > 0)
    visible = torch.where(live, visible, 0).to(torch.int32)
    owners = torch.where(live, owner, requests + row).to(torch.int32)
    page_count = (final + page_size - 1) // page_size
    page_rows = pages[safe_owner].to(torch.int32)
    if factor != 1:
        page_rows = (
            page_rows[:, :, None] * factor
            + torch.arange(factor, dtype=page_rows.dtype, device=page_rows.device)
        ).flatten(1)
    valid_page = (
        torch.arange(page_rows.shape[1])[None, :] < page_count[:, None]
    ) & live[:, None]
    return visible, owners, page_rows.masked_fill(~valid_page, 0).contiguous()


def candidate_lengths(blocks, visible, block_size):
    """Valid tokens in sorted candidate blocks, including a partial last block."""
    if blocks.device.type != "cpu":
        return candidate_compact_lengths(blocks, visible, block_size)
    valid = (visible[:, None] - blocks * block_size).clamp(min=0, max=block_size)
    return valid.masked_fill(blocks < 0, 0).sum(dim=1).to(torch.int32)


def restore_candidate_indices(indices, blocks, visible, block_size):
    """Map compact sparse-logit columns to logical compressed-token indices."""
    if indices.device.type != "cpu":
        # Compatibility entry point; MQA restores its output in place below.
        return restore_candidate_indices_(indices.clone(), blocks, block_size)
    block_slot = torch.div(indices.clamp(min=0), block_size, rounding_mode="floor")
    block = blocks.gather(1, block_slot.clamp(max=blocks.shape[1] - 1).long())
    logical = block * block_size + indices.remainder(block_size)
    valid = (
        (indices >= 0)
        & (block_slot < blocks.shape[1])
        & (block >= 0)
        & (logical < visible[:, None])
    )
    return torch.where(valid, logical, -1).to(torch.int32)


def _candidate_scores(scores, visible, block_size):
    return candidate_block_scores(scores, visible, block_size)


def mqa_topk(
    q_packed,
    q_scale,
    weights,
    combined,
    visible,
    owners,
    row_pages,
    *,
    max_context,
    topk,
    blocked=False,
    candidates=None,
    candidate_block_size=0,
    candidate_topk=0,
    weight_scale=1.0,
    cache_update=None,
    dense_schedule=None,
    sparse_schedule=None,
    compact_lengths=None,
):
    """Score a query chunk and return logical indices plus optional candidates.

    FP4 Q is uint8/int8 [T,H,64]; scale is four E8M0 bytes per head. The
    combined cache is uint8 [P,S,1,68], with page-wide data/scale sections,
    or the Ascend blocked layout when ``blocked=True`` (S=64). Selection
    always returns int32 [T,topk], padded with -1. It does not physicalize
    indices: the attention operator applies its own compressed page table.
    """
    if (
        q_packed.ndim != 3
        or q_packed.shape[2] != 64
        or q_packed.dtype not in (torch.uint8, torch.int8)
    ):
        raise ValueError("Ascend MQA requires packed MXFP4 Q [T,H,64]")
    rows, heads, _ = q_packed.shape
    if not 4 <= heads <= 64 or heads % 4:
        raise ValueError("Ascend MQA requires 4..64 heads in groups of four")
    if q_scale.dtype != torch.uint8 or q_scale.numel() != rows * heads * 4:
        raise ValueError("Ascend MQA requires four E8M0 bytes per query head")
    if (
        weights.shape != (rows, heads)
        or visible.shape != (rows,)
        or owners.shape != (rows,)
        or row_pages.shape[0] != rows
    ):
        raise ValueError("Ascend MQA query and metadata row counts must match")
    if (
        combined.dtype != torch.uint8
        or combined.ndim != 4
        or combined.shape[2:] != (1, 68)
        or combined.shape[1] not in (64, 128)
        or (blocked and combined.shape[1] != 64)
    ):
        raise ValueError("invalid Ascend MQA combined cache layout")
    if topk <= 0 or max_context <= 0 or candidate_topk < 0:
        raise ValueError("MQA context/topk must be positive")
    if (candidates is not None or candidate_topk) and candidate_block_size not in (
        8,
        16,
    ):
        raise ValueError("Ascend sparse MQA supports candidate blocks of 8 or 16")
    if candidates is not None and (
        candidates.ndim != 2
        or candidates.shape[0] != rows
        or candidates.shape[1] == 0
        or blocked
    ):
        raise ValueError(
            "sparse MQA needs candidate rows and the unblocked combined cache"
        )
    if candidates is not None and candidate_topk:
        raise ValueError("candidate publication requires dense logits")
    if candidates is not None and heads > 32:
        raise ValueError("Ascend sparse MQA supports at most 32 heads")
    if candidates is not None and (
        candidates.shape[1] % (combined.shape[1] // candidate_block_size)
        or candidates.shape[1] * candidate_block_size > 16384
    ):
        raise ValueError(
            "sparse MQA candidate capacity must fill cache pages and stay within 16384 tokens"
        )
    if rows == 0:
        empty = torch.empty((0, topk), dtype=torch.int32, device=q_packed.device)
        published = (
            None
            if not candidate_topk
            else (empty[:, :0].new_empty((0, candidate_topk)), visible)
        )
        return empty, published

    dg, select = load_deep_gemm(), load_topk()
    q = q_packed.contiguous().view(torch.int8).unsqueeze(1)
    source, destination, slots = (
        (None, None, None) if cache_update is None else cache_update
    )
    scale, w = prepare_mqa_inputs(
        q_scale.reshape(rows, heads, 2, 2),
        weights,
        weight_scale,
        dense=candidates is None,
        combined=source,
        blocked=destination,
        slots=slots,
    )
    bounds = visible.to(torch.int32).contiguous()
    owners = owners.to(torch.int32).contiguous()
    pages = row_pages.to(torch.int32).contiguous()
    if candidates is None:
        schedule = dense_schedule
        if schedule is None:
            schedule = prepare_dense_mqa_schedule(bounds, owners, heads)
        scores = dg.fp8_fp4_paged_mqa_logits(
            (q, scale),
            combined,
            w,
            bounds[:, None],
            pages,
            schedule,
            max(topk, (max_context + 63) // 64 * 64),
            indices=owners,
            use_ascend_kv_layout=blocked,
        )
        end = bounds
    else:
        candidates = candidates.to(torch.int32).contiguous()
        # Runtime owns one schedule per source/candidate set per forward.
        # Its first consumer gathers K; later consumers use DeepGEMM REUSE.
        schedule = sparse_schedule
        if schedule is None:
            schedule = prepare_sparse_mqa_schedule(
                bounds,
                owners,
                pages,
                combined.shape[1],
                candidates,
                candidate_block_size,
            )
        scores = dg.fp8_fp4_paged_sparse_mqa_logits(
            (q, scale.contiguous()),
            combined,
            w,
            schedule,
            candidates.shape[1],
            candidate_block_size,
        )
        end = compact_lengths
        if end is None:
            end = candidate_lengths(candidates, bounds, candidate_block_size)
    published = None
    if candidate_topk:
        block_scores, block_end = _candidate_scores(
            scores, bounds, candidate_block_size
        )
        block_ids = select(
            block_scores,
            candidate_topk,
            sorted=False,
            end=block_end,
            indices_type=torch.int32,
            sorted_index=True,
            idx_oob_fill_value=-1,
            return_value=False,
        )[1]
        published = (
            block_ids,
            candidate_lengths(block_ids, bounds, candidate_block_size),
        )
    # vLLM's producer publishes candidates before selecting its own tokens.
    indices = select(
        scores,
        topk,
        sorted=False,
        end=end,
        indices_type=torch.int32,
        sorted_index=False,
        idx_oob_fill_value=-1,
        return_value=False,
    )[1]
    if candidates is not None:
        restore_candidate_indices_(indices, candidates, candidate_block_size)
    return indices, published
