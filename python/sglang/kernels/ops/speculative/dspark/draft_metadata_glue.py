"""Fused, graph-capturable DSpark draft metadata build.

The draft metadata glue graph replays ``_refresh_dsv4_graph_replay`` for the
DSpark draft worker once per verify step.  Its eager PyTorch form issues dozens
of aten ops (window indices, compressed lengths, draft sparse positions, ring
slots, page-table seed and the shared seq scalars) before the one library
metadata op.  These kernels collapse that chain into a single per-row launch
(plus one sequential-compaction launch per low ratio), reproducing the eager
arithmetic element for element.

The eager builders (``_dsv41_fill_window_buffers``, ``_dsv41_fill_cmp_lengths``,
``_dsv41_fill_ratio_rows``, ``_build_dspark_sparse_metadata``,
``_draft_ring_page_table`` and ``_refresh_graph_seq_metadata``) remain the
reference and the fallback.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _draft_row_meta_kernel(
    Positions,
    SeqLens,
    FinalLens,
    ReqPool,
    ValidFrom,
    Floor,
    CycleState,
    StartPos,
    Seqused,
    ActualKv,
    LiveMask,
    WinIndices,
    WinLengths,
    Cmp0,
    Cmp1,
    SparseIndices,
    SparseLengths,
    SwaLoc,
    PageTable,
    RAW_ROWS,
    RAW_REQ,
    PAGE_STRIDE,
    TOPK: tl.constexpr,
    TOPK_P2: tl.constexpr,
    SPARSE_WIDTH: tl.constexpr,
    SPARSE_P2: tl.constexpr,
    DRAFT_WIDTH: tl.constexpr,
    WINDOW: tl.constexpr,
    INDEX_TOPK: tl.constexpr,
    RATIO0: tl.constexpr,
    RATIO1: tl.constexpr,
    NUM_CMP: tl.constexpr,
    HAS_FLOOR: tl.constexpr,
    HAS_VALID_FROM: tl.constexpr,
    HAS_CYCLE: tl.constexpr,
    RING: tl.constexpr,
    RING_PAGES: tl.constexpr,
    LOGICAL_PAGES: tl.constexpr,
    PAGE_P2: tl.constexpr,
    SPARSE_PHYSICAL: tl.constexpr,
):
    row = tl.program_id(0)
    request = row // DRAFT_WIDTH
    j = row - request * DRAFT_WIDTH

    pos = tl.load(Positions + row).to(tl.int64)
    final = tl.load(FinalLens + request).to(tl.int64)
    live = final > DRAFT_WIDTH
    tl.store(LiveMask + row, live.to(tl.int8))

    # Window side: one causal sliding window per row.
    valid_len = tl.minimum(pos + 1, TOPK)
    window_start = pos - valid_len + 1
    if HAS_FLOOR:
        floor = tl.load(Floor + row).to(tl.int64)
        window_start = tl.maximum(window_start, floor)
        valid_len = tl.maximum(pos - window_start + 1, 0)
    valid_len = tl.where(live, valid_len, 0)
    offs = tl.arange(0, TOPK_P2)
    ids = tl.where(offs < valid_len, window_start + offs, -1)
    tl.store(WinIndices + row * TOPK + offs, ids.to(tl.int32), offs < TOPK)
    tl.store(WinLengths + row, valid_len.to(tl.int32))

    # Compressed top-k lengths: min((p + 1) // ratio, index_topk).
    base = pos + 1
    if NUM_CMP >= 1:
        lens0 = tl.minimum(base // RATIO0, INDEX_TOPK)
        lens0 = tl.where(live, lens0, 0)
        tl.store(Cmp0 + row, lens0.to(tl.int32))
    if NUM_CMP >= 2:
        lens1 = tl.minimum(base // RATIO1, INDEX_TOPK)
        lens1 = tl.where(live, lens1, 0)
        tl.store(Cmp1 + row, lens1.to(tl.int32))

    # Draft sparse positions: prefix window then the draft block.  The 528B
    # physical-slot layout resolves these through the page table in a separate
    # launch (the seed above must land first), so this kernel writes only the
    # logical-position layout.
    if SPARSE_PHYSICAL == 0:
        raw = row < RAW_ROWS
        prefix = tl.load(SeqLens + request, mask=raw, other=0).to(tl.int64)
        start = tl.maximum(prefix - WINDOW, 0)
        if HAS_VALID_FROM:
            slot = tl.load(ReqPool + request, mask=raw, other=0).to(tl.int64)
            vf = tl.load(ValidFrom + slot, mask=raw, other=0).to(tl.int64)
            start = tl.maximum(start, vf)
        window_len = tl.maximum(prefix - start, 0)
        length = tl.where(prefix > 0, window_len + DRAFT_WIDTH, 0)
        cols = tl.arange(0, SPARSE_P2)
        p = tl.where(cols < window_len, start + cols, prefix + cols - window_len)
        out = tl.where(cols < length, p, -1)
        out = tl.where(raw, out, -1)
        # Padding rows past the live prefix keep a legal first column.
        out = tl.where((raw == 0) & (cols == 0), 0, out)
        tl.store(
            SparseIndices + row * SPARSE_WIDTH + cols,
            out.to(tl.int32),
            cols < SPARSE_WIDTH,
        )
        tl.store(SparseLengths + row, length.to(tl.int32))

    # Ring row for the SWA slot map: slot * ring + position % ring.
    slot_full = tl.load(ReqPool + request).to(tl.int64)
    tl.store(SwaLoc + row, slot_full * RING + pos % RING)

    # Shared per-request scalars: every row of a request writes the same value.
    live_len = tl.load(SeqLens + request).to(tl.int32)
    tl.store(StartPos + request, live_len)
    tl.store(Seqused + request, tl.where(live, DRAFT_WIDTH, 0).to(tl.int32))
    attn = tl.where(live, final, live_len.to(tl.int64))
    tl.store(ActualKv + request, tl.maximum(attn, 1).to(tl.int32))
    if HAS_CYCLE:
        tl.store(CycleState + request, tl.load(ReqPool + request).to(tl.int32))

    # Ring page table: logical page q maps to slot * ring_pages + q % ring_pages.
    # Only the head row of a live request writes its row.
    q = tl.arange(0, PAGE_P2)
    pt = tl.load(ReqPool + request).to(tl.int32) * RING_PAGES + (q % RING_PAGES)
    pt_mask = (q < LOGICAL_PAGES) & (j == 0) & (request < RAW_REQ)
    tl.store(PageTable + request * PAGE_STRIDE + q, pt, pt_mask)


@triton.jit
def _ratio_rows_kernel(
    Positions,
    RawOutLoc,
    LiveLens,
    PosDst,
    LocDst,
    M,
    N,
    DST,
    N_P2: tl.constexpr,
    DST_P2: tl.constexpr,
    WIDTH: tl.constexpr,
    RATIO,
    PAGE_SIZE: tl.constexpr,
    SKIP: tl.constexpr,
    COMPACT: tl.constexpr,
):
    idx = tl.arange(0, N_P2)
    valid = idx < N
    pos = tl.load(Positions + idx, mask=valid, other=0).to(tl.int64)
    loc = tl.load(RawOutLoc + idx, mask=valid & (idx < M), other=0).to(tl.int64)
    live = tl.load(LiveLens + (idx // WIDTH), mask=valid, other=0) > 0
    if COMPACT:
        # Stable compaction without cumsum: rank[i] is the number of kept
        # elements strictly before i, so kept values land in their nonzero()
        # order and every destination is unique.  N is the draft block's token
        # count (small), so the O(N^2) rank matrix is cheap.
        keep = valid & ((pos % RATIO) == (RATIO - 1)) & (loc >= PAGE_SIZE) & live
        before = idx[None, :] < idx[:, None]
        rank = tl.sum((keep[None, :] & before).to(tl.int32), axis=1)
        doffs = tl.arange(0, DST_P2)
        tl.store(PosDst + doffs, tl.zeros((DST_P2,), tl.int64), doffs < DST)
        tl.store(LocDst + doffs, tl.full((DST_P2,), SKIP, tl.int32), doffs < DST)
        in_bounds = keep & (rank < DST)
        tl.store(PosDst + rank, (pos // RATIO) * RATIO, in_bounds)
        tl.store(LocDst + rank, (loc // RATIO).to(tl.int32), in_bounds)
    else:
        # Ratio 1 is token-indexed: mask in place, no compaction.
        keep = valid & (loc >= PAGE_SIZE) & live
        tl.store(PosDst + idx, tl.where(keep, pos, 0), valid)
        tl.store(LocDst + idx, tl.where(keep, loc, SKIP).to(tl.int32), valid)


def build_draft_metadata(
    *,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    final_lens: torch.Tensor,
    req_pool: torch.Tensor,
    valid_from: Optional[torch.Tensor],
    floor: Optional[torch.Tensor],
    cycle_state: Optional[torch.Tensor],
    start_pos: torch.Tensor,
    seqused: torch.Tensor,
    actual_kv: torch.Tensor,
    live_mask: torch.Tensor,
    win_indices: torch.Tensor,
    win_lengths: torch.Tensor,
    cmp_lengths: Sequence[torch.Tensor],
    ratios: Sequence[int],
    sparse_indices: torch.Tensor,
    sparse_lengths: torch.Tensor,
    swa_loc: torch.Tensor,
    page_table: torch.Tensor,
    raw_rows: int,
    raw_req: int,
    window: int,
    draft_width: int,
    index_topk: int,
    ring: int,
    ring_pages: int,
    page_size: int,
    raw_out_loc: torch.Tensor,
    out_loc_count: int,
    ratio_rows: Sequence[Tuple[int, torch.Tensor, torch.Tensor, bool]],
    sparse_physical: bool = False,
) -> None:
    """Fill every draft-glue buffer in place.

    ``ratio_rows`` carries ``(ratio, pos_dst, loc_dst, compact)`` per low ratio;
    ``cmp_lengths`` carries the matching compressed top-k length buffers in the
    same order.  ``sparse_physical`` selects the 528B layout: the sparse
    positions are then resolved through the page table by a separate
    ``build_draft_swa_slots`` launch after this one (the page-table seed must
    land first), so this kernel leaves the sparse buffers untouched.
    """
    t = int(positions.numel())
    if t == 0:
        return
    if int(win_indices.shape[0]) != t or int(sparse_indices.shape[0]) < t:
        raise RuntimeError(
            "draft glue capacity mismatch: "
            f"positions={t} win={tuple(win_indices.shape)} "
            f"sparse={tuple(sparse_indices.shape)}"
        )

    topk = int(win_indices.shape[-1])
    sparse_width = int(sparse_indices.shape[-1])
    logical_pages = int(page_table.shape[1])
    cmp0 = cmp_lengths[0] if len(cmp_lengths) > 0 else win_lengths
    cmp1 = cmp_lengths[1] if len(cmp_lengths) > 1 else win_lengths
    ratio0 = int(ratios[0]) if len(ratios) > 0 else 1
    ratio1 = int(ratios[1]) if len(ratios) > 1 else ratio0

    _draft_row_meta_kernel[(t,)](
        positions,
        seq_lens,
        final_lens,
        req_pool,
        positions if valid_from is None else valid_from,
        positions if floor is None else floor,
        start_pos if cycle_state is None else cycle_state,
        start_pos,
        seqused,
        actual_kv,
        live_mask.view(torch.int8),
        win_indices,
        win_lengths,
        cmp0,
        cmp1,
        sparse_indices,
        sparse_lengths,
        swa_loc,
        page_table,
        int(raw_rows),
        int(raw_req),
        int(page_table.stride(0)),
        topk,
        triton.next_power_of_2(topk),
        sparse_width,
        triton.next_power_of_2(sparse_width),
        int(draft_width),
        int(window),
        int(index_topk),
        ratio0,
        ratio1,
        len(cmp_lengths),
        floor is not None,
        valid_from is not None,
        cycle_state is not None,
        int(ring),
        int(ring_pages),
        logical_pages,
        triton.next_power_of_2(logical_pages),
        bool(sparse_physical),
        num_warps=4,
    )

    for ratio, pos_dst, loc_dst, compact in ratio_rows:
        dst = int(pos_dst.numel())
        if dst == 0:
            continue
        _ratio_rows_kernel[(1,)](
            positions,
            raw_out_loc,
            seq_lens,
            pos_dst,
            loc_dst,
            int(out_loc_count),
            t,
            dst,
            triton.next_power_of_2(t),
            triton.next_power_of_2(dst),
            int(draft_width),
            int(ratio),
            int(page_size),
            -1,
            bool(compact),
            num_warps=1,
        )
