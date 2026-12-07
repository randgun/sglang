"""Fused Ascend Triton kernels for DeepSeek-V4.1 Pre-Layer-0 metadata preparation.

Replaces two eager ACLNN operator chains on MQSMLA prefill:

1. ``fill_window_and_cmp_lengths_npu`` fuses ``_dsv41_fill_window_buffers``,
   ``_dsv41_fill_cmp_lengths`` (for active ratios in ``{1, 2}``), and the
   unclamped ``(pos + 1) // ratio`` lengths consumed by DeepInfer's
   ``prefill_topk`` into a single unit-stride AIV kernel (~25+ ops -> 1 launch).
2. ``fill_prefill_low_ratio_rows_npu`` replaces ``_build_low_ratio_compress_metadata``
   (including ``2x _stable_compact_1d`` with ``Cumsum + ScatterAdd + ReduceSum``)
   plus Group 2's ``compressed_batch_mapping`` with a single closed-form
   unit-stride AIV kernel (~45 ops -> 1 launch).

All stores use contiguous unit-stride global memory writes so ``triton-ascend``
lowers every output path to aligned vector MTE3 bursts without scatter atomics.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _fill_window_and_cmp_lengths_npu_kernel(
    pos_ptr,
    live_ptr,
    floor_ptr,
    win_idx_ptr,
    win_len_ptr,
    cmp_c1_ptr,
    raw_c1_ptr,
    cmp_c2_ptr,
    raw_c2_ptr,
    num_rows,
    index_topk,
    TOPK: tl.constexpr,
    TOPK_PAD: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HAS_LIVE: tl.constexpr,
    HAS_FLOOR: tl.constexpr,
    WRITE_C1: tl.constexpr,
    WRITE_C2: tl.constexpr,
    WRITE_RAW: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = rows < num_rows
    p = tl.load(pos_ptr + rows, mask=rmask, other=0).to(tl.int64)

    valid_len = tl.minimum(p + 1, TOPK)
    window_start = p - valid_len + 1
    if HAS_FLOOR:
        fl = tl.load(floor_ptr + rows, mask=rmask, other=0).to(tl.int64)
        window_start = tl.maximum(window_start, fl)
        valid_len = tl.maximum(p - window_start + 1, 0)

    zero64 = tl.zeros((BLOCK_R,), tl.int64)
    if HAS_LIVE:
        live = tl.load(live_ptr + rows, mask=rmask, other=0) != 0
        valid_len = tl.where(live, valid_len, zero64)

    offs = tl.arange(0, TOPK_PAD)
    cmask = offs < TOPK
    ids = (window_start[:, None] + offs[None, :]).to(tl.int32)
    valid_2d = offs[None, :] < valid_len[:, None]
    neg1_2d = tl.zeros((BLOCK_R, TOPK_PAD), tl.int32) - 1
    out_ids = tl.where(valid_2d, ids, neg1_2d)
    tl.store(
        win_idx_ptr + rows[:, None] * TOPK + offs[None, :],
        out_ids,
        mask=rmask[:, None] & cmask[None, :],
    )
    tl.store(win_len_ptr + rows, valid_len.to(tl.int32), mask=rmask)

    topk64 = zero64 + index_topk
    if WRITE_C1:
        raw1 = p + 1
        c1 = tl.minimum(raw1, topk64)
        if HAS_LIVE:
            c1 = tl.where(live, c1, zero64)
        tl.store(cmp_c1_ptr + rows, c1.to(tl.int32), mask=rmask)
        if WRITE_RAW:
            tl.store(raw_c1_ptr + rows, raw1.to(tl.int32), mask=rmask)

    if WRITE_C2:
        raw2 = (p + 1) >> 1
        c2 = tl.minimum(raw2, topk64)
        if HAS_LIVE:
            c2 = tl.where(live, c2, zero64)
        tl.store(cmp_c2_ptr + rows, c2.to(tl.int32), mask=rmask)
        if WRITE_RAW:
            tl.store(raw_c2_ptr + rows, raw2.to(tl.int32), mask=rmask)


def fill_window_and_cmp_lengths_npu(
    *,
    positions: torch.Tensor,
    live_mask: Optional[torch.Tensor],
    floor: Optional[torch.Tensor],
    win_indices: torch.Tensor,
    win_lengths: torch.Tensor,
    cmp_lengths_by_ratio: Dict[int, torch.Tensor],
    index_topk: int,
    emit_unclamped: bool = True,
) -> Dict[int, torch.Tensor]:
    """Fill window ``(indices, lengths)`` and per-ratio compressed lengths in 1 launch.

    Returns ``{ratio: unclamped_lens_1d_i32}`` when ``emit_unclamped`` is True so
    DeepInfer's ``_prefill_plan`` can reuse ``compress_lens`` with zero device ops.
    """
    pos_1d = positions.reshape(-1)
    if not pos_1d.is_contiguous():
        pos_1d = pos_1d.contiguous()
    t = int(pos_1d.numel())
    topk = int(win_indices.shape[-1])
    device = pos_1d.device

    write_c1 = 1 in cmp_lengths_by_ratio
    write_c2 = 2 in cmp_lengths_by_ratio
    unclamped: Dict[int, torch.Tensor] = {}
    if emit_unclamped:
        if write_c1:
            unclamped[1] = torch.empty((t,), dtype=torch.int32, device=device)
        if write_c2:
            unclamped[2] = torch.empty((t,), dtype=torch.int32, device=device)

    if t == 0:
        return unclamped

    live_1d = None
    if live_mask is not None:
        live_1d = live_mask.reshape(-1)
        if live_1d.dtype == torch.bool:
            live_1d = live_1d.view(torch.uint8)
        if not live_1d.is_contiguous():
            live_1d = live_1d.contiguous()

    floor_1d = None
    if floor is not None:
        floor_1d = floor.reshape(-1)
        if not floor_1d.is_contiguous():
            floor_1d = floor_1d.contiguous()

    dummy = win_lengths.view(-1)
    cmp_c1 = cmp_lengths_by_ratio[1].view(-1) if write_c1 else dummy
    cmp_c2 = cmp_lengths_by_ratio[2].view(-1) if write_c2 else dummy
    raw_c1 = unclamped[1] if (emit_unclamped and write_c1) else dummy
    raw_c2 = unclamped[2] if (emit_unclamped and write_c2) else dummy

    block_r = 8 if t <= 128 else 32
    topk_pad = max(16, triton.next_power_of_2(topk))
    _fill_window_and_cmp_lengths_npu_kernel[(triton.cdiv(t, block_r),)](
        pos_1d,
        live_1d if live_1d is not None else dummy,
        floor_1d if floor_1d is not None else dummy,
        win_indices.view(t, topk),
        win_lengths.view(t),
        cmp_c1,
        raw_c1,
        cmp_c2,
        raw_c2,
        t,
        int(index_topk),
        TOPK=topk,
        TOPK_PAD=topk_pad,
        BLOCK_R=block_r,
        HAS_LIVE=live_1d is not None,
        HAS_FLOOR=floor_1d is not None,
        WRITE_C1=write_c1,
        WRITE_C2=write_c2,
        WRITE_RAW=emit_unclamped,
        num_warps=4,
    )
    return unclamped


@triton.jit
def _fill_prefill_low_ratio_rows_npu_kernel(
    pos_ptr,
    out_loc_ptr,
    cu_q_ptr,
    start_p_ptr,
    cu_comp_ptr,
    pos_c1_ptr,
    loc_c1_ptr,
    pos_c2_ptr,
    loc_c2_ptr,
    bmap_c2_ptr,
    n,
    bs,
    search_steps,
    page_size,
    total_comp,
    pad_c2,
    BLOCK_T: tl.constexpr,
    BUILD_C1: tl.constexpr,
    BUILD_C2: tl.constexpr,
    SINGLE_REQ: tl.constexpr,
):
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    zero64 = tl.zeros((BLOCK_T,), tl.int64)
    zero32 = tl.zeros((BLOCK_T,), tl.int32)
    neg1_32 = zero32 - 1

    if BUILD_C1:
        tmask = t < n
        pos = tl.load(pos_ptr + t, mask=tmask, other=0).to(tl.int64)
        out_loc = tl.load(out_loc_ptr + t, mask=tmask, other=0).to(tl.int64)
        keep1 = out_loc >= page_size
        p1 = tl.where(keep1, pos, zero64)
        l1 = tl.where(keep1, out_loc.to(tl.int32), neg1_32)
        tl.store(pos_c1_ptr + t, p1, mask=tmask)
        tl.store(loc_c1_ptr + t, l1, mask=tmask)

    if BUILD_C2:
        dmask = t < pad_c2
        live_c2 = t < total_comp
        if SINGLE_REQ:
            r = zero32
            cq = zero64
            cc = zero64
            sp = tl.load(start_p_ptr).to(tl.int64) + zero64
        else:
            # Resolve owning request r with cu_comp[r] <= d < cu_comp[r + 1].
            lo = zero32
            hi = zero32 + bs
            for _ in range(search_steps):
                mid = (lo + hi) // 2
                c_start = tl.load(
                    cu_comp_ptr + mid, mask=live_c2 & (mid < bs), other=0
                )
                right = (mid < bs) & (c_start <= t)
                lo = tl.where(right, mid + 1, lo)
                hi = tl.where(right, hi, mid)
            r = tl.maximum(lo - 1, 0)
            r64 = r.to(tl.int64)
            cq = tl.load(cu_q_ptr + r64, mask=live_c2, other=0).to(tl.int64)
            cc = tl.load(cu_comp_ptr + r64, mask=live_c2, other=0).to(tl.int64)
            sp = tl.load(start_p_ptr + r64, mask=live_c2, other=0).to(tl.int64)

        k = t.to(tl.int64) - cc
        # Completed pair k of request r finishes at local offset 2*k + 1 - (sp & 1).
        src_t = cq + 2 * k + 1 - (sp & 1)
        safe_src = tl.minimum(tl.maximum(src_t, 0), tl.maximum(n - 1, 0))
        out_loc2 = tl.load(out_loc_ptr + safe_src, mask=live_c2, other=0).to(tl.int64)
        keep2 = live_c2 & (out_loc2 >= page_size)
        aligned_pos2 = ((sp >> 1) + k) << 1
        p2 = tl.where(keep2, aligned_pos2, zero64)
        l2 = tl.where(keep2, (out_loc2 >> 1).to(tl.int32), neg1_32)
        bmap = tl.where(live_c2, r, zero32 + tl.maximum(bs - 1, 0))

        tl.store(pos_c2_ptr + t, p2, mask=dmask)
        tl.store(loc_c2_ptr + t, l2, mask=dmask)
        tl.store(bmap_c2_ptr + t, bmap, mask=dmask)


def fill_prefill_low_ratio_rows_npu(
    *,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    cu_q: torch.Tensor,
    start_pos: torch.Tensor,
    cu_comp: torch.Tensor,
    total_comp: int,
    bs: int,
    page_size: int,
    build_c1: bool,
    build_c2: bool,
) -> Tuple[
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    """Build ratio-1/2 ``(positions_cmp_padding, loc)`` and C2 ``batch_map`` in 1 launch."""
    device = positions.device
    pos_1d = positions.reshape(-1)
    if not pos_1d.is_contiguous():
        pos_1d = pos_1d.contiguous()
    loc_1d = out_loc.reshape(-1)
    if not loc_1d.is_contiguous():
        loc_1d = loc_1d.contiguous()
    n = min(int(pos_1d.numel()), int(loc_1d.numel()))
    pos_1d = pos_1d[:n]
    loc_1d = loc_1d[:n]

    pad_c2 = min(n, n // 2 + bs) if build_c2 else 0
    pos_c1 = torch.empty((n,), dtype=torch.int64, device=device) if build_c1 else None
    loc_c1 = torch.empty((n,), dtype=torch.int32, device=device) if build_c1 else None
    pos_c2 = (
        torch.empty((pad_c2,), dtype=torch.int64, device=device) if build_c2 else None
    )
    loc_c2 = (
        torch.empty((pad_c2,), dtype=torch.int32, device=device) if build_c2 else None
    )
    bmap_c2 = (
        torch.empty((pad_c2,), dtype=torch.int32, device=device) if build_c2 else None
    )

    grid_elems = max(n if build_c1 else 0, pad_c2 if build_c2 else 0)
    if grid_elems == 0:
        return pos_c1, loc_c1, pos_c2, loc_c2, bmap_c2

    dummy64 = pos_c1 if pos_c1 is not None else (pos_c2 if pos_c2 is not None else pos_1d)
    dummy32 = cu_q
    block_t = 128
    _fill_prefill_low_ratio_rows_npu_kernel[(triton.cdiv(grid_elems, block_t),)](
        pos_1d,
        loc_1d,
        cu_q,
        start_pos,
        cu_comp,
        pos_c1 if pos_c1 is not None else dummy64,
        loc_c1 if loc_c1 is not None else dummy32,
        pos_c2 if pos_c2 is not None else dummy64,
        loc_c2 if loc_c2 is not None else dummy32,
        bmap_c2 if bmap_c2 is not None else dummy32,
        n,
        bs,
        max(1, int(bs).bit_length()),
        int(page_size),
        int(total_comp),
        pad_c2,
        BLOCK_T=block_t,
        BUILD_C1=build_c1,
        BUILD_C2=build_c2,
        SINGLE_REQ=(bs == 1),
        num_warps=4,
    )
    return pos_c1, loc_c1, pos_c2, loc_c2, bmap_c2
