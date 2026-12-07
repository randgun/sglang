# SPDX-License-Identifier: Apache-2.0
"""Fused DSV4.1 per-forward metadata builders for Ascend NPU.

The eager builders assemble capacity-sized buffers with a long chain of tiny
elementwise ops (``arange`` / ``clamp`` / ``maximum`` / ``where`` / ``copy_``).
Each of those costs one host dispatch on a path that runs once per forward, so
the chain shows up as launch traffic rather than arithmetic.  Both builders are
pure per-row arithmetic over ``positions`` and a live mask, so one launch
replaces each chain.

The kernels address rows by an explicit stride, so a padded view of a larger
buffer is produced correctly instead of falling back to the elementwise chain.
The wrappers assert the remaining contract -- unit innermost stride and the
output dtypes the operators downstream expect -- rather than checking it and
degrading: a silent fallback hides a permanent slow path, while a violated
contract here would corrupt KV addressing without raising.

Kept beside the NPU attention backend on purpose: importing the shared
``sglang.kernels.ops.attention.dsv4`` package pulls in CUDA-only modules that
do not exist on this platform.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

_BLOCK = 1024


@triton.jit
def _fill_window_metadata_kernel(
    pos_ptr,
    live_ptr,
    floor_ptr,
    idx_ptr,
    len_ptr,
    POS_STRIDE,
    LIVE_STRIDE,
    FLOOR_STRIDE,
    IDX_STRIDE,
    LEN_STRIDE,
    N_COL_BLOCKS: tl.constexpr,
    TOPK: tl.constexpr,
    HAS_LIVE: tl.constexpr,
    HAS_FLOOR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program per (row, column block) of the window index table.

    ``valid_len`` is seeded from ``min(pos + 1, TOPK)``; a bounded-replay
    ``floor`` raises the window start and re-derives the length from it, and
    the live mask then zeroes dead rows.  That order mirrors the torch chain
    exactly: floor first, live last.

    ``TOPK`` and ``N_COL_BLOCKS`` are constexpr: the window size has a handful
    of values per model, so the address arithmetic folds at compile time.  The
    per-tensor strides stay runtime values so one compiled kernel serves dense
    and padded views alike.
    """
    pid = tl.program_id(0)
    row = pid // N_COL_BLOCKS
    col_block = pid % N_COL_BLOCKS
    col = col_block * BLOCK + tl.arange(0, BLOCK)

    pos = tl.load(pos_ptr + row * POS_STRIDE).to(tl.int32)
    valid_len = tl.minimum(pos + 1, TOPK)
    start = pos - valid_len + 1
    if HAS_FLOOR:
        floor_value = tl.load(floor_ptr + row * FLOOR_STRIDE).to(tl.int32)
        start = tl.maximum(start, floor_value)
        valid_len = tl.maximum(pos - start + 1, 0)
    if HAS_LIVE:
        live = tl.load(live_ptr + row * LIVE_STRIDE) != 0
        valid_len = tl.where(live, valid_len, 0)

    tl.store(
        idx_ptr + row * IDX_STRIDE + col,
        tl.where(col < valid_len, start + col, -1),
        mask=col < TOPK,
    )
    # Uniform per program, so exactly one column block publishes the length.
    if col_block == 0:
        tl.store(len_ptr + row * LEN_STRIDE, valid_len)


@triton.jit
def _fill_cmp_lengths_kernel(
    pos_ptr,
    live_ptr,
    dst_ptr,
    POS_STRIDE,
    LIVE_STRIDE,
    DST_STRIDE,
    n_rows,
    index_topk,
    RATIO: tl.constexpr,
    HAS_LIVE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """``min((pos + 1) // RATIO, index_topk)``, zeroed on dead rows."""
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n_rows
    pos = tl.load(pos_ptr + off * POS_STRIDE, mask=mask, other=0).to(tl.int32)
    lens = tl.minimum((pos + 1) // RATIO, index_topk)
    if HAS_LIVE:
        live = tl.load(live_ptr + off * LIVE_STRIDE, mask=mask, other=0) != 0
        lens = tl.where(live, lens, 0)
    tl.store(dst_ptr + off * DST_STRIDE, lens, mask=mask)


def fill_window_metadata(
    positions: torch.Tensor,
    live_mask: Optional[torch.Tensor],
    indices: torch.Tensor,
    lengths: torch.Tensor,
    floor: Optional[torch.Tensor] = None,
) -> None:
    """Fused replacement for the torch window-buffer chain, in place.

    ``indices`` is ``[rows, 1, TOPK]`` and ``lengths`` is ``[rows, 1]``.  Rows
    may be strided (a padded view of a larger buffer); only the innermost
    dimension has to be unit stride, because ``col`` addresses it directly.
    """
    n_rows = int(indices.shape[0])
    topk = int(indices.shape[-1])
    assert indices.stride(-1) == 1, f"indices innermost stride {indices.stride()}"
    assert lengths.stride(-1) == 1, f"lengths innermost stride {lengths.stride()}"
    assert indices.dtype is torch.int32, indices.dtype
    assert lengths.dtype is torch.int32, lengths.dtype

    block = _BLOCK if topk >= _BLOCK else triton.next_power_of_2(topk)
    n_col_blocks = triton.cdiv(topk, block)

    pos = positions.reshape(-1)
    # Unused pointers are never dereferenced: the variant is a constexpr.
    live = pos if live_mask is None else live_mask.reshape(-1)
    flr = pos if floor is None else floor.reshape(-1)
    _fill_window_metadata_kernel[(n_rows * n_col_blocks,)](
        pos,
        live,
        flr,
        indices,
        lengths,
        pos.stride(0),
        live.stride(0),
        flr.stride(0),
        indices.stride(0),
        lengths.stride(0),
        N_COL_BLOCKS=n_col_blocks,
        TOPK=topk,
        HAS_LIVE=live_mask is not None,
        HAS_FLOOR=floor is not None,
        BLOCK=block,
    )


def fill_cmp_lengths(
    positions: torch.Tensor,
    live_mask: Optional[torch.Tensor],
    dst: torch.Tensor,
    ratio: int,
    index_topk: int,
) -> None:
    """Fused replacement for one ratio's compressed top-k length buffer.

    ``dst`` is ``[rows, 1]`` and may be a strided view; one int32 value per row
    is written through its row stride.
    """
    assert dst.stride(-1) == 1, f"dst innermost stride {dst.stride()}"
    assert dst.dtype is torch.int32, dst.dtype

    n_rows = int(dst.shape[0])
    pos = positions.reshape(-1)
    live = pos if live_mask is None else live_mask.reshape(-1)
    _fill_cmp_lengths_kernel[(triton.cdiv(n_rows, _BLOCK),)](
        pos,
        live,
        dst,
        pos.stride(0),
        live.stride(0),
        dst.stride(0),
        n_rows,
        int(index_topk),
        RATIO=int(ratio),
        HAS_LIVE=live_mask is not None,
        BLOCK=_BLOCK,
    )
