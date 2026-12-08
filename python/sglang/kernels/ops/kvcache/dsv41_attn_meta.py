"""Fill the FlashMLA per-row window indices/lengths and compressed top-k lengths.

The eager PyTorch builders (``_dsv41_fill_window_buffers`` /
``_dsv41_fill_cmp_lengths``) issue a ``maximum/arange/full/lt/where/copy``
chain per row every decode/verify step. These kernels collapse each into one
launch; the arithmetic is identical.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _fill_window_kernel(
    Pos,
    Floor,
    Live,
    Indices,
    Lengths,
    T,
    TOPK: tl.constexpr,
    TOPK_P2: tl.constexpr,
    HAS_FLOOR: tl.constexpr,
    HAS_LIVE: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= T:
        return
    pos = tl.load(Pos + row).to(tl.int64)
    valid_len = tl.minimum(pos + 1, TOPK)
    window_start = pos - valid_len + 1
    if HAS_FLOOR:
        floor = tl.load(Floor + row).to(tl.int64)
        window_start = tl.maximum(window_start, floor)
        valid_len = tl.maximum(pos - window_start + 1, 0)
    if HAS_LIVE:
        live = tl.load(Live + row)
        valid_len = tl.where(live, valid_len, 0)
    offs = tl.arange(0, TOPK_P2)
    mask = offs < TOPK
    ids = tl.where(offs < valid_len, window_start + offs, -1)
    tl.store(Indices + row * TOPK + offs, ids.to(tl.int32), mask)
    tl.store(Lengths + row, valid_len.to(tl.int32))


@triton.jit
def _fill_cmp_kernel(
    Pos,
    Live,
    Out,
    T,
    RATIO: tl.constexpr,
    TOPK: tl.constexpr,
    HAS_LIVE: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= T:
        return
    pos = tl.load(Pos + row).to(tl.int64)
    lens = tl.minimum((pos + 1) // RATIO, TOPK)
    if HAS_LIVE:
        live = tl.load(Live + row)
        lens = tl.where(live, lens, 0)
    tl.store(Out + row, lens.to(tl.int32))


def fill_window(positions, floor, live, indices, lengths, topk: int) -> None:
    """Write ``[T, topk]`` window indices and ``[T]`` lengths in place."""
    t = int(positions.numel())
    if t == 0:
        return
    positions = positions.contiguous()
    floor_arg = positions if floor is None else floor.contiguous()
    live_arg = positions if live is None else live.contiguous()
    _fill_window_kernel[(t,)](
        positions,
        floor_arg,
        live_arg,
        indices,
        lengths,
        t,
        int(topk),
        triton.next_power_of_2(int(topk)),
        floor is not None,
        live is not None,
        num_warps=4,
    )


def fill_cmp(positions, live, dst, ratio: int, topk: int) -> None:
    """Write ``[T]`` compressed top-k lengths in place."""
    t = int(positions.numel())
    if t == 0:
        return
    positions = positions.contiguous()
    live_arg = positions if live is None else live.contiguous()
    _fill_cmp_kernel[(t,)](
        positions,
        live_arg,
        dst,
        t,
        int(ratio),
        int(topk),
        live is not None,
        num_warps=1,
    )
