"""Build C1 and C2 compressor selectors for the static DSv4.1 Verify graph."""

import torch
import triton
import triton.language as tl


@triton.jit
def _fill_verify_compress_rows_kernel(
    positions,
    out_loc,
    live_rows,
    c1_pos,
    c1_loc,
    c2_pos,
    c2_loc,
    WIDTH: tl.constexpr,
    TOKENS: tl.constexpr,
    C2_CAPACITY: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    SKIP_SLOT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program owns the complete, at-most-48-token Verify window. Its
    # integer scan preserves request-major order across the whole batch.
    row = tl.arange(0, BLOCK)
    valid = row < TOKENS
    pos = tl.load(positions + row, valid, other=0).to(tl.int64)
    slot = tl.load(out_loc + row, valid, other=0).to(tl.int64)
    live = tl.load(live_rows + row // WIDTH, valid, other=0) > 0
    keep = valid & live & (slot >= PAGE_SIZE)

    tl.store(c1_pos + row, tl.where(keep, pos, 0), valid)
    tl.store(c1_loc + row, tl.where(keep, slot, SKIP_SLOT), valid)

    parity = pos & 1
    selected = keep & (parity != 0)
    prefix = tl.cumsum(selected.to(tl.int32))
    rank = prefix - 1
    write = selected & (rank < C2_CAPACITY)
    tl.store(c2_pos + rank, pos - parity, write)
    tl.store(c2_loc + rank, slot >> 1, write)

    # Every written rank is unique, and no rank can be in the unwritten tail.
    # Replays overwrite the tail as well, even when this batch is all idle.
    used = tl.max(prefix, axis=0)
    tail = (row >= used) & (row < C2_CAPACITY)
    tl.store(c2_pos + row, 0, tail)
    tl.store(c2_loc + row, SKIP_SLOT, tail)


def try_fill_verify_compress_rows(
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    live_rows: torch.Tensor,
    c1_pos: torch.Tensor,
    c1_loc: torch.Tensor,
    c2_pos: torch.Tensor,
    c2_loc: torch.Tensor,
    *,
    width: int,
    page_size: int,
    skip_slot: int,
) -> bool:
    """Write the four graph-owned selector buffers for a supported A5 Verify bucket."""
    tokens = positions.numel()
    requests = live_rows.numel()
    capacity = c2_pos.numel()
    if (
        width != 6
        or requests not in (1, 2, 4, 8)
        or tokens != requests * width
        or not 0 < capacity <= tokens
        or out_loc.numel() != tokens
        or c1_pos.numel() != tokens
        or c1_loc.numel() != tokens
        or c2_loc.numel() != capacity
        or positions.device.type != "npu"
    ):
        return False

    tensors = (positions, out_loc, live_rows, c1_pos, c1_loc, c2_pos, c2_loc)
    if any(
        tensor.ndim != 1
        or not tensor.is_contiguous()
        or tensor.device != positions.device
        for tensor in tensors
    ):
        return False

    integer_types = (torch.int32, torch.int64)
    if (
        positions.dtype not in integer_types
        or out_loc.dtype not in integer_types
        or live_rows.dtype not in (torch.bool, *integer_types)
        or c1_pos.dtype != torch.int64
        or c2_pos.dtype != torch.int64
        or c1_loc.dtype != torch.int32
        or c2_loc.dtype != torch.int32
    ):
        return False

    _fill_verify_compress_rows_kernel[(1,)](
        positions,
        out_loc,
        live_rows,
        c1_pos,
        c1_loc,
        c2_pos,
        c2_loc,
        WIDTH=width,
        TOKENS=tokens,
        C2_CAPACITY=capacity,
        PAGE_SIZE=page_size,
        SKIP_SLOT=skip_slot,
        BLOCK=triton.next_power_of_2(tokens),
        num_warps=1,
    )
    return True
