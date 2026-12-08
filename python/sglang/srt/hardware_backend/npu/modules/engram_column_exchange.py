"""Assemble replies from the row shards that overlap each Engram column."""

import torch
import triton
import triton.language as tl


@triton.jit
def _assemble_engram_replies(
    replies,
    reply_slots,
    output,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    DIM: tl.constexpr,
    OWNER_LANES: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
):
    row_column = tl.program_id(0)
    row = row_column // COLS
    column = row_column % COLS
    d = tl.arange(0, BLOCK_DIM)
    value = tl.full((BLOCK_DIM,), 0, tl.float32)
    for lane in tl.static_range(OWNER_LANES):
        slot = tl.load(reply_slots + column * OWNER_LANES + lane)
        reply = tl.load(
            replies + (slot * ROWS + row) * DIM + d,
            mask=(slot < NUM_SLOTS) & (d < DIM),
            other=0,
        )
        # Exactly one owner has the row. The rest contribute positive zero.
        value += reply.to(tl.float32)
    tl.store(output + row_column * DIM + d, value, mask=d < DIM)


def assemble_engram_replies(
    replies: torch.Tensor, reply_slots: torch.Tensor
) -> torch.Tensor:
    """Read contiguous [slot, token, dim] replies into [token, column * dim]."""
    num_slots, rows, dim = replies.shape
    columns, owner_lanes = reply_slots.shape
    output = replies.new_empty((rows, columns * dim))
    _assemble_engram_replies[(rows * columns,)](
        replies,
        reply_slots,
        output,
        rows,
        columns,
        dim,
        owner_lanes,
        num_slots,
        triton.next_power_of_2(dim),
    )
    return output
