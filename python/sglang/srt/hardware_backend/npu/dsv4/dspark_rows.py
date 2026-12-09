"""Device metadata shared across the fused DSpark stages of one verify block."""

import torch
import triton
import triton.language as tl


@triton.jit
def _prepare_rows(
    P, POS32, BOUND, VALID, SLOTS, SLOT32, rows, pos_stride, slot_stride,
    WITH_SLOTS: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = row < rows
    tl.store(POS32 + row, tl.load(P + row * pos_stride, live, other=0).to(tl.int32), live)
    tl.store(VALID + row, row < tl.load(BOUND), live)
    if WITH_SLOTS:
        slots = tl.load(SLOTS + row * slot_stride, live, other=0).to(tl.int32)
        tl.store(SLOT32 + row, slots, live)


def prepare_positions_and_mask(positions, bound, slots=None):
    rows = positions.numel()
    pos32 = torch.empty(rows, device=positions.device, dtype=torch.int32)
    valid = torch.empty(rows, device=positions.device, dtype=torch.bool)
    slot32 = torch.empty_like(pos32) if slots is not None else None
    _prepare_rows[(triton.cdiv(rows, 128),)](
        positions, pos32, bound, valid, slots, slot32, rows, positions.stride(0),
        slots.stride(0) if slots is not None else 0,
        WITH_SLOTS=slots is not None, BLOCK=128,
    )
    return pos32, valid, slot32


@triton.jit
def _clear_swa_rows(
    X,
    SF,
    LENGTH,
    xs0,
    xs1,
    xs2,
    ss0,
    ss1,
    ss2,
    ls,
    WIDTH: tl.constexpr,
    SCALES: tl.constexpr,
    X_TILE: tl.constexpr,
    SF_TILE: tl.constexpr,
):
    row, group = tl.program_id(0), tl.program_id(1)
    if tl.load(LENGTH + row * ls) == 0:
        col = tl.arange(0, X_TILE)
        sc = tl.arange(0, SF_TILE)
        tl.store(X + row * xs0 + group * xs1 + col * xs2, 0, col < WIDTH)
        tl.store(SF + row * ss0 + group * ss1 + sc * ss2, 0, sc < SCALES)


def clear_empty_swa_rows(values, scales, lengths):
    """An empty live query needs zero attention; the MoE still routes its residual."""
    rows, groups, width = values.shape
    lengths = lengths.reshape(-1)
    _clear_swa_rows[(rows, groups)](
        values.view(torch.int8),
        scales,
        lengths,
        *values.stride(),
        *scales.stride(),
        lengths.stride(0),
        WIDTH=width,
        SCALES=scales.shape[-1],
        X_TILE=triton.next_power_of_2(width),
        SF_TILE=triton.next_power_of_2(scales.shape[-1]),
    )
