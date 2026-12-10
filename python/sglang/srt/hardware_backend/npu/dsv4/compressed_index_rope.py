"""Prepare compressed KV and Index-K RoPE rows from one FP32 lookup."""

import torch
import triton
import triton.language as tl


@triton.jit
def _compressed_index_rope_kernel(
    X,
    POS,
    SLOTS,
    COS,
    SIN,
    KV,
    ROW_COS,
    ROW_SIN,
    INDEX_SLOTS,
    DIM: tl.constexpr,
    ROTARY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    pos = tl.load(POS + row).to(tl.int64)
    # Preserve the signed -1 padding slot consumed by Index-K.
    tl.store(INDEX_SLOTS + row, tl.load(SLOTS + row).to(tl.int64))
    col = tl.arange(0, BLOCK)
    pair = tl.arange(0, ROTARY // 2)
    rotary_col = tl.arange(0, ROTARY)
    cos = tl.load(COS + pos * ROTARY + rotary_col)
    sin = tl.load(SIN + pos * ROTARY + rotary_col)
    tl.store(ROW_COS + row * ROTARY + rotary_col, cos)
    tl.store(ROW_SIN + row * ROTARY + rotary_col, sin)
    # KV uses BF16 coefficients; Index-K takes the original FP32 rows.
    c0, c1 = tl.split(tl.reshape(cos.to(tl.bfloat16).to(tl.float32), (ROTARY // 2, 2)))
    s0, s1 = tl.split(tl.reshape(sin.to(tl.bfloat16).to(tl.float32), (ROTARY // 2, 2)))
    tail = row * DIM + DIM - ROTARY + 2 * pair
    a = tl.load(X + tail).to(tl.float32)
    b = tl.load(X + tail + 1).to(tl.float32)
    prefix = tl.load(X + row * DIM + col, col < DIM - ROTARY, 0)
    tl.store(KV + row * DIM + col, prefix, col < DIM - ROTARY)
    tl.store(KV + tail, a * c0 - b * s0)
    tl.store(KV + tail + 1, b * c1 + a * s1)


def compressed_index_rope(latent, positions, slots, cos_table, sin_table):
    rows, dim = latent.shape
    rotary = cos_table.shape[1]
    kv = torch.empty_like(latent)
    cos = cos_table.new_empty((rows, rotary))
    sin = torch.empty_like(cos)
    index_slots = slots.new_empty((rows,), dtype=torch.int64)
    if rows:
        _compressed_index_rope_kernel[(rows,)](
            latent,
            positions,
            slots,
            cos_table,
            sin_table,
            kv,
            cos,
            sin,
            index_slots,
            dim,
            rotary,
            triton.next_power_of_2(dim),
            enable_fp_fusion=False,
        )
    return kv, (cos, sin, index_slots)


@triton.jit
def _compressed_index_rows_kernel(
    POS,
    SLOTS,
    COS,
    SIN,
    ROW_COS,
    ROW_SIN,
    INDEX_SLOTS,
    ROTARY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    pos = tl.load(POS + row).to(tl.int64)
    # Preserve the signed -1 padding slot consumed by Index-K.
    tl.store(INDEX_SLOTS + row, tl.load(SLOTS + row).to(tl.int64))
    rotary_col = tl.arange(0, BLOCK)
    mask = rotary_col < ROTARY
    cos = tl.load(COS + pos * ROTARY + rotary_col, mask=mask)
    sin = tl.load(SIN + pos * ROTARY + rotary_col, mask=mask)
    tl.store(ROW_COS + row * ROTARY + rotary_col, cos, mask=mask)
    tl.store(ROW_SIN + row * ROTARY + rotary_col, sin, mask=mask)


def compressed_index_rows(positions, slots, cos_table, sin_table):
    """Gather the (cos, sin, slot) rows Index-K consumes, without the RoPE.

    The gather half of :func:`compressed_index_rope`: when a fused tail has
    already roped and stored the KV, the index step only needs the
    position-gathered FP32 coefficient rows and the int64 slot row.
    """
    rows = positions.shape[0]
    rotary = cos_table.shape[1]
    cos = cos_table.new_empty((rows, rotary))
    sin = sin_table.new_empty((rows, rotary))
    index_slots = slots.new_empty((rows,), dtype=torch.int64)
    if rows:
        _compressed_index_rows_kernel[(rows,)](
            positions,
            slots,
            cos_table,
            sin_table,
            cos,
            sin,
            index_slots,
            rotary,
            triton.next_power_of_2(rotary),
            enable_fp_fusion=False,
        )
    return cos, sin, index_slots
