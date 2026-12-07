"""Fuse the DSpark draft commit KV normalization + RoPE + sink for three stages.

``store_commit_kv`` writes the three draft stages' SWA rows after every verify
step. The eager path calls ``npu_rms_norm`` -> ``get_cos_sin`` ->
``inplace_partial_rotary_mul`` -> ``_dead_rows_to_sink`` once per stage before
the per-layer V4 FP8 store. ``commit_kv_norm_rope`` collapses the three stages
into one launch and writes the normalized/rotated bf16 rows into a dense
scratch, leaving the validated ``kv_compress_epilog`` writer to do the FP8
packing. ``commit_kv_norm_rope_quant`` goes further and folds that 608-byte
``fp8_bf16`` packing into the same launch, dropping the three epilog calls.
"""

import torch
import triton
import triton.language as tl

_ROPE = 64
_NOPE = 448
_DIM = 512


@triton.jit
def _commit_kv_kernel(
    KV,
    RSTD,
    G0,
    G1,
    G2,
    C0,
    C1,
    C2,
    S0,
    S1,
    S2,
    I0,
    I1,
    I2,
    O0,
    O1,
    O2,
    SO0,
    SO1,
    SO2,
    ROWS,
    SINK,
    BLOCK: tl.constexpr,
    DIM: tl.constexpr,
    NOPE: tl.constexpr,
    NOPE_P2: tl.constexpr,
    ROPE: tl.constexpr,
):
    layer = tl.program_id(0) % 3
    row = (tl.program_id(0) // 3) * BLOCK + tl.arange(0, BLOCK)
    mask = row < ROWS

    if layer == 0:
        g, c, s, slots, out, slot_out = G0, C0, S0, I0, O0, SO0
    elif layer == 1:
        g, c, s, slots, out, slot_out = G1, C1, S1, I1, O1, SO1
    else:
        g, c, s, slots, out, slot_out = G2, C2, S2, I2, O2, SO2

    inv = tl.load(RSTD + row * 3 + layer, mask, 0.0)
    # KV is [rows, 3, 512]; rstd is [rows, 3].
    base = (row[:, None] * 3 + layer) * DIM
    slot = tl.load(slots + row, mask, -1)
    dead = slot < 0
    slot = tl.where(dead, SINK, slot)
    tl.store(slot_out + row, slot.to(tl.int32), mask)

    # NoPE: RMSNorm scale is per row, gamma per dim; cast to bf16 to match the
    # op's output dtype before the rope tail is applied.
    dim_n = tl.arange(0, NOPE_P2)
    n_mask = mask[:, None] & (dim_n[None, :] < NOPE)
    x_n = tl.load(KV + base + dim_n[None, :], n_mask, 0.0).to(tl.float32)
    gamma_n = tl.load(g + dim_n).to(tl.float32)
    x_n = (x_n * inv[:, None] * gamma_n[None, :]).to(tl.bfloat16).to(tl.float32)
    x_n = tl.where(dead[:, None], 0.0, x_n)
    tl.store(out + row[:, None] * DIM + dim_n[None, :], x_n.to(tl.bfloat16), n_mask)

    # RoPE tail: interleaved pairs, so the partner value is the normed KV at
    # dim ^ 1. Load that neighbor directly instead of gathering the full row.
    rd = tl.arange(0, ROPE)
    rd_idx = rd ^ 1
    r_mask = mask[:, None]
    kv_r = tl.load(KV + base + (NOPE + rd)[None, :], r_mask, 0.0).to(tl.float32)
    kv_rn = tl.load(KV + base + (NOPE + rd_idx)[None, :], r_mask, 0.0).to(tl.float32)
    gamma_r = tl.load(g + NOPE + rd).to(tl.float32)
    gamma_rn = tl.load(g + NOPE + rd_idx).to(tl.float32)
    x_r = (kv_r * inv[:, None] * gamma_r[None, :]).to(tl.bfloat16).to(tl.float32)
    x_rn = (kv_rn * inv[:, None] * gamma_rn[None, :]).to(tl.bfloat16).to(tl.float32)
    cos = tl.load(c + row[:, None] * ROPE + rd[None, :], r_mask, 0.0).to(tl.float32)
    sin = tl.load(s + row[:, None] * ROPE + rd[None, :], r_mask, 0.0).to(tl.float32)
    partner = tl.where(rd[None, :] % 2 == 0, -x_rn, x_rn)
    rot = x_r * cos + partner * sin
    rot = tl.where(dead[:, None], 0.0, rot)
    tl.store(out + row[:, None] * DIM + NOPE + rd[None, :], rot.to(tl.bfloat16), r_mask)


def commit_kv_norm_rope(
    kv_stacked: torch.Tensor,
    rstd: torch.Tensor,
    gammas,
    cos,
    sin,
    slots,
    outs,
    slot_outs,
    sink: int,
    rows: int,
    block: int = 4,
) -> None:
    """Write the three stages' normalized/rotated bf16 rows and sink slots.

    ``kv_stacked`` is ``[rows, 3, 512]``; ``rstd`` is ``[rows, 3]``; ``gammas``,
    ``cos``, ``sin``, ``slots``, ``outs`` and ``slot_outs`` are three-element
    lists. Dead rows (slot < 0) are zeroed and redirected to ``sink``.
    """
    if rows == 0:
        return
    grid = (3 * triton.cdiv(rows, block),)
    _commit_kv_kernel[grid](
        kv_stacked,
        rstd,
        gammas[0],
        gammas[1],
        gammas[2],
        cos[0],
        cos[1],
        cos[2],
        sin[0],
        sin[1],
        sin[2],
        slots[0],
        slots[1],
        slots[2],
        outs[0],
        outs[1],
        outs[2],
        slot_outs[0],
        slot_outs[1],
        slot_outs[2],
        rows,
        int(sink),
        block,
        _DIM,
        _NOPE,
        512,
        _ROPE,
        num_warps=4,
    )


_ROW_BYTES = 608
_GROUP = 64
_GROUPS = _NOPE // _GROUP
_SCALE_OFF_BF16 = (_ROPE * 2 + _NOPE) // 2
_QUANT_OFF_BYTES = _ROPE * 2


@triton.jit
def _commit_kv_quant_kernel(
    KV,
    RSTD,
    G0,
    G1,
    G2,
    C0,
    C1,
    C2,
    S0,
    S1,
    S2,
    I0,
    I1,
    I2,
    BU0,
    BU1,
    BU2,
    BF0,
    BF1,
    BF2,
    SO0,
    SO1,
    SO2,
    ROWS,
    SINK,
    BLOCK: tl.constexpr,
    DIM: tl.constexpr,
    NOPE: tl.constexpr,
    ROPE: tl.constexpr,
    GROUP: tl.constexpr,
    GROUPS: tl.constexpr,
    GROUP_P2: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    SCALE_OFF_BF16: tl.constexpr,
    QUANT_OFF_BYTES: tl.constexpr,
):
    """Norm + rope + V4 608B FP8 quant + store for one draft stage.

    The row layout matches ``kv_compress_epilog`` (``fp8_bf16``): 128 bytes of
    bf16 rope, 448 fp8 NoPE bytes, then seven bf16 group scales. Each 64-wide
    group uses ``scale = max(2**ceil(log2(amax / 448)), 2**-22)``.
    """
    layer = tl.program_id(0) % 3
    row = (tl.program_id(0) // 3) * BLOCK + tl.arange(0, BLOCK)
    mask = row < ROWS

    if layer == 0:
        g, c, s, slots, bu, bf, slot_out = G0, C0, S0, I0, BU0, BF0, SO0
    elif layer == 1:
        g, c, s, slots, bu, bf, slot_out = G1, C1, S1, I1, BU1, BF1, SO1
    else:
        g, c, s, slots, bu, bf, slot_out = G2, C2, S2, I2, BU2, BF2, SO2

    inv = tl.load(RSTD + row * 3 + layer, mask, 0.0)
    slot = tl.load(slots + row, mask, -1)
    dead = slot < 0
    slot = tl.where(dead, SINK, slot)
    tl.store(slot_out + row, slot.to(tl.int32), mask)

    base2 = (row[:, None] * 3 + layer) * DIM
    base3 = (row[:, None, None] * 3 + layer) * DIM

    # NoPE: norm, then per-64-group MXFP8 scale/quant.
    gi = tl.arange(0, GROUP_P2)
    di = tl.arange(0, GROUP)
    gmask = gi < GROUPS
    offs2 = gi[:, None] * GROUP + di[None, :]
    offs3 = offs2[None, :, :]
    kv_n = tl.load(
        KV + base3 + offs3, mask[:, None, None] & gmask[None, :, None], 0.0
    ).to(tl.float32)
    gamma_n = tl.load(g + offs2, mask=gmask[:, None], other=0.0).to(tl.float32)
    x_n = (kv_n * inv[:, None, None] * gamma_n[None, :, :]).to(tl.bfloat16).to(
        tl.float32
    )
    x_n = tl.where(dead[:, None, None], 0.0, x_n)
    amax = tl.max(tl.abs(x_n), axis=2)
    scale = amax / 448.0
    # CANN's epilog floors the per-group scale at 2**-22, so all-zero and
    # tiny-amax groups both land on 2**-22 rather than 1.0.
    scale = tl.where(scale > 0, scale, 2.0**-22)
    scale = tl.exp2(tl.ceil(tl.log2(scale)))
    scale = tl.maximum(scale, 2.0**-22)
    q = tl.clamp(x_n / scale[:, :, None], -448.0, 448.0).to(tl.float8e4nv)

    # RoPE tail: interleaved pairs, partner is the normed KV at dim ^ 1.
    rd = tl.arange(0, ROPE)
    rd_idx = rd ^ 1
    kv_r = tl.load(KV + base2 + (NOPE + rd)[None, :], mask[:, None], 0.0).to(
        tl.float32
    )
    kv_rn = tl.load(KV + base2 + (NOPE + rd_idx)[None, :], mask[:, None], 0.0).to(
        tl.float32
    )
    gamma_r = tl.load(g + NOPE + rd).to(tl.float32)
    gamma_rn = tl.load(g + NOPE + rd_idx).to(tl.float32)
    x_r = (kv_r * inv[:, None] * gamma_r[None, :]).to(tl.bfloat16).to(tl.float32)
    x_rn = (kv_rn * inv[:, None] * gamma_rn[None, :]).to(tl.bfloat16).to(tl.float32)
    cos = tl.load(c + row[:, None] * ROPE + rd[None, :], mask[:, None], 0.0).to(
        tl.float32
    )
    sin = tl.load(s + row[:, None] * ROPE + rd[None, :], mask[:, None], 0.0).to(
        tl.float32
    )
    partner = tl.where(rd[None, :] % 2 == 0, -x_rn, x_rn)
    rot = x_r * cos + partner * sin
    rot = tl.where(dead[:, None], 0.0, rot)

    bf_base = slot[:, None] * (ROW_BYTES // 2)
    tl.store(bf + bf_base + rd[None, :], rot.to(tl.bfloat16), mask[:, None])
    tl.store(
        bf + bf_base + SCALE_OFF_BF16 + gi[None, :],
        scale.to(tl.bfloat16),
        mask[:, None] & gmask[None, :],
    )
    bu_base = slot[:, None, None] * ROW_BYTES
    tl.store(
        bu + bu_base + QUANT_OFF_BYTES + offs3,
        q.to(tl.uint8, bitcast=True),
        mask[:, None, None] & gmask[None, :, None],
    )


def commit_kv_norm_rope_quant(
    kv_stacked: torch.Tensor,
    rstd: torch.Tensor,
    gammas,
    cos,
    sin,
    slots,
    bufs_u8,
    bufs_bf16,
    slot_outs,
    sink: int,
    rows: int,
    block: int = 4,
) -> None:
    """Fused norm/rope/quant/store into the V4 608B draft ring rows."""
    if rows == 0:
        return
    grid = (3 * triton.cdiv(rows, block),)
    _commit_kv_quant_kernel[grid](
        kv_stacked,
        rstd,
        gammas[0],
        gammas[1],
        gammas[2],
        cos[0],
        cos[1],
        cos[2],
        sin[0],
        sin[1],
        sin[2],
        slots[0],
        slots[1],
        slots[2],
        bufs_u8[0],
        bufs_u8[1],
        bufs_u8[2],
        bufs_bf16[0],
        bufs_bf16[1],
        bufs_bf16[2],
        slot_outs[0],
        slot_outs[1],
        slot_outs[2],
        rows,
        int(sink),
        block,
        _DIM,
        _NOPE,
        _ROPE,
        _GROUP,
        _GROUPS,
        8,
        _ROW_BYTES,
        _SCALE_OFF_BF16,
        _QUANT_OFF_BYTES,
        num_warps=4,
    )
