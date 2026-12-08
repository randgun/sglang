# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vllm-ascend d5b83dd, ops/triton/engram_lookup.py
# (_engram_int8_gather_dequant_kernel), for SGLang's row-sharded MXFP8 table.

import torch
import triton
import triton.language as tl


@triton.jit
def _gather_engram_rows(
    weight,
    scale,
    ids,
    out,
    row_start,
    row_end,
    ids_stride_t,
    ids_stride_h,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0)
    token, head = (row // HEADS).to(tl.int64), row % HEADS
    global_id = tl.load(ids + token * ids_stride_t + head * ids_stride_h).to(tl.int64)
    owned = (global_id >= row_start) & (global_id < row_end)
    local_id = tl.where(owned, global_id - row_start, 0)
    cols = tl.arange(0, WIDTH)
    codes = tl.load(weight + local_id * WIDTH + cols)
    groups: tl.constexpr = WIDTH // 32
    # One HCCL payload per token: all FP8 bytes, then all E8M0 bytes.
    # Nonowners contribute zero *bytes* to the integer sum, not a unit scale.
    dst = out + token * HEADS * (WIDTH + groups)
    tl.store(dst + head * WIDTH + cols, tl.where(owned, codes, 0))
    g = tl.arange(0, groups)
    sf = tl.load(scale + local_id * groups + g)
    tl.store(dst + HEADS * WIDTH + head * groups + g, tl.where(owned, sf, 0))


def gather_engram_rows(weight, scale, ids, *, row_start: int):
    """Look up global [T,H] IDs, returning uint8 [T,H*D + H*D/32]."""
    rows, dim = weight.shape
    tokens, heads = ids.shape
    groups = dim // 32
    assert weight.dtype == torch.float8_e4m3fn and weight.is_contiguous()
    assert scale.dtype in (torch.float8_e8m0fnu, torch.uint8) and scale.is_contiguous()
    assert scale.shape == (rows, groups) and dim >= 32 and (dim & (dim - 1)) == 0
    out = weight.new_empty((tokens, heads * (dim + groups)), dtype=torch.uint8)
    if out.numel() == 0:
        return out
    if rows == 0:
        return out.zero_()
    _gather_engram_rows[(ids.numel(),)](
        weight.view(torch.uint8),
        scale.view(torch.uint8),
        ids,
        out,
        row_start,
        row_start + rows,
        *ids.stride(),
        HEADS=heads,
        WIDTH=dim,
        num_warps=4,
    )
    return out


def unpack_engram_rows(packed: torch.Tensor, width: int):
    """Recover WKV's two planes from a full row or column owners' row chunks."""
    if packed.ndim == 2:
        packed = packed.unsqueeze(0)
    owners, tokens, stride = packed.shape
    shard = width // owners
    assert width % owners == 0 and shard % 64 == 0 and stride == shard + shard // 32
    # Each owner sends [its codes | its scales]. Join like planes across
    # owners, in hash-column order, rather than concatenating their packets.
    values, scales = packed.split([shard, shard // 32], dim=-1)
    return (
        values.transpose(0, 1)
        .contiguous()
        .view(torch.float8_e4m3fn)
        .view(tokens, width),
        scales.transpose(0, 1)
        .contiguous()
        .view(torch.float8_e8m0fnu)
        .view(tokens, width // 64, 2),
    )
