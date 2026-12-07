# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM-Ascend's fixed MXFP4 writer, with SGLang flat-slot addressing.

Source: linfeng-yuan/vllm-ascend@d5b83dd35b76a0a30457439ad1f1e5eadf328042
vllm_ascend/ops/triton/quantize_mxfp4_indexer.py. The quantization and store
body is preserved; the input coordinate pair becomes flat_slot // PAGE_ROWS
and flat_slot % PAGE_ROWS. Optional upstream query/folded writes stay disabled
at the SGLang call site. DATA/SF use views of the native combined-page storage.
"""

import triton
import triton.language as tl


@triton.jit
def _select_group_value(group, value0, value1, value2, value3):
    return tl.where(
        group == 0,
        value0,
        tl.where(group == 1, value1, tl.where(group == 2, value2, value3)),
    )


@triton.jit
def _ceil_e8m0_scale_byte(scale):
    """Encode ceil(log2(scale)) as a finite E8M0 exponent byte."""
    bits = scale.to(tl.int32, bitcast=True)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    exponent += mantissa != 0
    return tl.minimum(tl.maximum(exponent, 1), 254)


@triton.jit
def _fp4_e2m1_code(value):
    """Match the reference's lower-code tie break and signed-zero encoding."""
    magnitude = tl.minimum(tl.abs(value), 6.0)
    code = (magnitude > 0.25).to(tl.uint8)
    code += (magnitude > 0.75).to(tl.uint8)
    code += (magnitude > 1.25).to(tl.uint8)
    code += (magnitude > 1.75).to(tl.uint8)
    code += (magnitude > 2.5).to(tl.uint8)
    code += (magnitude > 3.5).to(tl.uint8)
    code += (magnitude > 5.0).to(tl.uint8)
    # Keep a negative-zero code for negative values quantized to zero, exactly
    # like ``_pack_fp4``. IEEE negative zero itself compares equal to zero.
    sign = (value < 0).to(tl.uint8)
    return code | (sign << 3)


@triton.jit
def write_mxfp4_indexer_cache_kernel(
    input_ptr,
    slots_ptr,
    data_cache_ptr,
    scale_cache_ptr,
    folded_ptr,
    query_sf_ptr,
    head_weight_ptr,
    dense_sf_ptr,
    bf16_weight_ptr,
    Heads: tl.constexpr,
    token_heads,
    DATA_PAGE_STRIDE,
    DATA_ROW_STRIDE,
    SCALE_PAGE_STRIDE,
    SCALE_ROW_STRIDE,
    folded_page_stride,
    folded_group_stride,
    PAGE_ROWS: tl.constexpr,
    FoldRows: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    GROUP_COUNT: tl.constexpr,
):
    row = tl.program_id(0)
    # Index K may be padding while the corresponding decode query is live.
    # Format every query row, independently of the K write mask below.
    if Heads:
        i = row * Heads + tl.arange(0, Heads)
        packed_sf = tl.load(query_sf_ptr + i)
        tl.store(dense_sf_ptr + i, packed_sf.to(tl.int16))
        tl.store(dense_sf_ptr + token_heads + i, (packed_sf >> 16).to(tl.int16))
        tl.store(bf16_weight_ptr + i, tl.load(head_weight_ptr + i).to(tl.bfloat16))
    # Cache page strides can make the byte offset exceed INT32_MAX even when
    # the page index itself fits in int32 (for example, page 16384 with a
    # 128-KiB page starts at byte 2**31).  Widen before multiplying by the
    # strides so Triton performs the address calculation in 64 bits.
    flat_slot = tl.load(slots_ptr + row).to(tl.int64)
    page = flat_slot // PAGE_ROWS
    slot = flat_slot % PAGE_ROWS
    valid = flat_slot >= 0
    offsets = tl.arange(0, BLOCK_WIDTH)
    values = tl.load(input_ptr + row * BLOCK_WIDTH + offsets).to(tl.float32)
    magnitudes = tl.abs(values)

    amax0 = tl.max(tl.where(offsets < GROUP_SIZE, magnitudes, 0.0), axis=0)
    amax1 = tl.max(
        tl.where((offsets >= GROUP_SIZE) & (offsets < 2 * GROUP_SIZE), magnitudes, 0.0),
        axis=0,
    )
    amax2 = tl.max(
        tl.where(
            (offsets >= 2 * GROUP_SIZE) & (offsets < 3 * GROUP_SIZE), magnitudes, 0.0
        ),
        axis=0,
    )
    amax3 = tl.max(tl.where(offsets >= 3 * GROUP_SIZE, magnitudes, 0.0), axis=0)
    min_amax = 6.0 * 2.0**-126
    exponent0 = _ceil_e8m0_scale_byte(tl.maximum(amax0, min_amax) / 6.0)
    exponent1 = _ceil_e8m0_scale_byte(tl.maximum(amax1, min_amax) / 6.0)
    exponent2 = _ceil_e8m0_scale_byte(tl.maximum(amax2, min_amax) / 6.0)
    exponent3 = _ceil_e8m0_scale_byte(tl.maximum(amax3, min_amax) / 6.0)

    group_offsets = tl.arange(0, GROUP_COUNT)
    exponents = _select_group_value(
        group_offsets,
        exponent0,
        exponent1,
        exponent2,
        exponent3,
    )
    scale_base = page * SCALE_PAGE_STRIDE + slot * SCALE_ROW_STRIDE
    tl.store(scale_cache_ptr + scale_base + group_offsets, exponents, mask=valid)

    pair_offsets = tl.arange(0, BLOCK_WIDTH // 2)
    even_offsets = pair_offsets * 2
    odd_offsets = even_offsets + 1
    even_exponent = _select_group_value(
        even_offsets // GROUP_SIZE,
        exponent0,
        exponent1,
        exponent2,
        exponent3,
    )
    odd_exponent = _select_group_value(
        odd_offsets // GROUP_SIZE,
        exponent0,
        exponent1,
        exponent2,
        exponent3,
    )
    even_scale = (even_exponent << 23).to(tl.float32, bitcast=True)
    odd_scale = (odd_exponent << 23).to(tl.float32, bitcast=True)
    even = (
        tl.load(input_ptr + row * BLOCK_WIDTH + even_offsets).to(tl.float32)
        / even_scale
    )
    odd = (
        tl.load(input_ptr + row * BLOCK_WIDTH + odd_offsets).to(tl.float32) / odd_scale
    )
    packed = (_fp4_e2m1_code(even) & 0x0F) | ((_fp4_e2m1_code(odd) & 0x0F) << 4)
    data_base = page * DATA_PAGE_STRIDE + slot * DATA_ROW_STRIDE
    tl.store(data_cache_ptr + data_base + pair_offsets, packed, mask=valid)
    if FoldRows:
        group = slot // FoldRows
        lane = slot % FoldRows
        group_base = (
            folded_ptr + page * folded_page_stride + group * folded_group_stride
        )
        key_bytes = BLOCK_WIDTH // 2
        tl.store(group_base + lane * key_bytes + pair_offsets, packed, mask=valid)
        tl.store(
            group_base + FoldRows * key_bytes + lane * GROUP_COUNT + group_offsets,
            exponents,
            mask=valid,
        )
