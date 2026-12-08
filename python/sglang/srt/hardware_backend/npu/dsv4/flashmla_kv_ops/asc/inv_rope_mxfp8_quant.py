"""Ascend fused inverse-RoPE + MXFP8 quantization + MN-major UE8M0 scale transpose.

Fuses the three post-attention vector/layout kernels on DeepSeek-V4.1 MQSMLA:
1. Interleaved inverse RoPE on the trailing ``rotary_dim=64`` slice of each
   ``head_dim=512`` attention head (``[0:448]`` nope + ``[448:512]`` rope);
2. Per-32-element MXFP8 (``float8_e4m3fn``) quantization with the same OCP
   ``scale_alg=0`` UE8M0 scales as ``npu_dynamic_mx_quant``;
3. In-register ``[16, 8] -> [8, 16]`` ``uint16`` packed-scale transpose so scales
   land directly in DeepGEMM's MN-major ``[G, D_g // 64, T]`` storage (viewed by
   callers as ``[T, G, D_g // 64]`` with ``stride(0) == 1``), eliminating the
   standalone ``TransposeAiCore`` kernel.
"""

from typing import Any

import tile_kernels
import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

from .kv_quant import make_kv_quant_impl


@tilelang.jit(
    out_idx=None,
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
        tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True,
    },
)
def inv_rope_mxfp8_quant_tl(
    num_heads: int = 64,
    head_dim: int = 512,
    rotary_dim: int = 64,
    positions_dtype: str = "int64",
    tokens_per_tile: int = 16,
) -> Any:
    """Factory for ``[T, H, 512]`` BF16 -> ``([T, H, 512] FP8, [H*8, T] int16)``."""
    assert num_heads > 0
    assert head_dim == 512
    assert rotary_dim == 64
    assert positions_dtype in ("int32", "int64")
    assert tokens_per_tile == 16

    group_size = 32
    vl_b16 = 128
    num_chunks = head_dim // vl_b16
    rope_chunk = num_chunks - 1
    sf_words_per_head = head_dim // 64
    total_sf_rows = num_heads * sf_words_per_head
    sf_chunk_shift = (vl_b16 // group_size).bit_length() - 1
    pos_itemsize = 8 if positions_dtype == "int64" else 4

    compute_amax, _, quantize_value = make_kv_quant_impl(
        is_fp4=False,
        group_size=group_size,
        sf_format="ue8m0",
        use_reciprocal_lut=False,
        round_sf=True,
        group32_layout="sparse",
    )

    @T.macro
    def compute_scales(even: Any, odd: Any):
        # OCP: shared_exp = floor(log2(amax)) - 8, clamped to E8M0.
        # The historical fused kernel used CEIL scales, which differs from the
        # native quantizer's default and would change the A/B numerical result.
        maxima = compute_amax(even, odd)
        max_exp = S.vshrs(T.reinterpret(maxima, "uint32x64"), 23)
        exponent = S.vmaxs(S.vadds(T.reinterpret(max_exp, "int32x64"), -8), 0)
        encoded = T.reinterpret(exponent, "uint32x64")
        nonfinite = S.vcmps(max_exp, 255, op="eq")
        encoded = S.vsel(S.vdup(255, T.uint32), encoded, nonfinite)
        inverse_bits = S.vshls(S.vsub(S.vdup(254, T.uint32), encoded), 23)
        inverse_bits = S.vsel(S.vdup(0x7FC00000, T.uint32), inverse_bits, nonfinite)
        lane = T.reinterpret(S.vci(0, T.int32), "uint32x64")
        group_index = S.vshls(S.vshrs(lane, 4), 1)
        return S.vselr(T.reinterpret(inverse_bits, "float32x64"), group_index), encoded

    num_cores = tile_kernels.get_num_vec_cores()
    version_bytes = (
        tokens_per_tile * (head_dim * 2 + head_dim + rotary_dim * 4 + pos_itemsize)
        + sf_words_per_head * tokens_per_tile * 2
    )
    ub_limit = tile_kernels.get_max_ub_per_vector_core(use_simt=False)
    max_ub_stages = ub_limit // version_bytes
    num_stages = min(4, max_ub_stages)
    assert 1 <= num_stages <= max_ub_stages, (
        "pipeline allocation exceeds SIMD UB budget"
    )

    num_tokens = T.dynamic("num_tokens")
    seqlen_ro = T.dynamic("seqlen_ro")
    cos_sin_stride = T.dynamic("cos_sin_stride")
    sf_cols = T.dynamic("sf_cols")
    x_stride_t = T.dynamic("x_stride_t", dtype="int64")
    x_stride_h = T.dynamic("x_stride_h", dtype="int64")

    @T.prim_func
    def _inv_rope_mxfp8_quant(
        x: T.StridedTensor(
            (num_tokens, num_heads, head_dim),
            (x_stride_t, x_stride_h, 1),
            T.bfloat16,
        ),
        positions: T.Tensor((num_tokens,), positions_dtype),
        cossin: T.StridedTensor(
            (seqlen_ro, rotary_dim), (cos_sin_stride, 1), T.float32
        ),
        out_fp8: T.Tensor((num_tokens, num_heads, head_dim), T.float8_e4m3fn),
        out_sf: T.Tensor((total_sf_rows, sf_cols), T.uint8),
    ) -> None:
        with T.Kernel(num_cores) as core_id:
            x_ub = T.alloc_shared((tokens_per_tile, head_dim), T.bfloat16)
            out_ub = T.alloc_shared((tokens_per_tile, head_dim), T.float8_e4m3fn)
            cossin_ub = T.alloc_shared((tokens_per_tile, rotary_dim), T.float32)
            pos_ub = T.alloc_shared((tokens_per_tile,), positions_dtype)
            sf_tr_flat = T.alloc_shared(
                (sf_words_per_head * tokens_per_tile,), T.uint16
            )
            sf_tr_u8 = T.view(
                sf_tr_flat, (sf_words_per_head, tokens_per_tile * 2), T.uint8
            )
            T.annotate_buffer_versions(
                {
                    x_ub: num_stages,
                    out_ub: num_stages,
                    cossin_ub: num_stages,
                    pos_ub: num_stages,
                    sf_tr_flat: num_stages,
                }
            )

            num_t_tiles = T.ceildiv(num_tokens, tokens_per_tile)
            for task_idx in T.Persistent(
                [num_t_tiles * num_heads],
                num_cores,
                core_id,
                group_size=1,
                num_stages=num_stages,
            ):
                t_tile = task_idx // num_heads
                h = task_idx % num_heads
                t_start = t_tile * tokens_per_tile
                active_t = T.min(tokens_per_tile, num_tokens - t_start)

                T.copy(positions[t_start : t_start + active_t], pos_ub[:active_t])
                first_pos = pos_ub[0]
                contig_pos = T.alloc_var(T.int32, 1)
                for r in T.serial(tokens_per_tile):
                    if r < active_t:
                        if pos_ub[r] != first_pos + r:
                            contig_pos = 0
                        T.copy(
                            x[t_start + r, h, :],
                            x_ub[r, :],
                            l2_cache_ctrl="NOTALLOC_KEEP",
                        )
                if contig_pos != 0:
                    T.copy(
                        cossin[first_pos : first_pos + active_t, :rotary_dim],
                        cossin_ub[:active_t, :rotary_dim],
                    )
                else:
                    for r in T.serial(tokens_per_tile):
                        if r < active_t:
                            p_idx = pos_ub[r]
                            T.copy(
                                cossin[p_idx, :rotary_dim], cossin_ub[r, :rotary_dim]
                            )

                with T.SimdVF():
                    lane_i32 = S.vci(0, T.int32)
                    lane = T.reinterpret(lane_i32, "uint32x64")
                    full_b32 = S.pset(32)

                    angle = S.vand(lane_i32, S.vdup(31, T.int32))
                    angle_sin = S.vadds(angle, 32)
                    low_nope_mask = S.pset(32, "PAT_VL32")

                    sf_dense_indices = S.vand(
                        lane, S.vdup(vl_b16 // group_size - 1, T.uint32)
                    )
                    sf_scale_indices = S.vshls(sf_dense_indices, 1)
                    sf_chunk_ids = S.vshrs(lane, sf_chunk_shift)

                    byte_mask = S.vdup(0xFF, T.uint32)
                    even_byte_idx = S.vshls(S.vand(lane, S.vdup(7, T.uint32)), 1)
                    odd_byte_idx = S.vadds(even_byte_idx, 1)
                    block8_id = S.vshrs(lane, 3)

                    sf_half0 = S.alloc_var(T.uint32)
                    sf_half1 = S.alloc_var(T.uint32)
                    sf_half0 = S.vdup(0, T.uint32)
                    sf_half1 = S.vdup(0, T.uint32)

                    for half in T.unroll(2, explicit=True):
                        for r_sub in T.serial(8):
                            r = half * 8 + r_sub
                            if r < active_t:
                                sf_row = S.alloc_var(T.uint32)
                                sf_row = S.vdup(0, T.uint32)
                                for p in T.unroll(num_chunks, explicit=True):
                                    raw = S.vld(x_ub[r, p * vl_b16])
                                    even = S.alloc_var(T.float32)
                                    odd = S.alloc_var(T.float32)
                                    even = S.vcvt(raw, T.float32, part=0)
                                    odd = S.vcvt(raw, T.float32, part=1)
                                    if p == rope_chunk:
                                        cossin_vec = S.vld(cossin_ub[r, 0])
                                        cosv = S.vselr(cossin_vec, angle)
                                        sinv = S.vselr(cossin_vec, angle_sin)
                                        rot0 = S.alloc_var(T.float32)
                                        rot1 = S.alloc_var(T.float32)
                                        rot0 = S.vmul(odd, sinv)
                                        S.vmula(rot0, even, cosv)
                                        rot1 = S.vmul(odd, cosv)
                                        S.vmula(rot1, even, S.vneg(sinv))
                                        rot0_bf16 = S.vcvt(
                                            S.vcvt(rot0, T.bfloat16, part=0),
                                            T.float32,
                                            part=0,
                                        )
                                        rot1_bf16 = S.vcvt(
                                            S.vcvt(rot1, T.bfloat16, part=1),
                                            T.float32,
                                            part=1,
                                        )
                                        even = S.vsel(even, rot0_bf16, low_nope_mask)
                                        odd = S.vsel(odd, rot1_bf16, low_nope_mask)
                                    inverse, chunk_scale = compute_scales(even, odd)
                                    packed_fp8 = quantize_value(even, odd, inverse)
                                    S.vsts(
                                        out_ub[r, p * vl_b16],
                                        T.reinterpret(packed_fp8, "float8_e4m3fnx256"),
                                        full_b32,
                                        dist="PK_B32",
                                        extent=vl_b16,
                                    )
                                    sf_row = S.vsel(
                                        S.vselr(chunk_scale, sf_scale_indices),
                                        sf_row,
                                        S.vcmps(sf_chunk_ids, p, op="eq"),
                                    )

                                b_clean = S.vand(sf_row, byte_mask)
                                lo_byte = S.vselr(b_clean, even_byte_idx)
                                hi_byte = S.vselr(b_clean, odd_byte_idx)
                                words_dense = S.vor(lo_byte, S.vshls(hi_byte, 8))
                                slot_match = S.vcmps(block8_id, r_sub, op="eq")
                                if half == 0:
                                    sf_half0 = S.vsel(words_dense, sf_half0, slot_match)
                                else:
                                    sf_half1 = S.vsel(words_dense, sf_half1, slot_match)

                    w_lo = S.vshrs(lane, 4)
                    r_lane = S.vand(lane, S.vdup(15, T.uint32))
                    r_mod8 = S.vand(lane, S.vdup(7, T.uint32))
                    is_first_half = S.vcmps(r_lane, 8, op="lt")
                    idx_lo = S.vor(S.vshls(r_mod8, 3), w_lo)
                    idx_hi = S.vadds(idx_lo, 4)
                    tr_lo = S.vsel(
                        S.vselr(sf_half0, idx_lo),
                        S.vselr(sf_half1, idx_lo),
                        is_first_half,
                    )
                    tr_hi = S.vsel(
                        S.vselr(sf_half0, idx_hi),
                        S.vselr(sf_half1, idx_hi),
                        is_first_half,
                    )
                    S.vsts(
                        sf_tr_flat[0],
                        T.reinterpret(tr_lo, "int32x64"),
                        full_b32,
                        dist="PK_B32",
                    )
                    S.vsts(
                        sf_tr_flat[64],
                        T.reinterpret(tr_hi, "int32x64"),
                        full_b32,
                        dist="PK_B32",
                    )

                for r in T.serial(tokens_per_tile):
                    if r < active_t:
                        T.copy(out_ub[r, :], out_fp8[t_start + r, h, :])
                sf_row_base = h * sf_words_per_head
                T.copy(
                    sf_tr_u8[:, : active_t * 2],
                    out_sf[
                        sf_row_base : sf_row_base + sf_words_per_head,
                        t_start * 2 : (t_start + active_t) * 2,
                    ],
                )

    return _inv_rope_mxfp8_quant
