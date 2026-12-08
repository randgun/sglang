"""Ascend fused inverse-RoPE + MXFP8 quantization + MN-major UE8M0 scale transpose.

Fuses the three post-attention vector/layout kernels on DeepSeek-V4.1 MQSMLA:
1. Interleaved inverse RoPE on the trailing ``rotary_dim=64`` slice of each
   ``head_dim=512`` attention head (``[0:448]`` nope + ``[448:512]`` rope);
2. Per-32-element MXFP8 (``float8_e4m3fn``) quantization with ceiling power-of-two
   UE8M0 scales (``round_sf=True``);
3. Pure ``uint32 -> uint8`` ``[16, 16] -> [8, 32]`` UB scale transpose so packed
   ``int16`` UE8M0 pairs land directly in DeepGEMM's MN-major ``[G, D_g // 64, T]``
   storage (viewed by callers as ``[T, G, D_g // 64]`` with ``stride(0) == 1``),
   eliminating the standalone ``TransposeAiCore`` kernel.

Hardware safety invariants (Ascend 950 AIVector):
* ``num_tokens`` is a positive multiple of ``tokens_per_tile=16`` so every UB and
  GM ``T.copy`` address, stride and transfer length is an exact multiple of 32B.
* Token positions are read directly from GM on ``PIPE_S`` and clamped to
  ``[0, seqlen_ro - 1]`` (never staged through UB ``MTE2 -> PIPE_S -> MTE2``).
* Plain ``@tilelang.jit`` (without ``TL_DISABLE_DATA_RACE_CHECK``) preserves full
  automatic ``PIPE_MTE2 / PIPE_V / PIPE_MTE3`` barrier insertion across stages.
"""

from typing import Any

import tile_kernels
import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

from .kv_quant import make_kv_quant_impl


@tilelang.jit
def inv_rope_mxfp8_quant_tl(
    num_heads: int = 64,
    head_dim: int = 512,
    rotary_dim: int = 64,
    positions_dtype: str = "int64",
    tokens_per_tile: int = 16,
) -> Any:
    """Factory for ``[T, H, 512]`` BF16 (``T % 16 == 0``) -> ``(FP8, MN-major SF)``."""
    assert num_heads > 0
    assert head_dim == 512
    assert rotary_dim == 64
    assert positions_dtype in ("int32", "int64")
    assert tokens_per_tile == 16

    group_size = 32
    vl_b16 = 128
    num_chunks = head_dim // vl_b16
    rope_chunk = num_chunks - 1
    sf_bytes_per_head = head_dim // group_size  # 16 UE8M0 bytes per 512-dim head
    sf_words_per_head = head_dim // 64          # 8 int16 words per 512-dim head
    total_sf_rows = num_heads * sf_words_per_head
    sf_chunk_shift = (vl_b16 // group_size).bit_length() - 1
    sf_tile_bytes = tokens_per_tile * 2         # 32 bytes per transposed scale row

    _, compute_scales, quantize_value = make_kv_quant_impl(
        is_fp4=False,
        group_size=group_size,
        sf_format="ue8m0",
        use_reciprocal_lut=False,
        round_sf=True,
        group32_layout="sparse",
    )

    num_cores = tile_kernels.get_num_vec_cores()
    # Per-stage UB footprint:
    #   x_ub         : 16 * 512 * 2B = 16384 B
    #   out_ub       : 16 * 512 * 1B =  8192 B
    #   cossin_ub    : 16 *  64 * 4B =  4096 B
    #   sf_u32_ub    :     256 * 4B  =  1024 B
    #   sf_tr_flat_u8:     256 * 1B  =   256 B
    version_bytes = (
        tokens_per_tile * (head_dim * 2 + head_dim + rotary_dim * 4)
        + tokens_per_tile * sf_bytes_per_head * 4
        + sf_words_per_head * sf_tile_bytes
    )
    num_stages = 2
    assert num_stages * version_bytes <= tile_kernels.get_max_ub_per_vector_core(
        use_simt=False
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
        T.assume(num_tokens % tokens_per_tile == 0)
        T.assume(sf_cols % sf_tile_bytes == 0)
        with T.Kernel(num_cores) as core_id:
            x_ub = T.alloc_shared((tokens_per_tile, head_dim), T.bfloat16)
            out_ub = T.alloc_shared((tokens_per_tile, head_dim), T.float8_e4m3fn)
            cossin_ub = T.alloc_shared((tokens_per_tile, rotary_dim), T.float32)
            sf_u32_ub = T.alloc_shared(
                (tokens_per_tile * sf_bytes_per_head,), T.uint32
            )
            sf_tr_flat_u8 = T.alloc_shared(
                (sf_words_per_head * sf_tile_bytes,), T.uint8
            )
            sf_tr_u8 = T.view(
                sf_tr_flat_u8, (sf_words_per_head, sf_tile_bytes), T.uint8
            )
            T.annotate_buffer_versions(
                {
                    x_ub: num_stages,
                    out_ub: num_stages,
                    cossin_ub: num_stages,
                    sf_u32_ub: num_stages,
                    sf_tr_flat_u8: num_stages,
                }
            )

            num_t_tiles = num_tokens // tokens_per_tile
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
                pos_zero = T.cast(0, positions_dtype)
                pos_hi = T.cast(seqlen_ro - 1, positions_dtype)

                for r in T.serial(tokens_per_tile):
                    tok = t_start + r
                    raw_pos = positions[tok]
                    p_idx = T.max(pos_zero, T.min(raw_pos, pos_hi))
                    T.copy(
                        x[tok, h, :],
                        x_ub[r, :],
                        l2_cache_ctrl="NOTALLOC_KEEP",
                    )
                    T.copy(cossin[p_idx, :rotary_dim], cossin_ub[r, :rotary_dim])

                with T.SimdVF():
                    lane_i32 = S.vci(0, T.int32)
                    lane = T.reinterpret(lane_i32, "uint32x64")
                    full_b32 = S.pset(32)
                    sf_mask16 = S.vcmps(lane, sf_bytes_per_head, op="lt")

                    angle = S.vand(lane_i32, S.vdup(31, T.int32))
                    angle_sin = S.vadds(angle, 32)
                    low_nope_mask = S.pset(32, "PAT_VL32")

                    sf_dense_indices = S.vand(
                        lane, S.vdup(vl_b16 // group_size - 1, T.uint32)
                    )
                    sf_scale_indices = S.vshls(sf_dense_indices, 1)
                    sf_chunk_ids = S.vshrs(lane, sf_chunk_shift)

                    for r in T.serial(tokens_per_tile):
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
                        S.vsts(
                            sf_u32_ub[r * sf_bytes_per_head],
                            sf_row,
                            sf_mask16,
                            extent=sf_bytes_per_head,
                        )

                # Separate SimdVF scope releases per-row VF stack registers and
                # synchronizes PIPE_V before transposing [16, 16] -> [8, 32] bytes.
                with T.SimdVF():
                    lane = T.reinterpret(S.vci(0, T.int32), "uint32x64")
                    full_b32 = S.pset(32)

                    src0 = S.vld(sf_u32_ub[0])
                    src1 = S.vld(sf_u32_ub[64])
                    src2 = S.vld(sf_u32_ub[128])
                    src3 = S.vld(sf_u32_ub[192])

                    row_local = S.vshrs(lane, 5)
                    col_byte = S.vand(lane, S.vdup(31, T.uint32))
                    tok = S.vshrs(col_byte, 1)
                    q_id = S.vshrs(tok, 2)
                    tok_mod4 = S.vand(tok, S.vdup(3, T.uint32))
                    byte_parity = S.vand(col_byte, S.vdup(1, T.uint32))
                    base_b_idx = S.vor(S.vshls(row_local, 1), byte_parity)
                    base_gather_idx = S.vor(S.vshls(tok_mod4, 4), base_b_idx)

                    q_is_0 = S.vcmps(q_id, 0, op="eq")
                    q_is_1 = S.vcmps(q_id, 1, op="eq")
                    q_is_2 = S.vcmps(q_id, 2, op="eq")

                    for v in T.unroll(4, explicit=True):
                        idx_v = S.vadds(base_gather_idx, 4 * v)
                        g0 = S.vselr(src0, idx_v)
                        g1 = S.vselr(src1, idx_v)
                        g2 = S.vselr(src2, idx_v)
                        g3 = S.vselr(src3, idx_v)
                        tr_vec = S.vsel(
                            g0,
                            S.vsel(g1, S.vsel(g2, g3, q_is_2), q_is_1),
                            q_is_0,
                        )
                        S.vsts(
                            sf_tr_flat_u8[v * 64],
                            T.reinterpret(tr_vec, "uint8x256"),
                            full_b32,
                            dist="PK4_B32",
                            extent=64,
                        )

                for r in T.serial(tokens_per_tile):
                    T.copy(out_ub[r, :], out_fp8[t_start + r, h, :])
                sf_row_base = h * sf_words_per_head
                sf_col_start = t_start * 2
                for w in T.unroll(sf_words_per_head, explicit=True):
                    T.copy(
                        sf_tr_u8[w, :],
                        out_sf[
                            sf_row_base + w,
                            sf_col_start : sf_col_start + sf_tile_bytes,
                        ],
                    )

    return _inv_rope_mxfp8_quant
