"""Normalize V4.1 compressor rows, then rotate and pack the 288-byte FlashMLA cache."""

import tile_kernels
import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

from .flashmla_kv_ops.asc.kv_quant import build_reciprocal_table, make_kv_quant_impl
from .flashmla_kv_ops.cache_common import V41_FP4_FORMAT


@tilelang.jit(
    out_idx=None,
    pass_configs={
        tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True,
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    },
)
def _writer(page_size: int, rotary_dim: int, position_dtype: str, epsilon: float):
    layout = V41_FP4_FORMAT
    dim = layout.num_elements
    n = T.dynamic("rows")
    pages = T.dynamic("pages")
    max_pos = T.dynamic("max_pos")
    page_pitch = T.dynamic("page_pitch", dtype="int64")
    row_pitch = T.dynamic("row_pitch", dtype="int64")
    cores = tile_kernels.get_num_vec_cores()
    # Use the same E4M3 scale rounding and FP4 tie handling as store_kv_cache.
    _, scales_for_registers, pack = make_kv_quant_impl(
        True, layout.elements_per_sf, layout.sf_format, True, packed_main=True
    )

    @T.macro
    def normalize_row(data, gamma):
        with T.SimdVF():
            # CANN folds columns 256 apart before summing each 64-lane group.
            # Consume a pair of BF16 registers at a time to keep only their
            # two scalar partial sums live across iterations.
            partial = S.alloc_local((4,), T.float32)
            for j in T.unroll(2, explicit=True):
                left = S.vld(data[j * 128])
                right = S.vld(data[j * 128 + 256])
                left_lo, left_hi = S.vintlv(
                    S.vcvt(left, T.float32, part=0), S.vcvt(left, T.float32, part=1)
                )
                right_lo, right_hi = S.vintlv(
                    S.vcvt(right, T.float32, part=0), S.vcvt(right, T.float32, part=1)
                )
                partial[2 * j] = S.vcadd(
                    S.vadd(S.vmul(left_lo, left_lo), S.vmul(right_lo, right_lo))
                )
                partial[2 * j + 1] = S.vcadd(
                    S.vadd(S.vmul(left_hi, left_hi), S.vmul(right_hi, right_hi))
                )
            # Match CANN's final four-element reduction in adjacent pairs.
            total = S.vadd(
                S.vadd(partial[0], partial[1]), S.vadd(partial[2], partial[3])
            )
            var = S.vadds(S.vmuls(total, 1.0 / dim), epsilon)
            # Seed rstd from sqrt(1/var), then apply CANN's Newton correction.
            # Ordinary rsqrt can round a weighted BF16 activation one ULP away.
            inv = S.alloc_var(T.float32)
            inv = S.vdiv(S.vdup(1.0, T.float32), var)
            y = S.vsqrt(inv)
            correction = S.alloc_var(T.float32)
            correction = S.vdup(1.5, T.float32)
            S.vmula(correction, S.vmul(S.vmuls(var, -0.5), y), y)
            rstd = S.alloc_var(T.float32)
            rstd = S.vmul(y, correction)
            # Recover 1 - var * rstd**2 using FMA to retain the low bits.
            residual = S.alloc_var(T.float32)
            residual = S.vdup(1.0, T.float32)
            S.vmula(residual, S.vneg(var), inv)
            S.vmula(inv, S.vneg(rstd), rstd)
            S.vmula(residual, var, inv)
            S.vmula(rstd, S.vmul(residual, rstd), S.vdup(0.5, T.float32))
            # A finite BF16 row can overflow when squared in FP32.
            finite_rstd = S.vsel(
                S.vdup(0.0, T.float32), rstd, S.vcmps(var, float("inf"), op="eq")
            )
            scale = S.vselr(finite_rstd, S.vdup(0, T.uint32))
            all_bf16 = S.pset(16)
            for j in T.unroll(4, explicit=True):
                v = S.vld(data[j * 128])
                w = S.vld(gamma[j * 128])
                lo = S.vmul(
                    S.vmul(S.vcvt(v, T.float32, part=0), scale),
                    S.vcvt(w, T.float32, part=0),
                )
                hi = S.vmul(
                    S.vmul(S.vcvt(v, T.float32, part=1), scale),
                    S.vcvt(w, T.float32, part=1),
                )
                l = T.reinterpret(S.vcvt(lo, T.bfloat16, part=0), "uint16x128")
                h = T.reinterpret(S.vcvt(hi, T.bfloat16, part=1), "uint16x128")
                S.vsts(
                    data[j * 128], T.reinterpret(S.vor(l, h), "bfloat16x128"), all_bf16
                )

    @T.macro
    def rotate_tail(data, cos_row, sin_row):
        with T.SimdVF():
            tail = S.vld(data[dim - rotary_dim])
            even = S.vcvt(tail, T.float32, part=0)
            odd = S.vcvt(tail, T.float32, part=1)
            c = S.vcvt(S.vld(cos_row[0]), T.float32, part=0)
            s = S.vcvt(S.vld(sin_row[0]), T.float32, part=0)
            re = S.alloc_var(T.float32)
            im = S.alloc_var(T.float32)
            re = S.vmul(odd, S.vneg(s))
            im = S.vmul(odd, c)
            S.vmula(re, even, c)
            S.vmula(im, even, s)
            lo = S.vcvt(re, T.bfloat16, part=0)
            hi = S.vcvt(im, T.bfloat16, part=1)
            rotated = S.vor(
                T.reinterpret(lo, "uint16x128"), T.reinterpret(hi, "uint16x128")
            )
            mask16 = S.pset(16)
            S.vsts(
                data[dim - rotary_dim], T.reinterpret(rotated, "bfloat16x128"), mask16
            )

    @T.macro
    def pack_cache_row(data, out, raw):
        with T.SimdVF():
            values = S.alloc_local((4,), T.bfloat16)
            for j in T.unroll(4, explicit=True):
                values[j] = S.vld(data[128 * j])
            reciprocal = build_reciprocal_table()
            inv, sf = scales_for_registers(values, reciprocal)
            lane = T.reinterpret(S.vci(0, T.int32), "uint32x64")
            # The packed scale primitive interleaves the four source
            # registers in 0, 2, 1, 3 order within each group.
            group = S.vshls(S.vshrs(lane, 3), 2)
            mask32 = S.pset(32)
            for j in T.unroll(4, explicit=True):
                scale = S.vselr(inv, S.vadds(group, (j % 2) * 2 + j // 2))
                code = pack(
                    S.vcvt(values[j], T.float32, part=0),
                    S.vcvt(values[j], T.float32, part=1),
                    scale,
                )
                S.vsts(
                    out[j * 128],
                    T.reinterpret(code, "float4_e2m1fnx512"),
                    mask32,
                    dist="PK4_B32",
                    extent=128,
                )
            chunk = S.vshrs(lane, 3)
            order = S.vadd(
                S.vshls(S.vand(chunk, S.vdup(1, T.uint32)), 1), S.vshrs(chunk, 1)
            )
            sf_index = S.vadd(S.vshls(S.vand(lane, S.vdup(7, T.uint32)), 2), order)
            scales = S.vselr(sf, sf_index)
            scale_mask = S.vcmps(lane, layout.num_scales, op="lt")
            S.vsts(
                raw[dim // 2],
                T.reinterpret(scales, "uint8x256"),
                scale_mask,
                dist="PK4_B32",
                extent=32,
            )

    @T.prim_func
    def dsv41_norm_rotate_store_main_kv(
        x: T.Tensor((n, dim), T.bfloat16),
        weight: T.Tensor((dim,), T.bfloat16),
        normalized: T.Tensor((n, dim), T.bfloat16),
        cos: T.Tensor((max_pos, rotary_dim), T.bfloat16),
        sin: T.Tensor((max_pos, rotary_dim), T.bfloat16),
        positions: T.Tensor((n,), position_dtype),
        slots: T.Tensor((n,), T.int32),
        cache: T.StridedTensor(
            (pages, page_size, layout.bytes_per_token),
            (page_pitch, row_pitch, 1),
            T.uint8,
        ),
    ):
        with T.Kernel(cores) as core:
            # A BF16 vector holds 128 values. Pad its tail for the 64-dim RoPE.
            data = T.alloc_shared((dim + 128 - rotary_dim,), T.bfloat16)
            gamma = T.alloc_shared((dim,), T.bfloat16)
            T.copy(weight[:], gamma[:])
            cos_row = T.alloc_shared((128,), T.bfloat16)
            sin_row = T.alloc_shared((128,), T.bfloat16)
            out = T.alloc_shared((2 * layout.bytes_per_token,), T.float4_e2m1fn)
            raw = T.view(out, (layout.bytes_per_token,), T.uint8)
            for row in T.Persistent([n], cores, core, group_size=1, num_stages=1):
                T.copy(x[row, :], data[:dim])
                normalize_row(data, gamma)
                T.copy(data[:dim], normalized[row, :])
                slot = slots[row]
                if slot >= 0:
                    pos = positions[row]
                    T.copy(cos[pos, :], cos_row[:rotary_dim])
                    T.copy(sin[pos, :], sin_row[:rotary_dim])
                    rotate_tail(data, cos_row, sin_row)
                    pack_cache_row(data, out, raw)
                    T.copy(raw[:], cache[slot // page_size, slot % page_size, :])

    return dsv41_norm_rotate_store_main_kv


def normalize_rotate_store_main_kv(
    latent, weight, epsilon, cos, sin, positions, slots, cache
):
    """Preserve every pre-RoPE latent, including rows that skip the KV store."""
    values = latent.view(-1, latent.shape[-1])
    if values.shape[0] != slots.numel() or positions.numel() != slots.numel():
        raise ValueError("Each compressed KV row needs one position and one slot")
    output = latent.new_empty(latent.shape)
    if slots.numel():
        write = _writer(
            cache.shape[1],
            cos.shape[1],
            str(positions.dtype).removeprefix("torch."),
            epsilon,
        )
        write(
            values,
            weight,
            output.view_as(values),
            cos,
            sin,
            positions,
            slots,
            cache.squeeze(2),
        )
    return output
