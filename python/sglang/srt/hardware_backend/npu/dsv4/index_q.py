# SPDX-License-Identifier: Apache-2.0
"""Ascend 950 Index Q transform, adapted for TorchNPU OCP MXFP4.

Based on the Ascend SIMD RoPE path in DeepInfer's fused_transform.py
(https://github.com/deepseek-ai/DeepInfer/tree/700814822b63fd04b73146b7deb346380cd90351).
"""

import tilelang
import torch
from tile_kernels import get_num_vec_cores
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S


@tilelang.jit
def _index_q_kernel(heads: int, positions_dtype: str):
    tokens = T.dynamic("tokens")
    table_rows = T.dynamic("table_rows")
    q_stride = T.dynamic("q_stride", dtype="int64")
    cores = get_num_vec_cores()

    @T.prim_func
    def dsv41_index_q_rope_mxfp4(
        q: T.StridedTensor((tokens, heads, 128), (q_stride, 128, 1), T.bfloat16),
        cos: T.Tensor((table_rows, 64), T.bfloat16),
        sin: T.Tensor((table_rows, 64), T.bfloat16),
        positions: T.Tensor((tokens,), positions_dtype),
        packed: T.Tensor((tokens, heads, 128), T.float4_e2m1fn),
        scales: T.Tensor((tokens, heads, 4), T.uint8),
    ):
        with T.Kernel(cores) as core:
            input_ub = T.alloc_shared((heads, 128), T.bfloat16)
            cos_ub = T.alloc_shared((128,), T.bfloat16)
            sin_ub = T.alloc_shared((128,), T.bfloat16)
            packed_ub = T.alloc_shared((heads, 128), T.float4_e2m1fn)
            scales_ub = T.alloc_shared((heads, 32), T.uint8)
            T.annotate_buffer_versions(
                {input_ub: 4, cos_ub: 4, sin_ub: 4, packed_ub: 4, scales_ub: 4}
            )
            for token in T.Persistent(
                [tokens], cores, core, group_size=1, num_stages=4
            ):
                T.copy(q[token, :, :], input_ub)
                position = positions[token]
                T.copy(cos[position, :], cos_ub[:64])
                T.copy(sin[position, :], sin_ub[:64])
                with T.SimdVF():
                    lane = S.vci(0, T.int32)
                    angle = S.vand(lane, S.vdup(31, T.int32))
                    c = S.vselr(S.vcvt(S.vld(cos_ub[0]), T.float32, part=0), angle)
                    s = S.vselr(S.vcvt(S.vld(sin_ub[0]), T.float32, part=0), angle)
                    prefix = S.pset(32, "PAT_VL32")
                    packed_mask = S.pset(32)
                    scale_mask = S.pset(32, "PAT_VL4")
                    group = S.vshrs(T.reinterpret(lane, "uint32x64"), 4)
                    for head in T.serial(T.uint16(heads)):
                        raw = S.vld(input_ub[head, 0])
                        even = S.vcvt(raw, T.float32, part=0)
                        odd = S.vcvt(raw, T.float32, part=1)
                        rot_even = S.vsub(S.vmul(even, c), S.vmul(odd, s))
                        rot_odd = S.vadd(S.vmul(odd, c), S.vmul(even, s))
                        even_bf = S.vcvt(
                            S.vsel(even, rot_even, prefix), T.bfloat16, part=0
                        )
                        odd_bf = S.vcvt(
                            S.vsel(odd, rot_odd, prefix), T.bfloat16, part=1
                        )
                        rounded = T.reinterpret(
                            S.vor(  # codespell:ignore vor
                                T.reinterpret(even_bf, "uint16x128"),
                                T.reinterpret(odd_bf, "uint16x128"),
                            ),
                            "bfloat16x128",
                        )
                        amax16 = S.vcgmax(
                            S.vand(
                                T.reinterpret(rounded, "uint16x128"),
                                S.vdup(0x7FFF, T.uint16),
                            )
                        )
                        zeros = S.vdup(0, T.uint16)
                        amax16, _ = S.vintlv(zeros, amax16)
                        a, b = S.vdintlv(
                            T.reinterpret(amax16, "uint32x64"),
                            T.reinterpret(amax16, "uint32x64"),
                        )
                        amax = S.vmax(a, b)
                        # OCP scale exponent = exponent(amax) - emax(E2M1).
                        sf = S.vmaxs(
                            S.vsub(
                                T.reinterpret(S.vshrs(amax, 23), "int32x64"),
                                S.vdup(2, T.int32),
                            ),
                            0,
                        )
                        inv_bits = S.vshls(
                            S.vsub(S.vdup(254, T.int32), S.vmaxs(sf, 1)), 23
                        )
                        inv = T.reinterpret(
                            S.vselr(T.reinterpret(inv_bits, "uint32x64"), group),
                            "float32x64",
                        )
                        inv_even = S.vcvt(inv, T.bfloat16, part=0)
                        inv_odd = S.vcvt(inv, T.bfloat16, part=1)
                        inv_bf = T.reinterpret(
                            S.vor(  # codespell:ignore vor
                                T.reinterpret(inv_even, "uint16x128"),
                                T.reinterpret(inv_odd, "uint16x128"),
                            ),
                            "bfloat16x128",
                        )
                        values = S.vcvt(S.vmul(rounded, inv_bf), T.float4_e2m1fn)
                        S.vsts(
                            packed_ub[head, 0],
                            values,
                            packed_mask,
                            dist="PK4_B32",
                            extent=128,
                        )
                        S.vsts(
                            scales_ub[head, 0],
                            T.reinterpret(sf, "uint8x256"),
                            scale_mask,
                            dist="PK4_B32",
                            extent=4,
                        )
                T.copy(packed_ub, packed[token, :, :])
                T.copy(scales_ub[:, :4], scales[token, :, :])

    return dsv41_index_q_rope_mxfp4


def index_q_rope_mxfp4(
    q: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, positions: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate the last 64 of 128 BF16 channels and pack OCP MXFP4."""
    tokens, heads, _ = q.shape
    packed = torch.empty((tokens, heads, 64), dtype=torch.uint8, device=q.device)
    scales = torch.empty((tokens, heads, 2, 2), dtype=torch.uint8, device=q.device)
    if tokens:
        positions_dtype = "int64" if positions.dtype == torch.int64 else "int32"
        _index_q_kernel(heads, positions_dtype)(
            q,
            cos,
            sin,
            positions,
            packed.view(torch.int8),
            scales.view(tokens, heads, 4),
        )
    return packed, scales
