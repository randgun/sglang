"""Four-stream mHC pre-mix for Ascend eager Prefill."""

import tilelang
import torch
from tile_kernels.config import get_num_vec_cores
from tile_kernels.engram.utils import load_f32
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S


@tilelang.jit
def _premix(dim: int, num_cores: int):
    rows = T.dynamic("rows")
    heads = 4
    vector_width = 64

    @T.prim_func
    def fused_mhc_premix(
        residual: T.Tensor[(rows, heads, dim), T.bfloat16],
        weights: T.Tensor[(rows, heads), T.float32],
        output: T.Tensor[(rows, dim), T.bfloat16],
    ):
        with T.Kernel(num_cores) as core:
            x = T.alloc_shared((heads, dim), T.bfloat16)
            scales = T.alloc_shared((8,), T.float32)
            out = T.alloc_shared((dim,), T.bfloat16)
            T.annotate_buffer_versions({x: 2, scales: 2, out: 2})
            for row in T.Persistent([rows], num_cores, core, num_stages=2):
                T.copy(residual[row, :, :], x)
                T.copy(weights[row, :], scales[:heads])
                with T.SimdVF():
                    broadcast = S.alloc_local((heads,), T.float32)
                    for head in T.unroll(heads, explicit=True):
                        broadcast[head] = S.vld(scales[head], dist="BRC_B32")
                    for part in T.serial(dim // vector_width):
                        start = part * vector_width
                        a = S.vmul(load_f32(x[0, start]), broadcast[0])
                        b = S.vmul(load_f32(x[1, start]), broadcast[1])
                        c = S.vmul(load_f32(x[2, start]), broadcast[2])
                        d = S.vmul(load_f32(x[3, start]), broadcast[3])
                        # Match the CANN ReduceSum tree and keep FP32
                        # product rounding before the additions.
                        total = S.vadd(S.vadd(a, c), S.vadd(b, d))
                        S.vsts(out[start], S.vcvt(total, T.bfloat16), dist="PK_B32")
                T.copy(out, output[row, :])

    return fused_mhc_premix


def prefill_mhc_premix(residual: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """The caller supplies four contiguous BF16 heads and FP32 mix weights."""
    rows, _, hidden = residual.shape
    out = residual.new_empty((rows, hidden))
    _premix(hidden, get_num_vec_cores())(residual, weights.contiguous(), out)
    return out
