# SPDX-License-Identifier: Apache-2.0
# Adapted from deepseek-ai/DeepInfer (70081482), tilelang_ops/asc/swa_index.py.
from functools import cache

import tile_kernels
import tilelang
from tilelang.ascend import language as T


@cache
@tilelang.jit(
    out_idx=None,
    target="ascend",
    pass_configs={tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True},
)
def expand_causal_swa_index_tl(width: int, position_dtype: str, has_live_rows: bool):
    """Write the causal window and its valid length from positions and liveness."""
    n = T.dynamic("n")
    cores = tile_kernels.get_num_vec_cores()
    rows_per_tile = 32
    mask_dtype = "int8" if has_live_rows else position_dtype

    @T.prim_func
    def expand_causal_swa_index(
        positions: T.Tensor((n,), position_dtype),
        live_rows: T.Tensor((n,), mask_dtype),
        indices: T.Tensor((n, width), "int32"),
        lengths: T.Tensor((n,), "int32"),
    ):
        with T.Kernel(cores) as core:
            starts = T.alloc_shared((rows_per_tile,), "int32")
            valid = T.alloc_shared((rows_per_tile,), "int32")
            lengths_ub = T.alloc_shared((rows_per_tile,), "int32")
            indices_ub = T.alloc_shared((rows_per_tile, width), "int32")
            for tile in T.Persistent(
                [T.ceildiv(n, rows_per_tile)], cores, core, group_size=1
            ):
                base = tile * rows_per_tile
                count = T.min(rows_per_tile, n - base)
                with T.SimtVF(threads=rows_per_tile):
                    for row in T.Parallel(rows_per_tile):
                        if row < count:
                            position = positions[base + row]
                            length = T.alloc_var(
                                position_dtype, T.min(position + 1, width)
                            )
                            if has_live_rows:  # noqa: SIM102
                                if live_rows[base + row] == 0:
                                    length = 0
                            starts[row] = T.cast(position - length + 1, "int32")
                            valid[row] = T.cast(T.max(length, 0), "int32")
                            lengths_ub[row] = T.cast(length, "int32")
                with T.SimdVF():
                    full = T.simd.pset(32)
                    invalid = T.simd.vdup(-1, "int32", full)
                    for row in T.serial(count):
                        start = T.simd.vld(starts[row], dist="BRC_B32")
                        length = T.simd.vld(valid[row], dist="BRC_B32")
                        for block in T.serial(width // 64):
                            col = T.simd.vci(block * 64, "int32")
                            output = T.simd.vsel(
                                T.simd.vadd(start, col, full),
                                invalid,
                                T.simd.vcmp(col, length, full, "lt"),
                            )
                            T.simd.vsts(indices_ub[row, block * 64], output, full)
                T.copy(indices_ub[:count, :], indices[base : base + count, :])
                T.copy(lengths_ub[:count], lengths[base : base + count])

    return expand_causal_swa_index
