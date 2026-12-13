# SPDX-License-Identifier: Apache-2.0
# Adapted from DeepInfer (70081482), asc/prepare_cp_prefill_metadata.py.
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
def prepare_compressed_rows_tl(page_size: int):
    """Ratio-two groups use the allocated full-cache slot, including its page."""
    n = T.dynamic("n")
    cores = tile_kernels.get_num_vec_cores()

    @T.prim_func
    def main(
        pos: T.Tensor((n,), "int64"),
        loc: T.Tensor((n,), "int64"),
        keep: T.Tensor((n,), "int8"),
        starts: T.Tensor((n,), "int64"),
        slots: T.Tensor((n,), "int64"),
    ):
        with T.Kernel(cores) as core:
            valid = T.alloc_shared((256,), "int8")
            p = T.alloc_shared((256,), "int64")
            s = T.alloc_shared((256,), "int64")
            for tile in T.Persistent([T.ceildiv(n, 256)], cores, core, group_size=1):
                base = tile * 256
                size = T.min(256, n - base)
                with T.SimtVF(threads=256):
                    for i in T.Parallel(256):
                        if i < size:
                            q = base + i
                            valid[i] = T.cast(
                                ((pos[q] & 1) != 0) and loc[q] >= page_size, "int8"
                            )
                            p[i] = pos[q] & -2
                            s[i] = loc[q] >> 1
                T.copy(valid[:size], keep[base : base + size])
                T.copy(p[:size], starts[base : base + size])
                T.copy(s[:size], slots[base : base + size])

    return main
