# SPDX-License-Identifier: Apache-2.0
"""Construct the C1 indexer page layout on Ascend."""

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
def expand_index_pages_tl():
    rows = T.dynamic("rows")
    cols = T.dynamic("cols")
    stride = T.dynamic("stride")
    size = rows * cols * 2
    cores = tile_kernels.get_num_vec_cores()
    block = 256

    @T.prim_func
    def c1_expand_index_page_table(
        table: T.StridedTensor((rows, cols), (stride, 1), "int32"),
        out: T.Tensor((size,), "int32"),
    ):
        with T.Kernel(cores) as core:
            ub = T.alloc_shared((block,), "int32")
            for tile in T.Persistent(
                [T.ceildiv(size, block)], cores, core, group_size=1
            ):
                start = tile * block
                valid = T.min(size - start, block)
                with T.SimtVF(threads=block):
                    for i in T.Parallel(block):
                        if i < valid:
                            idx = start + i
                            page = idx // 2
                            ub[i] = table[page // cols, page % cols] * 2 + (idx & 1)
                T.copy(ub[:valid], out[start : start + valid])

    return c1_expand_index_page_table
