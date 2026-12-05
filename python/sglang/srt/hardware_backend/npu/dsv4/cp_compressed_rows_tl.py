# SPDX-License-Identifier: Apache-2.0
# Adapts DeepInfer's prefix-based compressed-metadata lookup to SGLang's
# request-major order and preallocated compressed KV slots.
from functools import cache

import tile_kernels
import tilelang
import torch
from tilelang.ascend import language as T


@cache
@tilelang.jit(
    out_idx=None,
    target="ascend",
    pass_configs={tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True},
)
def gather_cp_c2_rows_tl():
    tokens = T.dynamic("tokens")
    output_size = T.dynamic("output_size")
    cores = tile_kernels.get_num_vec_cores()

    @T.prim_func
    def gather_cp_c2_rows(
        positions: T.Tensor((tokens,), "int64"),
        slots: T.Tensor((tokens,), "int64"),
        prefix: T.Tensor((tokens,), "int32"),
        compressed_positions: T.Tensor((output_size,), "int64"),
        compressed_slots: T.Tensor((output_size,), "int32"),
    ):
        with T.Kernel(cores) as core:
            pos_buf = T.alloc_shared((256,), "int64")
            loc_buf = T.alloc_shared((256,), "int32")
            for tile in T.Persistent(
                [T.ceildiv(output_size, 256)], cores, core, group_size=1
            ):
                base = tile * 256
                count = T.min(256, output_size - base)
                with T.SimtVF(threads=256):
                    for i in T.Parallel(256):
                        if i < count:
                            ordinal = base + i
                            pos = T.alloc_var("int64", 0)
                            slot = T.alloc_var("int32", -1)
                            if ordinal < prefix[tokens - 1]:
                                low = T.alloc_var("int32", 0)
                                high = T.alloc_var("int32", tokens - 1)
                                while low < high:
                                    mid = (low + high) // 2
                                    if prefix[mid] <= ordinal:
                                        low = mid + 1
                                    else:
                                        high = mid
                                pos = positions[low] - 1
                                slot = T.cast(slots[low] // 2, "int32")
                            pos_buf[i] = pos
                            loc_buf[i] = slot
                T.copy(pos_buf[:count], compressed_positions[base : base + count])
                T.copy(loc_buf[:count], compressed_slots[base : base + count])

    return gather_cp_c2_rows


def prepare_cp_c2_rows(positions, slots, output_size, page_size):
    keep = ((positions % 2) == 1) & (slots >= page_size)
    prefix = torch.cumsum(keep, dim=0, dtype=torch.int32)
    compressed_positions = positions.new_empty((output_size,))
    compressed_slots = slots.new_empty((output_size,), dtype=torch.int32)
    gather_cp_c2_rows_tl()(
        positions, slots, prefix, compressed_positions, compressed_slots
    )
    return compressed_positions, compressed_slots
