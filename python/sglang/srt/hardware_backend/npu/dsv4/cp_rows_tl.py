# SPDX-License-Identifier: Apache-2.0
# Adapted from DeepInfer (70081482), asc/prepare_cp_prefill_metadata.py.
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
def prepare_interleave_cp_rows_tl(
    cp_size: int,
    page_size: int,
    position_dtype: str,
    slot_dtype: str,
    prefix_dtype: str,
):
    global_count = T.dynamic("global_count")
    slot_count = T.dynamic("slot_count")
    local_count = T.dynamic("local_count")
    requests = T.dynamic("requests")
    cores = tile_kernels.get_num_vec_cores()

    @T.prim_func
    def prepare_interleave_cp_rows(
        positions: T.Tensor((global_count,), position_dtype),
        slots: T.Tensor((slot_count,), slot_dtype),
        prefixes: T.Tensor((requests + 1,), prefix_dtype),
        local_positions: T.Tensor((local_count,), position_dtype),
        request_ids: T.Tensor((local_count,), "int64"),
        live_rows: T.Tensor((local_count,), "int8"),
        kv_lens: T.Tensor((local_count,), "int32"),
        rank: T.int32,
        shard_end: T.int32,
        real_end: T.int32,
    ):
        with T.Kernel(cores) as core:
            pos_buf = T.alloc_shared((256,), position_dtype)
            req_buf = T.alloc_shared((256,), "int64")
            live_buf = T.alloc_shared((256,), "int8")
            seq_buf = T.alloc_shared((256,), "int32")
            for tile in T.Persistent(
                [T.ceildiv(local_count, 256)], cores, core, group_size=1
            ):
                base = tile * 256
                count = T.min(256, local_count - base)
                with T.SimtVF(threads=256):
                    for i in T.Parallel(256):
                        if i < count:
                            index = (base + i) * cp_size + rank
                            pos_buf[i] = 0
                            req_buf[i] = 0
                            live_buf[i] = 0
                            seq_buf[i] = 1
                            if index < shard_end:
                                position = positions[index]
                                pos_buf[i] = position
                                if index < real_end:
                                    low = T.alloc_var("int32", 0)
                                    high = T.alloc_var("int32", requests)
                                    while low < high:
                                        mid = (low + high + 1) // 2
                                        if prefixes[mid] <= index:
                                            low = mid
                                        else:
                                            high = mid - 1
                                    req_buf[i] = low
                                    if index < slot_count:  # noqa: SIM102
                                        if slots[index] >= page_size:
                                            live_buf[i] = 1
                                            seq_buf[i] = T.max(
                                                T.cast(position, "int32") + 1, 1
                                            )
                T.copy(pos_buf[:count], local_positions[base : base + count])
                T.copy(req_buf[:count], request_ids[base : base + count])
                T.copy(live_buf[:count], live_rows[base : base + count])
                T.copy(seq_buf[:count], kv_lens[base : base + count])

    return prepare_interleave_cp_rows


def prepare_interleave_cp_row_metadata(
    positions,
    slots,
    prefixes,
    *,
    cp_size,
    cp_rank,
    page_size,
    shard_end,
    real_end,
    local_size,
):
    position_dtype = "int64" if positions.dtype == torch.int64 else "int32"
    slot_dtype = "int64" if slots.dtype == torch.int64 else "int32"
    kernel = prepare_interleave_cp_rows_tl(
        cp_size, page_size, position_dtype, slot_dtype, "int32"
    )
    local_positions = positions.new_empty((local_size,))
    batch_ids = positions.new_empty((local_size,), dtype=torch.int64)
    live_rows = positions.new_empty((local_size,), dtype=torch.int8)
    kv_lens = positions.new_empty((local_size,), dtype=torch.int32)
    kernel(
        positions,
        slots,
        prefixes,
        local_positions,
        batch_ids,
        live_rows,
        kv_lens,
        cp_rank,
        shard_end,
        real_end,
    )
    return local_positions, batch_ids, live_rows.view(torch.bool), kv_lens
