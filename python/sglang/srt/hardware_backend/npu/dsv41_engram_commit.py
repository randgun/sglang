"""Ascend history commit for DSpark verify paths outside the static tail."""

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
def engram_commit_after_verify_history_tl(width, token_dtype, slot_dtype, length_dtype):
    bs = T.dynamic("bs")
    slots = T.dynamic("slots")
    block = T.dynamic("block")
    stride = T.dynamic("stride")
    rows_per_tile = 64
    cores = tile_kernels.get_num_vec_cores()

    @T.prim_func
    def engram_commit_after_verify_history(
        history: T.Tensor((slots, width), "int32"),
        tokens: T.StridedTensor((bs, block), (stride, 1), token_dtype),
        req_slots: T.Tensor((bs,), slot_dtype),
        commit_lens: T.Tensor((bs,), length_dtype),
    ):
        with T.Kernel(cores) as core:
            for tile in T.Persistent(
                [T.ceildiv(bs, rows_per_tile)], cores, core, group_size=1
            ):
                row_base = tile * rows_per_tile
                with T.SimtVF(threads=rows_per_tile):
                    for i in T.Parallel(rows_per_tile):
                        row = row_base + i
                        if row < bs:
                            count = T.cast(commit_lens[row], "int32")
                            if count > 0:
                                slot = T.cast(req_slots[row], "int32")
                                for col in T.serial(width):
                                    # The source in history is strictly to the right.
                                    src = count + col
                                    if src < width:
                                        history[slot, col] = history[slot, src]
                                    else:
                                        history[slot, col] = T.cast(
                                            tokens[row, src - width], "int32"
                                        )

    return engram_commit_after_verify_history
