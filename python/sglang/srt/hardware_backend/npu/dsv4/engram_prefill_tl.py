# SPDX-License-Identifier: Apache-2.0
# Adapted from DeepInfer (70081482), asc/prepare_prefill_ngram.py.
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
def prepare_engram_prefill_tl(
    ngram: int, image_token_id: int | None, mm_pad_shift: int
):
    total = T.dynamic("total")
    real = T.dynamic("real")
    bs = T.dynamic("bs")
    cores = tile_kernels.get_num_vec_cores()

    @T.prim_func
    def prepare_engram_prefill_windows(
        tokens: T.Tensor((total,), "int64"),
        history: T.Tensor((bs, ngram - 1), "int64"),
        row: T.Tensor((real,), "int64"),
        starts: T.Tensor((bs,), "int64"),
        positions: T.Tensor((real,), "int64"),
        output: T.Tensor((real, ngram), "int64"),
        blocked: T.Tensor((real, ngram), "int8"),
    ):
        with T.Kernel(cores) as core:
            buf = T.alloc_shared((256, ngram), "int64")
            mask = T.alloc_shared((256, ngram), "int8")
            for tile in T.Persistent([T.ceildiv(real, 256)], cores, core, group_size=1):
                base = tile * 256
                size = T.min(256, real - base)
                with T.SimtVF(threads=256):
                    for i in T.Parallel(256):
                        if i < size:
                            q = base + i
                            seq = T.cast(row[q], "int32")
                            offset = q - T.cast(starts[seq], "int32")
                            hit_image = T.alloc_var("bool", False)
                            for j in T.serial(ngram):
                                token = T.alloc_var("int64", 0)
                                if j <= offset:
                                    token = tokens[q - j]
                                else:
                                    token = history[seq, ngram - 1 + offset - j]
                                if image_token_id is not None:
                                    if token >= mm_pad_shift:
                                        token = image_token_id
                                    hit_image = hit_image or token == image_token_id
                                buf[i, j] = token
                                mask[i, j] = T.cast(
                                    positions[q] < j or hit_image, "int8"
                                )
                T.copy(buf[:size, :], output[base : base + size, :])
                T.copy(mask[:size, :], blocked[base : base + size, :])

    return prepare_engram_prefill_windows
