# SPDX-License-Identifier: Apache-2.0
"""Route large prefill batches in bounded tiles without borrowing EP storage."""

import torch

from sglang.kernels.ops.moe.mega_gate import bf16_mega_gate


def tiled_gate(x, weight, top_k, *, tile_rows, out, **kwargs):
    # All tiles must survive until the dispatcher consumes them. Writing them
    # all into the same symmetric slot here would overwrite the first route.
    assert out is None and tile_rows > 0
    ids = x.new_empty((len(x), top_k), dtype=torch.int64)
    weights = x.new_empty((len(x), top_k), dtype=torch.float32)
    for first in range(0, len(x), tile_rows):
        rows = slice(first, first + tile_rows)
        args = kwargs.copy()
        for key in ("valid_token_mask", "image_token_mask", "hash_topk_ids"):
            if args[key] is not None:
                args[key] = args[key][rows]
        bf16_mega_gate(x[rows], weight, top_k, out=(ids[rows], weights[rows]), **args)
    # The caller applies simulation / logical-to-physical mapping ONCE in
    # original token order, then uses the existing fenced EP tile dispatcher.
    return weights, ids
