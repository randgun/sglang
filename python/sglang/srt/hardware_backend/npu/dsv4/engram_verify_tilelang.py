"""Fused Engram hash IDs for fixed-width DSpark Verify on Ascend A5."""

import tilelang
import torch
from tilelang.ascend import language as T


@tilelang.jit(
    out_idx=None,
    pass_configs={tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True},
)
def _compile_verify_hash(
    rows,
    width,
    layers,
    heads,
    vocab,
    ids_dtype,
    pos_dtype,
    slots_dtype,
    history_dtype,
    map_dtype,
    pad_id,
    image_token,
    mm_pad_shift,
):
    cores = min(rows, 32)
    work = ((rows + cores - 1) // cores) * layers * heads
    history_rows = T.dynamic("history_rows")

    @T.prim_func
    def engram_verify_hash_fused(
        input_ids: T.Tensor((rows,), ids_dtype),
        positions: T.Tensor((rows,), pos_dtype),
        history: T.Tensor((history_rows, 3), history_dtype),
        slots: T.Tensor((rows // width,), slots_dtype),
        token_map: T.Tensor((vocab,), map_dtype),
        multipliers: T.Tensor((layers, 4), T.int64),
        primes: T.Tensor((layers, 3, heads), T.int64),
        offsets: T.Tensor((layers, 3 * heads), T.int64),
        output: T.Tensor((rows, layers, 3 * heads), T.int64),
    ):
        with T.Kernel(cores) as core:
            with T.SimtVF(threads=64):
                for lane in T.Parallel(work):
                    row = core + lane // (layers * heads) * cores
                    layer = lane // heads % layers
                    head = lane % heads
                    if row < rows:
                        req = slots[row // width]
                        within = row % width
                        pos = positions[row]
                        rolling = T.alloc_var(T.int64, 0)
                        blocked = T.alloc_var(T.int32, 0)
                        token = T.alloc_var(T.int64, 0)
                        mapped = T.alloc_var(T.int64, 0)
                        for shift in T.unroll(4, explicit=True):
                            if shift <= within:
                                token = T.cast(input_ids[row - shift], T.int64)
                            else:
                                token = T.cast(
                                    history[req, 3 + within - shift], T.int64
                                )
                            if pos < shift:
                                blocked = 1
                            if image_token >= 0:
                                if token >= mm_pad_shift or token == image_token:
                                    blocked = 1
                            mapped = pad_id
                            if blocked == 0:
                                if token < 0:
                                    token = token + vocab
                                mapped = T.cast(token_map[token], T.int64)
                            rolling = T.bitwise_xor(
                                rolling, mapped * multipliers[layer, shift]
                            )
                            if shift > 0:
                                col = (shift - 1) * heads + head
                                output[row, layer, col] = (
                                    T.floormod(rolling, primes[layer, shift - 1, head])
                                    + offsets[layer, col]
                                )

    return engram_verify_hash_fused


def try_engram_verify_tilelang(
    input_ids,
    positions,
    history,
    slots,
    token_map,
    multipliers,
    primes,
    offsets,
    *,
    width,
    pad_id,
    image_token_id,
    mm_pad_shift,
):
    """Launch one kernel or preserve the existing path for other layouts."""
    rows = input_ids.numel()
    if (
        width != 6
        or slots.ndim != 1
        or slots.numel() not in (1, 2, 4, 8)
        or rows != slots.numel() * width
        or input_ids.ndim != 1
        or positions.shape != input_ids.shape
        or history.ndim != 2
        or history.shape[1] != 3
        or token_map.ndim != 1
        or primes.ndim != 3
    ):
        return None

    layers, ngrams, heads = primes.shape
    if (
        ngrams != 3
        or not layers
        or not heads
        or multipliers.shape != (layers, 4)
        or offsets.shape != (layers, 3 * heads)
    ):
        return None

    inputs = (input_ids, positions, history, slots, token_map)
    params = (multipliers, primes, offsets)
    device = input_ids.device
    if (
        device.type != "npu"
        or any(t.device != device or not t.is_contiguous() for t in inputs + params)
        or any(t.dtype not in (torch.int32, torch.int64) for t in inputs)
        or any(t.dtype != torch.int64 for t in params)
    ):
        return None

    dtypes = {torch.int32: "int32", torch.int64: "int64"}
    kernel = _compile_verify_hash(
        rows,
        width,
        layers,
        heads,
        token_map.numel(),
        dtypes[input_ids.dtype],
        dtypes[positions.dtype],
        dtypes[slots.dtype],
        dtypes[history.dtype],
        dtypes[token_map.dtype],
        pad_id,
        image_token_id if image_token_id is not None else -1,
        mm_pad_shift,
    )
    output = torch.empty((rows, layers, 3 * heads), dtype=torch.int64, device=device)
    kernel(*inputs, *params, output)
    return output
