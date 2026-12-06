"""Ascend pointwise Engram kernels with the eager FP32 rounding order."""

import tilelang
import torch
from tile_kernels.config import get_num_vec_cores
from tile_kernels.engram.utils import load_f32
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

from sglang.srt.hardware_backend.npu.dsv41_engram_layout import ENGRAM_HC_MULT
from sglang.srt.hardware_backend.npu.prefill_workspace import (
    PREFILL_WORKSPACE_TILE_ROWS,
)


# Each kernel task handles two of a token's HC copies.
_HC_COPIES_PER_TASK = 2
# The 950DT SIMD register holds 256 bytes, or 64 FP32 values.
_FP32_VECTOR_LANES = 64
# One 32-byte UB block holds the FP32 gates for one token.
_FP32_VALUES_PER_UB_BLOCK = 8


@tilelang.jit
def _pointwise(dim: int, num_cores: int, write_residual: bool):
    # TileLang specializes this kernel at compile time. The FP32 path writes
    # (hidden * weight) * key. The BF16 path writes hidden + gate * value,
    # rounding the multiply and add separately, as in the eager gate.
    rows = T.dynamic("rows")
    # A head here is one HC copy, as defined by the Engram layout.
    heads = ENGRAM_HC_MULT
    heads_per_task = _HC_COPIES_PER_TASK
    groups = heads // heads_per_task
    vector_width = _FP32_VECTOR_LANES
    out_dtype = T.bfloat16 if write_residual else T.float32
    operand_shape = (rows, heads) if write_residual else (heads, dim)
    gate_buffer_elements = _FP32_VALUES_PER_UB_BLOCK

    @T.prim_func
    def engram_pointwise(
        hidden: T.Tensor[(rows, heads, dim), T.bfloat16],
        kv: T.Tensor[(rows, heads + 1, dim), T.bfloat16],
        operand: T.Tensor[operand_shape, T.float32],
        output: T.Tensor[(rows, heads, dim), out_dtype],
    ):
        with T.Kernel(num_cores) as core:
            x_ub = T.alloc_shared((heads_per_task, dim), T.bfloat16)
            right_ub = T.alloc_shared(
                (1 if write_residual else heads_per_task, dim), T.bfloat16
            )
            out_ub = T.alloc_shared((heads_per_task, dim), out_dtype)
            if write_residual:
                gates_ub = T.alloc_shared((gate_buffer_elements,), T.float32)
                T.annotate_buffer_versions(
                    {x_ub: 2, right_ub: 2, out_ub: 2, gates_ub: 2}
                )
            else:
                weight_ub = T.alloc_shared((heads_per_task, dim), T.float32)
                T.annotate_buffer_versions({x_ub: 2, right_ub: 2, out_ub: 2})
                core_head = (core % groups) * heads_per_task
                T.copy(operand[core_head : core_head + heads_per_task, :], weight_ub)

            for row, group in T.Persistent(
                [rows, groups],
                num_cores,
                core,
                group_size=groups,
                num_stages=2,
            ):
                start = group * heads_per_task
                T.copy(hidden[row, start : start + heads_per_task, :], x_ub)
                if write_residual:
                    T.copy(kv[row, heads, :], right_ub[0, :])
                    T.copy(operand[row, :], gates_ub[:heads])
                else:
                    T.copy(kv[row, start : start + heads_per_task, :], right_ub)

                with T.SimdVF():
                    if write_residual:
                        gates = S.alloc_local((heads_per_task,), T.float32)
                        for head in T.unroll(heads_per_task, explicit=True):
                            gates[head] = S.vld(gates_ub[start + head], dist="BRC_B32")
                    for chunk in T.serial(dim // vector_width):
                        offset = chunk * vector_width
                        for head in T.unroll(heads_per_task, explicit=True):
                            x = load_f32(x_ub[head, offset])
                            if write_residual:
                                val = load_f32(right_ub[0, offset])
                                product = S.vmul(val, gates[head])
                                result = S.vadd(x, product)
                                S.vsts(
                                    out_ub[head, offset],
                                    S.vcvt(result, T.bfloat16),
                                    dist="PK_B32",
                                )
                            else:
                                key = load_f32(right_ub[head, offset])
                                weighted = S.vmul(x, S.vld(weight_ub[head, offset]))
                                S.vsts(out_ub[head, offset], S.vmul(weighted, key))
                T.copy(out_ub, output[row, start : start + heads_per_task, :])

    return engram_pointwise


@tilelang.jit
def _square(dim: int, num_cores: int, input_heads: int):
    # The KV input carries the shared value after its HC keys. Square only the keys.
    rows = T.dynamic("rows")
    # A head here is one HC copy, as defined by the Engram layout.
    heads = ENGRAM_HC_MULT
    heads_per_task = _HC_COPIES_PER_TASK
    groups = heads // heads_per_task
    vector_width = _FP32_VECTOR_LANES

    @T.prim_func
    def engram_pointwise_square(
        operand: T.Tensor[(rows, input_heads, dim), T.bfloat16],
        output: T.Tensor[(rows, heads, dim), T.float32],
    ):
        with T.Kernel(num_cores) as core:
            input_ub = T.alloc_shared((heads_per_task, dim), T.bfloat16)
            output_ub = T.alloc_shared((heads_per_task, dim), T.float32)
            T.annotate_buffer_versions({input_ub: 2, output_ub: 2})
            for row, group in T.Persistent(
                [rows, groups],
                num_cores,
                core,
                group_size=groups,
                num_stages=2,
            ):
                head_start = group * heads_per_task
                T.copy(
                    operand[row, head_start : head_start + heads_per_task, :], input_ub
                )
                with T.SimdVF():
                    for chunk in T.serial(dim // vector_width):
                        offset = chunk * vector_width
                        for head in T.unroll(heads_per_task, explicit=True):
                            value = load_f32(input_ub[head, offset])
                            S.vsts(output_ub[head, offset], S.vmul(value, value))
                T.copy(
                    output_ub, output[row, head_start : head_start + heads_per_task, :]
                )

    return engram_pointwise_square


def prefill_gate(
    hidden: torch.Tensor,
    kv: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    clamp: float,
    input_ids: torch.Tensor | None,
    image_token_id: int | None,
) -> torch.Tensor:
    """Evaluate the eager Engram gate with one reusable FP32 scratch tile."""
    rows, heads, dim = hidden.shape
    # KV rows contain one key per HC copy followed by the shared value.
    kv = kv.view(rows, heads + 1, dim)
    output = torch.empty_like(hidden)
    tile_rows = PREFILL_WORKSPACE_TILE_ROWS
    fp32_workspace = torch.empty_like(hidden[:tile_rows], dtype=torch.float32)
    num_cores = get_num_vec_cores()
    square_hidden = _square(dim, num_cores, heads)
    square_keys = _square(dim, num_cores, heads + 1)
    write_weighted_keys = _pointwise(dim, num_cores, False)
    write_gated_residual = _pointwise(dim, num_cores, True)

    for start in range(0, rows, tile_rows):
        tile = slice(start, start + tile_rows)
        hidden_tile, kv_tile, output_tile = hidden[tile], kv[tile], output[tile]
        workspace_tile = fp32_workspace[: hidden_tile.shape[0]]
        # All producers and reductions use this stream. Each read completes
        # before the following producer reuses the same FP32 tile.
        square_hidden(hidden_tile, workspace_tile)
        hidden_rstd = torch.rsqrt(workspace_tile.mean(-1) + eps)
        square_keys(kv_tile, workspace_tile)
        key_rstd = torch.rsqrt(workspace_tile.mean(-1) + eps)
        # Match the eager gate's multiply and reduction order before applying
        # the signed square root and sigmoid.
        write_weighted_keys(hidden_tile, kv_tile, weight, workspace_tile)
        score = workspace_tile.sum(-1) * (hidden_rstd * key_rstd) * dim**-0.5
        magnitude = score.abs().clamp_min(clamp).sqrt()
        gate = torch.sigmoid(torch.where(score < 0, -magnitude, magnitude))
        write_gated_residual(hidden_tile, kv_tile, gate, output_tile)
        # Image tokens bypass the Engram update and keep their input hidden states.
        if input_ids is not None and image_token_id is not None:
            torch.where(
                (input_ids[tile] == image_token_id)[:, None, None],
                hidden_tile,
                output_tile,
                out=output_tile,
            )
    return output
