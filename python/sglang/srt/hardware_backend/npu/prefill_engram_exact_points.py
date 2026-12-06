"""Ascend pointwise Engram kernels with the eager FP32 rounding order."""

import tilelang
import torch
from tile_kernels.config import get_num_vec_cores
from tile_kernels.engram.utils import load_f32
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

from sglang.srt.hardware_backend.npu.prefill_workspace import (
    PREFILL_WORKSPACE_TILE_ROWS,
)


# Both kernels split one token's HC copies across tasks.
_HC_COPIES_PER_TASK = 2
# On Ascend 950DT, one 256-byte vector holds 64 FP32 values.
_FP32_VECTOR_LANES = 64
# Reserve one 32-byte UB block for the FP32 gates of a token.
_FP32_VALUES_PER_UB_BLOCK = 8


@tilelang.jit
def _pointwise(dim: int, num_cores: int, hc_mult: int, write_residual: bool):
    # TileLang specializes this kernel at compile time. The FP32 path writes
    # (hidden * weight) * key. The BF16 path writes hidden + gate * value,
    # rounding the multiply and add separately, as in the eager gate.
    rows = T.dynamic("rows")
    copies_per_task = _HC_COPIES_PER_TASK
    groups = hc_mult // copies_per_task
    vector_width = _FP32_VECTOR_LANES
    out_dtype = T.bfloat16 if write_residual else T.float32
    operand_shape = (rows, hc_mult) if write_residual else (hc_mult, dim)
    gate_buffer_elements = _FP32_VALUES_PER_UB_BLOCK

    @T.prim_func
    def engram_pointwise(
        hidden: T.Tensor[(rows, hc_mult, dim), T.bfloat16],
        kv: T.Tensor[(rows, hc_mult + 1, dim), T.bfloat16],
        operand: T.Tensor[operand_shape, T.float32],
        output: T.Tensor[(rows, hc_mult, dim), out_dtype],
    ):
        with T.Kernel(num_cores) as core:
            x_ub = T.alloc_shared((copies_per_task, dim), T.bfloat16)
            right_ub = T.alloc_shared(
                (1 if write_residual else copies_per_task, dim), T.bfloat16
            )
            out_ub = T.alloc_shared((copies_per_task, dim), out_dtype)
            if write_residual:
                gates_ub = T.alloc_shared((gate_buffer_elements,), T.float32)
                # Double-buffer the row inputs and outputs for the pipeline.
                T.annotate_buffer_versions(
                    {x_ub: 2, right_ub: 2, out_ub: 2, gates_ub: 2}
                )
            else:
                weight_ub = T.alloc_shared((copies_per_task, dim), T.float32)
                T.annotate_buffer_versions({x_ub: 2, right_ub: 2, out_ub: 2})
                core_copy_start = (core % groups) * copies_per_task
                T.copy(
                    operand[core_copy_start : core_copy_start + copies_per_task, :],
                    weight_ub,
                )

            for row, group in T.Persistent(
                [rows, groups],
                num_cores,
                core,
                group_size=groups,
                num_stages=2,
            ):
                start = group * copies_per_task
                T.copy(hidden[row, start : start + copies_per_task, :], x_ub)
                if write_residual:
                    T.copy(kv[row, hc_mult, :], right_ub[0, :])
                    T.copy(operand[row, :], gates_ub[:hc_mult])
                else:
                    T.copy(kv[row, start : start + copies_per_task, :], right_ub)

                with T.SimdVF():
                    if write_residual:
                        gates = S.alloc_local((copies_per_task,), T.float32)
                        for copy in T.unroll(copies_per_task, explicit=True):
                            gates[copy] = S.vld(gates_ub[start + copy], dist="BRC_B32")
                    for chunk in T.serial(dim // vector_width):
                        offset = chunk * vector_width
                        for copy in T.unroll(copies_per_task, explicit=True):
                            x = load_f32(x_ub[copy, offset])
                            if write_residual:
                                val = load_f32(right_ub[0, offset])
                                product = S.vmul(val, gates[copy])
                                result = S.vadd(x, product)
                                S.vsts(
                                    out_ub[copy, offset],
                                    S.vcvt(result, T.bfloat16),
                                    dist="PK_B32",
                                )
                            else:
                                key = load_f32(right_ub[copy, offset])
                                weighted = S.vmul(x, S.vld(weight_ub[copy, offset]))
                                S.vsts(out_ub[copy, offset], S.vmul(weighted, key))
                T.copy(out_ub, output[row, start : start + copies_per_task, :])

    return engram_pointwise


@tilelang.jit
def _square(dim: int, num_cores: int, hc_mult: int, input_has_value: bool):
    # The KV input carries the shared value after its keys. Square only the keys.
    input_copies = hc_mult + 1 if input_has_value else hc_mult
    rows = T.dynamic("rows")
    copies_per_task = _HC_COPIES_PER_TASK
    groups = hc_mult // copies_per_task
    vector_width = _FP32_VECTOR_LANES

    @T.prim_func
    def engram_pointwise_square(
        operand: T.Tensor[(rows, input_copies, dim), T.bfloat16],
        output: T.Tensor[(rows, hc_mult, dim), T.float32],
    ):
        with T.Kernel(num_cores) as core:
            input_ub = T.alloc_shared((copies_per_task, dim), T.bfloat16)
            output_ub = T.alloc_shared((copies_per_task, dim), T.float32)
            T.annotate_buffer_versions({input_ub: 2, output_ub: 2})
            for row, group in T.Persistent(
                [rows, groups],
                num_cores,
                core,
                group_size=groups,
                num_stages=2,
            ):
                copy_start = group * copies_per_task
                T.copy(
                    operand[row, copy_start : copy_start + copies_per_task, :], input_ub
                )
                with T.SimdVF():
                    for chunk in T.serial(dim // vector_width):
                        offset = chunk * vector_width
                        for copy in T.unroll(copies_per_task, explicit=True):
                            value = load_f32(input_ub[copy, offset])
                            S.vsts(output_ub[copy, offset], S.vmul(value, value))
                T.copy(
                    output_ub, output[row, copy_start : copy_start + copies_per_task, :]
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
    rows, hc_mult, dim = hidden.shape
    # KV rows contain one key per HC copy followed by the shared value.
    kv = kv.view(rows, hc_mult + 1, dim)
    output = torch.empty_like(hidden)
    tile_rows = PREFILL_WORKSPACE_TILE_ROWS
    fp32_workspace = torch.empty_like(hidden[:tile_rows], dtype=torch.float32)
    num_cores = get_num_vec_cores()
    square_hidden = _square(dim, num_cores, hc_mult, False)
    square_keys = _square(dim, num_cores, hc_mult, True)
    write_weighted_keys = _pointwise(dim, num_cores, hc_mult, False)
    write_gated_residual = _pointwise(dim, num_cores, hc_mult, True)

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
