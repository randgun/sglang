"""Ascend pointwise Engram kernels with the eager FP32 rounding order."""

import tilelang
import torch
from tile_kernels.config import get_num_vec_cores
from tile_kernels.engram.utils import load_f32
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S


@tilelang.jit
def _pointwise(dim: int, num_cores: int, write_residual: bool):
    rows = T.dynamic("rows")
    heads = 4
    heads_per_task = 2
    groups = heads // heads_per_task
    vector_width = 64
    out_dtype = T.bfloat16 if write_residual else T.float32
    operand_shape = (rows, heads) if write_residual else (heads, dim)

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
                gates_ub = T.alloc_shared((8,), T.float32)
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
    rows = T.dynamic("rows")
    heads = 4
    heads_per_task = 2
    groups = heads // heads_per_task
    vector_width = 64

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


def square_into(operand, output):
    _square(operand.shape[-1], get_num_vec_cores(), operand.shape[-2])(operand, output)


def weighted_product(hidden, kv, weight, output=None):
    if output is None:
        output = torch.empty_like(hidden, dtype=torch.float32)
    _pointwise(hidden.shape[-1], get_num_vec_cores(), False)(hidden, kv, weight, output)
    return output


def add_residual(hidden, kv, gate, output=None):
    if output is None:
        output = torch.empty_like(hidden)
    _pointwise(hidden.shape[-1], get_num_vec_cores(), True)(hidden, kv, gate, output)
    return output


def gate_with_workspace(hidden, kv, weight, eps, clamp, output=None, workspace=None):
    """Reuse one FP32 workspace across the original mean and sum reductions."""
    if workspace is None:
        workspace = torch.empty_like(hidden, dtype=torch.float32)
    # Producers and reductions use the same stream, so each reuse follows its consumer.
    square_into(hidden, workspace)
    rstd_hidden = torch.rsqrt(workspace.mean(-1) + eps)
    square_into(kv, workspace)
    rstd_key = torch.rsqrt(workspace.mean(-1) + eps)
    weighted_product(hidden, kv, weight, workspace)
    score = workspace.sum(-1) * (rstd_hidden * rstd_key) * hidden.shape[-1] ** -0.5
    magnitude = score.abs().clamp_min(clamp).sqrt()
    gate = torch.sigmoid(torch.where(score < 0, -magnitude, magnitude))
    return add_residual(hidden, kv, gate, output)


def prefill_gate(hidden, kv, weight, eps, clamp, input_ids, image_token_id):
    """Keep the FP32 workspace bounded and write directly to the BF16 output."""
    rows = hidden.shape[0]
    kv = kv.view(rows, 5, 5120)
    output = torch.empty_like(hidden)
    workspace = torch.empty_like(hidden[:4096], dtype=torch.float32)
    for start in range(0, rows, 4096):
        tile = slice(start, start + 4096)
        hidden_tile = hidden[tile]
        output_tile = output[tile]
        gate_with_workspace(
            hidden_tile,
            kv[tile],
            weight,
            eps,
            clamp,
            output_tile,
            workspace=workspace[: hidden_tile.shape[0]],
        )
        if input_ids is not None:
            torch.where(
                (input_ids[tile] == image_token_id)[:, None, None],
                hidden_tile,
                output_tile,
                out=output_tile,
            )
    return output
