"""Device-local MXFP8 Engram lookup and projection for Ascend 950 prefill."""

import torch
from sglang.srt.arg_groups.engram_config import EngramLookup
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.dp_attention import world_dp_gather_enabled
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel, get_spec


def _is_packed_prefill(table, batch):
    if batch is None:
        return False
    if table.tp_size == 1:
        return batch.forward_mode == ForwardMode.EXTEND
    parallel = get_parallel()
    if (
        parallel.attn_dp_size != table.tp_size
        or parallel.attn_cp_size != 1
        or batch.dp_padding_mode is None
        or world_dp_gather_enabled()
        or envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.get()
        or table.lookup != EngramLookup.ALL_REDUCE
    ):
        return False
    # Never select different payload dtypes on different ranks: a locally
    # idle rank participates too. Captured prefill sets the global mode; eager
    # non-speculative batches can instead carry just the synchronized flag.
    if batch.global_forward_mode is not None:
        return batch.global_forward_mode == ForwardMode.EXTEND
    return batch.is_extend_in_batch and get_spec().speculative_algorithm is None


def try_packed_wkv(engram, ids, batch):
    table, wkv = engram.embed, engram.wkv
    if (
        not is_npu_arch35()
        or table._offload_backend is not None
        or table.host_table is not None
        or table.peer is not None
        or table.weight.dtype != torch.float8_e4m3fn
        or table.dim != 256
        or not _is_packed_prefill(table, batch)
        or type(wkv) is not ReplicatedLinear
    ):
        return None

    from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
        NPUMXFP8LinearMethod,
        npu_w8a8_mxfp8_linear,
    )

    method = wkv.quant_method
    if not (
        isinstance(method, NPUMXFP8LinearMethod)
        or getattr(method, "w8a8_block_fp8_linear", None) is npu_w8a8_mxfp8_linear
    ):
        return None
    width = ids.shape[1] * table.dim
    if (
        wkv.weight.dtype != torch.float8_e4m3fn
        or wkv.weight.shape != (width, wkv.output_size)
        or wkv.weight_scale_inv.shape != (width // 64, wkv.output_size, 2)
        or wkv.weight_scale_inv.dtype not in (torch.uint8, torch.float8_e8m0fnu)
    ):
        return None

    from sglang.srt.hardware_backend.npu.dsv4.engram_lookup import (
        gather_engram_rows,
        unpack_engram_rows,
    )

    def owned_rows(global_ids):
        # Each head owns whole int32 words (256 data bytes + 8 scale bytes).
        # SUM therefore transports the sole owner's bits without FP arithmetic.
        return gather_engram_rows(
            table.weight, table.scale, global_ids, row_start=table.row_start
        ).view(torch.int32)

    if table.tp_size == 1:
        packed = owned_rows(ids)
    elif table._column_exchange_phase == "prefill" and (
        rows := table._dp_column_exchange_rows(batch)
    ):
        packed = table._exchange_column_rows(ids, rows, owned_rows)
        table._log_column_exchange(batch, rows)
    else:
        packed = table._dp_global_buffer_lookup(ids, batch, lookup_rows=owned_rows)
    if ids.shape[0] == 0:
        return wkv.weight.new_empty((0, wkv.output_size), dtype=torch.bfloat16)
    return wkv(unpack_engram_rows(packed.view(torch.uint8), width))[0]
