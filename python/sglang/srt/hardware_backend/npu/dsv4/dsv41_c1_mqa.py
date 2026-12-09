"""C1 sparse scoring for the V4.1 layers that share a cache and candidate set."""

import functools
import logging
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.dsv4.decode_diagnostics import (
    decode_fast_path_enabled,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv41_dense_mqa import (
    PagedMqaRows,
    as_paged_mqa_inputs,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv41_paged_mqa_metadata import (
    expand_index_page_row,
    query_owner_and_length,
)
from sglang.srt.model_executor.forward_context import get_forward_context


logger = logging.getLogger(__name__)


@functools.cache
def _use_tilelang_restore() -> bool:
    # Called only for eligible shapes. Read the worker setting once at warmup.
    if envs.SGLANG_NPU_DSV41_C1_FORCE_TRITON_RESTORE.get():
        logger.warning("C1 index restore: using Triton instead of TileLang")
        return False
    return True


@functools.cache
def c1_mqa_ops():
    try:
        from deep_gemm import (
            fp8_fp4_paged_sparse_mqa_logits,
            get_paged_sparse_mqa_logits_metadata,
        )
        from deep_select.interface import topk
    except (ImportError, OSError) as exc:
        logger.warning("C1 DeepGEMM indexer unavailable; retaining QSLI: %s", exc)
        return None
    logger.info("C1 Decode/Verify indexer using DeepGEMM and DeepSelect")
    return fp8_fp4_paged_sparse_mqa_logits, get_paged_sparse_mqa_logits_metadata, topk


@triton.jit
def _selected_token_count(count, last_block, length, BLOCK: tl.constexpr):
    newest = (count > 0) & (last_block == (length - 1) // BLOCK)
    missing = (BLOCK - length % BLOCK) % BLOCK
    return count * BLOCK - tl.where(newest, missing, 0)


@triton.jit(
    do_not_specialize=[
        "requests",
        "page_cols",
        "page_stride",
        "page_col_stride",
        "block_cols",
        "candidate_row_stride",
        "candidate_col_stride",
        "count_stride",
    ]
)
def _prepare_c1_rows(
    final_lens,
    cu_query_lens,
    pages,
    candidates,
    counts,
    padded_candidates,
    causal_lens,
    owners,
    row_pages,
    compact_lens,
    requests,
    page_cols,
    page_stride,
    page_col_stride,
    block_cols,
    candidate_row_stride,
    candidate_col_stride,
    count_stride,
    BLOCK: tl.constexpr,
    CANDIDATE_TILE: tl.constexpr,
):
    row = tl.program_id(0)
    owner, live, length = query_owner_and_length(
        row, final_lens, cu_query_lens, requests
    )
    tl.store(owners + row, owner)
    tl.store(causal_lens + row, length)

    count = tl.load(counts + row * count_stride)
    cols = tl.arange(0, CANDIDATE_TILE)
    active = (cols < block_cols) & (cols < count)
    blocks = tl.load(
        candidates + row * candidate_row_stride + cols * candidate_col_stride,
        active,
        -1,
    )
    tl.store(
        padded_candidates + row * block_cols + cols,
        tl.where(active, blocks, 2147483647),
        cols < block_cols,
    )
    # Only the newest logical block can be incomplete. If selected, it
    # must be the maximum active ID even before sorting.
    last = tl.max(blocks, axis=0)
    compact = _selected_token_count(count, last, length, BLOCK)
    tl.store(compact_lens + row, tl.where(live, compact, 0))

    expand_index_page_row(
        pages, row_pages, row, owner, live, page_cols, page_stride, page_col_stride
    )


@triton.jit(
    do_not_specialize=["block_cols", "row_stride", "col_stride", "count_stride"]
)
def _prepare_ordered_c1_blocks(
    candidates,
    counts,
    causal_lens,
    padded_candidates,
    compact_lens,
    block_cols,
    row_stride,
    col_stride,
    count_stride,
    BLOCK: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, TILE)
    count = tl.load(counts + row * count_stride)
    src = candidates + row * row_stride
    active = (cols < block_cols) & (cols < count)
    blocks = tl.load(src + cols * col_stride, active, 2147483647)
    tl.store(padded_candidates + row * block_cols + cols, blocks, cols < block_cols)
    # DeepSelect already orders the valid prefix by logical block index.
    last = tl.load(src + (count - 1) * col_stride, count > 0, -1)
    length = tl.load(causal_lens + row)
    tl.store(compact_lens + row, _selected_token_count(count, last, length, BLOCK))


@triton.jit(do_not_specialize=["block_cols", "k", "row_stride"])
def _restore_logical_ids(
    ids, candidates, block_cols, k, row_stride, BLOCK: tl.constexpr, TILE: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.arange(0, TILE)
    ptr = ids + row * row_stride + col
    compact = tl.load(ptr, col < k, -1)
    picked = (compact >= 0) & (compact < block_cols * BLOCK)
    block = tl.load(candidates + row * block_cols + compact // BLOCK, picked, -1)
    result = tl.where(
        (block >= 0) & (block != 2147483647), block * BLOCK + compact % BLOCK, -1
    )
    tl.store(ptr, result, col < k)


class _C1Plan(NamedTuple):
    blocks: torch.Tensor
    compact_lens: torch.Tensor
    schedule: torch.Tensor


class _C1PlanState(NamedTuple):
    forward: object
    candidates: torch.Tensor
    packed_cache: torch.Tensor
    plan: _C1Plan


def _prepare_plan(
    make_schedule,
    final_lens,
    cu_query_lens,
    page_table,
    candidate_indices,
    candidate_lengths,
    page_size,
    block_size,
    *,
    source_rows: PagedMqaRows | None = None,
):
    blocks = candidate_indices.squeeze(1)
    rows, block_cols = blocks.shape
    counts = candidate_lengths.reshape(rows, 1)
    padded_blocks = blocks.new_empty((rows, block_cols))
    compact_lens = final_lens.new_empty(rows, dtype=torch.int32)
    if source_rows is not None and decode_fast_path_enabled(
        envs.SGLANG_NPU_DSV41_C1_REUSE_SOURCE_ROWS
    ):
        # Reuse the source's page rows and DeepSelect's sorted block prefix.
        lengths, owners, row_pages = source_rows
        causal_lens = lengths.view(-1)
        _prepare_ordered_c1_blocks[(rows,)](
            blocks,
            counts,
            causal_lens,
            padded_blocks,
            compact_lens,
            block_cols,
            blocks.stride(0),
            blocks.stride(1),
            counts.stride(0),
            block_size,
            triton.next_power_of_2(block_cols),
            num_warps=1,
        )
        sorted_blocks = padded_blocks
    else:
        page_cols = page_table.shape[1]
        causal_lens = final_lens.new_empty(rows, dtype=torch.int32)
        owners = final_lens.new_empty(rows, dtype=torch.int32)
        row_pages = page_table.new_empty((rows, page_cols))
        _prepare_c1_rows[(rows,)](
            final_lens,
            cu_query_lens,
            page_table,
            blocks,
            counts,
            padded_blocks,
            causal_lens,
            owners,
            row_pages,
            compact_lens,
            final_lens.numel(),
            page_cols,
            page_table.stride(0),
            page_table.stride(1),
            block_cols,
            blocks.stride(0),
            blocks.stride(1),
            counts.stride(0),
            block_size,
            triton.next_power_of_2(block_cols),
            num_warps=1,
        )
        # QLI emits candidates in score order. DeepGEMM walks logical blocks.
        sorted_blocks = padded_blocks.sort(dim=1).values
    schedule = make_schedule(
        causal_lens, row_pages, owners, page_size, sorted_blocks, torch.int8, block_size
    )
    return _C1Plan(sorted_blocks, compact_lens, schedule)


def c1_decode_topk(
    metadata,
    q,
    scales,
    weights,
    packed_cache,
    page_size,
    final_lens,
    candidate_indices,
    candidate_lengths,
    block_size,
    k,
    *,
    source_rows: PagedMqaRows | None = None,
    split_dsa: bool = False,
):
    """Gather candidate KV once and score it with each consumer layer's own Q."""
    score, make_schedule, select = c1_mqa_ops()
    rows = q.size(0)
    if rows == 0:
        return final_lens.new_empty((0, k), dtype=torch.int32)
    scope = get_forward_context()
    state = getattr(metadata, "dsv41_c1_mqa_plan", None)
    # DeepGEMM caches the selected K bytes on the first scoring call. Reuse
    # requires the same source cache and candidate set within one forward.
    if (
        state is None
        or state.forward is not scope
        or state.candidates is not candidate_indices
        or state.packed_cache is not packed_cache
        or not decode_fast_path_enabled(envs.SGLANG_NPU_DSV41_C1_REUSE_MQA_PLAN)
    ):
        plan = _prepare_plan(
            make_schedule,
            final_lens,
            metadata.actual_seq_lengths_q_pa,
            metadata.c1_index_page_table,
            candidate_indices,
            candidate_lengths,
            page_size,
            block_size,
            source_rows=source_rows,
        )
        metadata.dsv41_c1_mqa_plan = _C1PlanState(
            scope, candidate_indices, packed_cache, plan
        )
    else:
        plan = state.plan
    query, kv = as_paged_mqa_inputs(q, scales, packed_cache, page_size)
    block_cols = plan.blocks.shape[1]
    logits = score(
        query,
        kv,
        weights,
        plan.schedule,
        block_cols,
        block_size,
    )
    _, indices = select(
        logits,
        k,
        end=plan.compact_lens,
        indices_type=torch.int32,
        sorted_index=True,
        idx_oob_fill_value=-1,
        return_value=False,
    )
    # The Ascend restore kernel copies 32-byte aligned int32 rows into UB.
    if (
        split_dsa
        and block_size in (8, 16)
        and indices.stride(0) % 8 == 0
        and block_cols % 8 == 0
        and block_cols <= 4096
        and _use_tilelang_restore()
    ):
        from .dsv41_restore_candidate_indices import (
            restore_candidate_indices_inplace_tl,
        )

        restore = restore_candidate_indices_inplace_tl(k, block_cols, block_size)
        restore(indices, plan.blocks)
    else:
        _restore_logical_ids[(rows,)](
            indices,
            plan.blocks,
            block_cols,
            k,
            indices.stride(0),
            block_size,
            triton.next_power_of_2(k),
            num_warps=1,
        )
    return indices
