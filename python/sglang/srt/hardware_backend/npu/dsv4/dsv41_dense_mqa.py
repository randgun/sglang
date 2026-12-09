"""Shared dense Index-K scoring for the C1 source and C2 layers."""

import functools
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from sglang.srt.hardware_backend.npu.dsv4.dsv41_paged_mqa_metadata import (
    expand_index_page_row,
    query_owner_and_length,
)


@functools.cache
def dense_mqa_ops():
    from deep_gemm import fp8_fp4_paged_mqa_logits, get_paged_mqa_logits_metadata
    from deep_select.interface import topk

    return fp8_fp4_paged_mqa_logits, get_paged_mqa_logits_metadata, topk


@triton.jit(
    do_not_specialize=["requests", "page_cols", "page_stride", "page_col_stride"]
)
def _prepare_dense_rows(
    final_lens,
    cu_query_lens,
    pages,
    row_lens,
    row_requests,
    row_pages,
    requests,
    page_cols,
    page_stride,
    page_col_stride,
    COMPRESS_RATIO: tl.constexpr,
):
    row = tl.program_id(0)
    owner, live, visible = query_owner_and_length(
        row, final_lens, cu_query_lens, requests
    )
    # Verify appends several queries from the same request. A row can only
    # see groups completed by its own position, including that position.
    tl.store(row_lens + row, visible // COMPRESS_RATIO)
    # Padding has its own request ID. DeepGEMM groups adjacent equal IDs
    # and takes the last row's length, so padding cannot share ID 0.
    tl.store(row_requests + row, owner)

    expand_index_page_row(
        pages, row_pages, row, owner, live, page_cols, page_stride, page_col_stride
    )


class PagedMqaRows(NamedTuple):
    """Per-query causal lengths, request IDs and physical KV page rows."""

    lengths: torch.Tensor
    requests: torch.Tensor
    page_table: torch.Tensor


class DenseMqaPlan(NamedTuple):
    rows: PagedMqaRows
    schedule: torch.Tensor


def prepare_dense_rows(
    final_lens: torch.Tensor,
    cu_query_lens: torch.Tensor,
    page_table: torch.Tensor,
    rows: int,
    compress_ratio: int,
) -> PagedMqaRows:
    """Return per-query causal lengths and logical request-page mapping."""
    pages = page_table.shape[1]
    lengths = final_lens.new_empty((rows, 1), dtype=torch.int32)
    owners = final_lens.new_empty(rows, dtype=torch.int32)
    tables = final_lens.new_empty((rows, pages), dtype=torch.int32)
    if rows:
        _prepare_dense_rows[(rows,)](
            final_lens,
            cu_query_lens,
            page_table,
            lengths,
            owners,
            tables,
            final_lens.numel(),
            pages,
            page_table.stride(0),
            page_table.stride(1),
            compress_ratio,
            num_warps=1,
        )
    return PagedMqaRows(lengths, owners, tables)


def prepare_dense_plan(
    make_schedule, final_lens, cu_query_lens, page_table, rows, heads, compress_ratio
) -> DenseMqaPlan:
    row_metadata = prepare_dense_rows(
        final_lens, cu_query_lens, page_table, rows, compress_ratio
    )
    schedule = make_schedule(row_metadata.lengths, heads, row_metadata.requests)
    return DenseMqaPlan(row_metadata, schedule)


def as_paged_mqa_inputs(q, scales, packed_cache, page_size):
    """View the FP4 bytes and paired scale bytes using the DeepGEMM ABI."""
    rows, heads, width = q.shape
    q_data = q.view(torch.int8).unsqueeze(1)
    q_scales = scales.view(rows, 1, heads, 4).view(torch.int16)
    # DeepGEMM's tensor shape describes the bytes per entry. The actual page
    # packs all keys first and then all scales (use_ascend_kv_layout=False).
    return (q_data, q_scales), packed_cache.view(-1, page_size, 1, width + 4)


def score_index_pages(score, q, scales, weights, packed_cache, page_size, plan):
    lengths, requests, page_table = plan.rows
    query, kv = as_paged_mqa_inputs(q, scales, packed_cache, page_size)
    return score(
        query,
        kv,
        weights,
        lengths,
        page_table,
        plan.schedule,
        page_table.shape[1] * page_size,
        indices=requests,
        use_ascend_kv_layout=False,
    )


def select_logical_topk(select, logits, lengths, k):
    select_k = min(k, logits.shape[1])
    _, result = select(
        logits,
        select_k,
        sorted=False,
        end=lengths,
        indices_type=torch.int32,
        sorted_index=True,
        idx_oob_fill_value=-1,
        return_value=False,
    )
    if select_k < k:
        result = torch.nn.functional.pad(result, (0, k - select_k), value=-1)
    return result
