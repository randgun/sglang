"""Row metadata and sparse index mapping for the Ascend paged MQA indexer."""

import torch
import triton
import triton.language as tl
from sgl_kernel_npu.utils.triton_utils import get_device_properties


@triton.jit
def _prepare_paged_mqa_rows(
    KV_LENS,
    CU_Q,
    PAGES,
    ROW_LENS,
    ROW_OWNERS,
    ROW_PAGES,
    ROWS: tl.constexpr,
    REQUESTS: tl.constexpr,
    REQUEST_TILE: tl.constexpr,
    PAGE_COLS: tl.constexpr,
    PAGE_TILE: tl.constexpr,
    PAGE_ROW_STRIDE: tl.constexpr,
    PAGE_COL_STRIDE: tl.constexpr,
    RATIO: tl.constexpr,
    EXPAND: tl.constexpr,
    COPY_PAGES: tl.constexpr,
):
    request = tl.arange(0, REQUEST_TILE)
    starts_at = tl.load(CU_Q)
    ends = tl.load(CU_Q + request + 1, request < REQUESTS, 0)
    for row in range(tl.program_id(0), ROWS, tl.num_programs(0)):
        owner = tl.sum(
            ((request < REQUESTS) & (starts_at + row >= ends)).to(tl.int32), 0
        )
        length_row = owner if EXPAND else row
        length = tl.load(KV_LENS + length_row).to(tl.int32)
        tl.store(ROW_LENS + row, length // RATIO)
        tl.store(ROW_OWNERS + row, owner)
        if COPY_PAGES:
            for tile in range(tl.cdiv(PAGE_COLS, PAGE_TILE)):
                col = tile * PAGE_TILE + tl.arange(0, PAGE_TILE)
                page = tl.load(
                    PAGES + length_row * PAGE_ROW_STRIDE + col * PAGE_COL_STRIDE,
                    col < PAGE_COLS,
                    0,
                )
                tl.store(ROW_PAGES + row * PAGE_COLS + col, page, col < PAGE_COLS)


def prepare_ascend_paged_mqa_rows(
    kv_lens: torch.Tensor,
    cu_q: torch.Tensor,
    pages: torch.Tensor,
    rows: int,
    ratio: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build int32 DeepGEMM bounds, request IDs and row page tables on Ascend.

    The cumulative query lengths are in request order and may include empty
    requests. KV lengths are the final per-request lengths for this forward.
    """
    row_lens = torch.empty(rows, dtype=torch.int32, device=kv_lens.device)
    row_owners = torch.empty_like(row_lens)
    expand = pages.shape[0] != rows
    copy_pages = expand or pages.dtype != torch.int32 or not pages.is_contiguous()
    page_cols = pages.shape[1]
    row_pages = (
        torch.empty((rows, page_cols), dtype=torch.int32, device=pages.device)
        if copy_pages
        else pages
    )
    if rows:
        _, vector_cores = get_device_properties()
        _prepare_paged_mqa_rows[(min(rows, vector_cores),)](
            kv_lens,
            cu_q,
            pages,
            row_lens,
            row_owners,
            row_pages,
            rows,
            kv_lens.numel(),
            triton.next_power_of_2(kv_lens.numel()),
            page_cols,
            min(1024, triton.next_power_of_2(max(page_cols, 1))),
            pages.stride(0),
            pages.stride(1),
            ratio,
            expand,
            copy_pages,
            num_warps=1,
        )
    return row_lens, row_owners, row_pages


@triton.jit
def _sorted_candidate_lengths(
    BLOCKS,
    KV_LENS,
    OUTPUT,
    ROWS: tl.constexpr,
    CANDIDATES: tl.constexpr,
    CANDIDATE_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    length = tl.load(KV_LENS + row, row < ROWS, 0)
    count = tl.minimum(tl.cdiv(length, BLOCK_SIZE), CANDIDATES)
    last = tl.load(
        BLOCKS + row * CANDIDATE_STRIDE + count - 1,
        (row < ROWS) & (count > 0),
        -1,
    )
    # Only the final selected block can be partial.
    padding = tl.maximum((last + 1) * BLOCK_SIZE - length, 0)
    tl.store(OUTPUT + row, count * BLOCK_SIZE - padding, row < ROWS)


def ascend_sorted_candidate_lengths(
    blocks: torch.Tensor, kv_lens: torch.Tensor, block_size: int
) -> torch.Tensor:
    """Length of a compact Ascend MQA row with sorted, unique candidates."""
    rows, candidates = blocks.shape
    compact = torch.empty_like(kv_lens)
    if rows:
        tile = min(256, triton.next_power_of_2(rows))
        _sorted_candidate_lengths[(triton.cdiv(rows, tile),)](
            blocks,
            kv_lens,
            compact,
            rows,
            candidates,
            blocks.stride(0),
            block_size,
            tile,
            num_warps=1,
        )
    return compact


@triton.jit
def _map_sparse_mqa_indices(
    INDICES,
    BLOCKS,
    COMPACT_LENS,
    PAGES,
    ROWS: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_TILE: tl.constexpr,
    TOPK_STRIDE: tl.constexpr,
    CANDIDATES: tl.constexpr,
    CANDIDATE_STRIDE: tl.constexpr,
    CANDIDATE_SIZE: tl.constexpr,
    PAGE_COLS: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    i = tl.arange(0, TOPK_TILE)
    for row in range(tl.program_id(0), ROWS, tl.num_programs(0)):
        length = tl.load(COMPACT_LENS + row)
        idx = tl.load(INDICES + row * TOPK_STRIDE + i, i < TOPK, -1)
        slot = idx // CANDIDATE_SIZE
        valid = (i < TOPK) & (i < length) & (idx >= 0) & (slot < CANDIDATES)
        block = tl.load(BLOCKS + row * CANDIDATE_STRIDE + slot, valid, -1)
        logical = block * CANDIDATE_SIZE + idx % CANDIDATE_SIZE
        page = logical // PAGE_SIZE
        live = valid & (block >= 0) & (page < PAGE_COLS)
        physical = tl.load(PAGES + row * PAGE_STRIDE + page, live, 0)
        out = tl.where(live, physical * PAGE_SIZE + logical % PAGE_SIZE, -1)
        tl.store(INDICES + row * TOPK_STRIDE + i, out, i < TOPK)


def map_ascend_sparse_mqa_indices_(
    indices: torch.Tensor,
    blocks: torch.Tensor,
    compact_lens: torch.Tensor,
    pages: torch.Tensor,
    block_size: int,
    page_size: int,
) -> None:
    """Restore compact Ascend Top-K indices and map them to KV slots in place."""
    rows, topk = indices.shape
    if rows:
        _, vector_cores = get_device_properties()
        _map_sparse_mqa_indices[(min(rows, vector_cores),)](
            indices,
            blocks,
            compact_lens,
            pages,
            rows,
            topk,
            triton.next_power_of_2(topk),
            indices.stride(0),
            blocks.shape[1],
            blocks.stride(0),
            block_size,
            pages.shape[1],
            pages.stride(0),
            page_size,
            num_warps=1,
        )
