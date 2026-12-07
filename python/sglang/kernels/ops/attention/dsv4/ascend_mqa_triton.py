"""Request-major MQA bounds and page expansion on Ascend."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rows(
    KV,
    CU,
    POS,
    SLOTS,
    PAGES,
    VISIBLE,
    OWNERS,
    OUT,
    ROWS: tl.constexpr,
    REQUESTS: tl.constexpr,
    COLS: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    PAGE_COL_STRIDE: tl.constexpr,
    RATIO: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    MIN_SLOT: tl.constexpr,
    SLOT_ROWS: tl.constexpr,
    PAGE_FACTOR: tl.constexpr,
    QUERY_START: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lane = tl.arange(0, 4)
    col_lane = tl.arange(0, BLOCK)
    last = tl.minimum(tl.maximum(tl.load(CU + REQUESTS) - QUERY_START, 0), ROWS)
    for base in range(last + tl.program_id(0) * 4, ROWS, tl.num_programs(0) * 4):
        row = base + lane
        tl.store(VISIBLE + row, 0, row < ROWS)
        tl.store(OWNERS + row, REQUESTS + row, row < ROWS)
    for request in range(tl.program_id(0), REQUESTS, tl.num_programs(0)):
        start = tl.minimum(tl.maximum(tl.load(CU + request) - QUERY_START, 0), last)
        stop = tl.minimum(tl.maximum(tl.load(CU + request + 1) - QUERY_START, 0), last)
        final = tl.maximum(tl.load(KV + request), 0) // RATIO
        page_count = tl.minimum(tl.cdiv(final, PAGE_SIZE), COLS)
        for base in range(start, stop, 4):
            row = base + lane
            active = row < stop
            pos = tl.load(POS + row, active, -1)
            slot = tl.load(SLOTS + row, active & (row < SLOT_ROWS), -1)
            bound = tl.minimum(tl.maximum(pos + 1, 0) // RATIO, final)
            visible = tl.where(slot >= MIN_SLOT, bound, 0)
            live = active & (visible > 0)
            tl.store(VISIBLE + row, visible, active)
            tl.store(OWNERS + row, tl.where(live, request, REQUESTS + row), active)
            for tile in range(tl.cdiv(page_count, BLOCK)):
                col = tile * BLOCK + col_lane
                page = tl.load(
                    PAGES
                    + request * PAGE_STRIDE
                    + (col // PAGE_FACTOR) * PAGE_COL_STRIDE,
                    (col < COLS) & (col < page_count),
                    0,
                )
                # One request's page load is shared by four speculative queries.
                page = page * PAGE_FACTOR + col % PAGE_FACTOR
                value = tl.where(
                    live[:, None] & (col < page_count)[None, :], page[None, :], 0
                )
                tl.store(
                    OUT + row[:, None] * COLS + col[None, :],
                    value,
                    active[:, None] & (col < page_count)[None, :],
                )


@triton.jit
def _token_rows(
    KV,
    CU,
    POS,
    SLOTS,
    PAGES,
    VISIBLE,
    OWNERS,
    OUT,
    ROWS: tl.constexpr,
    REQUESTS: tl.constexpr,
    COLS: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    PAGE_COL_STRIDE: tl.constexpr,
    RATIO: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    MIN_SLOT: tl.constexpr,
    SLOT_ROWS: tl.constexpr,
    PAGE_FACTOR: tl.constexpr,
    QUERY_START: tl.constexpr,
    BLOCK: tl.constexpr,
    REQUEST_TILE: tl.constexpr,
):
    lane = tl.arange(0, 4)
    requests = tl.arange(0, REQUEST_TILE)
    ends = tl.load(CU + requests + 1, requests < REQUESTS, 0)
    for base in range(tl.program_id(0) * 4, ROWS, tl.num_programs(0) * 4):
        row = base + lane
        owner = tl.sum(
            (
                (row[:, None] + QUERY_START >= ends[None, :])
                & (requests < REQUESTS)[None, :]
            ).to(tl.int32),
            axis=1,
        )
        active = (row < ROWS) & (owner < REQUESTS)
        final = tl.load(KV + owner, active, 0) // RATIO
        pos = tl.load(POS + row, active, -1)
        slot = tl.load(SLOTS + row, active & (row < SLOT_ROWS), -1)
        visible = tl.where(
            slot >= MIN_SLOT,
            tl.minimum(tl.maximum(pos + 1, 0) // RATIO, tl.maximum(final, 0)),
            0,
        )
        live = active & (visible > 0)
        tl.store(VISIBLE + row, visible, row < ROWS)
        tl.store(OWNERS + row, tl.where(live, owner, REQUESTS + row), row < ROWS)
        page_count = tl.minimum(tl.cdiv(tl.maximum(final, 0), PAGE_SIZE), COLS)
        # Like vLLM, only initialize referenced pages. The reserved model
        # context can be 1M tokens even when a request uses a short prefix.
        used_columns = tl.max(tl.where(live, page_count, 0), axis=0)
        for tile in range(tl.cdiv(used_columns, BLOCK)):
            col = tile * BLOCK + tl.arange(0, BLOCK)
            valid = (
                live[:, None]
                & (col < COLS)[None, :]
                & (col[None, :] < page_count[:, None])
            )
            page = tl.load(
                PAGES
                + owner[:, None] * PAGE_STRIDE
                + (col[None, :] // PAGE_FACTOR) * PAGE_COL_STRIDE,
                valid,
                0,
            )
            tl.store(
                OUT + row[:, None] * COLS + col[None, :],
                tl.where(valid, page * PAGE_FACTOR + col[None, :] % PAGE_FACTOR, 0),
                live[:, None] & (col[None, :] < page_count[:, None]),
            )


def prepare_rows(
    kv_lens,
    cu_q,
    positions,
    slots,
    pages,
    ratio,
    page_size,
    min_slot,
    page_factor=1,
    query_start=0,
):
    rows, requests = positions.numel(), kv_lens.numel()
    visible = torch.empty(rows, dtype=torch.int32, device=positions.device)
    owners = torch.empty_like(visible)
    columns = pages.shape[1] * page_factor
    out = torch.empty((rows, columns), dtype=torch.int32, device=pages.device)
    if rows:
        # Request-major groups win for BS64 short verify windows. A long
        # single-request prefill must expose token parallelism across cores.
        by_request = requests >= 32 and 2 * requests <= rows <= 8 * requests
        kernel = _rows if by_request else _token_rows
        extra = (
            {}
            if by_request
            else {"REQUEST_TILE": triton.next_power_of_2(max(1, requests))}
        )
        grid = min(64, requests if by_request else triton.cdiv(rows, 4))
        kernel[(grid,)](
            kv_lens,
            cu_q,
            positions,
            slots,
            pages,
            visible,
            owners,
            out,
            rows,
            requests,
            columns,
            pages.stride(0),
            pages.stride(1),
            ratio,
            page_size,
            min_slot,
            slots.numel(),
            page_factor,
            query_start,
            min(512, triton.next_power_of_2(columns)),
            num_warps=1,
            **extra,
        )
    return visible, owners, out
