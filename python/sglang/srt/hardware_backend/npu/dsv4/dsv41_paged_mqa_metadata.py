"""Device metadata shared by the C1 and C2 paged indexers."""

import triton
import triton.language as tl


@triton.jit
def query_owner_and_length(row, final_lens, cu_query_lens, num_requests):
    """Resolve a packed query row to its request and causal KV length."""
    request_tile: tl.constexpr = 32
    owner = 0
    for tile in range(tl.cdiv(num_requests, request_tile)):
        ids = tile * request_tile + tl.arange(0, request_tile)
        valid = ids < num_requests
        ends = tl.load(cu_query_lens + ids + 1, valid, 0)
        owner += tl.sum((valid & (row >= ends)).to(tl.int32), 0)
    # Empty requests have repeated boundaries. Graph padding uses the
    # sentinel request ID num_requests, distinct from every live request.
    live = owner < num_requests
    end = tl.load(cu_query_lens + owner + 1, live, 0)
    final = tl.load(final_lens + owner, live, 0).to(tl.int32)
    length = tl.where(live, tl.maximum(final - (end - row - 1), 0), 0)
    return owner, live, length


@triton.jit
def expand_index_page_row(
    pages, row_pages, row, owner, live, page_cols, page_stride, page_col_stride
):
    """Copy the request's physical pages into this query's contiguous row."""
    page_tile: tl.constexpr = 256
    for tile in range(tl.cdiv(page_cols, page_tile)):
        col = tile * page_tile + tl.arange(0, page_tile)
        page = tl.load(
            pages + owner * page_stride + col * page_col_stride,
            live & (col < page_cols),
            0,
        )
        tl.store(row_pages + row * page_cols + col, page, col < page_cols)
