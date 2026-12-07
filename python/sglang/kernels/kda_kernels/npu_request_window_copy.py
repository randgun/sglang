"""Single-launch row gather/scatter for Ascend request-window storage."""

import triton
import triton.language as tl


@triton.jit
def _copy_rows(
    source,
    destination,
    source_rows,
    destination_rows,
    tags,
    positions,
    ROW_COUNT: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    SOURCE_STRIDE: tl.constexpr,
    DESTINATION_STRIDE: tl.constexpr,
    SOURCE_MAP_STRIDE: tl.constexpr,
    DESTINATION_MAP_STRIDE: tl.constexpr,
    WRITE_TAGS: tl.constexpr,
    TAG_STRIDE: tl.constexpr,
    POSITION_STRIDE: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    live = row < ROW_COUNT
    src = tl.load(source_rows + row * SOURCE_MAP_STRIDE, live, other=0).to(tl.int64)
    dst = tl.load(destination_rows + row * DESTINATION_MAP_STRIDE, live, other=0).to(
        tl.int64
    )
    col = tl.arange(0, COLS)
    mask = live[:, None] & (col[None, :] < ROW_BYTES)
    value = tl.load(source + src[:, None] * SOURCE_STRIDE + col[None, :], mask, other=0)
    tl.store(
        destination + dst[:, None] * DESTINATION_STRIDE + col[None, :], value, mask
    )
    if WRITE_TAGS:
        position = tl.load(positions + row * POSITION_STRIDE, live, other=-1)
        tl.store(tags + dst * TAG_STRIDE, position, live)


def copy_rows(source, destination, source_rows, destination_rows, tags, positions):
    # Decode/verify commits need enough programs for their small row count;
    # history gathers amortize launch scheduling across four rows per program.
    rows = 1 if source_rows.numel() <= 64 else 4
    _copy_rows[(triton.cdiv(source_rows.numel(), rows),)](
        source,
        destination,
        source_rows,
        destination_rows,
        source_rows if tags is None else tags,
        source_rows if positions is None else positions,
        ROW_COUNT=source_rows.numel(),
        ROW_BYTES=source.shape[1],
        SOURCE_STRIDE=source.stride(0),
        DESTINATION_STRIDE=destination.stride(0),
        SOURCE_MAP_STRIDE=source_rows.stride(0),
        DESTINATION_MAP_STRIDE=destination_rows.stride(0),
        WRITE_TAGS=tags is not None,
        TAG_STRIDE=0 if tags is None else tags.stride(0),
        POSITION_STRIDE=0 if positions is None else positions.stride(0),
        ROWS=rows,
        COLS=triton.next_power_of_2(source.shape[1]),
        num_warps=4,
    )
