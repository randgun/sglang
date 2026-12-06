"""Policy for opt-in Ascend workspace changes on large Prefill batches."""

from sglang.srt.runtime_context import get_schedule

# Each staging buffer holds this many rows. The configured chunk can be larger.
PREFILL_WORKSPACE_TILE_ROWS = 4_096
_MIN_TILED_PREFILL_CHUNK_ROWS = 16_384


def is_large_prefill_chunk() -> bool:
    """Check the configured prefill token budget per attention-DP rank."""
    chunk_rows = get_schedule().chunked_prefill_size
    return chunk_rows is not None and chunk_rows >= _MIN_TILED_PREFILL_CHUNK_ROWS
