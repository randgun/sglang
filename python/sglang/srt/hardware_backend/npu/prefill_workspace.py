"""Policy for opt-in Ascend workspace changes on large Prefill batches."""

from sglang.srt.runtime_context import get_schedule

# Rows held by one physical buffer, independent of the logical chunk budget.
PREFILL_WORKSPACE_TILE_ROWS = 4_096
# Use the bounded workspaces from 16K onward. Smaller chunks keep their
# existing kernels and avoid the extra launches or tile barriers.
_MIN_TILED_PREFILL_CHUNK_ROWS = 16_384


def is_large_prefill_chunk() -> bool:
    """Check the configured prefill token budget per attention-DP rank."""
    chunk_rows = get_schedule().chunked_prefill_size
    return chunk_rows is not None and chunk_rows >= _MIN_TILED_PREFILL_CHUNK_ROWS
