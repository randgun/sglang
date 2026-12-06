"""Policy for opt-in Ascend workspace changes on large Prefill batches."""

from sglang.srt.runtime_context import get_schedule

# Workspace tiling is useful only when a full Prefill chunk is much larger
# than the physical staging buffer. Keep the threshold separate from its size.
PREFILL_WORKSPACE_TILE_ROWS = 4_096
_MIN_PREFILL_ROWS_PER_RANK = 16_384


def uses_large_prefill_workspace() -> bool:
    """Keep 4K and 8K chunk configurations on their existing kernels."""
    rows = get_schedule().chunked_prefill_size
    return rows is not None and rows >= _MIN_PREFILL_ROWS_PER_RANK
