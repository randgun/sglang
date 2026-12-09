"""Worker-local switches for isolating Ascend V4.1 Decode kernel paths."""

import logging
from functools import cache

from sglang.srt.environ import EnvBool

logger = logging.getLogger(__name__)


@cache
def decode_fast_path_enabled(option: EnvBool) -> bool:
    """Resolve on first eligible use, before the graph is replayed."""
    enabled = option.get()
    if not enabled:
        logger.warning("Decode fallback selected: %s=0", option.name)
    return enabled
