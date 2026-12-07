# SPDX-License-Identifier: Apache-2.0
"""Shared gate for the DSV4.1 NPU metadata fusion kernels.

Both fused-metadata changes on this backend need the same decision: may the
Triton builder run for this call, or must the elementwise chain serve it? Keeping
the answer in one place means the two builders cannot drift into different
fallback reasons, different log dedup keys, or different capture rules.

The only real restriction is graph capture. A first launch compiles the kernel,
and that host-side work cannot run inside a capture, so capture takes the chain.
Capture happens once per bucket during warmup, so the chain there costs nothing
in steady state.

Strided buffers and integer dtypes are not restrictions: the kernels take their
input strides as runtime arguments, and their wrappers assert the output
contract. Do not reintroduce a fallback for either -- a silent one hides a
permanent slow path, while a violated contract must raise.
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)

# One warning per reason: a silent fallback hides a permanent slow path, but a
# per-step one floods the log.
_SKIP_LOGGED: set[str] = set()


def warn_skip(reason: str) -> None:
    """Log a fallback once per reason."""
    if reason in _SKIP_LOGGED:
        return
    _SKIP_LOGGED.add(reason)
    logger.warning(
        "DSV4.1 fused metadata kernel skipped (%s); using the elementwise chain",
        reason,
    )


def fused_ready() -> bool:
    """Whether a fused metadata builder may run for this call."""
    if torch.npu.is_current_stream_capturing():
        warn_skip("graph capture")
        return False
    return True
