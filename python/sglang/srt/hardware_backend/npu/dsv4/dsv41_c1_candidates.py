# SPDX-License-Identifier: Apache-2.0
"""C1 candidate generation from paged Index-K on Ascend 950."""

import functools
import logging

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.dsv4.decode_diagnostics import (
    decode_fast_path_enabled,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv41_dense_mqa import (
    dense_mqa_ops,
    prepare_dense_plan,
    score_index_pages,
    select_logical_topk,
)

logger = logging.getLogger(__name__)
SUPPORTED_BLOCK_SIZES = (8, 16)


def _torch_block_max(logits, lengths, block_size):
    """Reference reduction with the same row pitch and newest-block rule as TileLang."""
    rows, width = logits.shape
    tail = -width % block_size
    if tail:
        logits = torch.nn.functional.pad(logits, (0, tail), value=-torch.inf)
    maxima = logits.reshape(rows, (width + tail) // block_size, block_size).amax(-1)
    # DeepSelect takes an exclusive end per row. Only the newest live block
    # can include masked logits; it always wins, even at an exact block end.
    counts = (lengths + block_size - 1) // block_size
    cols = torch.arange(maxima.shape[1], device=logits.device, dtype=counts.dtype)
    maxima.clamp_max_(torch.finfo(logits.dtype).max)
    maxima.masked_fill_(cols == counts[:, None] - 1, torch.inf)
    alignment = 1024 // logits.element_size()
    return torch.nn.functional.pad(maxima, (0, -maxima.shape[1] % alignment)), counts


@functools.cache
def candidate_ops():
    try:
        ops = dense_mqa_ops()
        if decode_fast_path_enabled(envs.SGLANG_NPU_DSV41_C1_TILELANG_BLOCK_MAX):
            from sglang.srt.hardware_backend.npu.dsv4.dsv41_candidate_block_max import (
                block_max,
            )
        else:
            block_max = _torch_block_max
    except (ImportError, OSError) as exc:
        logger.warning("C1 paged candidate generation unavailable; retaining QLI: %s", exc)
        return None
    logger.info("C1 candidate source using paged DeepGEMM and DeepSelect")
    return (*ops, block_max)


def c1_candidate_topk(
    ops,
    metadata,
    q,
    scales,
    weights,
    packed_cache,
    page_size,
    final_lens,
    token_topk,
    candidate_topk,
    block_size,
):
    """Return token IDs, sorted C1 blocks and their per-query page rows."""
    score, make_schedule, select, block_max = ops
    rows, heads, _ = q.shape
    if rows == 0:
        return (
            final_lens.new_empty((0, token_topk), dtype=torch.int32),
            (
                final_lens.new_empty((0, 1, candidate_topk), dtype=torch.int32),
                final_lens.new_empty((0, 1), dtype=torch.int32),
            ),
            None,
        )

    plan = prepare_dense_plan(
        make_schedule,
        final_lens,
        metadata.actual_seq_lengths_q_pa,
        metadata.c1_index_page_table,
        rows,
        heads,
        compress_ratio=1,
    )
    logits = score_index_pages(score, q, scales, weights, packed_cache, page_size, plan)
    lengths = plan.rows.lengths.view(-1)
    token_ids = select_logical_topk(select, logits, lengths, token_topk)
    block_logits, block_counts = block_max(logits, lengths, block_size)
    block_ids = select_logical_topk(select, block_logits, block_counts, candidate_topk)
    block_counts.clamp_max_(candidate_topk)
    return token_ids, (block_ids.unsqueeze(1), block_counts.unsqueeze(1)), plan.rows
