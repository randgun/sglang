"""C2 Index-K scoring and its per-forward DeepGEMM schedule."""

import functools
import logging
from typing import NamedTuple

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.dsv4.decode_diagnostics import (
    decode_fast_path_enabled,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv41_dense_mqa import (
    DenseMqaPlan,
    dense_mqa_ops,
    prepare_dense_plan,
    score_index_pages,
    select_logical_topk,
)
from sglang.srt.model_executor.forward_context import get_forward_context

logger = logging.getLogger(__name__)


@functools.cache
def c2_mqa_ops():
    """Resolve the optional device bindings before choosing the cache layout."""
    try:
        ops = dense_mqa_ops()
    except (ImportError, OSError) as exc:
        logger.warning("C2 DeepGEMM indexer unavailable; retaining QLI: %s", exc)
        return None
    logger.info("C2 Decode/Verify indexer using DeepGEMM and DeepSelect")
    return ops


class _C2PlanState(NamedTuple):
    forward: object
    metadata: object
    plan: DenseMqaPlan


def c2_decode_topk(
    forward_batch,
    metadata,
    q: torch.Tensor,
    scales: torch.Tensor,
    weights: torch.Tensor,
    packed_cache: torch.Tensor,
    page_size: int,
    final_lens: torch.Tensor,
    k: int,
) -> torch.Tensor:
    """Score the C2 index pages and return compressed logical token IDs."""
    score, make_schedule, select = c2_mqa_ops()
    rows, heads, _ = q.shape
    if rows == 0:
        return final_lens.new_empty((0, k), dtype=torch.int32)
    scope = get_forward_context()
    state = getattr(forward_batch, "dsv41_c2_mqa_plan", None)
    # Graph warmup and capture share ForwardBatch and metadata, but each runs
    # in a fresh ForwardContext. Allocate the plan inside the captured forward.
    if (
        state is None
        or state.forward is not scope
        or state.metadata is not metadata
        or not decode_fast_path_enabled(envs.SGLANG_NPU_DSV41_C2_REUSE_MQA_PLAN)
    ):
        plan = prepare_dense_plan(
            make_schedule,
            final_lens,
            metadata.actual_seq_lengths_q_pa,
            metadata.c2_index_page_table,
            rows,
            heads,
            compress_ratio=2,
        )
        forward_batch.dsv41_c2_mqa_plan = _C2PlanState(scope, metadata, plan)
    else:
        plan = state.plan
    logits = score_index_pages(score, q, scales, weights, packed_cache, page_size, plan)
    return select_logical_topk(select, logits, plan.rows.lengths.view(-1), k)
