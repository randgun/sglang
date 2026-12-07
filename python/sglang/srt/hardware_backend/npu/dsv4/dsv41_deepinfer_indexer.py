"""Runtime orchestration for DSV4.1 Ascend MQA index layers."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from sglang.kernels.ops.attention.dsv4.ascend_deepinfer import load_deep_gemm
from sglang.kernels.ops.attention.dsv4.ascend_mqa import (
    candidate_lengths,
    load_topk,
    mqa_topk,
    prepare_dense_mqa_schedule,
    prepare_mqa_rows,
    prepare_sparse_mqa_schedule,
)

# Bound eager-prefill logits to 128 MiB; decode/verify keeps its graph shape.
_PREFILL_LOGITS_BYTES = 128 * 1024 * 1024
_MAX_QUERY_CHUNK = 8192
_PREFILL_PLAN_BYTES = 16 * 1024 * 1024
_PREFILL_SNAPSHOT_BYTES = 128 * 1024 * 1024


@dataclass
class _RowPlan:
    visible: torch.Tensor
    owners: torch.Tensor
    pages: torch.Tensor
    dense_schedules: dict = field(default_factory=dict)
    sparse_lengths: dict = field(default_factory=dict)
    sparse_schedules: dict = field(default_factory=dict)


def _source_identity(cache, pages, lengths):
    return (
        cache.data_ptr(),
        cache.shape,
        cache.stride(),
        pages.data_ptr(),
        lengths.data_ptr(),
    )


def validate_deepinfer_indexer():
    """Resolve the external ABI before loading a model or capturing graphs."""
    dg = load_deep_gemm()
    for name in (
        "get_paged_mqa_logits_metadata",
        "fp8_fp4_paged_mqa_logits",
        "get_paged_sparse_mqa_logits_metadata",
        "fp8_fp4_paged_sparse_mqa_logits",
    ):
        if not callable(getattr(dg, name, None)):
            raise RuntimeError(
                f"DeepGEMM-Ascend v0.1.6 or newer is required: missing {name}"
            )
    load_topk()


def index_topk(backend, layer, x, q_lora, pos, forward_batch, *, index_q_b=None):
    """Produce logical C1/C2 top-k and candidate blocks in packed query order."""
    indexer, ratio = layer.indexer, layer.compress_ratio
    pool, fm = backend.token_to_kv_pool, backend.forward_metadata
    q, q_scale, weights, weight_scale = backend._dsv41_index_q(
        layer,
        x,
        q_lora,
        pos,
        index_q_b=index_q_b,
        forward_batch=forward_batch,
        return_weight_scale=True,
    )
    rows = q.shape[0]
    if pos.numel() != rows:
        raise ValueError(
            "DeepInfer index Q and positions must have the same token count"
        )
    if rows == 0:
        empty = torch.empty(
            (0, backend._dsv4_index_topk), dtype=torch.int32, device=q.device
        )
        blocks = None
        if indexer.is_candidate_source:
            blocks = (
                empty.new_empty((0, indexer.candidate_topk_blocks)),
                empty.new_empty((0,)),
            )
            fm.dsv41_deepinfer_candidate_source = None
        return empty, blocks
    native_page_size = pool.get_index_k_page_size(ratio)
    # BS8's vLLM baseline reads C1/C2's native [page DATA | page SF]
    # storage directly. No blocked companion or per-layer cache copy.
    cache = pool.get_index_k_combined(layer.layer_id)
    page_size = cache.shape[1]
    pages = getattr(fm, f"c{ratio}_index_page_table")
    # Use live device final lengths. CPU mirrors are not replay inputs to an
    # already captured graph and would freeze a verify window at capture time.
    kv_lens = fm.actual_seq_lengths_kv
    slots = forward_batch.out_cache_loc[:rows]
    state = getattr(fm, "dsv41_deepinfer_plans", None)
    candidates = None
    if indexer.uses_candidates:
        published = getattr(fm, "dsv41_candidate_blocks", None)
        if published is None or published[0].shape[0] != rows:
            raise RuntimeError(
                "DeepInfer candidate source must run before its consumers in this forward"
            )
        candidates = published[0]
        published_source = getattr(fm, "dsv41_deepinfer_candidate_source", None)
        if (
            published_source is None
            or published_source[0] is not candidates
            or published_source[1] != _source_identity(cache, pages, kv_lens)
        ):
            raise RuntimeError(
                "C1 candidate producer and consumers must share the same index K source "
                "and page table within a forward"
            )
    max_context = pages.shape[1] * native_page_size
    prefill = (
        forward_batch.forward_mode.is_extend()
        and not forward_batch.forward_mode.is_target_verify()
    )
    if prefill:
        # The perf branch deliberately disables V4.1 CPU sequence mirrors.
        # Page-table capacity bounds logits without synchronizing device lengths.
        cpu_lengths = getattr(forward_batch, "seq_lens_cpu", None)
        if cpu_lengths is not None and (
            not isinstance(cpu_lengths, torch.Tensor)
            or cpu_lengths.device.type == "cpu"
        ):
            max_context = max(1, max((int(v) // ratio for v in cpu_lengths), default=0))
        # Reuse small prefill plans, but do not retain every expanded page row
        # of a 128K prompt across layers. Such prompts stream one chunk at a time.
        plan_bytes = rows * (8 + 4 * pages.shape[1] * native_page_size // page_size)
        if plan_bytes > _PREFILL_PLAN_BYTES:
            state = None
        if candidates is not None:
            # FIRST embeds gathered DATA/SF in metadata. Long prefill must
            # not retain a candidate-sized K snapshot for every query row.
            snapshot_bytes = (
                rows * candidates.shape[1] * indexer.candidate_block_size * 68
            )
            if snapshot_bytes > _PREFILL_SNAPSHOT_BYTES:
                state = None
    width = max(backend._dsv4_index_topk, (max_context + 63) // 64 * 64)
    chunk_rows = (
        min(_MAX_QUERY_CHUNK, max(1, _PREFILL_LOGITS_BYTES // (2 * width)))
        if prefill
        else _MAX_QUERY_CHUNK
    )
    outputs, published_ids, published_lens = [], [], []
    plans_used = []
    for start in range(0, rows, chunk_rows):
        sl = slice(start, min(rows, start + chunk_rows))
        # Build only this chunk's row table. A 128K prefill otherwise expands
        # the full model-context page table for every query before chunking.
        key = (ratio, native_page_size, page_size, rows, start, sl.stop)
        plan = None if state is None else state.get(key)
        if plan is None:
            plan = _RowPlan(
                *prepare_mqa_rows(
                    kv_lens,
                    fm.actual_seq_lengths_q_pa,
                    pos[sl],
                    slots[sl],
                    pages,
                    ratio=ratio,
                    page_size=page_size,
                    min_slot=backend.page_size,
                    native_page_size=native_page_size,
                    query_start=start,
                )
            )
            if state is not None:
                state[key] = plan
        if state is not None:
            plans_used.append(plan)
        dense_schedule = sparse_schedule = compact_lengths = None
        if state is not None:
            if candidates is None:
                heads = q.shape[1]
                if heads not in plan.dense_schedules:
                    plan.dense_schedules[heads] = prepare_dense_mqa_schedule(
                        plan.visible, plan.owners, heads
                    )
                dense_schedule = plan.dense_schedules[heads]
            else:
                candidate_key = (candidates, indexer.candidate_block_size)
                if candidate_key not in plan.sparse_lengths:
                    plan.sparse_lengths[candidate_key] = candidate_lengths(
                        candidates[sl], plan.visible, indexer.candidate_block_size
                    )
                compact_lengths = plan.sparse_lengths[candidate_key]
                # Match vLLM's per-forward source check. DeepGEMM REUSE reads
                # the FIRST snapshot, so a different K plane must never inherit it.
                source = _source_identity(cache, pages, kv_lens)
                saved = plan.sparse_schedules.get(candidate_key)
                if saved is not None and saved[0] != source:
                    raise RuntimeError(
                        "C1 candidate producer and consumers must share the same index K source "
                        "and page table within a forward"
                    )
                if saved is None or saved[1] is None:
                    sparse_schedule = prepare_sparse_mqa_schedule(
                        plan.visible,
                        plan.owners,
                        plan.pages,
                        page_size,
                        candidates[sl],
                        indexer.candidate_block_size,
                    )
                    plan.sparse_schedules[candidate_key] = (source, sparse_schedule)
                else:
                    sparse_schedule = saved[1]
        result, published = mqa_topk(
            q[sl],
            q_scale[sl],
            weights[sl],
            cache,
            plan.visible,
            plan.owners,
            plan.pages,
            max_context=max_context,
            topk=backend._dsv4_index_topk,
            candidates=None if candidates is None else candidates[sl],
            candidate_block_size=indexer.candidate_block_size,
            candidate_topk=indexer.candidate_topk_blocks
            if indexer.is_candidate_source
            else 0,
            weight_scale=weight_scale,
            dense_schedule=dense_schedule,
            sparse_schedule=sparse_schedule,
            compact_lengths=compact_lengths,
        )
        outputs.append(result)
        if published is not None:
            published_ids.append(published[0])
            published_lens.append(published[1])
    topk = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
    blocks = None
    if published_ids:
        blocks = (
            (published_ids[0], published_lens[0])
            if len(published_ids) == 1
            else (torch.cat(published_ids), torch.cat(published_lens))
        )
        fm.dsv41_deepinfer_candidate_source = (
            blocks[0],
            _source_identity(cache, pages, kv_lens),
        )
        if state is not None:
            for plan, lengths in zip(plans_used, published_lens):
                candidate_key = (blocks[0], indexer.candidate_block_size)
                plan.sparse_lengths[candidate_key] = lengths
                plan.sparse_schedules[candidate_key] = (
                    _source_identity(cache, pages, kv_lens),
                    None,
                )
    return topk, blocks
