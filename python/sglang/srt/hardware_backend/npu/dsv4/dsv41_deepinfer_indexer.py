"""DeepInfer DeepGEMM MQA logits for the DeepSeek-V4.1 ratio-1/2 index layers.

Gated by ``SGLANG_OPT_USE_DEEPINFER_INDEX_K``. This mirrors DeepInfer's
``index_attn.MQA`` on NPU and consumes the block-wide combined index-K pool
written by ``indexer_prologue_k_dsl(storage_mode=1)``:

* prefill scores token-major K gathered from the combined pool;
* decode scores the paged combined cache ``[pages, page_size, 1, 68]``;
* a candidate source layer publishes ``candidate_topk_blocks`` block ids and its
  consumers rescore only those blocks with the sparse kernels.

The seven DeepGEMM entry points used here are::

    fp8_fp4_mqa_logits                  prefill dense
    fp8_fp4_sparse_mqa_logits           prefill sparse
    fp8_fp4_paged_mqa_logits            decode dense
    fp8_fp4_paged_sparse_mqa_logits     decode sparse
    get_sparse_mqa_logits_metadata      prefill sparse schedule
    get_paged_mqa_logits_metadata       decode dense schedule
    get_paged_sparse_mqa_logits_metadata decode sparse schedule

top-k uses ``deep_select.interface.topk``; the candidate helpers come from
DeepInfer's tilelang ops.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from typing import Optional, Tuple

import torch

# Query rows scored per prefill chunk. DeepInfer sizes this from a memory
# budget; 8192 keeps the logits tile small without a host-side config read.
_PREFILL_CHUNK_ROWS = 8192


@functools.cache
def _dg():
    import deep_gemm

    return deep_gemm


@functools.cache
def _topk():
    from deep_select.interface import topk

    return topk


@functools.cache
def _candidate_ops():
    from deepinfer.model_executor.layers.tilelang_ops.candidate_blocks import (
        candidate_block_max,
        get_candidate_compact_lens,
        restore_candidate_indices_inplace,
    )

    return (
        candidate_block_max,
        get_candidate_compact_lens,
        restore_candidate_indices_inplace,
    )


@functools.cache
def _convert_kv_index():
    from deepinfer.model_executor.layers.tilelang_ops.flash_mla_utils import (
        convert_kv_index,
    )

    return convert_kv_index


def _q_pair(indexer, q_packed: torch.Tensor, descale_q: torch.Tensor, rows: int):
    """``(q_fp4 int8 [T, H, 64], q_sf int16 [T, H, 2])`` from the sglang Q side.

    ``_dsv41_index_q`` returns packed uint8 ``[T, H, 64]`` and E8M0 scales
    viewed as uint8 ``[T, H, 2, 2]``; both are pure byte views of the DeepInfer
    int8/int16 tensors.
    """
    packed_dim = indexer.index_head_dim // 2
    q_fp4 = q_packed.view(torch.int8).view(rows, indexer.n_heads, packed_dim)
    q_sf = descale_q.reshape(rows, indexer.n_heads, 4).view(torch.int16)
    return q_fp4, q_sf


def _prefill_kv(pool, layer_id: int, k_slots: torch.Tensor):
    """Token-major ``(k_fp4 int8 [N, 64], k_sf int16 [N, 2])`` at ``k_slots``.

    ``k_slots`` are flattened combined-pool slots (``page * page_size + offset``).
    A combined page is ``[page_size * 64 data][page_size * 4 scale]``, i.e. the
    sections are page-wide, not interleaved per token. Read each section through
    its own split view; reshaping the page to ``[tokens, 68]`` would mix token 0's
    first scale bytes into token 1's payload and produce NaN logits.
    """
    # Flatten the strided per-page views into contiguous [slots, 64] / [slots, 4]
    # rows, then index_select. On Ascend a 3D advanced index
    # ``buf[page, offset, 0]`` runs the generic index kernel and costs ~0.5 ms
    # per layer for a 128k prefill, while the contiguous copy is ~15 us and the
    # select ~13 us.
    k_data = pool.get_index_k(layer_id).reshape(-1, 64)
    k_scale = pool.get_index_scale(layer_id).reshape(-1, 4)
    # k_slots is already int64 from _prefill_plan.
    k_fp4 = torch.index_select(k_data, 0, k_slots).view(torch.int8)
    k_sf = torch.index_select(k_scale, 0, k_slots).view(torch.int16)
    return k_fp4, k_sf


def _prefill_plan(
    backend, layer, forward_batch, q_rows: int
) -> Tuple[torch.Tensor, torch.Tensor, list, torch.Tensor, torch.Tensor]:
    """``(k_slots, request_starts, lens_per_request, compress_lens, ke)``.

    ``k_slots`` is the flattened combined-pool slot of every flattened-K column,
    request by request; ``request_starts`` is the first column of each query
    row's request; ``compress_lens`` is the compressed positions that row sees;
    ``ke`` is ``request_starts + compress_lens``, precomputed so each layer does
    not launch its own add.
    """
    ratio = layer.compress_ratio
    fm = backend.forward_metadata
    # The plan depends only on the batch and ratio, not the layer: compute it
    # once per forward so later index layers of the same ratio reuse it instead
    # of re-issuing the same small gather/arange/repeat kernels.
    plans = getattr(forward_batch, "_dsv41_deepinfer_prefill_plans", None)
    if plans is None:
        plans = {}
        forward_batch._dsv41_deepinfer_prefill_plans = plans
    if ratio in plans:
        return plans[ratio]

    seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
    if seq_lens_cpu is None:
        seq_lens_cpu = forward_batch.seq_lens
    if isinstance(seq_lens_cpu, torch.Tensor):
        seq_lens_cpu = seq_lens_cpu.tolist()
    lens_per_request = [int(s) // ratio for s in seq_lens_cpu]
    columns = sum(lens_per_request)
    device = forward_batch.positions.device
    if columns == 0 or q_rows == 0:
        plan = (
            torch.empty(0, dtype=torch.int64, device=device),
            torch.zeros(q_rows, dtype=torch.int32, device=device),
            lens_per_request,
            torch.zeros(q_rows, dtype=torch.int32, device=device),
            torch.zeros(q_rows, dtype=torch.int32, device=device),
        )
        plans[ratio] = plan
        return plan

    # Build the per-request lengths and exclusive prefix sums on the device. A
    # ``torch.tensor(python_list, device=npu)`` here is a pageable H2D copy that
    # synchronizes the stream, stalling the pipeline for ~90 ms per prefill step.
    seq_lens_dev = forward_batch.seq_lens
    if isinstance(seq_lens_dev, torch.Tensor):
        seq_lens_dev = seq_lens_dev.to(device=device, dtype=torch.int64)
    else:
        seq_lens_dev = torch.tensor(seq_lens_dev, dtype=torch.int64, device=device)
    lens_dev = seq_lens_dev // ratio
    starts_dev = torch.cumsum(lens_dev, 0) - lens_dev

    # rows per request: query counts from cu_seqlens_q.
    cu = fm.actual_seq_lengths_q_pa
    rows_per_request = cu[1 : 1 + len(lens_per_request)] - cu[: len(lens_per_request)]
    request_starts = torch.repeat_interleave(
        starts_dev.to(torch.int32), rows_per_request.to(torch.int64), output_size=q_rows
    )

    # flattened-K column -> combined-pool slot (sglang convention: the compressed
    # pool slot is the full KV slot divided by the ratio).
    req_to_token = backend.req_to_token
    req_pool = forward_batch.req_pool_indices.to(torch.int64)
    request = torch.repeat_interleave(
        torch.arange(len(lens_per_request), device=device),
        lens_dev,
        output_size=columns,
    )
    position = torch.arange(columns, device=device) - starts_dev[request]
    pool_rows = req_pool[request]
    k_slots = req_to_token[pool_rows, position * ratio].to(torch.int64) // ratio

    compress_lens = ((forward_batch.positions + 1) // ratio).to(torch.int32)
    ke = request_starts + compress_lens
    plan = (k_slots, request_starts, lens_per_request, compress_lens, ke)
    plans[ratio] = plan
    return plan


@dataclass
class _DecodeMQAPlan:
    klen: torch.Tensor
    block_table: torch.Tensor
    query_indices: torch.Tensor
    max_context: int
    dense_schedule: torch.Tensor | None = None
    sparse_schedules: dict[tuple[int, int, torch.Tensor], torch.Tensor] = field(
        default_factory=dict
    )


def _decode_plan(backend, layer, forward_batch, rows: int) -> _DecodeMQAPlan:
    """Reuse the row-expanded page table and bounds for one ratio in a forward."""
    from sglang.kernels.ops.attention.dsv4.paged_mqa_ascend import (
        prepare_ascend_paged_mqa_rows,
    )

    ratio = layer.compress_ratio
    fm = backend.forward_metadata
    # Keep the workspaces on the live batch so graph buckets do not retain a
    # Python reference to the gathered K after their forward has been captured.
    state = getattr(forward_batch, "dsv41_deepinfer_mqa_state", None)
    if state is None or state[0] is not fm:
        state = forward_batch.dsv41_deepinfer_mqa_state = (fm, {})
    plans = state[1]
    key = (ratio, rows)
    if key in plans:
        return plans[key]

    kv_lens = backend._dsv41_qli_kv_lens(forward_batch, dtype=torch.int32)
    block_table = getattr(fm, f"c{ratio}_index_page_table")
    if block_table is None:
        raise RuntimeError(
            f"DeepSeek-V4.1 DeepInfer decode for layer {layer.layer_id} is "
            f"missing the c{ratio} index page table."
        )
    klen, query_indices, block_table = prepare_ascend_paged_mqa_rows(
        kv_lens, fm.actual_seq_lengths_q_pa, block_table, rows, ratio
    )
    context_len = int(getattr(backend, "_dsv4_context_len", 0) or 0)
    max_context = (
        context_len // ratio
        if context_len
        else (int(klen.max().item()) if klen.numel() else 0)
    )
    plan = _DecodeMQAPlan(klen, block_table, query_indices, max_context)
    plans[key] = plan
    return plan


def _sparse_decode_schedule(
    plan: _DecodeMQAPlan,
    k_owner: int,
    page_size: int,
    block_ids: torch.Tensor,
    block_size: int,
    q_dtype: torch.dtype,
) -> torch.Tensor:
    # DeepGEMM FIRST gathers compact K; REUSE reads that snapshot. A different
    # owner or a new candidate tensor needs its own FIRST even in this forward.
    key = (k_owner, block_size, block_ids)
    schedule = plan.sparse_schedules.get(key)
    if schedule is None:
        schedule = _dg().get_paged_sparse_mqa_logits_metadata(
            plan.klen,
            plan.block_table,
            plan.query_indices,
            page_size,
            block_ids,
            q_dtype,
            block_size,
        )
        plan.sparse_schedules[key] = schedule
    return schedule


def _candidate_cfg(indexer):
    """``(topk_blocks, block_size)`` when this layer publishes candidates."""
    if not getattr(indexer, "is_candidate_source", False):
        return None
    topk_blocks = int(getattr(indexer, "candidate_topk_blocks", 0) or 0)
    block_size = int(getattr(indexer, "candidate_block_size", 0) or 0)
    if topk_blocks <= 0 or block_size <= 0:
        return None
    return topk_blocks, block_size


def _publish_candidates(
    p_sum: torch.Tensor,
    klen: torch.Tensor,
    block_size: int,
    topk_blocks: int,
    out: torch.Tensor,
) -> None:
    candidate_block_max, _, _ = _candidate_ops()
    block_scores, valid_blocks = candidate_block_max(p_sum, klen, block_size)
    _topk()(
        block_scores,
        topk_blocks,
        sorted=False,
        end=valid_blocks,
        indices_type=torch.int32,
        sorted_index=True,
        output_idx=out,
        idx_oob_fill_value=-1,
        return_value=False,
    )


def _consumer_blocks(backend, layer, rows: int):
    blocks = getattr(backend.forward_metadata, "dsv41_candidate_blocks", None)
    if blocks is None:
        raise RuntimeError(
            f"DeepSeek-V4.1 DeepInfer consumer for layer {layer.layer_id} has no "
            "published candidate blocks; the source layer must run first."
        )
    block_ids, block_lens = blocks
    if block_ids.shape[0] != rows:
        raise RuntimeError(
            "DeepSeek-V4.1 DeepInfer candidate blocks are stale: "
            f"{block_ids.shape[0]} rows published, {rows} needed."
        )
    return block_ids, block_lens


def prefill_topk(
    backend,
    layer,
    x,
    q_lora,
    pos,
    forward_batch,
    *,
    candidate: bool = False,
    use_candidates: bool = False,
    index_q_b=None,
) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    """Prefill index top-k: dense, candidate source, or sparse consumer."""
    indexer = layer.indexer
    ratio = layer.compress_ratio
    fm = backend.forward_metadata
    pool = backend.token_to_kv_pool
    rows = int((index_q_b if index_q_b is not None else q_lora).shape[0])
    topk = int(backend._dsv4_index_topk)

    q_packed, descale_q, weights = backend._dsv41_index_q(
        layer, x, q_lora, pos, index_q_b=index_q_b, forward_batch=forward_batch
    )
    q_fp4, q_sf = _q_pair(indexer, q_packed, descale_q, rows)
    # head_weights is native bf16, which is what the Ascend MQA logits kernels
    # assert; the cannbot callers cast to fp32 themselves. 32 bf16 heads = 64 B
    # rows, so no extra alignment is needed.

    cfg = _candidate_cfg(indexer)
    if use_candidates:
        block_ids, block_lens = _consumer_blocks(backend, layer, rows)
        block_size = int(indexer.candidate_block_size)
    else:
        block_ids = block_lens = None
        block_size = cfg[1] if cfg is not None else 0

    k_slots, request_starts, lens_per_request, compress_lens, ke = _prefill_plan(
        backend, layer, forward_batch, rows
    )
    if k_slots.numel() == 0:
        empty = torch.full((rows, topk), -1, dtype=torch.int32, device=q_fp4.device)
        return empty, None

    k_fp4, k_sf = _prefill_kv(pool, layer.layer_id, k_slots)
    kv = (k_fp4, k_sf)
    dg = _dg()
    topk_fn = _topk()
    _, get_candidate_compact_lens, restore = _candidate_ops()

    published = None
    if cfg is not None:
        topk_blocks = cfg[0]
        # topk writes every column (oob positions get -1), so no pre-fill needed.
        out_blocks = torch.empty(
            (rows, topk_blocks), dtype=torch.int32, device=q_fp4.device
        )
        published = (out_blocks, None)

    # Prefill is eager, so size the logits width from the batch's actual longest
    # request instead of the model context: the kernel allocates [rows, width]
    # and a context-sized width would be gigabytes. Align to 64 like the GPU
    # flat-logits path.
    max_k = max(lens_per_request, default=0)
    max_k = (max_k + 63) // 64 * 64
    # topk writes every column (oob positions get -1), so no pre-fill needed.
    out = torch.empty((rows, topk), dtype=torch.int32, device=q_fp4.device)
    for start in range(0, rows, _PREFILL_CHUNK_ROWS):
        chunk = slice(start, min(start + _PREFILL_CHUNK_ROWS, rows))
        q_chunk = (q_fp4[chunk], q_sf[chunk])
        lens_chunk = compress_lens[chunk]
        if block_ids is None:
            p_sum = dg.fp8_fp4_mqa_logits(
                q_chunk,
                kv,
                weights[chunk],
                request_starts[chunk],
                ke[chunk],
                max_seqlen_k=max_k,
            )
            topk_end = lens_chunk
        else:
            # The sparse schedule depends on the batch's candidate blocks and
            # bounds, not on the layer: consumer layers of the same ratio and
            # chunk reuse it instead of re-running the metadata kernel.
            meta_cache = getattr(forward_batch, "_dsv41_deepinfer_sparse_meta", None)
            if meta_cache is None:
                meta_cache = {}
                forward_batch._dsv41_deepinfer_sparse_meta = meta_cache
            meta_key = (
                layer.compress_ratio,
                chunk.start,
                chunk.stop,
                block_size,
                int(block_ids.shape[1]),
                q_fp4.dtype,
            )
            schedule = meta_cache.get(meta_key)
            if schedule is None:
                ks = request_starts[chunk]
                ke_chunk = ke[chunk]
                base = torch.div(ks, block_size, rounding_mode="floor")
                absolute = block_ids[chunk] + base.unsqueeze(1)
                schedule = dg.get_sparse_mqa_logits_metadata(
                    ks,
                    ke_chunk,
                    k_fp4.shape[0],
                    absolute,
                    q_fp4.dtype,
                    block_size,
                )
                meta_cache[meta_key] = schedule
            p_sum = dg.fp8_fp4_sparse_mqa_logits(
                q_chunk,
                kv,
                weights[chunk],
                schedule,
                block_ids.shape[1],
                block_size,
            )
            topk_end = block_lens[chunk]
        if cfg is not None:
            _publish_candidates(
                p_sum,
                lens_chunk,
                block_size,
                cfg[0],
                published[0][chunk],
            )
        topk_fn(
            p_sum,
            topk,
            sorted=False,
            end=topk_end,
            indices_type=torch.int32,
            sorted_index=True,
            output_idx=out[chunk],
            output_idx_offset=(request_starts[chunk] if block_ids is None else None),
            idx_oob_fill_value=-1,
            return_value=False,
        )
        if block_ids is not None:
            restore(out[chunk], block_ids[chunk], block_size, request_starts[chunk])

    if published is not None:
        published = (
            published[0],
            get_candidate_compact_lens(published[0], compress_lens, block_size),
        )
    return out, published


def decode_topk(
    backend,
    layer,
    x,
    q_lora,
    pos,
    forward_batch,
    *,
    candidate: bool = False,
    use_candidates: bool = False,
    index_q_b=None,
) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    """Decode index top-k: dense, candidate source, or sparse consumer.

    Returns the physical pool slots and, for a source layer, the published
    ``(block_ids, compact_lens)``.
    """
    from sglang.kernels.ops.attention.dsv4.paged_mqa_ascend import (
        ascend_sorted_candidate_lengths,
        map_ascend_sparse_mqa_indices_,
    )

    indexer = layer.indexer
    pool = backend.token_to_kv_pool
    rows = int((index_q_b if index_q_b is not None else q_lora).shape[0])
    topk = int(backend._dsv4_index_topk)

    q_packed, descale_q, weights = backend._dsv41_index_q(
        layer, x, q_lora, pos, index_q_b=index_q_b, forward_batch=forward_batch
    )
    q_fp4, q_sf = _q_pair(indexer, q_packed, descale_q, rows)
    # head_weights is native bf16, as the Ascend MQA logits kernels require.

    plan = _decode_plan(backend, layer, forward_batch, rows)
    klen_rows = plan.klen
    klen_col = klen_rows.unsqueeze(1)
    kv_cache = pool.get_index_k_combined(layer.layer_id)
    compressed_block_size = int(kv_cache.shape[1])

    if use_candidates:
        block_ids, block_lens = _consumer_blocks(backend, layer, rows)
        block_size = int(indexer.candidate_block_size)
        topk_lens = block_lens
    else:
        block_ids = block_lens = None
        block_size = 0
        topk_lens = klen_rows

    dg = _dg()
    topk_fn = _topk()

    cfg = _candidate_cfg(indexer)
    out_blocks = None
    if cfg is not None:
        out_blocks = torch.empty((rows, cfg[0]), dtype=torch.int32, device=q_fp4.device)

    q_paged = (q_fp4.unsqueeze(1), q_sf.unsqueeze(1))
    if block_ids is None:
        if plan.dense_schedule is None:
            plan.dense_schedule = dg.get_paged_mqa_logits_metadata(
                klen_col, int(backend._dsv4_index_n_heads), plan.query_indices
            )
        p_sum = dg.fp8_fp4_paged_mqa_logits(
            q_paged,
            kv_cache,
            weights,
            klen_col,
            plan.block_table,
            plan.dense_schedule,
            plan.max_context,
            indices=plan.query_indices,
            use_ascend_kv_layout=False,
        )
    else:
        k_owner = pool.layer_mapping[layer.layer_id].compress_layer_id
        schedule = _sparse_decode_schedule(
            plan, k_owner, compressed_block_size, block_ids, block_size, q_fp4.dtype
        )
        p_sum = dg.fp8_fp4_paged_sparse_mqa_logits(
            q_paged,
            kv_cache,
            weights,
            schedule,
            block_ids.shape[1],
            block_size,
        )

    if out_blocks is not None:
        _publish_candidates(p_sum, klen_rows, cfg[1], cfg[0], out_blocks)

    topk_index = topk_fn(
        p_sum,
        topk,
        sorted=False,
        end=topk_lens,
        indices_type=torch.int32,
        sorted_index=True,
        idx_oob_fill_value=-1,
        return_value=False,
    )[1]
    if block_ids is not None:
        map_ascend_sparse_mqa_indices_(
            topk_index,
            block_ids,
            topk_lens,
            plan.block_table,
            block_size,
            compressed_block_size,
        )
    else:
        _convert_kv_index()(
            topk_index.unsqueeze(1),
            compressed_block_size,
            topk_lens.unsqueeze(1),
            plan.block_table,
        )
    published = None
    if out_blocks is not None:
        published = (
            out_blocks,
            ascend_sorted_candidate_lengths(out_blocks, klen_rows, cfg[1]),
        )
    return topk_index, published
