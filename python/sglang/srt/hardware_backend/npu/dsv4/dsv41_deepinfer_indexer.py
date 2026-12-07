"""DeepInfer DeepGEMM MQA logits + TileLang load_paged_kv_cache for DSV4.1 index layers.

Gated by ``SGLANG_OPT_USE_DEEPINFER_INDEX_K``. Consumes the block-wide combined
index-K pool ``[pages, page_size, 1, 68]``:

* prefill loads compact token-major ``(k_fp4, k_sf)`` in one
  ``load_paged_kv_cache`` kernel per KV-source layer and reuses it across
  consumer index layers sharing the same ``compress_layer_id``;
* decode/verify scores the paged combined cache directly;
* a candidate source layer publishes ``candidate_topk_blocks`` block ids via
  ``candidate_block_max`` + ``deep_select.topk``, and consumer layers rescore
  only those blocks with the sparse MQA logits kernels.

Both ``prefill_topk`` and ``decode_topk`` return sequence-local logical
compressed indices ``[0, klen)`` (with ``-1`` at invalid/OOB columns), matching
MQSMLA and QLI/QSLI's contract so downstream attention paths need no changes.
"""

from __future__ import annotations

import functools
import logging
import time
from typing import Optional, Tuple

import torch

from .dsv41_flashmla_kv import align_mqa_weights

logger = logging.getLogger(__name__)

# Query rows scored per prefill chunk (multiple of 8 for candidate_block_max 32B alignment).
_PREFILL_CHUNK_ROWS = 8192
_ZERO_I32_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_zero_i32(device: torch.device, n: int) -> torch.Tensor:
    """Return a cached zero-filled int32 buffer of length >= ``n`` on ``device``."""
    buf = _ZERO_I32_CACHE.get(device)
    if buf is None or int(buf.numel()) < n:
        cap = max(n, 4096)
        buf = torch.zeros((cap,), dtype=torch.int32, device=device)
        _ZERO_I32_CACHE[device] = buf
    return buf[:n]


@functools.cache
def _dg():
    import deep_gemm

    return deep_gemm


@functools.cache
def _raw_topk():
    from deep_select.interface import topk

    return topk


_MIN_CANN_FREE_BYTES_FOR_DEEPSELECT = 384 << 20
_MIN_CANN_FREE_BYTES_PRE_TOPK = 256 << 20
_ESTIMATED_TOPK_INFLIGHT_BYTES = 32 << 20
_MIN_RECLAIMABLE_TORCH_CACHE_BYTES = 24 << 20
# Per-device [last_free_bytes, last_torch_reserved, topk_calls_since_query].
_CANN_HEADROOM_STATE: dict[int, list[int]] = {}


def _npu_device_index(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    current_device = getattr(torch.npu, "current_device", None)
    return int(current_device()) if current_device is not None else 0


def reset_deepselect_headroom_tracker(device: Optional[torch.device] = None) -> None:
    """Invalidate cached CANN free-memory estimates at a forward-step boundary."""
    if device is None:
        _CANN_HEADROOM_STATE.clear()
        return
    if device.type == "npu" and hasattr(torch, "npu"):
        _CANN_HEADROOM_STATE.pop(_npu_device_index(device), None)


def _release_idle_cann_cache(
    device: torch.device,
    reason: str,
    free_bytes: int,
    reserved: int,
    target_bytes: int,
) -> tuple[int, int]:
    """Report allocator/driver changes with no extra explicit synchronization."""
    allocated_before = torch.npu.memory_allocated(device)
    start = time.perf_counter()
    torch.npu.empty_cache()
    elapsed_ms = (time.perf_counter() - start) * 1000
    free_after, total = torch.npu.mem_get_info(device)
    reserved_after = torch.npu.memory_reserved(device)
    allocated_after = torch.npu.memory_allocated(device)
    mib = 1 << 20
    logger.warning(
        "DeepSelect HBM reclaim device=%s reason=%s target=%.1f MiB "
        "free=%.1f->%.1f MiB allocated=%.1f->%.1f MiB "
        "reserved=%.1f->%.1f MiB outside_torch_reserved=%.1f MiB "
        "empty_cache=%.2f ms",
        device,
        reason,
        target_bytes / mib,
        free_bytes / mib,
        free_after / mib,
        allocated_before / mib,
        allocated_after / mib,
        reserved / mib,
        reserved_after / mib,
        (total - free_after - reserved_after) / mib,
        elapsed_ms,
    )
    return int(free_after), int(reserved_after)


def ensure_step_cann_headroom(device: torch.device) -> None:
    """Refresh the per-step CANN memory estimate without releasing torch caches."""
    if (
        device.type != "npu"
        or not hasattr(torch, "npu")
        or torch.npu.is_current_stream_capturing()
    ):
        return
    mem_get_info = getattr(torch.npu, "mem_get_info", None)
    if mem_get_info is None:
        return
    free_bytes, _ = mem_get_info(device)
    reserved = torch.npu.memory_reserved(device)
    _CANN_HEADROOM_STATE[_npu_device_index(device)] = [
        int(free_bytes),
        int(reserved),
        0,
    ]


def _ensure_deepselect_driver_headroom(
    device: torch.device,
    min_free_bytes: int = _MIN_CANN_FREE_BYTES_FOR_DEEPSELECT,
) -> int:
    """Ensure CANN has unreserved physical HBM before DeepSelect's halMemCreate.

    Because torch_npu's caching allocator retains freed segments inside its own
    reserved pool while DeepSelect allocates internal scratch directly via CANN
    halMemCreate, raw driver free memory can dip below 20 MiB even when torch_npu
    holds hundreds of MiB of idle cached blocks.
    """
    if (
        device.type != "npu"
        or not hasattr(torch, "npu")
        or torch.npu.is_current_stream_capturing()
    ):
        return 0
    mem_get_info = getattr(torch.npu, "mem_get_info", None)
    if mem_get_info is None:
        return 0
    free_bytes, _ = mem_get_info(device)
    reserved = torch.npu.memory_reserved(device)
    if free_bytes < min_free_bytes:
        cached_idle = reserved - torch.npu.memory_allocated(device)
        if cached_idle >= _MIN_RECLAIMABLE_TORCH_CACHE_BYTES:
            free_bytes, reserved = _release_idle_cann_cache(
                device,
                "workspace_or_topk_headroom",
                free_bytes,
                reserved,
                min_free_bytes,
            )
    _CANN_HEADROOM_STATE[_npu_device_index(device)] = [
        int(free_bytes),
        int(reserved),
        0,
    ]
    return int(free_bytes)


def _guard_before_topk_launch(first_tensor: Optional[torch.Tensor]) -> None:
    """Fast pre-launch guard right before DeepSelect's C++ halMemCreate(20 MiB).

    Uses an in-process atomic memory_reserved read + per-call budget deduction on
    the fast path (zero driver syscalls when plenty of CANN HBM remains), and
    falls back to a real mem_get_info query whenever p_sum / async streams or
    queued TASK_QUEUE_ENABLE=2 DeepSelect launches could have consumed headroom.
    """
    if (
        first_tensor is None
        or first_tensor.device.type != "npu"
        or not hasattr(torch, "npu")
        or torch.npu.is_current_stream_capturing()
    ):
        return
    device = first_tensor.device
    dev_idx = _npu_device_index(device)
    state = _CANN_HEADROOM_STATE.get(dev_idx)
    if state is not None:
        reserved = int(torch.npu.memory_reserved(device))
        calls = state[2] + 1
        state[2] = calls
        reserved_growth = reserved - state[1] if reserved > state[1] else 0
        estimated_free = (
            state[0] - reserved_growth - calls * _ESTIMATED_TOPK_INFLIGHT_BYTES
        )
        if estimated_free >= _MIN_CANN_FREE_BYTES_PRE_TOPK:
            return
    _ensure_deepselect_driver_headroom(device, _MIN_CANN_FREE_BYTES_PRE_TOPK)


def _run_topk(*args, **kwargs):
    if args and torch.is_tensor(args[0]):
        _guard_before_topk_launch(args[0])
    fn = _raw_topk()
    try:
        return fn(*args, **kwargs)
    except RuntimeError as exc:
        msg = str(exc)
        if (
            (
                "Insufficient_Device_Memory" in msg
                or "halMemCreate" in msg
                or "EL0019" in msg
            )
            and hasattr(torch, "npu")
            and not torch.npu.is_current_stream_capturing()
        ):
            # DeepSelect allocates internal scratch directly via CANN halMemCreate,
            # bypassing torch_npu's caching allocator. Release idle cached segments
            # back to CANN and retry once.
            logger.warning(
                "DeepSelect CANN allocation failed; empty_cache and retry once"
            )
            torch.npu.empty_cache()
            reset_deepselect_headroom_tracker()
            return fn(*args, **kwargs)
        raise


def _check_prefill_headroom(
    backend,
    device: torch.device,
    workspace_elements: int,
    extra_bytes: int = 0,
) -> None:
    """Ensure sufficient raw CANN HBM before prefill_topk allocates out + p_sum."""
    if (
        device.type != "npu"
        or not hasattr(torch, "npu")
        or torch.npu.is_current_stream_capturing()
    ):
        return
    needed_bytes = max(
        _MIN_CANN_FREE_BYTES_FOR_DEEPSELECT,
        int(workspace_elements) * 2 + int(extra_bytes) + (96 << 20),
    )
    reserved = int(torch.npu.memory_reserved(device))
    state = _CANN_HEADROOM_STATE.get(_npu_device_index(device))
    if state is not None:
        reserved_growth = reserved - state[1] if reserved > state[1] else 0
        estimated_free = (
            state[0] - reserved_growth - state[2] * _ESTIMATED_TOPK_INFLIGHT_BYTES
        )
        if estimated_free >= needed_bytes:
            backend._dsv41_deepselect_headroom = (
                device,
                reserved,
                workspace_elements,
            )
            return
    _ensure_deepselect_driver_headroom(device, needed_bytes)
    backend._dsv41_deepselect_headroom = (
        device,
        int(torch.npu.memory_reserved(device)),
        workspace_elements,
    )


def _topk():
    return _run_topk


@functools.cache
def _deepinfer_ops():
    from deepinfer.model_executor.layers.tilelang_ops.cache_common import (
        FP4_INDEX_KV_FORMAT,
    )
    from deepinfer.model_executor.layers.tilelang_ops.candidate_blocks import (
        candidate_block_max,
        get_candidate_compact_lens,
        restore_candidate_indices_inplace,
    )
    from deepinfer.model_executor.layers.tilelang_ops.load_paged_kv_cache import (
        load_paged_kv_cache,
    )

    return (
        FP4_INDEX_KV_FORMAT,
        load_paged_kv_cache,
        candidate_block_max,
        get_candidate_compact_lens,
        restore_candidate_indices_inplace,
    )


def _q_pair(indexer, q_packed: torch.Tensor, descale_q: torch.Tensor, rows: int):
    """View ``(q_packed uint8 [T, H, 64], descale_q uint8 [T, H, 2, 2])`` as ``(int8, int16)``."""
    packed_dim = indexer.index_head_dim // 2
    q_fp4 = q_packed.view(torch.int8).view(rows, indexer.n_heads, packed_dim)
    q_sf = descale_q.reshape(rows, indexer.n_heads, 4).view(torch.int16)
    return q_fp4, q_sf


def _bucket_max_seqlen_k(raw_max_k: int) -> int:
    """Round ``max_seqlen_k`` to a power-of-two >= 64 to cap TileLang JIT specializations."""
    if raw_max_k <= 64:
        return 64
    return 1 << (raw_max_k - 1).bit_length()


def _prefill_kv(
    pool,
    forward_batch,
    layer_id: int,
    ratio: int,
    load_segments: torch.Tensor,
    total_k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load token-major ``(k_fp4 int8 [N, 64], k_sf int16 [N, 2])`` once per KV source."""
    item = pool.layer_mapping[layer_id]
    cache_key = (int(ratio), int(item.compress_layer_id))
    loaded_cache = getattr(forward_batch, "_dsv41_deepinfer_loaded_kv", None)
    if loaded_cache is None:
        loaded_cache = {}
        forward_batch._dsv41_deepinfer_loaded_kv = loaded_cache
    cached = loaded_cache.get(cache_key)
    if cached is not None and int(cached[0].shape[0]) == total_k:
        return cached
    if not (hasattr(torch, "npu") and torch.npu.is_current_stream_capturing()):
        # source_layer_of is monotonic per ratio: release the previous source
        # segment for this ratio before allocating the next one (mirrors DeepInfer).
        for _old_key in [k for k in loaded_cache if k[0] == int(ratio)]:
            del loaded_cache[_old_key]

    fp4_index_fmt, load_paged_kv_cache, _, _, _ = _deepinfer_ops()
    kv_cache = pool.get_index_k_combined(layer_id)
    loaded = load_paged_kv_cache(
        kv_cache,
        load_segments,
        total_k,
        layout=fp4_index_fmt,
    )
    pair = (loaded.quantized_data, loaded.sf_data)
    loaded_cache[cache_key] = pair
    return pair


def _extract_host_seq_list(val, bs: int) -> Optional[list[int]]:
    if val is None:
        return None
    if isinstance(val, (list, tuple)):
        return [int(x) for x in val[:bs]] if len(val) >= bs else None
    if isinstance(val, torch.Tensor) and val.device.type == "cpu":
        return [int(x) for x in val[:bs].tolist()] if val.numel() >= bs else None
    return None


def _index_page_size_for_ratio(pool, ratio: int, layer=None) -> int:
    if layer is not None:
        return int(pool.get_index_k_page_size(layer.layer_id))
    indexer_pool = pool._indexer_pool(ratio)
    return int(indexer_pool.index_k_page_size)


def _prefill_plan(
    backend,
    layer,
    pos: torch.Tensor,
    forward_batch,
    q_rows: int,
    *,
    fm=None,
    ratio_override: Optional[int] = None,
) -> Tuple[torch.Tensor, int, torch.Tensor, list[int], torch.Tensor, torch.Tensor]:
    """Build ``(load_segments, total_k, request_starts, lens_per_request, compress_lens, ke)``."""
    ratio = int(layer.compress_ratio) if ratio_override is None else int(ratio_override)
    if fm is None:
        fm = backend.forward_metadata
    plans = getattr(fm, "_dsv41_deepinfer_prefill_plans", None)
    if plans is None:
        plans = {}
        setattr(fm, "_dsv41_deepinfer_prefill_plans", plans)
    plan_key = (ratio, q_rows, int(pos.data_ptr()))
    if plan_key in plans:
        return plans[plan_key]

    bs = int(forward_batch.batch_size)
    device = pos.device
    seq_lens_list = _extract_host_seq_list(
        getattr(forward_batch, "seq_lens_cpu", None), bs
    )
    if seq_lens_list is None:
        pre_seq = getattr(fm, "_prepacked_prefill_seq", None)
        if pre_seq is not None and pre_seq.get("prefix_list") is not None:
            seq_lens_list = [
                int(sp) + int(sq)
                for sp, sq in zip(pre_seq["prefix_list"], pre_seq["seq_q_list"])
            ]
    if seq_lens_list is None:
        ext_list = _extract_host_seq_list(
            getattr(forward_batch, "extend_seq_lens_cpu", None), bs
        )
        pref_list = _extract_host_seq_list(
            getattr(forward_batch, "extend_prefix_lens_cpu", None), bs
        )
        if ext_list is not None and pref_list is not None:
            seq_lens_list = [int(sp) + int(sq) for sp, sq in zip(pref_list, ext_list)]
    if seq_lens_list is None:
        raw_seq = forward_batch.seq_lens[:bs]
        if isinstance(raw_seq, torch.Tensor):
            seq_lens_list = [int(x) for x in raw_seq.tolist()]
        else:
            seq_lens_list = [int(x) for x in raw_seq]

    lens_per_request = [s // ratio for s in seq_lens_list]
    total_k = sum(lens_per_request)
    device = pos.device
    if total_k == 0 or q_rows == 0:
        plan = (
            torch.empty((0, 4), dtype=torch.int32, device=device),
            0,
            torch.zeros(q_rows, dtype=torch.int32, device=device),
            lens_per_request,
            torch.zeros(q_rows, dtype=torch.int32, device=device),
            torch.zeros(q_rows, dtype=torch.int32, device=device),
        )
        plans[plan_key] = plan
        return plan

    starts_cpu = [0] * bs
    acc = 0
    for i in range(bs):
        starts_cpu[i] = acc
        acc += lens_per_request[i]

    seg_cache = getattr(fm, "_dsv41_deepinfer_load_segs", None)
    if seg_cache is None:
        seg_cache = {}
        setattr(fm, "_dsv41_deepinfer_load_segs", seg_cache)
    if ratio in seg_cache:
        load_segments, starts_dev = seg_cache[ratio]
    else:
        page_size = _index_page_size_for_ratio(backend.token_to_kv_pool, ratio, layer)
        index_page_table = getattr(fm, f"c{ratio}_index_page_table", None)
        if index_page_table is None:
            lid = getattr(layer, "layer_id", -1)
            raise RuntimeError(
                f"DeepSeek-V4.1 DeepInfer prefill for layer {lid} is "
                f"missing the c{ratio} index page table."
            )
        total_segs = sum(
            (length + page_size - 1) // page_size for length in lens_per_request
        )
        if bs == 1:
            starts_dev = None
            p = torch.arange(total_segs, dtype=torch.int32, device=device)
            src_block_id = index_page_table[0, :total_segs].to(torch.int32)
            src_begin = torch.zeros_like(p)
            src_end = (int(lens_per_request[0]) - p * page_size).clamp(
                min=0, max=page_size
            )
            dst_offset = p * page_size
            load_segments = torch.stack(
                (src_block_id, src_begin, src_end, dst_offset), dim=-1
            ).contiguous()
        else:
            packed_lens_starts = torch.tensor(
                lens_per_request + starts_cpu, dtype=torch.int64, device=device
            )
            lens_dev = packed_lens_starts[:bs]
            starts_dev = packed_lens_starts[bs:]
            pages_per_req = (lens_dev + (page_size - 1)) // page_size
            seg_starts = torch.cumsum(pages_per_req, 0) - pages_per_req
            req_of_seg = torch.repeat_interleave(
                torch.arange(bs, device=device, dtype=torch.int64),
                pages_per_req,
                output_size=total_segs,
            )
            local_page = (
                torch.arange(total_segs, device=device, dtype=torch.int64)
                - seg_starts[req_of_seg]
            )
            src_block_id = index_page_table[req_of_seg, local_page].to(torch.int32)
            src_begin = torch.zeros(total_segs, dtype=torch.int32, device=device)
            src_end = (
                (lens_dev[req_of_seg] - local_page * page_size)
                .clamp(min=0, max=page_size)
                .to(torch.int32)
            )
            dst_offset = (starts_dev[req_of_seg] + local_page * page_size).to(
                torch.int32
            )
            load_segments = torch.stack(
                (src_block_id, src_begin, src_end, dst_offset), dim=-1
            ).contiguous()
        seg_cache[ratio] = (load_segments, starts_dev)

    pre_unclamped = getattr(fm, "_dsv41_unclamped_cmp_lens", None)
    pre_cmp = pre_unclamped.get(ratio) if pre_unclamped is not None else None
    if pre_cmp is not None and int(pre_cmp.numel()) >= q_rows:
        compress_lens = pre_cmp[:q_rows]
        if not compress_lens.is_contiguous():
            compress_lens = compress_lens.contiguous()
    else:
        pos_slice = pos.reshape(-1)[:q_rows]
        pos_i32 = (
            pos_slice if pos_slice.dtype == torch.int32 else pos_slice.to(torch.int32)
        )
        if ratio == 1:
            compress_lens = pos_i32 + 1
        elif ratio == 2:
            compress_lens = (pos_i32 + 1) >> 1
        else:
            compress_lens = (pos_i32 + 1) // ratio
        if not compress_lens.is_contiguous():
            compress_lens = compress_lens.contiguous()

    zero_ks = bs <= 1 or all(s == 0 for s in starts_cpu)
    if zero_ks:
        request_starts = _get_zero_i32(device, q_rows)
        ke = compress_lens
    else:
        cu = fm.actual_seq_lengths_q_pa
        rows_per_request = (cu[1 : 1 + bs] - cu[:bs]).to(torch.int64)
        starts_i32 = (
            starts_dev.to(torch.int32)
            if starts_dev is not None
            else torch.tensor(starts_cpu, dtype=torch.int32, device=device)
        )
        request_starts = torch.repeat_interleave(
            starts_i32,
            rows_per_request,
            output_size=q_rows,
        )
        ke = request_starts + compress_lens

    plan = (
        load_segments,
        total_k,
        request_starts,
        lens_per_request,
        compress_lens,
        ke,
    )
    plans[plan_key] = plan
    return plan


def prebuild_prefill_index_plans(
    backend,
    pos: torch.Tensor,
    forward_batch,
    q_rows: int,
    ratios: list[int] | tuple[int, ...],
    *,
    fm=None,
) -> None:
    """Prebuild ``_prefill_plan`` on an auxiliary stream before the layer loop."""
    target_fm = backend.forward_metadata if fm is None else fm
    for ratio in ratios:
        if getattr(target_fm, f"c{ratio}_index_page_table", None) is None:
            continue
        _prefill_plan(
            backend,
            None,
            pos,
            forward_batch,
            q_rows,
            fm=target_fm,
            ratio_override=int(ratio),
        )


def _decode_meta(backend, layer, forward_batch, rows: int):
    """Build ``(klen [bs] int32, block_table [bs, pages], query_indices [T])``."""
    ratio = layer.compress_ratio
    fm = backend.forward_metadata
    klen = (backend._dsv41_qli_kv_lens(forward_batch) // ratio).to(torch.int32)
    block_table = getattr(fm, f"c{ratio}_index_page_table")
    if block_table is None:
        raise RuntimeError(
            f"DeepSeek-V4.1 DeepInfer decode for layer {layer.layer_id} is "
            f"missing the c{ratio} index page table."
        )
    if block_table.dtype != torch.int32:
        block_table = block_table.to(torch.int32)
    batch = int(forward_batch.batch_size)
    if batch == rows:
        query_indices = torch.arange(rows, device=klen.device, dtype=torch.int32)
    else:
        cu = fm.actual_seq_lengths_q_pa
        counts = (cu[1 : 1 + batch] - cu[:batch]).to(torch.int64)
        query_indices = torch.repeat_interleave(
            torch.arange(batch, device=klen.device, dtype=torch.int32),
            counts,
            output_size=rows,
        )
    return klen, block_table, query_indices


def _candidate_cfg(indexer):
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
    _, _, candidate_block_max, _, _ = _deepinfer_ops()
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
    index_weights=None,
    out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    """Prefill index top-k: dense, candidate source, or sparse consumer."""
    del candidate
    indexer = layer.indexer
    ratio = layer.compress_ratio
    pool = backend.token_to_kv_pool
    rows = int((index_q_b if index_q_b is not None else q_lora).shape[0])
    topk = int(backend._dsv4_index_topk)
    if out is not None:
        q_device = (index_q_b if index_q_b is not None else q_lora).device
        if (
            out.ndim != 2
            or out.shape[0] < rows
            or out.shape[1] != topk
            or out.dtype != torch.int32
            or out.device != q_device
            or not out.is_contiguous()
        ):
            raise RuntimeError(
                "DeepInfer prefill TopK output buffer has an incompatible ABI"
            )
        out = out[:rows]

    q_packed, descale_q, weights = backend._dsv41_index_q(
        layer,
        x,
        q_lora,
        pos,
        index_q_b=index_q_b,
        forward_batch=forward_batch,
        index_weights=index_weights,
    )
    q_fp4, q_sf = _q_pair(indexer, q_packed, descale_q, rows)
    del q_packed, descale_q
    weights = align_mqa_weights(weights)

    cfg = _candidate_cfg(indexer)
    if use_candidates:
        block_ids, block_lens = _consumer_blocks(backend, layer, rows)
        block_size = int(indexer.candidate_block_size)
    else:
        block_ids = block_lens = None
        block_size = cfg[1] if cfg is not None else 0

    (
        load_segments,
        total_k,
        request_starts,
        lens_per_request,
        compress_lens,
        ke,
    ) = _prefill_plan(backend, layer, pos, forward_batch, rows)
    if total_k == 0:
        if out is None:
            out = torch.empty((rows, topk), dtype=torch.int32, device=q_fp4.device)
        out.fill_(-1)
        return out, None

    k_fp4, k_sf = _prefill_kv(
        pool, forward_batch, layer.layer_id, ratio, load_segments, total_k
    )
    kv = (k_fp4, k_sf)
    dg = _dg()
    topk_fn = _topk()
    _, _, _, get_candidate_compact_lens, restore_candidate_indices_inplace = (
        _deepinfer_ops()
    )

    published = None
    if cfg is not None:
        if not (hasattr(torch, "npu") and torch.npu.is_current_stream_capturing()):
            old_meta = getattr(forward_batch, "_dsv41_deepinfer_sparse_meta", None)
            if old_meta:
                old_meta.clear()
        topk_blocks = cfg[0]
        phys_blocks = (topk_blocks + 7) // 8 * 8
        out_blocks_storage = torch.empty(
            (rows, phys_blocks), dtype=torch.int32, device=q_fp4.device
        )
        out_blocks = out_blocks_storage[:, :topk_blocks]
        published = (out_blocks, None)

    max_k = _bucket_max_seqlen_k(max(lens_per_request, default=0))
    # Bound chunk size so intermediate [chunk_rows, max_k] bf16 logits stay <= 128 MiB:
    # fits Ascend 950 L2 cache across mqa_logits -> candidate_block_max -> topk while
    # shrinking DeepSelect's internal halMemCreate workspace by 4x at 128K context.
    chunk_rows = min(_PREFILL_CHUNK_ROWS, max(8, (1 << 27) // max(1, max_k * 2) // 8 * 8))
    if total_k >= 8192:
        p_sum_cols = (
            max_k if block_ids is None else int(block_ids.shape[1]) * block_size
        )
        _check_prefill_headroom(
            backend,
            q_fp4.device,
            min(rows, chunk_rows) * p_sum_cols,
            extra_bytes=rows * topk * 4 if out is None else 0,
        )
    if out is None:
        out = torch.empty((rows, topk), dtype=torch.int32, device=q_fp4.device)
    for start in range(0, rows, chunk_rows):
        chunk = slice(start, min(start + chunk_rows, rows))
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
            meta_cache = getattr(forward_batch, "_dsv41_deepinfer_sparse_meta", None)
            if meta_cache is None:
                meta_cache = {}
                forward_batch._dsv41_deepinfer_sparse_meta = meta_cache
            meta_key = (
                ratio,
                rows,
                int(pos.data_ptr()),
                int(block_ids.data_ptr()),
                id(backend.forward_metadata),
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
            output_idx_offset=None,
            idx_oob_fill_value=-1,
            return_value=False,
        )
        if block_ids is not None:
            restore_candidate_indices_inplace(
                out[chunk], block_ids[chunk], block_size, output_idx_offset=None
            )
        del p_sum

    del q_fp4, q_sf, weights, kv, k_fp4, k_sf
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
    index_weights=None,
) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    """Decode / verify index top-k returning sequence-local logical indices."""
    del candidate
    indexer = layer.indexer
    ratio = layer.compress_ratio
    pool = backend.token_to_kv_pool
    rows = int((index_q_b if index_q_b is not None else q_lora).shape[0])
    topk = int(backend._dsv4_index_topk)

    q_packed, descale_q, weights = backend._dsv41_index_q(
        layer,
        x,
        q_lora,
        pos,
        index_q_b=index_q_b,
        forward_batch=forward_batch,
        index_weights=index_weights,
    )
    q_fp4, q_sf = _q_pair(indexer, q_packed, descale_q, rows)
    del q_packed, descale_q
    weights = align_mqa_weights(weights)

    klen, block_table, query_indices = _decode_meta(
        backend, layer, forward_batch, rows
    )
    if block_table.shape[0] == rows:
        klen_rows = klen
        block_table_rows = block_table
    else:
        klen_rows = klen[query_indices]
        block_table_rows = block_table[query_indices]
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
    _, _, _, get_candidate_compact_lens, restore_candidate_indices_inplace = (
        _deepinfer_ops()
    )

    cfg = _candidate_cfg(indexer)
    out_blocks = None
    if cfg is not None:
        out_blocks = torch.full(
            (rows, cfg[0]), -1, dtype=torch.int32, device=q_fp4.device
        )

    q_paged = (q_fp4.unsqueeze(1), q_sf.unsqueeze(1))
    context_len = int(getattr(backend, "_dsv4_context_len", 0) or 0)
    max_context = (
        context_len // ratio
        if context_len
        else (int(klen.max().item()) if klen.numel() else 0)
    )
    if block_ids is None:
        schedule_cache = getattr(forward_batch, "_dsv41_deepinfer_decode_meta", None)
        if schedule_cache is None:
            schedule_cache = {}
            forward_batch._dsv41_deepinfer_decode_meta = schedule_cache
        dense_key = ("dense", ratio, rows)
        schedule = schedule_cache.get(dense_key)
        if schedule is None:
            schedule = dg.get_paged_mqa_logits_metadata(
                klen_col,
                int(backend._dsv4_index_n_heads),
                query_indices,
            )
            schedule_cache[dense_key] = schedule
        p_sum = dg.fp8_fp4_paged_mqa_logits(
            q_paged,
            kv_cache,
            weights,
            klen_col,
            block_table_rows,
            schedule,
            max_context,
            indices=query_indices,
            use_ascend_kv_layout=False,
        )
    else:
        schedule_cache = getattr(forward_batch, "_dsv41_deepinfer_decode_meta", None)
        if schedule_cache is None:
            schedule_cache = {}
            forward_batch._dsv41_deepinfer_decode_meta = schedule_cache
        sparse_key = (
            "sparse",
            ratio,
            rows,
            compressed_block_size,
            int(block_ids.shape[1]),
            block_size,
            q_fp4.dtype,
        )
        schedule = schedule_cache.get(sparse_key)
        if schedule is None:
            schedule = dg.get_paged_sparse_mqa_logits_metadata(
                klen_rows,
                block_table_rows,
                query_indices,
                compressed_block_size,
                block_ids,
                q_fp4.dtype,
                block_size,
            )
            schedule_cache[sparse_key] = schedule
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
        restore_candidate_indices_inplace(
            topk_index, block_ids, block_size, output_idx_offset=None
        )
    del p_sum
    published = None
    if out_blocks is not None:
        published = (
            out_blocks,
            get_candidate_compact_lens(out_blocks, klen_rows, cfg[1]),
        )
    return topk_index, published
