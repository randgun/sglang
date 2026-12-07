"""Ascend 950 (arch35) DeepInfer operator adapter for DeepSeek-V4.1 MQSMLA Prefill.

All ``deepinfer`` imports for Group 1 (``fused_norm_rope_cast_store_kvcache``)
and Group 2 (fused ``[wgate, wkv, scaled_weights_proj]`` +
``compress_and_update_state_prefill``) are isolated in this single module so the
model, memory pool, and attention backend remain decoupled from ``deepinfer``
internals. Targets MQSMLA Prefill (``544B`` SWA KV, ``320B`` C1/C2 KV,
``68B`` ``FP4_INDEX_KV_FORMAT`` Indexer K). Static Q/KV row transforms also
support fixed-metadata prefill graphs; dynamic index sources remain eager.
"""

from __future__ import annotations

from functools import lru_cache
import importlib.util
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import (
    use_dsv41_mqsmla_kv_layout,
)
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

_OUTPUT_ALIGNMENT_BYTES = 32
# Keyed by (id(freqs_cis), device) -> (freqs_cis_ref, fp32_concat_table).
_COS_SIN_CONCAT_CACHE: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}


@lru_cache(maxsize=1)
def _deepinfer_tilelang_installed() -> bool:
    return (
        importlib.util.find_spec("deepinfer") is not None
        and importlib.util.find_spec("tilelang") is not None
        and importlib.util.find_spec("tile_kernels") is not None
    )


def use_dsv41_tilelang_ops(device: torch.device | str | None = None) -> bool:
    """Return True when DeepInfer's Ascend 950 TileLang ops are importable."""
    if device is not None:
        dev_type = device if isinstance(device, str) else str(device).split(":")[0]
        if dev_type != "npu":
            return False
    return is_npu_arch35() and _deepinfer_tilelang_installed()


def is_dsv41_eager_prefill(forward_batch, device: torch.device | str | None = None) -> bool:
    """Return True on MQSMLA eager (non-capturing) extend/prefill steps on Ascend 950."""
    if (
        forward_batch is None
        or not use_dsv41_mqsmla_kv_layout()
        or not use_dsv41_tilelang_ops(device)
    ):
        return False
    mode = getattr(forward_batch, "forward_mode", None)
    if mode is None or not mode.is_extend_without_speculative():
        return False
    if (
        hasattr(torch, "npu")
        and hasattr(torch.npu, "is_current_stream_capturing")
        and torch.npu.is_current_stream_capturing()
    ):
        return False
    return True


def is_dsv41_graph_prefill(forward_batch, device, attn_backend) -> bool:
    """Static row transforms may capture when attention owns fixed metadata.

    Dynamic load/logits/DeepSelect sources retain the eager-only gate above.
    The source bridge currently supports paged MQSMLA without CP or windows.
    """
    state = getattr(attn_backend.forward_metadata, "dsv4_prefill_graph_state", None)
    mode = getattr(forward_batch, "forward_mode", None)
    return bool(
        state is not None
        and getattr(state, "eager_index_sources", False)
        and mode is not None
        and mode.is_extend_without_speculative()
        and use_dsv41_mqsmla_kv_layout()
        and use_dsv41_tilelang_ops(device)
    )


@lru_cache(maxsize=1)
def _fused_transform_ops():
    from deepinfer.model_executor.layers.tilelang_ops.cache_common import (
        FP4_INDEX_KV_FORMAT,
    )
    from deepinfer.model_executor.layers.tilelang_ops.fused_transform import (
        CastArgs,
        KVCacheOutArgs,
        NormArgs,
        RopeArgs,
        fused_norm_rope_cast_store_kvcache,
    )

    return (
        FP4_INDEX_KV_FORMAT,
        CastArgs,
        KVCacheOutArgs,
        NormArgs,
        RopeArgs,
        fused_norm_rope_cast_store_kvcache,
    )


@lru_cache(maxsize=1)
def _compress_prefill_op():
    from deepinfer.model_executor.layers.tilelang_ops.compress import (
        compress_and_update_state_prefill,
    )

    return compress_and_update_state_prefill


def align_mqa_weights(weights: torch.Tensor) -> torch.Tensor:
    """Ensure 16-byte row alignment required by ``deep_gemm.fp8_fp4_*_mqa_logits``.

    Local copy of DeepInfer's ``_align_mqa_weights``. Importing it from
    ``deepinfer.model_executor.models.v4_modules.index_attn`` drags in
    ``input_metadata`` -> ``copy_streams`` -> the compiled ``deepinfer._C`` and
    ``deep_ep``, none of which the fused V4.1 KV path uses.
    """
    if weights.dtype != torch.bfloat16:
        weights = weights.to(torch.bfloat16)
    if weights.stride(-1) != 1:
        weights = weights.contiguous()
    if weights.device.type != "npu":
        return weights
    assert weights.ndim == 2, f"{weights.shape=}"
    itemsize = weights.element_size()
    assert 16 % itemsize == 0, f"{weights.dtype=}"
    elements_per_alignment = 16 // itemsize
    if weights.stride(0) % elements_per_alignment == 0:
        return weights
    row_stride = (
        weights.size(1) + elements_per_alignment - 1
    ) // elements_per_alignment * elements_per_alignment
    storage = torch.zeros(
        (weights.size(0), row_stride), dtype=weights.dtype, device=weights.device
    )
    aligned = storage[:, : weights.size(1)]
    return aligned.copy_(weights)


def get_cos_sin_concat(freqs_cis: torch.Tensor) -> torch.Tensor:
    """Return cached ``[max_pos, rope_dim]`` FP32 ``cat(real, imag)`` RoPE table."""
    key = (id(freqs_cis), freqs_cis.device)
    cached = _COS_SIN_CONCAT_CACHE.get(key)
    if cached is not None and cached[0] is freqs_cis:
        return cached[1]
    table = (
        torch.cat((freqs_cis.real.contiguous(), freqs_cis.imag.contiguous()), dim=-1)
        .to(dtype=torch.float32)
        .contiguous()
    )
    _COS_SIN_CONCAT_CACHE[key] = (freqs_cis, table)
    return table


def as_3d_single_head(x: torch.Tensor) -> torch.Tensor:
    """View a 2D/3D single-head ``[n, d]`` slice as 3D ``[n, 1, d]`` with ``stride(1) == stride(0)``.

    DeepInfer's ``fused_norm_rope_cast_store_kvcache`` unsqueezes 2D inputs
    (setting ``stride(1) = head_dim``) and then calls ``x.view(-1, head_dim)``,
    which fails on strided 2D slices unless ``stride(1) == stride(0)``.
    """
    if x.ndim == 2:
        return x.as_strided((x.shape[0], 1, x.shape[1]), (x.stride(0), x.stride(0), 1))
    if x.ndim == 3 and x.shape[1] == 1 and x.stride(1) != x.stride(0):
        return x.as_strided((x.shape[0], 1, x.shape[2]), (x.stride(0), x.stride(0), 1))
    return x


def as_4d_uint8_kv_cache(cache: torch.Tensor) -> torch.Tensor:
    """View a 2D/3D/4D paged or workspace KV buffer as ``(blocks, block_size, 1, bytes)`` uint8."""
    raw = cache.view(torch.uint8)
    if raw.ndim == 2:
        return raw.view(1, raw.shape[0], 1, raw.shape[1])
    if raw.ndim == 3:
        if raw.shape[1] == 1 and raw.is_contiguous():
            return raw.view(1, raw.shape[0], 1, raw.shape[2])
        return raw.view(raw.shape[0], raw.shape[1], 1, raw.shape[2])
    if raw.ndim == 4:
        if raw.shape[1] == 1 and raw.shape[2] == 1 and raw.is_contiguous():
            return raw.view(1, raw.shape[0], 1, raw.shape[3])
        return raw
    raise ValueError(f"Unsupported KV cache tensor shape: {tuple(cache.shape)}")


def store_flashmla_kv(values: torch.Tensor, cache: torch.Tensor, slots: torch.Tensor) -> None:
    """Quantize bf16 rows [n, 512] into 288B (FP4+E4M3) or 528B (FP8+UE8M0) pool rows."""
    from .flashmla_kv_ops.store_kv_cache import store_kv_cache

    store_kv_cache(values, as_4d_uint8_kv_cache(cache), slots.to(torch.int32).contiguous())


def bf16_gemm_nt_aligned(
    x_2d: torch.Tensor, weight: torch.Tensor, *, fp32_out: bool
) -> torch.Tensor:
    """Run ``deep_gemm.bf16_gemm_nt`` with DeepInfer's 32-byte row stride alignment."""
    m = int(x_2d.shape[0])
    n = int(weight.shape[0])
    out_dtype = torch.float32 if fp32_out else torch.bfloat16
    align_elems = _OUTPUT_ALIGNMENT_BYTES // out_dtype.itemsize
    phys_n = (n + align_elems - 1) // align_elems * align_elems
    storage = torch.empty((m, phys_n), dtype=out_dtype, device=x_2d.device)
    out = storage[:, :n]
    if m == 0:
        return out
    if x_2d.device.type == "npu":
        import deep_gemm

        x_in = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        deep_gemm.bf16_gemm_nt(x_in, weight, out, None)
        return out
    out.copy_(F.linear(x_2d, weight).to(out_dtype))
    return out


def ensure_layer_fused_compress_proj(layer) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Build fused ``[wgate, wkv, scaled_weights_proj]`` BF16 weight once with zero HBM duplication.

    ``compressor.wgate.weight`` and ``compressor.wkv.weight`` are re-pointed to
    contiguous row slices of ``fused_w`` so their standalone buffers are freed
    immediately while decode's ``CompressorV2`` continues to read valid 2D weights.
    """
    if getattr(layer, "_dsv41_npu_compress_proj_ready", False):
        return (
            getattr(layer, "_dsv41_npu_fused_compress_w", None),
            getattr(layer, "_dsv41_npu_scaled_index_w", None),
        )
    layer._dsv41_npu_fused_compress_w = None
    layer._dsv41_npu_scaled_index_w = None
    if not getattr(layer, "is_dsv41", False) or not is_npu_arch35():
        layer._dsv41_npu_compress_proj_ready = True
        return None, None

    scaled_idx_w = None
    if getattr(layer, "indexer", None) is not None:
        scaled_idx_w = (
            layer.indexer.weights_proj.weight.detach().to(torch.float32)
            * float(layer.indexer.head_weight_scale)
        ).to(torch.bfloat16).contiguous()

    compressor = getattr(layer, "compressor", None)
    if compressor is not None:
        use_fused_gate = bool(getattr(compressor, "use_fused_gate", False))
        if use_fused_gate:
            full_w = compressor.wkv_gate.weight.detach()
            half = full_w.shape[0] // 2
            wkv_w = full_w[:half]
            wgate_w = full_w[half:]
        else:
            wkv_w = compressor.wkv.weight.detach()
            wgate_w = (
                compressor.wgate.weight.detach() if layer.compress_ratio > 1 else None
            )
        parts = [wkv_w] if wgate_w is None else [wgate_w, wkv_w]
        base_rows = sum(int(p.shape[0]) for p in parts)
        if scaled_idx_w is not None:
            parts.append(scaled_idx_w)
        fused_w = torch.cat(parts, dim=0).to(torch.bfloat16).contiguous()
        if not use_fused_gate:
            if wgate_w is None:
                compressor.wkv.weight.data = fused_w[: wkv_w.shape[0]]
            else:
                g_rows = int(wgate_w.shape[0])
                k_rows = int(wkv_w.shape[0])
                compressor.wgate.weight.data = fused_w[:g_rows]
                compressor.wkv.weight.data = fused_w[g_rows : g_rows + k_rows]
        if scaled_idx_w is not None:
            scaled_idx_w = fused_w[base_rows:]
        layer._dsv41_npu_fused_compress_w = fused_w

    layer._dsv41_npu_scaled_index_w = scaled_idx_w
    layer._dsv41_npu_compress_proj_ready = True
    return layer._dsv41_npu_fused_compress_w, layer._dsv41_npu_scaled_index_w


def prefill_transform_q_swa_kv(
    *,
    q: torch.Tensor,
    kv: torch.Tensor,
    q_norm_weight: Optional[torch.Tensor],
    q_eps: float,
    kv_norm_weight: torch.Tensor,
    kv_eps: float,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    nope_dim: int,
    rope_dim: int,
    q_out: Optional[torch.Tensor],
    fuse_q: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Transform fixed-shape Q and SWA KV rows, leaving the cache-store boundary intact."""
    (
        _,
        _,
        _,
        NormArgs,
        RopeArgs,
        fused_norm_rope_cast_store_kvcache,
    ) = _fused_transform_ops()

    cos_sin_cache = get_cos_sin_concat(freqs_cis)
    pos_1d = positions.reshape(-1)
    if not pos_1d.is_contiguous():
        pos_1d = pos_1d.contiguous()
    rope_args = RopeArgs(
        positions=pos_1d,
        cos_sin_cache=cos_sin_cache,
        rotary_dim=rope_dim,
        is_neox=False,
        offset=nope_dim,
    )

    if fuse_q:
        direct_q_out = (
            q_out
            if q_out is not None
            and q_out.shape == q.shape
            and q_out.dtype == q.dtype
            and q_out.is_contiguous()
            else None
        )
        q = fused_norm_rope_cast_store_kvcache(
            q,
            norm_args=(
                NormArgs(q_norm_weight, q_eps) if q_norm_weight is not None else None
            ),
            rope_args=rope_args,
            out_args=direct_q_out,
        )
        if q_out is not None and direct_q_out is None:
            q_out.copy_(q)
    elif q_out is not None:
        q_out.copy_(q)

    head_dim = nope_dim + rope_dim
    kv_2d = kv.reshape(-1, head_dim) if kv.ndim > 2 else kv
    kv_roped = fused_norm_rope_cast_store_kvcache(
        as_3d_single_head(kv_2d),
        norm_args=NormArgs(kv_norm_weight, kv_eps),
        rope_args=rope_args,
    )[:, 0]
    return q, kv_roped


def prefill_fused_q_swa_kv(
    *, attn_backend, layer_id: int, forward_batch, **transform_kwargs
) -> torch.Tensor:
    """Transform Q/KV and store the MQSMLA 544B row through its native writer."""
    q, kv_roped = prefill_transform_q_swa_kv(**transform_kwargs)
    attn_backend.store_cache(
        layer_id=layer_id,
        swa_k=kv_roped,
        forward_batch=forward_batch,
    )
    return q


def _extract_host_ints(val, n: int) -> Optional[list[int]]:
    if val is None:
        return None
    if isinstance(val, (list, tuple)):
        return [int(x) for x in val[:n]] if len(val) >= n else None
    if isinstance(val, torch.Tensor) and val.device.type == "cpu":
        return [int(x) for x in val[:n].tolist()] if val.numel() >= n else None
    return None


def _host_prefill_seq_pairs(
    forward_batch, bs_seq: int
) -> Tuple[Optional[list[int]], Optional[list[int]]]:
    """Extract host-only ``(prefix_lens, extend_lens)`` without triggering D2H sync."""
    if forward_batch is None or bs_seq <= 0:
        return None, None
    ext = _extract_host_ints(getattr(forward_batch, "extend_seq_lens_cpu", None), bs_seq)
    pref = _extract_host_ints(
        getattr(forward_batch, "extend_prefix_lens_cpu", None), bs_seq
    )
    if pref is None and ext is not None:
        seq_tot = _extract_host_ints(getattr(forward_batch, "seq_lens_cpu", None), bs_seq)
        if seq_tot is not None:
            pref = [max(0, tot - q) for tot, q in zip(seq_tot, ext)]
    return pref, ext


def _c2_prefill_compress_meta(
    fm, pad: int, bs_seq: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Memoize ``(cu_q, cu_k, cu_compressed_q, compressed_batch_mapping)`` per step."""
    cached = getattr(fm, "_dsv41_c2_prefill_meta", None)
    if cached is not None and cached[0] == (pad, bs_seq):
        return cached[1]

    raw_q = fm.seqused[:bs_seq]
    raw_p = fm.start_pos[:bs_seq]
    seq_q = raw_q if raw_q.dtype == torch.int32 else raw_q.to(torch.int32)
    start_p = raw_p if raw_p.dtype == torch.int32 else raw_p.to(torch.int32)
    end_p = start_p + seq_q
    device = seq_q.device

    cu_q = F.pad(torch.cumsum(seq_q, dim=0, dtype=torch.int32), (1, 0))
    cu_k = F.pad(torch.cumsum(end_p, dim=0, dtype=torch.int32), (1, 0))
    new_blocks = (end_p // 2 - start_p // 2).clamp_min(0).to(torch.int32)
    cu_comp = F.pad(torch.cumsum(new_blocks, dim=0, dtype=torch.int32), (1, 0))

    if bs_seq <= 1 or pad == 0:
        batch_map = torch.zeros(pad, dtype=torch.int32, device=device)
    else:
        marks = torch.zeros(pad + 1, dtype=torch.int32, device=device)
        marks.scatter_add_(
            0,
            cu_comp[1:-1].to(torch.int64).clamp(0, pad),
            torch.ones(bs_seq - 1, dtype=torch.int32, device=device),
        )
        batch_map = marks.cumsum_(0)[:pad].contiguous()

    meta = (cu_q, cu_k, cu_comp, batch_map)
    setattr(fm, "_dsv41_c2_prefill_meta", ((pad, bs_seq), meta))
    return meta


def _pre_flip_odd_state_slots(
    state_4d: torch.Tensor,
    b_idx: torch.Tensor,
    start_p: torch.Tensor,
    seq_q: torch.Tensor,
    host_prefix_lens: Optional[list[int]],
) -> Optional[torch.Tensor]:
    """Convert ``(0=kv, 1=score) -> (0=score, 1=latent)`` on odd prefix slots read by prefill."""
    if host_prefix_lens is not None and not any((int(v) & 1) for v in host_prefix_lens):
        return None
    ring_size = int(state_4d.shape[1])
    s_arange = torch.arange(ring_size, dtype=torch.int32, device=state_4d.device)
    target_slot = (start_p - 1).clamp_min(0) % ring_size
    odd_req = ((start_p & 1) == 1) & (seq_q > 0)
    pre_mask = odd_req[:, None] & (s_arange[None, :] == target_slot[:, None])
    cur = state_4d.index_select(0, b_idx)  # [bs, ring_size, 2, dim]
    updated = torch.where(pre_mask[:, :, None, None], cur.flip(2), cur)
    state_4d.index_copy_(0, b_idx, updated)
    return pre_mask


def _post_flip_written_state_slots(
    state_4d: torch.Tensor,
    b_idx: torch.Tensor,
    end_p: torch.Tensor,
    seq_q: torch.Tensor,
    pre_mask: Optional[torch.Tensor],
    host_seq_q: Optional[list[int]],
) -> None:
    """Restore ``(0=score, 1=latent) -> (0=kv, 1=score)`` on all ring slots left by prefill."""
    ring_size = int(state_4d.shape[1])
    if host_seq_q is not None and all(int(v) >= ring_size for v in host_seq_q):
        flipped = state_4d.index_select(0, b_idx).flip(2)
        state_4d.index_copy_(0, b_idx, flipped)
        return
    s_arange = torch.arange(ring_size, dtype=torch.int32, device=state_4d.device)
    num_written = seq_q.clamp(min=0, max=ring_size)
    dist = torch.remainder(end_p[:, None] - 1 - s_arange[None, :], ring_size)
    post_mask = dist < num_written[:, None]
    if pre_mask is not None:
        post_mask = post_mask | pre_mask
    cur = state_4d.index_select(0, b_idx)
    updated = torch.where(post_mask[:, :, None, None], cur.flip(2), cur)
    state_4d.index_copy_(0, b_idx, updated)


def prefill_compress_and_project(
    *,
    layer,
    x: torch.Tensor,
    fm,
    pool,
    forward_batch,
    compute_index_weights: bool,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Run fused ``[wgate, wkv, (scaled_weights_proj)]`` GEMM + ``compress_and_update_state_prefill``."""
    fused_w, _ = ensure_layer_fused_compress_proj(layer)
    if fused_w is None:
        return None, None

    ratio = int(layer.compress_ratio)
    head_dim = int(layer.compressor.norm.weight.shape[0])
    x_2d = x.view(-1, x.shape[-1])
    base_cols = head_dim if ratio == 1 else 2 * head_dim
    use_idx_cols = compute_index_weights and fused_w.shape[0] > base_cols
    proj_w = fused_w if use_idx_cols else fused_w[:base_cols]
    proj_out = bf16_gemm_nt_aligned(x_2d, proj_w, fp32_out=(ratio == 2))

    index_weights = None
    if ratio == 1:
        kv = proj_out[:, :head_dim]
        if use_idx_cols:
            index_weights = align_mqa_weights(proj_out[:, head_dim:])
        return kv, index_weights

    compress_and_update_state_prefill = _compress_prefill_op()
    score = proj_out[:, :head_dim]
    latent_in = proj_out[:, head_dim : 2 * head_dim]
    if use_idx_cols:
        index_weights = align_mqa_weights(proj_out[:, 2 * head_dim :].to(torch.bfloat16))

    pad = int(getattr(fm, "c2_loc").numel())
    if pad == 0 or x_2d.shape[0] == 0:
        return torch.empty((pad, head_dim), dtype=torch.bfloat16, device=x.device), index_weights

    state_pool = pool._get_state_pool(layer.layer_id, False)
    state_3d = state_pool.state_cache_3d
    state_4d = state_3d.view(state_3d.shape[0], state_3d.shape[1], 2, head_dim)

    bs_seq = int(fm.seqused.numel())
    pre_blk = getattr(fm, "_dsv41_c2_state_block_i32", None)
    if pre_blk is not None and int(pre_blk.numel()) == bs_seq:
        state_block_idx = pre_blk
    else:
        raw_blk = fm.dsv4_cycle_state_block_table[:bs_seq]
        state_block_idx = (
            raw_blk
            if raw_blk.dtype == torch.int32 and raw_blk.is_contiguous()
            else raw_blk.to(torch.int32).contiguous()
        )
    raw_q = fm.seqused[:bs_seq]
    raw_p = fm.start_pos[:bs_seq]
    seq_q = raw_q if raw_q.dtype == torch.int32 else raw_q.to(torch.int32)
    start_p = raw_p if raw_p.dtype == torch.int32 else raw_p.to(torch.int32)
    cu_q, cu_k, cu_comp, batch_map = _c2_prefill_compress_meta(fm, pad, bs_seq)

    in_tail = getattr(fm, "late_layer_tail", None) is not None
    pre_pairs = None if in_tail else getattr(fm, "_dsv41_host_seq_pairs", None)
    if (
        pre_pairs is not None
        and pre_pairs[0] is not None
        and pre_pairs[1] is not None
        and len(pre_pairs[0]) == bs_seq
        and len(pre_pairs[1]) == bs_seq
    ):
        host_prefix, host_extend = pre_pairs
    elif not in_tail:
        pre_seq = getattr(fm, "_prepacked_prefill_seq", None)
        cu_q_list = pre_seq.get("cu_q_list") if isinstance(pre_seq, dict) else None
        pref_list = pre_seq.get("prefix_list") if isinstance(pre_seq, dict) else None
        if (
            isinstance(cu_q_list, list)
            and len(cu_q_list) >= bs_seq + 1
            and isinstance(pref_list, list)
            and len(pref_list) >= bs_seq
        ):
            host_prefix = [int(x) for x in pref_list[:bs_seq]]
            host_extend = [
                int(cu_q_list[i + 1]) - int(cu_q_list[i]) for i in range(bs_seq)
            ]
        else:
            host_prefix, host_extend = _host_prefill_seq_pairs(forward_batch, bs_seq)
        setattr(fm, "_dsv41_host_seq_pairs", (host_prefix, host_extend))
    else:
        host_prefix, host_extend = None, None

    b_idx = getattr(fm, "_dsv41_c2_state_block_i64", None)
    if b_idx is None or int(b_idx.numel()) != bs_seq:
        b_idx = state_block_idx.to(torch.int64)
        setattr(fm, "_dsv41_c2_state_block_i64", b_idx)
    pre_mask = _pre_flip_odd_state_slots(
        state_4d,
        b_idx,
        start_p,
        seq_q,
        host_prefix,
    )
    kv = compress_and_update_state_prefill(
        score,
        latent_in,
        state_4d,
        state_block_idx,
        batch_map,
        cu_q,
        cu_k,
        cu_comp,
        ratio,
    )
    _post_flip_written_state_slots(
        state_4d,
        b_idx,
        start_p + seq_q,
        seq_q,
        pre_mask,
        host_extend,
    )
    return kv, index_weights


def prefill_compute_index_weights(layer, x: torch.Tensor) -> Optional[torch.Tensor]:
    """Compute ``indexer.head_weights(x)`` in BF16 via ``deep_gemm.bf16_gemm_nt``."""
    _, scaled_idx_w = ensure_layer_fused_compress_proj(layer)
    if scaled_idx_w is None:
        return None
    x_2d = x.view(-1, x.shape[-1])
    return align_mqa_weights(bf16_gemm_nt_aligned(x_2d, scaled_idx_w, fp32_out=False))


def prefill_fused_compress_epilogue(
    *,
    pool,
    layer_id: int,
    slot: torch.Tensor,
    kv: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    rope_dim: int,
    need_latent: bool,
) -> Optional[torch.Tensor]:
    """Fuse MQSMLA compressed KV ``RMSNorm + RoPE`` + 320B store and return ``latent``."""
    (
        _,
        _,
        _,
        NormArgs,
        RopeArgs,
        fused_norm_rope_cast_store_kvcache,
    ) = _fused_transform_ops()

    out_dim = int(kv.shape[-1])
    pos_1d = positions if positions.is_contiguous() else positions.contiguous()
    rope_args = RopeArgs(
        positions=pos_1d,
        cos_sin_cache=get_cos_sin_concat(freqs_cis),
        rotary_dim=rope_dim,
        is_neox=False,
        offset=out_dim - rope_dim,
    )

    if not need_latent:
        kv_roped = fused_norm_rope_cast_store_kvcache(
            as_3d_single_head(kv),
            norm_args=NormArgs(norm_weight, eps),
            rope_args=rope_args,
        )[:, 0]
        pool.set_compress_buffer(layer_id, slot, kv_roped, None, False)
        return None

    latent = fused_norm_rope_cast_store_kvcache(
        as_3d_single_head(kv),
        norm_args=NormArgs(norm_weight, eps),
    )[:, 0]
    kv_roped = fused_norm_rope_cast_store_kvcache(
        as_3d_single_head(latent),
        rope_args=rope_args,
    )[:, 0]
    pool.set_compress_buffer(layer_id, slot, kv_roped, None, False)
    return latent


def prefill_fused_index_k_store(
    *,
    pool,
    layer,
    latent: torch.Tensor,
    cache_index: torch.Tensor,
    positions: torch.Tensor,
) -> None:
    """Project ``latent`` with ``wk`` and fuse ``k_norm + RoPE + FP4 cast + 68B store``."""
    (
        FP4_INDEX_KV_FORMAT,
        CastArgs,
        KVCacheOutArgs,
        NormArgs,
        RopeArgs,
        fused_norm_rope_cast_store_kvcache,
    ) = _fused_transform_ops()

    indexer = layer.indexer
    index_k = bf16_gemm_nt_aligned(
        latent.reshape(-1, latent.shape[-1]), indexer.wk.weight, fp32_out=False
    )
    pos_1d = positions if positions.is_contiguous() else positions.contiguous()
    slot_i32 = (
        cache_index
        if cache_index.dtype == torch.int32 and cache_index.is_contiguous()
        else cache_index.to(torch.int32).contiguous()
    )
    fused_norm_rope_cast_store_kvcache(
        as_3d_single_head(index_k),
        norm_args=NormArgs(indexer.k_norm.weight, indexer.k_norm.eps),
        rope_args=RopeArgs(
            positions=pos_1d,
            cos_sin_cache=get_cos_sin_concat(layer.freqs_cis),
            rotary_dim=indexer.rope_head_dim,
            is_neox=False,
            offset=indexer.index_head_dim - indexer.rope_head_dim,
        ),
        cast_args=CastArgs.from_cache_format(FP4_INDEX_KV_FORMAT),
        out_args=KVCacheOutArgs(
            kv_cache=pool.get_index_k_combined(layer.layer_id),
            slot_mapping=slot_i32,
            layout=FP4_INDEX_KV_FORMAT,
        ),
    )


def prefill_fused_index_q(
    *,
    indexer,
    freqs_cis: torch.Tensor,
    q_lora: Optional[torch.Tensor],
    index_q_b: Optional[torch.Tensor],
    positions: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fuse index Q ``RoPE + FP4+UE8M0 quant`` directly on strided/dense ``index_q_b``."""
    (
        FP4_INDEX_KV_FORMAT,
        CastArgs,
        _,
        _,
        RopeArgs,
        fused_norm_rope_cast_store_kvcache,
    ) = _fused_transform_ops()

    if index_q_b is not None:
        t = int(index_q_b.shape[0])
        if (
            index_q_b.ndim == 2
            and index_q_b.stride(1) == 1
            and index_q_b.stride(0) % 16 == 0
        ):
            q = index_q_b.as_strided(
                (t, indexer.n_heads, indexer.index_head_dim),
                (index_q_b.stride(0), indexer.index_head_dim, 1),
            )
        else:
            q = index_q_b.contiguous().view(t, indexer.n_heads, indexer.index_head_dim)
    else:
        assert q_lora is not None
        t = int(q_lora.shape[0])
        q, _ = indexer.wq_b(q_lora)
        q = q.view(t, indexer.n_heads, indexer.index_head_dim)

    pos_1d = positions.reshape(-1)
    if not pos_1d.is_contiguous():
        pos_1d = pos_1d.contiguous()

    q_fp4, q_sf = fused_norm_rope_cast_store_kvcache(
        q,
        rope_args=RopeArgs(
            positions=pos_1d,
            cos_sin_cache=get_cos_sin_concat(freqs_cis),
            rotary_dim=indexer.rope_head_dim,
            is_neox=False,
            offset=indexer.index_head_dim - indexer.rope_head_dim,
        ),
        cast_args=CastArgs.from_cache_format(FP4_INDEX_KV_FORMAT),
    )
    packed_dim = indexer.index_head_dim // 2
    q_packed = q_fp4.view(torch.uint8).view(t, indexer.n_heads, packed_dim)
    descale_q = q_sf.view(torch.uint8).view(t, indexer.n_heads, 2, 2)
    return q_packed, descale_q
