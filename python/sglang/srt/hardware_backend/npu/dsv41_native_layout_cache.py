"""DeepInfer RoPE and FP4 writeback for the SGLang C1/C2 KV layout."""

import logging
from functools import cache
from types import SimpleNamespace

import torch

from .dsv4.dsv4_rope import Dsv4NpuRoPE

logger = logging.getLogger(__name__)
CACHE_PAGE_ROWS = 64
CACHE_ROW_BYTES = 320


@cache
def _kernel(position_dtype):
    try:
        from .dsv41_tilelang_native_cache.fused_transform import (
            fused_norm_rope_cast_store_kvcache_tl,
        )
    except ImportError:
        return None

    layout = SimpleNamespace(
        quantized_elements=512,
        elements_per_sf=16,
        num_scales=32,
        sf_storage_elements=32,
        sf_format="bf16",
        token_interleaved=True,
        bytes_per_token=CACHE_ROW_BYTES,
    )
    logger.info("FUSED_NATIVE_LAYOUT_CACHE=mxfp4_bf16")
    return fused_norm_rope_cast_store_kvcache_tl(
        1,
        512,
        do_norm=False,
        norm_eps=0.0,
        do_rope=True,
        rotary_dim=64,
        rope_offset=448,
        positions_dtype=position_dtype,
        is_neox=False,
        conjugate=False,
        cast_fmt="e2m1",
        num_per_channels=16,
        round_sf=True,
        sf_format="ue8m0",
        return_bf16=False,
        bf16_stage="",
        return_quant=False,
        cache_layout=layout,
        block_size=CACHE_PAGE_ROWS,
    )


def _packed_rope(freqs, rotary_emb, context_length):
    rope = Dsv4NpuRoPE.for_freqs(freqs, rotary_emb)
    owner = rotary_emb if rotary_emb is not None else rope
    cos, sin = rope.ensure_tables(torch.bfloat16, allow_build=False)
    count = min(context_length, cos.shape[0])
    table = getattr(owner, "_npu_native_layout_packed_rope", None)
    if table is None or table.device != cos.device or table.shape != (count, 64):
        table = torch.cat((cos[:count, ::2], sin[:count, ::2]), dim=-1).float()
        owner._npu_native_layout_packed_rope = table
    return table


def try_write_rope_compressed(
    latent, positions, cache, slots, freqs, rotary_emb, context_length
):
    if cache.dtype != torch.uint8 or cache.shape[-1] != CACHE_ROW_BYTES:
        return False
    if cache.numel() % (CACHE_ROW_BYTES * CACHE_PAGE_ROWS):
        return False
    position_dtype = "int64" if positions.dtype == torch.int64 else "int32"
    kernel = _kernel(position_dtype)
    if kernel is None:
        return False
    table = _packed_rope(freqs, rotary_emb, context_length)
    kernel(
        latent,
        None,
        positions,
        table,
        None,
        None,
        None,
        None,
        cache.view(-1, CACHE_PAGE_ROWS, CACHE_ROW_BYTES),
        slots.to(torch.int32).contiguous(),
    )
    return True
