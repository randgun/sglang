"""FlashMLA KV-cache byte contract and fused cache operations (NPU A5).

Thin adapter over the vendored DeepInfer Ascend kernels (``flashmla_kv_ops``):
the pool side quantizes once at write time (FP4 payload + E4M3 scales, one
byte per group of 16) and the FlashMLA attention kernels consume those bytes
directly. TileLang and TileKernels are required; imports stay lazy so A3 and
non-DSV4.1 paths never pay for them. Indexer storage remains owned by
SGLang's indexer API.
"""

import torch
from functools import lru_cache


def store_flashmla_kv(values: torch.Tensor, cache: torch.Tensor, slots: torch.Tensor) -> None:
    """Quantize bf16 rows [n, 512] into 528B FP8+UE8M0 or 288B FP4+E4M3 pool rows.

    ``cache`` is the PA_ND pool buffer ``(pages, page_size, 1, row_bytes)`` uint8;
    ``slots`` are flat token positions with -1 skipped. A 2D workspace is
    viewed as one virtual block so flattened slot addressing keeps working.
    """
    from .flashmla_kv_ops.store_kv_cache import store_kv_cache

    if values.shape[0] == 0:
        return
    if cache.dtype != torch.uint8:
        cache = cache.view(torch.uint8)
    if cache.ndim == 2:
        cache = cache.view(1, cache.shape[0], 1, cache.shape[-1])
    elif cache.ndim == 3:
        cache = cache.unsqueeze(2)
    if not values.is_contiguous():
        values = values.contiguous()
    if slots.dtype != torch.int32 or not slots.is_contiguous():
        slots = slots.to(torch.int32).contiguous()
    store_kv_cache(values, cache, slots)


@lru_cache(maxsize=None)
def _compress_tail_transform(
    head_dim: int,
    rotary_dim: int,
    eps: float,
    block_size: int,
    positions_dtype: str,
):
    from .flashmla_kv_ops.asc.fused_transform import (
        fused_norm_rope_cast_store_kvcache_tl,
    )
    from .flashmla_kv_ops.cache_common import V41_FP4_FORMAT

    # The compressed pool's 288-byte FP4 row: e2m1 payload, one e4m3 scale per
    # group of 16. bf16 coefficients keep the rounding order of the unfused
    # tail's rope (compressed_index_rope rounds cos/sin to bf16 first).
    return fused_norm_rope_cast_store_kvcache_tl(
        1,
        head_dim,
        do_norm=True,
        norm_eps=eps,
        do_rope=True,
        rotary_dim=rotary_dim,
        rope_offset=head_dim - rotary_dim,
        positions_dtype=positions_dtype,
        is_neox=False,
        conjugate=False,
        cast_fmt="e2m1",
        num_per_channels=16,
        round_sf=False,
        sf_format="e4m3",
        return_bf16=True,
        bf16_stage="norm",
        return_quant=False,
        cache_layout=V41_FP4_FORMAT,
        block_size=block_size,
        round_rope_coefficients=True,
    )


def fused_compress_tail(
    values: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    positions: torch.Tensor,
    cossin: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
) -> torch.Tensor:
    """Norm + RoPE + FP4 quantize + c-pool store in one vendored kernel.

    ``cache`` is the compressed pool's ``(pages, block, 288)`` uint8 view with
    ``block`` = the pool's physical page rows; ``slots`` are int32 flat token
    positions with -1 skipped, matching ``store_flashmla_kv``. ``cossin`` is
    the rope helper's ``[max_pos, rope_dim]`` fp32 half-split table. Returns
    the post-norm pre-RoPE bf16 latent for the index step.
    """
    transform = _compress_tail_transform(
        values.shape[-1],
        cossin.shape[1],
        eps,
        cache.shape[1],
        "int32" if positions.dtype == torch.int32 else "int64",
    )
    latent = torch.empty_like(values)
    transform(
        x=values,
        weight=weight,
        positions=positions,
        cossin=cossin,
        sin=None,
        out_bf16=latent,
        out_quant=None,
        out_sf=None,
        kv_cache=cache,
        slot_mapping=slots.to(torch.int32).contiguous(),
    )
    return latent
