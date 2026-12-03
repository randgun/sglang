"""FlashMLA attention KV contract and fused cache operations.

Uses the local migrated Ascend kernels; TileLang and TileKernels are required.
Indexer storage remains owned by SGLang's indexer API.
"""
import torch


def store_flashmla_kv(values, cache, slots):
    from .flashmla_kv_ops.store_kv_cache import store_kv_cache

    # Request-window workspace may be 2D. A single virtual block preserves
    # flattened slot addressing without assuming divisibility by a page size.
    if cache.ndim == 2:
        cache = cache.view(1, cache.shape[0], 1, cache.shape[-1])
    store_kv_cache(values, cache, slots.to(torch.int32).contiguous())


def load_flashmla_kv(cache, selected):
    from .flashmla_kv_ops.load_paged_kv_cache import load_paged_kv_cache

    n = selected.numel()
    if n == 0:
        return torch.empty((0, 512), dtype=torch.bfloat16, device=cache.device)
    # Coalesce adjacent selected rows within a physical page into segments.
    # Metadata is built on device; no list conversion / per-segment host loop.
    # selected is sorted/unique physical token IDs produced by _select_side.
    # Merge only consecutive tokens on the same page: a segment cannot cross
    # a page boundary because the kernel addresses [block,begin:end].
    page_size = cache.shape[1]
    boundary = ((selected[1:] != selected[:-1] + 1)
                | (selected[1:] // page_size != selected[:-1] // page_size))
    # starts/ends index the compact destination list, not the source cache.
    # Their difference is each segment's contiguous token count.
    starts = torch.cat((torch.zeros(1, dtype=torch.int64, device=cache.device),
                        torch.nonzero(boundary, as_tuple=False).flatten() + 1))
    ends = torch.cat((starts[1:], torch.full((1,), n, dtype=torch.int64, device=cache.device)))
    source = selected[starts]
    offset = source % page_size
    # Each int32 row is [physical_block, source_begin, source_end, dst_offset].
    # Example: selected=[65,66,130] at page_size=64 produces
    # [1,1,3,0] and [2,2,3,2]. The output rows keep selected's order.
    segments = torch.stack((source // page_size, offset, offset + ends - starts, starts), -1).int().contiguous()
    # One fused load/dequant kernel reads FP8+UE8M0 or FP4+E4M3 and writes
    # BF16 [N,512]. Attention consumes this temporary; persistent cache is untouched.
    return load_paged_kv_cache(cache, segments, n).bf16_data
