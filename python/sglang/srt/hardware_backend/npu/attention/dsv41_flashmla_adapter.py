"""FlashMLA Ascend V4.1 FlashMLA: 528B SWA and 288B compressed KV only."""
import importlib
import torch


class FlashMLAUnsupported(ValueError):
    pass


class DSV41FlashMLAAdapter:
    def __init__(self, module=None):
        self.module = module

    @torch.no_grad()
    def _flashmla_fixed_forward(self, q, ori_kv, ori_block_table, ori_sparse_indices,
                              ori_topk_length, cu_seqlens_q, sinks, softmax_scale,
                              cmp_kv, cmp_block_table, cmp_sparse_indices, cmp_topk_length):
        """Fixed-shape FlashMLA path: no unique/nonzero/item or BF16 KV staging.

        Mask by the live lengths on device, but schedule the full fixed width.
        This keeps scheduler inputs constant across replay when lengths change.
        Every candidate outside the live prefix is -1; FlashMLA skips it.
        Prefill also uses the quantized sparse Decode API, one Q per batch item.
        It trades full-width scheduling for eliminating gather/dequant/concat.
        """
        if self.module is None:
            self.module = importlib.import_module("flash_mla")
        requests = torch.bucketize(torch.arange(q.shape[0], device=q.device),
                                   cu_seqlens_q[1:], right=True)

        def physical(cache, table, indices, lengths):
            logical = indices[:, 0].long()
            page_size = cache.shape[1]
            page = logical.clamp_min(0) // page_size
            valid = ((logical >= 0) & (page < table.shape[1])
                     & (requests[:, None] < table.shape[0]))
            if lengths is not None:
                valid = valid & (torch.arange(logical.shape[1], device=q.device)[None]
                                 < lengths.reshape(-1, 1))
            block = table[requests.clamp_max(table.shape[0] - 1)[:, None],
                          page.clamp_max(table.shape[1] - 1)].long()
            valid = valid & (block >= 0) & (block < cache.shape[0])
            mapped = torch.where(valid, block * page_size + logical % page_size, -1).int()
            # Keep holes in place. No prefix compaction is required because
            # topk_length=None schedules all columns and -1 masks every hole.
            padding = (-mapped.shape[1]) % 64
            if padding:
                mapped = torch.nn.functional.pad(mapped, (0, padding), value=-1)
            return mapped[:, None], valid.any(-1)

        indices, live = physical(ori_kv, ori_block_table, ori_sparse_indices, ori_topk_length)
        extra = None
        if cmp_kv is not None:
            extra, extra_live = physical(cmp_kv, cmp_block_table, cmp_sparse_indices, cmp_topk_length)
            live = live | extra_live
        # Metadata is keyed by all geometry used by FlashMLA's scheduler.
        # Lengths are deliberately None; changing live masks cannot stale it.
        key = (q.device, tuple(q.shape), tuple(ori_kv.shape), tuple(indices.shape),
               None if cmp_kv is None else tuple(cmp_kv.shape),
               None if extra is None else tuple(extra.shape))
        if not hasattr(self, "_fixed_metadata"):
            self._fixed_metadata = {}
        if key not in self._fixed_metadata:
            self._fixed_metadata[key], _ = self.module.get_mla_metadata()
        output, _ = self.module.flash_mla_with_kvcache(
            q=q[:, None].contiguous(), k_cache=ori_kv,
            block_table=None, cache_seqlens=None, head_dim_v=512,
            tile_scheduler_metadata=self._fixed_metadata[key], softmax_scale=softmax_scale,
            causal=False, is_fp8_kvcache=True, indices=indices, attn_sink=sinks,
            topk_length=None, extra_k_cache=cmp_kv, extra_indices_in_kvcache=extra,
            extra_topk_length=None, enable_batch_invariant=True,
        )
        return output[:, 0].masked_fill(~live[:, None, None], 0)

    @torch.no_grad()
    def forward(self, q, *, prefill, ori_kv, ori_block_table, ori_sparse_indices,
                ori_topk_length, cu_seqlens_q, sinks, softmax_scale,
                cmp_kv=None, cmp_block_table=None, cmp_sparse_indices=None,
                cmp_topk_length=None):
        # All modes share the FlashMLA paged kernel. No legacy conversion,
        # BF16 staging or DSL fallback is permitted for this cache contract.
        if q.ndim != 3 or q.dtype != torch.bfloat16 or q.shape[1] not in (64, 128) or q.shape[2] != 512:
            raise FlashMLAUnsupported("expected BF16 Q [T,64|128,512]")
        if ori_kv.dtype != torch.uint8 or ori_kv.ndim != 4 or ori_kv.shape[2:] != (1,528):
            raise FlashMLAUnsupported("expected FlashMLA SWA cache [P,S,1,528] uint8")
        if cmp_kv is not None and (cmp_kv.dtype != torch.uint8 or cmp_kv.ndim != 4 or cmp_kv.shape[2:] != (1,288)):
            raise FlashMLAUnsupported("expected FlashMLA compressed cache [P,S,1,288] uint8")
        return self._flashmla_fixed_forward(
            q, ori_kv, ori_block_table, ori_sparse_indices, ori_topk_length,
            cu_seqlens_q, sinks, softmax_scale, cmp_kv, cmp_block_table,
            cmp_sparse_indices, cmp_topk_length)
