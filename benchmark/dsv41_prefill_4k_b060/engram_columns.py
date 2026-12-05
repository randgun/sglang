"""Exchange sharded Engram hash columns for equally sized DP-attention batches."""

from collections import Counter
import torch
import torch.distributed as dist


def pack_ids(ids, world):
    rows, cols = ids.shape
    return ids.reshape(rows, world, cols // world).transpose(0, 1).contiguous()


def unpack_rows(rows):
    return rows.transpose(0, 1).contiguous().flatten(1, 2)


def install():
    from sglang.srt.layers.engram import EngramEmbedding
    from sglang.srt.layers.dp_attention import get_dp_global_num_tokens
    from sglang.srt.runtime_context import get_parallel

    original = EngramEmbedding._dp_sharded_lookup
    stats = {}

    def lookup(self, indices, forward_batch):
        p = get_parallel()
        sizes = get_dp_global_num_tokens()
        if (
            forward_batch is None
            or not forward_batch.forward_mode.is_extend_without_speculative()
            or self.host_table is not None
            or self._cols_per_rank is None
            or p.attn_cp_size != 1
            or self.tp_size != p.attn_dp_size
            or not sizes
            or len(sizes) != self.tp_size
            or min(sizes) == 0
            or min(sizes) != max(sizes)
        ):
            return original(self, indices, forward_batch)
        n, world, cols = sizes[0], self.tp_size, self._cols_per_rank
        assert p.attn_dp_rank == p.tp_rank and indices.shape == (n, world * cols)
        pg = p.tp_group.device_group
        packed = pack_ids(indices, world)
        recv = torch.empty_like(packed)
        dist.all_to_all_single(recv, packed, group=pg)
        # Padding or an upstream lookup with arbitrary row IDs can cross a column boundary.
        # All ranks collectively choose the reference lookup in that case.
        invalid = (
            ((recv < self.row_start) | (recv >= self.row_start + self.rows)).any().int()
        )
        dist.all_reduce(invalid, op=dist.ReduceOp.MAX, group=pg)
        record = stats.setdefault(self.weight.data_ptr(), Counter())
        if invalid.item():
            record["fallback"] += 1
            return original(self, indices, forward_batch)
        owned = self._owned_rows(recv.view(world * n, cols)).view(
            world, n, cols, self.dim
        )
        returned = torch.empty_like(owned)
        dist.all_to_all_single(returned, owned, group=pg)
        result = unpack_rows(returned)
        if record["checks"] < 2:
            ref = original(self, indices, forward_batch)
            if result.shape != ref.shape or not torch.equal(
                result.view(torch.int16), ref.view(torch.int16)
            ):
                raise RuntimeError("Sharded Engram exchange differs from reference")
            record["checks"] += 1
        record["hits"] += 1
        return result

    EngramEmbedding._dp_sharded_lookup = lookup
    return stats
