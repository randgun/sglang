"""Prefetch Engram rows from each request's freshly computed hashes onto a dedicated HCCL group."""

from collections import Counter
import torch
import torch.distributed as dist
from engram_columns import pack_ids, unpack_rows


def install(scheduler):
    from sglang.srt.layers.dp_attention import get_dp_global_num_tokens
    from sglang.srt.runtime_context import get_parallel

    par = get_parallel()
    assert (
        par.attn_cp_size == 1
        and par.attn_dp_size == par.tp_size == dist.get_world_size() == 8
    )
    assert par.tp_rank == par.attn_dp_rank == dist.get_rank()
    model = scheduler.tp_worker.model_runner.model.model
    tables = [layer.engram for layer in model.layers if layer.engram is not None]
    assert len(tables) == 2
    # Every rank issues both exchanges in the hasher callback before later TP ops.
    # The original TP communicator is already active on every rank.
    comm = par.tp_group.device_group
    side = torch.npu.Stream()
    stats = {t.layer_hash_index: Counter() for t in tables}
    pending = {}

    def enable(batch):
        sizes = get_dp_global_num_tokens()
        return (
            batch.forward_mode.is_extend_without_speculative()
            and sizes is not None
            and len(sizes) == 8
            and min(sizes) > 0
            and min(sizes) == max(sizes)
            and batch.engram_staged_rows is None
        )

    original_hash = model.engram_hasher.forward

    def hash_and_prefetch(ids, batch):
        hashes = original_hash(ids, batch)
        if not enable(batch):
            return hashes
        assert not pending, "previous batch has unconsumed prefetches"
        n, levels, cols = hashes.shape
        assert (n, levels, cols) == (get_dp_global_num_tokens()[0], 2, 24)
        side.wait_stream(torch.npu.current_stream())
        hashes.record_stream(side)
        with torch.npu.stream(side):
            for module in tables:
                idx = module.layer_hash_index
                table = module.embed
                assert table.host_table is None and table._cols_per_rank == cols // 8
                source = hashes[:, idx]
                packed = pack_ids(source, 8)
                received = torch.empty_like(packed)
                dist.all_to_all_single(received, packed, group=comm)
                # This path only handles tensors produced by the model's own hash:
                # hash = (rolling_hash % column_prime) + column_start.
                lookup = table._owned_rows(received.reshape(8 * n, cols // 8)).reshape(
                    8, n, cols // 8, table.dim
                )
                exchanged = torch.empty_like(lookup)
                dist.all_to_all_single(exchanged, lookup, group=comm)
                result = unpack_rows(exchanged) + 0.0
                event = torch.npu.Event()
                event.record(side)
                pending[idx] = (batch, source, result, event)
        return hashes

    model.engram_hasher.forward = hash_and_prefetch

    def attach(module):
        original = module.embed_rows
        idx = module.layer_hash_index

        def consume(ids, batch, cp_all_tokens):
            if idx not in pending:
                return original(ids, batch, cp_all_tokens)
            owner, source, result, event = pending.pop(idx)
            assert (
                owner is batch
                and not cp_all_tokens
                and source.data_ptr() == ids.data_ptr()
            )
            assert source.shape == ids.shape and source.stride() == ids.stride()
            main = torch.npu.current_stream()
            main.wait_event(event)
            result.record_stream(main)
            counter = stats[idx]
            if counter["checks"] < 2:
                ref = original(ids, batch, cp_all_tokens)
                assert torch.equal(result.view(torch.int16), ref.view(torch.int16)), (
                    "prefetch changed Engram rows"
                )
                counter["checks"] += 1
            counter["hits"] += 1
            return result

        module.embed_rows = consume

    for module in tables:
        attach(module)
    return stats
