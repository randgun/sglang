# SPDX-License-Identifier: Apache-2.0
"""Rank-local C2 compression and replicated circular state on zigzag CP."""

from dataclasses import dataclass
from itertools import accumulate

import torch
import torch.nn.functional as F

from sglang.srt.utils.device import async_h2d


@dataclass
class C2CPPlan:
    cu: torch.Tensor
    lengths: torch.Tensor
    starts: torch.Tensor
    banks: torch.Tensor
    local_rows: int
    local_groups: int
    total_groups: int
    kv_send_rows: int
    tail_send_rows: int
    kv_restore: torch.Tensor
    tail_source: torch.Tensor
    tail_restore: torch.Tensor
    tail_requests: torch.Tensor
    tail_ring_slots: torch.Tensor


def build_c2_cp_plan(
    lengths_cpu, prefixes_cpu, splits, local_order, cp_size, rank, ring_size, device
):
    """Plan identifies split ownership from identical host metadata on each rank."""
    width = 2 * cp_size
    if len(lengths_cpu) != len(prefixes_cpu) or len(splits) != len(lengths_cpu) * width:
        return None
    starts = []
    lengths = []
    for request, (length, prefix) in enumerate(zip(lengths_cpu, prefixes_cpu)):
        pieces = splits[request * width : (request + 1) * width]
        if sum(pieces) != length or length <= 0 or prefix < 0 or prefix % 2:
            return None
        start = prefix
        for count in pieces:
            if count and start % 2:
                return None  # A pair crosses CP ranks inside this chunk.
            starts.append(start)
            lengths.append(count)
            start += count

    groups = [count // 2 for count in lengths]
    orders = [
        list(range(r, len(splits), width))
        + list(range(width - r - 1, len(splits), width))
        for r in range(cp_size)
    ]
    if tuple(orders[rank]) != tuple(local_order):
        return None
    orders = [[i for i in order if lengths[i] > 0] for order in orders]
    groups_by_rank = [sum(groups[i] for i in order) for order in orders]
    # All ranks agree before any collective. Use the ordinary path for an empty
    # shard rather than invoking a compressor with an empty sequence.
    if not min(groups_by_rank, default=0):
        return None
    kv_send_rows = max(groups_by_rank)
    kv_ranges = {}
    tail_by_rank = [[] for _ in range(cp_size)]
    for owner, order in enumerate(orders):
        offset = owner * kv_send_rows
        for bank, i in enumerate(order):
            kv_ranges[i] = range(offset, offset + groups[i])
            offset += groups[i]
            req = i // width
            end = prefixes_cpu[req] + lengths_cpu[req]
            for pos in range(max(starts[i], end - ring_size), starts[i] + lengths[i]):
                tail_by_rank[owner].append(
                    (bank * ring_size + pos % ring_size, req, pos % ring_size)
                )
    tail_send_rows = max(map(len, tail_by_rank), default=0)
    tail_restore, tail_requests, tail_ring_slots = [], [], []
    for owner, entries in enumerate(tail_by_rank):
        for j, (_, req, slot) in enumerate(entries):
            tail_restore.append(owner * tail_send_rows + j)
            tail_requests.append(req)
            tail_ring_slots.append(slot)

    order = orders[rank]
    local_lengths = [lengths[i] for i in order]
    kv_restore = [j for i in range(len(splits)) for j in kv_ranges.get(i, ())]

    def i32(seq):
        return async_h2d(seq, dtype=torch.int32, device=device)

    def idx(seq):
        return async_h2d(seq, dtype=torch.long, device=device)

    return C2CPPlan(
        cu=i32([0, *accumulate(local_lengths)]),
        lengths=i32(local_lengths),
        starts=i32([starts[i] for i in order]),
        banks=i32(list(range(len(order)))),
        local_rows=sum(local_lengths),
        local_groups=groups_by_rank[rank],
        total_groups=len(kv_restore),
        kv_send_rows=kv_send_rows,
        tail_send_rows=tail_send_rows,
        kv_restore=idx(kv_restore),
        tail_source=idx([row for row, _, _ in tail_by_rank[rank]]),
        tail_restore=idx(tail_restore),
        tail_requests=idx(tail_requests),
        tail_ring_slots=idx(tail_ring_slots),
    )


def _gather_rows(tensor, rows, group, label):
    if tensor.shape[0] < rows:
        tensor = F.pad(tensor, (0, 0, 0, rows - tensor.shape[0]))
    result = tensor.new_empty((rows * group.world_size, tensor.shape[1]))
    with torch.profiler.record_function(f"dsv41.cp_c2.{label} bytes={tensor.nbytes}"):
        group.all_gather_into_tensor(result, tensor)
    return result


def _compress_local(x, wkv, wgate, state, plan, compressor):
    width = state.shape[2]
    ring = state.shape[1]
    scratch = state.new_empty((plan.banks.numel(), ring, width))
    with torch.profiler.record_function("dsv41.cp_c2.local_compress"):
        kv = compressor(
            x=x[: plan.local_rows].contiguous(),
            wkv=wkv,
            wgate=wgate,
            seqused=plan.lengths,
            start_pos=plan.starts,
            cmp_ratio=2,
            cu_seqlens=plan.cu,
            state_cache=scratch,
            state_block_table=plan.banks,
        )
    tail = scratch.view(-1, width).index_select(0, plan.tail_source)
    return kv[: plan.local_groups], tail


def compress_c2_cp(x, wkv, wgate, state, bank_ids, plan, group, compressor):
    kv, tail = _compress_local(x, wkv, wgate, state, plan, compressor)
    all_kv = _gather_rows(kv, plan.kv_send_rows, group, "kv_gather")
    all_tail = _gather_rows(tail, plan.tail_send_rows, group, "tail_gather")
    with torch.profiler.record_function("dsv41.cp_c2.restore_state"):
        real_banks = bank_ids.index_select(0, plan.tail_requests).long()
        destinations = real_banks * state.shape[1] + plan.tail_ring_slots
        state.view(-1, state.shape[2]).index_copy_(
            0, destinations, all_tail.index_select(0, plan.tail_restore)
        )
        return all_kv.index_select(0, plan.kv_restore)
