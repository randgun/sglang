"""Parity test for the fused DSpark draft metadata glue kernel.

Compares ``build_draft_metadata`` against the eager PyTorch formulas it
replaces (window indices/lengths, compressed top-k lengths, draft sparse
positions, ring slots, page-table seed, shared seq scalars and the ratio-row
stable compaction).
"""

import unittest

import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-a-test-npu")

try:  # pragma: no cover - import guard for CPU-only hosts
    import torch_npu  # noqa: F401

    _HAS_NPU = torch.npu.is_available()
except Exception:  # pragma: no cover
    _HAS_NPU = False


def _reference(
    *,
    positions,
    seq_lens,
    final_lens,
    req_pool,
    valid_from,
    floor,
    block,
    window,
    topk,
    index_topk,
    ratios,
    ring,
    ring_pages,
    page_size,
    logical_pages,
    raw_bs,
    raw_out_loc,
    out_loc_count,
    cycle_state,
    physical=False,
):
    t = int(positions.numel())
    bs = int(seq_lens.numel())
    device = positions.device
    live = final_lens > block
    live_mask = live.repeat_interleave(block)

    win_idx = torch.full((t, 1, topk), -1, dtype=torch.int32, device=device)
    win_len = torch.zeros((t, 1), dtype=torch.int32, device=device)
    cmp_len = {}
    for ratio in ratios:
        cmp_len[ratio] = torch.zeros((t, 1), dtype=torch.int32, device=device)

    sparse = torch.full((t, 1, window + block), -1, dtype=torch.int32, device=device)
    sparse_len = torch.zeros((t, 1), dtype=torch.int32, device=device)
    swa_loc = torch.zeros(t, dtype=torch.int64, device=device)
    start_pos = torch.zeros(bs, dtype=torch.int32, device=device)
    seqused = torch.zeros(bs, dtype=torch.int32, device=device)
    actual_kv = torch.zeros(bs, dtype=torch.int32, device=device)
    page_table = torch.zeros((bs, logical_pages), dtype=torch.int32, device=device)

    offs = torch.arange(topk, device=device)
    for row in range(t):
        req = row // block
        pos = int(positions[row])
        is_live = bool(live[req])
        valid_len = min(pos + 1, topk)
        window_start = pos - valid_len + 1
        if floor is not None:
            window_start = max(window_start, int(floor[row]))
            valid_len = max(pos - window_start + 1, 0)
        if not is_live:
            valid_len = 0
        ids = torch.where(offs < valid_len, window_start + offs, -1)
        win_idx[row, 0] = ids.to(torch.int32)
        win_len[row, 0] = valid_len
        for ratio in ratios:
            lens = min((pos + 1) // ratio, index_topk)
            cmp_len[ratio][row, 0] = lens if is_live else 0
        swa_loc[row] = int(req_pool[req]) * ring + pos % ring

    for req in range(bs):
        start_pos[req] = seq_lens[req]
        seqused[req] = block if live[req] else 0
        actual_kv[req] = max(
            int(final_lens[req]) if live[req] else int(seq_lens[req]), 1
        )
        if cycle_state is not None:
            cycle_state[req] = req_pool[req]
        if req < raw_bs:
            q = torch.arange(logical_pages, device=device)
            page_table[req] = (int(req_pool[req]) * ring_pages + q % ring_pages).to(
                torch.int32
            )

    for req in range(raw_bs):
        prefix = int(seq_lens[req])
        start = max(prefix - window, 0)
        if valid_from is not None:
            start = max(start, int(valid_from[int(req_pool[req])]))
        window_len = max(prefix - start, 0)
        length = window_len + block if prefix > 0 else 0
        row = torch.full((window + block,), -1, dtype=torch.int32, device=device)
        for col in range(window + block):
            if col < window_len:
                row[col] = start + col
            elif col < length:
                row[col] = prefix + col - window_len
        if physical:
            # 528B: resolve each logical position through the ring page table.
            prow = torch.full_like(row, -1)
            for col in range(window + block):
                if col < length:
                    posv = int(row[col])
                    lp = posv // page_size
                    if 0 <= lp < logical_pages:
                        pg = int(page_table[req, lp])
                        prow[col] = pg * page_size + posv % page_size
            row = prow
        for j in range(block):
            sparse[req * block + j, 0] = row
            sparse_len[req * block + j, 0] = length
    if not physical:
        for row in range(raw_bs * block, t):
            sparse[row, 0, 0] = 0

    ratio_rows = {}
    for ratio in ratios:
        n = t
        dst = min(n, n // ratio + bs)
        pos_dst = torch.zeros(dst, dtype=torch.int64, device=device)
        loc_dst = torch.full((dst,), -1, dtype=torch.int32, device=device)
        if ratio == 1:
            keep = (raw_out_loc[:n] >= page_size) & live_mask
            pos_dst.copy_(torch.where(keep, positions, torch.zeros_like(positions)))
            loc_dst.copy_(
                torch.where(keep, raw_out_loc[:n], torch.full_like(raw_out_loc[:n], -1))
            )
        else:
            keep = (
                ((positions % ratio) == (ratio - 1))
                & (raw_out_loc[:n] >= page_size)
                & live_mask
            )
            values = (positions // ratio) * ratio
            slots = raw_out_loc[:n] // ratio
            kept = int(keep.sum())
            pos_dst[:kept] = values[keep]
            loc_dst[:kept] = slots[keep].to(torch.int32)
        ratio_rows[ratio] = (pos_dst, loc_dst)

    return {
        "live_mask": live_mask,
        "win_idx": win_idx,
        "win_len": win_len,
        "cmp_len": cmp_len,
        "sparse": sparse,
        "sparse_len": sparse_len,
        "swa_loc": swa_loc,
        "start_pos": start_pos,
        "seqused": seqused,
        "actual_kv": actual_kv,
        "page_table": page_table,
        "ratio_rows": ratio_rows,
    }


@unittest.skipUnless(_HAS_NPU, "NPU required")
class TestDraftMetadataGlue(unittest.TestCase):
    def test_matches_torch_reference(self):
        from sglang.kernels.ops.speculative.dspark.draft_metadata_glue import (
            build_draft_metadata,
        )

        device = "npu"
        bs, block, window, topk, index_topk = 4, 4, 8, 8, 16
        ratios = [2]
        ring, page_size, logical_pages = 64, 16, 8
        ring_pages = ring // page_size
        raw_bs = 3
        t = bs * block

        torch.manual_seed(0)
        seq_lens = torch.tensor([0, 3, 12, 20], dtype=torch.int32, device=device)
        final_lens = seq_lens + block
        positions = torch.arange(t, dtype=torch.int64, device=device) % 7
        req_pool = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=device)
        valid_from = torch.tensor([0, 0, 2, 10], dtype=torch.int32, device=device)
        floor = None
        cycle_state = torch.zeros(bs, dtype=torch.int32, device=device)
        raw_out_loc = torch.arange(t, dtype=torch.int64, device=device) * 2 + 16

        live_mask = torch.zeros(t, dtype=torch.bool, device=device)
        win_idx = torch.zeros((t, 1, topk), dtype=torch.int32, device=device)
        win_len = torch.zeros((t, 1), dtype=torch.int32, device=device)
        cmp_buf = torch.zeros((t, 1), dtype=torch.int32, device=device)
        sparse = torch.zeros((t, 1, window + block), dtype=torch.int32, device=device)
        sparse_len = torch.zeros((t, 1), dtype=torch.int32, device=device)
        swa_loc = torch.zeros(t, dtype=torch.int64, device=device)
        start_pos = torch.zeros(bs, dtype=torch.int32, device=device)
        seqused = torch.zeros(bs, dtype=torch.int32, device=device)
        actual_kv = torch.zeros(bs, dtype=torch.int32, device=device)
        page_table = torch.zeros((bs, logical_pages), dtype=torch.int32, device=device)
        pos_dst = torch.zeros(min(t, t // 2 + bs), dtype=torch.int64, device=device)
        loc_dst = torch.zeros_like(pos_dst, dtype=torch.int32)

        build_draft_metadata(
            positions=positions,
            seq_lens=seq_lens,
            final_lens=final_lens,
            req_pool=req_pool,
            valid_from=valid_from,
            floor=floor,
            cycle_state=cycle_state,
            start_pos=start_pos,
            seqused=seqused,
            actual_kv=actual_kv,
            live_mask=live_mask,
            win_indices=win_idx,
            win_lengths=win_len,
            cmp_lengths=[cmp_buf],
            ratios=ratios,
            sparse_indices=sparse,
            sparse_lengths=sparse_len,
            swa_loc=swa_loc,
            page_table=page_table,
            raw_rows=raw_bs * block,
            raw_req=raw_bs,
            window=window,
            draft_width=block,
            index_topk=index_topk,
            ring=ring,
            ring_pages=ring_pages,
            page_size=page_size,
            raw_out_loc=raw_out_loc,
            out_loc_count=t,
            ratio_rows=[(2, pos_dst, loc_dst, True)],
        )

        ref = _reference(
            positions=positions,
            seq_lens=seq_lens,
            final_lens=final_lens,
            req_pool=req_pool,
            valid_from=valid_from,
            floor=floor,
            block=block,
            window=window,
            topk=topk,
            index_topk=index_topk,
            ratios=ratios,
            ring=ring,
            ring_pages=ring_pages,
            page_size=page_size,
            logical_pages=logical_pages,
            raw_bs=raw_bs,
            raw_out_loc=raw_out_loc,
            out_loc_count=t,
            cycle_state=None,
        )

        torch.testing.assert_close(live_mask, ref["live_mask"])
        torch.testing.assert_close(win_idx, ref["win_idx"])
        torch.testing.assert_close(win_len, ref["win_len"])
        torch.testing.assert_close(cmp_buf, ref["cmp_len"][2])
        torch.testing.assert_close(sparse, ref["sparse"])
        torch.testing.assert_close(sparse_len, ref["sparse_len"])
        torch.testing.assert_close(swa_loc, ref["swa_loc"])
        torch.testing.assert_close(start_pos, ref["start_pos"])
        torch.testing.assert_close(seqused, ref["seqused"])
        torch.testing.assert_close(actual_kv, ref["actual_kv"])
        torch.testing.assert_close(page_table, ref["page_table"])
        torch.testing.assert_close(pos_dst, ref["ratio_rows"][2][0])
        torch.testing.assert_close(loc_dst, ref["ratio_rows"][2][1])

    def test_matches_528b_physical_slots(self):
        """528B: the fused seed + build_draft_swa_slots must match torch."""
        from sglang.kernels.ops.speculative.dspark.draft_metadata_glue import (
            build_draft_metadata,
        )
        from sglang.srt.hardware_backend.npu.dsv4.draft_swa_indices import (
            build_draft_swa_slots,
        )

        device = "npu"
        bs, block, window, topk, index_topk = 4, 4, 8, 8, 16
        ring, page_size, logical_pages = 64, 16, 8
        ring_pages = ring // page_size
        raw_bs = 3
        t = bs * block

        seq_lens = torch.tensor([0, 3, 12, 20], dtype=torch.int32, device=device)
        final_lens = seq_lens + block
        positions = torch.arange(t, dtype=torch.int64, device=device) % 7
        req_pool = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=device)
        valid_from = torch.tensor([0, 0, 2, 10], dtype=torch.int32, device=device)
        cycle_state = torch.zeros(bs, dtype=torch.int32, device=device)
        raw_out_loc = torch.arange(t, dtype=torch.int64, device=device) * 2 + 16

        live_mask = torch.zeros(t, dtype=torch.bool, device=device)
        win_idx = torch.zeros((t, 1, topk), dtype=torch.int32, device=device)
        win_len = torch.zeros((t, 1), dtype=torch.int32, device=device)
        cmp_buf = torch.zeros((t, 1), dtype=torch.int32, device=device)
        sparse = torch.zeros((t, 1, window + block), dtype=torch.int32, device=device)
        sparse_len = torch.zeros((t, 1), dtype=torch.int32, device=device)
        swa_loc = torch.zeros(t, dtype=torch.int64, device=device)
        start_pos = torch.zeros(bs, dtype=torch.int32, device=device)
        seqused = torch.zeros(bs, dtype=torch.int32, device=device)
        actual_kv = torch.zeros(bs, dtype=torch.int32, device=device)
        page_table = torch.zeros((bs, logical_pages), dtype=torch.int32, device=device)
        pos_dst = torch.zeros(min(t, t // 2 + bs), dtype=torch.int64, device=device)
        loc_dst = torch.zeros_like(pos_dst, dtype=torch.int32)

        build_draft_metadata(
            positions=positions,
            seq_lens=seq_lens,
            final_lens=final_lens,
            req_pool=req_pool,
            valid_from=valid_from,
            floor=None,
            cycle_state=cycle_state,
            start_pos=start_pos,
            seqused=seqused,
            actual_kv=actual_kv,
            live_mask=live_mask,
            win_indices=win_idx,
            win_lengths=win_len,
            cmp_lengths=[cmp_buf],
            ratios=[2],
            sparse_indices=sparse,
            sparse_lengths=sparse_len,
            swa_loc=swa_loc,
            page_table=page_table,
            raw_rows=raw_bs * block,
            raw_req=raw_bs,
            window=window,
            draft_width=block,
            index_topk=index_topk,
            ring=ring,
            ring_pages=ring_pages,
            page_size=page_size,
            raw_out_loc=raw_out_loc,
            out_loc_count=t,
            ratio_rows=[(2, pos_dst, loc_dst, True)],
            sparse_physical=True,
        )
        build_draft_swa_slots(
            seq_lens[:raw_bs],
            req_pool[:raw_bs],
            valid_from,
            page_table,
            sparse,
            sparse_len,
            window=window,
            draft_width=block,
            page_size=page_size,
        )

        ref = _reference(
            positions=positions,
            seq_lens=seq_lens,
            final_lens=final_lens,
            req_pool=req_pool,
            valid_from=valid_from,
            floor=None,
            block=block,
            window=window,
            topk=topk,
            index_topk=index_topk,
            ratios=[2],
            ring=ring,
            ring_pages=ring_pages,
            page_size=page_size,
            logical_pages=logical_pages,
            raw_bs=raw_bs,
            raw_out_loc=raw_out_loc,
            out_loc_count=t,
            cycle_state=None,
            physical=True,
        )

        torch.testing.assert_close(sparse, ref["sparse"])
        torch.testing.assert_close(sparse_len, ref["sparse_len"])
        torch.testing.assert_close(page_table, ref["page_table"])

    def test_captures_and_replays(self):
        """The fused launch must be recordable in an aclgraph and replay it."""
        from sglang.kernels.ops.speculative.dspark.draft_metadata_glue import (
            build_draft_metadata,
        )

        device = "npu"
        bs, block, window, topk, index_topk = 4, 4, 8, 8, 16
        ring, page_size, logical_pages = 64, 16, 8
        ring_pages = ring // page_size
        raw_bs = 3
        t = bs * block

        seq_lens = torch.tensor([0, 3, 12, 20], dtype=torch.int32, device=device)
        final_lens = seq_lens + block
        positions = torch.arange(t, dtype=torch.int64, device=device) % 7
        req_pool = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=device)
        valid_from = torch.tensor([0, 0, 2, 10], dtype=torch.int32, device=device)
        cycle_state = torch.zeros(bs, dtype=torch.int32, device=device)
        raw_out_loc = torch.arange(t, dtype=torch.int64, device=device) * 2 + 16

        live_mask = torch.zeros(t, dtype=torch.bool, device=device)
        win_idx = torch.zeros((t, 1, topk), dtype=torch.int32, device=device)
        win_len = torch.zeros((t, 1), dtype=torch.int32, device=device)
        cmp_buf = torch.zeros((t, 1), dtype=torch.int32, device=device)
        sparse = torch.zeros((t, 1, window + block), dtype=torch.int32, device=device)
        sparse_len = torch.zeros((t, 1), dtype=torch.int32, device=device)
        swa_loc = torch.zeros(t, dtype=torch.int64, device=device)
        start_pos = torch.zeros(bs, dtype=torch.int32, device=device)
        seqused = torch.zeros(bs, dtype=torch.int32, device=device)
        actual_kv = torch.zeros(bs, dtype=torch.int32, device=device)
        page_table = torch.zeros((bs, logical_pages), dtype=torch.int32, device=device)
        pos_dst = torch.zeros(min(t, t // 2 + bs), dtype=torch.int64, device=device)
        loc_dst = torch.zeros_like(pos_dst, dtype=torch.int32)

        def run():
            build_draft_metadata(
                positions=positions,
                seq_lens=seq_lens,
                final_lens=final_lens,
                req_pool=req_pool,
                valid_from=valid_from,
                floor=None,
                cycle_state=cycle_state,
                start_pos=start_pos,
                seqused=seqused,
                actual_kv=actual_kv,
                live_mask=live_mask,
                win_indices=win_idx,
                win_lengths=win_len,
                cmp_lengths=[cmp_buf],
                ratios=[2],
                sparse_indices=sparse,
                sparse_lengths=sparse_len,
                swa_loc=swa_loc,
                page_table=page_table,
                raw_rows=raw_bs * block,
                raw_req=raw_bs,
                window=window,
                draft_width=block,
                index_topk=index_topk,
                ring=ring,
                ring_pages=ring_pages,
                page_size=page_size,
                raw_out_loc=raw_out_loc,
                out_loc_count=t,
                ratio_rows=[(2, pos_dst, loc_dst, True)],
            )

        ref = _reference(
            positions=positions,
            seq_lens=seq_lens,
            final_lens=final_lens,
            req_pool=req_pool,
            valid_from=valid_from,
            floor=None,
            block=block,
            window=window,
            topk=topk,
            index_topk=index_topk,
            ratios=[2],
            ring=ring,
            ring_pages=ring_pages,
            page_size=page_size,
            logical_pages=logical_pages,
            raw_bs=raw_bs,
            raw_out_loc=raw_out_loc,
            out_loc_count=t,
            cycle_state=None,
        )

        # Warm up (JIT compile) outside capture, then record one replay.
        run()
        run()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        stream = torch.npu.Stream()
        with torch.npu.graph(graph, stream=stream):
            run()
        torch.npu.synchronize()

        # Scrub every output, replay the graph, and require the captured launch
        # to rebuild it.
        for buf in (
            win_idx,
            win_len,
            cmp_buf,
            sparse,
            sparse_len,
            swa_loc,
            start_pos,
            seqused,
            actual_kv,
            page_table,
            pos_dst,
            loc_dst,
        ):
            buf.zero_()
        live_mask.zero_()
        graph.replay()
        torch.npu.synchronize()

        torch.testing.assert_close(live_mask, ref["live_mask"])
        torch.testing.assert_close(win_idx, ref["win_idx"])
        torch.testing.assert_close(win_len, ref["win_len"])
        torch.testing.assert_close(cmp_buf, ref["cmp_len"][2])
        torch.testing.assert_close(sparse, ref["sparse"])
        torch.testing.assert_close(sparse_len, ref["sparse_len"])
        torch.testing.assert_close(swa_loc, ref["swa_loc"])
        torch.testing.assert_close(start_pos, ref["start_pos"])
        torch.testing.assert_close(seqused, ref["seqused"])
        torch.testing.assert_close(actual_kv, ref["actual_kv"])
        torch.testing.assert_close(page_table, ref["page_table"])
        torch.testing.assert_close(pos_dst, ref["ratio_rows"][2][0])
        torch.testing.assert_close(loc_dst, ref["ratio_rows"][2][1])


if __name__ == "__main__":
    unittest.main()
