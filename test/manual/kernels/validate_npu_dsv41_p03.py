"""Validate the P03 A5 MQA kernels, graph replay, and latency without model weights.

Run from the repository root after installing SGLang, DeepGEMM-Ascend v0.1.6,
DeepSelect's Ascend backend, and the matching torch_npu/CANN environment::

    python test/manual/kernels/validate_npu_dsv41_p03.py --output /tmp/p03.json
    python test/manual/kernels/validate_npu_dsv41_p03.py \
        --context 131072 --sample-rows 2 --benchmark --output /tmp/p03-long.json

The test directly calls the optimized public kernel API. Missing NPU/native
dependencies fail the run. Timings cover the indexer kernels and metadata only;
serving throughput and the CANN QLI baseline require a separate model run.
Use ``--device cpu`` to exercise the fixtures and CPU helper contracts; native
MQA, graph replay and timings are recorded as not run in this mode.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path

import torch


def unpack_fp4(data: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Independent E2M1/E8M0 reference, evaluated on the CPU in float32."""
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    codes = torch.stack((data & 15, data >> 4), dim=-1).flatten(-2).long()
    values = lut[codes & 7] * torch.where((codes & 8) != 0, -1.0, 1.0)
    scale = torch.pow(2.0, scales.float() - 127).repeat_interleave(32, dim=-1)
    return values * scale


def pack_pages(data: torch.Tensor, scales: torch.Tensor, blocked: bool):
    """Construct native byte layouts without calling the production writer."""
    pages, rows, _ = data.shape
    if blocked:
        assert rows == 64
        data = data.view(pages, rows, 2, 32).permute(0, 2, 1, 3).contiguous()
        scales = scales.view(pages, 4, 16, 2, 2).permute(0, 1, 3, 2, 4)
    return torch.cat((data.reshape(pages, -1), scales.reshape(pages, -1)), 1).view(
        pages, rows, 1, 68
    )


@dataclass
class Fixture:
    batch: int
    width: int
    context: int
    ratio: int
    heads: int
    seed: int

    def __post_init__(self):
        self.page_size = 128 // self.ratio
        self.rows = self.batch * self.width
        self.columns = math.ceil(self.context / self.ratio / self.page_size)
        self.num_pages = self.batch * self.columns + 1
        self.generator = torch.Generator().manual_seed(self.seed)
        self.q = torch.randint(
            0,
            256,
            (self.rows, self.heads, 64),
            dtype=torch.uint8,
            generator=self.generator,
        )
        self.q_scale = torch.randint(
            123,
            128,
            (self.rows, self.heads, 4),
            dtype=torch.uint8,
            generator=self.generator,
        )
        self.weights = (
            torch.rand(self.rows, self.heads, generator=self.generator) / self.heads
        ).to(torch.bfloat16)
        self.k = torch.randint(
            0,
            256,
            (self.num_pages, self.page_size, 64),
            dtype=torch.uint8,
            generator=self.generator,
        )
        self.k_scale = torch.randint(
            123,
            128,
            (self.num_pages, self.page_size, 4),
            dtype=torch.uint8,
            generator=self.generator,
        )
        # Include an empty request, variable query counts, short histories,
        # invalid slots, and a graph-padded tail in every captured shape.
        self.pages = torch.arange(1, self.num_pages, dtype=torch.int32).view(
            self.batch, self.columns
        )
        self.refresh(0)

    def refresh(self, step):
        counts = [self.width] * self.batch
        counts[step % self.batch] = 0
        if self.width > 1:
            counts[3] = 1 + step % self.width
        self.cu_q = torch.tensor([0] + counts, dtype=torch.int32).cumsum(0).int()
        self.row_owner = torch.repeat_interleave(
            torch.arange(self.batch), torch.tensor(counts)
        )
        self.kv_lens = torch.tensor(
            [
                max(0, self.context - ((request * 13 + step * 19) % 71))
                for request in range(self.batch)
            ],
            dtype=torch.int32,
        )
        self.kv_lens[1] = 0
        self.kv_lens[2] = min(self.context, (5 + step) * self.ratio)
        self.positions = torch.zeros(self.rows, dtype=torch.int64)
        self.slots = torch.full((self.rows,), -1, dtype=torch.int64)
        self.visible = torch.zeros(self.rows, dtype=torch.int32)
        for owner in range(self.batch):
            begin, end = self.cu_q[owner : owner + 2].tolist()
            count = end - begin
            self.positions[begin:end] = (
                self.kv_lens[owner] - count + torch.arange(count)
            )
            self.slots[begin:end] = torch.arange(begin, end) + 1
            self.visible[begin:end] = torch.clamp(
                (self.positions[begin:end] + 1) // self.ratio,
                min=0,
                max=int(self.kv_lens[owner]) // self.ratio,
            ).int()
        if self.row_owner.numel():
            invalid = (self.row_owner == 3).nonzero().flatten()
            self.slots[invalid] = -1
            self.visible[invalid] = 0
            reserved = (self.row_owner == 4).nonzero().flatten()[:1]
            self.slots[reserved] = 0
            self.visible[reserved] = 0
        if step:
            self.pages = self.pages.roll(1, dims=0)
            self.k.bitwise_xor_(13 + step)

    def upload(self, device):
        names = (
            "q",
            "q_scale",
            "weights",
            "kv_lens",
            "cu_q",
            "positions",
            "slots",
            "pages",
        )
        values = {name: getattr(self, name).to(device) for name in names}
        values["combined"] = pack_pages(self.k, self.k_scale, False).to(device)
        if self.ratio == 2:
            values["blocked"] = pack_pages(self.k, self.k_scale, True).to(device)
        return values

    def copy_inputs(self, values):
        for name in ("kv_lens", "cu_q", "positions", "slots", "pages"):
            values[name].copy_(getattr(self, name))
        values["combined"].copy_(pack_pages(self.k, self.k_scale, False))
        if self.ratio == 2:
            values["blocked"].copy_(pack_pages(self.k, self.k_scale, True))

    def reference_scores(self, row):
        visible = int(self.visible[row])
        if not visible:
            return torch.empty(0)
        owner = int(self.row_owner[row])
        page_ids = self.pages[owner, : math.ceil(visible / self.page_size)].long()
        keys = unpack_fp4(self.k[page_ids], self.k_scale[page_ids]).flatten(0, 1)[
            :visible
        ]
        query = unpack_fp4(self.q[row], self.q_scale[row])
        # Chunking caps the temporary heads-by-context matrix on long contexts.
        return torch.cat(
            [
                ((query @ chunk.T).relu() * self.weights[row].float()[:, None]).sum(0)
                for chunk in keys.split(4096)
            ]
        )


def sample_rows(fixture, count):
    rows = (fixture.visible > 0).nonzero().flatten()
    positions = torch.linspace(0, len(rows) - 1, min(count, len(rows))).long()
    return rows[positions].unique().tolist()


def check_selection(indices, scores, eligible, topk, atol, rtol):
    """Compare score thresholds rather than requiring an arbitrary BF16 tie order."""
    live = indices[indices >= 0].long()
    assert (indices[indices < 0] == -1).all(), "invalid top-k padding sentinel"
    count = min(topk, len(eligible))
    assert len(live) == count, (len(live), count)
    assert len(live.unique()) == count, "duplicate top-k indices"
    assert torch.isin(live, eligible).all(), "noncausal or noncandidate index"
    if count:
        threshold = scores[eligible].topk(count).values[-1]
        lower_bound = (
            threshold
            if torch.isinf(threshold)
            else threshold - atol - rtol * threshold.abs()
        )
        assert scores[live].min() >= lower_bound, "top-k missed a higher score"


def assert_outputs(fixture, result, args, sparse_candidates):
    visible, owners, row_pages, dense, published, sparse, blocked = result
    visible, owners, row_pages = visible.cpu(), owners.cpu(), row_pages.cpu()
    torch.testing.assert_close(visible, fixture.visible, rtol=0, atol=0)
    for row in (visible > 0).nonzero().flatten().tolist():
        owner = int(fixture.row_owner[row])
        assert int(owners[row]) == owner
        columns = math.ceil(int(visible[row]) / fixture.page_size)
        torch.testing.assert_close(
            row_pages[row, :columns], fixture.pages[owner, :columns]
        )
    dense, sparse = dense.cpu(), sparse.cpu()
    candidates, lengths = (tensor.cpu() for tensor in published)
    if blocked is not None:
        blocked = blocked.cpu()
    for output in (dense, sparse, blocked):
        if output is not None:
            assert (output[visible == 0] == -1).all(), "padded row selected cache data"
    references = {}
    for row in sample_rows(fixture, args.sample_rows):
        scores = fixture.reference_scores(row)
        references[row] = scores
        eligible = torch.arange(len(scores))
        check_selection(dense[row], scores, eligible, args.topk, args.atol, args.rtol)
        if blocked is not None:
            check_selection(
                blocked[row], scores, eligible, args.topk, args.atol, args.rtol
            )
        block_scores = torch.stack(
            [chunk.max() for chunk in scores.split(args.block_size)]
        ).clamp_max(torch.finfo(torch.bfloat16).max)
        block_scores[-1] = torch.inf
        check_selection(
            candidates[row],
            block_scores,
            torch.arange(len(block_scores)),
            args.candidates,
            args.atol,
            args.rtol,
        )
        chosen = candidates[row][candidates[row] >= 0].long()
        assert int(chosen[-1]) == len(block_scores) - 1, "last block must be selected"
        assert (chosen[1:] > chosen[:-1]).all(), "candidate IDs must be sorted"
        expected_length = sum(
            min(args.block_size, len(scores) - int(b) * args.block_size) for b in chosen
        )
        assert int(lengths[row]) == expected_length
        selected_blocks = sparse_candidates[row]
        eligible = torch.arange(len(scores))
        eligible = eligible[torch.isin(eligible // args.block_size, selected_blocks)]
        check_selection(sparse[row], scores, eligible, args.topk, args.atol, args.rtol)
    return references


def external_candidates(fixture, args, step):
    output = torch.full((fixture.rows, args.candidates), -1, dtype=torch.int32)
    for row, length in enumerate(fixture.visible.tolist()):
        blocks = math.ceil(length / args.block_size)
        count = min(blocks, args.candidates)
        if count:
            # Distinct candidate subsets on replay expose stale FIRST/REUSE KV.
            selected = (torch.arange(count) + step * 3) % blocks
            output[row, :count] = selected.sort().values.int()
    return output


def measure_us(fn, repeats):
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(repeats):
        start, end = (
            torch.npu.Event(enable_timing=True),
            torch.npu.Event(enable_timing=True),
        )
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000)
    return {"median_us": statistics.median(samples), "min_us": min(samples)}


def check_cache_writer(device):
    """Capture selective writes, including page crossings and invalid slots."""
    from sglang.kernels.ops.kvcache.dsv41_npu_index_cache import (
        copy_dsv41_index_to_blocked,
    )

    generator = torch.Generator().manual_seed(17)
    for native_rows in (64, 128):
        pages = 3
        rows = pages * native_rows
        data = torch.randint(
            0, 256, (pages, native_rows, 64), dtype=torch.uint8, generator=generator
        )
        scales = torch.randint(
            123, 128, (pages, native_rows, 4), dtype=torch.uint8, generator=generator
        )
        combined = pack_pages(data, scales, False).to(device)
        blocked = torch.zeros((rows // 64, 64, 1, 68), dtype=torch.uint8, device=device)
        slots = torch.full((7,), -1, dtype=torch.int64, device=device)
        expected_k = torch.zeros(rows, 64, dtype=torch.uint8)
        expected_sf = torch.zeros(rows, 4, dtype=torch.uint8)

        def launch():
            copy_dsv41_index_to_blocked(combined, blocked, slots)

        launch()
        graph = None
        if device != "cpu":
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                launch()
        for step in range(3):
            live = torch.tensor(
                [step, 15 + step, 63, 64, rows - 1, -1, rows], dtype=torch.int64
            )
            data.bitwise_xor_(step + 3)
            combined.copy_(pack_pages(data, scales, False))
            slots.copy_(live)
            if graph is None:
                launch()
            else:
                graph.replay()
                torch.npu.synchronize()
            valid = live[(live >= 0) & (live < rows)]
            expected_k[valid] = data.reshape(rows, 64)[valid]
            expected_sf[valid] = scales.reshape(rows, 4)[valid]
            expected = pack_pages(
                expected_k.view(-1, 64, 64), expected_sf.view(-1, 64, 4), True
            )
            torch.testing.assert_close(blocked.cpu(), expected, rtol=0, atol=0)
    return {
        "status": "passed",
        "native_page_sizes": [64, 128],
        "graph_replays": 0 if device == "cpu" else 3,
    }


def check_candidate_helpers(device, args):
    """Use the pinned vendor contract and its independent valid-prefix oracle."""
    from validate_npu_dsv41_candidates import benchmark, run_case

    reports = [
        run_case(device, rows, width, size, args.seed, replays=args.replays)
        for rows, width, size in (
            (0, 17, 8),
            (1, 1, 8),
            (3, 17, 8),
            (8, 67 * 8 - 3, 8),
            (8, 67 * 16 - 3, 16),
        )
    ]
    if args.benchmark:
        from types import SimpleNamespace

        reports.append(
            {
                "timings": benchmark(
                    SimpleNamespace(
                        rows=8,
                        context=max(512, args.context),
                        seed=args.seed,
                        repeats=args.repeats,
                        rounds=5,
                    )
                )
            }
        )
    return reports


def check_row_metadata(device, args):
    """Exercise fused page expansion, chunk offsets, and short graph slot input."""
    from sglang.kernels.ops.attention.dsv4.ascend_mqa import prepare_mqa_rows

    reports = []
    for ratio, page_size in ((1, 128), (2, 64)):
        fixture = Fixture(args.batch, 4, 1301, ratio, args.heads, args.seed)
        native_page_size = 128
        factor = native_page_size // page_size
        columns = math.ceil(fixture.context / ratio / native_page_size)
        host_pages = torch.arange(7, 7 + args.batch * columns, dtype=torch.int32).view(
            args.batch, columns
        )
        native_pages = host_pages.to(device)
        inputs = {
            name: getattr(fixture, name).to(device)
            for name in ("kv_lens", "cu_q", "positions", "slots")
        }
        for query_start, count in ((0, fixture.rows), (5, 13)):
            stop = query_start + count
            # The final two Q rows intentionally have no corresponding slot.
            query_positions = inputs["positions"][query_start:stop]
            query_slots = inputs["slots"][query_start : stop - 2]

            def launch():
                return prepare_mqa_rows(
                    inputs["kv_lens"],
                    inputs["cu_q"],
                    query_positions,
                    query_slots,
                    native_pages,
                    ratio=ratio,
                    page_size=page_size,
                    min_slot=1,
                    native_page_size=native_page_size,
                    query_start=query_start,
                )

            def update_and_reference(step):
                fixture.refresh(step)
                for name, tensor in inputs.items():
                    tensor.copy_(getattr(fixture, name))
                pages = host_pages.roll(step, 0)
                native_pages.copy_(pages)
                bounds = torch.zeros(count, dtype=torch.int32)
                owners = torch.arange(count, dtype=torch.int32) + args.batch
                table = torch.zeros((count, columns * factor), dtype=torch.int32)
                for row in range(count - 2):
                    global_row = query_start + row
                    for request in range(args.batch):
                        if (
                            fixture.cu_q[request]
                            <= global_row
                            < fixture.cu_q[request + 1]
                        ):
                            length = int(fixture.kv_lens[request]) // ratio
                            bound = max(
                                0,
                                min(
                                    (int(fixture.positions[global_row]) + 1) // ratio,
                                    length,
                                ),
                            )
                            if fixture.slots[global_row] >= 1 and bound:
                                bounds[row], owners[row] = bound, request
                                extent = math.ceil(length / page_size)
                                expanded = torch.tensor(
                                    [
                                        int(page) * factor + lane
                                        for page in pages[request]
                                        for lane in range(factor)
                                    ],
                                    dtype=torch.int32,
                                )
                                table[row, :extent] = expanded[:extent]
                            break
                return bounds, owners, table

            def check(actual, expected):
                bounds, owners, table = (tensor.cpu() for tensor in actual)
                torch.testing.assert_close(bounds, expected[0], rtol=0, atol=0)
                torch.testing.assert_close(owners, expected[1], rtol=0, atol=0)
                # The native kernel writes only the final-length page prefix
                # for live owners. Padding and dead rows are unspecified.
                for row in (bounds > 0).nonzero().flatten().tolist():
                    length = int(fixture.kv_lens[int(owners[row])]) // ratio
                    extent = math.ceil(length / page_size)
                    torch.testing.assert_close(
                        table[row, :extent], expected[2][row, :extent], rtol=0, atol=0
                    )

            expected = update_and_reference(0)
            check(launch(), expected)
            graph = None
            if device != "cpu":
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    captured = launch()
            for step in range(1, args.replays + 1):
                expected = update_and_reference(step)
                if graph is None:
                    captured = launch()
                else:
                    graph.replay()
                    torch.npu.synchronize()
                check(captured, expected)
            report = {
                "ratio": ratio,
                "query_start": query_start,
                "rows": count,
                "native_page_size": native_page_size,
                "page_size": page_size,
                "status": "passed",
                "graph_replays": 0 if graph is None else args.replays,
            }
            if args.benchmark:
                report["metadata"] = measure_us(launch, args.repeats)
            reports.append(report)
    return reports


def run_case(args, ratio, width, device):
    import deep_gemm

    from sglang.kernels.ops.attention.dsv4.ascend_mqa import mqa_topk, prepare_mqa_rows

    fixture = Fixture(args.batch, width, args.context, ratio, args.heads, args.seed)
    inputs = fixture.upload(device)
    candidates = external_candidates(fixture, args, 0)
    candidate_input = candidates.to(device)
    max_context = math.ceil(args.context / ratio)

    def prepare():
        return prepare_mqa_rows(
            inputs["kv_lens"],
            inputs["cu_q"],
            inputs["positions"],
            inputs["slots"],
            inputs["pages"],
            ratio=ratio,
            page_size=fixture.page_size,
            min_slot=1,
        )

    def score(rows, *, blocked=False, sparse=False, publish=False):
        return mqa_topk(
            inputs["q"],
            inputs["q_scale"],
            inputs["weights"],
            inputs["blocked" if blocked else "combined"],
            *rows,
            max_context=max_context,
            topk=args.topk,
            blocked=blocked,
            candidates=candidate_input if sparse else None,
            candidate_block_size=args.block_size,
            candidate_topk=args.candidates if publish else 0,
        )

    def launch():
        rows = prepare()
        dense, published = score(rows, publish=True)
        sparse, _ = score(rows, sparse=True)
        blocked = score(rows, blocked=True)[0] if ratio == 2 else None
        return (*rows, dense, published, sparse, blocked)

    # JIT compilation happens before graph capture. Every launch creates its
    # own sparse metadata, so the captured consumer always includes FIRST.
    for _ in range(3):
        result = launch()
    torch.npu.synchronize()
    references = assert_outputs(fixture, result, args, candidates)

    def check_native_logits(result, references):
        visible, owners, table = result[:3]
        schedule = deep_gemm.get_paged_mqa_logits_metadata(
            visible[:, None], args.heads, owners
        )
        scales = inputs["q_scale"].view(torch.int16).view(-1, 2).t().contiguous().t()
        logits = deep_gemm.fp8_fp4_paged_mqa_logits(
            (inputs["q"].view(torch.int8)[:, None], scales),
            inputs["combined"],
            inputs["weights"],
            visible[:, None],
            table,
            schedule,
            max_context,
            owners,
            False,
        )
        for row, reference in references.items():
            torch.testing.assert_close(
                logits[row, : len(reference)].float().cpu(),
                reference,
                atol=args.atol,
                rtol=args.rtol,
            )

    check_native_logits(result, references)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = launch()
    for step in range(1, args.replays + 1):
        fixture.refresh(step)
        fixture.copy_inputs(inputs)
        candidates = external_candidates(fixture, args, step)
        candidate_input.copy_(candidates)
        graph.replay()
        torch.npu.synchronize()
        references = assert_outputs(fixture, captured, args, candidates)
        check_native_logits(captured, references)
    report = {
        "ratio": ratio,
        "batch": args.batch,
        "query_width": width,
        "context": args.context,
        "checked_rows": args.sample_rows,
        "graph_replays": args.replays,
        "status": "passed",
    }
    if args.benchmark:
        rows = prepare()
        report["metadata"] = measure_us(prepare, args.repeats)
        report["dense_mqa_topk"] = measure_us(lambda: score(rows), args.repeats)
        report["candidate_mqa_topk"] = measure_us(
            lambda: score(rows, publish=True), args.repeats
        )
        report["sparse_mqa_topk"] = measure_us(
            lambda: score(rows, sparse=True), args.repeats
        )
        if ratio == 2:
            report["blocked_mqa_topk"] = measure_us(
                lambda: score(rows, blocked=True), args.repeats
            )
    print(json.dumps(report), flush=True)
    return report


def check_sparse_reuse(args, device):
    """Exercise FIRST, same-Q REUSE and changed-Q REUSE in two captured graphs."""
    from sglang.kernels.ops.attention.dsv4.ascend_candidate_blocks import (
        candidate_compact_lengths,
    )
    from sglang.kernels.ops.attention.dsv4.ascend_mqa import (
        mqa_topk,
        prepare_mqa_rows,
        prepare_sparse_mqa_schedule,
    )

    def make_state(graph_id):
        ratio = args.ratios[graph_id % len(args.ratios)]
        fixture = Fixture(
            args.batch,
            max(args.query_widths),
            args.context,
            ratio,
            args.heads,
            args.seed + graph_id * 1009,
        )
        inputs = fixture.upload(device)
        blocks = external_candidates(fixture, args, 0).to(device)
        second_query = fixture.q.bitwise_xor(0x51).to(device)
        second_weights = fixture.weights.roll(1, 1).to(device)

        def score(rows, query, weights, schedule=None, compact=None):
            return mqa_topk(
                query,
                inputs["q_scale"],
                weights,
                inputs["combined"],
                *rows,
                max_context=math.ceil(args.context / ratio),
                topk=args.topk,
                candidates=blocks,
                candidate_block_size=args.block_size,
                sparse_schedule=schedule,
                compact_lengths=compact,
            )[0]

        def prepare():
            return prepare_mqa_rows(
                inputs["kv_lens"],
                inputs["cu_q"],
                inputs["positions"],
                inputs["slots"],
                inputs["pages"],
                ratio=ratio,
                page_size=fixture.page_size,
                min_slot=1,
            )

        def launch():
            rows = prepare()
            compact = candidate_compact_lengths(blocks, rows[0], args.block_size)
            schedule = prepare_sparse_mqa_schedule(
                *rows, fixture.page_size, blocks, args.block_size
            )
            assert schedule._paged_sparse_mqa_state[1] is True, "missing FIRST state"
            first = score(rows, inputs["q"], inputs["weights"], schedule, compact)
            assert schedule._paged_sparse_mqa_state[1] is False, "FIRST did not run"
            same_q = score(rows, inputs["q"], inputs["weights"], schedule, compact)
            changed_q = score(rows, second_query, second_weights, schedule, compact)
            # Retain the schedule tensor for the full graph lifetime.
            return rows, (first, same_q, changed_q), schedule

        def check(result):
            rows, actual, schedule = result
            assert schedule._paged_sparse_mqa_state[1] is False
            fresh_first = score(rows, inputs["q"], inputs["weights"])
            fresh_changed = score(rows, second_query, second_weights)
            torch.npu.synchronize()
            # Ties may change output order; the native calls see identical Q/K.
            for got, expected in zip(actual, (fresh_first, fresh_first, fresh_changed)):
                torch.testing.assert_close(
                    got.cpu().sort(1).values,
                    expected.cpu().sort(1).values,
                    rtol=0,
                    atol=0,
                )
            cpu_blocks, cpu_first = blocks.cpu(), actual[0].cpu()
            for row in sample_rows(fixture, args.sample_rows):
                values = fixture.reference_scores(row)
                eligible = torch.arange(len(values))
                eligible = eligible[
                    torch.isin(eligible // args.block_size, cpu_blocks[row])
                ]
                check_selection(
                    cpu_first[row], values, eligible, args.topk, args.atol, args.rtol
                )

        def update(step):
            fixture.refresh(step)
            fixture.copy_inputs(inputs)
            blocks.copy_(external_candidates(fixture, args, step + graph_id))
            second_query.copy_(fixture.q.bitwise_xor((0x51 + step) % 256))
            second_weights.copy_(fixture.weights.roll(step + 1, 1))

        # A fresh Python metadata object is required for each warmup and capture.
        for _ in range(2):
            warmup = launch()
        check(warmup)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            captured = launch()
        return graph, captured, update, check, ratio

    states = [make_state(graph_id) for graph_id in range(2)]
    replay_count = max(2, args.replays)
    for step in range(1, replay_count + 1):
        for graph, captured, update, check, _ in states:
            update(step)
            graph.replay()
            check(captured)
    return {
        "status": "passed",
        "graphs": 2,
        "graph_replays_each": replay_count,
        "ratios": [state[-1] for state in states],
        "consumers_per_forward": ["FIRST", "REUSE same Q", "REUSE changed Q"],
        "reference": "fresh FIRST and CPU FP4 score threshold",
        "changed_inputs": [
            "page table",
            "KV bytes",
            "lengths",
            "candidates",
            "Q",
            "weights",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--topk", type=int, default=512)
    parser.add_argument("--candidates", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=16, choices=(8, 16))
    parser.add_argument("--query-widths", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--ratios", type=int, nargs="+", default=[1, 2], choices=(1, 2))
    parser.add_argument("--sample-rows", type=int, default=4)
    parser.add_argument("--replays", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--atol", type=float, default=0.05)
    parser.add_argument("--rtol", type=float, default=0.02)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.batch < 8 or args.context < 128 or args.sample_rows < 1 or args.replays < 1:
        parser.error(
            "batch >= 8, context >= 128, sample-rows >= 1 and replays >= 1 are required"
        )
    if min(args.query_widths) < 1 or args.topk < 1 or args.repeats < 1:
        parser.error("query widths, topk and repeats must be positive")
    if not (4 <= args.heads <= 32 and args.heads % 4 == 0):
        parser.error(
            "the sparse cases require a multiple of four heads between 4 and 32"
        )
    if args.candidates < 1 or args.candidates % (128 // args.block_size):
        parser.error("candidates must be positive and divisible by 128 / block-size")
    if args.candidates * args.block_size > 16384:
        parser.error(
            "DeepGEMM-Ascend v0.1.6 sparse capacity is limited to 16384 tokens"
        )
    if args.topk > 4096 or args.candidates > 4096:
        parser.error("DeepSelect top-k values must not exceed 4096")
    if args.device == "cpu":
        if args.benchmark:
            parser.error("--benchmark requires an Ascend NPU")
        report = {
            "device": "cpu",
            "native_executed": False,
            "cache_writer": check_cache_writer("cpu"),
            "candidate_helpers": check_candidate_helpers("cpu", args),
            "row_metadata": check_row_metadata("cpu", args),
            "native_mqa": "not run: CPU contract mode",
            "sparse_reuse": "not run: Ascend NPU required",
        }
        print(json.dumps(report), flush=True)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
        return
    try:
        import torch_npu  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "NOT RUN: install torch_npu and run this script on Ascend A5/950"
        ) from exc
    if not torch.npu.is_available():
        raise SystemExit("NOT RUN: an Ascend A5/950 device is required")
    torch.npu.set_device(args.device)
    import deep_gemm
    from deep_select.interface import get_stride_requirement

    if not hasattr(deep_gemm, "get_npu_arch"):
        raise SystemExit(
            "NOT RUN: deep_gemm must be the Ascend build, not the CUDA package"
        )
    report = {
        "native_executed": True,
        "device": torch.npu.get_device_name(args.device),
        "torch": torch.__version__,
        "deep_gemm": getattr(deep_gemm, "__version__", "unknown"),
        "deep_select_alignment": get_stride_requirement(),
        "atol": args.atol,
        "rtol": args.rtol,
        "cache_writer": check_cache_writer(args.device),
        "candidate_helpers": check_candidate_helpers(args.device, args),
        "row_metadata": check_row_metadata(args.device, args),
        "sparse_reuse": check_sparse_reuse(args, args.device),
        "cases": [
            run_case(args, ratio, width, args.device)
            for ratio in args.ratios
            for width in args.query_widths
        ],
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
