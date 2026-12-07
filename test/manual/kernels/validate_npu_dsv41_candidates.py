"""Validate the pinned vLLM/DeepInfer candidate kernels on Ascend A5.

    PYTHONPATH=python python test/manual/kernels/validate_npu_dsv41_candidates.py \
        --benchmark --output /tmp/candidates.json

The default requires NPU, TileLang-Ascend and TileKernels. Missing dependencies
fail the run. ``--device cpu`` checks the fixtures and CPU contract without
claiming hardware execution or timing. NPU checks compare the valid score
prefix, compact lengths and in-place restoration with an independent reference,
then replay changed logits, lengths, candidates, indices and offsets.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch

from sglang.kernels.ops.attention.dsv4.ascend_candidate_blocks import (
    candidate_block_scores,
    candidate_compact_lengths,
    restore_candidate_indices_,
)


def reference(scores, visible, blocks, indices, block_size, offsets):
    """Scalar indexing and logical block slicing, independent of vendor kernels."""
    rows, width = scores.shape
    count = torch.div(visible + block_size - 1, block_size, rounding_mode="floor")
    padded = torch.nn.functional.pad(
        scores.float(), (0, -width % block_size), value=-torch.inf
    )
    values = padded.reshape(
        rows, (width + block_size - 1) // block_size, block_size
    ).amax(-1)
    values = values.clamp_max(torch.finfo(torch.bfloat16).max).to(torch.bfloat16)
    compact = torch.zeros(rows, dtype=torch.int32)
    restored = torch.full_like(indices, -1)
    for row in range(rows):
        end = int(visible[row])
        if count[row]:
            values[row, int(count[row]) - 1] = torch.inf
        for block in blocks[row].tolist():
            if block >= 0:
                compact[row] += len(
                    range(block * block_size, min((block + 1) * block_size, end))
                )
        for col, index in enumerate(indices[row].tolist()):
            if 0 <= index < blocks.shape[1] * block_size:
                block = int(blocks[row, index // block_size])
                if block >= 0:
                    restored[row, col] = (
                        block * block_size + index % block_size + int(offsets[row])
                    )
    return values, count.to(torch.int32), compact, restored


def fixture(rows, width, block_size, seed):
    rng = torch.Generator().manual_seed(seed)
    scores = torch.randn((rows, width), generator=rng).to(torch.bfloat16)
    # Finite clamp must leave +inf reserved for the last visible block.
    if rows and width:
        scores[0, 0] = torch.inf
    probes = [0, 1, block_size - 1, block_size, block_size + 1, width]
    visible = torch.tensor(
        [min(width, probes[r % len(probes)]) for r in range(rows)], dtype=torch.int32
    )
    if rows:
        visible[0] = width
    blocks = torch.full((rows, 64), -1, dtype=torch.int32)
    indices = torch.full((rows, 512), -1, dtype=torch.int32)
    for row, length in enumerate(visible.tolist()):
        count = (length + block_size - 1) // block_size
        selected = sorted(
            set(
                list(range(0, max(0, count - 1), 2))[:63]
                + ([count - 1] if count else [])
            )
        )
        blocks[row, : len(selected)] = torch.tensor(selected, dtype=torch.int32)
        compact = sum(
            min(block_size, length - block * block_size) for block in selected
        )
        indices[row, : min(512, compact)] = torch.arange(
            min(512, compact), dtype=torch.int32
        )
        # Future logits, including a partial block's invalid tail, must not
        # affect any valid score: the final block is forced to +inf.
        scores[row, length:] = torch.nan
    offsets = torch.arange(rows, dtype=torch.int32) * 100000
    return scores, visible, blocks, indices, offsets


def upload(inputs, device):
    scores, visible, blocks, indices, offsets = inputs
    # Row-padded views exercise the StridedTensor ABI without repacking.
    score_storage = torch.empty(
        (scores.shape[0], scores.shape[1] + 32), dtype=scores.dtype, device=device
    )
    score_view = score_storage[:, : scores.shape[1]]
    score_view.copy_(scores)
    index_storage = torch.empty(
        (indices.shape[0], indices.shape[1] + 8), dtype=indices.dtype, device=device
    )
    index_view = index_storage[:, : indices.shape[1]]
    index_view.copy_(indices)
    return (
        score_view,
        visible.to(device),
        blocks.to(device),
        index_view,
        offsets.to(device),
    )


def execute(inputs, block_size):
    scores, visible, blocks, indices, offsets = inputs
    values, counts = candidate_block_scores(scores, visible, block_size)
    compact = candidate_compact_lengths(blocks, visible, block_size)
    restore_candidate_indices_(indices, blocks, block_size, offsets)
    return values, counts, compact, indices


def check(actual, expected):
    values, counts, compact, restored = [item.cpu() for item in actual]
    ref_values, ref_counts, ref_compact, ref_restored = expected
    torch.testing.assert_close(counts, ref_counts, rtol=0, atol=0)
    for row, count in enumerate(ref_counts.tolist()):
        torch.testing.assert_close(
            values[row, :count], ref_values[row, :count], rtol=0, atol=0
        )
    torch.testing.assert_close(compact, ref_compact, rtol=0, atol=0)
    torch.testing.assert_close(restored, ref_restored, rtol=0, atol=0)


def run_case(device, rows, width, block_size, seed, replays=2):
    cpu = fixture(rows, width, block_size, seed)
    expected = reference(*cpu[:4], block_size, cpu[4])
    inputs = upload(cpu, device)
    actual = execute(inputs, block_size)
    check(actual, expected)
    replayed = 0
    if str(device).split(":")[0] == "npu" and rows:
        # Warmup and capture both receive fresh compact indices: restoration
        # mutates them, so replaying unchanged outputs would test a different op.
        for _ in range(2):
            inputs[3].copy_(cpu[3])
            execute(inputs, block_size)
        torch.npu.synchronize()
        inputs[3].copy_(cpu[3])
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            captured = execute(inputs, block_size)
        for step in range(1, replays + 1):
            changed = fixture(rows, width, block_size, seed + step)
            # Change selected block IDs and all bounds, preserving valid-prefix
            # candidate semantics and the captured buffer shapes.
            changed = tuple(value.roll(step, 0) for value in changed)
            for target, source in zip(inputs, changed):
                target.copy_(source)
            graph.replay()
            torch.npu.synchronize()
            check(captured, reference(*changed[:4], block_size, changed[4]))
            replayed += 1
    return dict(rows=rows, width=width, block_size=block_size, graph_replays=replayed)


def measure_us(fn, repeats, rounds):
    for _ in range(5):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(rounds):
        start, end = (
            torch.npu.Event(enable_timing=True),
            torch.npu.Event(enable_timing=True),
        )
        start.record()
        for _ in range(repeats):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / repeats)
    return dict(median_us=statistics.median(samples), min_us=min(samples))


def benchmark(args):
    inputs = upload(fixture(args.rows, args.context, 8, args.seed), "npu")
    scores, visible, blocks, indices, offsets = inputs
    # Identity candidates make repeated in-place restoration idempotent; no
    # clone/copy launch is included in this operator's measured interval.
    blocks.copy_(
        torch.arange(blocks.shape[1], dtype=torch.int32, device="npu").expand_as(blocks)
    )
    indices.copy_(
        torch.arange(indices.shape[1], dtype=torch.int32, device="npu").expand_as(
            indices
        )
    )
    visible.fill_(args.context)
    scores.normal_()
    callbacks = {
        "candidate_block_scores": lambda: candidate_block_scores(scores, visible, 8),
        "candidate_compact_lengths": lambda: candidate_compact_lengths(
            blocks, visible, 8
        ),
        "restore_candidate_indices": lambda: restore_candidate_indices_(
            indices, blocks, 8
        ),
    }
    result = {}
    for name, fn in callbacks.items():
        eager = measure_us(fn, args.repeats, args.rounds)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            output = fn()
        graph_timing = measure_us(graph.replay, args.repeats, args.rounds)
        result[name] = dict(eager=eager, graph=graph_timing)
        # Keep captured output storage alive through its timing interval.
        del output, graph
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "npu"), default="npu")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--context", type=int, default=131072)
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.context < 512 or args.rows < 1 or min(args.repeats, args.rounds) < 1:
        parser.error("context>=512, rows>=1 and positive repeats/rounds are required")
    if args.benchmark and args.device != "npu":
        parser.error("--benchmark requires --device npu")
    if args.device == "npu":
        import torch_npu  # noqa: F401

        if not torch.npu.is_available():
            raise RuntimeError(
                "Ascend NPU is required; use --device cpu for CPU contracts"
            )
        from sglang.kernels.ops.attention.dsv4 import (  # noqa: F401
            ascend_candidate_blocks_tilelang,
        )

    cases = [(0, 17, 8), (1, 1, 8), (3, 17, 8), (32, 129, 16), (64, 257, 8)]
    if args.device == "npu":
        cases.extend([(args.rows, args.context, 8), (256, 16385, 16)])
    report = {
        "device": args.device,
        "upstream": "deepseek-ai/DeepInfer@a679bb86ce36e883a98a97733492b686e5b9a08e",
        "native_tilelang_executed": args.device == "npu",
        "cases": [run_case(args.device, *case, args.seed) for case in cases],
    }
    if args.benchmark:
        report["timing"] = benchmark(args)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
