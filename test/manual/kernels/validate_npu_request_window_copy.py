"""Check request-window transfers and time the profiled 1024/32-row shapes.

Run with the Ascend torch_npu/CANN/Triton environment::

    python test/manual/kernels/validate_npu_request_window_copy.py \
        --output /tmp/request-window-copy.json --profile-dir /tmp/window-traces

Checks complete bytes and tags against the original gather/scatter chain,
including changed graph inputs, strided rows/maps, zero rows and ordered sink
chunks. ``--cpu-check`` validates the fixtures without NPU timing.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch


def time_us(fn, repeats, rounds):
    for _ in range(5):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(rounds):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / repeats)
    return {"median_us": statistics.median(samples), "min_us": min(samples)}


def run_case(args, *, commit, dtype, width, strided, empty=False, sink_chunks=False):
    from sglang.kernels.ops.kvcache.npu_request_window_copy import (
        copy_request_window_rows,
    )

    source_size, target_size = (3712, 2688) if commit else (2688, 3712)
    count = 0 if empty else (32 if commit else 1024)
    # The last source row is the immutable zero row. Each ordered sink chunk
    # has distinct targets; the two chunks intentionally reuse the sink page.
    source = torch.empty_strided(
        (source_size, width),
        (width + (16 if strided else 0), 1),
        dtype=dtype,
        device=args.device,
    )
    byte_rows = width * source.element_size()
    raw = (
        torch.arange(source_size * byte_rows)
        .reshape(source_size, byte_rows)
        .to(torch.uint8)
    )
    raw[-1].zero_()
    source.view(torch.uint8).copy_(raw)
    index_storage = torch.empty(
        (max(1, count) * (2 if strided else 1),), dtype=torch.int64, device=args.device
    )
    src = index_storage[::2] if strided else index_storage
    src = src[:count]
    dst = (
        torch.empty_like(index_storage)[::2]
        if strided
        else torch.empty_like(index_storage)
    )
    dst = dst[:count]
    positions = torch.arange(count, device=args.device, dtype=torch.int64) + 100
    if count:
        src.copy_(torch.arange(count, device=args.device) * 2)
        src[-1] = source_size - 1
        dst.copy_(torch.arange(count, device=args.device) + 1)
        if sink_chunks:
            dst[8:16] = torch.arange(target_size - 8, target_size, device=args.device)
            dst[24:32] = dst[8:16]
    chunks = (slice(0, 16), slice(16, 32)) if sink_chunks else (slice(None),)
    outputs = {
        name: torch.full((target_size, width), 7, dtype=dtype, device=args.device)
        for name in ("fused", "separate")
    }
    tags = {
        name: torch.full((target_size,), -1, dtype=torch.int64, device=args.device)
        for name in outputs
    }

    def transfer(name):
        for chunk in chunks:
            if name == "fused":
                copy_request_window_rows(
                    source,
                    outputs[name],
                    src[chunk],
                    dst[chunk],
                    tags=tags[name] if commit else None,
                    positions=positions[chunk] if commit else None,
                )
            else:
                outputs[name].view(torch.uint8).index_copy_(
                    0, dst[chunk], source.view(torch.uint8).index_select(0, src[chunk])
                )
                if commit:
                    tags[name].index_copy_(0, dst[chunk], positions[chunk])

    def check():
        torch.testing.assert_close(
            outputs["fused"].view(torch.uint8).cpu(),
            outputs["separate"].view(torch.uint8).cpu(),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            tags["fused"].cpu(), tags["separate"].cpu(), rtol=0, atol=0
        )

    for name in outputs:
        transfer(name)
    check()
    graphs = {}
    if not args.cpu_check and count:
        for name in outputs:
            torch.npu.synchronize()
            graphs[name] = torch.npu.NPUGraph()
            with torch.npu.graph(graphs[name]):
                transfer(name)
        for step in range(3):
            raw[:-1].bitwise_xor_(17 + step)
            source.view(torch.uint8).copy_(raw)
            if count:
                src[:-1].add_(1).remainder_(source_size - 1)
                positions.add_(3)
            for name in outputs:
                outputs[name].fill_(7)
                tags[name].fill_(-1)
                graphs[name].replay()
            torch.npu.synchronize()
            check()
    result = dict(
        commit=commit,
        rows=count,
        row_bytes=byte_rows,
        dtype=str(dtype),
        strided=strided,
        sink_chunks=sink_chunks,
        status="passed",
        graph_replays=3 if graphs else 0,
    )
    if graphs:
        for name in outputs:
            result[name + "_eager"] = time_us(
                lambda: transfer(name), args.repeats, args.rounds
            )
            result[name + "_graph"] = time_us(
                graphs[name].replay, args.repeats, args.rounds
            )
        if args.profile_dir:
            import torch_npu

            path = (
                args.profile_dir
                / f"{'commit' if commit else 'history'}_{byte_rows}_{count}_{int(strided)}_{int(sink_chunks)}"
            )
            with torch_npu.profiler.profile(
                activities=[
                    torch_npu.profiler.ProfilerActivity.CPU,
                    torch_npu.profiler.ProfilerActivity.NPU,
                ],
                record_shapes=True,
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(path)),
            ) as profiler:
                for name, graph in graphs.items():
                    with torch.autograd.profiler.record_function(
                        name + "_window_transfer"
                    ):
                        graph.replay()
                        torch.npu.synchronize()
                    profiler.step()
            result["profile"] = str(path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--cpu-check", action="store_true")
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--profile-dir", type=Path)
    args = parser.parse_args()
    if min(args.repeats, args.rounds) <= 0:
        parser.error("repeats and rounds must be positive")
    if args.cpu_check:
        args.device = "cpu"
    else:
        import torch_npu  # noqa: F401

        if not torch.npu.is_available():
            raise SystemExit("Ascend device required")
        torch.npu.set_device(args.device)
    results = [
        run_case(args, commit=commit, dtype=dtype, width=width, strided=strided)
        for commit in (False, True)
        for dtype, width in (
            (torch.uint8, 528),
            (torch.uint8, 544),
            (torch.bfloat16, 512),
        )
        for strided in (False, True)
    ]
    results.append(
        run_case(
            args,
            commit=True,
            dtype=torch.uint8,
            width=528,
            strided=True,
            sink_chunks=True,
        )
    )
    results.append(
        run_case(
            args, commit=True, dtype=torch.uint8, width=528, strided=False, empty=True
        )
    )
    text = json.dumps(
        {"mode": "CPU reference" if args.cpu_check else "NPU", "results": results},
        indent=2,
    )
    print(text)
    if args.output:
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
