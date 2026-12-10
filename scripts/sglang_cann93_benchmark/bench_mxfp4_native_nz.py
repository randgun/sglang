"""Compare MXFP4 layout conversion and native GMM on one Ascend 950 NPU."""

import argparse
from importlib import import_module
from statistics import median
from time import perf_counter_ns

import torch


def _checkpoint_pair(experts, n, k, generator, device):
    weight = torch.randint(
        256, (experts, n, k // 2), dtype=torch.uint8, generator=generator
    )
    scale = torch.randint(
        119, 123, (experts, n, k // 32), dtype=torch.uint8, generator=generator
    )
    return weight.to(device), scale.to(device)


def _restore_checkpoint(packed, scale, *, gate_up):
    """Reference conversion with an intermediate checkpoint-order allocation."""
    e, blocks, block_n, k_bytes = packed.shape
    weight = packed.view(torch.uint8).view(e, blocks, k_bytes // 16, block_n, 16)
    scale = scale.view(torch.uint8).view(e, blocks, k_bytes // 32, block_n, 2)
    if gate_up:
        half_n = block_n // 2
        weight = weight.view(e, blocks, k_bytes // 16, 2, half_n, 16)
        weight = weight.permute(0, 3, 1, 4, 2, 5)
        scale = scale.view(e, blocks, k_bytes // 32, 2, half_n, 2)
        scale = scale.permute(0, 3, 1, 4, 2, 5)
    else:
        weight = weight.transpose(2, 3)
        scale = scale.transpose(2, 3)
    weight = weight.contiguous().view(e, blocks * block_n, k_bytes)
    scale = scale.contiguous().view(e, blocks * block_n, k_bytes // 16)
    return weight, torch.where(scale == 255, scale, scale - 6)


def _measure(converters, rounds, device):
    times = {name: [] for name in converters}
    peaks = {name: [] for name in converters}
    ordered = tuple(converters.items())
    for iteration in range(rounds + 2):
        variants = ordered if iteration % 2 == 0 else reversed(ordered)
        for name, convert in variants:
            torch.npu.synchronize(device)
            before = torch.npu.memory_allocated(device)
            torch.npu.reset_peak_memory_stats(device)
            start = perf_counter_ns()
            weights = convert()
            torch.npu.synchronize(device)
            elapsed_ms = (perf_counter_ns() - start) / 1e6
            if iteration >= 2:
                times[name].append(elapsed_ms)
                peaks[name].append(torch.npu.max_memory_allocated(device) - before)
            del weights
    for name in converters:
        median_ms, peak_bytes = median(times[name]), max(peaks[name])
        print(f"{name}: median_ms={median_ms:.3f} peak_bytes={peak_bytes}")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--rows", type=int, nargs="+", default=(416, 49152))
    args = parser.parse_args()
    if args.rounds <= 0 or any(rows <= 0 for rows in args.rows):
        parser.error("--rounds and --rows must be positive")

    # Match the server import order for the Ascend operator registrations.
    import_module("torch_npu")
    import_module("sglang.srt.managers.scheduler")
    from sglang.srt.hardware_backend.npu.moe.deepgemm_prefill import get_deepgemm_ascend
    from sglang.srt.hardware_backend.npu.quantization.moe_methods import w4a8_mxfp_gmm
    from sglang.srt.hardware_backend.npu.quantization.moe_utils import (
        prepare_w4a8_mxfp_weight,
    )
    from sglang.srt.hardware_backend.npu.quantization.mxfp4_native_nz import (
        _borrow_npu_storage,
        prepare_native_nz_from_deepgemm,
    )
    from sglang.srt.hardware_backend.npu.utils import NPUACLFormat

    device = torch.device("npu", args.device)
    torch.npu.set_device(device)
    generator = torch.Generator().manual_seed(23571)
    experts, hidden, intermediate = 52, 5120, 2304
    raw = (
        _checkpoint_pair(experts, 2 * intermediate, hidden, generator, device),
        _checkpoint_pair(experts, hidden, intermediate, generator, device),
    )
    packed = get_deepgemm_ascend().transform_weights_for_mega_moe(
        *((w.view(torch.int8), s.view(torch.int16)) for w, s in raw)
    )

    def to_native(weight, scale):
        return prepare_w4a8_mxfp_weight(
            weight, scale, npu_format=NPUACLFormat.ACL_FORMAT_FRACTAL_NZ
        )

    # Use the already packed weights in both timed variants.
    def reference():
        return tuple(
            to_native(*_restore_checkpoint(*pair, gate_up=index == 0))
            for index, pair in enumerate(packed)
        )

    def direct():
        return tuple(
            prepare_native_nz_from_deepgemm(*pair, gate_up=index == 0)
            for index, pair in enumerate(packed)
        )

    main_stream = torch.npu.current_stream(device)
    pack_stream = torch.npu.Stream(device=device)
    for index, k in enumerate((hidden, intermediate)):
        raw_weight, raw_scale = raw[index]
        restored_weight, restored_scale = _restore_checkpoint(
            *packed[index], gate_up=index == 0
        )
        assert torch.equal(raw_weight, restored_weight)
        assert torch.equal(raw_scale, restored_scale)
        del restored_weight, restored_scale
        native, native_scale = to_native(raw_weight, raw_scale)
        pack_stream.wait_stream(main_stream)
        with torch.npu.stream(pack_stream):
            candidate = prepare_native_nz_from_deepgemm(
                *packed[index], gate_up=index == 0
            )
        main_stream.wait_stream(pack_stream)
        candidate.record_stream(main_stream)
        physical_ref = _borrow_npu_storage(
            native, (raw_weight.numel(),), (1,), torch.uint8, NPUACLFormat.ACL_FORMAT_ND
        )
        physical_candidate = _borrow_npu_storage(
            candidate.weight,
            (raw_weight.numel(),),
            (1,),
            torch.uint8,
            NPUACLFormat.ACL_FORMAT_ND,
        )
        assert candidate.weight.shape == native.shape
        assert candidate.weight.stride() == native.stride()
        assert candidate.scale.stride() == native_scale.stride()
        assert torch.equal(native_scale, candidate.scale)
        assert torch.equal(physical_ref, physical_candidate)
        del physical_ref, physical_candidate

        for rows in args.rows:
            quotient, remainder = divmod(rows, experts)
            counts = torch.full((experts,), quotient, dtype=torch.int64, device=device)
            counts[:remainder] += 1
            inputs, input_scale = torch.ops.npu.npu_dynamic_mx_quant(
                torch.randn(rows, k, dtype=torch.bfloat16, device=device),
                dst_type=torch.float8_e4m3fn,
            )

            def gmm(weight, scale):
                return w4a8_mxfp_gmm(
                    input=inputs,
                    input_scale=input_scale,
                    weight=weight,
                    weight_scale=scale,
                    group_list_type=1,
                    group_list=counts,
                    output_dtype=torch.bfloat16,
                )

            expected = gmm(native, native_scale)
            actual = gmm(candidate.weight, candidate.scale)
            assert torch.isfinite(actual).all()
            assert torch.equal(expected.view(torch.int16), actual.view(torch.int16))
            name = "W13" if index == 0 else "W2"
            print(f"PASS {name} rows={rows} K={k} GMM bitwise", flush=True)
            del expected, actual, inputs, input_scale
        del native, native_scale, candidate, raw_weight, raw_scale
    del raw
    _measure({"restore_and_cast": reference, "direct_nz": direct}, args.rounds, device)


if __name__ == "__main__":
    main()
