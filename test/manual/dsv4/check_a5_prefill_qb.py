"""Ascend 950: compare fused QNorm/MX and shared main/index Q-B with native ops."""

import torch
import torch_npu

from sglang.srt.hardware_backend.npu.dsv4.prefill_qnorm import rmsnorm_mx
from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
    npu_mxfp8_matmul_from_activation,
    npu_w8a8_mxfp8_linear,
)


@torch.inference_mode()
def check(rows, strided=False):
    k = 1280
    eps = 1e-20
    raw = torch.randn(rows, k + (512 if strided else 0), device="npu", dtype=torch.bfloat16)[:, :k]
    gamma = torch.randn_like(raw[0])

    def quant(x):
        return torch_npu.npu_dynamic_mx_quant(x.contiguous(), dst_type=torch.float8_e4m3fn)

    def weights(n):
        data, scale = quant(torch.randn(n, k, device=raw.device, dtype=raw.dtype))
        return data.transpose(0, 1), scale.transpose(0, 1)

    projections = (weights(512), weights(256))

    def project(values, scales):
        return tuple(
            npu_mxfp8_matmul_from_activation(values, scales, w, ws, raw.dtype)
            for w, ws in projections
        )

    def run():
        norm, values, scales = rmsnorm_mx(raw, gamma, eps)
        return norm, values, scales, project(values, scales)

    def verify(outputs):
        norm, values, scales, projected = outputs
        ref = torch_npu.npu_rms_norm(raw, gamma, eps)[0]
        for a, b in zip((values, scales), quant(norm)):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), "quantization ABI mismatch"
        torch.testing.assert_close(norm, ref, rtol=0, atol=0, equal_nan=True)
        for actual, (w, ws) in zip(projected, projections):
            expected = npu_w8a8_mxfp8_linear(ref, w, [128, 128], ws)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)

    def reset():
        raw.normal_()
        raw[:, :32] = 0
        raw[0] = 0

    reset()
    verify(run())
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = run()
    for _ in range(2):
        reset()
        graph.replay()
        verify(outputs)
    # Nonfinite gamma isolates a mixed special/finite block after RMSNorm.
    gamma[32] = float("nan")
    gamma[64] = float("inf")
    norm, values, scales = rmsnorm_mx(raw, gamma, eps)
    ref_v, ref_s = quant(norm)
    assert torch.equal(values.view(torch.uint8), ref_v.view(torch.uint8))
    assert torch.equal(scales.view(torch.uint8), ref_s.view(torch.uint8))
    print(f"{rows=} {strided=}: norm, quantization bytes and both projections matched")


if __name__ == "__main__":
    torch.manual_seed(1357)
    for count in (1, 2048, 4096):
        for stride in (False, True):
            check(count, stride)
