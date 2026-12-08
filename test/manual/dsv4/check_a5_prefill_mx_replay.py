"""Ascend 950: compare shared Wq-A/Wkv graph inputs against two eager linears.

Run directly in the SGLang environment; no checkpoint or distributed job required.
"""

import torch


@torch.inference_mode()
def main():
    import torch_npu  # noqa: F401

    from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
        npu_mxfp8_matmul_from_activation,
        npu_w8a8_mxfp8_linear,
    )

    torch.manual_seed(141)

    def quant(x):
        return torch.ops.npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)

    def rand(*shape):
        return torch.randn(shape, device="npu", dtype=torch.bfloat16)

    weights = [
        tuple(t.transpose(0, 1) for t in quant(rand(n, 5120))) for n in (1280, 512)
    ]
    for rows in (128, 2048, 4096):
        x = rand(rows, 5120)

        def shared():
            q, scale = quant(x)
            return [
                npu_mxfp8_matmul_from_activation(q, scale, w, ws, x.dtype)
                for w, ws in weights
            ]

        shared()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            outputs = shared()
        for _ in range(3):
            # Same static address, different values: stale quantized inputs
            # must not pass a replay-only equality check.
            x.copy_(rand(rows, 5120))
            expected = [
                npu_w8a8_mxfp8_linear(x, w, [128, 128], ws) for w, ws in weights
            ]
            graph.replay()
            torch.npu.synchronize()
            for actual, ref in zip(outputs, expected):
                torch.testing.assert_close(actual.cpu(), ref.cpu(), atol=0, rtol=0)
        print(f"PASS: {rows} rows, both projections, three changed inputs")


if __name__ == "__main__":
    main()
