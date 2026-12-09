"""A5 single-chip check for the full prefill WoA input, no weights needed."""

import torch
import torch_npu

from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE
from sglang.srt.hardware_backend.npu.dsv4.out_proj_quant import (
    inverse_rope_mxfp8_mn_major,
)


def check(rows):
    x = torch.randn(rows, 64, 512, device="npu", dtype=torch.bfloat16)
    x[0, :, :32] = 0
    x[1, 0, 0] = float("nan")
    x[2, 0, 0] = float("inf")
    theta = torch.randn(rows, 1, 1, 32, device="npu")
    cos = theta.cos().to(x.dtype).repeat_interleave(2, -1)
    sin = (-theta.sin()).to(x.dtype).repeat_interleave(2, -1)
    groups = 8

    def reference():
        rot = x.clone()
        Dsv4NpuRoPE.apply_rotary_mul_inplace(rot, None, cos, sin, qk_nope_dim=448)
        q, sf = torch_npu.npu_dynamic_mx_quant(
            rot.view(rows, groups, -1), dst_type=torch.float8_e4m3fn
        )
        return q, sf.contiguous().view(torch.int16).squeeze(-1)

    def compare(result):
        q, sf = result
        ref_q, ref_sf = reference()
        assert sf.stride() == (1, rows * 64, rows)
        for actual, expected in (
            (q.view(torch.uint8), ref_q.view(torch.uint8)),
            (sf, ref_sf),
        ):
            assert torch.equal(actual, expected), (rows, actual.dtype)

    compare(inverse_rope_mxfp8_mn_major(x, cos, sin, groups))
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out = inverse_rope_mxfp8_mn_major(x, cos, sin, groups)
    for _ in range(2):
        x.normal_()
        graph.replay()
        compare(out)
    print(f"{rows} rows: payload, packed scale and strides matched eager and replay")


if __name__ == "__main__":
    for rows in (2048, 4096):
        check(rows)
