"""Verify the fused Index QW epilogue against the native Ascend operators."""

from functools import partial

import pytest
import torch
from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=20, suite="extra-a-test-npu")


@pytest.mark.parametrize("native_weights", (True, False))
def test_dsv41_decode_index_qw_replay(native_weights):
    if not is_npu_arch35():
        pytest.skip("requires Ascend 950")
    torch_npu = pytest.importorskip("torch_npu")
    pytest.importorskip("tilelang.ascend.language.simd")
    pytest.importorskip("tile_kernels")
    from sglang.srt.hardware_backend.npu.dsv4.decode_index_qw import (
        index_qw_epilogue,
    )

    generator = torch.Generator().manual_seed(17)
    scale = 128**-0.5 * 32**-0.5
    # Reuse one kernel specialization as the Decode graph row count changes.
    for rows in (1, 32, 128, 256):
        joined = torch.randn(rows, 36864, generator=generator).to("npu", torch.bfloat16)
        q = joined.as_strided((rows, 32, 128), (36864, 128, 1), 32768)
        w = torch.randn(rows, 32, generator=generator).to("npu", torch.bfloat16)
        phase = torch.randn(rows, 32, generator=generator)
        cos = phase.cos().repeat_interleave(2, dim=-1).to("npu", torch.bfloat16)
        sin = phase.sin().repeat_interleave(2, dim=-1).to("npu", torch.bfloat16)

        fused = partial(
            index_qw_epilogue, q, cos, sin, w, scale, native_weights=native_weights
        )
        fused()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            packed, scales, weights = fused()

        for _ in range(2):
            joined.normal_()
            q[0, 0, :32] = 0
            w.normal_()
            expected_q = q.clone(memory_format=torch.contiguous_format)
            Dsv4NpuRoPE.apply_rotary_mul_inplace(
                expected_q,
                None,
                cos.view(-1, 1, 1, 64),
                sin.view(-1, 1, 1, 64),
                qk_nope_dim=64,
            )
            ref_packed, ref_scales = torch_npu.npu_dynamic_mx_quant(
                expected_q, dst_type=torch_npu.float4_e2m1fn_x2
            )
            ref_weights = w * scale
            graph.replay()
            for out, ref in (
                (packed, ref_packed.view(torch.uint8)),
                (scales, ref_scales.view(torch.uint8)),
                (weights, ref_weights if native_weights else ref_weights.float()),
            ):
                torch.testing.assert_close(out, ref.view_as(out), atol=0, rtol=0)
