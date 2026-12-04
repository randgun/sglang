import pytest
import torch

from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=25, suite="extra-a-test-npu")


def _reference(q, cos, sin, positions):
    import torch_npu

    from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE

    q = q.contiguous().clone()
    Dsv4NpuRoPE.apply_rotary_mul_inplace(
        q,
        None,
        cos.index_select(0, positions).view(-1, 1, 1, 64),
        sin.index_select(0, positions).view(-1, 1, 1, 64),
        qk_nope_dim=64,
    )
    return torch_npu.npu_dynamic_mx_quant(q, dst_type=torch_npu.float4_e2m1fn_x2)


@pytest.mark.parametrize("tokens,padding", [(1, 0), (17, 256), (4096, 0)])
def test_dsv41_index_q_rope_mxfp4(tokens, padding):
    if not is_npu_arch35():
        pytest.skip("requires Ascend 950")
    pytest.importorskip("tilelang.ascend.language.simd")
    pytest.importorskip("tile_kernels")

    from sglang.srt.hardware_backend.npu.dsv4.index_q import index_q_rope_mxfp4

    heads = 32
    generator = torch.Generator().manual_seed(0)
    q = torch.randn(tokens, heads * 128 + padding, generator=generator)
    q = q.to(device="npu", dtype=torch.bfloat16)[:, padding:].view(tokens, heads, 128)
    q[0, 0, 0:32] = 0
    q[0, 0, 32:43] = torch.tensor(
        [7, 5, 3.5, 2.5, 1.75, 1.25, 0.75, 0.25, -0.25, -0.75, -7],
        device="npu",
        dtype=torch.bfloat16,
    )
    phase = torch.randn(131072, 32, generator=generator)
    cos = phase.cos().repeat_interleave(2, dim=-1).to("npu", torch.bfloat16)
    sin = phase.sin().repeat_interleave(2, dim=-1).to("npu", torch.bfloat16)
    positions = torch.arange(131072 - tokens, 131072, device="npu")

    expected = _reference(q, cos, sin, positions)
    actual = index_q_rope_mxfp4(q, cos, sin, positions)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b.view(torch.uint8), atol=0, rtol=0)
