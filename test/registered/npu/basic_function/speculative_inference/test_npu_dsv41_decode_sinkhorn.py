import pytest
import torch

from sglang.srt.hardware_backend.npu.prefill_mhc_fp32_reuse import mhc_pre_reuse_fp32
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=12, suite="extra-a-test-npu")


@pytest.mark.parametrize("rows", [1, 8, 32])
def test_decode_sinkhorn_matches_native_on_replay(rows):
    if not is_npu_arch35():
        pytest.skip("requires Ascend 950")
    from sgl_kernel_npu.operators.hyper_conn import mhc_pre_dpskv4

    torch.manual_seed(156)
    x = torch.randn(rows, 4, 5120, device="npu", dtype=torch.bfloat16)
    fn = torch.randn(24, 4 * 5120, device="npu") * 0.01
    coef = torch.tensor([0.3, 0.5, 0.8], device="npu")
    base = torch.randn(24, device="npu")
    previous = torch.rand(rows, 4, device="npu")
    args = (x, fn, coef, base, 4, 20, 1e-6, 1e-6)
    mhc_pre_reuse_fp32(*args, previous, fused_sinkhorn=True)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = mhc_pre_reuse_fp32(*args, previous, fused_sinkhorn=True)
    for spread in (1.0, 12.0):
        base.copy_(torch.randn_like(base) * spread)
        previous.copy_(torch.rand_like(previous))
        expected = mhc_pre_dpskv4(*args, pre_mix=previous, return_pre=True, impl="torch_native")
        graph.replay()
        for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
            if i == 2:  # Row/column normalization runs inside a single vector kernel.
                torch.testing.assert_close(a, e, atol=2e-6, rtol=2e-6)
            else:
                torch.testing.assert_close(a, e, atol=0, rtol=0)
