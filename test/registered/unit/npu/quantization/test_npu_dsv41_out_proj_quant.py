"""Compare A5 output-projection fusion with the two native preprocessing ops."""

import unittest

import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=30, suite="extra-a-test-npu")


class TestDsv41OutProjQuant(unittest.TestCase):
    def test_payload_and_scale_bits(self):
        import torch_npu

        from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

        if not is_npu_arch35():
            self.skipTest("the fused output projection requires Ascend architecture 35")

        from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE
        from sglang.srt.hardware_backend.npu.dsv4.out_proj_quant import (
            inverse_rope_mxfp8_mn_major,
        )

        torch.set_num_threads(1)
        torch.npu.set_device(0)
        gen = torch.Generator().manual_seed(641)
        for tokens, heads, groups in ((128, 64, 8), (17, 8, 2)):
            with self.subTest(tokens=tokens, heads=heads):
                rows = torch.randn(tokens, heads, 512, generator=gen)
                rows *= torch.exp2(torch.arange(tokens) % 25 - 12).view(-1, 1, 1)
                rows[0, :, :64] = 0
                rows[0, :, 32:64] = -0.0
                # Tie cases, exponent transitions and values that saturate E4M3.
                rows[1, :, :8] = torch.tensor([256, 240, 248, 288, 304, 416, 448, 511])
                theta = torch.rand(tokens, 1, 1, 32, generator=gen) * 6.28
                cos = theta.cos().repeat_interleave(2, dim=-1).to("npu", torch.bfloat16)
                sin = (
                    (-theta.sin())
                    .repeat_interleave(2, dim=-1)
                    .to("npu", torch.bfloat16)
                )
                # Slice a padded allocation to exercise nonstandard input strides.
                x = torch.empty(
                    tokens, heads + 1, 512, dtype=torch.bfloat16, device="npu"
                )
                x = x[:, :heads]
                x.copy_(rows.to(torch.bfloat16))

                native = x.contiguous()
                Dsv4NpuRoPE.apply_rotary_mul_inplace(
                    native, None, cos, sin, qk_nope_dim=448
                )
                q_ref, s_ref = torch_npu.npu_dynamic_mx_quant(
                    native.view(tokens, groups, -1), dst_type=torch.float8_e4m3fn
                )
                s_ref = s_ref.contiguous().view(torch.int16).squeeze(-1)
                s_ref = s_ref.permute(1, 2, 0).contiguous().permute(2, 0, 1)
                q, scales = inverse_rope_mxfp8_mn_major(x, cos, sin, groups)

                self.assertEqual(scales.dtype, torch.int16)
                self.assertEqual(scales.stride(), s_ref.stride())
                torch.testing.assert_close(scales.cpu(), s_ref.cpu(), rtol=0, atol=0)
                torch.testing.assert_close(
                    q.view(torch.uint8).cpu(),
                    q_ref.view(torch.uint8).cpu(),
                    rtol=0,
                    atol=0,
                )


if __name__ == "__main__":
    unittest.main()
