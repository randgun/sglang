import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.layernorm import mhc_mega
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestPrefillResidualBuffers(unittest.TestCase):
    def setUp(self):
        self.stream = object()
        self.capturing = False
        runtime = SimpleNamespace(
            current_stream=lambda _device: self.stream,
            is_current_stream_capturing=lambda: self.capturing,
        )
        self.enterContext(patch.object(torch, "npu", runtime, create=True))
        self.initial = torch.arange(32, dtype=torch.bfloat16).reshape(2, 4, 4)
        self.rows = torch.ones(2, 4, dtype=torch.bfloat16)

    def test_admits_only_supported_eager_shape(self):
        # Meta tensors exercise the geometry without allocating 1.25 GiB.
        initial = torch.empty((32768, 4, 5120), device="meta", dtype=torch.bfloat16)
        cfg = object()
        with (
            patch.object(mhc, "_is_npu", True),
            patch.object(mhc, "_can_use_mega_mhc", return_value=True) as use_mega_mhc,
            patch.object(mhc, "is_in_prefill_graph_scope", return_value=False) as graph,
        ):
            self.assertIsInstance(
                mhc.PrefillResidualBuffers.for_forward(initial, cfg),
                mhc.PrefillResidualBuffers,
            )
            self.assertIsNone(
                mhc.PrefillResidualBuffers.for_forward(initial[:16384], cfg)
            )
            self.assertIsNone(
                mhc.PrefillResidualBuffers.for_forward(initial.float(), cfg)
            )
            graph.return_value = True
            self.assertIsNone(mhc.PrefillResidualBuffers.for_forward(initial, cfg))
            graph.return_value = False
            self.capturing = True
            self.assertIsNone(mhc.PrefillResidualBuffers.for_forward(initial, cfg))
            self.capturing = False
            use_mega_mhc.return_value = False
            self.assertIsNone(mhc.PrefillResidualBuffers.for_forward(initial, cfg))

    def test_uses_two_slots_and_accepts_fresh_engram_residual(self):
        buffers = mhc.PrefillResidualBuffers(self.initial)
        with patch.object(torch, "empty_like", wraps=torch.empty_like) as allocate:
            allocate.assert_not_called()
            other = buffers.output_for(self.initial, self.rows)
            self.assertIsNotNone(other)
            self.assertIsNot(other, self.initial)
            self.assertIs(buffers.output_for(other, self.rows), self.initial)
            self.assertIs(buffers.output_for(self.initial, self.rows), other)
            self.assertIs(
                buffers.output_for(self.initial.clone(), self.rows), self.initial
            )
            allocate.assert_called_once_with(self.initial)

    def test_rejects_unusable_layout_and_output_alias(self):
        buffers = mhc.PrefillResidualBuffers(self.initial)
        other = buffers.output_for(self.initial, self.rows)
        self.assertIsNone(buffers.output_for(other, self.initial[:, 0]))
        self.assertIsNone(buffers.output_for(self.initial[:1], self.rows[:1]))
        shifted = torch.empty((3, 4, 4), dtype=torch.bfloat16)[1:]
        self.assertIsNone(buffers.output_for(shifted, self.rows))
        strided = self.initial.transpose(1, 2)
        self.assertIsNone(buffers.output_for(strided, self.rows))
        self.assertIsNone(buffers.output_for(self.initial.float(), self.rows))

    def test_external_residual_can_use_the_other_slot(self):
        buffers = mhc.PrefillResidualBuffers(self.initial)
        other = buffers.output_for(self.initial, self.rows)
        # An Engram residual occupies neither slot. The live offset view reads A,
        # so the boundary can still write B without another allocation.
        with patch.object(torch, "empty_like", wraps=torch.empty_like) as allocate:
            self.assertIs(
                buffers.output_for(self.initial.clone(), self.initial[..., 1:]), other
            )
            allocate.assert_not_called()

    def test_stream_or_capture_disables_reuse_for_the_rest_of_the_forward(self):
        stream = self.stream
        for switch_stream in (False, True):
            with self.subTest(switch_stream=switch_stream):
                buffers = mhc.PrefillResidualBuffers(self.initial)
                self.assertIsNotNone(buffers.output_for(self.initial, self.rows))
                self.stream = object() if switch_stream else stream
                self.capturing = not switch_stream
                self.assertIsNone(buffers.output_for(self.initial, self.rows))
                self.capturing = False
                self.stream = stream
                self.assertIsNone(buffers.output_for(self.initial, self.rows))

    def test_mega_mhc_boundary_writes_the_selected_slot(self):
        reference = self.initial.clone()
        norm = SimpleNamespace(weight=torch.ones(4), variance_epsilon=1e-6)
        cfg = SimpleNamespace(rms_eps=1e-6, eps=1e-6, sinkhorn_iters=20)
        hc = SimpleNamespace(cfg=cfg, fn=None, scale=None, base=None, norm=norm)
        nxt = SimpleNamespace(hc=hc, norm_fusable=True, extend=True)
        pre = torch.ones(2, 4)
        comb = torch.eye(4).expand(2, -1, -1)
        writes = []

        def fake_mega_mhc(**args):
            updated = args["new_residual"]
            residual = args["residual"]
            self.assertNotEqual(updated.data_ptr(), residual.data_ptr())
            updated.copy_(residual + args["x"][:, None, :])
            args["y_bf16"].copy_(args["x"])
            args["new_prev_mix"].fill_(1)
            args["new_post_mix"].fill_(1)
            args["new_comb_res_mix"].copy_(comb)
            writes.append(updated)

        buffers = mhc.PrefillResidualBuffers(self.initial)
        with (
            patch.object(mhc, "_can_use_mega_mhc", return_value=True),
            patch.object(mhc, "_is_npu", True),
            patch.object(mhc, "_is_hip", False),
            patch.object(
                mhc_mega,
                "deep_gemm",
                SimpleNamespace(mega_mhc=fake_mega_mhc),
                create=True,
            ),
        ):
            kwargs = dict(hc=hc, y=self.rows, coefficients=(pre, pre, comb), next=nxt)
            baseline = mhc._post_fusion(residual=reference, **kwargs)
            first = mhc._post_fusion(
                residual=self.initial, residual_buffers=buffers, **kwargs
            )
            torch.testing.assert_close(first.residual, baseline.residual)
            torch.testing.assert_close(self.initial, reference)
            second = mhc._post_fusion(
                residual=first.residual, residual_buffers=buffers, **kwargs
            )
            self.assertIs(second.residual, self.initial)
            torch.testing.assert_close(second.residual, reference + 2)
            self.assertEqual(len(writes), 3)


if __name__ == "__main__":
    unittest.main()
