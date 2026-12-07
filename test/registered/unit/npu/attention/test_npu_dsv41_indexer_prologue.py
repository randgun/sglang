"""Weight-layout and scaling contracts for the vendor DSV4.1 QW prologue."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.npu.dsv4.dsv41_indexer_prologue import (
    prepare_indexer_qw,
    run_indexer_qw,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

RUNTIME = "sglang.srt.hardware_backend.npu.dsv4.dsv41_indexer_prologue"
KERNEL = "sglang.kernels.ops.attention.dsv4.ascend_indexer_prologue"


def indexer(*, transposed=False):
    module = torch.nn.Module()
    module.n_heads, module.index_head_dim, module.rope_head_dim = 32, 128, 64
    module.head_weight_scale = 0.3
    module.wq_b = torch.nn.Module()
    weight = torch.arange(4096 * 1280, dtype=torch.int64).remainder(193)
    weight = weight.to(torch.uint8).reshape(4096, 1280).view(torch.float8_e4m3fn)
    scale = torch.arange(4096 * 40, dtype=torch.int64).remainder(31).to(torch.uint8)
    scale = scale.reshape(4096, 40)
    if transposed:
        weight = weight.T
        scale = scale.reshape(4096, 20, 2).transpose(0, 1)
    module.wq_b.register_buffer("weight", weight)
    module.wq_b.register_buffer("weight_scale_inv", scale)
    module.weights_proj = torch.nn.Module()
    module.weights_proj.register_buffer(
        "weight", torch.full((32, 5120), 0.125, dtype=torch.bfloat16)
    )
    return module


def copy_to_nz(value, fmt):
    # Device format conversion is the external boundary on this CPU test.
    if fmt != 29:
        raise ValueError("wrong vendor format")
    return value.contiguous().clone()


class TestIndexerQW(CustomTestCase):
    def test_load_normalizes_both_weight_layouts_without_mutating_linear(self):
        expected = indexer()
        with (
            patch(KERNEL + ".load_qw_vendor", return_value=SimpleNamespace()),
            patch(
                KERNEL + ".importlib.import_module",
                return_value=SimpleNamespace(npu_format_cast=copy_to_nz),
            ),
        ):
            for transposed in (False, True):
                with self.subTest(transposed=transposed):
                    layer = indexer(transposed=transposed)
                    original = layer.wq_b.weight
                    self.assertTrue(prepare_indexer_qw(layer))
                    self.assertIs(layer.wq_b.weight, original)
                    torch.testing.assert_close(
                        layer._npu_indexer_qw_weight.view(torch.uint8),
                        expected.wq_b.weight.view(torch.uint8),
                    )
                    torch.testing.assert_close(
                        layer._npu_indexer_qw_scale,
                        expected.wq_b.weight_scale_inv.reshape(4096, 20, 2),
                    )

    def test_reload_replaces_cached_data_and_unsupported_load_clears_it(self):
        layer = indexer()
        with (
            patch(KERNEL + ".load_qw_vendor", return_value=SimpleNamespace()),
            patch(
                KERNEL + ".importlib.import_module",
                return_value=SimpleNamespace(npu_format_cast=copy_to_nz),
            ),
        ):
            prepare_indexer_qw(layer)
            previous = layer._npu_indexer_qw_weight
            layer.wq_b.weight.view(torch.uint8).fill_(17)
            prepare_indexer_qw(layer)
            self.assertTrue(
                bool((layer._npu_indexer_qw_weight.view(torch.uint8) == 17).all())
            )
            self.assertFalse(
                torch.equal(
                    previous.view(torch.uint8),
                    layer._npu_indexer_qw_weight.view(torch.uint8),
                )
            )
            layer.wq_b.weight_scale_inv = layer.wq_b.weight_scale_inv.float()
            self.assertFalse(prepare_indexer_qw(layer))
            self.assertIsNone(layer._npu_indexer_qw_weight)

    def test_quantized_query_preserves_scaled_weights_and_rope_order(self):
        layer = indexer()
        x = torch.ones((2, 5120), dtype=torch.bfloat16)
        qr = torch.zeros((2, 1280), dtype=torch.float8_e4m3fn)
        sf = torch.ones((2, 40), dtype=torch.uint8)
        cos, sin = torch.ones((2, 1, 1, 64)), torch.zeros((2, 1, 1, 64))

        def vendor(x, qr, wq, ww, qs, ws, rs, rc, *, softmax_scale):
            if rs.count_nonzero() or not bool((rc == 1).all()):
                raise ValueError("RoPE sin/cos reversed")
            if qs.shape != (2, 20, 2) or ws.shape != (4096, 20, 2):
                raise ValueError("paired E8M0 layout lost")
            weights = (x.float() @ ww.float().T).bfloat16().float() * softmax_scale
            return (
                torch.zeros((2, 32, 64), dtype=torch.uint8),
                torch.full((2, 32, 2, 2), 127, dtype=torch.uint8),
                weights,
            )

        with (
            patch(
                KERNEL + ".load_qw_vendor",
                return_value=SimpleNamespace(indexer_prologue_qw=vendor),
            ),
            patch(
                KERNEL + ".importlib.import_module",
                return_value=SimpleNamespace(npu_format_cast=copy_to_nz),
            ),
        ):
            prepare_indexer_qw(layer)
            q, scale, weights = run_indexer_qw(layer, x, (qr, sf), cos, sin)
        self.assertEqual(q.shape, (2, 32, 64))
        self.assertEqual(scale.shape, (2, 32, 2, 2))
        torch.testing.assert_close(weights, torch.full((2, 32), 192.0))

    def test_unprepared_or_wrong_query_shape_falls_back_before_quantization(self):
        layer = indexer()
        x = torch.empty((2, 5120), dtype=torch.bfloat16)
        q = torch.empty((2, 1280), dtype=torch.bfloat16)
        rope = torch.empty((2, 64))
        self.assertIsNone(run_indexer_qw(layer, x, q, rope, rope))

    def test_empty_bf16_query_needs_no_dynamic_quantization(self):
        layer = indexer()
        with (
            patch(KERNEL + ".load_qw_vendor", return_value=SimpleNamespace()),
            patch(
                KERNEL + ".importlib.import_module",
                return_value=SimpleNamespace(npu_format_cast=copy_to_nz),
            ),
        ):
            prepare_indexer_qw(layer)
            out = run_indexer_qw(
                layer,
                torch.empty((0, 5120), dtype=torch.bfloat16),
                torch.empty((0, 1280), dtype=torch.bfloat16),
                torch.empty((0, 64)),
                torch.empty((0, 64)),
            )
        self.assertEqual(
            [tuple(t.shape) for t in out], [(0, 32, 64), (0, 32, 2, 2), (0, 32)]
        )

    def test_bf16_query_uses_mxfp8_pair_once_and_rejects_bad_scale(self):
        layer = indexer()
        x = torch.ones((1, 5120), dtype=torch.bfloat16)
        q = torch.ones((1, 1280), dtype=torch.bfloat16)
        rope = torch.empty((1, 64))
        quant_inputs = []

        def quantize(value, *, dst_type):
            quant_inputs.append(value)
            return value.to(dst_type), torch.full((1, 20, 2), 127, dtype=torch.uint8)

        def vendor(x, qr, wq, ww, qs, ws, rs, rc, *, softmax_scale):
            # Expose the received MXFP8 payload/scale through the output; this
            # catches extra quantization and swapping data with its scale.
            return qr, qs, (x.float() @ ww.float().T) * softmax_scale

        with (
            patch(
                KERNEL + ".load_qw_vendor",
                return_value=SimpleNamespace(indexer_prologue_qw=vendor),
            ),
            patch(
                KERNEL + ".importlib.import_module",
                return_value=SimpleNamespace(
                    npu_format_cast=copy_to_nz, npu_dynamic_mx_quant=quantize
                ),
            ),
        ):
            prepare_indexer_qw(layer)
            payload, scales, weights = run_indexer_qw(layer, x, q, rope, rope)
            self.assertIsNone(
                run_indexer_qw(layer, x, (payload, scales.float()), rope, rope)
            )
            self.assertIsNone(run_indexer_qw(layer, x, q[:, :640], rope, rope))
        torch.testing.assert_close(payload.float(), torch.ones((1, 1280)))
        self.assertTrue(bool((scales == 127).all()))
        torch.testing.assert_close(weights, torch.full((1, 32), 192.0))
        self.assertEqual(len(quant_inputs), 1)


if __name__ == "__main__":
    unittest.main()
