# SPDX-License-Identifier: Apache-2.0

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.hardware_backend.npu.quantization.mxfp4_native_nz import (
    _reorder_packed_expert,
    _validate_packed_expert,
    prepare_native_nz_from_deepgemm,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _pack_deepgemm_fixture(weight, scale, block_n, *, gate_up):
    """Build an independent CPU fixture for the documented vendor layout."""
    e, n, k_bytes = weight.shape
    blocks = n // block_n
    if gate_up:
        rows = torch.arange(n).view(2, blocks, block_n // 2)
        rows = rows.transpose(0, 1).flatten()
        weight = weight[:, rows]
        scale = scale[:, rows]
    packed_weight = (
        weight.reshape(e, blocks, block_n, k_bytes // 16, 16)
        .transpose(2, 3)
        .contiguous()
        .view(e, blocks, block_n, k_bytes)
    )
    scale = torch.where(scale == 255, scale, scale + 6)
    packed_scale_bytes = (
        scale.reshape(e, blocks, block_n, k_bytes // 32, 2).transpose(2, 3).contiguous()
    )
    packed_scale = packed_scale_bytes.view(torch.int16).squeeze(-1)
    return packed_weight.view(torch.int8), packed_scale


class TestAscendMXFP4NativeNZ(unittest.TestCase):
    def test_matches_checkpoint_layout(self):
        rng = torch.Generator().manual_seed(145)
        for gate_up, block_n, k_bytes in (
            (True, 32, 64),
            (True, 64, 96),
            (False, 16, 32),
            (False, 64, 128),
        ):
            with self.subTest(gate_up=gate_up, block_n=block_n, k_bytes=k_bytes):
                e, n = 2, 3 * block_n
                weight = torch.randint(
                    256, (e, n, k_bytes), dtype=torch.uint8, generator=rng
                )
                scale = torch.randint(
                    249, (e, n, k_bytes // 16), dtype=torch.uint8, generator=rng
                )
                scale[0, 0, :2] = torch.tensor([248, 255], dtype=torch.uint8)
                packed, packed_scale = _pack_deepgemm_fixture(
                    weight, scale, block_n, gate_up=gate_up
                )
                original_packed = packed.clone()
                original_scale = packed_scale.clone()
                backing, native_scale = _reorder_packed_expert(
                    packed, packed_scale, gate_up=gate_up
                )
                expected_bytes = (
                    weight.view(e, n // 16, 16, k_bytes // 16, 16)
                    .permute(0, 3, 1, 2, 4)
                    .flatten()
                )
                expected_scale = scale.view(e, n, k_bytes // 32, 2).transpose(1, 2)
                torch.testing.assert_close(backing, expected_bytes)
                torch.testing.assert_close(
                    native_scale, expected_scale, check_stride=True
                )
                torch.testing.assert_close(packed, original_packed)
                torch.testing.assert_close(packed_scale, original_scale)

    def test_rejects_incompatible_inputs(self):
        weight = torch.zeros((2, 3, 32, 64), dtype=torch.int8)
        scale = torch.zeros((2, 3, 2, 32), dtype=torch.int16)
        for invalid_weight, invalid_scale, gate_up in (
            (weight.to(torch.uint8), scale, True),
            (weight, scale.to(torch.int32), True),
            (weight.transpose(2, 3), scale, False),
            (weight, scale[..., :-1].contiguous(), True),
            (weight[:, :, :16].contiguous(), scale[..., :16].contiguous(), True),
            (weight[..., :48].contiguous(), scale, False),
            (weight[:0], scale[:0], False),
        ):
            with self.subTest(shape=invalid_weight.shape, gate_up=gate_up):
                with self.assertRaises(ValueError):
                    _validate_packed_expert(
                        invalid_weight, invalid_scale, gate_up=gate_up
                    )
        with self.assertRaisesRegex(ValueError, "requires Ascend NPU"):
            prepare_native_nz_from_deepgemm(weight, scale, gate_up=True)

    def test_invalid_layout_is_rejected_before_touching_npu(self):
        packed = SimpleNamespace(device=SimpleNamespace(type="npu"), ndim=3)
        with self.assertRaisesRegex(ValueError, "contiguous Ascend DeepGEMM"):
            prepare_native_nz_from_deepgemm(packed, None, gate_up=False)

    def test_contiguous_expert_slice_produces_zero_offset_backing(self):
        # With one N block, the byte permutation can leave a contiguous view.
        packed = torch.arange(2 * 16 * 32).to(torch.int8).view(2, 1, 16, 32)[1:]
        scale = torch.full((1, 1, 1, 16, 2), 133, dtype=torch.uint8)
        scale = scale.view(torch.int16).squeeze(-1)
        self.assertTrue(packed.is_contiguous())
        self.assertGreater(packed.storage_offset(), 0)
        backing, native_scale = _reorder_packed_expert(packed, scale, gate_up=False)
        self.assertEqual(backing.storage_offset(), 0)
        torch.testing.assert_close(backing, packed.view(torch.uint8).flatten())
        torch.testing.assert_close(
            native_scale, torch.full((1, 1, 16, 2), 127, dtype=torch.uint8)
        )


if __name__ == "__main__":
    unittest.main()
