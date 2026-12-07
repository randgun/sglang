"""The candidate policy and buffer ABI used by the vLLM A5 indexer."""

import importlib
import unittest

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestAscendCandidateBlocks(CustomTestCase):
    def setUp(self):
        try:
            self.ops = importlib.import_module(
                "sglang.kernels.ops.attention.dsv4.ascend_candidate_blocks"
            )
        except ModuleNotFoundError as exc:
            if exc.name.endswith("ascend_candidate_blocks"):
                self.fail("the pinned Ascend candidate wrapper is not implemented")
            raise

    def test_latest_block_is_selected_even_with_the_lowest_score(self):
        scores = torch.tensor([[10] * 8 + [-100] * 8], dtype=torch.bfloat16)
        values, ends = self.ops.candidate_block_scores(
            scores, torch.tensor([16], dtype=torch.int32), 8
        )
        self.assertEqual(ends.tolist(), [2])
        self.assertEqual(values[:, :2].tolist(), [[10, float("inf")]])
        self.assertEqual(values[:, :2].argmax(-1).tolist(), [1])
        self.assertEqual(values.shape, (1, 512))

    def test_finite_clamp_partial_block_and_future_nan(self):
        scores = torch.arange(3 * 32, dtype=torch.bfloat16).reshape(3, 32)[:, :17]
        scores[0, 0] = torch.inf
        scores[1, 9:] = torch.nan
        scores[2] = torch.nan
        values, ends = self.ops.candidate_block_scores(
            scores, torch.tensor([17, 9, 0], dtype=torch.int32), 8
        )
        self.assertEqual(ends.tolist(), [3, 2, 0])
        self.assertEqual(
            values[0, :3].tolist(), [torch.finfo(torch.bfloat16).max, 15, float("inf")]
        )
        self.assertEqual(values[1, :2].tolist(), [39, float("inf")])
        self.assertEqual(values.stride(), (512, 1))
        self.assertGreaterEqual(ends.untyped_storage().nbytes(), 4 * 4)

    def test_block16_and_zero_rows_keep_deepselect_padded_width(self):
        values, ends = self.ops.candidate_block_scores(
            torch.arange(33, dtype=torch.bfloat16).reshape(1, -1),
            torch.tensor([32], dtype=torch.int32),
            16,
        )
        self.assertEqual(values[0, :2].tolist(), [15, float("inf")])
        self.assertEqual(ends.tolist(), [2])
        empty, empty_ends = self.ops.candidate_block_scores(
            torch.empty((0, 33), dtype=torch.bfloat16),
            torch.empty(0, dtype=torch.int32),
            16,
        )
        self.assertEqual(empty.shape, (0, 512))
        self.assertEqual(empty.stride(), (512, 1))
        self.assertEqual(empty_ends.shape, (0,))

    def test_compact_lengths_count_only_selected_visible_tokens(self):
        blocks = torch.tensor(
            [[0, 2, -1, -1], [1, 3, -1, -1], [-1, -1, -1, -1]],
            dtype=torch.int32,
        )
        lengths = self.ops.candidate_compact_lengths(
            blocks, torch.tensor([19, 32, 0], dtype=torch.int32), 8
        )
        self.assertEqual(lengths.tolist(), [11, 16, 0])
        self.assertEqual(lengths.dtype, torch.int32)

    def test_restore_mutates_only_selection_and_applies_request_offsets(self):
        candidates = torch.full((2, 8), -1, dtype=torch.int32)
        candidates[:, :3] = torch.tensor([[1, 4, 6], [0, 2, 5]])
        index_storage = torch.full((2, 16), -77, dtype=torch.int32)
        indices = index_storage[:, :8]
        indices.copy_(torch.tensor([[0, 7, 8, 15, 16, 18, -1, -1]] * 2))
        before_candidates = candidates.clone()
        ptr = indices.data_ptr()
        returned = self.ops.restore_candidate_indices_(
            indices, candidates, 8, torch.tensor([100, 200], dtype=torch.int32)
        )
        self.assertEqual(returned.data_ptr(), ptr)
        self.assertEqual(
            indices.tolist(),
            [
                [108, 115, 132, 139, 148, 150, -1, -1],
                [200, 207, 216, 223, 240, 242, -1, -1],
            ],
        )
        torch.testing.assert_close(candidates, before_candidates)
        self.assertTrue(index_storage[:, 8:].eq(-77).all())

    def test_restore_rejects_invalid_compact_columns_without_offsets(self):
        indices = torch.tensor([[0, 7, 8, 15, 16, 64, -1, -8]], dtype=torch.int32)
        candidates = torch.tensor([[2, 5, -1, -1, -1, -1, -1, -1]], dtype=torch.int32)
        self.ops.restore_candidate_indices_(indices, candidates, 8)
        self.assertEqual(indices.tolist(), [[16, 23, 40, 47, -1, -1, -1, -1]])

    def test_invalid_vendor_geometry_fails_before_dispatch(self):
        scores = torch.zeros((2, 16), dtype=torch.bfloat16)
        visible = torch.tensor([8, 16], dtype=torch.int32)
        for wrong, message in (
            ((scores.float(), visible, 8), "bfloat16"),
            ((scores[:, ::2], visible, 8), "stride"),
            ((scores, visible.long(), 8), "int32"),
            ((scores, visible, 4), "8 or 16"),
            ((scores, torch.tensor([17, 8], dtype=torch.int32), 8), "visible"),
        ):
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                self.ops.candidate_block_scores(*wrong)
        with self.assertRaisesRegex(ValueError, "alignment"):
            self.ops.restore_candidate_indices_(
                torch.zeros((2, 7), dtype=torch.int32),
                torch.zeros((2, 8), dtype=torch.int32),
                8,
            )

    def test_fake_kernels_preserve_aligned_layout_and_inplace_schema(self):
        with FakeTensorMode():
            scores = torch.empty((3, 129), dtype=torch.bfloat16)
            visible = torch.empty(3, dtype=torch.int32)
            values, counts = self.ops.candidate_block_scores(scores, visible, 8)
            blocks = torch.empty((3, 8), dtype=torch.int32)
            compact = self.ops.candidate_compact_lengths(blocks, visible, 8)
            indices = torch.empty((3, 16), dtype=torch.int32)
            restored = self.ops.restore_candidate_indices_(indices, blocks, 8)
            self.assertEqual(values.shape, (3, 512))
            self.assertEqual(values.stride(), (512, 1))
            self.assertEqual(counts.shape, (3,))
            self.assertEqual(compact.shape, (3,))
            self.assertIs(restored, indices)
        schema = str(torch.ops.sglang.restore_ascend_candidate_indices_.default._schema)
        self.assertIn("Tensor(a0!) indices", schema)


if __name__ == "__main__":
    unittest.main()
