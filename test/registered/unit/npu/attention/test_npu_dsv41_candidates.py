"""MQA candidate integration with the pinned DeepInfer valid-prefix contract."""

import unittest

import torch

from sglang.kernels.ops.attention.dsv4.ascend_mqa import (
    _candidate_scores,
    candidate_lengths,
    restore_candidate_indices,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestCandidateContracts(CustomTestCase):
    def test_block_scores_force_latest_visible_block_and_ignore_future_nan(self):
        # Unit column stride with padding between rows is the vendor ABI.
        scores = torch.arange(3 * 34, dtype=torch.bfloat16).reshape(3, 34)[:, :17]
        visible = torch.tensor([0, 9, 17], dtype=torch.int32)
        scores[0] = torch.nan
        scores[1, 9:] = torch.nan
        scores[2, 0] = torch.inf
        result = _candidate_scores(scores, visible, 8)
        self.assertIsInstance(result, tuple)
        blocks, valid = result
        self.assertEqual(valid.dtype, torch.int32)
        self.assertEqual(valid.tolist(), [0, 2, 3])
        self.assertEqual(blocks.shape, (3, 512))
        self.assertEqual(blocks.stride(), (512, 1))
        # Only valid prefixes are initialized. The latest block owns +inf;
        # another infinite logit is clamped so it cannot steal that priority.
        self.assertEqual(blocks[1, :2].tolist(), [41, float("inf")])
        self.assertEqual(
            blocks[2, :3].tolist(),
            [torch.finfo(torch.bfloat16).max, 83, float("inf")],
        )

    def test_empty_query_batch_retains_candidate_width_and_int32_bounds(self):
        scores, valid = _candidate_scores(
            torch.empty((0, 17), dtype=torch.bfloat16),
            torch.empty((0,), dtype=torch.int32),
            8,
        )
        self.assertEqual(scores.shape, (0, 512))
        self.assertEqual(valid.shape, (0,))
        self.assertEqual(valid.dtype, torch.int32)

    def test_lengths_bound_sorted_candidate_prefixes_with_a_partial_last_block(self):
        blocks = torch.full((3, 16), -1, dtype=torch.int32)[:, :8]
        blocks[0, :2] = torch.tensor([0, 2])
        blocks[1, :2] = torch.tensor([1, 3])
        visible = torch.tensor([19, 32, 0], dtype=torch.int32)
        torch.testing.assert_close(
            candidate_lengths(blocks, visible, 8),
            torch.tensor([11, 16, 0], dtype=torch.int32),
        )

    def test_restore_preserves_topk_padding_after_partial_last_block(self):
        blocks = torch.tensor([[1, 3, -1, -1, -1, -1, -1, -1]], dtype=torch.int32)
        visible = torch.tensor([26], dtype=torch.int32)
        self.assertEqual(candidate_lengths(blocks, visible, 8).tolist(), [10])
        # DeepSelect's end=10 pads the partial block's invalid tail with -1
        # before restoration. Missing and out-of-range candidate slots stay -1.
        source = torch.full((1, 16), -1, dtype=torch.int32)[:, :8]
        source.copy_(torch.tensor([[0, 7, 8, 9, -1, -1, 16, 64]]))
        before = source.clone()
        out = restore_candidate_indices(source, blocks, visible, 8)
        self.assertEqual(out.dtype, torch.int32)
        self.assertEqual(out.tolist(), [[8, 15, 24, 25, -1, -1, -1, -1]])
        torch.testing.assert_close(source, before, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
