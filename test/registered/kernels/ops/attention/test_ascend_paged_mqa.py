import unittest

import torch

from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=60, suite="extra-a-test-npu")


class TestAscendPagedMQA(CustomTestCase):
    def setUp(self):
        super().setUp()

        try:
            import torch_npu  # noqa: F401
        except ImportError as exc:
            self.skipTest(str(exc))

        from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

        if not torch.npu.is_available() or not is_npu_arch35():
            self.skipTest("requires Ascend A5")

    def test_mqa_rows_with_empty_requests_and_strided_pages(self):
        from sglang.kernels.ops.attention.dsv4.paged_mqa_ascend import (
            prepare_ascend_paged_mqa_rows,
        )

        for counts, columns in (([1], 4), ([3, 0, 4, 1], 1153), ([2] * 18, 67)):
            with self.subTest(counts=counts, columns=columns):
                num_requests = len(counts)
                rows = sum(counts)
                lengths = torch.arange(num_requests, dtype=torch.int32) + 32513
                cu_q = (
                    torch.tensor([0, *counts], dtype=torch.int32).cumsum(
                        0, dtype=torch.int32
                    )
                    + 7
                )
                page_storage = torch.arange(
                    num_requests * columns * 2, dtype=torch.int64
                ).reshape(num_requests, columns * 2)
                pages = page_storage[:, ::2]
                device_pages = page_storage.npu()[:, ::2]
                owners = torch.repeat_interleave(
                    torch.arange(num_requests, dtype=torch.int32), torch.tensor(counts)
                )
                for ratio in (1, 2):
                    a, b, c = prepare_ascend_paged_mqa_rows(
                        lengths.npu(), cu_q.npu(), device_pages, rows, ratio
                    )
                    self.assertTrue(torch.equal(a.cpu(), lengths[owners] // ratio))
                    self.assertTrue(torch.equal(b.cpu(), owners))
                    self.assertTrue(torch.equal(c.cpu(), pages[owners].to(torch.int32)))

    def test_sorted_lengths_and_sparse_index_remap(self):
        from sglang.kernels.ops.attention.dsv4.paged_mqa_ascend import (
            ascend_sorted_candidate_lengths,
            map_ascend_sparse_mqa_indices_,
        )

        block_size, page_size = 8, 16
        blocks = torch.tensor(
            [[-1, -1, -1], [0, 1, 2], [0, 1, 2], [0, 2, 3]],
            dtype=torch.int32,
        )
        lengths = torch.tensor([0, 17, 30, 31], dtype=torch.int32)
        compact = ascend_sorted_candidate_lengths(
            blocks.npu(), lengths.npu(), block_size
        )
        valid_per_block = (lengths[:, None] - blocks * block_size).clamp(0, block_size)
        want_lengths = (valid_per_block * (blocks >= 0)).sum(1).to(torch.int32)
        self.assertTrue(torch.equal(compact.cpu(), want_lengths))
        pages = torch.tensor([[9, 7], [6, 8], [3, 5], [11, 4]], dtype=torch.int32)
        indices = torch.tensor(
            [
                [-1, -1, -1, -1, -1],
                [0, 7, 8, 15, 16],
                [3, 11, 14, 18, 23],
                [6, 8, 15, 16, 22],
            ],
            dtype=torch.int32,
        )
        logical = blocks.gather(1, (indices // block_size).clamp_min(0).long())
        logical = logical * block_size + indices % block_size
        want = (
            pages.gather(1, (logical // page_size).clamp_min(0).long()) * page_size
            + logical % page_size
        ).masked_fill(indices < 0, -1)
        actual = indices.npu()
        map_ascend_sparse_mqa_indices_(
            actual, blocks.npu(), compact, pages.npu(), block_size, page_size
        )
        self.assertTrue(torch.equal(actual.cpu(), want))


if __name__ == "__main__":
    unittest.main()
