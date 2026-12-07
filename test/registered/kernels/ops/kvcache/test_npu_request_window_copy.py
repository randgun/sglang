"""Byte-exact row transfers, including the request window's reserved rows."""

import unittest

import torch

from sglang.kernels.ops.kvcache.npu_request_window_copy import copy_request_window_rows
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestRequestWindowCopy(CustomTestCase):
    def test_history_copies_zero_rows_and_strided_indices_bitwise(self):
        for dtype, width in (
            (torch.bfloat16, 512),
            (torch.float8_e4m3fn, 528),
            (torch.float8_e4m3fn, 544),
        ):
            with self.subTest(dtype=dtype, width=width):
                src = torch.empty((8, width + 16), dtype=dtype)[:, :width]
                src.view(torch.uint8).copy_(
                    torch.arange(src.numel() * src.element_size(), dtype=torch.int64)
                    .reshape(8, -1)
                    .to(torch.uint8)
                )
                src[-1].view(torch.uint8).zero_()
                dst = torch.empty((9, width + 32), dtype=dtype)[:, :width]
                dst.view(torch.uint8).fill_(77)
                source = torch.tensor([5, 0, 7, 0, 2, 0], dtype=torch.int64)[::2]
                target = torch.tensor([1, 0, 6, 0, 3, 0], dtype=torch.int32)[::2]
                copy_request_window_rows(src, dst, source, target)
                torch.testing.assert_close(
                    dst.view(torch.uint8)[target.long()],
                    src.view(torch.uint8)[source],
                    rtol=0,
                    atol=0,
                )
                self.assertTrue(dst.view(torch.uint8)[6].eq(0).all())
                self.assertTrue(dst.view(torch.uint8)[0].eq(77).all())

    def test_commit_updates_matching_tags_and_keeps_other_rows(self):
        src = torch.arange(8 * 528, dtype=torch.int64).to(torch.uint8).reshape(8, 528)
        dst = torch.full((12, 528), 99, dtype=torch.uint8)
        tags = torch.full((24,), -1, dtype=torch.int64)[::2]
        positions = torch.tensor([101, 0, 105, 0, 109, 0], dtype=torch.int64)[::2]
        source, target = torch.tensor([2, 5, 7]), torch.tensor([9, 1, 4])
        copy_request_window_rows(
            src, dst, source, target, tags=tags, positions=positions
        )
        self.assertEqual(
            tags.tolist(), [-1, 105, -1, -1, 109, -1, -1, -1, -1, 101, -1, -1]
        )
        torch.testing.assert_close(dst[target], src[source], rtol=0, atol=0)
        self.assertTrue(dst[0].eq(99).all())

    def test_sink_page_chunks_preserve_last_chunk_and_zero_row(self):
        src = torch.arange(8 * 4, dtype=torch.int64).to(torch.uint8).reshape(8, 4)
        dst = torch.zeros((7, 4), dtype=torch.uint8)
        tags = torch.full((7,), -1, dtype=torch.int64)
        # The graph's sink page is reused by ordered, distinct-destination chunks.
        for source, target in (([0, 1, 2], [1, 5, 6]), ([3, 4, 5], [2, 5, 6])):
            idx = torch.tensor(source)
            copy_request_window_rows(
                src, dst, idx, torch.tensor(target), tags=tags, positions=idx + 10
            )
        torch.testing.assert_close(dst[5:], src[4:6], rtol=0, atol=0)
        self.assertEqual(tags[5:].tolist(), [14, 15])
        self.assertTrue(dst[4].eq(0).all())
        self.assertEqual(tags[4].item(), -1)

    def test_empty_and_invalid_contract(self):
        src = torch.zeros((2, 4), dtype=torch.uint8)
        dst = torch.ones_like(src)
        empty = torch.empty((0,), dtype=torch.int64)
        copy_request_window_rows(src, dst, empty, empty)
        self.assertTrue(dst.eq(1).all())
        with self.assertRaises(ValueError):
            copy_request_window_rows(
                src, dst, empty, empty, tags=torch.zeros(2, dtype=torch.int64)
            )
        with self.assertRaises(ValueError):
            copy_request_window_rows(src, dst, torch.zeros(1), torch.zeros(1))
        with self.assertRaises(ValueError):
            copy_request_window_rows(src, dst[:, :3], empty, empty)
        with self.assertRaises(ValueError):
            copy_request_window_rows(src[:, :0], dst[:, :0], empty, empty)

    def test_capture_schema_tracks_destination_and_optional_tags(self):
        for commit in (False, True):
            with self.subTest(commit=commit):
                source = torch.arange(32, dtype=torch.uint8).reshape(8, 4)
                destination = torch.zeros_like(source)
                rows = torch.tensor([1, 4, 6])
                tags = torch.full((8,), -1, dtype=torch.int64) if commit else None
                positions = torch.tensor([100, 101, 102]) if commit else None
                torch.library.opcheck(
                    torch.ops.sglang.copy_npu_request_window_rows.default,
                    (source, destination, rows, rows, tags, positions),
                    test_utils=("test_schema", "test_faketensor"),
                )


if __name__ == "__main__":
    unittest.main()
