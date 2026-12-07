"""CPU contracts for the pinned vLLM MXFP4 index-cache writer."""

import unittest

import torch

from sglang.kernels.ops.kvcache.dsv41_npu_index_writer import (
    write_dsv41_index_k_cache,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestIndexKWriter(CustomTestCase):
    def test_lower_code_ties_signed_zero_and_sectioned_page_layout(self):
        # The final 6 fixes amax=6 and the scale at one. Halfway values choose
        # the lower code, including the negative quantized-zero code 8.
        values = (
            torch.tensor(
                [
                    0.25,
                    -0.25,
                    0.75,
                    -0.75,
                    1.25,
                    -1.25,
                    1.75,
                    -1.75,
                    2.5,
                    -2.5,
                    3.5,
                    -3.5,
                    5.0,
                    -5.0,
                    6.0,
                    -6.0,
                ],
                dtype=torch.bfloat16,
            )
            .repeat(8)
            .reshape(1, 128)
        )
        expected = torch.tensor(
            [0x80, 0x91, 0xA2, 0xB3, 0xC4, 0xD5, 0xE6, 0xF7], dtype=torch.uint8
        ).repeat(8)
        for page_size in (64, 128):
            with self.subTest(page_size=page_size):
                cache = torch.full((3, page_size, 1, 68), 219, dtype=torch.uint8)
                slots = torch.tensor([page_size - 1, page_size, -1], dtype=torch.int32)
                write_dsv41_index_k_cache(
                    values.expand(3, -1).contiguous(), slots, cache
                )
                wanted = torch.full_like(cache, 219).view(3, -1)
                for page, row in ((0, page_size - 1), (1, 0)):
                    wanted[page, row * 64 : (row + 1) * 64] = expected
                    wanted[
                        page, page_size * 64 + row * 4 : page_size * 64 + (row + 1) * 4
                    ] = 127
                torch.testing.assert_close(cache.view(3, -1), wanted, rtol=0, atol=0)

    def test_each_group_scale_and_padding(self):
        values = (
            torch.cat([torch.full((32,), x) for x in (6.0, 7.0, 0.0, 0.75)])
            .bfloat16()
            .reshape(1, 128)
        )
        cache = torch.full((1, 64, 1, 68), 219, dtype=torch.uint8)
        write_dsv41_index_k_cache(values, torch.tensor([7]), cache)
        flat = cache.view(-1)
        torch.testing.assert_close(
            flat[4096 + 28 : 4096 + 32],
            torch.tensor([127, 128, 1, 124], dtype=torch.uint8),
            rtol=0,
            atol=0,
        )
        expected = torch.tensor(
            [0x77] * 16 + [0x55] * 16 + [0] * 16 + [0x77] * 16, dtype=torch.uint8
        )
        torch.testing.assert_close(flat[7 * 64 : 8 * 64], expected, rtol=0, atol=0)

    def test_empty_and_invalid_inputs(self):
        cache = torch.full((1, 64, 1, 68), 219, dtype=torch.uint8)
        write_dsv41_index_k_cache(
            torch.empty((0, 128), dtype=torch.bfloat16),
            torch.empty(0, dtype=torch.int64),
            cache,
        )
        self.assertTrue(bool((cache == 219).all()))
        inputs = torch.zeros((1, 128), dtype=torch.bfloat16)
        for values, slots, target in (
            (inputs.float(), torch.tensor([0]), cache),
            (inputs, torch.tensor([[0]]), cache),
            (inputs, torch.tensor([0]), torch.zeros((1, 32, 1, 68), dtype=torch.uint8)),
            (inputs.expand(2, -1), torch.tensor([0, 1]), cache),
        ):
            with self.subTest(
                shape=values.shape, slot_shape=slots.shape, cache_shape=target.shape
            ):
                with self.assertRaises(ValueError):
                    write_dsv41_index_k_cache(values, slots, target)


if __name__ == "__main__":
    unittest.main()
