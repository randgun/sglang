import unittest

import torch

from sglang.srt.hardware_backend.npu.attention.dsv41_flashmla_adapter import dedup_slots
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestFlashMLAPrefillSlotDedup(unittest.TestCase):
    def test_compacts_valid_slots_and_preserves_holes(self):
        ids = torch.tensor([[7, -1, 3, 7], [9, 0, -2, 3]], dtype=torch.int32)
        slots, remap = dedup_slots(ids, 9)
        torch.testing.assert_close(slots, torch.tensor([0, 3, 7], dtype=torch.int32))
        torch.testing.assert_close(
            remap, torch.tensor([[2, -1, 1, 2], [-1, 0, -1, 1]], dtype=torch.int32)
        )

    def test_empty_and_all_invalid_rows(self):
        for ids, num_slots in (
            (torch.empty((2, 0), dtype=torch.int32), 32),
            (torch.tensor([[-1, 32], [64, -2]], dtype=torch.int32), 32),
            (torch.tensor([[0, -1]], dtype=torch.int32), 0),
        ):
            with self.subTest(shape=ids.shape, num_slots=num_slots):
                slots, remap = dedup_slots(ids, num_slots)
                self.assertEqual(slots.numel(), 0)
                torch.testing.assert_close(remap, torch.full_like(ids, -1))


if __name__ == "__main__":
    unittest.main()
