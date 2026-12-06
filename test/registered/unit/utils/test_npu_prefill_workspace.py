"""CPU test for the Ascend Prefill workspace cutoff."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.hardware_backend.npu import prefill_workspace
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestPrefillWorkspaceCutoff(unittest.TestCase):
    def test_uses_resolved_chunk_per_rank(self):
        for chunk, expected in (
            (None, False),
            (0, False),
            (4096, False),
            (8192, False),
            (16383, False),
            (16384, True),
            (32768, True),
        ):
            with self.subTest(chunk=chunk):
                schedule = SimpleNamespace(chunked_prefill_size=chunk)
                with patch.object(
                    prefill_workspace, "get_schedule", return_value=schedule
                ):
                    self.assertIs(
                        prefill_workspace.uses_large_prefill_workspace(), expected
                    )


if __name__ == "__main__":
    unittest.main()
