"""CPU coverage for bundling the already computed mHC tail inputs."""

from itertools import product
import unittest

import torch

from sglang.srt.models.deepseek_v4_mhc import HcNormed, HcState
from sglang.srt.models.deepseek_v4_replay_tail import _flatten_npu_tail_state
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestNpuTailHcState(unittest.TestCase):
    def test_replay_uses_the_normed_rows_and_mix_coefficients(self):
        for has_pre, has_normed, has_stats in product((False, True), repeat=3):
            schema = (has_pre, has_normed, has_stats)
            with self.subTest(schema=schema):
                residual = torch.arange(24, dtype=torch.bfloat16).reshape(2, 4, 3)
                pre = torch.full((2, 4), 1.0) if has_pre else None
                normed = HcNormed(torch.full((2, 3), 2.0)) if has_normed else None
                stats = (
                    (
                        torch.full((2, 4), 3.0),
                        torch.full((2, 4), 4.0),
                        torch.full((2, 4, 4), 5.0),
                    )
                    if has_stats
                    else None
                )
                state = HcState(residual, pre, normed, stats)
                leaves, actual_schema, rebuild = _flatten_npu_tail_state(state)
                self.assertEqual(actual_schema, schema)

                # The runner owns copied tensors. Rebuilding the state must
                # bind those buffers, not the original state's tensors.
                graph_inputs = [leaf.clone() for leaf in leaves]
                rebuilt = rebuild(graph_inputs)
                next_input = iter(graph_inputs)
                self.assertIs(rebuilt.streams, next(next_input))
                if has_pre:
                    self.assertIs(rebuilt.pre, next(next_input))
                else:
                    self.assertIsNone(rebuilt.pre)
                if has_normed:
                    self.assertIsInstance(rebuilt.input, HcNormed)
                    self.assertIs(rebuilt.input.rows, next(next_input))
                else:
                    self.assertIsNone(rebuilt.input)
                if has_stats:
                    for coefficient in rebuilt.stats:
                        self.assertIs(coefficient, next(next_input))
                else:
                    self.assertIsNone(rebuilt.stats)
                self.assertIsNone(next(next_input, None))


if __name__ == "__main__":
    unittest.main()
