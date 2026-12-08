import unittest

from sglang.benchmark.steady_prefill import summarize
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestSteadyPrefillSummary(unittest.TestCase):
    def test_dp0_drives_reported_throughput_and_step_time(self):
        traces = [
            [[0, 0.0, 0.1, 2000], [1, 0.1, 0.3, 2000], [2, 0.3, 0.5, 2000]],
            [[0, 0.0, 0.2, 2000], [1, 0.2, 0.7, 2000], [2, 0.7, 1.2, 2000]],
            [[0, 0.0, 0.05, 2000], [1, 0.05, 0.15, 2000], [2, 0.15, 0.25, 2000]],
        ]
        result = summarize(traces, [], 2, warmup_steps=1)

        self.assertAlmostEqual(result["prefill_tokens_per_s_per_device"], 5000)
        self.assertAlmostEqual(result["prefill_tokens_per_s_per_gpu"], 5000)
        self.assertAlmostEqual(result["prefill_avg_step_ms"], 200)
        self.assertAlmostEqual(result["prefill_step_p50_ms"], 200)
        for rate, expected in zip(
            result["prefill_tokens_per_s_per_rank"], [10000, 4000, 20000]
        ):
            self.assertAlmostEqual(rate, expected)

    def test_dp0_rate_uses_measured_tokens_and_time(self):
        traces = [
            [[0, 0.0, 0.1, 100], [1, 0.1, 0.4, 300], [2, 0.4, 0.5, 200]],
            [[0, 0.0, 0.2, 100], [1, 0.2, 0.8, 300], [2, 0.8, 1.0, 200]],
        ]
        result = summarize(traces, [], 2, warmup_steps=0, measure_steps=2)

        self.assertEqual(result["prefill_tokens_per_rank"], [400, 400])
        self.assertAlmostEqual(result["prefill_tokens_per_s_per_device"], 500)
        self.assertAlmostEqual(result["prefill_avg_step_ms"], 200)


if __name__ == "__main__":
    unittest.main()
