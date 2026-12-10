"""Steady decode only requests logprobs for an explicit logprob workload."""

import asyncio
import unittest
from types import SimpleNamespace

from sglang.benchmark.steady_decode import workload
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class _Engine:
    def __init__(self):
        self.requests = []

    async def async_generate(self, **request):
        self.requests.append(request)
        result = {"meta_info": {"finish_reason": {"type": "length"}}}
        return [result for _ in request["rid"]] if "rid" in request else result


class TestSteadyDecodeLogprobs(CustomTestCase):
    def test_workload_logprob_requests_are_explicit(self):
        for enabled, top_k in ((False, 5), (True, 0), (True, 5)):
            with self.subTest(enabled=enabled, top_k=top_k):
                engine = _Engine()
                args = SimpleNamespace(
                    input_len=16,
                    suffix_len=4,
                    warmup_steps=1,
                    measure_steps=2,
                    bench_profile_steps=0,
                    bench_extra_decode_steps=1,
                    bench_sampling="greedy",
                    bench_seed=42,
                    decode_batch_size_per_dp=2,
                    bench_return_logprob=enabled,
                    bench_top_logprobs_num=top_k,
                )
                asyncio.run(
                    workload(engine, args, dp=2, nextn=3, vocabulary=list(range(20)))
                )
                seeds = [r for r in engine.requests if "rid" not in r]
                measured = [r for r in engine.requests if "rid" in r]
                self.assertEqual(len(seeds), 2)
                self.assertEqual(len(measured), 2)
                for request in seeds:
                    self.assertFalse(request.get("return_logprob", False))
                for request in measured:
                    self.assertEqual(request["return_logprob"], enabled)
                    self.assertEqual(
                        request["top_logprobs_num"], top_k if enabled else 0
                    )
                    self.assertEqual(request["sampling_params"]["temperature"], 0)
                    self.assertEqual(request["sampling_params"]["top_k"], 1)

    def test_verify_logprob_graph_default_is_opt_in(self):
        with envs.SGLANG_NPU_DSV41_VERIFY_LOGPROB_GRAPH.override(""):
            self.assertEqual(envs.SGLANG_NPU_DSV41_VERIFY_LOGPROB_GRAPH.get(), -1)
        with envs.SGLANG_NPU_DSV41_VERIFY_LOGPROB_GRAPH.override(5):
            self.assertEqual(envs.SGLANG_NPU_DSV41_VERIFY_LOGPROB_GRAPH.get(), 5)


if __name__ == "__main__":
    unittest.main()
