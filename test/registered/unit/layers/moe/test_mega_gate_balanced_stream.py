"""Balanced routes must be ready for dispatch without depending on gate output."""

import importlib
import sys
import unittest
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe import mega_gate, topk
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _Command:
    def __init__(self, deps=(), action=lambda: None, duration=0):
        self.deps, self.action = deps, action
        self.end = max((dep.end for dep in deps), default=0) + duration
        self.done = False

    def run(self):
        if not self.done:
            for dep in self.deps:
                dep.run()
            self.action()
            self.done = True


class _Stream:
    def __init__(self):
        self.tail = _Command()

    def submit(self, action, duration=5):
        self.tail = _Command((self.tail,), action, duration)

    def wait_stream(self, other):
        # Execute the other branch first: without the fork it can read inputs
        # before their producer; without the join it never becomes visible.
        self.tail = _Command((other.tail, self.tail))


class TestMegaGateBalancedStream(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.main, self.side = _Stream(), _Stream()
        self.current = self.main
        self.gate_outputs = None
        self.recorded = []
        self.bound = torch.tensor(0, dtype=torch.int32)
        self.main.submit(lambda: self.bound.fill_(2), duration=1)
        self.enterContext(get_parallel().override(moe_ep_rank=0, moe_ep_size=1))
        recorder = SimpleNamespace(on_select_experts=self._record)
        for module in (mega_gate, topk):
            self.enterContext(
                patch.object(
                    module,
                    "get_global_expert_distribution_recorder",
                    return_value=recorder,
                )
            )
            self.enterContext(
                patch.object(module, "get_global_experts_capturer", return_value=None)
            )
        for name in ("_is_npu", "_is_cuda", "_is_hip", "_use_aiter"):
            self.enterContext(patch.object(topk, name, False))
        self.enterContext(patch.object(mega_gate, "_is_npu", True))
        self.enterContext(patch.object(mega_gate, "bf16_mega_gate", self._gate))
        self.enterContext(
            patch.object(topk, "_simulate_balanced_routing", self._simulate)
        )
        self.enterContext(
            patch.object(
                topk, "is_moe_input_scattered_across_dp_ranks", return_value=False
            )
        )
        self.enterContext(envs.SGLANG_SIMULATE_UNIFORM_EXPERTS.override(False))
        self.enterContext(envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS.override(True))
        self.enterContext(
            patch.object(
                torch,
                "npu",
                SimpleNamespace(
                    current_stream=lambda device=None: self.current, stream=self._stream
                ),
                create=True,
            )
        )
        self.moe = SimpleNamespace(
            balanced_routing_stream=self.side,
            is_hash=False,
            layer_id=0,
            routed_scaling_factor=2.0,
            routed_scaling_factor_fused_in_topk=False,
            gate=SimpleNamespace(
                weight=torch.ones(4, 2, dtype=torch.bfloat16),
                e_score_correction_bias=None,
                e_score_correction_bias_vl=None,
            ),
            config=SimpleNamespace(num_experts_per_tok=2),
            topk=SimpleNamespace(
                routing_inputs=lambda: (self.bound, None),
                topk_config=topk.TopKConfig(
                    top_k=2, allow_routed_experts_capture=False
                ),
                topk=2,
                routed_scaling_factor=2.0,
                apply_routed_scaling_factor_on_output=False,
                tid2eid=torch.tensor([[3, 2], [1, 0], [2, 1]]),
            ),
        )
        self.hidden = torch.ones(3, 2, dtype=torch.bfloat16)
        self.buf = SimpleNamespace(
            topk_idx=torch.full((3, 2), -99, dtype=torch.int64),
            topk_weights=torch.full((3, 2), -99.0),
        )

    @contextmanager
    def _stream(self, stream):
        previous, self.current = self.current, stream
        try:
            yield
        finally:
            self.current = previous

    def _record(self, *, topk_ids):
        self.main.tail.run()
        self.recorded.append(topk_ids.clone())

    def _gate(self, hidden, weight, k, *, out=None, **kwargs):
        if out is None:
            ids = torch.full((len(hidden), k), -99, dtype=torch.int64)
            weights = torch.full((len(hidden), k), -99.0)
        else:
            ids, weights = out
        self.gate_outputs = ids, weights

        def execute():
            hash_ids = kwargs["hash_topk_ids"]
            ids.copy_(hash_ids) if hash_ids is not None else ids.fill_(3)
            weights.fill_(0.25 * kwargs["routed_scaling_factor"])

        self.current.submit(execute)
        return weights, ids

    def _simulate(self, ids, weights, num_experts, **kwargs):
        def execute():
            slots = torch.arange(ids.numel()).reshape_as(ids) % num_experts
            mapping = kwargs["to_physical_map"]
            if mapping is not None:
                slots = mapping[:, 0][slots].to(ids.dtype)
            ids.copy_(slots)
            weights.fill_(kwargs["weight_scale"] / ids.shape[1])
            bound = kwargs["num_token_non_padded"]
            if bound is not None:
                ids[int(bound) :] = -1
                weights[int(bound) :] = 0

        self.current.submit(execute)

    def test_npu_topk_entry_overlaps_simulation_and_preserves_output(self):
        """The standard NPU TopK path must also honor the routing side stream."""
        vendor = ModuleType("sgl_kernel_npu.operators.moe")
        vendor.moe_gating_top_k = lambda **kwargs: None
        self.enterContext(patch.dict(sys.modules, {vendor.__name__: vendor}))
        npu_topk = importlib.import_module("sglang.srt.hardware_backend.npu.moe.topk")

        def gate(**kwargs):
            weights, ids = self._gate(
                kwargs["x"],
                None,
                kwargs["k"],
                hash_topk_ids=None,
                routed_scaling_factor=kwargs["routed_scaling_factor"],
            )
            return weights, ids, None

        config = topk.TopKConfig(
            top_k=2,
            scoring_func="sqrtsoftplus",
            allow_routed_experts_capture=False,
        )
        for side in (self.side, None):
            with self.subTest(dual=side is not None), patch.object(
                npu_topk, "moe_gating_top_k", gate
            ), patch.object(
                npu_topk,
                "get_global_expert_distribution_recorder",
                return_value=SimpleNamespace(on_select_experts=self._record),
            ):
                before = self.main.tail.end
                router = topk.TopK.__new__(topk.TopK)
                torch.nn.Module.__init__(router)
                router.topk_config = config
                router.layer_id = 0
                router.is_draft = True
                router.balanced_routing_stream = side
                result = router.forward_npu(self.hidden, torch.ones(3, 4))
                self.assertEqual(result.topk_ids.tolist(), [[0, 1], [2, 3], [0, 1]])
                self.assertEqual(result.topk_weights.tolist(), [[0.5, 0.5]] * 3)
                self.assertEqual(self.main.tail.end - before, 5 if side else 10)
                if side is not None:
                    self.assertNotEqual(
                        result.topk_ids.data_ptr(), self.gate_outputs[0].data_ptr()
                    )
                    self.assertEqual(self.gate_outputs[0].tolist(), [[3, 3]] * 3)

    def test_balanced_dispatch_overlaps_gate_and_preserves_scratch(self):
        """Serializing the kernels doubles the critical path; aliasing races outputs."""
        result = mega_gate.run_mega_gate(self.moe, self.hidden, None, self.buf)
        self.assertTrue(result.in_buffer)
        self.assertEqual(self.buf.topk_idx.tolist(), [[0, 1], [2, 3], [-1, -1]])
        self.assertEqual(self.buf.topk_weights.tolist(), [[1, 1], [1, 1], [0, 0]])
        self.assertEqual(self.recorded[0].tolist(), self.buf.topk_idx.tolist())
        self.assertEqual(self.main.tail.end, 6)
        for scratch, output in zip(
            self.gate_outputs, (self.buf.topk_idx, self.buf.topk_weights)
        ):
            self.assertNotEqual(scratch.data_ptr(), output.data_ptr())
        self.assertEqual(self.gate_outputs[0].tolist(), [[3, 3]] * 3)

    def test_standalone_outputs_are_ready_before_postprocessing(self):
        """The non-buffer return path must consume the completed side outputs."""
        self.moe.topk.routing_inputs = lambda: (None, None)
        result = mega_gate.run_mega_gate(self.moe, self.hidden, None)
        self.assertFalse(result.in_buffer)
        self.assertEqual(result.topk_ids.tolist(), [[0, 1], [2, 3], [0, 1]])
        self.assertEqual(result.topk_weights.tolist(), [[0.5, 0.5]] * 3)
        self.assertEqual(result.topk_ids.dtype, torch.int64)
        self.assertEqual(result.topk_weights.dtype, torch.float32)
        self.assertEqual(result.routed_scaling_factor, 2.0)
        self.assertEqual(self.recorded[0].tolist(), result.topk_ids.tolist())
        self.assertNotEqual(self.gate_outputs[0].data_ptr(), result.topk_ids.data_ptr())
        self.assertNotEqual(
            self.gate_outputs[1].data_ptr(), result.topk_weights.data_ptr()
        )
        self.assertEqual(self.main.tail.end, 6)

    def test_physical_buffer_keeps_remap_padding_and_scale(self):
        """The side kernel must receive the buffer path's EPLB map and scale."""
        info = SimpleNamespace(
            ep_dispatch_algorithm="static",
            mega_gate_maps=(
                torch.tensor([[2], [0], [3], [1]], dtype=torch.int32),
                torch.ones(4, dtype=torch.int32),
            ),
        )
        self.moe.topk.routing_inputs = lambda: (self.bound, info)
        for fused, weight in ((False, 1.0), (True, 0.5)):
            with self.subTest(fused=fused):
                self.moe.routed_scaling_factor_fused_in_topk = fused
                mega_gate.run_mega_gate(self.moe, self.hidden, None, self.buf)
                self.assertEqual(self.buf.topk_idx.tolist(), [[2, 0], [3, 1], [-1, -1]])
                self.assertEqual(
                    self.buf.topk_weights.tolist(), [[weight, weight]] * 2 + [[0, 0]]
                )

    def test_exception_still_joins_enqueued_side_work(self):
        """A partial side launch must finish before the caller reuses its buffer."""

        def enqueue_then_fail(*args, **kwargs):
            self._simulate(*args, **kwargs)
            raise RuntimeError("launch failed")

        with patch.object(topk, "_simulate_balanced_routing", enqueue_then_fail):
            with self.assertRaisesRegex(RuntimeError, "launch failed"):
                mega_gate.run_mega_gate(self.moe, self.hidden, None, self.buf)
        self.main.tail.run()
        self.assertIs(self.current, self.main)
        self.assertEqual(self.buf.topk_idx.tolist(), [[0, 1], [2, 3], [-1, -1]])
        self.assertEqual(self.buf.topk_weights.tolist(), [[1, 1], [1, 1], [0, 0]])

    def test_no_side_stream_and_non_npu_keep_serial_simulation(self):
        for npu, stream in ((True, None), (False, self.side)):
            with self.subTest(npu=npu, stream=stream):
                self.moe.balanced_routing_stream = stream
                before = self.main.tail.end
                with patch.object(mega_gate, "_is_npu", npu):
                    mega_gate.run_mega_gate(self.moe, self.hidden, None, self.buf)
                self.assertEqual(self.buf.topk_idx.tolist(), [[0, 1], [2, 3], [-1, -1]])
                self.assertEqual(
                    self.buf.topk_weights.tolist(), [[1, 1], [1, 1], [0, 0]]
                )
                self.assertEqual(self.main.tail.end - before, 10)
                self.assertEqual(self.side.tail.end, 0)

    def test_hash_and_disabled_simulation_keep_gate_results(self):
        for is_hash in (False, True):
            with self.subTest(is_hash=is_hash):
                self.moe.is_hash = is_hash
                # Hash selection reads its ids on the host in this CPU fixture.
                self.main.tail.run()
                with envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS.override(is_hash):
                    mega_gate.run_mega_gate(
                        self.moe, self.hidden, torch.arange(3), self.buf
                    )
                expected = [[3, 2], [1, 0], [3, 2]] if is_hash else [[3, 3]] * 3
                self.assertEqual(self.buf.topk_idx.tolist(), expected)
                self.assertEqual(self.buf.topk_weights.tolist(), [[0.5, 0.5]] * 3)
                self.assertEqual(self.side.tail.end, 0)


if __name__ == "__main__":
    unittest.main()
