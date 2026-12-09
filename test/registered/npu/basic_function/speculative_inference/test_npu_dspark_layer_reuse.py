import unittest
from types import SimpleNamespace

import torch

from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import (
    Dsv4NpuRoPE,
    clear_rope_cos_sin,
    prime_rope_cos_sin,
    rope_cos_sin,
)
from sglang.srt.hardware_backend.npu.utils import is_ascend_950
from sglang.srt.models.deepseek_v4 import _V41fQKVIndexCache
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=12, suite="extra-a-test-npu")


@unittest.skipUnless(is_ascend_950(), "requires Ascend 950")
class TestDSparkLayerReuse(unittest.TestCase):
    def test_qkv_indices_refresh_independently(self):
        positions = torch.arange(4, dtype=torch.int64)
        slots = positions + 30
        cache = _V41fQKVIndexCache()
        positions_i32, slots_i32 = cache.prepare(positions, slots)
        new_slots = slots + 10
        same_positions, new_slots_i32 = cache.prepare(positions, new_slots)
        new_positions = positions + 4
        new_positions_i32, same_slots = cache.prepare(new_positions, new_slots)

        self.assertIs(same_positions, positions_i32)
        self.assertIs(same_slots, new_slots_i32)
        self.assertIsNot(new_slots_i32, slots_i32)
        torch.testing.assert_close(new_slots_i32, new_slots.to(torch.int32))
        torch.testing.assert_close(new_positions_i32, new_positions.to(torch.int32))

    def test_graph_refreshes_indices_and_rope_for_live_positions(self):
        torch.manual_seed(42)
        freqs = torch.complex(torch.rand(128, 32) - 0.5, torch.rand(128, 32) - 0.5)
        freqs = freqs.to("npu")
        rope = Dsv4NpuRoPE.for_freqs(freqs)
        rope.ensure_tables(torch.float32)
        stages = [SimpleNamespace(freqs_cis=freqs) for _ in range(3)]
        positions = torch.arange(24, device="npu", dtype=torch.int64)
        slots = torch.arange(32, 56, device="npu", dtype=torch.int64)
        batch = SimpleNamespace()

        def prepare():
            cache = _V41fQKVIndexCache()
            first = cache.prepare(positions, slots)
            repeat = cache.prepare(positions, slots)
            self.assertIs(first[0], repeat[0])
            self.assertIs(first[1], repeat[1])
            prime_rope_cos_sin(stages, batch, positions, cache_dtype=torch.float32)
            forward = rope_cos_sin(freqs, None, batch, positions, torch.bfloat16)
            inverse = rope_cos_sin(
                freqs, None, batch, positions, torch.bfloat16, inverse=True
            )
            self.assertIs(forward[0], inverse[0])
            clear_rope_cos_sin(batch)
            return first, forward, inverse

        prepare()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            captured_indices, captured_forward, captured_inverse = prepare()

        for offset in (0, 83, 4, 0):
            positions.copy_(torch.arange(24, device="npu") + offset)
            slots.copy_(torch.arange(24, device="npu") - offset)
            graph.replay()
            torch.npu.synchronize()
            for actual, expected in zip(captured_indices, (positions, slots)):
                self.assertTrue(torch.equal(actual, expected.to(torch.int32)))
            for inverse, actual in (
                (False, captured_forward),
                (True, captured_inverse),
            ):
                reference = rope.get_cos_sin(
                    positions,
                    torch.bfloat16,
                    view_4d=True,
                    inverse=inverse,
                    cache_dtype=torch.float32,
                )
                for value, expected in zip(actual, reference):
                    self.assertTrue(
                        torch.equal(value.view(torch.int16), expected.view(torch.int16))
                    )


if __name__ == "__main__":
    unittest.main()
