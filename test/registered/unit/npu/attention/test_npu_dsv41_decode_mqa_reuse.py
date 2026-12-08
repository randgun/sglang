import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=40, suite="extra-a-test-npu")


class TestDecodeMQAReuse(CustomTestCase):
    def test_graph_warmup_discards_mqa_plans(self):
        from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (
            DeepseekV4AscendAttnBackend,
        )

        plans = {(1, 32): object()}
        metadata = SimpleNamespace()
        batch = SimpleNamespace(dsv41_deepinfer_mqa_state=(metadata, plans))
        backend = SimpleNamespace(
            forward_metadata=metadata, request_window_controller=None
        )
        DeepseekV4AscendAttnBackend.init_forward_metadata_in_graph(backend, batch)
        self.assertEqual(plans, {})

    def test_deepinfer_skips_qli_dispatch(self):
        from sglang.srt.hardware_backend.npu.attention import ascend_dsv4_backend

        backend = ascend_dsv4_backend.DeepseekV4AscendAttnBackend
        with (
            patch.object(ascend_dsv4_backend, "is_npu_arch35", return_value=True),
            patch.object(
                ascend_dsv4_backend, "use_deepinfer_index_k", return_value=True
            ),
            patch.object(ascend_dsv4_backend, "_ds41_ops") as qli_ops,
        ):
            self.assertEqual(backend._dsv41_index_kernel_metadata(None, None), {})
            self.assertEqual(
                backend._dsv41_index_dispatch_metadata(
                    None, cu_seqlens_q=None, kv_lens=None, positions=None, batch_size=0
                ),
                {},
            )
            qli_ops.assert_not_called()

    def test_q_quantizes_strided_projection_without_copy(self):
        try:
            import torch_npu  # noqa: F401
        except ImportError as exc:
            self.skipTest(str(exc))

        from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (
            _deepinfer_fused_transform,
        )
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

        if not torch.npu.is_available() or not is_npu_arch35():
            self.skipTest("requires Ascend A5")

        cast_type, rope_type, fused, cache_format = _deepinfer_fused_transform()
        rows, heads, head_dim = 32, 32, 128
        source = torch.randn((rows, 36864), dtype=torch.bfloat16, device="npu")
        q = source[:, -heads * head_dim :].view(rows, heads, head_dim)
        positions = torch.arange(rows, dtype=torch.int64, device="npu")
        freqs = positions.float().unsqueeze(1) / torch.arange(
            1, 33, dtype=torch.float32, device="npu"
        )
        cos_sin = torch.cat((freqs.cos(), freqs.sin()), dim=1).contiguous()
        config = {
            "rope_args": rope_type(positions, cos_sin, 64, False, offset=64),
            "cast_args": cast_type.from_cache_format(cache_format),
        }
        expected = fused(q.contiguous(), **config)
        result = fused(q, **config)
        self.assertFalse(q.is_contiguous())
        for actual, ref in zip(result, expected):
            self.assertTrue(
                torch.equal(actual.view(torch.uint8), ref.view(torch.uint8))
            )

    def test_sparse_consumers_reuse_only_their_k_and_candidate_snapshot(self):
        try:
            import deep_gemm as dg
            import torch_npu  # noqa: F401
        except ImportError as exc:
            self.skipTest(str(exc))

        from sglang.srt.hardware_backend.npu.dsv4.dsv41_deepinfer_indexer import (
            _DecodeMQAPlan,
            _sparse_decode_schedule,
        )
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

        if not torch.npu.is_available() or not is_npu_arch35():
            self.skipTest("requires Ascend A5")

        device = "npu"
        rows, heads, page_size, block_size = 8, 32, 128, 8
        block_count = page_size // block_size
        klen = torch.full((rows,), 2 * page_size, device=device, dtype=torch.int32)
        pages = torch.arange(2, device=device, dtype=torch.int32).repeat(rows, 1)
        indices = torch.arange(rows, device=device, dtype=torch.int32)
        blocks = torch.arange(block_count, device=device, dtype=torch.int32).repeat(
            rows, 1
        )
        later_blocks = blocks + block_count
        q = torch.full((rows, 1, heads, 64), 0x22, device=device, dtype=torch.int8)
        q_sf = torch.full((rows, 1, heads, 2), 0x7F7F, device=device, dtype=torch.int16)
        weights = torch.ones((rows, heads), device=device, dtype=torch.bfloat16)

        # The raw DeepGEMM layout is [page-wide K payload | page-wide scales].
        raw_kv = torch.full(
            (2, page_size, 1, 68), 127, device=device, dtype=torch.uint8
        )
        raw_kv.view(2, -1)[:, : page_size * 64].fill_(0x22)
        raw_kv.view(2, -1)[1, : page_size * 64].fill_(0x44)
        other_kv = raw_kv.clone()
        other_kv.view(2, -1)[:, : page_size * 64].fill_(0x66)

        def score(kv, schedule, w):
            return dg.fp8_fp4_paged_sparse_mqa_logits(
                (q, q_sf), kv, w, schedule, block_count, block_size
            )

        def uncached(kv, candidates, w):
            meta = dg.get_paged_sparse_mqa_logits_metadata(
                klen, pages, indices, page_size, candidates, q.dtype, block_size
            )
            return score(kv, meta, w)

        plan = _DecodeMQAPlan(klen, pages, indices, 2 * page_size)
        first = _sparse_decode_schedule(plan, 0, page_size, blocks, block_size, q.dtype)
        self.assertTrue(
            torch.equal(
                score(raw_kv, first, weights), uncached(raw_kv, blocks, weights)
            )
        )
        reused = _sparse_decode_schedule(
            plan, 0, page_size, blocks, block_size, q.dtype
        )
        self.assertIs(first, reused)
        other_weights = weights * 2
        self.assertTrue(
            torch.equal(
                score(raw_kv, reused, other_weights),
                uncached(raw_kv, blocks, other_weights),
            )
        )
        for owner, kv, candidates in ((1, other_kv, blocks), (0, raw_kv, later_blocks)):
            schedule = _sparse_decode_schedule(
                plan, owner, page_size, candidates, block_size, q.dtype
            )
            self.assertIsNot(schedule, first)
            actual = score(kv, schedule, weights)
            self.assertTrue(torch.equal(actual, uncached(kv, candidates, weights)))
            self.assertFalse(torch.equal(actual, uncached(raw_kv, blocks, weights)))

        # Replay reads the current candidate IDs and K at their captured addresses.
        captured_plan = _DecodeMQAPlan(klen, pages, indices, 2 * page_size)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            schedule = _sparse_decode_schedule(
                captured_plan, 0, page_size, blocks, block_size, q.dtype
            )
            captured_first = score(raw_kv, schedule, weights)
            captured_reuse = score(raw_kv, schedule, other_weights)
        for kv, candidates in ((raw_kv, blocks), (other_kv, later_blocks)):
            raw_kv.copy_(kv)
            blocks.copy_(candidates)
            graph.replay()
            self.assertTrue(
                torch.equal(captured_first, uncached(kv, candidates, weights))
            )
            self.assertTrue(
                torch.equal(captured_reuse, uncached(kv, candidates, other_weights))
            )


if __name__ == "__main__":
    unittest.main()
