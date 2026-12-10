"""CPU routing checks for SWA-only raw replay lengths; NPU tests cover the kernel."""

import __future__
import ast
import logging
import sys
import unittest
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed.tensor  # Preload registrations before sys.modules patches.

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

SOURCE = (
    Path(__file__).resolve().parents[5]
    / "python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py"
)


def backend_methods(namespace):
    """Execute the actual orchestration, excluding imports of device libraries."""
    tree = ast.parse(SOURCE.read_text())
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "DeepseekV4AscendAttnBackend"
    )
    names = {
        "_try_refresh_swa_only_draft_metadata",
        "_draft_metadata_glue_enabled",
        "_refresh_swa_only_draft_metadata",
        "_refresh_draft_metadata_glue",
        "_build_dsv4_graph_replay_ctx",
        "_resolve_replay_lengths",
        "_apply_dsv4_graph_metadata",
    }
    methods = [
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    assert len(methods) == len(names)
    exec(
        compile(
            ast.Module(body=methods, type_ignores=[]),
            str(SOURCE),
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        namespace,
    )
    return {name: namespace[name] for name in names}


class TestRawDraftReplayLengths(CustomTestCase):
    def setUp(self):
        self.flag = SimpleNamespace(get=lambda: True)
        self.capture = False
        namespace = dict(
            torch=torch,
            SimpleNamespace=SimpleNamespace,
            envs=SimpleNamespace(SGLANG_NPU_DSV41_DRAFT_META_GLUE_FUSED=self.flag),
            _dsv41_is_capturing=lambda: self.capture,
            logger=logging.getLogger(__name__),
        )
        self.backend = SimpleNamespace(
            _draft_uses_528b=True,
            _dsv4_is_v41_model=True,
            _dsv4_has_low_ratio=False,
            _dsv4_has_c4=False,
            _dsv4_has_c128=False,
            _is_dspark_draft_worker=True,
            _draft_swa_ring_size=256,
            page_size=128,
            _dsv4_graph_tokens_per_req=3,
            _dsv4_sliding_window_size=128,
            token_to_kv_pool=SimpleNamespace(swa_valid_from=None),
        )
        for name, method in backend_methods(namespace).items():
            setattr(self.backend, name, MethodType(method, self.backend))
        self.backend._dspark_ragged_verify_layout = lambda batch: getattr(
            batch, "ragged", None
        )
        self.fm = SimpleNamespace(
            dsv4_explicit_state_block_tables=False,
            ori_sparse_indices=torch.empty(9, 1, 256, dtype=torch.int32),
            ori_topk_length=torch.empty(9, 1, dtype=torch.int32),
            swa_page_table=torch.empty(3, 8, dtype=torch.int32),
            actual_seq_lengths_kv=torch.empty(3, dtype=torch.int32),
            swa_loc=torch.empty(9, dtype=torch.int64),
            dsv4_cycle_state_block_table=torch.empty(3, dtype=torch.int32),
            dsv41_verify_metadata_out_of_graph=True,
        )
        self.backend.forward_metadata = self.fm
        self.backend._stage_dsv4_graph_block_tables = lambda *args: self.fm
        self.backend._refresh_graph_kernel_metadata = lambda ctx: None
        self.fallback_ctx = None

        def fallback(ctx):
            self.fallback_ctx = ctx
            self.backend._refresh_swa_only_draft_metadata(ctx)

        self.backend._refresh_dsv4_graph_replay = fallback
        self.fail_once = False
        self.kernel_inputs = []
        module = ModuleType("sglang.srt.hardware_backend.npu.dsv4.draft_swa_indices")
        module.DraftSWAReplay = SimpleNamespace

        def external_kernel(seq_lens, requests, floor, table, slots, lengths, **kwargs):
            if self.fail_once:
                self.fail_once = False
                raise RuntimeError("vendor launch unavailable")
            replay = kwargs["replay"]
            self.kernel_inputs.append((seq_lens, replay.final_seq_lens))
            live = torch.zeros_like(seq_lens, dtype=torch.int32)
            live[: replay.live_requests] = seq_lens[: replay.live_requests].int()
            final = replay.final_seq_lens
            if final is None:
                final = live + kwargs["draft_width"]
            replay.actual_seq_lengths_kv.copy_(
                torch.where(live > 0, final, live).clamp(min=1)
            )
            replay.swa_loc.copy_(
                requests.repeat_interleave(kwargs["draft_width"]) * kwargs["ring_size"]
                + replay.positions.remainder(kwargs["ring_size"])
            )
            replay.cycle_state.copy_(requests.int())

        module.build_draft_swa_slots = external_kernel
        self.enterContext(patch.dict(sys.modules, {module.__name__: module}))
        mode = SimpleNamespace(is_target_verify=lambda: True, is_idle=lambda: False)
        self.batch = SimpleNamespace(
            forward_mode=mode,
            batch_size=3,
            num_padding=1,
            seq_lens=torch.tensor([257, 0, 99999], dtype=torch.int64),
            seq_lens_cpu=None,
            req_pool_indices=torch.tensor([6, 3, 7]),
            positions=torch.tensor([257, 258, 259, 0, 1, 2, 0, 1, 2]),
        )

    def apply(self):
        self.backend._apply_dsv4_graph_metadata(
            metadata_key=3, forward_batch=self.batch, in_capture=False
        )

    def check_outputs(self):
        self.assertEqual(self.fm.actual_seq_lengths_kv.tolist(), [260, 1, 1])
        torch.testing.assert_close(
            self.fm.swa_loc,
            self.batch.req_pool_indices.repeat_interleave(3) * 256
            + self.batch.positions.remainder(256),
        )
        torch.testing.assert_close(
            self.fm.dsv4_cycle_state_block_table, self.batch.req_pool_indices.int()
        )

    def test_raw_lengths_preserve_live_padding_and_metadata_outputs(self):
        self.apply()
        self.check_outputs()
        self.assertIsNone(self.fallback_ctx)
        self.assertIs(self.kernel_inputs[0][0], self.batch.seq_lens)
        self.assertIsNone(self.kernel_inputs[0][1])

    def test_disabled_fast_path_retains_materialized_padding(self):
        self.flag.get = lambda: False
        self.apply()
        self.check_outputs()
        self.assertEqual(self.fallback_ctx.live_seq_lens.tolist(), [257, 0, 0])
        self.assertEqual(self.fallback_ctx.final_seq_lens.tolist(), [260, 3, 3])

    def test_eager_launch_failure_rebuilds_complete_context(self):
        self.fail_once = True
        self.apply()
        self.check_outputs()
        self.assertTrue(self.backend._draft_glue_failed)
        self.assertEqual(self.fallback_ctx.live_seq_lens.tolist(), [257, 0, 0])
        self.assertEqual(self.fallback_ctx.final_seq_lens.tolist(), [260, 3, 3])

    def test_capture_launch_failure_propagates(self):
        self.capture = True
        self.fail_once = True
        with self.assertRaisesRegex(RuntimeError, "vendor launch"):
            self.apply()
        self.assertIsNone(self.fallback_ctx)

    def test_outside_swa_only_contract_is_rejected(self):
        for field, value in (
            ("_is_dspark_draft_worker", False),
            ("_draft_uses_528b", False),
            ("_dsv4_has_low_ratio", True),
            ("_dsv4_has_c4", True),
            ("_dsv4_has_c128", True),
            ("_dsv4_is_v41_model", False),
        ):
            with self.subTest(field=field), patch.object(self.backend, field, value):
                self.assertFalse(
                    self.backend._try_refresh_swa_only_draft_metadata(self.batch)
                )
        self.batch.ragged = object()
        self.assertFalse(self.backend._try_refresh_swa_only_draft_metadata(self.batch))
        self.batch.ragged = None
        self.batch.actual_forward_mode = SimpleNamespace(is_idle=lambda: True)
        self.assertFalse(self.backend._try_refresh_swa_only_draft_metadata(self.batch))
        self.assertEqual(self.kernel_inputs, [])


if __name__ == "__main__":
    unittest.main()
