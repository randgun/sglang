"""Preserve NPU window KV data while omitting disabled history diagnostics."""

import unittest

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.environ import InvariantCheckLevel, envs
from sglang.srt.hardware_backend.npu.dsv4.npu_request_window import (
    NPURequestWindow,
    NPURequestWindowSpec,
    NPUWindowLayout,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class _RecordOperations(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.operations = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.operations.append(func)
        return func(*args, **(kwargs or {}))


def _window():
    spec = NPURequestWindowSpec(
        num_slots=2,
        layers=2,
        page_size=4,
        capacity=4,
        workspace_rows=8,
        row_dim=3,
        row_dtype=torch.uint8,
    )
    state = torch.arange(72, dtype=torch.uint8).reshape(2, 12, 3)
    tags = torch.full((2, 12), -1, dtype=torch.int64)
    workspace = torch.arange(101, 125, dtype=torch.uint8).reshape(8, 3)
    return NPURequestWindow(spec, state=state, tags=tags, workspace=workspace)


def _layout(*, direct: bool, history: bool = False):
    positions = torch.tensor([9, 10], dtype=torch.int64)
    # Request 1's four-row ring maps positions 9/10 to physical rows 5/6.
    destinations = torch.tensor([5, 6], dtype=torch.int64)
    empty = torch.empty(0, dtype=torch.int64)
    return NPUWindowLayout(
        req=torch.tensor([1, 1]),
        pos=positions,
        write_loc=(destinations if direct else torch.tensor([2, 3])).int(),
        indices=torch.tensor([[5, -1], [6, 5]], dtype=torch.int32),
        lengths=torch.tensor([1, 2], dtype=torch.int32),
        history_req=torch.tensor([1, 1]) if history else empty,
        history_pos=positions if history else empty,
        history_loc=torch.tensor([0, 1]) if history else empty,
        history_valid=torch.ones(2 if history else 0, dtype=torch.bool),
        history_src=destinations if history else empty,
        commit_mask=torch.ones(2, dtype=torch.bool),
        size=4,
        kv_lens=torch.tensor([4], dtype=torch.int32),
        commit_src=torch.tensor([2, 3]),
        commit_dst=destinations,
        commit_tags=positions,
        base=torch.tensor([0]),
        group_pages=torch.tensor([1]),
        group_pages_max=1,
        has_history=history,
        direct_ring=direct,
    )


class TestNPURequestWindowTags(CustomTestCase):
    def test_direct_commit_without_checks_launches_no_tensor_operations(self):
        """The direct writer has already committed KV before attention returns."""
        with envs.SGLANG_INVARIANT_CHECK.override(InvariantCheckLevel.OFF):
            window = _window()
            window.activate(_layout(direct=True))
            window.prepared = 1
            state, tags = window.state.clone(), window.tags.clone()
            with _RecordOperations() as recorded:
                window.commit(0)
            self.assertEqual(recorded.operations, [])
            self.assertTrue(torch.equal(window.state, state))
            self.assertTrue(torch.equal(window.tags, tags))
            self.assertIsNone(window.prepared)

    def test_staged_commit_without_checks_still_copies_kv(self):
        """Eliminating tag writes must not eliminate workspace-to-ring copies."""
        with envs.SGLANG_INVARIANT_CHECK.override(InvariantCheckLevel.OFF):
            window = _window()
            window.activate(_layout(direct=False))
            expected = window.state.clone()
            expected[1, 5:7] = window.workspace[2:4]
            tags = window.tags.clone()
            with _RecordOperations() as recorded:
                window.commit(1)
            self.assertTrue(torch.equal(window.state, expected))
            self.assertTrue(torch.equal(window.tags, tags))
            self.assertEqual(
                recorded.operations.count(torch.ops.aten.index_copy_.default), 1
            )

    def test_diagnostic_window_tracks_direct_writes_before_staged_reads(self):
        """A graph's direct-ring writes remain valid history for eager gathers."""
        for level in (InvariantCheckLevel.WARN, InvariantCheckLevel.STRICT):
            with self.subTest(level=level), envs.SGLANG_INVARIANT_CHECK.override(level):
                window = _window()
                window.activate(_layout(direct=True))
                window.graph_capture = True
                # Disabling reporting after capture must not stop the graph's
                # tag maintenance; later eager checks still consume the tags.
                with envs.SGLANG_INVARIANT_CHECK.override(InvariantCheckLevel.OFF):
                    for layer in range(2):
                        window.commit(layer)
                self.assertEqual(window.tags[:, 5:7].tolist(), [[9, 10], [9, 10]])

                window.graph_capture = False
                window.activate(_layout(direct=False, history=True))
                expected = window.state[1, 5:7].clone()
                self.assertIs(window.buffer(1), window.workspace)
                self.assertTrue(torch.equal(window.workspace[:2], expected))

    def test_reset_invalidates_history_in_diagnostic_mode(self):
        with envs.SGLANG_INVARIANT_CHECK.override(InvariantCheckLevel.STRICT):
            window = _window()
            window.activate(_layout(direct=True))
            window.commit(0)
            window.activate(_layout(direct=False, history=True))
            window.buffer(0)
            window.reset(torch.tensor([1]))
            self.assertTrue(torch.equal(window.tags[:, 4:8], torch.full((2, 4), -1)))
            self.assertIsNone(window.prepared)
            with self.assertRaisesRegex(RuntimeError, "swa_history_present"):
                window.buffer(0)

    def test_late_check_enable_does_not_validate_untracked_history(self):
        """Graph diagnostics are fixed when its window is constructed."""
        with envs.SGLANG_INVARIANT_CHECK.override(InvariantCheckLevel.OFF):
            window = _window()
            window.activate(_layout(direct=True))
            window.commit(0)
        with envs.SGLANG_INVARIANT_CHECK.override(InvariantCheckLevel.STRICT):
            window.activate(_layout(direct=False, history=True))
            expected = window.state[0, 5:7].clone()
            # Tags were deliberately never maintained for this window.
            self.assertTrue(torch.equal(window.tags, torch.full_like(window.tags, -1)))
            window.buffer(0)
            self.assertTrue(torch.equal(window.workspace[:2], expected))

    def test_legacy_async_assert_keeps_history_validation(self):
        with (
            envs.SGLANG_INVARIANT_CHECK.override(""),
            envs.SGLANG_ENABLE_ASYNC_ASSERT.override(True),
        ):
            window = _window()
            window.activate(_layout(direct=True))
            window.commit(0)
            self.assertEqual(window.tags[0, 5:7].tolist(), [9, 10])
            window.activate(_layout(direct=False, history=True))
            window.buffer(0)
            window.reset(torch.tensor([1]))
            with self.assertRaisesRegex(RuntimeError, "swa_history_present"):
                window.buffer(0)


if __name__ == "__main__":
    unittest.main()
