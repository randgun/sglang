import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.models import deepseek_v4_npu_reader_graph as reader
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestReaderGraph(unittest.TestCase):
    def test_producers_break_runs_and_singletons_stay_eager(self):
        def layer(indexer=None, engram=None, compressor=None):
            return SimpleNamespace(
                engram=engram,
                self_attn=SimpleNamespace(
                    indexer=indexer, compressor=compressor, compress_ratio=1
                ),
            )

        layers = [
            layer(),
            layer(),
            layer(indexer=True),
            layer(),
            layer(engram=True),
            layer(compressor=True),
            layer(),
            layer(),
        ]
        blocks = reader.reader_blocks(layers, 0, len(layers))
        self.assertEqual(
            [(start, end) for start, (end, _, _) in blocks.items()], [(0, 2), (6, 8)]
        )
        self.assertEqual(blocks[6][2], tuple(layers[6:]))

    def test_all_peers_must_choose_the_same_phase(self):
        runner = reader.TailReaderGraph()
        parallel = SimpleNamespace(
            tp_size=8, tp_group=SimpleNamespace(cpu_group=object())
        )
        for last, expected in [(3, 3), (0, 0), (1, 0)]:

            def gather(out, local, *, group):
                self.assertIs(group, parallel.tp_group.cpu_group)
                out.fill_(local.item())
                out[-1] = last

            with patch.object(reader, "all_gather_single", gather):
                self.assertEqual(runner._phase(3, parallel), expected)

    def test_pending_shapes_stay_bounded_and_refit_clears_cache(self):
        runner = reader.TailReaderGraph()
        runner._inspect_inputs = Mock(side_effect=[(i, {}) for i in range(6)])
        with (
            patch.object(reader, "get_parallel"),
            patch.object(runner, "_phase", return_value=0),
        ):
            for _ in range(6):
                self.assertIsNone(runner.try_run(*[None] * 9))
        self.assertEqual(set(runner.warm), {4, 5})
        runner.captures[4] = object()
        runner.clear()
        self.assertFalse(runner.warm)
        self.assertFalse(runner.captures)

    def test_shifted_swa_page_fails_validation(self):
        page = torch.arange(8, dtype=torch.uint8)
        reader._expect_equal((page,), (page.clone(),), "SWA")
        with self.assertRaisesRegex(ValueError, "SWA"):
            reader._expect_equal((page,), (page.roll(1),), "SWA")

    def test_verified_blocks_share_one_vote(self):
        state = reader.mhc.HcState(torch.ones(2))
        key = ("captured",)
        layers = ()
        args = (None, None, None, None, state, None, None, None)
        blocks = {}
        for start in range(5):
            runner = reader.TailReaderGraph(checks=1)
            runner._inspect_inputs = Mock(return_value=(key, {}))
            capture = Mock(comparisons=1, output=reader._state_tensors(state))
            runner.captures[key] = capture
            blocks[start] = (start + 1, runner, layers)

        first = blocks[0][1]
        with (
            patch.object(reader, "get_parallel"),
            patch.object(
                reader.TailReaderGraph, "_phase", side_effect=lambda local, _: local
            ) as vote,
        ):
            plan, _, agreed = first.agree_on_replay(blocks, *args)
            self.assertTrue(agreed)
            for _, runner, _ in blocks.values():
                runner.try_run(layers, *args, replay_key=plan)
                runner.captures[key].graph.replay.assert_called_once()
            vote.assert_called_once()

            blocks[3][1].captures[key].comparisons = 0
            self.assertFalse(first.agree_on_replay(blocks, *args)[2])
            blocks[3][1].captures[key].comparisons = 1
            blocks[2][1].captures[key].output = (torch.ones(3),)
            self.assertFalse(first.agree_on_replay(blocks, *args)[2])

    def test_peer_can_decline_and_committed_plan_rejects_changed_inputs(self):
        state = reader.mhc.HcState(torch.ones(2))
        runner = reader.TailReaderGraph(checks=1)
        runner._inspect_inputs = Mock(return_value=("ready", {}))
        runner.captures["ready"] = Mock(
            comparisons=1, output=reader._state_tensors(state)
        )
        args = (None, None, None, None, state, None, None, None)
        with (
            patch.object(reader, "get_parallel"),
            patch.object(runner, "_phase", return_value=0),
        ):
            self.assertFalse(runner.agree_on_replay({0: (2, runner, ())}, *args)[2])
            with self.assertRaisesRegex(RuntimeError, "changed"):
                runner.try_run((), *args, replay_key="other")
            runner.captures["ready"].graph.replay.assert_not_called()
