import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.models import deepseek_v4_npu_reader_graph as reader
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestReaderGraph(unittest.TestCase):
    def test_reader_geometry_handles_four_requests_and_unsupported_shapes(self):
        runner = reader.TailReaderGraph()
        mode = SimpleNamespace(is_extend=lambda: True, is_target_verify=lambda: False)
        metadata = SimpleNamespace(kernel_metadata={})
        backend = SimpleNamespace(
            forward_metadata=metadata,
            tail_forward_metadata=metadata,
            request_window=None,
            token_to_kv_pool=SimpleNamespace(),
        )
        for counts, batch_size, local_rows, eligible in (
            ([128] * 8, 1, 128, True),
            ([512] * 8, 4, 512, True),
            ([512] * 7 + [128], 4, 512, False),
            ([512] * 7, 4, 512, False),
            ([512] * 8, 1, 512, False),
            ([512] * 8, 4, 128, False),
            ([256] * 8, 2, 256, False),
            ([1024] * 8, 8, 1024, False),
            ([0] * 8, 0, 0, False),
        ):
            with self.subTest(counts=counts, batch_size=batch_size, rows=local_rows):
                positions = torch.arange(local_rows)
                batch = SimpleNamespace(
                    batch_size=batch_size,
                    seq_lens_cpu=[131072] * batch_size,
                    extend_seq_lens_cpu=[4096] * batch_size,
                    extend_prefix_lens_cpu=[126976] * batch_size,
                    forward_mode=mode,
                )
                tail = SimpleNamespace(swa_out_cache_loc=positions)
                state = reader.mhc.HcState(torch.empty(local_rows, 4))
                with (
                    patch.object(
                        reader,
                        "get_forward_context",
                        return_value=SimpleNamespace(moe_num_token_non_padded=None),
                    ),
                    patch.object(
                        torch,
                        "npu",
                        SimpleNamespace(is_current_stream_capturing=lambda: False),
                        create=True,
                    ),
                ):
                    key, inputs = runner.prepare_inputs(
                        backend,
                        tail,
                        counts,
                        batch,
                        state,
                        positions,
                        positions,
                        positions,
                    )
                self.assertEqual(key is not None, eligible)
                if eligible:
                    self.assertIs(inputs["slots"], positions)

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
        runner.prepare_inputs = Mock(side_effect=[(i, {}) for i in range(6)])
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

    def test_capture_uses_staged_lengths_instead_of_the_eager_batch_cache(self):
        from dataclasses import dataclass

        import msgspec

        @dataclass
        class Context:
            moe_num_token_non_padded: object = None

        class Tail(msgspec.Struct):
            positions: object
            swa_out_cache_loc: object

        lengths = torch.tensor([128])
        cache = {1: (lengths.clone(), None)}
        metadata = SimpleNamespace(
            kernel_metadata={},
            late_layer_tail=Tail(None, None),
            dsv41_prefill_index_lengths=cache,
        )
        inputs = {f"batch:{k}": None for k in reader._BATCH_FIELDS}
        inputs.update({f"reader:{k}": None for k in reader._READER_FIELDS})
        inputs.update({"batch:seq_lens": lengths, "slots": None, "bound": None})
        with (
            patch.object(reader, "get_forward_context", return_value=Context()),
            patch.object(torch, "npu", SimpleNamespace(NPUGraph=Mock()), create=True),
        ):
            graph = reader._GraphInput(SimpleNamespace(), metadata, inputs)
        graph.stage(inputs)
        fixed = graph.batch.seq_lens
        graph.stage({**inputs, "batch:seq_lens": torch.tensor([256])})
        self.assertIsNone(graph.metadata.dsv41_prefill_index_lengths)
        self.assertIs(graph.batch.seq_lens, fixed)
        self.assertEqual(fixed.tolist(), [256])
        self.assertIs(metadata.dsv41_prefill_index_lengths, cache)
        self.assertEqual(cache[1][0].tolist(), [128])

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
            runner.prepare_inputs = Mock(return_value=(key, {}))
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
            plan = key
            agreed = first.agree_on_replay(blocks, key, state)
            self.assertTrue(agreed)
            for _, runner, _ in blocks.values():
                runner.try_run(layers, *args, replay_key=plan)
                runner.captures[key].graph.replay.assert_called_once()
            vote.assert_called_once()

            blocks[3][1].captures[key].comparisons = 0
            self.assertFalse(first.agree_on_replay(blocks, key, state))
            blocks[3][1].captures[key].comparisons = 1
            blocks[2][1].captures[key].output = (torch.ones(3),)
            self.assertFalse(first.agree_on_replay(blocks, key, state))

    def test_peer_can_decline_and_committed_plan_rejects_changed_inputs(self):
        state = reader.mhc.HcState(torch.ones(2))
        runner = reader.TailReaderGraph(checks=1)
        runner.prepare_inputs = Mock(return_value=("ready", {}))
        runner.captures["ready"] = Mock(
            comparisons=1, output=reader._state_tensors(state)
        )
        args = (None, None, None, None, state, None, None, None)
        with (
            patch.object(reader, "get_parallel"),
            patch.object(runner, "_phase", return_value=0),
        ):
            self.assertFalse(
                runner.agree_on_replay({0: (2, runner, ())}, "ready", state)
            )
            with self.assertRaisesRegex(RuntimeError, "changed"):
                runner.try_run((), *args, replay_key="other")
            runner.captures["ready"].graph.replay.assert_not_called()

    def test_validation_does_not_inherit_eager_swa_writes(self):
        slots = torch.tensor([2, 3, -1])
        cache = torch.arange(8, dtype=torch.uint8).reshape(4, 2)
        pool = SimpleNamespace(get_swa_buffer=lambda _: cache)
        backend = SimpleNamespace(page_size=2, token_to_kv_pool=pool)
        layer = SimpleNamespace(layer_id=21)
        pages = reader._SwaPages(backend, [layer], slots)
        before = pages.read()
        cache[1].fill_(91)  # Reference writes both slots.
        expected = pages.read()
        cache[2].fill_(64)  # A neighboring page must remain untouched.
        pages.restore(before)
        cache[1, 0] = 91  # Simulate a graph that omits the second slot.
        with self.assertRaisesRegex(ValueError, "SWA"):
            reader._expect_equal(expected, pages.read(), "SWA pages")
        cache[1, 1] = 91
        reader._expect_equal(expected, pages.read(), "SWA pages")
        self.assertEqual(cache[2].tolist(), [64, 64])

    def test_runner_rejects_replay_that_skips_the_cache_write(self):
        state = reader.mhc.HcState(torch.ones(2))
        cache = torch.zeros((3, 2), dtype=torch.uint8)
        backend = SimpleNamespace(
            page_size=2,
            token_to_kv_pool=SimpleNamespace(get_swa_buffer=lambda _: cache),
        )
        tail = SimpleNamespace(swa_out_cache_loc=torch.tensor([2, 3]))
        key = ((128,),)
        runner = reader.TailReaderGraph()
        runner.prepare_inputs = Mock(return_value=(key, {}))
        capture = Mock(comparisons=0, output=reader._state_tensors(state))
        runner.captures[key] = capture

        def eager(layers, current, *args):
            cache[1].fill_(9)
            return reader._state_tensors(current)

        args = (
            [SimpleNamespace(layer_id=21)],
            backend,
            tail,
            None,
            None,
            state,
            None,
            None,
            None,
        )
        with (
            patch.object(reader, "get_parallel"),
            patch.object(runner, "_phase", side_effect=lambda phase, _: phase),
            patch.object(reader, "_run_layers", side_effect=eager),
        ):
            with (
                self.assertLogs(reader.logger, level="ERROR"),
                self.assertRaisesRegex(RuntimeError, "validation failed"),
            ):
                runner.try_run(*args)
            capture.graph.replay.assert_called_once()
            self.assertEqual(capture.comparisons, 0)
            self.assertEqual(cache[1].tolist(), [0, 0])

            capture.graph.replay.side_effect = lambda: cache[1].fill_(9)
            runner.try_run(*args)
            self.assertEqual(capture.comparisons, 1)
