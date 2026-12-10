import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import msgspec
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
from sglang.srt.speculative.dspark_components.dspark_verify import (
    DsparkVerifyEpilogue,
    TargetVerifyExecutor,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")
register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd")

BS, STRIDE, VOCAB = 3, 5, 50


class _RecordingTpSync:
    def __init__(self):
        self.calls = []

    def sync(self, site, values):
        self.calls.append((site, values.clone()))
        return values


def _greedy_inputs():
    torch.manual_seed(0)
    candidates = torch.randint(0, VOCAB, (BS, STRIDE))
    target_predict = torch.randint(0, VOCAB, (BS, STRIDE))
    # Rows match the drafts for 0, 2 and all positions.
    target_predict[1, :2] = candidates[1, 1:3]
    target_predict[2, :-1] = candidates[2, 1:]
    logits = torch.randn(BS * STRIDE, VOCAB)
    logits.scatter_(1, target_predict.view(-1, 1), 100.0)
    prefix_lens = torch.tensor([7, 11, 13], dtype=torch.int64)
    return candidates, logits, prefix_lens


class TestAcceptTailParity(CustomTestCase):
    def _run(self, simulated_correct_len, verify_lens, inputs=None):
        candidates, logits, prefix_lens = _greedy_inputs() if inputs is None else inputs
        draft_tokens = candidates[:, 1:].contiguous()

        graph_sync = _RecordingTpSync()
        epilogue = DsparkVerifyEpilogue(
            max_bs=BS + 1,
            verify_num_draft_tokens=STRIDE,
            device="cpu",
            tp_sync=graph_sync,
            simulated_correct_len=simulated_correct_len,
        )
        epilogue._accept(
            candidates=candidates,
            logits=logits,
            draft_tokens=draft_tokens,
            seq_lens=prefix_lens,
            cutoff_verify_lens=verify_lens,
        )
        graph = epilogue.read_accept(BS)

        eager_sync = _RecordingTpSync()
        target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                model_config=SimpleNamespace(
                    hf_text_config=SimpleNamespace(model_type="test")
                )
            ),
            random_seed=0,
        )
        executor = TargetVerifyExecutor(
            target_worker=target_worker,
            gamma=STRIDE - 1,
            verify_num_draft_tokens=STRIDE,
            model_runner=None,
            kv_injector=None,
            tp_sync=eager_sync,
            simulated_correct_len=simulated_correct_len,
        )
        eager = executor.accept_and_finalize(
            folded_accept=False,
            bs=BS,
            verify_ids_2d=candidates,
            target_logits=logits,
            draft_block=DraftBlockResult(
                draft_tokens=draft_tokens,
                corrected_logits=None,
                greedy_mask=torch.ones(BS, dtype=torch.bool),
                temperatures=torch.ones(BS),
                greedy_draft=True,
            ),
            sampling_info=None,
            draft_input=None,
            layout=None
            if verify_lens is None
            else SimpleNamespace(verify_lens=verify_lens),
            prefix_lens=prefix_lens,
            draft_tokens=draft_tokens,
        )

        got, want = msgspec.structs.asdict(graph), msgspec.structs.asdict(eager)
        for field, value in want.items():
            self.assertTrue(
                torch.equal(got[field].cpu().long(), value.cpu().long()), field
            )
        self.assertEqual(
            [site for site, _ in graph_sync.calls],
            [SpecTpSyncSite.DSPARK_ACCEPT_GRAPH] * 3,
        )
        self.assertEqual(
            [site for site, _ in eager_sync.calls],
            [SpecTpSyncSite.DSPARK_ACCEPT_GREEDY] * 3,
        )
        for (_, graph_values), (_, eager_values) in zip(
            graph_sync.calls, eager_sync.calls
        ):
            self.assertTrue(torch.equal(graph_values, eager_values))
        return eager

    def test_simulated_greedy_reuses_row_predictions(self):
        """A simulated length must select an existing row prediction, without
        gathering full vocabulary rows and reducing the same logits twice."""

        class TrackVocabReads(TorchDispatchMode):
            def __init__(self):
                self.argmax_calls = 0

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func is torch.ops.aten.index_select.default:
                    if args[0].ndim == 2 and args[0].shape[1] == VOCAB:
                        raise AssertionError("simulated bonus gathered vocabulary rows")
                if func is torch.ops.aten.argmax.default:
                    self.argmax_calls += 1
                return func(*args, **(kwargs or {}))

        candidates, logits, prefix_lens = _greedy_inputs()
        predictions = logits.argmax(-1).view(BS, STRIDE)
        for correct in (0, 1, STRIDE - 1):
            with self.subTest(correct=correct):
                with TrackVocabReads() as reads:
                    result = self._run(torch.tensor([correct]), None)
                # One vocabulary reduction in each of the eager and graph paths.
                self.assertEqual(reads.argmax_calls, 2)
                torch.testing.assert_close(result.bonus, predictions[:, correct])
                torch.testing.assert_close(
                    result.new_seq_lens, prefix_lens + correct + 1
                )
                expected = torch.zeros_like(candidates)
                expected[:, :correct] = candidates[:, 1 : correct + 1]
                expected[:, correct] = predictions[:, correct]
                torch.testing.assert_close(result.out_tokens, expected)

    def test_graph_accept_matches_eager_greedy(self):
        # Row 1 has a 2-token budget, so its 2 correct drafts are capped to 1.
        ragged = torch.tensor([STRIDE, 2, 3], dtype=torch.int64)
        for simulated in (None, 1):
            for verify_lens in (None, ragged):
                with self.subTest(simulated=simulated, ragged=verify_lens is not None):
                    simulated_correct_len = (
                        None if simulated is None else torch.tensor([simulated])
                    )
                    self._run(simulated_correct_len, verify_lens)

    def test_simulated_bonus_preserves_nan_and_tie_selection(self):
        candidates, logits, prefix_lens = _greedy_inputs()
        correct = 1
        rows = logits.view(BS, STRIDE, VOCAB)
        rows[:, correct].fill_(-1)
        rows[0, correct, [13, 7]] = float("nan")
        rows[1, correct, [9, 2]] = 100
        rows[2, correct, [17, 4]] = float("inf")
        result = self._run(
            torch.tensor([correct]), None, inputs=(candidates, logits, prefix_lens)
        )
        torch.testing.assert_close(result.bonus, torch.tensor([7, 2, 4]))


class _NoSiteTpSync(_RecordingTpSync):
    def enabled(self, site):
        return False


class _AllSitesTpSync(_RecordingTpSync):
    def enabled(self, site):
        return True


def _verify_out(logits):
    # A static verify graph's output always carries the target hidden states.
    return SimpleNamespace(
        next_token_logits=logits,
        hidden_states=logits.new_zeros(logits.shape[0], 4),
    )


def _verify_batch(candidates, prefix_lens):
    rows = candidates.numel()
    return SimpleNamespace(
        batch_size=BS,
        input_ids=candidates.view(-1),
        seq_lens=prefix_lens,
        req_pool_indices=torch.arange(BS, device=candidates.device),
        out_cache_loc=candidates.new_zeros(rows),
        positions=candidates.new_zeros(rows),
    )


class TestFusedStaticAcceptTail(CustomTestCase):
    """SGLANG_DSPARK_FUSED_ACCEPT_TAIL: the one-launch accept tail (the Triton kernel on
    CUDA) writes what the static epilogue's separate ops write."""

    def _static_accept(self, *, fused, simulated, tp_sync, device="cpu"):
        candidates, logits, prefix_lens = (t.to(device) for t in _greedy_inputs())
        epilogue = DsparkVerifyEpilogue(
            max_bs=BS + 1,
            verify_num_draft_tokens=STRIDE,
            device=device,
            tp_sync=tp_sync,
            simulated_correct_len=simulated,
            fused_accept_tail=fused,
        )
        epilogue._static_epilogue(
            _verify_out(logits), _verify_batch(candidates, prefix_lens)
        )
        return epilogue

    def test_fused_matches_separate_ops(self):
        devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
        for device in devices:
            for simulated in (None, torch.tensor([1], device=device)):
                with self.subTest(device=device, simulated=simulated is not None):
                    kw = dict(simulated=simulated, device=device)
                    fused = self._static_accept(
                        fused=True, tp_sync=_NoSiteTpSync(), **kw
                    )
                    self.assertTrue(fused._serves_accept_tail(BS))
                    separate = self._static_accept(
                        fused=False, tp_sync=_NoSiteTpSync(), **kw
                    )
                    got = msgspec.structs.asdict(fused.read_accept(BS))
                    ref = msgspec.structs.asdict(separate.read_accept(BS))
                    for field, value in ref.items():
                        self.assertTrue(torch.equal(got[field], value), field)

    def test_accept_site_broadcast_keeps_separate_ops(self):
        # Rank 0's results are broadcast between the ops; one kernel would skip it.
        sync = _AllSitesTpSync()
        epilogue = self._static_accept(fused=True, simulated=None, tp_sync=sync)
        self.assertFalse(epilogue._serves_accept_tail(BS))
        self.assertEqual(
            [site for site, _ in sync.calls], [SpecTpSyncSite.DSPARK_ACCEPT_GRAPH] * 3
        )

    def test_fused_tail_writes_block_lengths_and_future_relay(self):
        candidates, logits, prefix_lens = _greedy_inputs()
        epilogue = DsparkVerifyEpilogue(
            max_bs=BS + 2,
            verify_num_draft_tokens=STRIDE,
            device="cpu",
            tp_sync=_NoSiteTpSync(),
            simulated_correct_len=torch.tensor([1]),
            fused_accept_tail=True,
            post_fold=True,
        )
        epilogue.block_accept_lens_buf = torch.full((BS + 2,), -17, dtype=torch.int32)
        epilogue.future_relay = SimpleNamespace(
            new_seq_lens=torch.full((8,), -17, dtype=torch.int64),
            output_tokens=torch.full((8,), -17, dtype=torch.int64),
        )
        batch = _verify_batch(candidates, prefix_lens)
        batch.req_pool_indices = torch.tensor([1, 3, 5])
        epilogue._static_epilogue(_verify_out(logits), batch)
        result = epilogue.read_accept(BS)
        torch.testing.assert_close(
            epilogue.block_accept_lens_buf[:BS], result.commit_lens
        )
        torch.testing.assert_close(
            epilogue.block_accept_lens_buf[BS:],
            torch.full((2,), -17, dtype=torch.int32),
        )
        for actual, values in (
            (epilogue.future_relay.new_seq_lens, result.new_seq_lens),
            (epilogue.future_relay.output_tokens, result.bonus),
        ):
            expected = torch.full_like(actual, -17)
            expected[batch.req_pool_indices] = values
            torch.testing.assert_close(actual, expected)

    def test_accept_site_broadcast_keeps_separate_ops_under_simulate_fold(self):
        # A simulated run keeps the separate ops that real serving runs here.
        epilogue = DsparkVerifyEpilogue(
            max_bs=BS + 1,
            verify_num_draft_tokens=STRIDE,
            device="cpu",
            tp_sync=_AllSitesTpSync(),
            simulated_correct_len=torch.tensor([1]),
            simulate_fold=True,
            fused_accept_tail=True,
        )
        self.assertTrue(epilogue.simulate_fold)
        self.assertFalse(epilogue._serves_accept_tail(BS))


class TestNpuStaticAcceptTailSelection(CustomTestCase):
    def test_npu_default_is_limited_to_arch35_static_dsv41(self):
        from sglang.srt.environ import envs
        from sglang.srt.speculative.dspark_components import dspark_worker_v2 as worker

        hardware = ModuleType("sglang.srt.hardware_backend.npu.utils")
        hardware.is_npu_arch35 = lambda: True
        with patch.dict(sys.modules, {hardware.__name__: hardware}):
            with patch.object(worker, "_is_npu", True):
                with envs.SGLANG_NPU_DSV41_FUSED_ACCEPT_TAIL.override(""):
                    self.assertTrue(
                        worker._fused_static_accept_tail_enabled(dsv41_static=True)
                    )
                    self.assertFalse(
                        worker._fused_static_accept_tail_enabled(dsv41_static=False)
                    )
                    hardware.is_npu_arch35 = lambda: False
                    self.assertFalse(
                        worker._fused_static_accept_tail_enabled(dsv41_static=True)
                    )
                    hardware.is_npu_arch35 = lambda: True
                with envs.SGLANG_NPU_DSV41_FUSED_ACCEPT_TAIL.override(False):
                    self.assertFalse(
                        worker._fused_static_accept_tail_enabled(dsv41_static=True)
                    )
            with patch.object(worker, "_is_npu", False):
                for enabled in (False, True):
                    with envs.SGLANG_DSPARK_FUSED_ACCEPT_TAIL.override(enabled):
                        self.assertEqual(
                            worker._fused_static_accept_tail_enabled(dsv41_static=True),
                            enabled,
                        )


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestSimBonusSharedLength(CustomTestCase):
    def test_a_stride_0_view_of_the_shared_length_reads_like_a_full_tensor(self):
        """The simulated bonus takes the one shared length as expand(bs) of its [1]
        buffer (no copy in the graph); the partials equal those of a [bs] tensor."""
        from sglang.kernels.ops.speculative.dspark.simulated_bonus import (
            simulated_bonus_partials_graph,
        )

        bs, rows = 8, 6
        shared = torch.tensor([2], dtype=torch.int64, device="cuda")
        args = dict(
            target_logits=torch.randn(bs * rows, 9000, device="cuda"),
            temperatures=torch.ones(bs, device="cuda"),
            seed=torch.tensor([77], dtype=torch.int32, device="cuda"),
            bs=bs,
            rows_per_request=rows,
        )
        view = simulated_bonus_partials_graph(correct_len=shared.expand(bs), **args)
        full = simulated_bonus_partials_graph(correct_len=shared.repeat(bs), **args)
        self.assertTrue(torch.equal(view[0], full[0]))
        self.assertTrue(torch.equal(view[1], full[1]))


if __name__ == "__main__":
    unittest.main()
