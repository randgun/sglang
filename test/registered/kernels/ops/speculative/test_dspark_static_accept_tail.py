"""Static accept results, padded buffers, and unconditional FutureMap publication."""

import unittest

import torch

from sglang.kernels.ops.speculative.dspark.static_accept_tail import (
    static_accept_tail,
    static_accept_tail_torch,
)
from sglang.test.ci.ci_register import register_cpu_ci, register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
# Backend-specific: exercise explicit Ascend Triton dispatch and output writes;
# graph capture/replay coverage is in the matching manual verify-tail script.
register_npu_ci(est_time=10, suite="extra-a-test-npu")

_SENTINEL = -993


def _check_case(
    test, fn, device, bs, stride, simulated, gate, extras=True, sampled_parts=False
):
    capacity = bs + 3
    target = torch.arange(bs * stride, dtype=torch.int64).view(bs, stride) + 2**40
    candidates = torch.full((bs, stride + 2), -1, dtype=torch.int64)[:, :stride]
    candidates[:, 0] = 42
    candidates[:, 1:] = target[:, :-1]
    for row in range(bs):
        count = row % stride
        if count < stride - 1:
            candidates[row, count + 1] += 1
    seq_lens = torch.arange(bs, dtype=torch.int64) + 4096
    verify_lens = torch.arange(bs, dtype=torch.int64) % (stride + 1)
    req_ids = torch.arange(bs, dtype=torch.int64) * 2
    outputs = {
        name: torch.full((capacity,), _SENTINEL, dtype=dtype, device=device)
        for name, dtype in (
            ("correct_len_out", torch.int64),
            ("bonus_out", torch.int64),
            ("cap_trim_lens_out", torch.int32),
            ("commit_lens_out", torch.int32),
            ("new_seq_lens_out", torch.int64),
            ("gated_commit_lens_out", torch.int32),
            ("block_accept_lens_out", torch.int32),
        )
    }
    token_storage = torch.full(
        (capacity, stride + 2), _SENTINEL, dtype=torch.int64, device=device
    )
    outputs["out_tokens_out"] = token_storage[:, :stride]
    future_seq = torch.full((bs * 2 + 3,), _SENTINEL, dtype=torch.int64, device=device)
    future_token = torch.full_like(future_seq, _SENTINEL)
    if not extras:
        outputs.pop("block_accept_lens_out")
    kw = dict(
        candidates=candidates.to(device),
        target_predict=target.flatten().to(device),
        seq_lens=seq_lens.to(device),
        verify_lens=verify_lens.to(device),
        gate=torch.tensor([gate], dtype=torch.int32, device=device),
        simulated_correct_len=(
            torch.tensor([simulated], dtype=torch.int64, device=device)
            if simulated is not None
            else None
        ),
        **outputs,
    )
    if extras:
        kw.update(
            req_pool_indices=req_ids.to(device),
            future_seq_lens_out=future_seq,
            future_tokens_out=future_token,
        )
    if sampled_parts:
        # Tied partition maxima must select the smaller token ID, independently
        # of the target argmax used for acceptance length.
        kw["bonus_parts"] = (
            torch.tensor([[1.0, 5.0, 5.0, 0.0]], device=device)
            .expand(bs, -1)
            .contiguous(),
            (torch.arange(bs)[:, None] + torch.tensor([[9, 3, 2, 4]])).int().to(device),
            1000,
        )
    fn(**kw)
    expected_future_seq = torch.full_like(future_seq, _SENTINEL, device="cpu")
    expected_future_token = torch.full_like(future_token, _SENTINEL, device="cpu")
    for row in range(bs):
        correct = row % stride if simulated is None else simulated
        bonus = row + 2 if sampled_parts else int(target[row, correct])
        expected = dict(
            correct_len_out=correct,
            bonus_out=bonus,
            cap_trim_lens_out=0,
            commit_lens_out=correct + 1,
            new_seq_lens_out=int(seq_lens[row]) + correct + 1,
            gated_commit_lens_out=min(correct + 1, int(verify_lens[row])) * gate,
        )
        if extras:
            expected["block_accept_lens_out"] = correct + 1
        for name, value in expected.items():
            test.assertEqual(int(outputs[name][row].cpu()), value, (row, name))
        tokens = candidates[row, 1 : correct + 1].tolist()
        tokens += [bonus] + [0] * (stride - correct - 1)
        test.assertEqual(outputs["out_tokens_out"][row].cpu().tolist(), tokens)
        # FutureMap publication follows the old unconditional scatter even for
        # gate=0 and verify_lens=0. Slot zero is a valid dummy destination.
        if extras:
            expected_future_seq[int(req_ids[row])] = expected["new_seq_lens_out"]
            expected_future_token[int(req_ids[row])] = bonus
    for value in outputs.values():
        test.assertTrue(bool((value[bs:].cpu() == _SENTINEL).all()))
    test.assertTrue(bool((token_storage[:, stride:].cpu() == _SENTINEL).all()))
    torch.testing.assert_close(future_seq.cpu(), expected_future_seq)
    torch.testing.assert_close(future_token.cpu(), expected_future_token)


class TestStaticAcceptTail(CustomTestCase):
    def test_cpu_reference_extra_outputs_and_sentinels(self):
        for bs, stride in ((1, 1), (3, 4), (5, 8)):
            for simulated in (None, 0, stride - 1):
                for gate in (0, 1):
                    with self.subTest(bs=bs, stride=stride, sim=simulated, gate=gate):
                        _check_case(
                            self,
                            static_accept_tail_torch,
                            "cpu",
                            bs,
                            stride,
                            simulated,
                            gate,
                        )

    def test_public_cpu_dispatch_with_and_without_extra_outputs(self):
        for extras in (False, True):
            _check_case(self, static_accept_tail, "cpu", 3, 4, None, 1, extras)

    def test_cpu_partial_bonus_and_empty_batch(self):
        for simulated in (None, 0, 3):
            _check_case(
                self,
                static_accept_tail_torch,
                "cpu",
                3,
                4,
                simulated,
                0,
                sampled_parts=True,
            )
        _check_case(self, static_accept_tail, "cpu", 0, 4, None, 1)

    def test_relay_requires_complete_contiguous_inputs(self):
        for invalid in ("missing", "short", "strided"):
            with self.subTest(invalid=invalid):

                def call_invalid(**kw):
                    if invalid == "missing":
                        kw.pop("future_tokens_out")
                    elif invalid == "short":
                        kw["req_pool_indices"] = kw["req_pool_indices"][:-1]
                    else:
                        kw["req_pool_indices"] = torch.arange(6)[::2]
                    static_accept_tail(**kw)

                with self.assertRaises(ValueError):
                    _check_case(self, call_invalid, "cpu", 3, 4, None, 1)

    def test_npu_outputs_and_sentinels(self):
        try:
            import torch_npu  # noqa: F401
        except ImportError:
            self.skipTest("requires torch_npu")
        if not torch.npu.is_available():
            self.skipTest("requires NPU")
        for simulated in (None, 0, 3):
            for gate in (0, 1):
                with self.subTest(sim=simulated, gate=gate):
                    _check_case(self, static_accept_tail, "npu", 8, 4, simulated, gate)
        _check_case(self, static_accept_tail, "npu", 8, 4, 3, 0, sampled_parts=True)


if __name__ == "__main__":
    unittest.main()
