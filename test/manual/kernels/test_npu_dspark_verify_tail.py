"""Ascend DSpark greedy verify-tail parity, replay, and timing checks.

Run in the serving environment (torch_npu + sgl_kernel_npu installed):
  python test/manual/kernels/test_npu_dspark_verify_tail.py --iters 100
  python test/manual/kernels/test_npu_dspark_verify_tail.py --profile-dir /tmp/verify-tail

Defaults: B=8, T=4, M=32, V=129280. Both timed paths have the same return
contract; the baseline deliberately omits the cached target_predict argument.
The second comparison times the separate accept/FutureMap writes against the
fused static tail, including block lengths and FutureMap publication.
The TP observer checks sync-site order and values, not distributed HCCL traffic.
--cpu-oracle checks the standalone reference fixtures only, not NPU kernels.
"""

import argparse
import json
from contextlib import nullcontext
from types import SimpleNamespace

import torch

FIELDS = (
    "correct_len",
    "bonus",
    "cap_trim_lens",
    "commit_lens",
    "new_seq_lens",
    "out_tokens",
)


class SyncObserver:
    def __init__(self):
        self.record = False
        self.calls = []

    def enabled(self, site):
        return False

    def sync(self, site, values):
        if self.record:
            self.calls.append((int(site), values.detach().clone()))
        return values


def fixture(bs, stride, vocab, *, offset=0):
    winners = (torch.arange(bs * stride).reshape(bs, stride) * 29 + 13 + offset) % vocab
    logits = torch.full((bs * stride, vocab), -20.0)
    logits.scatter_(1, winners.reshape(-1, 1), 10.0)
    candidates = torch.zeros((bs, stride), dtype=torch.int64)
    candidates[:, 1:] = winners[:, :-1]
    for row in range(bs):
        real_correct = row % stride
        if real_correct < stride - 1:
            candidates[row, real_correct + 1] = (winners[row, real_correct] + 1) % vocab
    return SimpleNamespace(
        logits=logits,
        candidates=candidates,
        draft_tokens=candidates[:, 1:].contiguous(),
        seq_lens=torch.arange(bs, dtype=torch.int64) + 1024,
    )


def reference(data, simulated_len, cutoff):
    """Scalar request-by-request oracle, including rejected-slot zero padding."""
    bs, stride = data.candidates.shape
    predictions = data.logits.argmax(-1).view(bs, stride)
    correct, trim, bonus, tokens = [], [], [], []
    for row in range(bs):
        count = 0
        while count < stride - 1 and (
            data.candidates[row, count + 1] == predictions[row, count]
        ):
            count += 1
        capped = count if cutoff is None else max(0, min(count, int(cutoff[row]) - 1))
        trim.append(count - capped)
        count = capped if simulated_len is None else simulated_len
        correct.append(count)
        bonus.append(int(predictions[row, count]))
        tokens.append(
            data.draft_tokens[row, :count].tolist()
            + [bonus[-1]]
            + [0] * (stride - count - 1)
        )
    correct = torch.tensor(correct, dtype=torch.int64)
    commit = correct.to(torch.int32) + 1
    return SimpleNamespace(
        correct_len=correct,
        bonus=torch.tensor(bonus, dtype=torch.int64),
        cap_trim_lens=torch.tensor(trim, dtype=torch.int32),
        commit_lens=commit,
        new_seq_lens=data.seq_lens + commit,
        out_tokens=torch.tensor(tokens, dtype=torch.int64),
    )


def exceptional_logits(logits):
    result = torch.full_like(logits, -20.0)
    # Torch/NPU argmax selects the first NaN, or the lowest index on ties.
    result[0::3, 7] = result[0::3, 11] = float("nan")
    result[1::3, 4] = result[1::3, 9] = float("inf")
    result[2::3, 2] = result[2::3, 6] = 10.0
    return result


def check_equal(actual, expected):
    for name in FIELDS:
        torch.testing.assert_close(
            getattr(actual, name).cpu(), getattr(expected, name).cpu(), rtol=0, atol=0
        )


def snapshot(accept):
    return SimpleNamespace(**{name: getattr(accept, name).clone() for name in FIELDS})


def check_sync(old, new, expected):
    from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

    sites = [int(SpecTpSyncSite.DSPARK_ACCEPT_GRAPH)] * 3
    assert [site for site, _ in old.calls] == sites
    assert [site for site, _ in new.calls] == sites
    for (_, old_values), (_, new_values), name in zip(
        old.calls, new.calls, ("correct_len", "bonus", "cap_trim_lens")
    ):
        torch.testing.assert_close(old_values, new_values, rtol=0, atol=0)
        # cap_trim has int64 at the sync site, then is published as int32.
        torch.testing.assert_close(
            new_values.cpu(),
            getattr(expected, name).to(new_values.dtype),
            rtol=0,
            atol=0,
        )


def capture(fn, stream):
    with torch.npu.stream(stream):
        for _ in range(3):
            fn()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        result = fn()
    with torch.npu.stream(stream):
        graph.replay()
    stream.synchronize()
    return graph, result


def time_graph(graph, stream, iters, label):
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    with torch.profiler.record_function(label), torch.npu.stream(stream):
        start.record()
        for _ in range(iters):
            graph.replay()
        end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / iters


def check_case(args, simulated_len, capped):
    from sglang.kernels.ops.speculative.dspark.dspark_accept import AcceptGreedy
    from sglang.srt.speculative.dspark_components.dspark_verify import (
        DsparkVerifyEpilogue,
        build_accept_outs,
    )
    from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

    bs, stride = args.batch_size, args.stride
    host = fixture(bs, stride, args.vocab)
    cutoff = torch.arange(bs) % (stride + 1) if capped else None
    data = SimpleNamespace(**{k: v.to("npu") for k, v in vars(host).items()})
    device_cutoff = cutoff.to("npu") if cutoff is not None else None
    simulated = (
        torch.tensor([simulated_len], dtype=torch.int64, device="npu")
        if simulated_len is not None
        else None
    )
    old_sync, new_sync = SyncObserver(), SyncObserver()

    def epilogue(sync):
        result = DsparkVerifyEpilogue(
            max_bs=bs,
            verify_num_draft_tokens=stride,
            device="npu",
            tp_sync=sync,
            simulated_correct_len=simulated,
            simulate_fold=False,
            fused_accept_tail=False,
        )
        result.block_accept_lens_buf = torch.empty(bs, dtype=torch.int32, device="npu")
        return result

    old_epi, new_epi = epilogue(old_sync), epilogue(new_sync)

    def baseline():
        correct, bonus, trim = AcceptGreedy.execute(
            candidates=data.candidates,
            target_logits=data.logits,
            verify_num_draft_tokens=stride,
            cutoff_verify_lens=device_cutoff,
        )
        return build_accept_outs(
            correct_len=correct,
            bonus=bonus,
            cap_trim_lens=trim,
            prefix_lens=data.seq_lens,
            draft_tokens=data.draft_tokens,
            gamma=stride - 1,
            verify_num_draft_tokens=stride,
            tp_sync=old_sync,
            sync_site=SpecTpSyncSite.DSPARK_ACCEPT_GRAPH,
            simulated_correct_len=simulated,
            target_logits=data.logits,
            out=old_epi.read_accept(bs),
            block_accept_lens_out=old_epi.read_block_accept_lens(bs),
        )

    def optimized():
        new_epi._accept(
            candidates=data.candidates,
            logits=data.logits,
            draft_tokens=data.draft_tokens,
            seq_lens=data.seq_lens,
            cutoff_verify_lens=device_cutoff,
        )
        return new_epi.read_accept(bs)

    expected = reference(host, simulated_len, cutoff)
    old_sync.record = new_sync.record = True
    check_equal(baseline(), expected)
    check_equal(optimized(), expected)
    check_sync(old_sync, new_sync, expected)
    old_sync.record = new_sync.record = False
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    old_graph, old_out = capture(baseline, stream)
    new_graph, new_out = capture(optimized, stream)
    check_equal(old_out, expected)
    check_equal(new_out, expected)

    # Keep candidate IDs and tensor addresses fixed, change all row winners.
    # A prediction cached across replay would now select the wrong bonus.
    finite_logits = fixture(bs, stride, args.vocab, offset=7).logits
    for replacement in (finite_logits, exceptional_logits(finite_logits)):
        host.logits = replacement
        data.logits.copy_(host.logits)
        torch.npu.synchronize()
        expected = reference(host, simulated_len, cutoff)
        with torch.npu.stream(stream):
            old_graph.replay()
            new_graph.replay()
        stream.synchronize()
        check_equal(old_out, expected)
        check_equal(new_out, expected)
        for epi in (old_epi, new_epi):
            torch.testing.assert_close(
                epi.read_block_accept_lens(bs).cpu(),
                expected.commit_lens + expected.cap_trim_lens,
            )
    data.logits.copy_(finite_logits)
    torch.npu.synchronize()
    label = f"sim_{simulated_len}_capped_{capped}"
    old_us = time_graph(old_graph, stream, args.iters, f"verify_tail/baseline/{label}")
    new_us = time_graph(new_graph, stream, args.iters, f"verify_tail/cached/{label}")
    print(
        json.dumps(
            dict(
                case=label,
                M=bs * stride,
                B=bs,
                T=stride,
                V=args.vocab,
                parity="passed",
                changed_logits_replay="passed",
                nan_inf_tie_replay="passed",
                tp_hook_records=3,
                baseline_graph_us=old_us,
                cached_prediction_graph_us=new_us,
                saved_us=old_us - new_us,
            )
        ),
        flush=True,
    )


def check_sampled_bonus(args):
    from sglang.srt.speculative.dspark_components.dspark_verify import build_accept_outs
    from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

    bs, stride = args.batch_size, args.stride
    # Uniform logits with positive temperature: sampled bonus is not argmax.
    logits = torch.zeros(bs * stride, args.vocab, device="npu")
    kwargs = dict(
        correct_len=torch.zeros(bs, dtype=torch.int64, device="npu"),
        bonus=torch.zeros(bs, dtype=torch.int64, device="npu"),
        cap_trim_lens=torch.zeros(bs, dtype=torch.int64, device="npu"),
        prefix_lens=torch.full((bs,), 1024, dtype=torch.int64, device="npu"),
        draft_tokens=torch.zeros(bs, stride - 1, dtype=torch.int64, device="npu"),
        gamma=stride - 1,
        verify_num_draft_tokens=stride,
        tp_sync=SyncObserver(),
        sync_site=SpecTpSyncSite.DSPARK_ACCEPT_GRAPH,
        simulated_correct_len=torch.tensor([stride // 2], device="npu"),
        target_logits=logits,
        simulate_bonus_sampling_info=SimpleNamespace(
            temperatures=torch.ones(bs, device="npu"),
            need_top_k_sampling=False,
            need_top_p_sampling=False,
            need_min_p_sampling=False,
        ),
        simulated_bonus_seed=20261211,
    )
    old = snapshot(build_accept_outs(**kwargs))
    new = build_accept_outs(
        **kwargs,
        target_predict=torch.zeros(bs * stride, dtype=torch.int64, device="npu"),
    )
    check_equal(new, old)
    assert bool((new.bonus != 0).any().item()), "sampling was replaced by argmax"
    print(
        json.dumps({"positive_temperature_cached_prediction_parity": "passed"}),
        flush=True,
    )


def check_fused_case(args, simulated_len, initial_gate):
    from sglang.srt.speculative.dspark_components.dspark_verify import (
        DsparkVerifyEpilogue,
    )

    bs, stride, sentinel = args.batch_size, args.stride, -993
    capacity, pool_size = bs + 3, bs * 2 + 7
    host = fixture(bs, stride, args.vocab)
    data = SimpleNamespace(**{k: v.to("npu") for k, v in vars(host).items()})
    lengths_cpu = torch.arange(bs, dtype=torch.int64) % (stride + 1)
    req_ids_cpu = torch.arange(bs, dtype=torch.int64) * 2
    lengths = lengths_cpu.to("npu")
    req_ids = req_ids_cpu.to("npu")
    simulated = (
        torch.tensor([simulated_len], dtype=torch.int64, device="npu")
        if simulated_len is not None
        else None
    )

    def epilogue(fused):
        epi = DsparkVerifyEpilogue(
            max_bs=capacity,
            verify_num_draft_tokens=stride,
            device="npu",
            tp_sync=SyncObserver(),
            simulated_correct_len=simulated,
            simulate_fold=False,
            fused_accept_tail=fused,
            post_fold=True,
        )
        epi.block_accept_lens_buf = torch.full(
            (capacity,), sentinel, dtype=torch.int32, device="npu"
        )
        epi.gated_commit_lens_buf.fill_(sentinel)
        for name in FIELDS:
            getattr(epi.read_accept(capacity), name).fill_(sentinel)
        epi.future_relay = SimpleNamespace(
            new_seq_lens=torch.full(
                (pool_size,), sentinel, dtype=torch.int64, device="npu"
            ),
            output_tokens=torch.full(
                (pool_size,), sentinel, dtype=torch.int64, device="npu"
            ),
        )
        epi.inject_gate_buf.fill_(initial_gate)
        return epi

    old_epi, new_epi = epilogue(False), epilogue(True)
    assert new_epi._serves_accept_tail(bs), "fused path was not enabled"

    def baseline():
        commit = old_epi._accept(
            candidates=data.candidates,
            logits=data.logits,
            draft_tokens=data.candidates[:, 1:].contiguous(),
            seq_lens=data.seq_lens,
        )
        gated = torch.minimum(commit, lengths.to(torch.int32)) * old_epi.inject_gate_buf
        # Old static run_static published these two arrays after accepting.
        old_epi._scatter_future_relay(req_ids, bs)
        return gated

    def optimized():
        io = SimpleNamespace(
            candidates=data.candidates,
            logits=data.logits,
            seq_lens=data.seq_lens,
            req_pool_indices=req_ids,
        )
        return new_epi._accept_static_greedy(
            io, verify_lens=lengths, gate=new_epi.inject_gate_buf, gated=True
        )

    future_seq = torch.full((pool_size,), sentinel, dtype=torch.int64)
    future_token = torch.full_like(future_seq, sentinel)

    def validate(old_gated, new_gated, gate):
        expected = reference(host, simulated_len, None)
        for epi in (old_epi, new_epi):
            check_equal(epi.read_accept(bs), expected)
            for name in FIELDS:
                assert bool(
                    (
                        getattr(epi.read_accept(capacity), name)[bs:].cpu() == sentinel
                    ).all()
                ), name
            torch.testing.assert_close(
                epi.read_block_accept_lens(bs).cpu(), expected.commit_lens
            )
            assert bool((epi.block_accept_lens_buf[bs:].cpu() == sentinel).all())
        want_gated = torch.minimum(expected.commit_lens, lengths_cpu.int()) * gate
        torch.testing.assert_close(old_gated.cpu(), want_gated)
        torch.testing.assert_close(new_gated.cpu(), want_gated)
        assert bool((new_epi.gated_commit_lens_buf[bs:].cpu() == sentinel).all())
        # This publication is unconditional in the original implementation:
        # even verify_lens=0 or gate=0 writes its request's FutureMap slot.
        future_seq[req_ids_cpu] = expected.new_seq_lens
        future_token[req_ids_cpu] = expected.bonus
        for epi in (old_epi, new_epi):
            torch.testing.assert_close(epi.future_relay.new_seq_lens.cpu(), future_seq)
            torch.testing.assert_close(
                epi.future_relay.output_tokens.cpu(), future_token
            )

    validate(baseline(), optimized(), initial_gate)
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    old_graph, old_gated = capture(baseline, stream)
    new_graph, new_gated = capture(optimized, stream)
    validate(old_gated, new_gated, initial_gate)

    # Change the tensors a replay must read, including request-to-FutureMap
    # destinations. Old slots must survive; newly addressed slots must change.
    host = fixture(bs, stride, args.vocab, offset=17)
    host.logits = fixture(bs, stride, args.vocab, offset=7).logits
    host.seq_lens.add_(37)
    for key in ("logits", "candidates", "seq_lens"):
        getattr(data, key).copy_(getattr(host, key))
    lengths_cpu = lengths_cpu.flip(0)
    req_ids_cpu = req_ids_cpu + 1
    lengths.copy_(lengths_cpu)
    req_ids.copy_(req_ids_cpu)
    for epi in (old_epi, new_epi):
        epi.inject_gate_buf.fill_(1 - initial_gate)
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        old_graph.replay()
        new_graph.replay()
    stream.synchronize()
    validate(old_gated, new_gated, 1 - initial_gate)
    label = f"fused_sim_{simulated_len}_gate_{initial_gate}"
    old_us = time_graph(old_graph, stream, args.iters, f"verify_tail/separate/{label}")
    new_us = time_graph(new_graph, stream, args.iters, f"verify_tail/fused/{label}")
    print(
        json.dumps(
            dict(
                case=label,
                M=bs * stride,
                B=bs,
                T=stride,
                V=args.vocab,
                accept_block_future_parity="passed",
                changed_inputs_replay="passed",
                padded_sentinels="passed",
                expected_device_sequence="row_argmax + _static_accept_tail_kernel",
                expected_accept_tail_launches_per_replay=1,
                separate_graph_us=old_us,
                fused_graph_us=new_us,
                saved_us=old_us - new_us,
            )
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--vocab", type=int, default=129280)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--profile-dir")
    parser.add_argument("--cpu-oracle", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.stride < 2 or args.vocab < 64 or args.iters < 1:
        parser.error("requires batch-size>=1, stride>=2, vocab>=64, iters>=1")
    lengths = [None, *sorted({0, (args.stride - 1) // 2, args.stride - 1})]
    if args.cpu_oracle:
        data = fixture(args.batch_size, args.stride, args.vocab)
        for length in lengths:
            result = reference(data, length, None)
            expected = (
                torch.arange(args.batch_size) % args.stride
                if length is None
                else torch.full((args.batch_size,), length)
            )
            torch.testing.assert_close(result.correct_len, expected)
            torch.testing.assert_close(result.commit_lens, (expected + 1).int())
        print(
            json.dumps(
                {"cpu_oracle_fixture_cases": len(lengths), "npu_executed": False}
            )
        )
        return

    import torch_npu

    torch.npu.set_device(args.device)
    profiler = nullcontext()
    if args.profile_dir:
        profiler = torch_npu.profiler.profile(
            activities=[
                torch_npu.profiler.ProfilerActivity.CPU,
                torch_npu.profiler.ProfilerActivity.NPU,
            ],
            record_shapes=True,
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
                args.profile_dir
            ),
        )
    with torch.inference_mode(), profiler:
        for length in lengths:
            for capped in (False, True):
                check_case(args, length, capped)
        for length in (None, 0, args.stride - 1):
            for gate in (0, 1):
                check_fused_case(args, length, gate)
        check_sampled_bonus(args)


if __name__ == "__main__":
    main()
