#!/usr/bin/env python3
"""A/B benchmark: mega_recurrent_kda (cannbot-dsl full fusion) vs the AscendC
small-operator chain (causal_conv1d + torch projections + fused_kda_gate +
kda_target_verify + epilogue), per design doc §8.6.

Both paths consume the same inputs and produce the same fragment:

    hidden [B,S,7168]
      -> qkv projection -> pooled K=4 conv(+SiLU)
      -> two-level decay gate (fused_kda_gate: lower*sigmoid(exp(A_log)*(g+bias)))
      -> sigmoid(beta) -> KDA recurrent verify with per-step state snapshots
      -> o_norm(RMSNorm) x sigmoid(z-gate) -> o_proj -> out [B,S,7168]

Methodology (§8.6):
- Fixed shape, independent initial states, correctness compared against the
  independent CPU golden from the mega test module.
- Mega updates conv/SSM state pools in place; every timed iteration restarts
  from an identical checkpoint. State restoration happens OUTSIDE the timed
  region for both A and B (documented choice, applied symmetrically).
- A/B alternate per iteration to neutralize clock drift.
- msprof friendly: `--iters 1 --warmup 0` yields a single timed call per mode.

Usage (on the NPU host):
    python run_mega_case.py --seq-len 4 --model-batch 2
    python run_mega_case.py --seq-len 6 --model-batch 1 --mode ascendc
    msprof --application="python run_mega_case.py --seq-len 4 --iters 1 --warmup 0"
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch

from _operator_loader import load_operator  # noqa: E402

import test_mega_recurrent_kda as T  # noqa: E402

# AscendC small operators (production path used by sglang's KDA backend).
from sgl_kernel_npu.operators.mamba.causal_conv1d import causal_conv1d  # noqa: E402

from sgl_kernel_npu.operators.attention.kda import (  # noqa: E402
    fused_kda_gate,
    kda_target_verify,
)

HIDDEN_SIZE = 7168
HEAD_DIM = 128
RMS_NORM_EPS = 1e-5


def make_case(batch_size, seq_len, num_heads, seed):
    """CPU case with null-slot-free conv indices so every path stays active."""
    generator = torch.Generator().manual_seed(seed)
    projection_size = num_heads * HEAD_DIM

    def randn(shape, dtype=torch.bfloat16, scale=0.02):
        return (torch.randn(shape, generator=generator) * scale).to(dtype)

    conv_indices = torch.randperm(batch_size, generator=generator).int() + 1
    state_indices = torch.randperm(batch_size * seq_len, generator=generator).int() + 1
    accepted = torch.arange(batch_size, dtype=torch.int32) % (seq_len + 1)
    arguments = T._CpuArguments(
        randn((batch_size, seq_len, HIDDEN_SIZE)),
        randn((3 * projection_size, HIDDEN_SIZE)),
        randn((HEAD_DIM, HIDDEN_SIZE)),
        randn((projection_size, HEAD_DIM)),
        randn((num_heads, HIDDEN_SIZE)),
        randn((projection_size, HIDDEN_SIZE)),
        randn((HEAD_DIM,), torch.float32, scale=0.2),
        randn((HIDDEN_SIZE, projection_size)),
        randn((4, 3 * projection_size)),
        randn((batch_size + 1, seq_len + 2, 3 * projection_size)),
        randn((batch_size * seq_len + 1, num_heads, HEAD_DIM, HEAD_DIM), torch.float32, scale=0.002),
        conv_indices,
        state_indices,
        accepted,
        (seq_len - accepted).contiguous(),
        randn((num_heads,), torch.float32, scale=0.1),
        randn((num_heads, HEAD_DIM), torch.float32, scale=0.1),
    )
    scale, lower_bound = HEAD_DIM**-0.5, -5.0
    return arguments, scale, lower_bound


def run_mega(module, actual, scale, lower_bound, gate_weights=None):
    gate_kwargs = {}
    if gate_weights is not None:
        ga, gb = gate_weights
        gate_kwargs["output_gate"] = torch.nn.functional.linear(
            torch.nn.functional.linear(actual[0], ga), gb).contiguous()
    return module.mega_recurrent_kda(
        *actual[:15],
        A_log=actual[15],
        dt_bias=actual[16],
        scale=scale,
        lower_bound=lower_bound,
        rms_norm_eps=RMS_NORM_EPS,
        **gate_kwargs,
    )


class AscendChain:
    """The AscendC small-operator chain plus torch projections/epilogue."""

    def __init__(self, arguments, actual, scale, lower_bound, seq_len, num_heads):
        self.args = arguments
        self.npu = [t for t in actual[:15]] + [actual[15], actual[16]]
        self.seq_len = seq_len
        self.num_heads = num_heads
        self.scale = scale
        self.lower = lower_bound
        self.projection = num_heads * HEAD_DIM
        self.batch = arguments.hidden_states.shape[0]
        self.tokens = self.batch * seq_len
        dev = actual[0].device
        # ND-format weights (mega uses NZ copies; the chain keeps its own).
        self.wqkv = arguments.qkv_projection_weight.to(dev)
        self.wa = arguments.decay_projection_a_weight.to(dev)
        self.wb = arguments.decay_projection_b_weight.to(dev)
        self.wbeta = arguments.beta_projection_weight.to(dev)
        self.wgate = arguments.output_gate_projection_weight.to(dev)
        self.gate_weights = None
        self.wo = arguments.output_projection_weight.to(dev)
        self.wconv = arguments.conv1d_weight.to(dev)
        self.gamma = arguments.output_norm_weight.to(dev)
        self.a_log = arguments.a_log.to(dev)
        self.dt_bias = arguments.dt_bias.to(dev)
        self.conv_indices = arguments.conv_state_indices.to(dev)
        self.conv_accepted = arguments.conv_num_accepted_tokens.to(dev)
        self.hidden = arguments.hidden_states.reshape(self.tokens, HIDDEN_SIZE).to(dev)
        self.ssm_indices = arguments.ssm_state_indices.reshape(self.batch, seq_len).to(dev)
        self.na = arguments.num_accepted_tokens.to(dev)
        self.query_start_loc = torch.arange(
            0, self.tokens + 1, seq_len, dtype=torch.int32, device=dev
        )
        self.initial_state_indices = torch.empty(self.batch, dtype=torch.int64, device=dev)
        for b in range(self.batch):
            token = int(self.na[b].item()) - 1
            token = token if token > 0 else 0
            self.initial_state_indices[b] = self.ssm_indices[b, token]
        self.scratch = torch.empty(
            (self.batch, seq_len, num_heads, HEAD_DIM, HEAD_DIM),
            dtype=torch.float32,
            device=dev,
        )
        self.scratch_indices = torch.arange(self.batch, dtype=torch.int64, device=dev)

    def run(self, conv_pool, ssm_pool):
        tokens, projection, heads = self.tokens, self.projection, self.num_heads
        raw_qkv = torch.matmul(self.hidden, self.wqkv.t())
        processed = causal_conv1d(
            raw_qkv.contiguous(), self.wconv, conv_pool,
            query_start_loc=self.query_start_loc,
            cache_indices=self.conv_indices,
            num_accepted_tokens=self.conv_accepted,
            activation_mode=1, pad_slot_id=0, run_mode=1, impl="ascendc",
        )
        q = processed[:, :projection].view(1, tokens, heads, HEAD_DIM)
        k = processed[:, projection : 2 * projection].view(1, tokens, heads, HEAD_DIM)
        v = processed[:, 2 * projection :].view(1, tokens, heads, HEAD_DIM)
        decay_a = torch.matmul(self.hidden, self.wa.t())
        raw_decay = torch.matmul(decay_a, self.wb.t()).view(tokens, heads, HEAD_DIM)
        pre_a = fused_kda_gate(
            raw_decay.flatten(-2),
            self.a_log,
            HEAD_DIM,
            gate_bias=self.dt_bias.flatten(),
            lower_bound=self.lower,
        )
        raw_beta = torch.matmul(self.hidden, self.wbeta.t())
        pre_b = torch.sigmoid(raw_beta.float())
        out = kda_target_verify(
            A_log=self.a_log,
            dt_bias=self.dt_bias,
            q=q,
            k=k,
            v=v,
            a=pre_a,
            b=pre_b,
            initial_state_source=ssm_pool,
            initial_state_indices=self.initial_state_indices,
            intermediate_states_buffer=self.scratch,
            intermediate_state_indices=self.scratch_indices,
            cache_steps=self.seq_len,
            scale=self.scale,
            gates_are_preactivated=True,
        )
        x = out.view(tokens, heads, HEAD_DIM).float()
        inverse_rms = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + RMS_NORM_EPS)
        if self.gate_weights is None:
            raw_gate = torch.matmul(self.hidden, self.wgate.t())
        else:
            ga, gb = self.gate_weights
            raw_gate = torch.nn.functional.linear(torch.nn.functional.linear(self.hidden, ga), gb)
        raw_gate = raw_gate.view(tokens, heads, HEAD_DIM).float()
        gated = (x * inverse_rms * self.gamma.float() * torch.sigmoid(raw_gate)).to(
            torch.bfloat16
        )
        return torch.matmul(gated.view(tokens, projection), self.wo.t())

    def snapshot_pool(self, ssm_checkpoint):
        """Materialize the chain snapshots into the mega pool layout."""
        pool = ssm_checkpoint.clone()
        for b in range(self.batch):
            for t in range(self.seq_len):
                pool[int(self.ssm_indices[b, t])] = self.scratch[b, t]
        return pool


def accuracy_report(tag, tensor, golden, atol, rtol):
    tensor = tensor.detach().cpu().float()
    golden = golden.detach().cpu().float()
    ok = torch.allclose(tensor, golden, atol=atol, rtol=rtol)
    delta = (tensor - golden).abs()
    print(
        f"  [{tag}] max|d|={delta.max().item():.3e} "
        f"mean|d|={delta.mean().item():.3e} -> {'PASS' if ok else 'FAIL'} "
        f"(atol={atol}, rtol={rtol})"
    )
    return ok


def summarize(tag, samples):
    samples = sorted(samples)
    print(
        f"  {tag:<10s} min={samples[0]:8.3f} ms  p50={statistics.median(samples):8.3f} ms  "
        f"mean={statistics.mean(samples):8.3f} ms  n={len(samples)}"
    )
    return statistics.median(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-len", type=int, default=4, choices=(4, 6, 8))
    parser.add_argument("--model-batch", type=int, default=1)
    parser.add_argument("--num-heads", type=int, default=12, choices=(6, 12, 24))
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260305)
    parser.add_argument("--mode", choices=("mega", "ascendc", "both"), default="both")
    parser.add_argument("--skip-accuracy", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--graph", action="store_true", help="time captured operator fragments; not the SGLang adapter")
    parser.add_argument("--two-level-output-gate", action="store_true", help="preserve GLM's two BF16 gate GEMMs in both paths")
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    torch.set_num_threads(4)
    if args.iters < 1 or args.warmup < 0:
        parser.error("iters must be positive and warmup nonnegative")

    batch_size = args.model_batch * (96 // args.num_heads)
    seq_len = args.seq_len
    print(
        f"case: TP{96 // args.num_heads} N={args.num_heads} S={seq_len} "
        f"mb={args.model_batch} B={batch_size} H={HIDDEN_SIZE}"
    )

    arguments, scale, lower_bound = make_case(batch_size, seq_len, args.num_heads, args.seed)

    # Independent CPU golden.
    golden_case = T._GoldenCase(
        hidden_states=arguments.hidden_states,
        weights=T.MegaRecurrentKDAWeights(
            qkv_projection_weight=arguments.qkv_projection_weight,
            decay_projection_a_weight=arguments.decay_projection_a_weight,
            decay_projection_b_weight=arguments.decay_projection_b_weight,
            beta_projection_weight=arguments.beta_projection_weight,
            output_gate_projection_weight=arguments.output_gate_projection_weight,
            output_norm_weight=arguments.output_norm_weight,
            output_projection_weight=arguments.output_projection_weight,
            conv1d_weight=arguments.conv1d_weight,
            a_log=arguments.a_log,
            dt_bias=arguments.dt_bias,
        ),
        conv_state=arguments.conv_state.clone(),
        recurrent_state=arguments.recurrent_state.clone(),
        conv_state_indices=arguments.conv_state_indices,
        ssm_state_indices=arguments.ssm_state_indices,
        conv_num_accepted_tokens=arguments.conv_num_accepted_tokens,
        num_accepted_tokens=arguments.num_accepted_tokens,
        scale=scale,
        lower_bound=lower_bound,
        rms_norm_eps=RMS_NORM_EPS,
    )
    expected = T.run_mega_recurrent_kda_golden(golden_case)
    gate_weights = None
    if args.two_level_output_gate:
        generator = torch.Generator().manual_seed(args.seed + 91)
        ga = (torch.randn(HEAD_DIM, HIDDEN_SIZE, generator=generator) * .02).bfloat16()
        gb = (torch.randn(args.num_heads * HEAD_DIM, HEAD_DIM, generator=generator) * .02).bfloat16()
        gate = T._linear(T._linear(arguments[0], ga, torch.bfloat16), gb, torch.bfloat16)
        x = expected.recurrent_output
        norm = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + RMS_NORM_EPS) * arguments[6].float()
        gated = (norm * torch.sigmoid(gate.view_as(x).float())).bfloat16()
        expected.output = T._linear(gated.flatten(-2), arguments[7], torch.bfloat16)
        gate_weights = (ga.to("npu"), gb.to("npu"))

    # NPU arguments: mega consumes NZ-cast weights via the test helper.
    actual = T._to_npu_arguments(arguments)
    conv_pool, ssm_pool = actual[9], actual[10]
    conv_checkpoint = conv_pool.clone()
    ssm_checkpoint = ssm_pool.clone()

    module = load_operator()
    chain = AscendChain(arguments, actual, scale, lower_bound, seq_len, args.num_heads)
    chain.gate_weights = gate_weights

    if not args.skip_accuracy:
        print("accuracy (vs independent CPU golden):")
        results = True
        if args.mode in ("mega", "both"):
            conv_pool.copy_(conv_checkpoint)
            ssm_pool.copy_(ssm_checkpoint)
            y = run_mega(module, actual, scale, lower_bound, gate_weights)
            torch.npu.synchronize()
            results &= accuracy_report("mega out", y.view(-1, HIDDEN_SIZE), expected.output.view(-1, HIDDEN_SIZE), 0.005, 0.005)
            results &= accuracy_report("mega ssm ", ssm_pool, expected.recurrent_state, 0.005, 0.005)
            results &= accuracy_report("mega conv", conv_pool, expected.conv_state, 0.005, 0.005)
        if args.mode in ("ascendc", "both"):
            conv_pool.copy_(conv_checkpoint)
            ssm_pool.copy_(ssm_checkpoint)
            out = chain.run(conv_pool, ssm_pool)
            torch.npu.synchronize()
            results &= accuracy_report("chain out", out, expected.output.view(-1, HIDDEN_SIZE), 0.005, 0.005)
            chain_pool = chain.snapshot_pool(ssm_checkpoint)
            results &= accuracy_report("chain ssm ", chain_pool, expected.recurrent_state, 0.005, 0.005)
            results &= accuracy_report("chain conv", conv_pool, expected.conv_state, 0.005, 0.005)
        if not results:
            raise RuntimeError("Accuracy failed; performance comparison is refused")

    print(f"timing (state restore outside the timed region, {args.iters} iters):")
    runners = {}
    if args.mode in ("mega", "both"):
        runners["mega"] = lambda: run_mega(module, actual, scale, lower_bound, gate_weights)
    if args.mode in ("ascendc", "both"):
        runners["ascendc"] = lambda: chain.run(conv_pool, ssm_pool)
    graphs, captured_outputs = {}, {}
    if args.graph:
        for name, runner in list(runners.items()):
            for _ in range(3):
                conv_pool.copy_(conv_checkpoint)
                ssm_pool.copy_(ssm_checkpoint)
                runner()
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                captured_outputs[name] = runner()
            graphs[name] = graph
            runners[name] = graph.replay
            conv_pool.copy_(conv_checkpoint)
            ssm_pool.copy_(ssm_checkpoint)
            graph.replay()
            torch.npu.synchronize()
            if not args.skip_accuracy:
                checks = [
                    accuracy_report(name + " graph out", captured_outputs[name].reshape(-1, HIDDEN_SIZE), expected.output.reshape(-1, HIDDEN_SIZE), .005, .005),
                    accuracy_report(name + " graph conv", conv_pool, expected.conv_state, .005, .005),
                    accuracy_report(name + " graph ssm", ssm_pool if name == "mega" else chain.snapshot_pool(ssm_checkpoint), expected.recurrent_state, .005, .005),
                ]
                if not all(checks):
                    raise RuntimeError("Graph replay accuracy failed")
    times = {name: [] for name in runners}
    for step in range(args.warmup + args.iters):
        order = list(runners)
        if step % 2:
            order.reverse()
        for name in order:
            conv_pool.copy_(conv_checkpoint)
            ssm_pool.copy_(ssm_checkpoint)
            torch.npu.synchronize()
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            runners[name]()
            end.record()
            end.synchronize()
            if step >= args.warmup:
                times[name].append(start.elapsed_time(end))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(dict(
            seq_len=seq_len, model_batch=args.model_batch, batch=batch_size,
            heads=args.num_heads, hidden_size=HIDDEN_SIZE,
            accuracy_checked=not args.skip_accuracy,
            graph=args.graph,
            two_level_output_gate=args.two_level_output_gate,
            timing="NPU event interval in ms, includes device gaps from host submission; alternating A/B, state reset excluded",
            baseline="AscendC Conv + Triton gate/KDA + torch projections/epilogue",
            samples_ms=times,
        ), indent=2) + "\n")

    medians = {}
    for tag, samples in times.items():
        medians[tag] = summarize(tag, samples)
    if len(medians) == 2:
        speedup = medians["ascendc"] / medians["mega"]
        print(f"  speedup: mega is {speedup:.2f}x {'faster' if speedup > 1 else 'slower'} than the AscendC chain")


if __name__ == "__main__":
    torch_npu = __import__("torch_npu")
    main()
