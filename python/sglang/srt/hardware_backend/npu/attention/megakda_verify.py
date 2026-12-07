"""Opt-in eager TP8 MegaKDA verify adapter for GLM5 Next.

Preserves two-level BF16 gate projection and writes existing speculative scratch;
central Hybrid commit remains the only writer of persistent recurrent state.
Private padded pools isolate dummy requests and Conv's reserved slot zero.
Graph capture, LoRA and row-parallel communication-owned paths use the original
backend until fixed-address workspace and collective contracts are validated.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import inspect
import logging
import os
from pathlib import Path
import sys
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_MEGA_MODULE = None  # cached module, or False after a failed lookup


def _megakda_enabled() -> bool:
    return os.environ.get("SGLANG_NPU_MEGAKDA_VERIFY", "0").lower() in (
        "1",
        "true",
        "on",
    )


def _load_mega_module():
    """Load the DSL ``mega_recurrent_kda`` module (cached, NPU-only)."""
    global _MEGA_MODULE
    if _MEGA_MODULE is not None:
        return None if _MEGA_MODULE is False else _MEGA_MODULE
    import torch_npu  # noqa: F401  (the DSL module import requires it)

    path = os.environ.get("SGLANG_MEGAKDA_MODULE") or str(
        Path(__file__).with_name("cannbot") / "mega_recurrent_kda.py"
    )
    if not path or not os.path.isfile(path):
        logger.warning(
            "MegaKDA operator file %s is missing; verify stays disabled.", path
        )
        _MEGA_MODULE = False
        return None
    spec = importlib.util.spec_from_file_location("_sglang_cannbot_megakda", path)
    if spec.name in sys.modules:
        module = sys.modules[spec.name]
        if Path(module.__file__).resolve() != Path(path).resolve():
            raise RuntimeError("MegaKDA already loaded from a different path")
        _MEGA_MODULE = module
        return module
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    if "output_gate" not in inspect.signature(module.mega_recurrent_kda).parameters:
        logger.warning("MegaKDA module lacks the two-level GLM output-gate API; disabled")
        _MEGA_MODULE = False
        return None
    _MEGA_MODULE = module
    return module


@dataclasses.dataclass
class MegaKDAWeights:
    """TP-local weights in the layouts consumed by mega_recurrent_kda."""

    n_heads: int  # N (6 / 12 / 24 for TP16 / 8 / 4)
    qkv_weight: torch.Tensor  # BF16 FRACTAL_NZ [3P, H], rows Q|K|V
    decay_a_weight: torch.Tensor  # BF16 FRACTAL_NZ [D, H]
    decay_b_weight: torch.Tensor  # BF16 FRACTAL_NZ [P, D]
    beta_weight: torch.Tensor  # BF16 FRACTAL_NZ [N, H]
    gate_weight: torch.Tensor  # Unused NZ ABI slot when output_gate is supplied
    gate_a: torch.Tensor  # BF16 [D,H], original two-level projection
    gate_b: torch.Tensor  # BF16 [P,D]
    norm_weight: torch.Tensor  # FP32 ND [D]
    output_weight: torch.Tensor  # BF16 FRACTAL_NZ [H, P]
    conv1d_weight: torch.Tensor  # BF16 ND [4, 3P]
    a_log: torch.Tensor  # FP32 [N]
    dt_bias: torch.Tensor  # FP32 [N, D]
    rms_norm_eps: float


def _nz(weight: torch.Tensor) -> torch.Tensor:
    """Cast to BF16, take an allocation root, and convert to FRACTAL_NZ.

    Row slices of fused weights are contiguous *views* with a nonzero
    storage offset, which the kernel rejects; ``clone()`` gives every
    argument an independent allocation root.
    """
    import torch_npu

    root = weight.detach().to(torch.bfloat16).clone().contiguous()
    return torch_npu.npu_format_cast(root, torch_npu.Format.FRACTAL_NZ)


def _split_fg_b_weight(module, projection_size: int, head_dim: int):
    """Recover (Wfb [P, D], Wgb [P, D]) from ``fused_fg_b_proj``.

    The batched linear may pack the two per-branch weights either as
    ``[2, P, D]`` or as ``[2P, D]`` rows; both are asserted at runtime because
    the packing is only observable on a live module.
    """
    weight = module.weight.detach()
    if weight.dim() == 3 and weight.shape[0] == 2:
        return weight[0], weight[1]
    if weight.dim() == 2 and weight.shape[0] == 2 * projection_size:
        return weight[:projection_size], weight[projection_size:]
    raise ValueError(
        f"unexpected fused_fg_b_proj weight shape {tuple(weight.shape)}"
    )


def _build_weights(model_layer) -> Optional[MegaKDAWeights]:
    """Extract and convert one layer's TP-local weights (may return None)."""
    n = int(model_layer.local_num_heads)
    d = int(model_layer.head_dim)
    p = n * d
    h = int(model_layer.hidden_size)

    if hasattr(model_layer, "qkv_proj"):
        wqkv = model_layer.qkv_proj.weight.detach()  # [3P, H], rows Q|K|V
        if model_layer.fuse_bfg:
            wbfg = model_layer.fused_bfg_a_proj.weight.detach()  # [N+2D, H]
            beta = wbfg[:n]
            decay_a = wbfg[n : n + d]
            gate_a = wbfg[n + d : n + 2 * d]
            decay_b, gate_b = _split_fg_b_weight(
                model_layer.fused_fg_b_proj, p, d
            )
        else:
            beta = model_layer.b_proj.weight.detach()  # [N, H]
            decay_a = model_layer.f_a_proj.weight.detach()  # [D, H]
            decay_b = model_layer.f_b_proj.weight.detach()  # [P, D]
            gate_a = model_layer.g_a_proj.weight.detach()  # [D, H]
            gate_b = model_layer.g_b_proj.weight.detach()  # [P, D]
    elif model_layer.do_fuse_qkvbfg:
        fused = model_layer.fused_qkvbfg_a_proj.weight.detach()
        # Rows: [Q|K|V (3P) | beta (N) | f_a (D) | g_a (D)] per rank.
        wqkv = fused[: 3 * p]
        beta = fused[3 * p : 3 * p + n]
        decay_a = fused[3 * p + n : 3 * p + n + d]
        gate_a = fused[3 * p + n + d : 3 * p + n + 2 * d]
        decay_b, gate_b = _split_fg_b_weight(model_layer.fused_fg_b_proj, p, d)
    else:
        return None

    for name, weight, shape in (
        ("qkv", wqkv, (3 * p, h)),
        ("beta", beta, (n, h)),
        ("decay_a", decay_a, (d, h)),
        ("decay_b", decay_b, (p, d)),
        ("gate_a", gate_a, (d, h)),
        ("gate_b", gate_b, (p, d)),
    ):
        if tuple(weight.shape) != shape:
            raise ValueError(
                f"MegaKDA {name} weight shape {tuple(weight.shape)} != {shape}"
            )
        if weight.dtype != torch.bfloat16:
            raise ValueError(
                f"MegaKDA {name} weight dtype {weight.dtype} is not BF16 "
                "(quantized weights are unsupported)"
            )

    # Keep the two original GEMMs and their BF16 intermediate rounding.
    gate_weight = torch.zeros((p, h), dtype=torch.bfloat16, device=gate_a.device)

    conv_weight = (
        model_layer.qkv_conv1d.weight.detach().squeeze(1).t().to(torch.bfloat16)
    ).contiguous()  # [4, 3P]

    a_log = model_layer.attn.A_log.detach().reshape(-1).float().contiguous()
    dt_bias = model_layer.attn.dt_bias.detach().reshape(n, d).float().contiguous()
    norm_weight = model_layer.o_norm.weight.detach().float().contiguous()
    if norm_weight.numel() != d:
        raise ValueError("MegaKDA o_norm weight must be per-channel [D]")
    if (tuple(model_layer.o_proj.weight.shape) != (h, p)
            or model_layer.o_proj.weight.dtype != torch.bfloat16):
        raise ValueError("MegaKDA requires an unquantized BF16 output projection")

    return MegaKDAWeights(
        n_heads=n,
        qkv_weight=_nz(wqkv),
        decay_a_weight=_nz(decay_a),
        decay_b_weight=_nz(decay_b),
        beta_weight=_nz(beta),
        gate_weight=_nz(gate_weight),
        gate_a=gate_a.clone().contiguous(),
        gate_b=gate_b.clone().contiguous(),
        norm_weight=norm_weight,
        output_weight=_nz(model_layer.o_proj.weight.detach()),
        conv1d_weight=conv_weight,
        a_log=a_log,
        dt_bias=dt_bias,
        rms_norm_eps=float(getattr(model_layer.o_norm, "eps", 1e-5)),
    )


def prepare_megakda_weights(model_layer) -> Optional[MegaKDAWeights]:
    """Build (once) and stash the weight bundle on the attention layer.

    The bundle caches FRACTAL_NZ copies; reloading weights after the first
    preparation requires a restart while MegaKDA verify is enabled.
    """
    try:
        bundle = _build_weights(model_layer)
    except Exception as error:  # noqa: BLE001 - fall back loudly, not fatally
        logger.warning(
            "MegaKDA verify weights unavailable on layer %s: %s",
            model_layer.layer_idx,
            error,
        )
        bundle = None
    model_layer.attn._megakda_weights = bundle
    return bundle


def active_megakda_backend():
    from sglang.srt.model_executor.forward_context import get_attn_backend

    backend = get_attn_backend()
    return getattr(backend, "linear_attn_backend", backend)


def megakda_verify_eligible(model_layer, forward_batch, hidden_states) -> bool:
    if not _megakda_enabled() or hidden_states.device.type != "npu":
        return False
    if not forward_batch.forward_mode.is_target_verify() or forward_batch.spec_info is None:
        return False
    from sglang.srt.runtime_context import get_forward, get_lora

    if get_lora().enable_lora or get_lora().lora_paths or get_forward().sp_active:
        return False
    if model_layer.o_proj.reduce_results or model_layer.o_proj.use_decode_attn_tp:
        return False
    # First integration is eager-only: avoid allocating/compiling inside a graph.
    capturing = getattr(torch.npu, "is_current_stream_capturing", None)
    if capturing is None or capturing():
        return False
    if (model_layer.head_dim != 128 or model_layer.conv_size != 4
            or model_layer.hidden_size != 7168 or model_layer.num_heads != 96
            or model_layer.local_num_heads != 12 or model_layer.attn.lower_bound is None
            or hidden_states.dtype != torch.bfloat16):
        return False
    if int(forward_batch.spec_info.draft_token_num) not in (4, 6, 8):
        return False
    if not 1 <= int(forward_batch.batch_size) <= 256:
        return False
    backend = active_megakda_backend()
    if not hasattr(backend, "forward_megakda_verify"):
        return False
    if getattr(backend.forward_metadata, "retrieve_next_sibling", None) is not None:
        # The recurrence processes a linear candidate chain, not a branch tree.
        return False
    if _load_mega_module() is None:
        return False
    if not getattr(model_layer.attn, "_megakda_prepared", False):
        model_layer.attn._megakda_prepared = True
        prepare_megakda_weights(model_layer)
    return getattr(model_layer.attn, "_megakda_weights", None) is not None


def run_megakda_verify(backend, layer, forward_batch, raw_hidden, weights):
    module = _load_mega_module()
    if module is None:
        raise RuntimeError("MegaKDA module is unavailable")
    metadata = backend.forward_metadata
    query_start_loc = metadata.query_start_loc
    seq_len = int(forward_batch.spec_info.draft_token_num)
    batch_size = int(query_start_loc.numel() - 1)
    if seq_len not in (4, 6, 8) or weights.n_heads != 12:
        raise ValueError("MegaKDA verify supports TP8 S4/S6/S8")
    if raw_hidden.dtype != torch.bfloat16 or raw_hidden.shape[-1] != 7168:
        raise ValueError("MegaKDA verify requires BF16 hidden [T,7168]")
    # Eager integration intentionally resolves request validity before any writes.
    starts = query_start_loc.detach().cpu().tolist()
    lengths = [b - a for a, b in zip(starts, starts[1:])]
    if starts[0] != 0 or any(x < 0 or x > seq_len for x in lengths):
        raise ValueError("invalid verify token boundaries")
    tokens = starts[-1]
    if tokens > raw_hidden.shape[0]:
        raise ValueError("verify boundaries exceed hidden rows")
    num_dense_tokens = batch_size * seq_len
    hidden_size = raw_hidden.shape[-1]
    raw_prefix = raw_hidden[:tokens]
    dense_token_indices = None
    if tokens == num_dense_tokens and all(x == seq_len for x in lengths):
        dense_hidden = raw_prefix.reshape(batch_size, seq_len, hidden_size).contiguous()
    else:
        from sglang.srt.layers.attention.linear.kda_backend import ragged_verify_dense_scatter_indices

        dense_token_indices = ragged_verify_dense_scatter_indices(
            query_start_loc=query_start_loc, seq_len=tokens, draft_token_num=seq_len)
        dense_hidden = backend._scatter_tokens_to_dense(
            raw_prefix, dense_token_indices, num_dense_tokens).reshape(
                batch_size, seq_len, hidden_size).contiguous()

    cache = backend.state_layer_cache(layer.layer_id)
    conv_states, intermediate = cache.conv[0], cache.intermediate_ssm
    n, d, p = weights.n_heads, 128, weights.n_heads * 128
    if (intermediate is None or intermediate.ndim != 5
            or intermediate.shape[1] < seq_len
            or tuple(intermediate.shape[2:]) != (n, d, d)
            or intermediate.dtype != torch.float32
            or tuple(cache.temporal.shape[1:]) != (n, d, d)
            or cache.temporal.dtype != torch.float32
            or conv_states.ndim != 3 or conv_states.shape[1] < seq_len + 2
            or conv_states.shape[2] != 3 * p or conv_states.dtype != torch.bfloat16):
        raise ValueError("MegaKDA verify state layout/dtype is unsupported")
    cache_indices = metadata.mamba_cache_indices[:batch_size].long()
    scratch_indices = backend.verify_intermediate_state_indices[:batch_size].long()
    slots = cache_indices.detach().cpu().tolist()
    scratch = scratch_indices.detach().cpu().tolist()
    live = [b for b, slot in enumerate(slots) if slot >= 0 and lengths[b] > 0]
    used_slots, used_scratch = [slots[b] for b in live], [scratch[b] for b in live]
    if (len(set(used_slots)) != len(used_slots) or len(set(used_scratch)) != len(used_scratch)
            or any(slot >= conv_states.shape[0] or slot >= cache.temporal.shape[0] for slot in used_slots)
            or any(slot < 0 or slot >= intermediate.shape[0] for slot in used_scratch)):
        raise ValueError("MegaKDA verify requires distinct valid request/state slots")
    padded_batch = (batch_size + 7) // 8 * 8
    device = raw_hidden.device
    mega_hidden = raw_hidden.new_zeros((padded_batch, seq_len, hidden_size))
    mega_hidden[:batch_size].copy_(dense_hidden)
    # Private pools prevent padded requests and the reserved Conv slot 0 from
    # aliasing real SGLang requests (where request slot 0 is valid).
    conv_pool = conv_states.new_zeros((padded_batch + 1, conv_states.shape[1], 3 * p))
    state_pool = cache.temporal.new_zeros((padded_batch * seq_len, n, d, d))
    conv_indices = torch.zeros(padded_batch, dtype=torch.int32, device=device)
    live_tensor = torch.tensor(live, dtype=torch.long, device=device)
    if live:
        real_slots = cache_indices.index_select(0, live_tensor)
        conv_pool.index_copy_(0, live_tensor + 1, conv_states.index_select(0, real_slots))
        state_pool.index_copy_(0, live_tensor * seq_len, cache.temporal.index_select(0, real_slots))
        conv_indices[live_tensor] = (live_tensor + 1).int()
    ssm_indices = torch.arange(padded_batch * seq_len, dtype=torch.int32, device=device)
    # Retain GLM's two-level BF16 gate instead of multiplying its weights.
    ga = torch.nn.functional.linear(mega_hidden, weights.gate_a)
    gate = torch.nn.functional.linear(ga, weights.gate_b).contiguous()
    output = module.mega_recurrent_kda(
        mega_hidden, weights.qkv_weight, weights.decay_a_weight, weights.decay_b_weight,
        weights.beta_weight, weights.gate_weight, weights.norm_weight, weights.output_weight,
        weights.conv1d_weight, conv_pool, state_pool, conv_indices, ssm_indices,
        torch.full((padded_batch,), seq_len, dtype=torch.int32, device=device),
        torch.ones(padded_batch, dtype=torch.int32, device=device),
        A_log=weights.a_log, dt_bias=weights.dt_bias, scale=d**-0.5,
        lower_bound=float(layer.lower_bound), rms_norm_eps=weights.rms_norm_eps,
        output_gate=gate)
    if live:
        # Only scratch changes during Verify; Hybrid remains the sole SSM commit.
        snapshots = state_pool.view(padded_batch, seq_len, n, d, d)
        step = torch.arange(seq_len, device=device)
        intermediate[scratch_indices[live_tensor, None], step[None, :]] = snapshots[live_tensor]
        conv_states.index_copy_(0, cache_indices[live_tensor], conv_pool[live_tensor + 1])
    real = output[:batch_size].reshape(num_dense_tokens, hidden_size)
    if dense_token_indices is not None:
        padded = real.new_zeros((num_dense_tokens + 1, hidden_size))
        padded[:num_dense_tokens].copy_(real)
        real = padded.index_select(0, dense_token_indices.long())
    result = raw_hidden.new_zeros(raw_hidden.shape)
    result[:tokens].copy_(real)
    return result
