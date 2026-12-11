from __future__ import annotations

import logging
from contextlib import nullcontext
from functools import cached_property
from typing import Iterable, List, Optional, Tuple

import msgspec
import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.ops.attention.dsv4 import fused_q_norm_rope, fused_rope_inplace
from sglang.kernels.ops.speculative.dspark.dspark_draft_model import CommitKvProj
from sglang.srt.configs.deepseek_v4 import DeepSeekV4Config
from sglang.srt.configs.draft_parallel import DraftParallelSpec, DraftTPExecution
from sglang.srt.distributed.device_communicators.vocab_gather import make_vocab_gather
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.dsv4.decode_diagnostics import (
    decode_fast_path_enabled,
)
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import (
    Dsv4NpuRoPE,
    clear_rope_cos_sin,
    prime_rope_cos_sin,
    rope_cos_sin,
)
from sglang.srt.hardware_backend.npu.utils import (
    is_npu_arch22,
    is_npu_arch35,
    use_npu_arch35_mxfp8_wo_a,
)
from sglang.srt.layers.attention.dsv4.unified_kv_gate import (
    is_unified_kv_triton,
)
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.layer_boundary import layer_stack
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.moe.utils import get_num_fused_shared_experts
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.modelslim.modelslim import (
    remap_dspark_weight_name_npu,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_token_to_kv_pool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models import deepseek_v4_boundary as hc_boundary
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.srt.models.deepseek_common.utils import _is_cuda
from sglang.srt.models.deepseek_v4 import (
    DEEPSEEK_V4_STACKED_PARAMS_MAPPING,
    DeepseekV4CudaDecoderLayer,
    DeepseekV4ForCausalLM,
    DeepseekV4PlatformDecoderLayer,
    MqaAttentionBase,
    _apply_wo_a_bf16_matmul,
    _dequant_fp8_wo_a_streaming,
    hc_head_torch,
    make_hc_head_params,
)
from sglang.srt.models.deepseek_v4_platform_stage import NonCudaDSparkMixin
from sglang.srt.models.dspark import (
    BaseDSparkMarkovHead,
    DSparkConfidenceHead,
    VocabShard,
    gather_and_crop_vocab,
    project_through_lm_head,
)
from sglang.srt.runtime_context import (
    get_parallel,
    get_platform,
)
from sglang.srt.speculative.dspark_components.dspark_config import (
    builds_confidence_head,
    deepseek_v4_draft_stage_config,
    get_dspark_sample_from_anchor,
    parse_dspark_draft_config,
)
from sglang.srt.utils import is_gfx1250_supported, is_npu

logger = logging.getLogger(__name__)

_PAD_NUM_HEADS = 64

_is_npu = is_npu()
_is_gfx1250_supported = is_gfx1250_supported()


def apply_rotary_emb(
    x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False
) -> torch.Tensor:
    y = x
    x = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    if inverse:
        freqs_cis = freqs_cis.conj()
    if x.ndim == 3:
        freqs_cis = freqs_cis.view(x.size(0), 1, x.size(-1))
    else:
        freqs_cis = freqs_cis.view(1, x.size(1), 1, x.size(-1))
    x = torch.view_as_real(x * freqs_cis).flatten(-2)
    y.copy_(x)
    return y


def _dspark_fused_v41f_available(quant_config, config) -> bool:
    """Whether the draft may keep FP8 wo_a and run the target's fused V4.1 ops.

    Keeping FP8 wo_a is only safe when ``v41f_wv_o_proj`` will consume it, so
    this mirrors the target's static gates (geometry, FP8 checkpoint, 32-core
    DeepGEMM) before the loader skips the BF16 dequant.
    """
    if not (
        envs.SGLANG_NPU_DSPARK_FUSED_V41F.get()
        and envs.SGLANG_NPU_V41F_WV_O_PROJ.get()
        and _is_npu
        and is_npu_arch35()
        and use_npu_arch35_mxfp8_wo_a(quant_config, True)
    ):
        return False
    if (
        config.num_attention_heads,
        config.head_dim,
        config.o_lora_rank,
        config.hidden_size,
    ) != (64, 512, 1024, 5120):
        return False
    # ``v41f_wv_o_proj`` writes the wo_b GEMM directly and takes no bias.
    if getattr(config, "attention_bias", False):
        return False
    try:
        import deep_gemm
    except Exception:
        return False
    exp = getattr(deep_gemm, "experimental", None)
    return (
        exp is not None
        and hasattr(exp, "v41f_wv_o_proj")
        and deep_gemm.get_num_sms() == 32
    )


def _resolve_npu_wo_a_bmm(is_dsv41: bool):
    if (
        is_dsv41
        and envs.SGLANG_NPU_DSPARK_BF16_WO_A.get()
        and is_npu_arch35()
    ):
        import torch_npu

        return torch_npu.npu_transpose_batchmatmul
    return None


class DSparkAttention(MqaAttentionBase):
    def __init__(
        self,
        config: DeepSeekV4Config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_streams: Optional[List[torch.cuda.Stream]] = None,
    ) -> None:
        # The target's fused V4.1 ops read the checkpoint FP8 wo_a and its
        # ue8m0 scales, so the draft keeps them instead of dequantizing to BF16.
        # When the fused WV+O kernel cannot run, the draft keeps the BF16 path.
        self._fuse_v41f = _dspark_fused_v41f_available(quant_config, config)
        super().__init__(
            config,
            layer_id,
            quant_config,
            prefix,
            compress_ratio=0,
            fuse_wqa_wkv=False,
            wo_a_fp8=False,
            wo_a_keeps_quant_config=self._fuse_v41f,
            wo_b_reduce_results=True,
            rope_original_seq_len=0,
        )
        assert self.compress_ratio == 0, (
            "DSpark draft attention requires compress_ratio == 0."
        )
        self.window_size = int(
            getattr(config, "sliding_window", None) or config.window_size
        )

        self.attn = RadixAttention(
            self.n_local_heads,
            self.head_dim,
            self.softmax_scale,
            num_kv_heads=1,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )

        self.alt_streams = alt_streams
        self._is_npu_arch22 = is_npu_arch22()
        self._npu_wo_a_bmm = _resolve_npu_wo_a_bmm(self.is_dsv41)
        self._multi_stream_bs_limit = 128 if get_platform().is_blackwell else 64
        if _is_npu:
            self.register_buffer(
                "_q_post_norm_weight",
                torch.ones(self.head_dim),
                persistent=False,
            )
        if self._fuse_v41f:
            # ``MQALayer``'s fused V4.1 helpers are written against its own
            # attribute names; alias the draft's equivalents so the same code
            # paths run without duplicating the DeepGEMM weight prep. Use
            # ``object.__setattr__`` so the alias is not registered as a second
            # submodule (RadixAttention is already ``self.attn``).
            object.__setattr__(self, "attn_mqa", self.attn)
            self.compressor = None
            self.indexer = None
            self.q_rms_norm_ones = self._q_post_norm_weight
            self.use_v41f_wv_o_proj = False
            self._v41f_wv = None
            self._v41f_o = None
            self.use_v41f_qkv_lora = False
            self._v41f_qkv_w = None
            self._v41f_qb_w = None
            self._v41f_cos_sin = None
            self._v41f_index_q_dim = 0

    def kv_proj_only(self, x: torch.Tensor) -> torch.Tensor:
        kv, _ = self.wkv(x)
        return kv

    def _store_block_kv(
        self,
        *,
        kv: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        attn_backend,
        pool: DeepSeekV4TokenToKVPool,
    ) -> None:
        if is_unified_kv_triton():
            # unified_kv: SWA K lives in the shared bf16 ring (swa_kv_pool is
            # None). Use the unified ring write target -- get_unified_swa_loc
            # recomputes it from live positions for multi-step draft decode.
            pool.set_unified_key_buffer_radix_fused_norm_rope(
                layer_id=self.layer_id,
                swa_loc=attn_backend.get_unified_swa_loc(forward_batch),
                kv=kv,
                kv_weight=self.kv_norm.weight.data,
                eps=self.eps,
                freqs_cis=self.freqs_cis,
                positions=positions,
            )
            return
        rope_kwargs = {"forward_batch": forward_batch} if _is_npu else {}
        pool.set_swa_key_buffer_radix_fused_norm_rope(
            layer_id=self.layer_id,
            swa_loc=attn_backend.get_swa_out_cache_loc(forward_batch),
            kv=kv,
            kv_weight=self.kv_norm.weight.data,
            eps=self.eps,
            freqs_cis=self.freqs_cis,
            positions=positions,
            **rope_kwargs,
        )

    def _get_npu_rope_position_cache(
        self,
        forward_batch: ForwardBatch,
        positions: torch.Tensor,
        dtype: torch.dtype,
        inverse: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return rope_cos_sin(
            self.freqs_cis,
            None,
            forward_batch,
            positions,
            dtype,
            inverse=inverse,
            allow_build=True,
            cache_dtype=torch.float32,
        )

    def _compute_q(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        q_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q, _ = self.wq_a(x)
        q = self.q_norm(q)
        q, _ = self._project_q_b(q)
        q = q.view(-1, self.n_local_heads, self.head_dim)
        # The no-head-norm path indexes complex RoPE frequencies, unsupported on arch22.
        if not self.q_head_norm and not self._is_npu_arch22:
            if q_out is not None and q_out.dtype == torch.float8_e4m3fn:
                fused_q_norm_rope(q, q_out, None, self.freqs_cis, positions)
                return q_out
            if not _is_npu:
                fused_rope_inplace(
                    q[..., -self.rope_head_dim :],
                    None,
                    self.freqs_cis,
                    positions=positions,
                )
            else:
                apply_rotary_emb(
                    q[..., -self.rope_head_dim :], self.freqs_cis[positions]
                )
            if q_out is None:
                return q
            q_out.copy_(q)
            return q_out
        if not _is_npu:
            if q_out is None:
                q_out = torch.empty_like(q)
            fused_q_norm_rope(q, q_out, self.eps, self.freqs_cis, positions)
            return q_out
        import torch_npu

        if self.q_head_norm:
            q = torch_npu.npu_rms_norm(q, self._q_post_norm_weight, self.eps)[0]
        cos4, sin4 = Dsv4NpuRoPE.for_freqs(self.freqs_cis).get_cos_sin(
            positions,
            q.dtype,
            view_4d=True,
            inverse=False,
            allow_build=True,
            cache_dtype=torch.float32,
        )
        Dsv4NpuRoPE.apply_rotary_mul_inplace(
            q,
            None,
            cos4,
            sin4,
            qk_nope_dim=q.shape[-1] - self.rope_head_dim,
        )
        if q_out is not None:
            q_out.copy_(q)
            return q_out
        return q

    def _can_fuse_swa(self, attn_backend, forward_batch, rows):
        return (
            self._fuse_v41f
            and getattr(self.attn, "_v41f_fused_flashmla", False)
            and not is_unified_kv_triton()
            and forward_batch.forward_mode.is_target_verify()
            and getattr(attn_backend, "_draft_uses_528b", False)
            and attn_backend.forward_metadata.ori_topk_length.numel() == rows
            and rows > 0
            and decode_fast_path_enabled(envs.SGLANG_NPU_DSPARK_FUSED_SWA_ATTENTION)
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        defer_all_reduce: bool = False,
    ) -> torch.Tensor:
        # Idle ranks have no draft KV rows or attention metadata, but still
        # participate in the shared MoE forward later in the draft stage.
        if forward_batch.forward_mode.is_idle():
            return torch.zeros_like(hidden_states)

        from sglang.srt.model_executor.forward_context import get_attn_backend

        pool = _resolve_dspark_pool()
        attn_backend = get_attn_backend()
        rd = self.rope_head_dim

        enable_multi_stream = (
            self.alt_streams is not None
            and get_is_capture_mode()
            and hidden_states.shape[0] <= self._multi_stream_bs_limit
        )

        # The packed SWA backend and WV/O must agree on the row count: WV/O
        # consumes the attention's FP8 payload and packed scales directly.
        fused_attention = not defer_all_reduce and self._can_fuse_swa(
            attn_backend, forward_batch, hidden_states.shape[0]
        )
        self.attn._v41f_fused_flashmla_call = fused_attention
        q_padded: Optional[torch.Tensor] = None
        q_out: Optional[torch.Tensor] = None
        if (
            not fused_attention
            and pool.uniform_fp8
            and not self.q_head_norm
            and self.n_local_heads in (8, 16, 32, 64, 128)
        ):
            q_out = torch.empty(
                (hidden_states.shape[0], self.n_local_heads, self.head_dim),
                dtype=torch.float8_e4m3fn,
                device=hidden_states.device,
            )
        elif self.n_local_heads < _PAD_NUM_HEADS and not self._is_npu_arch22:
            q_padded = hidden_states.new_empty(
                hidden_states.shape[0], _PAD_NUM_HEADS, self.head_dim
            )
            q_out = q_padded[:, : self.n_local_heads, :]

        # The fused V4.1 QKV-LoRA kernel emits q_b and writes the 528-byte
        # window row itself, so it replaces the separate wq_a/wkv/wq_b chain,
        # the q/kv norms and RoPE, and the per-layer KV store in one launch. It
        # is a single ordered call, so the multi-stream fork is disabled.
        fuse_qkv = (
            self._fuse_v41f
            and getattr(self, "use_v41f_qkv_lora", False)
            and q_padded is None
            and not is_unified_kv_triton()
            and forward_batch.forward_mode.is_target_verify()
            and hidden_states.shape[0] > 0
        )
        if fuse_qkv:
            from sglang.srt.models.deepseek_v4 import MQALayer

            q = MQALayer._forward_prepare_v41f_qkv_lora(
                self, hidden_states, positions, forward_batch, attn_backend, q_out
            )
            # q is the bf16 sentinel the backend ignores; q_out (when set) is
            # the roped FP8 query the attention kernel actually reads.
            attn_k = q
            if q_out is not None:
                q = q_out
            kv = None
        elif enable_multi_stream:
            current_stream = torch.get_device_module().current_stream()
            stream_kv = self.alt_streams[0]
            stream_kv.wait_stream(current_stream)
            with torch.get_device_module().stream(stream_kv):
                kv = self.kv_proj_only(hidden_states)
                self._store_block_kv(
                    kv=kv,
                    positions=positions,
                    forward_batch=forward_batch,
                    attn_backend=attn_backend,
                    pool=pool,
                )
            q = self._compute_q(hidden_states, positions, q_out=q_out)
            current_stream.wait_stream(stream_kv)
        else:
            kv = self.kv_proj_only(hidden_states)
            self._store_block_kv(
                kv=kv,
                positions=positions,
                forward_batch=forward_batch,
                attn_backend=attn_backend,
                pool=pool,
            )
            q = self._compute_q(hidden_states, positions, q_out=q_out)

        if q_padded is not None:
            q = q_padded
        attn_sink = self._local_attn_sink(
            self.n_local_heads if self._is_npu_arch22 else None
        )

        # When the prepare path already wrote the cache, the backend skips the
        # store and q stands in as the k/v sentinel (same as the target layer).
        if not fuse_qkv:
            attn_k = kv
        o = attn_backend.forward(
            q=q,
            k=attn_k,
            v=attn_k,
            layer=self.attn,
            forward_batch=forward_batch,
            compress_ratio=0,
            attn_sink=attn_sink,
            save_kv_cache=False,
        )

        if fused_attention:
            # The vendor epilogue already applied inverse RoPE and MXFP8 cast.
            return MQALayer._project_wv_o_fused(self, o, positions, forward_batch)

        if o.shape[1] != self.n_local_heads:
            o = o[:, : self.n_local_heads, :]
            if self._npu_wo_a_bmm is not None:
                o = o.contiguous()

        # ``v41f_wv_o_proj`` folds the inverse RoPE, the per-group MXFP8 quant
        # and the wo_a/wo_b GEMM pair into one kernel, exactly as the target
        # layer does. It cannot defer the wo_b all-reduce.
        if (
            self._fuse_v41f
            and getattr(self, "use_v41f_wv_o_proj", False)
            and not defer_all_reduce
            and o.dtype == torch.bfloat16
            and o.shape[0] > 0
        ):
            from sglang.srt.models.deepseek_v4 import MQALayer

            return MQALayer._project_wv_o_fused(self, o, positions, forward_batch)

        if not _is_npu:
            fused_rope_inplace(
                o[..., -rd:], None, self.freqs_cis, positions=positions, inverse=True
            )
        else:
            cos4, sin4 = rope_cos_sin(
                self.freqs_cis,
                None,
                forward_batch,
                positions,
                o.dtype,
                inverse=True,
                cache_dtype=torch.float32,
                allow_build=True,
            )
            Dsv4NpuRoPE.apply_rotary_mul_inplace(
                o,
                None,
                cos4,
                sin4,
                qk_nope_dim=o.shape[-1] - rd,
            )

        value = self._project_wo_a(o, q.dtype, forward_batch.forward_mode).flatten(1)
        out, _ = self.wo_b(value, skip_all_reduce=defer_all_reduce)
        return (
            mhc.AttnOutput(out)
            if _is_cuda and defer_all_reduce and self.attn_tp_size > 1
            else out
        )

    def _project_wo_a(
        self,
        attention: torch.Tensor,
        output_dtype: torch.dtype,
        forward_mode: ForwardMode,
    ) -> torch.Tensor:
        tokens, heads, head_dim = attention.shape
        grouped = attention.view(
            tokens, self.n_local_groups, heads * head_dim // self.n_local_groups
        )
        weight = self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1)
        if not _is_npu:
            return _apply_wo_a_bf16_matmul(
                grouped,
                weight,
                is_decode=forward_mode.is_decode(),
                is_target_verify=forward_mode.is_target_verify(),
                fast_path=self.is_dsv41,
            )
        npu_bmm = self._npu_wo_a_bmm
        if (
            npu_bmm is not None
            and tokens > 0
            and grouped.dtype == weight.dtype == output_dtype == torch.bfloat16
            and grouped.is_contiguous()
            and weight.is_contiguous()
        ):
            # Groups are the BMM batch axis. The input permutations expose
            # [G, T, K] and [G, K, R]; the output returns [T, G, R] for WoB.
            return npu_bmm(
                grouped,
                weight,
                perm_x1=(1, 0, 2),
                perm_x2=(0, 2, 1),
                perm_y=(1, 0, 2),
            )
        return torch.einsum("tgd,grd->tgr", grouped.float(), weight.float()).to(
            output_dtype
        )

    @staticmethod
    def accepts_mxfp8_swizzled_input():
        return False


def _resolve_dspark_pool() -> DeepSeekV4TokenToKVPool:
    pool = get_token_to_kv_pool()
    assert isinstance(pool, DeepSeekV4TokenToKVPool), (
        "DSpark draft attention requires a DeepSeekV4TokenToKVPool, "
        f"got {type(pool).__name__}."
    )
    return pool


class MarkovW2ShardGeometry(msgspec.Struct, frozen=True):
    tp_size: int
    org_vocab_start: int
    org_vocab_end: int
    num_embeddings_per_partition: int
    num_embeddings_padded: int


class DSparkV4MarkovHead(BaseDSparkMarkovHead):
    def __init__(
        self, *, vocab_size: int, markov_rank: int, is_dsv41: bool = False
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.markov_rank = int(markov_rank)
        self._is_dsv41 = bool(is_dsv41)
        self._use_npu_bf16_lm_head = False
        if self.markov_rank <= 0:
            raise ValueError(
                f"DSparkV4MarkovHead requires markov_rank > 0, got {self.markov_rank}."
            )
        self.markov_w1 = VocabParallelEmbedding(
            self.vocab_size, self.markov_rank, enable_tp=False
        )
        self._opt_markov_w2_bf16 = envs.SGLANG_DSPARK_OPT_MARKOV_W2_BF16.get()
        self._opt_markov_w2_tp_shard = envs.SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD.get()
        markov_w2_dtype = torch.bfloat16 if self._opt_markov_w2_bf16 else torch.float32
        self.markov_w2 = nn.Linear(
            self.markov_rank, self.vocab_size, bias=False, dtype=markov_w2_dtype
        )
        self._tp_shard: Optional[MarkovW2ShardGeometry] = None
        self._shard_group = None

    def configure_tp_shard(self, *, lm_head: nn.Module) -> None:
        if not self._opt_markov_w2_tp_shard:
            return
        if int(lm_head.org_vocab_size) != self.vocab_size:
            raise ValueError(
                "DSpark markov_w2 TP-shard requires lm_head.org_vocab_size == "
                f"markov vocab_size, got {int(lm_head.org_vocab_size)} vs "
                f"{self.vocab_size}."
            )
        tp_size = int(lm_head.tp_size)
        per_partition = int(lm_head.num_embeddings_per_partition)
        num_padded = int(lm_head.num_embeddings_padded)
        if per_partition * tp_size != num_padded:
            raise ValueError(
                "DSpark markov_w2 TP-shard could not align to the lm_head partition: "
                f"num_embeddings_per_partition({per_partition}) * tp_size({tp_size}) != "
                f"num_embeddings_padded({num_padded})."
            )
        # Follow lm_head's group choice; attn_tp_group degenerates to size 1
        # under prefill CP while lm_head still shards over the full TP group.
        parallel = get_parallel()
        shard_group = (
            parallel.attn_tp_group
            if getattr(lm_head, "use_attn_tp_group", False)
            else parallel.tp_group
        )
        shard_group_size = shard_group.world_size
        if shard_group_size != tp_size:
            raise ValueError(
                "DSpark markov_w2 TP-shard needs the per-step all-gather group to "
                f"equal the lm_head shard group, got shard_group_size="
                f"{shard_group_size} vs lm_head tp_size={tp_size}. "
                "Disable SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD."
            )
        self._shard_group = shard_group
        self._tp_shard = MarkovW2ShardGeometry(
            tp_size=tp_size,
            org_vocab_start=int(lm_head.shard_indices.org_vocab_start_index),
            org_vocab_end=int(lm_head.shard_indices.org_vocab_end_index),
            num_embeddings_per_partition=per_partition,
            num_embeddings_padded=num_padded,
        )
        # A rank holding the whole unpadded vocab has nothing to gather, so the
        # draft step adds the bias, keeps the logits and selects in one pass.
        if per_partition == self.vocab_size:
            return
        vocab_gather = make_vocab_gather(
            shard_group,
            local_width=per_partition,
            prefer_nvlink=self._is_dsv41
            and envs.SGLANG_DSPARK_NVLINK_VOCAB_GATHER.get(),
        )
        if shard_group.rank == 0:
            cls_name = type(vocab_gather).__name__
            logger.info("DSpark markov_w2 vocab gather: %s", cls_name)
        self.vocab_shard = VocabShard(
            start=self._tp_shard.org_vocab_start,
            width=self._tp_shard.org_vocab_end - self._tp_shard.org_vocab_start,
            gather=vocab_gather,
        )

    def get_prev_embeddings(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.markov_w1(token_ids.long())

    def project_bias(
        self, latent_states: torch.Tensor, *, weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        weight = self.markov_w2.weight if weight is None else weight
        if self._opt_markov_w2_bf16:
            if self._use_npu_bf16_lm_head:
                from sglang.srt.hardware_backend.npu.dsv4.gemm import can_use_bf16_head

                latent_bf16 = latent_states.to(weight.dtype)
                if can_use_bf16_head(latent_bf16, weight):
                    from sglang.kernels.ops.gemm.npu_deep_gemm import npu_bf16_gemm

                    return npu_bf16_gemm(latent_bf16, weight)
            return F.linear(latent_states.to(weight.dtype), weight).float()
        return F.linear(latent_states.float(), weight)

    def step_bias(
        self,
        prev_tokens: torch.Tensor,
        *,
        hidden_states: Optional[torch.Tensor],
        state: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        del hidden_states
        latent = self.get_prev_embeddings(prev_tokens)
        shard = self._tp_shard
        if shard is None:
            return self.project_bias(latent), state
        weight_local = self.markov_w2.weight[
            shard.org_vocab_start : shard.org_vocab_end
        ]
        if self._opt_markov_w2_bf16:
            if self._use_npu_bf16_lm_head:
                return self.project_bias(latent, weight=weight_local), state
            # Keep the bias in BF16; the step add upcasts it to FP32.
            return F.linear(latent.to(weight_local.dtype), weight_local), state
        return F.linear(latent.float(), weight_local), state

    def step_logits_dtype(self, base_dtype: torch.dtype) -> torch.dtype:
        # The bias is FP32 or upcast into an FP32 add, sharded or not.
        del base_dtype
        return torch.float32

    def forward(self, token_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        embed = self.get_prev_embeddings(token_ids)
        logits = self.project_bias(embed)
        return logits, embed


def build_dspark_v4_confidence_head(
    *, config: DeepSeekV4Config, markov_rank: int
) -> Optional[DSparkConfidenceHead]:
    if not builds_confidence_head(config):
        return None
    with_markov_cfg = getattr(config, "confidence_head_with_markov", None)
    with_markov = (
        (markov_rank > 0) if with_markov_cfg is None else bool(with_markov_cfg)
    )
    if with_markov and markov_rank <= 0:
        raise ValueError(
            "DSpark V4 confidence_head_with_markov requires markov_rank > 0, "
            f"got markov_rank={markov_rank}."
        )
    return DSparkConfidenceHead(
        hidden_size=int(config.hidden_size),
        markov_rank=int(markov_rank),
        with_markov=with_markov,
        bias=False,
    )


class DSparkV4StageMixin:
    def __init__(
        self,
        config: DeepSeekV4Config,
        layer_id: int,
        stage_id: int,
        num_stages: int,
        num_target_layers: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_streams: Optional[List[torch.cuda.Stream]] = None,
        hc_stats_stream: Optional[torch.cuda.Stream] = None,
        moe_routed_quant_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        super().__init__(
            config=deepseek_v4_draft_stage_config(config),
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=prefix,
            is_nextn=True,
            boundary_pre_from_prev=config.hc_pre_from_prev_sublayer,
            boundary_mhc_fusions=False,
            alt_streams=alt_streams,
            hc_stats_stream=hc_stats_stream,
            moe_routed_quant_stream=moe_routed_quant_stream,
        )
        self.stage_id = stage_id
        self.dim = config.hidden_size

        if stage_id == 0:
            if num_target_layers <= 0:
                raise ValueError(
                    "DSpark needs target layers for the target-hidden projection."
                )
            self.main_proj = ReplicatedLinear(
                config.hidden_size * num_target_layers,
                config.hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("main_proj", prefix),
            )
            self.main_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        if stage_id == num_stages - 1:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if self.hc_pre_from_prev_sublayer:
                # V4.1 collapses the head with the last FFN's pre-mix; the
                # checkpoint carries no hc_head_* tensors for the stages.
                self.hc_head_fn = self.hc_head_base = self.hc_head_scale = None
            else:
                (
                    self.hc_head_fn,
                    self.hc_head_base,
                    self.hc_head_scale,
                ) = make_hc_head_params(config.hc_mult, config.hidden_size)

    def _build_self_attn(
        self,
        *,
        config: DeepSeekV4Config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        alt_streams: Optional[List[torch.cuda.Stream]],
        compress_ratio_override: Optional[int],
    ) -> nn.Module:
        del compress_ratio_override
        return DSparkAttention(
            config=config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=prefix,
            alt_streams=alt_streams,
        )


class DSparkV4CudaStage(DSparkV4StageMixin, DeepseekV4CudaDecoderLayer):
    def _run_boundary_attention(
        self, hidden_states, positions, forward_batch, quantized
    ):
        return self.self_attn(
            positions, hidden_states, forward_batch, defer_all_reduce=True
        )

    def forward(self, positions, hidden_states, forward_batch):
        return super().forward(
            positions,
            hidden_states,
            None,
            forward_batch,
            None,
            allow_cross_layer_fusion=False,
        )


class DSparkV4PlatformStage(
    NonCudaDSparkMixin, DSparkV4StageMixin, DeepseekV4PlatformDecoderLayer
):
    """Non-CUDA draft with platform mHC operations."""


DSparkV4Stage = DSparkV4CudaStage if _is_cuda else DSparkV4PlatformStage


class DeepseekV4ForCausalLMDSpark(nn.Module):
    draft_parallel_spec = DraftParallelSpec(tp_execution=DraftTPExecution.TARGET_LAYOUT)

    # ModelSlim NPU checkpoints carry QuaRot-aligned, MTP-local
    # embedding/head weights. The native CUDA path keeps the original DSpark
    # behavior and shares the target model's vocabulary modules.
    uses_own_vocab_modules = _is_npu and not is_npu_arch35()
    precompile_kernels_after_loading = (
        DeepseekV4ForCausalLM.precompile_kernels_after_loading
    )

    @classmethod
    def shared_experts_fusion_disable_reason(
        cls,
        hf_config,
        quant_config,
    ):
        if cls.uses_own_vocab_modules:
            return (
                "NPU DSpark ModelSlim weight loading does not support mapping "
                "shared experts into fused expert slots."
            )

        return DeepseekV4ForCausalLM.shared_experts_fusion_disable_reason(
            hf_config, quant_config
        )

    @classmethod
    def num_fusable_shared_experts(cls, hf_config) -> int:
        return DeepseekV4ForCausalLM.num_fusable_shared_experts(hf_config)

    def __init__(
        self,
        config: DeepSeekV4Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self._is_npu_arch22 = is_npu_arch22()
        self.num_fused_shared_experts = get_num_fused_shared_experts()

        dspark_config = parse_dspark_draft_config(draft_hf_config=config)
        if not dspark_config.require_markov():
            raise ValueError(
                "DSpark V4 draft requires markov_rank > 0, "
                f"got markov_rank={dspark_config.markov_rank}."
            )
        self.gamma = int(
            dspark_config.resolve_gamma(default=int(config.num_hidden_layers))
        )
        self.sample_from_anchor = get_dspark_sample_from_anchor(config)
        self.block_size = self.gamma
        if dspark_config.target_layer_ids is not None:
            self.num_stages = len(dspark_config.target_layer_ids)
        else:
            self.num_stages = int(getattr(config, "num_nextn_predict_layers", 1) or 1)

        target_num_layers = (
            int(dspark_config.num_target_layers)
            if dspark_config.num_target_layers is not None
            else int(getattr(config, "num_hidden_layers", 1))
        )
        if dspark_config.target_layer_ids is not None:
            self.num_target_features = len(dspark_config.target_layer_ids)
        else:
            self.num_target_features = target_num_layers

        self.start_layer = 0
        self.end_layer = self.num_stages
        use_multi_stream = (
            (
                envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
                or envs.SGLANG_NPU_USE_MULTI_STREAM.get()
            )
            and envs.SGLANG_DSPARK_ENABLE_MULTI_STREAM.get()
            and (_is_npu or torch.cuda.is_available())
        )
        self.alt_streams: Optional[List[torch.cuda.Stream]] = (
            [torch.get_device_module().Stream()] if use_multi_stream else None
        )
        self.moe_routed_quant_stream = (
            torch.cuda.Stream()
            if use_multi_stream
            and torch.version.cuda is not None
            and getattr(config, "hc_pre_from_prev_sublayer", False)
            else None
        )
        self.hc_stats_stream = (
            torch.cuda.Stream()
            if use_multi_stream
            and torch.version.cuda is not None
            and get_platform().is_blackwell
            and getattr(config, "hc_pre_from_prev_sublayer", False)
            else None
        )
        with (
            layer_stack(final_read=hc_boundary.FinalRead())
            if _is_cuda
            else nullcontext()
        ):
            self.stages = nn.ModuleList(
                [
                    DSparkV4Stage(
                        config=config,
                        layer_id=stage_id,
                        stage_id=stage_id,
                        num_stages=self.num_stages,
                        num_target_layers=self.num_target_features,
                        quant_config=quant_config,
                        prefix=add_prefix(f"stages.{stage_id}", prefix),
                        alt_streams=self.alt_streams,
                        hc_stats_stream=self.hc_stats_stream,
                        moe_routed_quant_stream=self.moe_routed_quant_stream,
                    )
                    for stage_id in range(self.num_stages)
                ]
            )
        self.markov_head = DSparkV4MarkovHead(
            vocab_size=int(config.vocab_size),
            markov_rank=int(dspark_config.markov_rank),
            is_dsv41=getattr(config, "model_type", None) == "deepseek_v41",
        )
        self.confidence_head = build_dspark_v4_confidence_head(
            config=config, markov_rank=int(dspark_config.markov_rank)
        )
        self.hc_mult = int(config.hc_mult)
        self._draft_identity_seeds = {}
        self.norm_eps = float(config.rms_norm_eps)
        self.hc_eps = float(config.hc_eps)
        self.hc_pre_from_prev_sublayer = bool(
            getattr(config, "hc_pre_from_prev_sublayer", False)
        )
        self.use_npu_draft_mega_mhc = (
            self.hc_pre_from_prev_sublayer
            and envs.SGLANG_NPU_DSPARK_MEGA_MHC.get()
            and _is_npu
            and is_npu_arch35()
        )

        if self.uses_own_vocab_modules:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                prefix=add_prefix("embed_tokens", prefix),
                enable_tp=not is_dp_attention_enabled(),
            )
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=add_prefix("lm_head", prefix),
                use_attn_tp_group=get_parallel().enable_dp_lm_head,
            )
        else:
            self.embed_tokens: Optional[nn.Module] = None
            self.lm_head: Optional[nn.Module] = None
        self._use_fp32_lm_head = envs.SGLANG_DSPARK_FP32_LM_HEAD.get()
        self._use_npu_bf16_lm_head = False
        self._use_npu_fp8_main_proj = False
        if _is_npu:
            from sglang.srt.hardware_backend.npu.dsv4.gemm import projection_enabled

            self._use_npu_bf16_lm_head = projection_enabled(
                config, projection="lm_head"
            )
            self._use_npu_fp8_main_proj = projection_enabled(
                config, projection="dspark_main"
            )
        self.markov_head._use_npu_bf16_lm_head = self._use_npu_bf16_lm_head
        self._opt_markov_w2_tp_shard = envs.SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD.get()
        if self.lm_head is not None:
            self.markov_head.configure_tp_shard(lm_head=self.lm_head)

    @property
    def enable_confidence_head(self) -> bool:
        return self.confidence_head is not None

    def attach_shared_modules(
        self, *, embed_tokens: nn.Module, lm_head: nn.Module
    ) -> None:
        if not self.uses_own_vocab_modules:
            self.embed_tokens = embed_tokens
            self.lm_head = lm_head
        self.markov_head.configure_tp_shard(lm_head=self.lm_head)

    def setup_npu_main_proj(self) -> None:
        from sglang.srt.hardware_backend.npu.dsv4.gemm import prepare_fp8_projection

        layer = self.stages[0].main_proj
        layer._npu_deepgemm_weight = (
            prepare_fp8_projection(
                layer, input_size=layer.input_size, output_size=layer.output_size
            )
            if self._use_npu_fp8_main_proj
            else None
        )
        if self._use_npu_fp8_main_proj:
            if layer._npu_deepgemm_weight is None:
                logger.warning(
                    "DSpark main_proj DeepGEMM unsupported weight layout: shape=%s dtype=%s",
                    tuple(layer.weight.shape),
                    layer.weight.dtype,
                )
            else:
                logger.info(
                    "DSpark main_proj DeepGEMM enabled: N=%s K=%s",
                    layer.output_size,
                    layer.input_size,
                )

    def project_target_hidden(self, main_hidden: torch.Tensor) -> torch.Tensor:
        stage0 = self.stages[0]
        if _is_npu:
            from sglang.srt.hardware_backend.npu.dsv4.gemm import apply_fp8_projection

            projected, _ = apply_fp8_projection(stage0.main_proj, main_hidden)
        else:
            projected, _ = stage0.main_proj(main_hidden)
        return stage0.main_norm(projected)

    def write_target_hidden_kv(
        self,
        *,
        main_hidden: torch.Tensor,
        swa_loc: torch.Tensor,
        positions: torch.Tensor,
        pool: DeepSeekV4TokenToKVPool,
    ) -> None:
        kvs = self.project_commit_kv(main_hidden=main_hidden, pool=pool)
        self.store_commit_kv(kvs=kvs, swa_loc=swa_loc, positions=positions, pool=pool)

    def project_commit_kv(
        self, *, main_hidden: torch.Tensor, pool: DeepSeekV4TokenToKVPool
    ) -> List[torch.Tensor]:
        """The context rows' per-stage KV, before norm / rope / store; reads no KV
        location, so it can run before the accept decides what is committed."""
        main_x = self.project_target_hidden(main_hidden)
        return CommitKvProj.execute(
            main_x=main_x,
            wkv_linears=[stage.self_attn.wkv for stage in self.stages],
            # The FlashMLA writer reads an explicit KV row stride, so views are fine.
            # The fused commit kernel stacks the stages, so NPU views are fine too.
            allow_strided_output=(
                (get_platform().is_blackwell or _is_npu)
                and not is_unified_kv_triton()
                and not pool.uniform_fp8
            ),
        )

    def store_commit_kv(
        self,
        *,
        kvs: List[torch.Tensor],
        swa_loc: torch.Tensor,
        positions: torch.Tensor,
        pool: DeepSeekV4TokenToKVPool,
    ) -> None:
        swa_loc = swa_loc.to(torch.int32)
        # Under unified_kv the swa_kv_pool is None; the caller passes a unified
        # ring loc (state_slot * ring + pos % ring, -1 for uncommitted) so the
        # store just needs to target the bf16 ring instead of the fp8 flashmla
        # buffer. Same swa_loc/positions contract either way.
        if not is_unified_kv_triton():
            fused = getattr(
                pool, "set_swa_key_buffer_radix_fused_norm_rope_stacked", None
            )
            if fused is not None:
                stages = list(self.stages)
                writer_args = {}
                if _is_npu and envs.SGLANG_NPU_DSV41_DRAFT_FUSED_COMMIT_WRITER.get():
                    writer_args["packed_rope_tables"] = tuple(
                        getattr(stage.self_attn, "_v41f_cos_sin", None) for stage in stages
                    )
                if fused(
                    layer_ids=[stage.self_attn.layer_id for stage in stages],
                    swa_loc=swa_loc,
                    kvs=list(kvs),
                    kv_weights=[
                        stage.self_attn.kv_norm.weight.data for stage in stages
                    ],
                    eps_list=[stage.self_attn.eps for stage in stages],
                    freqs_cis_list=[stage.self_attn.freqs_cis for stage in stages],
                    positions=positions,
                    **writer_args,
                ):
                    return
        store_kv = (
            pool.set_unified_key_buffer_radix_fused_norm_rope
            if is_unified_kv_triton()
            else pool.set_swa_key_buffer_radix_fused_norm_rope
        )
        for stage, kv in zip(self.stages, kvs):
            attn = stage.self_attn
            store_kv(
                layer_id=attn.layer_id,
                swa_loc=swa_loc,
                kv=kv,
                kv_weight=attn.kv_norm.weight.data,
                eps=attn.eps,
                freqs_cis=attn.freqs_cis,
                positions=positions,
            )

    def forward_embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.embed_tokens is None:
            raise ValueError(
                "DeepseekV4ForCausalLMDSpark requires the target embed_tokens "
                "(call attach_shared_modules first)."
            )
        return self._expand_hc(self.embed_tokens(input_ids))

    def _expand_hc(self, embeds: torch.Tensor) -> torch.Tensor:
        return embeds.unsqueeze(1).repeat(1, self.hc_mult, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        get_embedding: bool = False,
        pp_proxy_tensors=None,
    ) -> LogitsProcessorOutput:
        if _is_npu:
            from sglang.srt.layers.moe.mega_gate import mega_gate_forward_scope

            previous_indices = getattr(forward_batch, "_v41f_qkv_index_cache", None)
            try:
                with mega_gate_forward_scope(forward_batch):
                    return self._forward_impl(input_ids, positions, forward_batch, input_embeds)
            finally:
                residual_batch.clear(forward_batch)
                clear_rope_cos_sin(forward_batch)
                forward_batch.__dict__.pop("_draft_gate_rows", None)
                if previous_indices is None:
                    forward_batch.__dict__.pop("_v41f_qkv_index_cache", None)
                else:
                    forward_batch._v41f_qkv_index_cache = previous_indices
        if not _is_cuda:
            return self._forward_impl(input_ids, positions, forward_batch, input_embeds)
        from sglang.srt.layers.moe.mega_gate import mega_gate_forward_scope

        try:
            with mega_gate_forward_scope(forward_batch):
                return self._forward_impl(
                    input_ids, positions, forward_batch, input_embeds
                )
        finally:
            residual_batch.clear(forward_batch)

    @cached_property
    def _draft_mhc_boundaries(
        self,
    ) -> tuple[tuple[mhc.HcNextBoundary, Optional[mhc.HcNextBoundary]], ...]:
        """Describe the FFN and next attention consumers for each Draft stage."""
        next_attention = tuple(
            mhc.make_boundary(
                stage.input_layernorm,
                accepts_mxfp8=False,
                hc=stage.attn_hc,
            )
            for stage in self.stages[1:]
        ) + (None,)
        return tuple(
            (
                mhc.make_boundary(
                    stage.post_attention_layernorm,
                    accepts_mxfp8=False,
                    hc=stage.ffn_hc,
                    npu_mxfp8=(mhc.npu_mega_moe_handoff_of(stage.mlp) if _is_npu else None),
                ),
                attention,
            )
            for stage, attention in zip(self.stages, next_attention)
        )

    @cached_property
    def _packed_mhc_boundaries(self):
        from sglang.srt.hardware_backend.npu.dsv4.mxfp8_handoff import attention_destination

        def qkv_input(rows, _forward_batch=None):
            return attention_destination(rows.shape[0], rows.shape[1], rows.device)

        return tuple(
            (ffn, attn._replace(npu_mxfp8=qkv_input) if attn is not None else None)
            for ffn, attn in self._draft_mhc_boundaries
        )

    def _entry_premix(self, rows, device):
        """Identity weights are immutable. Graphs can read the warmup allocation."""
        capacity = 1 << max(0, (rows - 1).bit_length())
        key = (device, capacity)
        seed = self._draft_identity_seeds.get(key)
        if seed is None:
            if torch.npu.is_current_stream_capturing():
                return None  # The ordinary mHC entry also handles uncached shapes.
            seed = torch.zeros(capacity, self.hc_mult, device=device, dtype=torch.float32)
            seed[:, 0] = 1
            # A captured graph may still hold any earlier bucket's address.
            self._draft_identity_seeds[key] = seed
        return seed[:rows]

    def _forward_impl(self, input_ids, positions, forward_batch, input_embeds):
        if input_embeds is None:
            input_embeds = self.forward_embed(input_ids)
        elif input_embeds.dim() == 2:
            input_embeds = self._expand_hc(input_embeds)
        x = input_embeds
        packed_stages = False
        pre = None
        if (
            _is_npu
            and self.stages[0].self_attn.is_dsv41
            and x.dtype == torch.bfloat16
            and not forward_batch.forward_mode.is_idle()
        ):
            from sglang.srt.model_executor.forward_context import get_attn_backend
            from sglang.srt.models.deepseek_v4 import _V41fQKVIndexCache

            backend = get_attn_backend()
            # The packed kernel reads the full table at each live position.
            # Only stages taking the BF16 path need gathered cos/sin rows.
            eager_attention = [
                stage.self_attn for stage in self.stages
                if not (self.use_npu_draft_mega_mhc and
                        stage.self_attn._can_fuse_swa(backend, forward_batch, x.shape[0]))
            ]
            packed_stages = not eager_attention
            if eager_attention:
                prime_rope_cos_sin(eager_attention, forward_batch, positions,
                                   cache_dtype=torch.float32, allow_build=True)
            if len(eager_attention) < len(self.stages):
                index_cache = _V41fQKVIndexCache()
                bound, _ = self.stages[0].mlp.topk.routing_inputs()
                if (envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.get() and bound is not None
                        and positions.ndim == 1 and positions.numel() == x.shape[0]):
                    from sglang.srt.hardware_backend.npu.dsv4.dspark_rows import (
                        prepare_positions_and_mask,
                    )
                    slots = None
                    if packed_stages and envs.SGLANG_NPU_DSV41_QKV_PACK_MXFP8.get():
                        write_slots = backend.get_swa_out_cache_loc(forward_batch)
                        if write_slots.shape == positions.shape:
                            slots = write_slots
                    # All packed stages share the same SWA write slots. Convert
                    # them alongside positions and the router's live-row mask.
                    pos32, valid, slot32 = prepare_positions_and_mask(positions, bound, slots)
                    index_cache.positions = positions
                    index_cache.positions_i32 = pos32
                    if slots is not None:
                        index_cache.slots = slots
                        index_cache.slots_i32 = slot32
                    forward_batch._draft_gate_rows = (bound, valid)
                forward_batch._v41f_qkv_index_cache = index_cache
        if _is_cuda:
            residual_batch.start(forward_batch)
        # Draft stages do not have recorder layer indices.
        with get_global_expert_distribution_recorder().disable_this_region():
            if self.use_npu_draft_mega_mhc:
                state = mhc.HcState(x, pre=self._entry_premix(x.shape[0], x.device))
                for stage, (ffn_boundary, next_attention) in zip(
                    self.stages, self._packed_mhc_boundaries if packed_stages else self._draft_mhc_boundaries
                ):
                    state = stage.forward_with_mhc_state(
                        positions,
                        state,
                        forward_batch,
                        next_attention,
                        ffn_boundary=ffn_boundary,
                    )
                x, pre = state.residual, state.pre
            else:
                for stage in self.stages:
                    if _is_cuda:
                        x = stage(positions, x, forward_batch)
                    else:
                        x, pre = stage(positions, x, forward_batch, pre)
        if _is_cuda:
            x = residual_batch.read_output(
                x, forward_batch, hc_boundary.FinalRead(), None
            )
            if self.hc_pre_from_prev_sublayer:
                pre, x = x.pre, x.residual
        if self.hc_pre_from_prev_sublayer:
            if self._is_npu_arch22:
                x = mhc.combine_premix(x, pre)
            else:
                from sglang.kernels.ops.layernorm.mhc import mhc_combine

                # The kernel widens each element to fp32 as it loads it.
                x = mhc_combine(x.flatten(1), pre, self.hc_mult, x.dtype)
        return LogitsProcessorOutput(next_token_logits=None, hidden_states=x)

    def collapse_hc_head(self, x: torch.Tensor) -> torch.Tensor:
        if self.hc_pre_from_prev_sublayer:
            assert x.dim() == 2, "V4.1 draft hidden states leave forward() collapsed"
            return x
        last = self.stages[-1]
        if _is_gfx1250_supported and x.is_cuda and x.numel() > 0:
            from sglang.kernels.ops.layernorm.mhc_head import fused_hc_head

            return fused_hc_head(
                x.contiguous(),
                last.hc_head_fn,
                last.hc_head_scale,
                last.hc_head_base,
                norm_eps=self.norm_eps,
                hc_eps=self.hc_eps,
            )
        return hc_head_torch(
            x,
            last.hc_head_fn,
            last.hc_head_scale,
            last.hc_head_base,
            norm_eps=self.norm_eps,
            hc_eps=self.hc_eps,
        )

    def compute_base_logits(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_post_hc = self.collapse_hc_head(x)
        return self._logits_from_x_post_hc(x_post_hc), x_post_hc

    def _logits_from_x_post_hc(self, x_post_hc: torch.Tensor) -> torch.Tensor:
        if self.lm_head is None:
            raise ValueError(
                "DeepseekV4ForCausalLMDSpark requires the target lm_head "
                "(call attach_shared_modules first)."
            )
        last = self.stages[-1]
        x = last.norm(x_post_hc)
        weight = self.lm_head.weight
        if self._use_fp32_lm_head and weight.is_floating_point():
            local_logits = F.linear(x.float(), weight.float())
        else:
            from sglang.srt.hardware_backend.npu.dsv4.gemm import can_use_bf16_head

            if self._use_npu_bf16_lm_head and can_use_bf16_head(x, weight):
                from sglang.kernels.ops.gemm.npu_deep_gemm import npu_bf16_gemm

                local_logits = npu_bf16_gemm(x, weight)
            else:
                local_logits = project_through_lm_head(x, self.lm_head)
        if self._opt_markov_w2_tp_shard:
            return local_logits
        return gather_and_crop_vocab(local_logits, self.lm_head)

    def compute_confidence(
        self,
        *,
        anchor_tokens: torch.Tensor,
        draft_tokens: torch.Tensor,
        confidence_features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.confidence_head.predict(
            confidence_features,
            anchor_tokens=anchor_tokens,
            draft_tokens=draft_tokens,
            markov_head=self.markov_head,
        )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> None:
        params_dict = dict(self.named_parameters())
        loaded_params = set()

        # The fused V4.1 WV+O projection reads the checkpoint FP8 wo_a and its
        # ue8m0 scales directly, so keep them instead of dequantizing to BF16.
        fused_wo_a = any(
            getattr(stage.self_attn, "_fuse_v41f", False) for stage in self.stages
        )
        if not fused_wo_a:
            weights = _dequant_fp8_wo_a_streaming(weights)
        n_routed_experts = deepseek_v4_draft_stage_config(self.config).n_routed_experts

        stacked_params_mapping = DEEPSEEK_V4_STACKED_PARAMS_MAPPING
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        expert_params_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=(n_routed_experts + self.num_fused_shared_experts),
        )

        for name, loaded_weight in weights:
            mapped = (
                remap_dspark_weight_name_npu(name)
                if (_is_npu and not is_npu_arch35())
                else self._remap_dspark_weight_name(name)
            )
            if mapped is None:
                continue
            if _is_npu and mapped in ("embed_tokens.weight", "lm_head.weight"):
                if not self.uses_own_vocab_modules:
                    continue
                stage_idx = int(name.split(".", 2)[1])
                vocab_stage = (
                    0 if mapped == "embed_tokens.weight" else self.num_stages - 1
                )
                if stage_idx != vocab_stage:
                    continue
            if mapped.startswith("confidence_head.") and self.confidence_head is None:
                continue
            if self.num_fused_shared_experts > 0 and ".mlp.shared_experts." in mapped:
                mapped = mapped.replace(
                    ".mlp.shared_experts.",
                    f".mlp.experts.{n_routed_experts}.",
                )
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in mapped:
                    continue
                candidate = mapped.replace(weight_name, param_name)
                if candidate not in params_dict:
                    continue
                param = params_dict[candidate]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(candidate)
                break
            else:
                for (
                    param_name,
                    weight_name,
                    expert_id,
                    shard_id,
                ) in expert_params_mapping:
                    if weight_name not in mapped:
                        continue
                    candidate = mapped.replace(weight_name, param_name)
                    if candidate not in params_dict:
                        continue
                    param = params_dict[candidate]
                    weight_loader = param.weight_loader
                    weight_loader(
                        param,
                        loaded_weight,
                        candidate,
                        shard_id=shard_id,
                        expert_id=expert_id,
                    )
                    loaded_params.add(candidate)
                    break
                else:
                    if mapped not in params_dict:
                        logger.warning(
                            "DSpark V4 draft: unexpected weight %r -> %r", name, mapped
                        )
                        continue
                    param = params_dict[mapped]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
                    loaded_params.add(mapped)

        self._assert_confidence_head_loaded(
            params_dict=params_dict, loaded_params=loaded_params
        )
        self.post_load_weights()

    def post_load_weights(self, is_nextn=False, weight_names=None):
        if _is_npu:
            self.setup_npu_main_proj()
        for stage in self.stages:
            if _is_npu:
                stage.self_attn.setup_npu_wq_b()
            stage.refresh_mhc_norm_weight_cache()
            # refresh reconstructs attn_hc, including after a weight reload.
            # Later Draft stages receive their input from the prior MegaMHC.
            if _is_npu and stage.stage_id == 0 and stage.hc_pre_from_prev_sublayer:
                entry_impl = envs.SGLANG_NPU_DSPARK_ENTRY_HC_PRE_IMPL.get()
                stage.attn_hc = stage.attn_hc._replace(decode_pre_impl=entry_impl or None)
            if getattr(stage.self_attn, "_fuse_v41f", False):
                from sglang.srt.models.deepseek_v4 import MQALayer

                # Reuse the target's weight prep and kernel wiring. Both setters
                # leave ``use_*`` False when the geometry/weights do not match,
                # and the forward then keeps the eager path.
                MQALayer.setup_v41f_wv_o_proj(stage.self_attn)
                MQALayer.setup_v41f_qkv_lora(stage.self_attn)
                if not stage.self_attn.use_v41f_wv_o_proj:
                    # The loader kept FP8 wo_a on the promise that the fused
                    # WV+O kernel consumes it; the eager BF16 path cannot.
                    raise RuntimeError(
                        "SGLANG_NPU_DSPARK_FUSED_V41F kept FP8 wo_a but "
                        "v41f_wv_o_proj setup did not enable the fused path"
                    )
        # The boundaries hold the norm and HcSubLayer built from the loaded weights.
        self.__dict__.pop("_draft_mhc_boundaries", None)
        self.__dict__.pop("_packed_mhc_boundaries", None)

    def _assert_confidence_head_loaded(
        self, *, params_dict: dict, loaded_params: set
    ) -> None:
        if self.confidence_head is None:
            return
        confidence_param_names = {
            name for name in params_dict if name.startswith("confidence_head.")
        }
        missing = confidence_param_names - loaded_params
        if missing:
            raise ValueError(
                f"DSpark V4 confidence head is enabled but the checkpoint is missing "
                f"{sorted(missing)}. Provide a checkpoint with trained confidence weights, "
                f"or set SGLANG_DSPARK_USE_ONLINE_ESTIMATOR=1."
            )

    def _remap_dspark_weight_name(self, name: str) -> Optional[str]:
        if name.startswith(("embed.", "embed_tokens.", "head.", "lm_head.")):
            return None
        if "rotary_emb.inv_freq" in name:
            return None

        if not name.startswith("mtp."):
            return None
        parts = name.split(".", 2)
        if len(parts) < 3:
            return None
        stage_id, rest = parts[1], parts[2]

        if rest.startswith("markov_head."):
            rest = rest.replace("markov_head.embed.", "markov_head.markov_w1.", 1)
            rest = rest.replace("markov_head.head.", "markov_head.markov_w2.", 1)
            return f"markov_head.{rest[len('markov_head.') :]}"

        if rest.startswith("confidence_head."):
            if self.confidence_head is None:
                return None
            return f"confidence_head.{rest[len('confidence_head.') :]}"

        mapped_rest = rest
        mapped_rest = mapped_rest.replace("attn.", "self_attn.", 1)
        mapped_rest = mapped_rest.replace("ffn.", "mlp.", 1)
        mapped_rest = mapped_rest.replace("attn_norm.", "input_layernorm.", 1)
        mapped_rest = mapped_rest.replace("ffn_norm.", "post_attention_layernorm.", 1)
        mapped_rest = mapped_rest.replace(".w1.", ".gate_proj.")
        mapped_rest = mapped_rest.replace(".w2.", ".down_proj.")
        mapped_rest = mapped_rest.replace(".w3.", ".up_proj.")
        mapped_rest = mapped_rest.replace(".gate.tid2eid", ".topk.tid2eid")
        if mapped_rest.endswith(".gate.bias_vl"):
            return None
        mapped_rest = mapped_rest.replace(".gate.bias", ".gate.e_score_correction_bias")
        mapped_rest = mapped_rest.replace(".scale", ".weight_scale_inv")
        return f"stages.{stage_id}.{mapped_rest}"


EntryClass = [DeepseekV4ForCausalLMDSpark]
