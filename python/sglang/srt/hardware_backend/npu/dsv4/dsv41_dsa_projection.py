"""Split Q and SWA projections for the 950DT DSA decode path."""

from functools import lru_cache
from typing import NamedTuple

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.dsv4.aux_stream import get_dsv41_aux_stream
from sglang.srt.hardware_backend.npu.dsv4.decode_diagnostics import (
    decode_fast_path_enabled,
)


class PreparedIndexQ(NamedTuple):
    """FP4 query bytes, paired E8M0 scales and BF16 head weights."""

    packed: torch.Tensor
    scales: torch.Tensor
    weights: torch.Tensor

    def first_rows(self, rows: int) -> "PreparedIndexQ":
        return PreparedIndexQ(
            self.packed[:rows], self.scales[:rows], self.weights[:rows]
        )


def initialize_dsa_projection_stream(layer) -> None:
    """Resolve the KV stream while loading weights, outside graph capture."""
    layer._dsa_kv_stream = (
        get_dsv41_aux_stream("npu_dsv41_kv")
        if decode_fast_path_enabled(envs.SGLANG_NPU_DSV41_DSA_KV_SIDE_STREAM)
        else None
    )


@lru_cache(maxsize=None)
def _transform(heads, width, rotary_dim, eps, store, block_size, positions_dtype):
    from .flashmla_kv_ops.asc.fused_transform import (
        fused_norm_rope_cast_store_kvcache_tl,
    )
    from .flashmla_kv_ops.cache_common import V41_FORMAT

    return fused_norm_rope_cast_store_kvcache_tl(
        heads,
        width,
        do_norm=store,
        norm_eps=eps,
        do_rope=True,
        rotary_dim=rotary_dim,
        rope_offset=width - rotary_dim,
        positions_dtype=positions_dtype,
        is_neox=False,
        conjugate=False,
        cast_fmt="e4m3" if store else "e2m1",
        num_per_channels=32,
        round_sf=True,
        sf_format="ue8m0",
        return_bf16=False,
        bf16_stage="transform",
        return_quant=not store,
        cache_layout=V41_FORMAT if store else None,
        block_size=block_size,
    )


def split_dsa_projection(layer, x, x_mx, positions, slots, cache):
    import deep_gemm
    from tile_kernels.quant import norm_forward_and_per_token_cast

    indexer = layer.indexer
    rows, heads, width = x.size(0), indexer.n_heads, indexer.index_head_dim
    weights = x.new_empty((rows, heads))
    deep_gemm.bf16_gemm_nt(x, layer._dsa_head_weight, weights)
    qkv = x.new_empty((rows, layer.q_lora_rank + layer.head_dim))
    deep_gemm.fp8_gemm_nt(x_mx, layer._v41f_qkv_w, qkv, recipe=(1, 1, 32))
    qa, kv = qkv.split((layer.q_lora_rank, layer.head_dim), dim=-1)
    table = layer._v41f_cos_sin
    rotary_dim = table.shape[1]
    pos_type = "int32" if positions.dtype == torch.int32 else "int64"

    # SWA consumes only the KV slice. Q normalization and Wq-b read the other
    # slice on the capture stream. Join before attention can read the KV slot.
    current = torch.npu.current_stream()
    overlap = layer._dsa_kv_stream is not None
    side = layer._dsa_kv_stream if overlap else current
    if overlap:
        side.wait_stream(current)
    with torch.npu.stream(side):
        store = _transform(
            1,
            layer.head_dim,
            rotary_dim,
            layer.kv_norm.variance_epsilon,
            True,
            cache.shape[1],
            pos_type,
        )
        store(
            x=kv,
            weight=layer.kv_norm.weight,
            positions=positions,
            cossin=table,
            sin=None,
            out_bf16=None,
            out_quant=None,
            out_sf=None,
            kv_cache=cache[:, :, 0, :],
            slot_mapping=slots,
        )

    # The deployed fused QKV operator uses a factor of two before its MXFP8
    # cast. Keep that convention when feeding its prepacked Wq-b weights.
    activation, _, _, _ = norm_forward_and_per_token_cast(
        qa,
        layer.q_norm.weight,
        layer.q_norm.variance_epsilon,
        out_scale=2.0,
        with_out_bf16=False,
        with_rstd=False,
        fmt="e4m3",
        num_per_channels=32,
        round_sf=True,
        use_packed_ue8m0=True,
        use_tma_aligned_col_major_sf=True,
    )
    q_width = layer.n_local_heads * layer.head_dim
    qb = x.new_empty((rows, q_width + heads * width))
    deep_gemm.fp8_gemm_nt(activation, layer._v41f_qb_w, qb, recipe=(1, 1, 32))
    # Join before the vector-heavy Index Q packing. This keeps the measured
    # schedule in which the SWA store overlaps the Q projection GEMM.
    if overlap:
        current.wait_stream(side)

    attn_q, index_q = qb.split((q_width, heads * width), dim=-1)
    packed = x.new_empty((rows, heads, width // 2), dtype=torch.uint8)
    scales = x.new_empty((rows, heads, width // 32), dtype=torch.uint8)
    pack = _transform(heads, width, indexer.rope_head_dim, 0.0, False, 1, pos_type)
    pack(
        x=index_q.view(rows, heads, width),
        weight=None,
        positions=positions,
        cossin=table,
        sin=None,
        out_bf16=None,
        out_quant=packed.view(torch.int8),
        out_sf=scales,
        kv_cache=None,
        slot_mapping=None,
    )
    q = attn_q.contiguous().view(rows, layer.n_local_heads, layer.head_dim)
    return q, PreparedIndexQ(packed, scales.view(rows, heads, 2, 2), weights)
