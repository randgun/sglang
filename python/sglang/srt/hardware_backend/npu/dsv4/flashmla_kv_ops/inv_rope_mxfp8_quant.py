"""PyTorch wrapper for Ascend 950 fused post-attention inverse-RoPE + MXFP8 quant."""

from __future__ import annotations

import importlib.util
from functools import lru_cache
from typing import Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

# Keyed by (id(freqs_cis), device) -> (freqs_cis_ref, fp32_concat_table).
# Materialized once per shared RoPE table, outside graph-private pools.
_COS_SIN_CONCAT_CACHE: dict[
    tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]
] = {}
_WARMED_KERNEL_KEYS: set[tuple[torch.device, int, str]] = set()


@lru_cache(maxsize=1)
def _tilelang_ascend_installed() -> bool:
    return (
        importlib.util.find_spec("tilelang") is not None
        and importlib.util.find_spec("tilelang.ascend") is not None
        and importlib.util.find_spec("tile_kernels") is not None
    )


def has_npu_inv_rope_mxfp8_quant(device: torch.device | str | None = None) -> bool:
    """Return True when Ascend 950 TileLang fused post-attention quant is usable."""
    if not envs.SGLANG_OPT_NPU_FUSED_INV_ROPE_MXFP8.get():
        return False
    if device is not None:
        dev_type = device if isinstance(device, str) else device.type
        if dev_type != "npu":
            return False
    return is_npu_arch35() and _tilelang_ascend_installed()


def _is_stream_capturing() -> bool:
    return bool(
        hasattr(torch, "npu")
        and hasattr(torch.npu, "is_current_stream_capturing")
        and torch.npu.is_current_stream_capturing()
    )


def get_cos_sin_concat(freqs_cis: torch.Tensor) -> torch.Tensor:
    """Cache BF16-rounded RoPE coefficients in the kernel's FP32 table layout."""
    key = (id(freqs_cis), freqs_cis.device)
    cached = _COS_SIN_CONCAT_CACHE.get(key)
    if cached is not None and cached[0] is freqs_cis:
        return cached[1]
    table = (
        torch.cat((freqs_cis.real.contiguous(), freqs_cis.imag.contiguous()), dim=-1)
        # Match Dsv4NpuRoPE's BF16 coefficients before its FP32 multiply/add.
        .to(dtype=torch.bfloat16)
        .to(dtype=torch.float32)
        .contiguous()
    )
    if not _is_stream_capturing():
        _COS_SIN_CONCAT_CACHE[key] = (freqs_cis, table)
    return table


def can_use_inv_rope_mxfp8_quant(
    o: torch.Tensor,
    positions: torch.Tensor,
    freqs_cis: torch.Tensor,
    *,
    n_groups: int = 8,
    qk_nope_dim: int = 448,
) -> bool:
    """Check runtime tensor/geometry eligibility without touching host-device sync."""
    if not isinstance(o, torch.Tensor) or not has_npu_inv_rope_mxfp8_quant(o.device):
        return False
    if (
        o.dtype != torch.bfloat16
        or o.ndim != 3
        or o.shape[0] <= 0
        or o.shape[2] != 512
        or qk_nope_dim != 448
        or n_groups <= 0
        or o.shape[1] <= 0
        or o.shape[1] % n_groups != 0
        or o.stride(2) != 1
        or o.stride(1) % 16 != 0
        or o.stride(0) % 16 != 0
    ):
        return False
    if (
        positions.device != o.device
        or positions.numel() != o.shape[0]
        or positions.dtype not in (torch.int32, torch.int64)
    ):
        return False
    if (
        freqs_cis.device != o.device
        or freqs_cis.ndim != 2
        or freqs_cis.shape[1] != 32
        or not freqs_cis.is_complex()
    ):
        return False
    if _is_stream_capturing():
        key = (id(freqs_cis), freqs_cis.device)
        cached = _COS_SIN_CONCAT_CACHE.get(key)
        if cached is None or cached[0] is not freqs_cis:
            return False
        pos_dtype = "int32" if positions.dtype == torch.int32 else "int64"
        if (o.device, int(o.shape[1]), pos_dtype) not in _WARMED_KERNEL_KEYS:
            return False
    return True


def prime_inv_rope_mxfp8_quant(
    freqs_cis: torch.Tensor,
    *,
    num_heads: int = 64,
    n_groups: int = 8,
) -> None:
    """Pre-materialize ``cos_sin`` and pre-JIT ``int64``/``int32`` kernels at load time.

    Running once on the eager stream during ``post_load_weights`` keeps persistent
    tables out of graph-private pools and avoids first-time TileLang JIT inside
    ``aclrtStreamBeginCapture``.
    """
    if (
        freqs_cis is None
        or freqs_cis.device.type != "npu"
        or freqs_cis.ndim != 2
        or freqs_cis.shape[1] != 32
        or not has_npu_inv_rope_mxfp8_quant(freqs_cis.device)
        or _is_stream_capturing()
    ):
        return
    get_cos_sin_concat(freqs_cis)
    dummy_o = None
    for pos_dtype_str, torch_pos_dtype in (
        ("int64", torch.int64),
        ("int32", torch.int32),
    ):
        warm_key = (freqs_cis.device, int(num_heads), pos_dtype_str)
        if warm_key in _WARMED_KERNEL_KEYS:
            continue
        if dummy_o is None:
            dummy_o = torch.zeros(
                (1, num_heads, 512), dtype=torch.bfloat16, device=freqs_cis.device
            )
        dummy_pos = torch.zeros((1,), dtype=torch_pos_dtype, device=freqs_cis.device)
        fused_inv_rope_mxfp8_quant(dummy_o, dummy_pos, freqs_cis, n_groups=n_groups)


def fused_inv_rope_mxfp8_quant(
    o: torch.Tensor,
    positions: torch.Tensor,
    freqs_cis: torch.Tensor,
    *,
    n_groups: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fuse inverse RoPE + per-32 MXFP8 quant + MN-major ``int16`` scale transpose.

    Args:
        o: ``[T, H, 512]`` BF16 post-attention output (``H % n_groups == 0``).
        positions: ``[T]`` ``int64`` or ``int32`` token positions.
        freqs_cis: ``[max_pos, 32]`` complex RoPE frequencies.
        n_groups: Number of WV groups (``8`` for DeepSeek-V4.1).

    Returns:
        ``(x_fp8, x_sf)`` matching ``_project_wv_o_einsum`` / ``_project_wv_o_fused``:
        * ``x_fp8``: ``[T, n_groups, (H // n_groups) * 512]`` contiguous ``float8_e4m3fn``;
        * ``x_sf``: ``[T, n_groups, (H // n_groups) * 8]`` ``int16`` with MN-major
          strides ``(1, (H // n_groups) * 8 * T, T)``.
    """
    from . import ops

    num_tokens, num_heads, head_dim = o.shape
    pos_1d = positions.reshape(-1)
    if not pos_1d.is_contiguous():
        pos_1d = pos_1d.contiguous()
    positions_dtype = "int32" if pos_1d.dtype == torch.int32 else "int64"
    cos_sin_cache = get_cos_sin_concat(freqs_cis)

    group_dim = (num_heads // n_groups) * head_dim
    sf_per_group = group_dim // 64
    total_sf_rows = n_groups * sf_per_group

    out_fp8 = torch.empty(
        (num_tokens, num_heads, head_dim), dtype=torch.float8_e4m3fn, device=o.device
    )
    sf_storage = torch.empty(
        (n_groups, sf_per_group, num_tokens), dtype=torch.int16, device=o.device
    )
    sf_bytes = sf_storage.view(total_sf_rows, num_tokens).view(torch.uint8)

    kernel = ops.inv_rope_mxfp8_quant_tl(
        num_heads=num_heads,
        head_dim=head_dim,
        rotary_dim=64,
        positions_dtype=positions_dtype,
    )
    kernel(o, pos_1d, cos_sin_cache, out_fp8, sf_bytes)
    if not _is_stream_capturing():
        _WARMED_KERNEL_KEYS.add((o.device, int(num_heads), positions_dtype))
    return out_fp8.view(num_tokens, n_groups, group_dim), sf_storage.permute(2, 0, 1)
