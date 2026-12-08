"""PyTorch wrapper for Ascend 950 fused post-attention inverse-RoPE + MXFP8 quant."""

from __future__ import annotations

from functools import lru_cache
import importlib.util
from typing import Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

_TOKENS_PER_TILE = 16

# Keyed by (id(freqs_cis), device) -> (freqs_cis_ref, bf16_rounded_fp32_table).
_COS_SIN_CONCAT_CACHE: dict[
    tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]
] = {}
_COMPILED_KERNEL_KEYS: set[tuple[int, str]] = set()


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
    """Cache BF16-rounded RoPE coefficients in the kernel's FP32 ``[max_pos, 64]`` layout."""
    key = (id(freqs_cis), freqs_cis.device)
    cached = _COS_SIN_CONCAT_CACHE.get(key)
    if cached is not None and cached[0] is freqs_cis:
        return cached[1]
    table = (
        torch.cat((freqs_cis.real.contiguous(), freqs_cis.imag.contiguous()), dim=-1)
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
    """Check runtime tensor/geometry/32B-alignment eligibility without host-device sync."""
    if not isinstance(o, torch.Tensor) or not has_npu_inv_rope_mxfp8_quant(o.device):
        return False
    if (
        o.dtype != torch.bfloat16
        or o.ndim != 3
        or o.shape[0] <= 0
        or o.shape[0] % _TOKENS_PER_TILE != 0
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
        if (int(o.shape[1]), pos_dtype) not in _COMPILED_KERNEL_KEYS:
            return False
    return True


def prime_inv_rope_mxfp8_quant(
    freqs_cis: torch.Tensor,
    *,
    num_heads: int = 64,
) -> None:
    """Pre-materialize ``cos_sin`` in permanent HBM and pre-JIT kernels on CPU at load time."""
    if (
        freqs_cis is None
        or freqs_cis.device.type != "npu"
        or freqs_cis.ndim != 2
        or freqs_cis.shape[1] != 32
        or not freqs_cis.is_complex()
        or not has_npu_inv_rope_mxfp8_quant(freqs_cis.device)
        or _is_stream_capturing()
    ):
        return
    from . import ops

    get_cos_sin_concat(freqs_cis)
    for pos_dtype_str in ("int64", "int32"):
        comp_key = (int(num_heads), pos_dtype_str)
        if comp_key in _COMPILED_KERNEL_KEYS:
            continue
        ops.inv_rope_mxfp8_quant_tl(
            num_heads=int(num_heads),
            head_dim=512,
            rotary_dim=64,
            positions_dtype=pos_dtype_str,
        )
        _COMPILED_KERNEL_KEYS.add(comp_key)


def fused_inv_rope_mxfp8_quant(
    o: torch.Tensor,
    positions: torch.Tensor,
    freqs_cis: torch.Tensor,
    *,
    n_groups: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fuse inverse RoPE + per-32 MXFP8 quant + MN-major ``int16`` scale transpose.

    Args:
        o: ``[T, H, 512]`` BF16 post-attention output (``T % 16 == 0``).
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
    assert num_tokens % _TOKENS_PER_TILE == 0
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
    _COMPILED_KERNEL_KEYS.add((int(num_heads), positions_dtype))
    kernel(o, pos_1d, cos_sin_cache, out_fp8, sf_bytes)
    return out_fp8.view(num_tokens, n_groups, group_dim), sf_storage.permute(2, 0, 1)
