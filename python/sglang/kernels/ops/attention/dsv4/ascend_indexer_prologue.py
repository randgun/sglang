"""Ascend 950 DSV4.1 QW prologue from cannbot-arena-net-ops 0.3.0.

The ``_vllm`` entry preserves staged BF16 projection/RoPE rounding and native
MXFP4 boundaries. The ordinary vendor QW entry has different numerics.
"""

import importlib
from functools import cache
from importlib.metadata import PackageNotFoundError, version

import torch


@cache
def load_qw_vendor():
    """Resolve the versioned native operator before graph capture."""
    try:
        installed = version("cannbot-arena-net-ops")
        if installed != "0.3.0":
            raise RuntimeError(
                "DSV4.1 fused QW requires cannbot-arena-net-ops==0.3.0; "
                f"found {installed}"
            )
        module = importlib.import_module("ops.indexer_prologue_qw_vllm")
    except (PackageNotFoundError, ImportError) as exc:
        raise RuntimeError(
            "DSV4.1 fused QW requires cannbotdsl==0.8.2 and "
            "cannbot-arena-net-ops==0.3.0 from "
            "https://repo.huaweicloud.com/ascend/repos/pypi/nightly; "
            "ops.indexer_prologue_qw_vllm must be importable."
        ) from exc
    if not callable(getattr(module, "indexer_prologue_qw", None)):
        raise RuntimeError("The vendor package has no staged-BF16 QW entry")
    return module


def pack_qw_weights(weight, scale, head_weight):
    """Convert canonical output-major weights once, during model post-load.

    The caller supplies FP8 [4096,1280], UE8M0 [4096,20,2] and BF16 [32,5120].
    Existing linear parameters are preserved for their other dispatch paths.
    """
    load_qw_vendor()
    npu = importlib.import_module("torch_npu")
    return (
        npu.npu_format_cast(weight.detach(), 29),
        scale.detach().contiguous(),
        npu.npu_format_cast(head_weight.detach(), 29),
    )


def indexer_prologue_qw(
    x, qr, weight, head_weight, qr_scale, weight_scale, cos, sin, *, softmax_scale
):
    """MXFP8 Q projection + BF16 RoPE + MXFP4 and scaled head-weight GEMM.

    Fixed geometry: x [T,5120] BF16, qr [T,1280] FP8 E4M3, output-major NZ
    weights [4096,1280]/[32,5120], paired byte scales [T,20,2]/[4096,20,2],
    and FP32 interleaved cos/sin [T,64]. Ascend 950 only. Returns packed Q
    uint8 [T,32,64], E8M0 uint8 [T,32,2,2], and FP32 [T,32] weights already
    multiplied by softmax_scale. Do not multiply those weights a second time.
    """
    rows = qr.shape[0]
    if (
        x.shape != (rows, 5120)
        or x.dtype != torch.bfloat16
        or qr.shape != (rows, 1280)
        or qr.dtype not in (torch.float8_e4m3fn, torch.uint8)
        or weight.shape != (4096, 1280)
        or head_weight.shape != (32, 5120)
        or head_weight.dtype != torch.bfloat16
        or qr_scale.shape != (rows, 20, 2)
        or weight_scale.shape != (4096, 20, 2)
        or qr_scale.dtype != torch.uint8
        or weight_scale.dtype != torch.uint8
        or cos.shape != (rows, 64)
        or sin.shape != (rows, 64)
        or cos.dtype != torch.float32
        or sin.dtype != torch.float32
    ):
        raise ValueError("invalid DSV4.1 fused QW shape, dtype or scale layout")
    if rows == 0:
        return (
            torch.empty((0, 32, 64), device=x.device, dtype=torch.uint8),
            torch.empty((0, 32, 2, 2), device=x.device, dtype=torch.uint8),
            torch.empty((0, 32), device=x.device, dtype=torch.float32),
        )
    return load_qw_vendor().indexer_prologue_qw(
        x,
        qr,
        weight,
        head_weight,
        qr_scale,
        weight_scale,
        sin,
        cos,
        softmax_scale=softmax_scale,
    )
