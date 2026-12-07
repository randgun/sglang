"""Weight lifetime and input adaptation for the Ascend DSV4.1 QW prologue."""

import importlib

import torch

from sglang.kernels.ops.attention.dsv4.ascend_indexer_prologue import (
    indexer_prologue_qw,
    pack_qw_weights,
)

_BUFFERS = ("_npu_indexer_qw_weight", "_npu_indexer_qw_scale", "_npu_indexer_qw_head")


def qw_config_supported(config, quant_config) -> bool:
    """Rank-uniform service gate for Flash-shaped MXFP8 QW weight copies."""
    shape = tuple(
        getattr(config, name, None)
        for name in (
            "hidden_size",
            "q_lora_rank",
            "index_n_heads",
            "index_head_dim",
            "qk_rope_head_dim",
        )
    )
    if getattr(config, "model_type", None) != "deepseek_v41" or shape != (
        5120,
        1280,
        32,
        128,
        64,
    ):
        return False
    return bool(getattr(quant_config, "use_mxfp8", False)) or any(
        scheme == "W8A8_MXFP8"
        for scheme in getattr(quant_config, "quant_description", {}).values()
    )


def _weight_views(indexer):
    if (
        indexer.n_heads != 32
        or indexer.index_head_dim != 128
        or indexer.rope_head_dim != 64
    ):
        return None
    weight = indexer.wq_b.weight
    scale = getattr(indexer.wq_b, "weight_scale_inv", None)
    head = indexer.weights_proj.weight
    if (
        weight.dtype != torch.float8_e4m3fn
        or scale is None
        or scale.dtype not in (torch.uint8, getattr(torch, "float8_e8m0fnu", None))
        or head.shape != (32, 5120)
        or head.dtype != torch.bfloat16
    ):
        return None
    scale = scale.view(torch.uint8)
    if weight.shape == (1280, 4096) and scale.shape == (20, 4096, 2):
        # NPUMXFP8LinearMethod's CANN matmul views are K-major.
        weight, scale = weight.T, scale.transpose(0, 1)
    elif weight.shape == (4096, 1280) and scale.shape in (
        (4096, 40),
        (4096, 20, 2),
    ):
        # Official MXFP8 checkpoint / DeepGEMM's canonical output-major layout.
        scale = scale.reshape(4096, 20, 2)
    else:
        return None
    return weight, scale, head


def prepare_indexer_qw(indexer) -> bool:
    """Rebuild static NZ buffers after every weight load, before graph capture.

    Only the vendor's Flash geometry with byte UE8M0 scales is covered. A
    different layout keeps the existing projection; FP32 block scales are not
    silently requantized. Loading an unsupported layout clears an older cache.
    """
    for name in _BUFFERS:
        if name not in indexer._buffers:
            indexer.register_buffer(name, None, persistent=False)
        else:
            setattr(indexer, name, None)
    views = _weight_views(indexer)
    if views is None:
        return False
    for name, value in zip(_BUFFERS, pack_qw_weights(*views)):
        setattr(indexer, name, value)
    return True


def share_q_lora_for_indexer(main_linear, indexer, q_lora):
    """Quantize normalized Q-LoRA once for native main Q and vendor QW.

    The returned pair is a forward-local value, consumed through the main
    linear's ordinary tuple-input API and passed directly to the indexer.
    No cache or handoff survives into another forward or graph recording.
    """
    if (
        getattr(indexer, _BUFFERS[0], None) is None
        or not isinstance(q_lora, torch.Tensor)
        or q_lora.ndim != 2
        or q_lora.shape[1] != 1280
        or q_lora.shape[0] == 0
        or q_lora.dtype != torch.bfloat16
        or getattr(main_linear, "mxfp8_tp_padding", None)
    ):
        return q_lora
    native = importlib.import_module(
        "sglang.srt.hardware_backend.npu.quantization.linear_method_npu"
    ).NPUMXFP8LinearMethod
    # ModelSlim delegates its tuple-input API to the same native kernel.
    method = getattr(main_linear, "quant_method", None)
    scheme = getattr(main_linear, "scheme", None)
    if not isinstance(method, native) and not isinstance(
        getattr(scheme, "kernel", None), native
    ):
        return q_lora
    npu = importlib.import_module("torch_npu")
    return npu.npu_dynamic_mx_quant(q_lora, dst_type=torch.float8_e4m3fn)


def run_indexer_qw(indexer, x, q_lora, cos, sin):
    """Run QW with BF16 Q-LoRA or a shared (MXFP8, UE8M0) input.

    Returns None when this projection is unsupported or not prepared. Callers
    with an already projected index_q_b skip this entry to avoid a second GEMM.
    Returned head weights are fully scaled; the MQA multiplier must be 1.0.
    """
    if getattr(indexer, _BUFFERS[0], None) is None or q_lora is None:
        return None
    quantized = isinstance(q_lora, tuple)
    if quantized and len(q_lora) != 2:
        return None
    qr = q_lora[0] if quantized else q_lora
    if (
        qr.ndim != 2
        or qr.shape[1] != 1280
        or x.shape != (qr.shape[0], 5120)
        or x.dtype != torch.bfloat16
        or (not quantized and qr.dtype != torch.bfloat16)
        or (quantized and qr.dtype not in (torch.float8_e4m3fn, torch.uint8))
    ):
        return None
    if quantized:
        qr, sf = q_lora
        if (
            sf.dtype not in (torch.uint8, getattr(torch, "float8_e8m0fnu", None))
            or sf.numel() != qr.shape[0] * 40
        ):
            return None
    elif qr.shape[0] == 0:
        qr = torch.empty_like(qr, dtype=torch.float8_e4m3fn)
        sf = torch.empty((0, 20, 2), dtype=torch.uint8, device=qr.device)
    else:
        npu = importlib.import_module("torch_npu")
        qr, sf = npu.npu_dynamic_mx_quant(qr, dst_type=torch.float8_e4m3fn)
    rows = qr.shape[0]
    return indexer_prologue_qw(
        x,
        qr,
        indexer._npu_indexer_qw_weight,
        indexer._npu_indexer_qw_head,
        sf.view(torch.uint8).reshape(rows, 20, 2),
        indexer._npu_indexer_qw_scale,
        cos.reshape(rows, 64),
        sin.reshape(rows, 64),
        softmax_scale=indexer.head_weight_scale,
    )
