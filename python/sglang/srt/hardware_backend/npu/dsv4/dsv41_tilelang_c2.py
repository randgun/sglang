"""Shared projection preparation for the Ascend 950 TileLang C2 paths."""

from importlib.util import find_spec

import torch

from sglang.srt.hardware_backend.npu.utils import is_npu_arch35


def prepare_c2_projection(compressor):
    if compressor is None or not is_npu_arch35() or compressor.use_fused_gate:
        return
    gate, kv = compressor.wgate.weight, compressor.wkv.weight
    if (
        gate.device.type != "npu"
        or gate.shape != kv.shape
        or gate.shape[0] != 512
        or gate.dtype != torch.bfloat16
        or kv.dtype != torch.bfloat16
        or find_spec("tile_kernels") is None
        or find_spec("tilelang") is None
        or find_spec("tilelang.ascend") is None
    ):
        return
    compressor._tilelang_c2_projection_weight = torch.cat(
        (gate.detach(), kv.detach()), dim=0
    ).contiguous()


def project_c2(x, weight):
    projected = torch.mm(
        x.reshape(-1, x.shape[-1]), weight.t(), out_dtype=torch.float32
    )
    return projected.split(512, dim=-1)
