"""Shape-gated BF16 wo_a, with a first-use reference check per layer/shape."""

import collections
import torch
import torch_npu


def project(x, w):
    return torch_npu.npu_transpose_batchmatmul(
        x, w, perm_x1=(1, 0, 2), perm_x2=(0, 2, 1), perm_y=(1, 0, 2)
    )


def install(rows=(4096,)):
    from sglang.srt.models import deepseek_v4 as model

    baseline = model._apply_wo_a_bf16_matmul
    checked = set()
    hits = collections.Counter()

    def forward(
        o,
        wo_a,
        is_decode,
        is_target_verify=False,
        fuse_mxfp8_quant=False,
        is_prefill=False,
        fast_path=False,
        fp8_grid=False,
        emit_fp8=False,
    ):
        eligible = (
            is_prefill
            and not is_decode
            and not is_target_verify
            and not (fuse_mxfp8_quant or fp8_grid or emit_fp8)
            and o.device.type == "npu"
            and o.dtype == wo_a.dtype == torch.bfloat16
            and wo_a.is_contiguous()
            and o.is_contiguous()
            and o.shape[0] in rows
            and tuple(o.shape[1:]) == (8, 4096)
            and tuple(wo_a.shape) == (8, 1024, 4096)
        )
        if not eligible:
            return baseline(
                o,
                wo_a,
                is_decode,
                is_target_verify,
                fuse_mxfp8_quant,
                is_prefill,
                fast_path,
                fp8_grid,
                emit_fp8,
            )
        result = project(o, wo_a)
        key = wo_a.data_ptr(), o.shape[0]
        if key not in checked:
            expected = torch.einsum("tgd,grd->tgr", o, wo_a)
            if not torch.equal(expected, result):
                raise RuntimeError(f"BF16 projection disagrees on shape {o.shape}")
            checked.add(key)
        hits[o.shape[0]] += 1
        return result

    model._apply_wo_a_bf16_matmul = forward
    return hits
