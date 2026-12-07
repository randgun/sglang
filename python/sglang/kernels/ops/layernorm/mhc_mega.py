"""SGLang DSv4.1 prefill integration of Mega mHC.

Credit: DeepSeek's DeepGEMM project provides the fused Mega mHC kernel.
https://github.com/deepseek-ai/DeepGEMM
"""

import torch

from sglang.srt.utils import is_cuda, is_npu

if is_cuda() or is_npu():
    import deep_gemm


def mhc_mega_boundary(
    x,
    residual,
    pre,
    post,
    comb,
    fn,
    scale,
    base,
    weight,
    rms_eps,
    hc_eps,
    norm_eps,
    sinkhorn_iters,
    y_fp8=None,
    y_gemm_sf=None,
    y_routed_sf=None,
    moe_input=None,
):
    """Update the residual, collapse with carried pre, and compute next stats.

    The collapse uses ``pre`` from the preceding sublayer, not the new pre
    produced from the updated residual. Preserve this DSv4.1 shifted ordering.
    Used by the opt-in SM10x prefill path and by Ascend decode. Before CUDA
    graph capture, warm up on the capture stream to initialize DeepGEMM's
    per-stream barriers.

    ``y_fp8`` also receives the normed rows as MXFP8, with its UE8M0 scales in
    exactly one destination: ``y_gemm_sf`` (column-major, DeepGEMM consumers) or
    ``y_routed_sf`` (row-major, MegaMoE consumers). ``moe_input`` carries both
    the routed and the shared scale destinations of a CUDA MegaMoE buffer.
    """
    rows, hidden = x.shape
    hc = residual.shape[1]
    updated = torch.empty_like(residual)
    normalized = torch.empty_like(x)
    next_pre_2d = torch.empty((rows, hc), device=x.device, dtype=torch.float32)
    next_post_2d = torch.empty((rows, hc), device=x.device, dtype=torch.float32)
    next_pre = next_pre_2d.unsqueeze(-1)
    next_post = next_post_2d.unsqueeze(-1)
    next_comb = torch.empty((rows, hc, hc), device=x.device, dtype=torch.float32)
    y_shared_sf = None
    shared_sf_block_m = 0
    if moe_input is not None:
        assert y_fp8 is None
        assert y_routed_sf is None
        y_fp8, y_routed_sf, y_shared_sf, shared_sf_block_m = moe_input
    deep_gemm.mega_mhc(
        x=x,
        residual=residual,
        shifted_prev_mix=pre.unsqueeze(-1),
        post_mix=post.unsqueeze(-1),
        comb_res_mix=comb,
        fn=fn,
        mix_scales=scale,
        mix_bases=base,
        hc_mult=hc,
        hc_norm_eps=rms_eps,
        hc_pre_eps=hc_eps,
        hc_post_scale=2.0,
        sinkhorn_eps=hc_eps,
        num_sinkhorn_iters=sinkhorn_iters,
        rmsnorm_weight=weight,
        rmsnorm_eps=norm_eps,
        rmsnorm_scale=1.0,
        new_residual=updated,
        new_prev_mix=next_pre,
        new_post_mix=next_post,
        new_comb_res_mix=next_comb,
        y_bf16=normalized,
        y_fp8=y_fp8,
        y_gemm_sf=y_gemm_sf,
        y_routed_sf=y_routed_sf,
        y_shared_sf=y_shared_sf,
        shared_sf_block_m=shared_sf_block_m,
    )
    return updated, normalized, (next_pre_2d, next_post_2d, next_comb)
