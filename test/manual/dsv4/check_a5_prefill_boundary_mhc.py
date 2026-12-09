"""Compare the optional A5/CANN 9.3 boundary kernel against the existing path.

One A5 device, no model weights. A missing optional vendor is a failure here,
not a successful comparison of the fallback against itself.
"""

import argparse
from types import SimpleNamespace

import torch

from sglang.srt.hardware_backend.npu.prefill_mhc_fp32_reuse import try_recipes_premix


@torch.inference_mode()
def check(rows: int):
    import torch_npu  # noqa: F401
    from sgl_kernel_npu.operators.hyper_conn import mhc_pre_dpskv4

    torch.manual_seed(42)
    n, h = 4, 5120
    mix = (2 + n) * n
    d = "npu:0"
    x = torch.randn(rows, n, h, device=d, dtype=torch.bfloat16)
    hc = SimpleNamespace(
        cfg=SimpleNamespace(mult=n, sinkhorn_iters=20, eps=1e-6, rms_eps=1e-20),
        fn=torch.randn(mix, n * h, device=d) / (n * h) ** 0.5,
        scale=torch.tensor([0.4, 0.7, 0.6], device=d),
        base=torch.randn(mix, device=d),
    )
    identity = torch.zeros(rows, n, device=d)
    identity[:, 0] = 1
    for prev in (identity, torch.rand(rows, n, device=d)):
        got = try_recipes_premix(hc, x, prev)
        if got is None:
            raise RuntimeError("A5 CANN 9.3 Recipes npu_hc_pre_v2 did not run")
        ref = mhc_pre_dpskv4(
            x, hc.fn, hc.scale, hc.base, n, 20, hc.cfg.eps, hc.cfg.rms_eps,
            pre_mix=prev, return_pre=True, impl="torch_native",
        )
        for i, (out, expected) in enumerate(zip(got, ref, strict=True)):
            # y is BF16; pre/post/comb are FP32. Check coefficients too:
            # comparing only y would miss using the wrong mix on the next layer.
            torch.testing.assert_close(
                out, expected,
                rtol=8e-3 if i == 0 else 2e-3, atol=1e-2 if i == 0 else 1e-3,
            )
    print(f"PASS: A5 boundary mHC, {rows} rows; identity and carried pre-mix")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=16_384)
    check(parser.parse_args().rows)
