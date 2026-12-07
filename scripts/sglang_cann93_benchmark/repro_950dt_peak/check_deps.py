"""Check the imported packages before launching any model worker."""

from importlib.util import find_spec
from inspect import signature
import os
from pathlib import Path

import torch_npu  # noqa: F401
import deep_gemm
import shmem  # noqa: F401
from sgl_kernel_npu.operators.utils.cann import detect_cann_version


base = Path(os.environ["REPRO_DEPS"]).resolve()
package_roots = {
    "sglang": Path(os.environ["SGLANG_PATH"]).resolve() / "python",
    "deep_gemm": base / "deepgemm",
    "sgl_kernel_npu": base / "qli",
}
for name, root in package_roots.items():
    origin = Path(find_spec(name).origin)
    # The QLI overlay contains a symlink to the stock package initializer.
    if not origin.is_relative_to(root):
        raise SystemExit(f"{name} loaded from {origin}. Expected a path under {root}.")
    print(f"{name}: {origin}")

api = deep_gemm.fp8_fp4_mega_moe
for name in ("shared_input", "shared_routed_post_scale"):
    if name not in signature(api).parameters:
        raise SystemExit(f"DeepGEMM Python wrapper is missing {name}")
    if name not in (deep_gemm._C.fp8_fp4_mega_moe.__doc__ or ""):
        raise SystemExit(f"DeepGEMM native extension is missing {name}")
print(f"CANN: {detect_cann_version()}")
