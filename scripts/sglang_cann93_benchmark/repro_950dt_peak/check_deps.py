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
    spec = find_spec(name)
    if spec is None or spec.origin is None:
        raise SystemExit(f"Could not import {name}. Check the documented dependencies.")
    origin = Path(spec.origin)
    # The QLI overlay contains a symlink to the stock package initializer.
    if not origin.is_relative_to(root):
        raise SystemExit(f"{name} loaded from {origin}. Expected a path under {root}.")
    print(f"{name}: {origin}")

api = deep_gemm.fp8_fp4_mega_moe
native = deep_gemm._C.fp8_fp4_mega_moe
parameters = signature(api).parameters
for name in ("shared_input", "shared_routed_post_scale"):
    if name not in parameters:
        raise SystemExit(f"DeepGEMM Python wrapper is missing {name}")
    if name not in (native.__doc__ or ""):
        raise SystemExit(f"DeepGEMM native extension is missing {name}")
print(f"CANN: {detect_cann_version()}")
