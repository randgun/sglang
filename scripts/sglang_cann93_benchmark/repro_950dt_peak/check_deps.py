"""Check the imported packages and required DeepGEMM ABI before launching workers."""

from importlib.util import find_spec
from inspect import signature
import os
from pathlib import Path
import sys

import torch_npu  # noqa: F401
import deep_gemm
import shmem  # noqa: F401
from sgl_kernel_npu.operators.utils.cann import detect_cann_version


strict = os.environ.get("REPRO_STRICT") == "1"
sglang_root = Path(os.environ["SGLANG_PATH"]).resolve() / "python"
deps_env = os.environ.get("REPRO_DEPS")
deps_base = Path(deps_env).resolve() if deps_env else None

expected_roots: dict[str, tuple[Path | None, bool]] = {
    "sglang": (sglang_root, True),
    "deep_gemm": (
        deps_base / "deepgemm" if deps_base and (deps_base / "deepgemm").is_dir() else None,
        strict,
    ),
    "sgl_kernel_npu": (
        deps_base / "qli" if deps_base and (deps_base / "qli").is_dir() else None,
        strict,
    ),
}

for name, (root, required) in expected_roots.items():
    spec = find_spec(name)
    if spec is None or spec.origin is None:
        raise SystemExit(f"Could not import {name}. Check the documented dependencies.")
    origin = Path(spec.origin)
    if root is not None and not origin.is_relative_to(root):
        msg = f"{name} loaded from {origin}. Expected a path under {root}."
        if required:
            raise SystemExit(msg)
        print(f"WARNING: {msg}", file=sys.stderr)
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
