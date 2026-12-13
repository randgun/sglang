"""Collect the pieces of a CANN operator build and runtime environment."""

import argparse
from importlib import metadata, util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig


def run_command(*args):
    try:
        result = subprocess.run(
            args, capture_output=True, text=True, errors="replace", timeout=15
        )
        if result.returncode:
            return {"exit_code": result.returncode, "error": result.stderr.strip()}
        return result.stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"error": str(error)}


def first_fields(path, fields):
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return {}
    matched = {}
    for line in lines:
        key, sep, value = line.partition("=")
        key = key.strip()
        if sep and key.lower() in fields:
            matched[key] = value.strip()
    return matched


def sdk_info(root):
    versions = {}
    for directory in (root, root / "aarch64-linux"):
        for pattern in ("ascend_*_install.info", "version.info"):
            for path in sorted(directory.glob(pattern)):
                info = first_fields(
                    path, {"version", "package_version", "packageversion"}
                )
                if info:
                    versions[str(path)] = info
    return {
        "root": str(root.resolve()),
        "versions": versions,
        "tools": {
            name: run_command(str(root / "bin" / name), "--version")
            for name in ("bisheng", "ld.lld")
        },
    }


def package_version(distribution):
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def module_location(module):
    try:
        spec = util.find_spec(module)
        if spec is None:
            return None
        return spec.origin or list(spec.submodule_search_locations or ())
    except (ImportError, ValueError, OSError) as error:
        return {"error": str(error)}


def npu_smoke(device):
    import torch
    import torch_npu  # noqa: F401 - registers the NPU backend.

    count = torch.npu.device_count()
    if not 0 <= device < count:
        raise RuntimeError(
            f"NPU {device} is outside the visible device count ({count})"
        )
    with torch.npu.device(device):
        values = torch.arange(4, dtype=torch.int32, device=f"npu:{device}")
        result = (values + 1).cpu().tolist()
        if result != [1, 2, 3, 4]:
            raise RuntimeError(f"Unexpected NPU result: {result}")
    return {
        "visible_count": count,
        "device": device,
        "device_name": torch.npu.get_device_name(device),
        "compiled_with_cxx11_abi": torch.compiled_with_cxx11_abi(),
        "result": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--npu-smoke",
        metavar="DEVICE",
        type=int,
        help="Run a small tensor operation on one idle logical NPU",
    )
    args = parser.parse_args()
    sdk = Path(
        os.environ.get("ASCEND_HOME_PATH")
        or os.environ.get("ASCEND_TOOLKIT_HOME")
        or "/usr/local/Ascend/ascend-toolkit/latest"
    )
    affinity = {}
    status = Path("/proc/self/status")
    if status.is_file():
        for line in status.read_text().splitlines():
            key, _, value = line.partition(":")
            if key in {"Cpus_allowed_list", "Mems_allowed_list"}:
                affinity[key] = value.strip()
    report = {
        "platform": {
            "os": platform.system(),
            "arch": platform.machine(),
            "python": platform.python_version(),
            "python_soabi": sysconfig.get_config_var("SOABI"),
            "libc": platform.libc_ver(),
        },
        "cann": sdk_info(sdk),
        "driver": first_fields(
            "/usr/local/Ascend/driver/version.info",
            {
                "version",
                "package_version",
                "packageversion",
                "innerversion",
                "driver_version",
            },
        ),
        "atb_env_readable": os.access("/usr/local/Ascend/nnal/atb/set_env.sh", os.R_OK),
        "build_tools": {
            tool: run_command(tool, flag) if shutil.which(tool) else None
            for tool, flag in (
                ("g++-13", "-dumpfullversion"),
                ("g++-11", "-dumpfullversion"),
                ("cmake", "--version"),
                ("ninja", "--version"),
            )
        },
        "gcc11_header_dirs": {
            path: Path(path).is_dir()
            for path in ("/usr/include/c++/11", "/usr/include/aarch64-linux-gnu/c++/11")
        },
        "packages": {
            name: package_version(name)
            for name in (
                "torch",
                "torch-npu",
                "sglang",
                "sgl-kernel-npu",
                "cannbot-dsl",
                "tilelang",
                "triton",
                "deep-gemm",
                "deep-ep",
                "tree-sitter",
                "tree-sitter-cpp",
            )
        },
        "module_locations": {
            name: module_location(name)
            for name in (
                "torch_npu",
                "sglang",
                "sgl_kernel_npu",
                "cann_ops_transformer",
                "deep_gemm",
                "deep_ep",
            )
        },
        "visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "device_nodes": sorted(
            str(path) for path in Path("/dev").glob("davinci*") if path.is_char_device()
        ),
        "ummu_tid": Path("/dev/ummu/tid").is_char_device(),
        "affinity": affinity,
    }
    smi = shutil.which("npu-smi")
    report["topology"] = (
        run_command(smi, "info", "-t", "topo", "-i", "0") if smi else None
    )

    failed = False
    if args.npu_smoke is not None:
        try:
            report["npu_smoke"] = npu_smoke(args.npu_smoke)
        except (ImportError, AttributeError, OSError, RuntimeError) as error:
            report["npu_smoke"] = {"error": str(error)}
            failed = True
    json.dump(report, sys.stdout, indent=2)
    print()
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
