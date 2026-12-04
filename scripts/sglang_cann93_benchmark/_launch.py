"""Launch the bundled prefill benchmark with the selected SGLang runtime."""

from __future__ import annotations

import os
from pathlib import Path
import shlex
import subprocess
import sys


def _offline_command(argv: list[str], python_exe: str | None = None) -> list[str]:
    exe = python_exe or sys.executable
    if argv[:1] == ["steady-prefill"]:
        script = (
            Path(__file__).resolve().parents[2]
            / "python/sglang/benchmark/steady_prefill.py"
        )
        if not script.is_file():
            raise FileNotFoundError(f"Bundled prefill benchmark is missing at {script}")
        return [exe, "-u", str(script), *argv[1:]]
    return [exe, "-u", "-m", "sglang.benchmark.offline_throughput", *argv]


def format_offline_cmd(argv: list[str], python_exe: str | None = None) -> str:
    return " ".join(shlex.quote(x) for x in _offline_command(argv, python_exe))


def run_offline_throughput(
    argv: list[str],
    *,
    timeout_s: float = 7200.0,
) -> None:
    """Run the bundled prefill script using the inherited SGLANG_PATH environment."""
    cmd = _offline_command(argv)
    print(f"[Launch] {format_offline_cmd(argv)}", flush=True)
    proc = subprocess.run(cmd, env=dict(os.environ), timeout=timeout_s, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Benchmark command exited with code {proc.returncode}"
        )
