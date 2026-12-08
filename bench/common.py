"""Shared helpers for the benchmarks: environment capture and table formatting."""

from __future__ import annotations

import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

RESULTS = Path(__file__).resolve().parent.parent / "results"


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def low_power_mode() -> str:
    """'on' / 'off' / 'unknown', read from `pmset -g` at run time (macOS only)."""
    for line in _run(["pmset", "-g"]).splitlines():
        parts = line.split()
        if parts and parts[0] == "lowpowermode":
            return "on" if parts[-1] == "1" else "off"
    return "unknown"


def load_average() -> str:
    """1/5/15-minute load averages: other processes competing for the CPU."""
    return " ".join(f"{x:.2f}" for x in os.getloadavg())


def environment() -> dict[str, str]:
    return {
        "cpu": _run(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "logical_cpus": str(os.cpu_count()),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_threads": str(torch.get_num_threads()),
        "low_power_mode": low_power_mode(),
        "load_average_at_start": load_average(),
        "date": time.strftime("%Y-%m-%d %H:%M"),
    }


def env_markdown(env: dict[str, str]) -> str:
    lines = [f"- {k}: `{v}`" for k, v in env.items()]
    if env["low_power_mode"] == "on":
        lines.append("- **macOS Low Power Mode was ON during this run: absolute times are slower")
        lines[-1] += " than the machine's normal performance; compare columns, not absolutes.**"
    return "\n".join(lines)


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---:" for _ in headers) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def fmt_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(n) < 1024 or unit == "GiB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    raise AssertionError("unreachable")
