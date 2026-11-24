#!/usr/bin/env python3
"""Read-only environment audit. Prints JSON. Installs nothing and starts nothing.

Reports: Python and platform, selected package versions (via importlib.metadata), RAM from /proc/meminfo,
GPU via `nvidia-smi` if present, node/npm if present, whether the `carla` module is importable
(find_spec only; the module is NOT imported), and whether a CARLA process is running (pgrep).

Usage: .venv/bin/python scripts/diagnose.py
"""

from __future__ import annotations

import importlib.metadata as md
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

PACKAGES = [
    "openrealityview", "numpy", "opencv-python-headless", "opencv-python", "pydantic", "pyyaml",
    "pillow", "pytest", "torch", "fastapi", "uvicorn",
]


def _run(cmd, timeout=5.0):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return {"returncode": out.returncode, "stdout": out.stdout.strip(), "stderr": out.stderr.strip()[:500]}
    except FileNotFoundError:
        return None
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {"error": str(exc)}


def packages() -> dict:
    res = {}
    for name in PACKAGES:
        try:
            res[name] = md.version(name)
        except md.PackageNotFoundError:
            res[name] = None
    return res


def memory() -> dict:
    info = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            if key in ("MemTotal", "MemAvailable"):
                info[key] = int(rest.strip().split()[0]) // 1024  # MiB
    except OSError:
        pass
    return info


def gpu() -> dict:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return {"nvidia_smi": None, "note": "nvidia-smi not found; no GPU info"}
    r = _run([exe, "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv,noheader"])
    return {"nvidia_smi": exe, "query": r}


def node() -> dict:
    out = {}
    for tool in ("node", "npm"):
        exe = shutil.which(tool)
        if exe is None:
            out[tool] = None
        else:
            r = _run([exe, "--version"])
            out[tool] = r.get("stdout") if r else None
    return out


def carla() -> dict:
    spec = importlib.util.find_spec("carla")
    procs = _run(["pgrep", "-af", "CarlaUE4|CarlaUnreal"])
    running = []
    if procs and procs.get("returncode") == 0:
        running = [ln for ln in procs["stdout"].splitlines() if "pgrep" not in ln]
    return {
        "carla_module_importable_spec": spec is not None,
        "carla_module_location": (spec.origin if spec else None),
        "carla_server_processes": running,
        "note": "module is only located, never imported; no CARLA server is started by this script",
    }


def main() -> int:
    report = {
        "python": {"executable": sys.executable, "version": platform.python_version()},
        "platform": {"system": platform.system(), "release": platform.release(), "machine": platform.machine()},
        "cpu_count": os.cpu_count(),
        "memory_mib": memory(),
        "packages": packages(),
        "gpu": gpu(),
        "node": node(),
        "carla": carla(),
        "repo": str(Path(__file__).resolve().parents[1]),
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
