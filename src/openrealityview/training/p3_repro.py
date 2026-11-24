"""P3 reproducibility helpers: hashes, the code-tree hash, the environment record and the run manifest.

Standard library + numpy only at import time (torch is imported lazily inside :func:`environment_record`, and only
when the caller has already decided that torch may be imported). No CUDA call is made here.

RUN_MANIFEST.json is written at run start (status RUNNING, exit_code null) and rewritten at the end. Every write is
atomic (temporary file + os.replace), so a crash never leaves a half-written manifest.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import numpy as np

__all__ = [
    "MANIFEST_SCHEMA",
    "REPO_ROOT",
    "SRC_ROOT",
    "sha256_bytes",
    "sha256_file",
    "code_tree_sha256",
    "to_jsonable",
    "write_json_atomic",
    "environment_record",
    "cpu_model_name",
    "utc_now",
    "RunManifest",
]

MANIFEST_SCHEMA = "p3_run_manifest/1"
REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = Path(__file__).resolve().parents[2] / "openrealityview"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_tree_sha256(src_root: Union[str, Path] = SRC_ROOT) -> Dict[str, Any]:
    """sha256 over every ``*.py`` file under ``src_root`` (sorted relative paths, __pycache__ excluded).

    Returns {"sha256", "n_files", "root"}. Changing any module under the package changes the hash.
    """
    root = Path(src_root)
    h = hashlib.sha256()
    n = 0
    for p in sorted(root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        rel = p.relative_to(root).as_posix()
        h.update(rel.encode("utf-8") + b"\0")
        h.update(hashlib.sha256(p.read_bytes()).digest())
        n += 1
    return {"sha256": h.hexdigest(), "n_files": n, "root": "src/openrealityview"}


def to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy/torch-free values to JSON-safe Python values. NaN and +-inf become None."""
    if isinstance(obj, Mapping):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json_atomic(path: Union[str, Path], data: Any) -> str:
    """Write JSON (NaN -> null) through a temporary file. Returns the sha256 of the written bytes."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(to_jsonable(data), indent=2, sort_keys=True, allow_nan=False) + "\n"
    raw = payload.encode("utf-8")
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, p)
    return sha256_bytes(raw)


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def cpu_model_name() -> str:
    """CPU model string from /proc/cpuinfo (Linux); falls back to platform.processor()."""
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def environment_record(*, device: str, torch_threads: int, cuda_queried: bool) -> Dict[str, Any]:
    """Environment of this run. ``cuda_queried`` False means torch.cuda was not called at all (CPU runs), and
    ``cuda_available`` is then recorded as False with the reason. Imports torch lazily."""
    import torch

    env: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda_build": getattr(torch.version, "cuda", None),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "cpu_model": cpu_model_name(),
        "cpu_count": os.cpu_count(),
        "torch_threads": int(torch_threads),
        "device": device,
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
    }
    if cuda_queried:
        env["cuda_available"] = bool(torch.cuda.is_available())
        env["cuda_query"] = "torch.cuda.is_available() (device run)"
    else:
        env["cuda_available"] = False
        env["cuda_query"] = "not queried: CUDA_VISIBLE_DEVICES is empty and this is a CPU run"
    return env


class RunManifest:
    """Owns RUN_MANIFEST.json for one run directory. Fields are merged on every :meth:`update`."""

    def __init__(self, path: Union[str, Path]):
        self.path = Path(path)
        self.data: Dict[str, Any] = {"schema": MANIFEST_SCHEMA, "status": "RUNNING", "exit_code": None,
                                     "stop_reason": None, "start_utc": utc_now(), "end_utc": None}

    def update(self, **fields: Any) -> None:
        self.data.update(fields)
        self.flush()

    def finish(self, exit_code: int, stop_reason: Optional[str], status: str) -> None:
        self.data.update({"exit_code": int(exit_code), "stop_reason": stop_reason, "status": status,
                          "end_utc": utc_now()})
        self.flush()

    def flush(self) -> None:
        write_json_atomic(self.path, self.data)
