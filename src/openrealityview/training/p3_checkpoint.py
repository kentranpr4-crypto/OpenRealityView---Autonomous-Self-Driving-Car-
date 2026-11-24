"""P3 checkpoints with deterministic resume (C4) and a hardened loader (F1).

A checkpoint holds: model, optimizer, scheduler, scaler (or None), step / epoch / cursor (the sampler position),
best-so-far metadata (best_value, best_epoch, best_val_loss, best_path), early-stopping counters, the elapsed training
time (elapsed_s), the python / numpy / torch RNG states, the config sha256, the dataset hash, the code-tree hash, the
split-manifest sha256 and the label. Everything is stored as tensors and plain Python types so that it can be loaded
with ``torch.load(..., weights_only=True)``.

Loader contract (F1):
  1. the JSON sidecar ``<file>.sha256.json`` is REQUIRED;
  2. the file bytes are read once and their sha256 must equal the sidecar's value, BEFORE anything is deserialised;
  3. the verified bytes (not the path) are deserialised with ``weights_only=True``.
A missing sidecar or a digest mismatch raises :class:`CheckpointIntegrityError` (a CheckpointMismatch, so the CLI
returns exit 3). ``--force-resume`` cannot bypass the integrity check.

Resume compatibility: :func:`check_resume_compatibility` refuses a checkpoint whose config, dataset or code-tree hash
differs from the current run, unless the caller passes ``force=True``. A forced resume is recorded in RUN_MANIFEST.json.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Sequence, Union

import numpy as np

from .p3_repro import sha256_bytes, write_json_atomic

__all__ = [
    "CKPT_SCHEMA",
    "CheckpointMismatch",
    "CheckpointIntegrityError",
    "capture_rng_state",
    "restore_rng_state",
    "save_checkpoint",
    "load_checkpoint",
    "check_resume_compatibility",
]

CKPT_SCHEMA = "p3_checkpoint/1"


class CheckpointMismatch(RuntimeError):
    """A resume was refused: the checkpoint was made for a different config, dataset or code tree."""

    def __init__(self, mismatches: Sequence[str]):
        self.mismatches = list(mismatches)
        super().__init__("resume refused: " + "; ".join(self.mismatches) + " (use --force-resume to override)")


class CheckpointIntegrityError(CheckpointMismatch):
    """The checkpoint has no sidecar, or its bytes do not match the sidecar sha256. Never overridable."""

    def __init__(self, message: str):
        self.mismatches = [message]
        RuntimeError.__init__(self, "resume refused (checkpoint integrity): " + message)


def capture_rng_state(device_type: str = "cpu") -> Dict[str, Any]:
    """RNG states as plain types and tensors (weights_only-safe). CUDA state only for a CUDA run."""
    import torch

    py_version, py_internal, py_gauss = random.getstate()
    np_name, np_keys, np_pos, np_has_gauss, np_cached = np.random.get_state()
    state: Dict[str, Any] = {
        "python": {"version": int(py_version), "internal": [int(x) for x in py_internal],
                   "gauss": None if py_gauss is None else float(py_gauss)},
        "numpy": {"name": str(np_name), "keys": torch.as_tensor(np_keys.astype(np.int64)),
                  "pos": int(np_pos), "has_gauss": int(np_has_gauss), "cached": float(np_cached)},
        "torch_cpu": torch.get_rng_state(),
    }
    if device_type == "cuda":
        state["torch_cuda_all"] = list(torch.cuda.get_rng_state_all())
    return state


def restore_rng_state(state: Dict[str, Any], device_type: str = "cpu") -> None:
    import torch

    p = state["python"]
    random.setstate((int(p["version"]), tuple(int(x) for x in p["internal"]), p["gauss"]))
    n = state["numpy"]
    np.random.set_state((n["name"], n["keys"].numpy().astype(np.uint32), int(n["pos"]), int(n["has_gauss"]),
                         float(n["cached"])))
    torch.set_rng_state(state["torch_cpu"])
    if device_type == "cuda" and "torch_cuda_all" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda_all"])


def save_checkpoint(path: Union[str, Path], payload: Dict[str, Any]) -> Dict[str, Any]:
    """Atomically write ``payload`` and its sidecar. Returns {"path", "sha256", "bytes", ...}."""
    import torch

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = dict(payload)
    data["schema"] = CKPT_SCHEMA
    buf = io.BytesIO()
    torch.save(data, buf)
    raw = buf.getvalue()
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, p)
    digest = sha256_bytes(raw)
    record = {"path": str(p), "sha256": digest, "bytes": len(raw), "schema": CKPT_SCHEMA,
              "step": int(data.get("step", -1)), "epoch": int(data.get("epoch", -1)),
              "label": data.get("label")}
    write_json_atomic(p.with_name(p.name + ".sha256.json"), record)
    return record


def load_checkpoint(path: Union[str, Path]) -> Dict[str, Any]:
    """Verify the sidecar digest of the exact bytes, then deserialise those bytes with weights_only=True."""
    import torch

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"checkpoint not found: {p}")
    sidecar = p.with_name(p.name + ".sha256.json")
    if not sidecar.is_file():
        raise CheckpointIntegrityError(f"{p.name}: sidecar {sidecar.name} is missing; a checkpoint is loaded only "
                                       "with a verified sha256")
    try:
        expected = json.loads(sidecar.read_text(encoding="utf-8"))["sha256"]
    except (ValueError, KeyError, TypeError) as exc:
        raise CheckpointIntegrityError(f"{sidecar.name} is unreadable ({type(exc).__name__})") from exc
    raw = p.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected:
        raise CheckpointIntegrityError(f"{p.name}: sha256 {actual[:12]} != sidecar {str(expected)[:12]}")
    data = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or data.get("schema") != CKPT_SCHEMA:
        raise ValueError(f"checkpoint schema {data.get('schema') if isinstance(data, dict) else None!r}, "
                         f"expected {CKPT_SCHEMA!r}")
    return data


def check_resume_compatibility(ckpt: Dict[str, Any], *, config_sha256: str, dataset_hash: str,
                               code_tree_sha256: str, force: bool = False) -> List[str]:
    """Return the list of mismatches. Raise :class:`CheckpointMismatch` if there is any and ``force`` is False."""
    mismatches = []
    if ckpt.get("config_sha256") != config_sha256:
        mismatches.append(f"config_sha256 {str(ckpt.get('config_sha256'))[:12]} != {config_sha256[:12]}")
    if ckpt.get("dataset_hash") != dataset_hash:
        mismatches.append(f"dataset_hash {str(ckpt.get('dataset_hash'))[:12]} != {dataset_hash[:12]}")
    if ckpt.get("code_tree_sha256") != code_tree_sha256:
        mismatches.append(f"code_tree_sha256 {str(ckpt.get('code_tree_sha256'))[:12]} != {code_tree_sha256[:12]}")
    if mismatches and not force:
        raise CheckpointMismatch(mismatches)
    return mismatches
