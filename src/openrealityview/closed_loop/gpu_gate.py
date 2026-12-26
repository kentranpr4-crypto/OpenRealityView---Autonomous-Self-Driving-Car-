"""Scoped GPU approval for the P6 closed-loop eval and the P6 bundle stages.

This module FEEDS the ORV gate; it never replaces it. Every GPU decision still goes through
``openrealityview.training.gate.check_gpu_approval`` (read-only, unchanged), which checks: the CLI flag, the
environment token, the approval file (scope, config sha256, positive ``max_gpu_hours``) and the token match.

The ORV gate accepts ONE scope per file, so the P6 bundle writes one approval file per scope
(``approval/gpu_approval_<scope>.json``), all carrying the same token and the same cap, each bound to the sha256 of the
config that scope uses. Nothing here prints a token value.
"""

from __future__ import annotations

import json
import os
import secrets
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

from ..training.gate import (
    FLAG,
    GateDecision,
    check_gpu_approval,
    sha256_file,
)

__all__ = [
    "SCOPE_EVAL",
    "SCOPE_SETUP",
    "SCOPE_COLLECT",
    "SCOPE_CACHE",
    "SCOPE_TRAIN",
    "KNOWN_SCOPES",
    "FLAG",
    "check_scope",
    "approval_file_for_scope",
    "make_phrase",
    "phrase_matches",
    "build_scope_record",
    "write_new_json_0600",
    "read_token",
    "read_json_object",
]

SCOPE_EVAL = "p6_eval"
SCOPE_SETUP = "p6_setup"
SCOPE_COLLECT = "p6_collect"
SCOPE_CACHE = "p6_cache"
SCOPE_TRAIN = "p6_train"
KNOWN_SCOPES = (SCOPE_SETUP, SCOPE_COLLECT, SCOPE_CACHE, SCOPE_TRAIN, SCOPE_EVAL)


def check_scope(*, scope: str, config_path: Path, flag_present: bool, env: Optional[Mapping[str, str]] = None,
                approval_file: Optional[Path] = None) -> GateDecision:
    """The ORV gate for one scope. ``approval_file=None`` uses ORV_GPU_APPROVAL_FILE or the default file."""
    return check_gpu_approval(scope=scope, config_path=config_path, flag_present=flag_present,
                              env=os.environ if env is None else env,
                              approval_file=approval_file)


def approval_file_for_scope(approval_dir: Path, scope: str) -> Path:
    return Path(approval_dir) / f"gpu_approval_{scope}.json"


def make_phrase(run_plan_sha256: str, cap_hours: float) -> str:
    return f"APPROVE {run_plan_sha256[:12]} GPU {float(cap_hours):g}h"


def phrase_matches(typed: str, expected: str) -> bool:
    return " ".join((typed or "").split()) == expected


def build_scope_record(*, scope: str, config_path: Path, token: str, cap_hours: float, run_plan_sha256: str,
                       approved_by: str) -> Dict[str, Any]:
    return {
        "token": token,
        "scope": scope,
        "config_sha256": sha256_file(config_path),
        "config_path": str(config_path),
        "max_gpu_hours": float(cap_hours),
        "run_plan_sha256": run_plan_sha256,
        "approved_by": approved_by,
        "approved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "created_by": "openrealityview.closed_loop.gpu_gate (release/p6/approve_p6.py)",
        "note": "P6 scope approval. The token is a secret. A new config or plan needs a new approval.",
    }


def new_token() -> str:
    return secrets.token_urlsafe(32)


def write_new_json_0600(path: Path, data: Mapping[str, Any]) -> None:
    """Create a NEW file with mode 0600 (O_EXCL: never overwrites)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(data), indent=2, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.chmod(str(path), 0o600)


def read_json_object(path: Path) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def read_token(path: Path) -> Optional[str]:
    data = read_json_object(path)
    tok = data.get("token") if data else None
    return tok if isinstance(tok, str) and tok else None


def describe_scopes(scopes: Sequence[str]) -> str:
    return ", ".join(scopes)
