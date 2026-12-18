"""Provenance helpers for run/cache manifests: git state and library versions. No oracle or simulator imports."""

from __future__ import annotations

import platform
import subprocess
from pathlib import Path
from typing import Optional

__all__ = ["git_info", "library_versions"]

REPO_ROOT = Path(__file__).resolve().parents[3]


def _git(args, cwd: Path) -> Optional[str]:
    try:
        res = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return res.stdout.strip() if res.returncode == 0 else None


def git_info(repo: Path = REPO_ROOT) -> dict:
    """Commit hash, branch, and whether the working tree has uncommitted changes ("dirty")."""
    commit = _git(["rev-parse", "HEAD"], repo)
    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], repo)
    status = _git(["status", "--porcelain"], repo)
    return {
        "commit": commit,
        "branch": branch,
        "dirty": None if status is None else bool(status),
        "dirty_files": None if status is None else len([ln for ln in status.splitlines() if ln.strip()]),
    }


def library_versions() -> dict:
    import numpy

    import torch

    return {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": str(numpy.__version__),
            "platform": platform.platform()}
