"""Configuration, seed splits and provenance for the closed-loop evaluation. Pure Python (no simulator import).

The seed splits are NOT duplicated here: they are read from the MetaDrive collection config named by
``configs/p6_eval.yaml`` (``sources.metadrive``), the same file the dataset collector uses.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import yaml

__all__ = [
    "REPO_ROOT",
    "DEFAULT_EVAL_CONFIG",
    "PLANNER_OVERRIDE_KINDS",
    "load_yaml",
    "load_eval_config",
    "load_splits",
    "resolve_seeds",
    "env_config_for",
    "canonical_sha256",
    "git_provenance",
    "file_sha256",
    "parse_planner_overrides",
]

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_EVAL_CONFIG = REPO_ROOT / "configs" / "p6_eval.yaml"


def load_yaml(path: Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return data


def _rel(path_str: str, base: Path) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    return (base / p).resolve()


def load_eval_config(path: Path) -> Dict[str, Any]:
    """Load ``configs/p6_eval.yaml`` and attach resolved ``_paths`` (metadrive config, worldmodel config)."""
    path = Path(path)
    cfg = load_yaml(path)
    base = path.resolve().parent.parent  # repo root (configs/ is one level below it)
    src = cfg.get("sources") or {}
    for key in ("metadrive", "worldmodel"):
        if key not in src:
            raise ValueError(f"{path}: sources.{key} is required")
    cfg["_paths"] = {
        "eval_config": str(path.resolve()),
        "metadrive": str(_rel(str(src["metadrive"]), base)),
        "worldmodel": str(_rel(str(src["worldmodel"]), base)),
        "repo_root": str(base),
    }
    return cfg


def load_splits(metadrive_cfg_path: Path) -> Dict[str, Dict[str, Any]]:
    """``{split: {"seeds": (lo, hi) inclusive, "env": {...}}}`` from the MetaDrive collection config."""
    raw = load_yaml(Path(metadrive_cfg_path))
    out: Dict[str, Dict[str, Any]] = {}
    for name, spec in (raw.get("splits") or {}).items():
        lo, hi = int(spec["seeds"][0]), int(spec["seeds"][1])
        if hi < lo:
            raise ValueError(f"split {name}: empty seed range {lo}..{hi}")
        out[name] = {"seeds": (lo, hi), "env": dict(spec.get("env") or {})}
    return out


def resolve_seeds(splits: Mapping[str, Mapping[str, Any]], split: str, n: int,
                  seed_start: Optional[int] = None) -> List[int]:
    """``n`` consecutive map seeds of ``split`` starting at ``seed_start`` (default: the split's first seed).

    Raises ValueError when the list would leave the split's inclusive range.
    """
    if split not in splits:
        raise ValueError(f"split {split!r} not in config (have {sorted(splits)})")
    if n < 1:
        raise ValueError("episodes must be >= 1")
    lo, hi = splits[split]["seeds"]
    start = lo if seed_start is None else int(seed_start)
    seeds = list(range(start, start + int(n)))
    if seeds[0] < lo or seeds[-1] > hi:
        raise ValueError(f"seeds {seeds[0]}..{seeds[-1]} fall outside split {split} range {lo}..{hi}")
    return seeds


def env_config_for(metadrive_cfg: Mapping[str, Any], splits: Mapping[str, Mapping[str, Any]], split: str, *,
                   max_steps: int, render: bool, overrides: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The exact keyword dict handed to ``P6MetaDriveEnv``: ``env:`` section, the split's env override, the eval
    overrides from ``configs/p6_eval.yaml``, then the run's max_steps and render flag."""
    env = copy.deepcopy(dict(metadrive_cfg.get("env") or {}))
    env.update(copy.deepcopy(dict(splits[split].get("env") or {})))
    env.update(copy.deepcopy(dict(overrides or {})))
    env["max_steps"] = int(max_steps)
    env["render"] = bool(render)
    return env


def canonical_sha256(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_provenance(repo_root: Path, timeout_s: float = 10.0) -> Dict[str, Any]:
    """Commit and dirty flag of the repository. ``available: false`` when no git metadata exists (e.g. the bundle)."""
    try:
        head = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=timeout_s, check=False)
        if head.returncode != 0:
            return {"available": False, "commit": None, "dirty": None}
        status = subprocess.run(["git", "-C", str(repo_root), "status", "--porcelain"], capture_output=True,
                                text=True, timeout=timeout_s, check=False)
        dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
        return {"available": True, "commit": head.stdout.strip(), "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"available": False, "commit": None, "dirty": None}


def split_names(splits: Mapping[str, Any], names: Sequence[str]) -> List[str]:
    bad = [n for n in names if n not in splits]
    if bad:
        raise ValueError(f"unknown split(s): {bad}")
    return list(names)


#: Eval-time CEM settings a ``--planner-override KEY=VAL`` may set, with their value type. The key set MUST equal
#: ``worldmodel.checkpoint.PLANNER_EVAL_KEYS`` (pinned by tests/test_p6_eval_cli_options.py). Architecture and training
#: keys are not here, so they cannot be overridden at evaluation time.
PLANNER_OVERRIDE_KINDS: Dict[str, type] = {
    "population": int, "elites": int, "iterations": int, "horizon": int, "seed": int, "top_k": int,
    "init_std": float, "min_std": float, "gamma": float,
    "w_collision": float, "w_offroad": float, "w_progress": float,
    "disable_safety": bool, "absorbing": bool, "w_uncertainty": float, "w_prior": float,
}


def _parse_literal(raw: str) -> Any:
    """``true`` / ``false`` (any case) -> bool; an int literal -> int; a float literal -> float; anything else raises."""
    low = raw.strip().lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return int(raw, 10)
    except ValueError:
        pass
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"value {raw!r} is not a bool, int or float") from exc
    if not math.isfinite(value):
        raise ValueError(f"value {raw!r} is not finite")
    return value


def parse_planner_overrides(items: Sequence[str], *, disable_safety: bool = False) -> Dict[str, Any]:
    """Parse ``KEY=VAL`` items (repeatable CLI flag) into a checked dict. Raises ValueError with the reason.

    ``int`` keys accept an int literal only; ``float`` keys accept an int or a float literal and are stored as float;
    ``bool`` keys accept true/false only. ``disable_safety`` (the H2 ablation, ``--planner-disable-safety``) is the same
    key: it may be given by either flag, but not both with conflicting values.
    """
    out: Dict[str, Any] = {}
    for item in items:
        if "=" not in str(item):
            raise ValueError(f"{item!r} is not KEY=VAL")
        key, _, raw = str(item).partition("=")
        key = key.strip()
        if key not in PLANNER_OVERRIDE_KINDS:
            raise ValueError(f"{key!r} is not allowed at eval time (allowed: {sorted(PLANNER_OVERRIDE_KINDS)})")
        if key in out:
            raise ValueError(f"{key!r} given more than once")
        value = _parse_literal(raw)
        kind = PLANNER_OVERRIDE_KINDS[key]
        if kind is bool:
            if not isinstance(value, bool):
                raise ValueError(f"{key} takes true or false, got {raw!r}")
        elif kind is int:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{key} takes an integer, got {raw!r}")
        else:  # float
            if isinstance(value, bool):
                raise ValueError(f"{key} takes a number, got {raw!r}")
            value = float(value)
        out[key] = value
    if disable_safety:
        if out.get("disable_safety") is False:
            raise ValueError("--planner-disable-safety conflicts with disable_safety=false")
        out["disable_safety"] = True
    return out
