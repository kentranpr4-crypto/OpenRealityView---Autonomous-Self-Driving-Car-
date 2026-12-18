"""P3-G0 split-manifest API: the only sanctioned way for training / selection / evaluation code to find P3 data.

Label: SYNTHETIC_BENCH. This module reads MANIFESTS ONLY (JSON files and their sha256 sidecars). It imports nothing
from the oracle modules and reads no scene data, so importing it never loads oracle or teacher code.
Standard library only.

Manifest: ``runs/p3g0/splits/P3_SPLIT_MANIFEST.json`` (schema ``p3_split_manifest/1``), pinned by
``runs/p3g0/splits/P3_SPLIT_MANIFEST.sha256`` (format ``<sha256>  <file name>``). The manifest is written once,
before any P3 scene exists, and is never edited; a change is a new file with a reason.

Public API (exact signatures; the training peer codes against these)::

    load_p3_manifest(path: str | Path) -> dict
        Reads the JSON, recomputes its sha256 and compares it with the sidecar ``<stem>.sha256`` in the same
        directory. Raises P3SplitError on a missing sidecar, a hash mismatch, a bad schema or unreadable JSON.
        Returns the parsed manifest with one extra key ``"_manifest_sha256"`` (the verified digest).

    split_names(manifest: dict) -> list[str]
        All split names: the P3 splits ``p3_train``, ``p3_val``, ``p3_holdout`` and the previous groups
        (``previous_groups``, e.g. ``p26_test``, ``p25_tune``, ``fixture``).

    assert_split_allowed(manifest: dict, split_name: str, purpose: str, token: str | None = None) -> None
        Raises P3SplitError unless ``purpose`` is in the split's ``allowed_purposes``. Rules, in order:
          1. unknown split name -> refuse;
          2. ``purpose`` not in KNOWN_PURPOSES -> refuse;
          3. ``purpose`` not in the split's ``allowed_purposes`` -> refuse. ``p3_holdout`` allows only
             ``"final_eval"``; ``p26_test`` (NOT_PRISTINE, P26_TEST_EVALUATED_ONCE) allows no purpose here
             (its single final evaluation is run by ``scripts/benchmark_p25.py --final-test``);
          4. split with ``requires_token`` -> ``token`` must satisfy sha256(token) == the split's
             ``final_eval_token_sha256``. This is a procedural guard against accidental use, not an authentication.

    split_scene_dirs(manifest: dict, split_name: str, purpose: str, token: str | None = None,
                     root: str | Path | None = None) -> list[Path]
        Runs assert_split_allowed, then returns ``root / dataset_dir / "scenes" / scene_id`` for every scene of the
        split, in manifest order. ``root`` defaults to the repository root (the directory with ``runs/``).
        The directories need not exist (the holdout does not exist until its final evaluation).

    check_disjoint(manifest: dict) -> dict
        Seeds and scene ids must be disjoint across every P3 split and every previous group, except the declared
        exceptions: ``shares_seeds_with`` (seed subset relation) and ``paired_with`` (the same scenes generated twice,
        seeds and scene ids may repeat). Returns {group: {"seeds": [...], "scene_ids": [...]}}.
        Raises P3SplitError on any undeclared overlap.

    token_sha256(token: str) -> str
        sha256 of a token string, as stored in the manifest.

Known purposes: ``generate`` (scene generation, train/val only), ``train``, ``val``, ``select``, ``tune``,
``audit`` (data-only diagnostics), ``final_eval`` (holdout, with token).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Union

__all__ = [
    "P3SplitError",
    "MANIFEST_SCHEMA",
    "KNOWN_PURPOSES",
    "load_p3_manifest",
    "split_names",
    "assert_split_allowed",
    "split_scene_dirs",
    "check_disjoint",
    "token_sha256",
]

MANIFEST_SCHEMA = "p3_split_manifest/1"
KNOWN_PURPOSES = frozenset({"generate", "train", "val", "select", "tune", "audit", "final_eval"})
_REPO_ROOT_DEFAULT = Path(__file__).resolve().parents[3]


class P3SplitError(ValueError):
    """Raised for any manifest, sidecar or access-policy violation."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def token_sha256(token: str) -> str:
    """sha256 (hex) of a token string, as stored in ``final_eval_token_sha256``."""
    return _sha256_bytes(str(token).encode("utf-8"))


def load_p3_manifest(path: Union[str, Path]) -> dict:
    """Load a P3 split manifest and verify it against its sha256 sidecar. See the module docstring."""
    p = Path(path)
    if not p.is_file():
        raise P3SplitError(f"manifest missing: {p}")
    sidecar = p.with_suffix(".sha256")
    if not sidecar.is_file():
        raise P3SplitError(f"sidecar missing: {sidecar}")
    pinned_line = sidecar.read_text(encoding="utf-8").split()
    if not pinned_line:
        raise P3SplitError(f"sidecar empty: {sidecar}")
    pinned = pinned_line[0]
    data = p.read_bytes()
    actual = _sha256_bytes(data)
    if pinned != actual:
        raise P3SplitError(f"manifest sha256 mismatch: sidecar {pinned} != file {actual} ({p})")
    try:
        man = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise P3SplitError(f"manifest is not valid JSON: {p}: {exc}") from exc
    if man.get("schema") != MANIFEST_SCHEMA:
        raise P3SplitError(f"manifest schema {man.get('schema')!r}, expected {MANIFEST_SCHEMA!r}")
    if "splits" not in man or "previous_groups" not in man:
        raise P3SplitError("manifest lacks 'splits' or 'previous_groups'")
    man["_manifest_sha256"] = actual
    return man


def _entry(manifest: dict, split_name: str) -> dict:
    if split_name in (manifest.get("splits") or {}):
        return manifest["splits"][split_name]
    if split_name in (manifest.get("previous_groups") or {}):
        return manifest["previous_groups"][split_name]
    raise P3SplitError(f"unknown split {split_name!r}")


def split_names(manifest: dict) -> List[str]:
    """Every split name, P3 splits first, then previous groups (manifest order)."""
    return list((manifest.get("splits") or {}).keys()) + list((manifest.get("previous_groups") or {}).keys())


def assert_split_allowed(manifest: dict, split_name: str, purpose: str, token: Optional[str] = None) -> None:
    """Raise P3SplitError unless ``split_name`` may be used for ``purpose`` (rules in the module docstring)."""
    entry = _entry(manifest, split_name)
    if purpose not in KNOWN_PURPOSES:
        raise P3SplitError(f"unknown purpose {purpose!r}; known: {sorted(KNOWN_PURPOSES)}")
    allowed = list(entry.get("allowed_purposes") or [])
    if purpose not in allowed:
        raise P3SplitError(
            f"split {split_name!r} ({entry.get('label', '?')}) may not be used for purpose {purpose!r}; "
            f"allowed: {allowed}"
        )
    if entry.get("requires_token"):
        stored = entry.get("final_eval_token_sha256")
        if not stored:
            raise P3SplitError(f"split {split_name!r} requires a token but the manifest stores no token hash")
        if token is None or token_sha256(token) != stored:
            raise P3SplitError(f"split {split_name!r} requires the explicit final-evaluation token")


def split_scene_dirs(
    manifest: dict,
    split_name: str,
    purpose: str,
    token: Optional[str] = None,
    root: Optional[Union[str, Path]] = None,
    dataset_dir_map: Optional[Mapping[str, str]] = None,
) -> List[Path]:
    """Scene directories of a split, after the policy check. See the module docstring.

    ``dataset_dir_map`` (optional, P3-G2 release layout) translates the manifest's ``dataset_dir`` string into another
    path relative to ``root``: e.g. ``{"runs/p3g0/scenes/train": "data/train"}``. The manifest itself is never edited
    (it stays byte-identical). A ``dataset_dir`` without a map entry is used unchanged (the default, as before).
    """
    assert_split_allowed(manifest, split_name, purpose, token)
    entry = _entry(manifest, split_name)
    base = Path(root) if root is not None else _REPO_ROOT_DEFAULT
    ddir = entry.get("dataset_dir")
    if not ddir:
        raise P3SplitError(f"split {split_name!r} has no dataset_dir")
    if dataset_dir_map:
        ddir = dataset_dir_map.get(ddir, ddir)
    return [base / ddir / "scenes" / sc["scene_id"] for sc in entry.get("scenes", [])]


def _groups(manifest: dict) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for name in split_names(manifest):
        e = _entry(manifest, name)
        seeds = sorted({int(s) for s in (e.get("seeds") or [])})
        ids = sorted({str(sc["scene_id"]) for sc in (e.get("scenes") or [])})
        out[name] = {
            "seeds": seeds,
            "scene_ids": ids,
            "shares": list(e.get("shares_seeds_with") or []),
            "paired": list(e.get("paired_with") or []),
        }
    return out


def check_disjoint(manifest: dict) -> Dict[str, dict]:
    """Seeds and scene ids must be disjoint across all groups, except declared exceptions:

    * ``shares_seeds_with``: the two groups may share seeds (one must be a subset of the other);
    * ``paired_with``: the two groups are the same scenes generated twice (e.g. two generator copies), so they may
      share seeds AND scene ids.
    """
    groups = _groups(manifest)
    names = list(groups)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ga, gb = groups[a], groups[b]
            paired = b in ga["paired"] or a in gb["paired"]
            if paired:
                continue
            shared_ok = b in ga["shares"] or a in gb["shares"]
            seeds = set(ga["seeds"]) & set(gb["seeds"])
            if seeds and not shared_ok:
                raise P3SplitError(f"seed overlap between {a} and {b}: {sorted(seeds)}")
            ids = set(ga["scene_ids"]) & set(gb["scene_ids"])
            if ids:
                raise P3SplitError(f"scene id overlap between {a} and {b}: {sorted(ids)}")
    for name, g in groups.items():
        for other in g["shares"]:
            if other not in groups:
                raise P3SplitError(f"{name} shares seeds with unknown group {other!r}")
            if not (set(g["seeds"]) <= set(groups[other]["seeds"]) or set(groups[other]["seeds"]) <= set(g["seeds"])):
                raise P3SplitError(f"declared seed share {name}/{other} is not a subset relation")
    return {k: {"seeds": v["seeds"], "scene_ids": v["scene_ids"]} for k, v in groups.items()}
