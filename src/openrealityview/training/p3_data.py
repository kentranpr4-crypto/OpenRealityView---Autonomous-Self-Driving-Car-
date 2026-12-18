"""P3 training data access: manifest-gated scene lists, a deterministic epoch sampler and the dataset hash.

Policy (docs/P3_TRAINING_PROTOCOL.md sections 2, 7, 9): every split this module opens is checked with
``datasets.p3_splits.assert_split_allowed`` for its purpose first. The trainer uses purpose ``train`` for the training
split and ``val`` for the validation split. ``p3_holdout`` and ``p26_test`` are refused for both purposes, so the
trainer cannot read them.

Determinism (C1): scenes are sorted by scene id, items are ordered (scene, frame index), and the per-epoch order is
``numpy.random.default_rng([seed, epoch]).permutation(n)``. No DataLoader worker is used.

Imports: ``datasets.p3_splits`` (standard library) and ``training.data`` (which imports torch only guardedly through
models.lss_bev). Nothing here starts a process or touches a GPU.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..datasets.p3_splits import assert_split_allowed, split_scene_dirs
from .p3_repro import REPO_ROOT, sha256_file

__all__ = [
    "DEFAULT_MANIFEST",
    "DEFAULT_LOCK",
    "DEFAULT_LOCK_RECORD",
    "SCENES_ROOT",
    "DataPolicyError",
    "open_split",
    "build_items",
    "EpochSampler",
    "read_lock",
    "dataset_hash",
    "DataIntegrityError",
    "TRAIN_SPLIT",
    "VAL_SPLIT",
]

DEFAULT_MANIFEST = REPO_ROOT / "runs" / "p3g0" / "splits" / "P3_SPLIT_MANIFEST.json"
DEFAULT_LOCK_RECORD = REPO_ROOT / "runs" / "p3g0" / "splits" / "P3_DATA_LOCK_RECORD.json"
SCENES_ROOT = REPO_ROOT / "runs" / "p3g0" / "scenes"
DEFAULT_LOCK = SCENES_ROOT / "DATA_LOCK.sha256"

#: The only splits the trainer may open, and the purpose it uses for each.
TRAIN_SPLIT = ("p3_train", "train")
VAL_SPLIT = ("p3_val", "val")


class DataPolicyError(ValueError):
    """Raised when a split is refused, a scene directory is missing, or a lock disagrees with the manifest."""


def open_split(manifest: dict, split: str, purpose: str, *, max_scenes: Optional[int] = None,
               root: Optional[Union[str, Path]] = None,
               dataset_dir_map: Optional[Mapping[str, str]] = None) -> List[Path]:
    """Scene directories of ``split`` for ``purpose``. Policy check first (raises for holdout / p26_test / wrong purpose).

    Scenes are sorted by directory name; ``max_scenes`` keeps the first N (documented, deterministic).
    ``dataset_dir_map`` translates manifest dataset dirs to release-relative dirs (see ``split_scene_dirs``).
    """
    assert_split_allowed(manifest, split, purpose)
    dirs = sorted(split_scene_dirs(manifest, split, purpose, root=root, dataset_dir_map=dataset_dir_map),
                  key=lambda p: p.name)
    if max_scenes is not None:
        dirs = dirs[: int(max_scenes)]
    missing = [str(d) for d in dirs if not (d / "metadata.json").is_file()]
    if missing:
        raise DataPolicyError(f"split {split!r}: scene directories not present: {missing[:3]}")
    if not dirs:
        raise DataPolicyError(f"split {split!r} selected no scenes")
    return dirs


def build_items(n_scenes: int, sample_indices: Sequence[Sequence[int]],
                frames_cap: Optional[int] = None) -> List[Tuple[int, int]]:
    """Items as (scene position, reader index) pairs in fixed order: scene by scene, frame indices ascending.

    ``sample_indices[s]`` are the valid reader indices of scene s (frames t >= T-1). ``frames_cap`` keeps the first
    N of them per scene (smoke runs only; the pilot uses all).
    """
    if len(sample_indices) != n_scenes:
        raise ValueError("one index list per scene is required")
    items: List[Tuple[int, int]] = []
    for s, idx in enumerate(sample_indices):
        keep = list(idx)[: frames_cap] if frames_cap is not None else list(idx)
        items.extend((s, int(i)) for i in keep)
    return items


class EpochSampler:
    """Per-epoch permutation of ``range(n)`` derived from (seed, epoch) only. Stateless: the position of a resumed run
    is (epoch, cursor), and the order of any epoch can be rebuilt from the seed alone."""

    def __init__(self, n: int, seed: int):
        if n <= 0:
            raise ValueError("sampler needs at least one item")
        self.n = int(n)
        self.seed = int(seed)

    def order(self, epoch: int) -> np.ndarray:
        if epoch < 0:
            raise ValueError("epoch must be >= 0")
        return np.random.default_rng([self.seed, int(epoch)]).permutation(self.n)


def read_lock(path: Union[str, Path] = DEFAULT_LOCK) -> Dict[str, str]:
    """Map relative path (relative to the scenes root) -> sha256 from ``DATA_LOCK.sha256`` (``<sha>  <rel>`` lines)."""
    out: Dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2 and not parts[0].startswith("//"):
            out[parts[1].strip()] = parts[0]
    return out


class DataIntegrityError(DataPolicyError):
    """The bytes of a scene file do not match DATA_LOCK.sha256 (or a file is not in the lock). Exit 3 in the CLI."""


def dataset_hash(scene_dirs: Sequence[Path], *, scenes_root: Union[str, Path] = SCENES_ROOT,
                 lock_path: Optional[Union[str, Path]] = DEFAULT_LOCK,
                 lock_record_path: Optional[Union[str, Path]] = DEFAULT_LOCK_RECORD,
                 require_lock: bool = False) -> Dict[str, object]:
    """Hash and verify the scene files a run reads.

    Every regular file under each scene directory is READ, and the sha256 of its actual bytes is computed (F2: the
    lock is not trusted as a substitute for the bytes). The dataset hash is the sha256 of the lines
    ``<actual sha256>  <path relative to the scenes root>`` (sorted per scene) plus the scene order.

    With ``require_lock=True`` (the trainer): the lock must exist and match its record (lock_record_path, if present),
    and every file must have a lock entry with the same digest. Any mismatch or unlocked file raises
    :class:`DataIntegrityError` naming up to five files. With ``require_lock=False`` (diagnostics and unit tests) the
    result reports the mismatches instead of raising.

    Returns: sha256, n_files, n_verified (bytes equal to the lock), n_unlocked, mismatches, scene_ids, lock_sha256,
    verified_against_lock, scheme.
    """
    root = Path(scenes_root)
    lock: Dict[str, str] = {}
    lock_sha = None
    if lock_path is not None and Path(lock_path).is_file():
        lock_sha = sha256_file(lock_path)
        if lock_record_path is not None and Path(lock_record_path).is_file():
            rec = json.loads(Path(lock_record_path).read_text(encoding="utf-8"))
            if rec.get("lock_sha256") and rec["lock_sha256"] != lock_sha:
                raise DataIntegrityError("DATA_LOCK.sha256 does not match its record (P3_DATA_LOCK_RECORD.json)")
        lock = read_lock(lock_path)
    elif require_lock:
        raise DataIntegrityError(f"DATA_LOCK missing ({lock_path}): the run cannot verify its data")
    h = hashlib.sha256()
    n_files = n_verified = n_unlocked = 0
    mismatches: List[str] = []
    scene_ids = []
    for d in scene_dirs:
        scene_ids.append(Path(d).name)
        for f in sorted(p for p in Path(d).rglob("*") if p.is_file()):
            rel = f.relative_to(root).as_posix()
            actual = sha256_file(f)
            expected = lock.get(rel)
            if expected is None:
                n_unlocked += 1
                mismatches.append(f"{rel}: not in DATA_LOCK")
            elif actual != expected:
                mismatches.append(f"{rel}: bytes sha256 {actual[:12]} != lock {expected[:12]}")
            else:
                n_verified += 1
            h.update(f"{actual}  {rel}\n".encode("utf-8"))
            n_files += 1
    h.update(("scenes:" + ",".join(scene_ids)).encode("utf-8"))
    if require_lock and mismatches:
        raise DataIntegrityError(f"{len(mismatches)} file(s) do not match DATA_LOCK: " + "; ".join(mismatches[:5]))
    return {
        "sha256": h.hexdigest(),
        "n_files": n_files,
        "n_verified": n_verified,
        "n_unlocked": n_unlocked,
        "mismatches": mismatches,
        "verified_against_lock": bool(lock) and not mismatches,
        "scene_ids": scene_ids,
        "lock_sha256": lock_sha,
        "scheme": "sha256 of actual file bytes, lines '<sha256>  <path relative to scenes root>' (sorted per scene) "
                  "+ scene order; every file verified against DATA_LOCK.sha256",
    }
