#!/usr/bin/env python3
"""P3-G2 provenance record for the shipped P3 training data (read-only on runs/; writes only runs/p3g2/data/).

Writes ``runs/p3g2/data/PROVENANCE.json`` (label PROCEDURAL_SYNTHETIC_OPENREALITYVIEW). It cross-checks the inputs it
describes before writing: the split manifest sha256 against its sidecar, the DATA_LOCK sha256 against the lock record,
the lock record against the per-split counts, and the frozen generator tree hash (recomputed with the same algorithm
as scripts/p3g0_manifest.py / benchmark_p25.code_tree_sha256). Any mismatch aborts without writing.

No CARLA, nuScenes, Waymo or real-camera data is involved. The holdout is recorded as metadata only.
The output has no timestamp, so re-running on unchanged inputs gives byte-identical JSON.

Usage (repo root):  .venv/bin/python scripts/p3g2_provenance.py
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "runs" / "p3g2" / "data"
OUT = OUT_DIR / "PROVENANCE.json"

PROVENANCE_LABEL = "PROCEDURAL_SYNTHETIC_OPENREALITYVIEW"
SCHEMA = "p3_release_provenance/1"
MANIFEST = REPO / "runs/p3g0/splits/P3_SPLIT_MANIFEST.json"
MANIFEST_SIDECAR = REPO / "runs/p3g0/splits/P3_SPLIT_MANIFEST.sha256"
LOCK = REPO / "runs/p3g0/scenes/DATA_LOCK.sha256"
LOCK_RECORD = REPO / "runs/p3g0/splits/P3_DATA_LOCK_RECORD.json"
SCENES = REPO / "runs/p3g0/scenes"
FREEZE = REPO / "runs/p3g0/frozen/p3_gen/FREEZE.json"
FROZEN_SRC = REPO / "runs/p3g0/frozen/p3_gen/src"
#: release-relative names of the split directories (manifest dataset_dir -> release path)
RELEASE_DIR = {"runs/p3g0/scenes/train": "data/train", "runs/p3g0/scenes/val": "data/val"}
SPLIT_DIR_NAME = {"p3_train": "train", "p3_val": "val"}
SPLITS = ("p3_train", "p3_val")
HOLDOUT = "p3_holdout"


class ProvenanceError(RuntimeError):
    """An input does not match its pin; nothing is written."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_tree_sha256(src: Path) -> str:
    """Same algorithm as scripts/benchmark_p25.py::code_tree_sha256 (the P3-G0 freeze hash)."""
    root = Path(src) / "openrealityview"
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        h.update(str(p.relative_to(src)).encode("utf-8"))
        h.update(sha256_file(p).encode("ascii"))
    return h.hexdigest()


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _lock_entries() -> Dict[str, str]:
    out: Dict[str, str] = {}
    for line in LOCK.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sha, rel = line.split(None, 1)
        out[rel.strip()] = sha
    return out


def build() -> Dict[str, Any]:
    problems: List[str] = []
    # 1. manifest vs sidecar
    man_sha = sha256_file(MANIFEST)
    pinned = MANIFEST_SIDECAR.read_text(encoding="utf-8").split()[0]
    if pinned != man_sha:
        problems.append(f"manifest sha256 {man_sha} != sidecar {pinned}")
    manifest = _load(MANIFEST)
    if manifest.get("schema") != "p3_split_manifest/1":
        problems.append("manifest schema is not p3_split_manifest/1")
    # 2. lock vs record
    lock_sha = sha256_file(LOCK)
    record = _load(LOCK_RECORD)
    if record.get("lock_sha256") != lock_sha:
        problems.append(f"DATA_LOCK sha256 {lock_sha} != lock record {record.get('lock_sha256')}")
    if record.get("manifest_sha256") != man_sha:
        problems.append("lock record manifest_sha256 != manifest sha256")
    # 3. frozen generator tree
    freeze = _load(FREEZE)
    tree = code_tree_sha256(FROZEN_SRC)
    fg = manifest.get("frozen_generator") or {}
    if tree != freeze.get("tree_sha256") or tree != fg.get("tree_sha256") or tree != record.get("generator_tree_sha256"):
        problems.append(f"frozen generator tree {tree} disagrees with freeze/manifest/record pins")
    entries = _lock_entries()
    if len(entries) != record.get("lock_lines"):
        problems.append(f"DATA_LOCK has {len(entries)} lines, record says {record.get('lock_lines')}")
    if problems:
        raise ProvenanceError("; ".join(problems))

    # 4. per-scene and per-split facts (from the lock, sizes from disk; contents are NOT re-hashed here)
    splits_out: Dict[str, Any] = {}
    per_scene: List[Dict[str, Any]] = []
    for split in SPLITS:
        entry = manifest["splits"][split]
        ddir = entry["dataset_dir"]
        dir_name = SPLIT_DIR_NAME[split]
        scene_ids = [str(s["scene_id"]) for s in entry["scenes"]]
        seeds = sorted(int(s) for s in entry["seeds"])
        n_files = 0
        n_bytes = 0
        n_frames = 0
        for sc in entry["scenes"]:
            sid = str(sc["scene_id"])
            prefix = f"{dir_name}/scenes/{sid}/"
            members = sorted(f"{sha}  {rel[len(prefix):]}" for rel, sha in entries.items() if rel.startswith(prefix))
            sbytes = sum((SCENES / rel).stat().st_size for rel in entries if rel.startswith(prefix))
            # rel = "<split>/scenes/<id>/frames/<NNNNNN>/..." -> component 4 is the frame directory
            frames = len({rel.split("/")[4] for rel in entries if rel.startswith(prefix + "frames/")})
            content = hashlib.sha256("\n".join(members).encode("utf-8")).hexdigest()
            n_files += len(members)
            n_bytes += sbytes
            n_frames += frames
            per_scene.append({
                "split": split,
                "scene_id": sid,
                "seed": int(sc["seed"]),
                "road_radius_m": sc.get("road_radius_m"),
                "ego_v0_mps": sc.get("ego_v0_mps"),
                "weather": sc.get("weather"),
                "town": sc.get("town"),
                "frames": frames,
                "files": len(members),
                "bytes": sbytes,
                "content_sha256": content,
            })
        # the lock record counts every file of the split directory, including the split-level manifest.json and
        # SCENE_PARAMS.json; the scene sums above cover only <split>/scenes/<id>/
        split_members = [rel for rel in entries if rel.startswith(dir_name + "/")]
        split_files = len(split_members)
        split_bytes = sum((SCENES / rel).stat().st_size for rel in split_members)
        split_level = sorted(rel[len(dir_name) + 1:] for rel in split_members if "/scenes/" not in rel)
        per_split_rec = (record.get("per_split") or {}).get(split, {})
        if per_split_rec and (per_split_rec.get("files") != split_files or per_split_rec.get("bytes") != split_bytes):
            raise ProvenanceError(f"{split}: lock record counts {per_split_rec} != computed files {split_files}, "
                                  f"bytes {split_bytes}")
        splits_out[split] = {
            "release_dir": RELEASE_DIR[ddir],
            "role": entry.get("role"),
            "scene_ids": scene_ids,
            "seeds": seeds,
            "n_scenes": len(scene_ids),
            "n_frames": n_frames,
            "frames_per_scene": sorted({p["frames"] for p in per_scene if p["split"] == split}),
            "scene_files": n_files,
            "scene_bytes": n_bytes,
            "split_level_files": split_level,
            "n_files_in_split_dir": split_files,
            "bytes_in_split_dir": split_bytes,
            "matches_lock_record": bool(per_split_rec),
        }
    total_files = sum(s["n_files_in_split_dir"] for s in splits_out.values())
    total_bytes = sum(s["bytes_in_split_dir"] for s in splits_out.values())
    total_frames = sum(s["n_frames"] for s in splits_out.values())
    hold = manifest["splits"].get(HOLDOUT, {})
    return {
        "schema": SCHEMA,
        "label": PROVENANCE_LABEL,
        "label_note": ("Release label. The on-disk scene metadata (metadata.json, SCENE_PARAMS.json, manifest.json) "
                       "still carry the P3-G0 label SYNTHETIC_BENCH and is_synthetic_fixture=true (a schema flag for "
                       "'generated by the synthetic simulator', not a claim about real data). Both are documented in "
                       "docs/P3_DATA_PROVENANCE.md."),
        "no_real_or_external_data": True,
        "statements": {
            "external_datasets": "none: no CARLA, nuScenes, Waymo or other external dataset is used or shipped",
            "real_cameras": "none: every image is rendered by the procedural simulator (ray casting)",
            "content_origin": ("procedural world generated by the frozen P3 generator "
                               "(openrealityview.datasets.synthetic, export_part_geometry on)"),
            "holdout": ("p3_holdout is recorded in the manifest as metadata only (seeds, planned scene ids, token "
                        "SHA-256). It is NOT generated, NOT shipped, and its token is NOT in the release."),
            "previous_groups": ("p26_*, p25_* and examples/fixture are NOT part of this release; they are not "
                                "training, validation or holdout data here."),
        },
        "holdout": {"name": HOLDOUT, "generated": False, "shipped": False, "token_shipped": False,
                    "metadata_in_manifest": True, "n_planned_scenes": len(hold.get("scenes", [])),
                    "requires_token": bool(hold.get("requires_token"))},
        "manifest_file": "manifests/P3_SPLIT_MANIFEST.json",
        "manifest_sha256": man_sha,
        "data_lock_file": "manifests/DATA_LOCK.sha256",
        "data_lock_sha256": lock_sha,
        "data_lock_lines": len(entries),
        "data_lock_record_file": "manifests/P3_DATA_LOCK_RECORD.json",
        "data_lock_record_sha256": sha256_file(LOCK_RECORD),
        "generator": {
            "label": "frozen P3 generator (P3-G0)",
            "source_tree": "runs/p3g0/frozen/p3_gen/src/openrealityview",
            "tree_sha256": tree,
            "tree_algorithm": "sha256 over sorted *.py relative paths and per-file sha256 (benchmark_p25.code_tree_sha256)",
            "n_py_files": freeze.get("file_count"),
            "freeze_record_sha256": sha256_file(FREEZE),
            "manifest_seed": manifest.get("manifest_seed"),
            "config_inputs": manifest.get("inputs"),
        },
        "splits": splits_out,
        "totals": {"scenes": sum(s["n_scenes"] for s in splits_out.values()), "frames": total_frames,
                   "files": total_files, "bytes": total_bytes},
        "per_scene": per_scene,
        "generation_commands": manifest.get("generation_commands", []),
    }


def main() -> int:
    try:
        data = build()
    except (ProvenanceError, OSError, ValueError, KeyError) as exc:
        print(f"REFUSED: {exc}. Nothing written.", file=sys.stderr)
        return 2
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, OUT)
    print(f"wrote {OUT.relative_to(REPO)} sha256={sha256_file(OUT)}")
    print(f"scenes={data['totals']['scenes']} frames={data['totals']['frames']} "
          f"files={data['totals']['files']} bytes={data['totals']['bytes']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
