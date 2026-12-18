"""Test helper (not collected by pytest): writes a tiny hand-made P6 dataset and feature cache into a tmp directory.

Used by tests/test_p6_cache_*.py and tests/test_p6_wm_checkpoint.py. Targets are written in the exact on-disk layout
read by ``openrealityview.datasets.p6_oracle_loader`` (p6_step.json + occupancy.npz), so the window dataset is exercised
end to end without MetaDrive.

Occupancy written here is VALID (ch0 in {0 free, 1 static, 2 dynamic}, ch1 in {0, 1}; ``worldmodel.losses`` rejects any
other value). The frame id is stored as 16 bits in ch1 row 0 (outside the drivable band), see
:func:`frame_id_of_occupancy`. Slice-3 fix: the slice-2 helper wrote ``fid % 250`` into ch0, which the probe target check
rejects as soon as a training step reads it (reproduced in runs/p6/s2d/).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from openrealityview.worldmodel.cache_format import CACHE_FORMAT, CACHE_MANIFEST_NAME

N_CAMS = 6


FRAME_ID_BITS = 16


def occupancy_grid(frame_id: int) -> np.ndarray:
    """A valid (2, 240, 160) uint8 BEV target that identifies ``frame_id`` (ids < 2**16)."""
    if not 0 <= int(frame_id) < 2 ** FRAME_ID_BITS:
        raise ValueError(f"frame id {frame_id} does not fit the 16-bit helper encoding")
    grid = np.zeros((2, 240, 160), np.uint8)
    grid[0, 20:40, 10:30] = 1  # a static block (class 1)
    grid[0, 100:140, 60:100] = 2  # a dynamic block (class 2)
    grid[1, 60:180, :] = 1  # drivable band
    bits = (int(frame_id) >> np.arange(FRAME_ID_BITS)) & 1
    grid[1, 0, :FRAME_ID_BITS] = bits.astype(np.uint8)  # frame id, as 0/1 values in row 0 (not drivable)
    return grid


def frame_id_of_occupancy(grid) -> int:
    """Inverse of :func:`occupancy_grid` for a (2, H, W) array (numpy or torch)."""
    arr = np.asarray(grid.numpy() if hasattr(grid, "numpy") else grid)
    bits = arr[1, 0, :FRAME_ID_BITS].astype(np.int64)
    return int(sum(int(b) << i for i, b in enumerate(bits)))


def write_scene(root: Path, scene_id: str, split: str, frame_ids, *, executed, expert, crash_vehicle=None,
                crash_object=None, out_of_road=None, progress=None) -> Path:
    """One scene with per-frame step targets. Arrays are per frame (len == len(frame_ids))."""
    n = len(frame_ids)
    crash_vehicle = np.zeros(n, bool) if crash_vehicle is None else np.asarray(crash_vehicle, bool)
    crash_object = np.zeros(n, bool) if crash_object is None else np.asarray(crash_object, bool)
    out_of_road = np.zeros(n, bool) if out_of_road is None else np.asarray(out_of_road, bool)
    progress = np.zeros(n) if progress is None else np.asarray(progress, float)
    scene_dir = root / "scenes" / scene_id
    (scene_dir / "frames").mkdir(parents=True, exist_ok=True)
    (scene_dir / "metadata.json").write_text(json.dumps({"scene_id": scene_id, "split": split, "seed": 0}),
                                             encoding="utf-8")
    for i, fid in enumerate(frame_ids):
        tdir = scene_dir / "frames" / f"{int(fid):06d}" / "targets"
        tdir.mkdir(parents=True, exist_ok=True)
        rec = {
            "schema_version": "p6-0.1", "frame_id": int(fid), "sim_time_s": 0.2 * int(fid),
            "executed_action": [float(executed[i][0]), float(executed[i][1])],
            "expert_action": [float(expert[i][0]), float(expert[i][1])],
            "noise_sigma": 0.0, "noise_burst": False,
            "crash_vehicle": bool(crash_vehicle[i]), "crash_object": bool(crash_object[i]),
            "out_of_road": bool(out_of_road[i]), "arrive_dest": False, "route_completion": 0.5,
            "progress_m": float(progress[i]),
        }
        (tdir / "p6_step.json").write_text(json.dumps(rec), encoding="utf-8")
        np.savez(tdir / "occupancy.npz", grid=occupancy_grid(int(fid)), extent=np.zeros(5, np.float64))
    return scene_dir


def write_cache(cache_dir: Path, scenes: dict, *, enc_dim: int = 32, dataset_manifest_sha256=None, seed: int = 0,
                encoder_name: str = "stub") -> Path:
    """``scenes``: scene_id -> dict(split=..., frame_ids=[...], feats=(N, 6, 8, D) float16, nav=(N, 11) float32)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    entries = {}
    for sid, sc in scenes.items():
        path = cache_dir / f"{sid}.npz"
        with open(path, "wb") as fh:
            np.savez(fh, feats=np.asarray(sc["feats"], np.float16), nav=np.asarray(sc["nav"], np.float32),
                     frame_ids=np.asarray(sc["frame_ids"], np.int64), split=np.array(sc["split"]))
        entries[sid] = {"split": sc["split"], "file": path.name, "n_frames": int(len(sc["frame_ids"]))}
    manifest = {
        "format": CACHE_FORMAT,
        "encoder": {"name": encoder_name, "kwargs": {"out_dim": enc_dim, "seed": seed, "grid": [2, 4]},
                    "enc_dim": enc_dim, "grid": [2, 4], "weights_id": "synthetic",
                    "weights_sha256": "0" * 64, "local_files_only": True, "frozen": True},
        "enc_dim": enc_dim, "k_grid": [2, 4], "n_tokens": 8, "n_cams": N_CAMS, "dtype": "float16",
        "dataset_manifest_sha256": dataset_manifest_sha256, "scenes": entries,
        "degenerate_features": False, "label": "SYNTHETIC_TEST",
    }
    (cache_dir / CACHE_MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return cache_dir


def random_feats(n: int, enc_dim: int = 32, seed: int = 0) -> np.ndarray:
    g = np.random.default_rng(seed)
    return g.standard_normal((n, N_CAMS, 8, enc_dim)).astype(np.float16)


def random_nav(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed + 1).standard_normal((n, 11)).astype(np.float32)
