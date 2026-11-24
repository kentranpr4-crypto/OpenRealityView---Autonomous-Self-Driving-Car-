"""P26 label and split audit over the on-disk scenes (CPU, read-only). Writes runs/p26/ml/audit_labels.json.

    CUDA_VISIBLE_DEVICES= .venv/bin/python -m openrealityview.training.p26_audit

Reads: inference side through datasets.replay (RGB, calibration, ego pose) for motion statistics; label side through
datasets.oracle_loader (occupancy, depth, actors). Nothing is written under the scene directories.
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[3]
SCENE_SETS = {
    "fixture": REPO / "examples" / "fixture" / "scenes",
    "tune": REPO / "runs" / "p25" / "scenes" / "tune" / "scenes",
    "eval": REPO / "runs" / "p25" / "scenes" / "eval" / "scenes",
}
OUT = REPO / "runs" / "p26" / "ml" / "audit_labels.json"
DEPTH_BIN_MAX_M = 60.0   # configs/train_bev.yaml model.depth.max_m


def _scene_inventory(scene_dir: Path) -> dict:
    from ..datasets.replay import ReplayInferenceLoader

    rd = ReplayInferenceLoader(scene_dir)
    m = rd.metadata
    return {
        "scene_id": m.scene_id, "split": m.split, "seed": int(m.seed), "town": m.town, "weather": m.weather,
        "is_synthetic_fixture": bool(m.is_synthetic_fixture), "generator": m.generator,
        "n_frames": len(rd), "frame_ids": rd.frame_ids, "cameras": list(rd.camera_names),
        "image_hw": [int(rd.rig.cameras[rd.camera_names[0]].intrinsics.height),
                     int(rd.rig.cameras[rd.camera_names[0]].intrinsics.width)],
        "rejected_frames": {str(k): v for k, v in rd.rejected.items()},
        "dropped_oracle_keys_in_timestamp": {str(k): v for k, v in rd.dropped_oracle_keys.items()},
    }


def _motion(scene_dir: Path) -> dict:
    from ..datasets.replay import ReplayInferenceLoader

    rd = ReplayInferenceLoader(scene_dir)
    times, pos, speed = [], [], []
    for fid in rd.frame_ids:
        ts = rd._timestamps[fid]
        times.append(ts.sim_time_s)
        T = ts.ego.T_world_ego.matrix()
        pos.append(T[:2, 3].copy())
        speed.append(float(np.linalg.norm(ts.ego.velocity_ego_mps)))
    pos = np.asarray(pos)
    step = np.linalg.norm(np.diff(pos, axis=0), axis=1) if len(pos) > 1 else np.zeros(0)
    dt = np.diff(np.asarray(times)) if len(times) > 1 else np.zeros(0)
    return {
        "sim_dt_s_median": float(np.median(dt)) if dt.size else None,
        "ego_step_m_median": float(np.median(step)) if step.size else None,
        "ego_speed_mps_median": float(np.median(speed)) if speed else None,
    }


def _labels(scene_dir: Path, cfg: dict, frame_ids: list) -> dict:
    from ..datasets.oracle_loader import OracleTargetLoader
    from ..training.data import BevSceneSource

    src = BevSceneSource(scene_dir, cfg, observable_mode="ground_fov")
    src_lift = BevSceneSource(scene_dir, cfg, observable_mode="lift_reachable")
    ol = OracleTargetLoader(scene_dir)
    centres = src.spec.centers()
    ego_box = (centres[..., 0] >= -0.9) & (centres[..., 0] <= 3.7) & (np.abs(centres[..., 1]) <= 0.95)
    obs_mask = src._observable()          # calibration-only ground-FOV mask (loader default)
    lift_mask = src_lift._observable()    # DIAGNOSTIC: lift-reachable (aliased)
    n_cells = obs_mask.size
    agg = defaultdict(list)
    cls_counts = Counter()
    depth_total = depth_nan = depth_gt_bin = depth_finite = 0
    depth_max = 0.0
    veh_bottom = []
    dyn_in_ego_box = 0
    for fid in frame_ids:
        tg = ol.load(fid)
        occ = tg.occupancy
        cls = occ[0].astype(np.int64)
        drv = occ[1].astype(bool)
        dyn = cls == 2
        sta = cls == 1
        free = cls == 0
        cnt = np.bincount(cls.ravel(), minlength=3)
        cls_counts.update({"free": int(cnt[0]), "static": int(cnt[1]), "dynamic": int(cnt[2])})
        agg["drivable_frac"].append(float(drv.mean()))
        agg["dynamic_frac"].append(float(dyn.mean()))
        agg["static_frac"].append(float(sta.mean()))
        agg["free_frac"].append(float(free.mean()))
        agg["observable_frac_ground_fov"].append(float(obs_mask.mean()))
        agg["observable_frac_lift_reachable"].append(float(lift_mask.mean()))
        o = obs_mask
        agg["drivable_frac_within_observable"].append(float(drv[o].mean()) if o.any() else float("nan"))
        agg["drivable_frac_unobservable"].append(float(drv[~o].mean()) if (~o).any() else float("nan"))
        agg["dynamic_frac_within_observable"].append(float(dyn[o].mean()) if o.any() else float("nan"))
        agg["dynamic_cells_unobservable"].append(int(np.count_nonzero(dyn & ~o)))
        agg["drivable_frac_unobservable_lift"].append(float(drv[~lift_mask].mean()) if (~lift_mask).any() else float("nan"))
        # ego body region (rear axle frame, x in [-0.9, 3.7], |y| <= 0.95): cameras do not see the ego body
        dyn_in_ego_box += int(np.count_nonzero(dyn & ego_box))
        for cam, d in tg.depth.items():
            depth_total += d.size
            nan = np.isnan(d)
            depth_nan += int(nan.sum())
            fin = d[~nan]
            depth_finite += fin.size
            depth_gt_bin += int((fin > DEPTH_BIN_MAX_M).sum())
            if fin.size:
                depth_max = max(depth_max, float(fin.max()))
        for a in tg.actors:
            if a.class_name == "vehicle":
                z = float(a.T_world_actor.matrix()[2, 3])
                veh_bottom.append(z - float(a.extent_m[2]) / 2.0)
    arr = {k: np.asarray(v, dtype=float) for k, v in agg.items()}
    return {
        "n_frames_labelled": len(frame_ids),
        "bev_cells": int(n_cells),
        "class_fraction_all_cells_pooled": {k: v / max(1, sum(cls_counts.values())) for k, v in cls_counts.items()},
        "per_frame_median": {k: (float(np.nanmedian(v)) if v.size else None) for k, v in arr.items()},
        "per_frame_min": {k: (float(np.nanmin(v)) if v.size else None) for k, v in arr.items()},
        "per_frame_max": {k: (float(np.nanmax(v)) if v.size else None) for k, v in arr.items()},
        "dynamic_cells_inside_ego_box_total": dyn_in_ego_box,
        "depth": {
            "pixels_total": int(depth_total),
            "nan_fraction": depth_nan / max(1, depth_total),
            "finite_gt_60m_fraction_of_finite": depth_gt_bin / max(1, depth_finite),
            "max_finite_m": depth_max,
        },
        "vehicle_box_bottom_height_m": {
            "n": len(veh_bottom),
            "min": float(np.min(veh_bottom)) if veh_bottom else None,
            "median": float(np.median(veh_bottom)) if veh_bottom else None,
            "max": float(np.max(veh_bottom)) if veh_bottom else None,
            "note": "box bottom = T_world_actor z - extent_z/2; ground is z=0; >0 means floating",
        },
    }


def audit_all() -> dict:
    sys.path.insert(0, str(REPO / "src"))
    cfg = yaml.safe_load((REPO / "configs" / "train_bev.yaml").read_text(encoding="utf-8"))
    from .data import tiny_config

    cfg_used = tiny_config(cfg)  # same grid as configs/train_bev.yaml; only image size and T differ
    scenes = {}
    for group, root in SCENE_SETS.items():
        if not root.is_dir():
            continue
        for sd in sorted(p for p in root.iterdir() if p.is_dir()):
            inv = _scene_inventory(sd)
            inv["group"] = group
            inv["motion"] = _motion(sd)
            inv["labels"] = _labels(sd, cfg_used, inv["frame_ids"])
            scenes[f"{group}/{sd.name}"] = inv
    # split and leakage checks
    seeds = Counter(s["seed"] for s in scenes.values())
    groups = defaultdict(list)
    for k, s in scenes.items():
        groups[(s["split"], s["town"], s["weather"])].append(k)
    towns_by_group = defaultdict(set)
    for k, s in scenes.items():
        towns_by_group[s["group"]].add((s["town"], s["weather"]))
    overlap = sorted(towns_by_group["tune"] & towns_by_group["eval"])
    split = {
        "seed_values": sorted(seeds),
        "duplicate_seeds": sorted(s for s, c in seeds.items() if c > 1),
        "scene_ids_unique": len({s["scene_id"] for s in scenes.values()}) == len(scenes),
        "tune_eval_town_weather_overlap": [list(x) for x in overlap],
        "tune_town_weather": sorted([list(x) for x in towns_by_group["tune"]]),
        "eval_town_weather": sorted([list(x) for x in towns_by_group["eval"]]),
        "fixture_split_field": scenes.get("fixture/scene_0000", {}).get("split"),
        "note": "frame-level splits leak: consecutive frames share history and sit 0.1 s apart",
    }
    return {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "label": "SYNTHETIC_FIXTURE and SYNTHETIC_BENCH scenes (procedural generator); no real data",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "scenes": scenes,
        "split_checks": split,
    }


def main() -> int:
    rep = audit_all()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rep, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n",
                   encoding="utf-8")
    print(f"wrote {OUT}")
    for k, s in rep["scenes"].items():
        lab = s["labels"]
        print(f"{k:24s} split={s['split']:8s} seed={s['seed']:4d} town={s['town']:18s} weather={s['weather']:5s} "
              f"frames={s['n_frames']:3d} drv={lab['per_frame_median']['drivable_frac']:.3f} "
              f"dyn={lab['per_frame_median']['dynamic_frac']:.4f} obs={lab['per_frame_median']['observable_frac_ground_fov']:.3f} lift={lab['per_frame_median']['observable_frac_lift_reachable']:.3f} "
              f"depthNaN={lab['depth']['nan_fraction']:.3f} vehBottom_med={lab['vehicle_box_bottom_height_m']['median']}")
    print("split_checks:", json.dumps(rep["split_checks"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
