#!/usr/bin/env python
"""P3-G2 model and training-target audit (CPU only; read-only on the data and on all model/training code).

Writes ``runs/p3g2/audit/`` (new directory). Every number in docs/P3_G2_MODEL_AUDIT.md is produced by one of the
sections below. Splits are opened only through ``training.p3_data.open_split`` with purpose ``train`` (p3_train)
or ``val`` (p3_val); p3_holdout and p26_test are never opened.

Sections (``--section`` one or more, default all)::

    posrate    class positive rates inside the loss mask (observable) on p3_train and p3_val, scored frames 3..19
    vehicle    vehicle footprints (from actors.json) vs the drivable teacher (body / road confusion)
    warp       ego-warp direction on real GT: warp GT of frame t-1 into t and compare with GT at t
    lift       lift geometry: road and vehicle feature cells with GT depth land on the matching BEV cells
    depth      depth convention (z-depth vs ray length) by the road-plane test, all cameras
    rgb        channel order and value range of the model input
    heads      which head rows and parameters receive gradient (one real CPU backward, pilot loss weights)
    conv       stride-2 BEV encoder receptive-centre offset versus the 0.5 m state grid (impulse test)

Usage::

    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 .venv/bin/python scripts/p3g2_target_audit.py --out runs/p3g2/audit
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import cv2  # noqa: E402

from openrealityview.datasets.p3_splits import load_p3_manifest  # noqa: E402
from openrealityview.datasets.replay import ReplayInferenceLoader  # noqa: E402
from openrealityview.geometry.frames import invert  # noqa: E402
from openrealityview.geometry.warp import BevGridSpec, relative_ego_transform  # noqa: E402
from openrealityview.models.lss_bev import ego_warp_grid  # noqa: E402
from openrealityview.training.data import BevSceneSource  # noqa: E402
from openrealityview.training.p3_data import DEFAULT_MANIFEST, TRAIN_SPLIT, VAL_SPLIT, open_split  # noqa: E402

CFG_PATH = REPO / "configs" / "p3_pilot.yaml"
SEM_NAMES = {0: "unlabelled_or_sky", 1: "road", 2: "lane", 3: "sidewalk", 4: "building", 5: "pole",
             6: "vehicle", 7: "terrain", 8: "curb"}
FIRST_T = 3  # frame_index >= T-1 with T = 4


def _ratio(n, d):
    return float(n) / float(d) if d else float("nan")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _scored_scenes(split_purpose, max_scenes=None):
    manifest = load_p3_manifest(DEFAULT_MANIFEST)
    dirs = open_split(manifest, *split_purpose)
    return dirs[:max_scenes] if max_scenes else dirs


def _load_cfg():
    return yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------ posrate
def section_posrate(cfg, max_scenes=None):
    out = {}
    for name, purpose in (("p3_train", TRAIN_SPLIT), ("p3_val", VAL_SPLIT)):
        totals = {"cells_observable": 0, "drivable_pos": 0, "dynamic_pos": 0, "class0": 0, "class1": 0, "class2": 0,
                  "frames": 0, "cells_eval_any": 0, "drv_pos_in_vehicle": 0, "vehicle_cells": 0,
                  "all_ones_drv_iou_sum": 0.0, "all_ones_dyn_iou_sum": 0.0}
        per_scene = {}
        for scene in _scored_scenes(purpose, max_scenes):
            src = BevSceneSource(scene, cfg)
            obs = np.asarray(src._observable(), dtype=bool)
            sc = {"frames": 0, "cells_observable": 0, "drivable_pos": 0, "dynamic_pos": 0, "class0": 0,
                  "class1": 0, "class2": 0}
            for idx in src.sample_indices():
                fid = src.frame_id(idx)
                tg = src._targets(fid)
                cls = tg["occupancy_class"]
                drv = tg["drivable"] > 0.5
                dyn = tg["dynamic"] > 0.5
                n_obs = int(obs.sum())
                sc["frames"] += 1
                sc["cells_observable"] += n_obs
                sc["drivable_pos"] += int((drv & obs).sum())
                sc["dynamic_pos"] += int((dyn & obs).sum())
                for c in (0, 1, 2):
                    sc[f"class{c}"] += int(((cls == c) & obs).sum())
                # all-ones predictor IoU on the observable cells: TP = gt, FP = obs - gt, FN = 0
                totals["all_ones_drv_iou_sum"] += _ratio(int((drv & obs).sum()), int(obs.sum()))
                totals["all_ones_dyn_iou_sum"] += _ratio(int((dyn & obs).sum()), int(obs.sum()))
            per_scene[scene.name] = sc
            for k in ("frames", "cells_observable", "drivable_pos", "dynamic_pos", "class0", "class1", "class2"):
                totals[k] += sc[k]
        n_obs = totals["cells_observable"]
        rates = {
            "drivable_pos_rate": _ratio(totals["drivable_pos"], n_obs),
            "dynamic_pos_rate": _ratio(totals["dynamic_pos"], n_obs),
            "occ_class0_free_rate": _ratio(totals["class0"], n_obs),
            "occ_class1_static_rate": _ratio(totals["class1"], n_obs),
            "occ_class2_dynamic_rate": _ratio(totals["class2"], n_obs),
        }
        p_dyn = rates["dynamic_pos_rate"]
        rates["dynamic_prior_matched_pos_weight_(1-p)/p"] = _ratio(1 - p_dyn, p_dyn)
        rates["all_ones_drivable_iou_frame_mean"] = totals["all_ones_drv_iou_sum"] / totals["frames"]
        rates["all_ones_dynamic_iou_frame_mean"] = totals["all_ones_dyn_iou_sum"] / totals["frames"]
        out[name] = {"frames": totals["frames"], "cells_observable_total": n_obs, "rates_in_loss_mask": rates,
                     "per_scene": per_scene}
        print(f"[posrate] {name}: frames={totals['frames']} drv_pos={rates['drivable_pos_rate']:.4f} "
              f"dyn_pos={rates['dynamic_pos_rate']:.5f} class1={rates['occ_class1_static_rate']:.4f} "
              f"class2={rates['occ_class2_dynamic_rate']:.5f} all_ones_drv_iou={rates['all_ones_drivable_iou_frame_mean']:.4f}",
              flush=True)
    return out


# ------------------------------------------------------------------------------------------------ vehicle
def _actor_boxes_ego(actors_raw, T_we):
    """Yield (class_name, is_dynamic, centre_ego_xy, yaw_rel, extent_xyz) for every actor in the ego frame."""
    T_ew = invert(T_we)
    ego_yaw = math.atan2(T_we[1, 0], T_we[0, 0])
    for a in actors_raw:
        Twa = np.asarray(a["T_world_actor"]["T"], dtype=float)
        c = T_ew @ Twa @ np.array([0.0, 0.0, 0.0, 1.0])
        yaw_rel = math.atan2(Twa[1, 0], Twa[0, 0]) - ego_yaw
        yield a["class_name"], bool(a["is_dynamic"]), c[:2], yaw_rel, np.asarray(a["extent_m"], dtype=float)


def _footprint(grid_centres, c_xy, yaw_rel, half_xy):
    dx = grid_centres[..., 0] - c_xy[0]
    dy = grid_centres[..., 1] - c_xy[1]
    cs, sn = math.cos(yaw_rel), math.sin(yaw_rel)
    lx = cs * dx + sn * dy
    ly = -sn * dx + cs * dy
    return (np.abs(lx) <= half_xy[0]) & (np.abs(ly) <= half_xy[1])


def section_vehicle(cfg, max_scenes=None):
    spec = BevGridSpec.from_dict(cfg["grid"])
    centres = spec.centers()
    conv = {"half_is_extent_over_2": 0.5, "half_is_extent": 1.0}
    match = {k: [] for k in conv}
    totals = {"obs_vehicle": 0, "obs_vehicle_drivable": 0, "drivable_total": 0, "drivable_in_vehicle": 0,
              "obs_drivable_in_vehicle": 0, "obs_total": 0, "frames": 0, "dyn_veh_cells": 0,
              "dyn_teacher_cells_in_dyn_veh": 0}
    per_scene = {}
    for scene in _scored_scenes(TRAIN_SPLIT, max_scenes) + _scored_scenes(VAL_SPLIT, max_scenes):
        src = BevSceneSource(scene, cfg)
        obs = np.asarray(src._observable(), dtype=bool)
        R = ReplayInferenceLoader(scene)
        sc = {"frames": 0, "obs_vehicle": 0, "obs_vehicle_drivable": 0, "drivable_in_vehicle": 0,
              "drivable_total": 0}
        for idx in src.sample_indices():
            fid = src.frame_id(idx)
            tg = src._targets(fid)
            cls = tg["occupancy_class"]
            drv = tg["drivable"] > 0.5
            raw = json.loads((scene / "frames" / f"{fid:06d}" / "targets" / "actors.json").read_bytes())
            T_we = R._read_timestamp(fid).ego.T_world_ego.matrix()
            boxes = list(_actor_boxes_ego(raw, T_we))
            # convention check on DYNAMIC vehicles against the teacher class 2 (non-ego vehicles only)
            dyn_veh = [(c, y, e) for cn, d, c, y, e in boxes if cn == "vehicle" and d]
            for key, scale in conv.items():
                m = np.zeros(cls.shape, dtype=bool)
                for c, y, e in dyn_veh:
                    m |= _footprint(centres, c, y, (e[0] * scale, e[1] * scale))
                teacher = cls == 2
                # teacher class 2 is shared with ego-excluded dynamic actors only; compare where teacher==2 or m
                inter = float((m & teacher).sum())
                union = float((m | teacher).sum())
                match[key].append(_ratio(inter, union))
            # vehicle mask (static + dynamic non-ego vehicles) with the convention that matched best (half = extent/2)
            veh = np.zeros(cls.shape, dtype=bool)
            for cn, d, c, y, e in boxes:
                if cn == "vehicle":
                    veh |= _footprint(centres, c, y, (e[0] * 0.5, e[1] * 0.5))
            drv_in_veh = drv & veh
            obs_veh = obs & veh
            n_obs = int(obs.sum())
            sc["frames"] += 1
            sc["obs_vehicle"] += int(obs_veh.sum())
            sc["obs_vehicle_drivable"] += int((drv & obs_veh).sum())
            sc["drivable_in_vehicle"] += int(drv_in_veh.sum())
            sc["drivable_total"] += int(drv.sum())
            totals["frames"] += 1
            totals["obs_vehicle"] += int(obs_veh.sum())
            totals["obs_vehicle_drivable"] += int((drv & obs_veh).sum())
            totals["drivable_in_vehicle"] += int(drv_in_veh.sum())
            totals["drivable_total"] += int(drv.sum())
            totals["obs_total"] += n_obs
        per_scene[scene.name] = sc
    out = {
        "convention_check_dynamic_vehicles_vs_teacher_class2_IoU": {
            k: {"min": float(np.min(v)), "median": float(np.median(v)), "max": float(np.max(v)), "n_frames": len(v)}
            for k, v in match.items()},
        "chosen_half_extent": "extent_m / 2 (see convention_check; the half-extent convention must give IoU ~1)",
        "frames": totals["frames"],
        "drivable_teacher_cells_total": totals["drivable_total"],
        "drivable_cells_under_vehicle_footprints": totals["drivable_in_vehicle"],
        "fraction_of_drivable_cells_under_vehicles": _ratio(totals["drivable_in_vehicle"], totals["drivable_total"]),
        "observable_cells_under_vehicles": totals["obs_vehicle"],
        "fraction_of_observable_vehicle_cells_labelled_drivable": _ratio(totals["obs_vehicle_drivable"], totals["obs_vehicle"]),
        "per_scene": per_scene,
    }
    print(f"[vehicle] convention IoU: " + json.dumps({k: round(float(np.median(v)), 4) for k, v in match.items()}),
          flush=True)
    print(f"[vehicle] drivable under vehicles: {out['fraction_of_drivable_cells_under_vehicles']:.4f} of drivable cells; "
          f"{out['fraction_of_observable_vehicle_cells_labelled_drivable']:.4f} of observable vehicle cells are drivable=1",
          flush=True)
    return out


# ------------------------------------------------------------------------------------------------ warp
def section_warp(cfg, max_scenes=None):
    import torch

    spec = BevGridSpec.from_dict(cfg["grid"])
    res = {}
    for scene in _scored_scenes(TRAIN_SPLIT, max_scenes) + _scored_scenes(VAL_SPLIT, max_scenes):
        src = BevSceneSource(scene, cfg)
        R = src.reader
        acc = {"correct": [], "inverse": [], "no_motion": [], "yaw_sign_flipped": []}
        acc_drv = {"correct": [], "inverse": [], "no_motion": [], "yaw_sign_flipped": []}
        yaw_subset = {"correct": [], "yaw_sign_flipped": []}
        yaws = []
        speeds = []
        ids = R.frame_ids
        for idx in range(FIRST_T, len(ids)):
            fp, fc = ids[idx - 1], ids[idx]
            Tp = R._read_timestamp(fp).ego.T_world_ego.matrix()
            Tc = R._read_timestamp(fc).ego.T_world_ego.matrix()
            tg_p = src._targets(fp)
            tg_c = src._targets(fc)
            stat_p = (tg_p["occupancy_class"] == 1).astype(np.float32)
            stat_c = (tg_c["occupancy_class"] == 1)
            drv_p = tg_p["drivable"].astype(np.float32)
            drv_c = tg_c["drivable"] > 0.5
            Tr = relative_ego_transform(Tc, Tp)
            yaws.append(math.degrees(math.atan2(Tr[1, 0], Tr[0, 0])))
            speeds.append(float(np.linalg.norm(Tc[:2, 3] - Tp[:2, 3]) / 0.1))
            # yaw-sign test: keep the translation, negate the rotation angle (only informative when yaw != 0)
            th = math.atan2(Tr[1, 0], Tr[0, 0])
            Tyf = np.array([[math.cos(th), math.sin(th), Tr[0, 3], 0.0],
                            [-math.sin(th), math.cos(th), Tr[1, 3], 0.0],
                            [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
            for name, T in (("correct", Tr), ("inverse", invert(Tr)), ("no_motion", np.eye(4)),
                            ("yaw_sign_flipped", Tyf)):
                if name == "yaw_sign_flipped" and abs(th) < 1e-9:
                    continue
                g = torch.from_numpy(ego_warp_grid(spec, T))[None]
                def warp(v):
                    return torch.nn.functional.grid_sample(torch.from_numpy(v)[None, None], g, mode="nearest",
                                                           padding_mode="zeros", align_corners=False)[0, 0].numpy() > 0.5
                w_s = warp(stat_p)
                ones = torch.nn.functional.grid_sample(torch.ones(1, 1, *stat_p.shape), g, mode="nearest",
                                                       padding_mode="zeros", align_corners=False)[0, 0].numpy() > 0.5
                occ_any = (stat_c | w_s) & ones
                val = float(((w_s == stat_c)[occ_any]).mean()) if occ_any.any() else float("nan")
                acc[name].append(val)
                if name in yaw_subset and abs(th) > 1e-9:
                    yaw_subset[name].append(val)
                w_d = warp(drv_p)
                acc_drv[name].append(float(((w_d == drv_c)[ones]).mean()))
        res[scene.name] = {
            "frames": len(ids) - FIRST_T,
            "static_obstacle_agreement_mean": {k: float(np.nanmean(v)) for k, v in acc.items() if v},
            "drivable_agreement_mean": {k: float(np.mean(v)) for k, v in acc_drv.items() if v},
            "yaw_nonzero_frames": len(yaw_subset["correct"]),
            "yaw_nonzero_static_agreement": {k: (float(np.nanmean(v)) if v else None)
                                             for k, v in yaw_subset.items()},
            "ego_speed_mps_mean": float(np.mean(speeds)),
            "yaw_step_deg_abs_max": float(np.max(np.abs(yaws))),
            "yaw_step_deg_abs_mean": float(np.mean(np.abs(yaws))),
        }
        print(f"[warp] {scene.name}: static agree correct={res[scene.name]['static_obstacle_agreement_mean']['correct']:.4f} "
              f"inverse={res[scene.name]['static_obstacle_agreement_mean']['inverse']:.4f} "
              f"none={res[scene.name]['static_obstacle_agreement_mean']['no_motion']:.4f} "
              f"|yaw|max={res[scene.name]['yaw_step_deg_abs_max']:.3f}deg v={res[scene.name]['ego_speed_mps_mean']:.2f}",
              flush=True)
    return res


# ------------------------------------------------------------------------------------------------ lift
def section_lift(cfg, max_scenes=None):
    from openrealityview.geometry.frames import transform_points
    from openrealityview.geometry.projection import unproject
    from openrealityview.models.lss_bev import depth_bin_values, scale_intrinsics

    spec = BevGridSpec.from_dict(cfg["grid"])
    Hn, Wn = cfg["data"]["image_hw"]
    depth_vals = depth_bin_values(cfg["model"]["depth"]["min_m"], cfg["model"]["depth"]["max_m"],
                                  cfg["model"]["depth"]["num_bins"])
    tot = {"road_cells": 0, "road_on_drivable": 0, "veh_cells": 0, "veh_on_occupied": 0, "veh_on_dynamic": 0}
    per_scene = {}
    for scene in _scored_scenes(TRAIN_SPLIT, max_scenes) + _scored_scenes(VAL_SPLIT, max_scenes):
        src = BevSceneSource(scene, cfg)
        scat = src._scatter_index()
        sc = {"road_cells": 0, "road_on_drivable": 0, "veh_cells": 0, "veh_on_occupied": 0,
              "veh_on_occupied_dilated1": 0}
        for idx in (3, 11, 19):
            fid = src.frame_id(idx)
            tg = src._targets(fid)
            drv = tg["drivable"] > 0.5
            cls = tg["occupancy_class"]
            occ_dil = cv2.dilate((cls >= 1).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            for i, n in enumerate(cfg["data"]["camera_names"]):
                cal = src.reader.rig.cameras[n]
                W, H = cal.intrinsics.width, cal.intrinsics.height
                sem = cv2.imread(str(scene / f"frames/{fid:06d}/targets/semantic/{n}.png"), cv2.IMREAD_UNCHANGED)
                dep = np.load(scene / f"frames/{fid:06d}/targets/depth/{n}.npz")["depth"].astype(float)
                sx, sy = Wn / W, Hn / H
                Hf, Wf = src.feat_hw
                for r in range(Hf):
                    for c in range(Wf):
                        # full-resolution pixel whose centre is nearest to the network receptive-field centre (8c, 8r)
                        u = int(round((c * (Wn / Wf) + 0.5) / sx - 0.5))
                        v = int(round((r * (Hn / Hf) + 0.5) / sy - 0.5))
                        u = min(max(u, 0), W - 1)
                        v = min(max(v, 0), H - 1)
                        d = dep[v, u]
                        if not (np.isfinite(d) and depth_vals[0] <= d <= depth_vals[-1]):
                            continue
                        s = sem[v, u]
                        if s not in (1, 2, 6):
                            continue
                        k = int(np.argmin(np.abs(depth_vals - d)))
                        flat = int(scat[i, k, r, c])
                        if flat >= spec.rows * spec.cols:
                            continue
                        rr, cc = divmod(flat, spec.cols)
                        if s in (1, 2):
                            sc["road_cells"] += 1
                            sc["road_on_drivable"] += int(drv[rr, cc])
                        else:
                            # height of the lifted point (ego z at the GT depth), split at 0.3 m (body vs underbody)
                            Kf = cal.intrinsics.K()
                            pc = unproject(np.array([[u, v]], dtype=float), float(d), Kf)
                            z_ego = float((cal.T_ego_camera.matrix() @ np.append(pc[0], 1.0))[2])
                            key = "veh_body" if z_ego >= 0.3 else "veh_low"
                            sc["veh_cells"] += 1
                            sc["veh_on_occupied"] += int(cls[rr, cc] >= 1)
                            sc["veh_on_occupied_dilated1"] += int(occ_dil[rr, cc])
                            sc[f"{key}_n"] = sc.get(f"{key}_n", 0) + 1
                            sc[f"{key}_on_occupied"] = sc.get(f"{key}_on_occupied", 0) + int(cls[rr, cc] >= 1)
                            # exact-depth cell (no depth-bin quantisation): isolates the geometry from the binning
                            p_ego = cal.T_ego_camera.matrix() @ np.append(pc[0], 1.0)
                            er, ec, ein = spec.metric_to_index(np.array([p_ego[0]]), np.array([p_ego[1]]))
                            if bool(ein[0]):
                                sc["veh_exact_n"] = sc.get("veh_exact_n", 0) + 1
                                sc["veh_exact_on_occupied"] = sc.get("veh_exact_on_occupied", 0) + int(
                                    cls[int(er[0]), int(ec[0])] >= 1)
        per_scene[scene.name] = sc
        for k in sc:
            tot[k] = tot.get(k, 0) + sc[k]
    out = {"per_scene": per_scene, "road_cells": tot["road_cells"],
           "road_on_drivable_fraction": _ratio(tot["road_on_drivable"], tot["road_cells"]),
           "vehicle_cells": tot["veh_cells"],
           "vehicle_on_occupied_fraction": _ratio(tot["veh_on_occupied"], tot["veh_cells"]),
           "vehicle_on_occupied_dilated1_fraction": _ratio(tot["veh_on_occupied_dilated1"], tot["veh_cells"]),
           "vehicle_body_cells_lifted_at_or_above_0.3m": tot.get("veh_body_n", 0),
           "vehicle_body_on_occupied_fraction": _ratio(tot.get("veh_body_on_occupied", 0), tot.get("veh_body_n", 0)),
           "vehicle_underbody_cells_below_0.3m": tot.get("veh_low_n", 0),
           "vehicle_underbody_on_occupied_fraction": _ratio(tot.get("veh_low_on_occupied", 0), tot.get("veh_low_n", 0)),
           "vehicle_exact_depth_cell_on_occupied_fraction": _ratio(tot.get("veh_exact_on_occupied", 0),
                                                                   tot.get("veh_exact_n", 0)),
           "vehicle_exact_depth_cells_in_grid": tot.get("veh_exact_n", 0),
           "frames_sampled": [3, 11, 19], "pixel_rule": "full-res pixel nearest to network (8r, 8c)"}
    print(f"[lift] road feature cells on drivable: {out['road_on_drivable_fraction']:.4f} (n={tot['road_cells']}); "
          f"vehicle feature cells on occupied: {out['vehicle_on_occupied_fraction']:.4f} (n={tot['veh_cells']})", flush=True)
    return out


# ------------------------------------------------------------------------------------------------ depth
def section_depth(cfg, max_scenes=None):
    res = {}
    zs, rays = [], []
    for scene in _scored_scenes(TRAIN_SPLIT, max_scenes) + _scored_scenes(VAL_SPLIT, max_scenes):
        R = ReplayInferenceLoader(scene)
        fid = 3
        for n, cal in R.rig.cameras.items():
            K = cal.intrinsics.K()
            Tec = cal.T_ego_camera.matrix()
            sem = cv2.imread(str(scene / f"frames/{fid:06d}/targets/semantic/{n}.png"), cv2.IMREAD_UNCHANGED)
            dep = np.load(scene / f"frames/{fid:06d}/targets/depth/{n}.npz")["depth"].astype(float)
            m = ((sem == 1) | (sem == 2)) & np.isfinite(dep) & (dep > 0) & (dep <= 60)
            vv, uu = np.nonzero(m)
            rng = np.random.default_rng(0)
            pick = rng.choice(len(uu), size=min(4000, len(uu)), replace=False)
            u, v, z = uu[pick].astype(float), vv[pick].astype(float), dep[vv[pick], uu[pick]]
            x = (u - K[0, 2]) / K[0, 0]
            y = (v - K[1, 2]) / K[1, 1]
            pe = Tec @ np.stack([x * z, y * z, z, np.ones_like(z)])
            zs.append(np.abs(pe[2]))
            r_len = np.sqrt(x * x + y * y + 1.0)
            zr = z / r_len
            pe2 = Tec @ np.stack([x * zr, y * zr, zr, np.ones_like(zr)])
            rays.append(np.abs(pe2[2]))
    zs = np.concatenate(zs)
    rays = np.concatenate(rays)
    out = {"road_pixels_sampled": int(zs.size),
           "z_depth_hypothesis_abs_ego_z_median_m": float(np.median(zs)),
           "z_depth_hypothesis_abs_ego_z_p95_m": float(np.percentile(zs, 95)),
           "ray_length_hypothesis_abs_ego_z_median_m": float(np.median(rays)),
           "ray_length_hypothesis_abs_ego_z_p95_m": float(np.percentile(rays, 95)),
           "scenes": "all p3_train and p3_val scenes, frame 3, 6 cameras, 4000 road pixels per camera"}
    print(f"[depth] |ego z| of road pixels: z-depth median {out['z_depth_hypothesis_abs_ego_z_median_m']:.5f} m, "
          f"ray-length median {out['ray_length_hypothesis_abs_ego_z_median_m']:.5f} m", flush=True)
    return out


# ------------------------------------------------------------------------------------------------ rgb
def section_rgb(cfg, max_scenes=None):
    scene = _scored_scenes(TRAIN_SPLIT, 1)[0]
    src = BevSceneSource(scene, cfg)
    sample = src.sample_inputs(3)
    imgs = sample["images"]
    fid = src.frame_id(3)
    cam = cfg["data"]["camera_names"][0]
    bgr_file = cv2.imread(str(scene / f"frames/{fid:06d}/rgb/{cam}.jpg"), cv2.IMREAD_COLOR)
    fr = src.reader[3]
    rgb_decoded = np.asarray(fr.images[cam])
    sem = cv2.imread(str(scene / f"frames/{fid:06d}/targets/semantic/{cam}.png"), cv2.IMREAD_UNCHANGED)
    per_cls = {}
    for c, name in SEM_NAMES.items():
        m = sem == c
        if m.sum() > 50:
            per_cls[name] = [round(float(x), 1) for x in rgb_decoded[m].mean(axis=0)]
    # numerical proof of the channel order: decoded RGB == BGR file reversed
    swap_ok = bool(np.array_equal(rgb_decoded, bgr_file[..., ::-1]))
    out = {
        "model_input_dtype": str(imgs.dtype), "model_input_shape": list(imgs.shape),
        "model_input_min": float(imgs.min()), "model_input_max": float(imgs.max()),
        "normalisation": "x / 255.0 only (no mean/std); channel order RGB (replay converts BGR -> RGB)",
        "resize": "cv2.resize INTER_AREA from 640x360 to 256x144, same in train and eval (replay path)",
        "decoded_rgb_equals_file_bgr_reversed": swap_ok,
        "mean_rgb_per_semantic_class_camera_front_frame3": per_cls,
        "writer": "export.encode_jpeg: RGB -> BGR before cv2.imencode (JPEG q=90)",
    }
    print(f"[rgb] dtype={out['model_input_dtype']} range=[{out['model_input_min']},{out['model_input_max']}] "
          f"BGR-swap ok={swap_ok}", flush=True)
    return out


# ------------------------------------------------------------------------------------------------ heads
def section_heads(cfg, max_scenes=None):
    import torch

    from openrealityview.models.lss_bev import LSSBEV
    from openrealityview.training.baseline import MODEL_INPUT_KEYS
    from openrealityview.training.data import collate
    from openrealityview.training.p3_losses import LossWeights, compute_losses
    from openrealityview.training.p3_trainer import expected_zero_grad_rows

    torch.manual_seed(0)
    torch.set_num_threads(4)
    scene = _scored_scenes(TRAIN_SPLIT, 1)[0]
    src = BevSceneSource(scene, cfg)
    sample = src.sample(3)
    inputs, targets, masks = collate([sample])
    model = LSSBEV.from_config(cfg)
    model.train()
    lw = LossWeights(drivable=1.0, dynamic=1.0, dynamic_pos_weight=4.0, depth=0.0, uncertainty=0.0)
    out = model.forward_with_aux(**{k: torch.as_tensor(np.asarray(inputs[k])) for k in MODEL_INPUT_KEYS})
    lo = compute_losses(out, targets, masks, None, lw, device="cpu")
    lo.total.backward()
    K = cfg["model"]["heads"]["semantic_occupancy_classes"]
    names = dict(model.named_parameters())
    head_rows = {}
    for hname in ("heads.weight", "heads.bias"):
        g = names[hname].grad
        norms = g.reshape(g.shape[0], -1).norm(dim=1).tolist()
        head_rows[hname] = [round(v, 9) for v in norms]
    expected = expected_zero_grad_rows(K, 0.0)
    depth_rows = names["neck.weight"].grad
    dn = depth_rows.reshape(depth_rows.shape[0], -1).norm(dim=1)
    C = cfg["model"]["context_channels"]
    neck = {"context_rows_grad_norm_mean": float(dn[:C].mean()),
            "depth_logit_rows_grad_norm_mean": float(dn[C:].mean()),
            "depth_logit_rows_nonzero": int((dn[C:] > 0).sum()), "depth_logit_rows_total": int(dn[C:].numel())}
    param_nonzero = {n: bool(p.grad is not None and float(p.grad.norm()) > 0) for n, p in names.items()}
    rows_summary = {"drivable_row_0_norm": head_rows["heads.weight"][0],
                    "dynamic_row_1_norm": head_rows["heads.weight"][1],
                    "semantic_rows_2_9_norms": head_rows["heads.weight"][2:2 + K],
                    "uncertainty_row_10_norm": head_rows["heads.weight"][2 + K],
                    "expected_zero_rows": expected}
    out_d = {
        "loss_terms_enabled": {k: bool(v) for k, v in lo.enabled.items()},
        "loss_terms": {k: float(v) for k, v in lo.terms.items()},
        "heads_out_channels": int(model.head_channels),
        "head_row_gradient_norms": rows_summary,
        "parameters_without_nonzero_gradient": sorted(n for n, ok in param_nonzero.items() if not ok),
        "depth_neck_rows_gradient": neck,
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "output_keys": sorted(out.keys()),
        "output_shapes": {k: list(out[k].shape) for k in ("drivable", "dynamic", "semantic", "uncertainty")},
        "note": "one CPU backward on one train sample (scene p3_train_4101, frame 3), random init, seed 0",
    }
    print(f"[heads] drivable grad row norm {rows_summary['drivable_row_0_norm']:.3e}, dynamic "
          f"{rows_summary['dynamic_row_1_norm']:.3e}, semantic rows {[round(x, 6) for x in rows_summary['semantic_rows_2_9_norms']]}, "
          f"uncertainty {rows_summary['uncertainty_row_10_norm']}; depth rows nonzero {neck['depth_logit_rows_nonzero']}/{neck['depth_logit_rows_total']}",
          flush=True)
    return out_d


# ------------------------------------------------------------------------------------------------ conv
def section_conv(cfg, max_scenes=None):
    import torch

    F = torch.nn.functional
    conv = torch.nn.Conv2d(1, 1, 3, stride=2, padding=1, bias=False)
    with torch.no_grad():
        conv.weight.fill_(1.0)
    peaks = []
    for f in range(40, 60):      # fine (0.25 m) column impulse at fine index f (cell centres at integers)
        x = torch.zeros(1, 1, 1, 240)
        x[..., f] = 1.0
        with torch.no_grad():
            y = conv(x)[0, 0, 0]
        cols = np.arange(y.numel())
        w = y.numpy()
        centroid = float((w * cols).sum() / w.sum()) if w.sum() > 0 else float("nan")
        # geometric state index of fine coordinate f: the 0.5 m state cell s covers fine cells {2s, 2s+1}, so its
        # centre is at fine coordinate 2s + 0.5  ->  s = (f - 0.5) / 2
        geo = (f - 0.5) / 2.0
        peaks.append({"fine_impulse": f, "conv_output_centroid_state_index": round(centroid, 4),
                      "geometric_state_index": geo, "offset_state_cells": round(centroid - geo, 4)})
    offsets = [p["offset_state_cells"] for p in peaks]
    out = {"kernel": "3x3 stride 2 pad 1 (bev_enc), all-ones weights", "samples": peaks[:4],
           "offset_state_cells_mean": float(np.mean(offsets)), "offset_state_cells_min": float(np.min(offsets)),
           "offset_state_cells_max": float(np.max(offsets)),
           "offset_metres_mean": float(np.mean(offsets)) * 0.5,
           "note": "measured with the real kernel: impulse at fine f gives state centroid f/2; the 0.5 m state-cell "
                   "centre of fine coordinate f is (f-0.5)/2. The encoder's receptive centre is therefore shifted by "
                   "+0.25 state cells (0.125 m, half a 0.25 m fine cell) relative to the state grid used by the warp "
                   "and by the heads' x2 upsample (which is metric-consistent)."}
    print(f"[conv] encoder receptive-centre offset vs state grid: mean {out['offset_state_cells_mean']:.4f} state cells "
          f"({out['offset_metres_mean']:.4f} m), range [{out['offset_state_cells_min']}, {out['offset_state_cells_max']}]",
          flush=True)
    return out


def section_refdecomp(cfg, max_scenes=None):
    """Where the camera-geometry reference's drivable errors fall (p3_val, eval_cells, frames 3..19).

    Runs the candidate causally on every frame (the same inference as scripts/p3g2_geometric_reference.py), then
    splits FP and FN of the drivable layer by the GT occupancy class and by vehicle footprint. Scoring only.
    """
    from openrealityview.geometry.warp import BevGridSpec as _Spec
    from openrealityview.perception.pipeline import CameraGeometryPipeline

    spec = _Spec.from_dict(cfg["grid"])
    centres = spec.centers()
    tot = {"eval_cells": 0, "gt_drv": 0, "fn": 0, "fp": 0, "fn_vehicle": 0, "fp_vehicle": 0, "fn_class0": 0,
           "fn_class1_non_vehicle": 0, "fn_class2": 0, "fp_class0": 0, "fp_class1": 0, "fp_class2": 0,
           "gt_drv_under_vehicle": 0, "eval_vehicle": 0}
    per_scene = {}
    for scene in _scored_scenes(VAL_SPLIT, max_scenes):
        loader = ReplayInferenceLoader(scene)
        pipe = CameraGeometryPipeline.from_frame_rig(loader[0], spec, config=None)
        res = []
        for i in range(len(loader)):
            out = pipe.process(loader[i])
            vis = np.asarray(out.bev["visibility"], dtype=bool)
            unk = np.asarray(out.bev["unknown"], dtype=bool)
            res.append((np.asarray(out.bev["drivable"]) > 0.5, vis & ~unk))
        src = BevSceneSource(scene, cfg)
        R = src.reader
        sc = {k: 0 for k in tot}
        for idx in src.sample_indices():
            fid = src.frame_id(idx)
            tg = src._targets(fid)
            cls = tg["occupancy_class"]
            gt = tg["drivable"] > 0.5
            pred, ev = res[idx]
            raw = json.loads((scene / "frames" / f"{fid:06d}" / "targets" / "actors.json").read_bytes())
            T_we = R._read_timestamp(fid).ego.T_world_ego.matrix()
            veh = np.zeros(cls.shape, dtype=bool)
            for cn, d, c, y, e in _actor_boxes_ego(raw, T_we):
                if cn == "vehicle":
                    veh |= _footprint(centres, c, y, (e[0] * 0.5, e[1] * 0.5))
            fn = (~pred) & gt & ev
            fp = pred & (~gt) & ev
            sc["eval_cells"] += int(ev.sum())
            sc["gt_drv"] += int((gt & ev).sum())
            sc["fn"] += int(fn.sum())
            sc["fp"] += int(fp.sum())
            sc["fn_vehicle"] += int((fn & veh).sum())
            sc["fp_vehicle"] += int((fp & veh).sum())
            sc["fn_class0"] += int((fn & (cls == 0)).sum())
            sc["fn_class1_non_vehicle"] += int((fn & (cls == 1) & ~veh).sum())
            sc["fn_class2"] += int((fn & (cls == 2)).sum())
            sc["fp_class0"] += int((fp & (cls == 0)).sum())
            sc["fp_class1"] += int((fp & (cls == 1)).sum())
            sc["fp_class2"] += int((fp & (cls == 2)).sum())
            sc["gt_drv_under_vehicle"] += int((gt & veh & ev).sum())
            sc["eval_vehicle"] += int((veh & ev).sum())
        per_scene[scene.name] = sc
        for k in tot:
            tot[k] += sc[k]
    out = {"totals": tot, "per_scene": per_scene,
           "fn_share_under_vehicle": _ratio(tot["fn_vehicle"], tot["fn"]),
           "fp_share_under_vehicle": _ratio(tot["fp_vehicle"], tot["fp"]),
           "gt_drivable_share_under_vehicle": _ratio(tot["gt_drv_under_vehicle"], tot["gt_drv"]),
           "note": "scoring-only decomposition of the candidate's drivable FP/FN on eval_cells, p3_val, frames 3..19"}
    # pooled IoU with the vehicle-footprint cells removed from the scored set (diagnostic only, not a metric)
    tp = tot["gt_drv"] - tot["fn"]
    tp_nv = (tot["gt_drv"] - tot["gt_drv_under_vehicle"]) - (tot["fn"] - tot["fn_vehicle"])
    fp_nv = tot["fp"] - tot["fp_vehicle"]
    fn_nv = tot["fn"] - tot["fn_vehicle"]
    out["pooled_iou_all_eval_cells"] = _ratio(tp, tp + tot["fp"] + tot["fn"])
    out["pooled_iou_excluding_vehicle_footprints_diagnostic"] = _ratio(tp_nv, tp_nv + fp_nv + fn_nv)
    print(f"[refdecomp] FN under vehicles {out['fn_share_under_vehicle']:.4f}, FP under vehicles "
          f"{out['fp_share_under_vehicle']:.4f}; GT drivable under vehicles {out['gt_drivable_share_under_vehicle']:.4f}; "
          f"pooled IoU {out['pooled_iou_all_eval_cells']:.4f} -> excluding vehicle cells "
          f"{out['pooled_iou_excluding_vehicle_footprints_diagnostic']:.4f}", flush=True)
    return out


def section_vehbox(cfg, max_scenes=None):
    """Do the RENDERED vehicle surface points (instance map x semantic==vehicle x GT depth) lie inside the
    actor box that the teacher occupancy uses? Tested in the actor frame with the box half extents extent/2.

    Tolerances: 0 (strict), and half a 0.25 m cell (the occupancy rule marks a cell occupied when its CENTRE is
    inside the box, so surface points on the box boundary can fall into cells whose centres lie just outside).
    """
    tot = {"points": 0, "beyond_strict": 0, "beyond_half_cell": 0, "beyond_0p2": 0}
    per_scene = {}
    for scene in _scored_scenes(TRAIN_SPLIT, max_scenes) + _scored_scenes(VAL_SPLIT, max_scenes):
        R = ReplayInferenceLoader(scene)
        sc = {"points": 0, "beyond_strict": 0, "beyond_half_cell": 0, "beyond_0p2": 0}
        for fid in (3, 11, 19):
            raw = json.loads((scene / "frames" / f"{fid:06d}" / "targets" / "actors.json").read_bytes())
            T_we = R._read_timestamp(fid).ego.T_world_ego.matrix()
            for n, cal in R.rig.cameras.items():
                K = cal.intrinsics.K()
                Tec = cal.T_ego_camera.matrix()
                ins = cv2.imread(str(scene / f"frames/{fid:06d}/targets/instance/{n}.png"), cv2.IMREAD_UNCHANGED)
                sem = cv2.imread(str(scene / f"frames/{fid:06d}/targets/semantic/{n}.png"), cv2.IMREAD_UNCHANGED)
                dep = np.load(scene / f"frames/{fid:06d}/targets/depth/{n}.npz")["depth"].astype(float)
                for a in raw:
                    if a["class_name"] != "vehicle":
                        continue
                    m = (ins == a["actor_id"]) & (sem == 6)
                    vv, uu = np.nonzero(m)
                    z = dep[vv, uu]
                    ok = np.isfinite(z) & (z > 0) & (z < 60)
                    if ok.sum() < 1:
                        continue
                    u, v, z = uu[ok].astype(float), vv[ok].astype(float), z[ok]
                    x = (u - K[0, 2]) / K[0, 0] * z
                    y = (v - K[1, 2]) / K[1, 1] * z
                    pe = Tec @ np.stack([x, y, z, np.ones_like(z)])
                    pa = invert(np.asarray(a["T_world_actor"]["T"], float)) @ (T_we @ pe)
                    l, w, h = a["extent_m"]
                    ex = np.abs(pa[0]) - l / 2
                    ey = np.abs(pa[1]) - w / 2
                    beyond = np.maximum(ex, ey)
                    sc["points"] += int(beyond.size)
                    sc["beyond_strict"] += int((beyond > 0).sum())
                    sc["beyond_half_cell"] += int((beyond > 0.125 + 1e-9).sum())
                    sc["beyond_0p2"] += int((beyond > 0.2).sum())
        per_scene[scene.name] = sc
        for k in tot:
            tot[k] += sc[k]
    out = {"points": tot["points"],
           "fraction_beyond_box_strict": _ratio(tot["beyond_strict"], tot["points"]),
           "fraction_beyond_box_by_more_than_half_cell_0.125m": _ratio(tot["beyond_half_cell"], tot["points"]),
           "fraction_beyond_box_by_more_than_0.2m": _ratio(tot["beyond_0p2"], tot["points"]),
           "per_scene": per_scene, "frames": [3, 11, 19],
           "note": "rendered vehicle surface (instance==actor id & semantic==vehicle, GT depth) vs the teacher box "
                   "(extent_m, half = extent/2, actor frame from T_world_actor)"}
    print(f"[vehbox] points {tot['points']}: beyond box strict {out['fraction_beyond_box_strict']:.4f}, "
          f">0.125 m {out['fraction_beyond_box_by_more_than_half_cell_0.125m']:.4f}, >0.2 m "
          f"{out['fraction_beyond_box_by_more_than_0.2m']:.4f}", flush=True)
    return out


SECTIONS = {"posrate": section_posrate, "vehicle": section_vehicle, "warp": section_warp, "lift": section_lift,
            "depth": section_depth, "rgb": section_rgb, "heads": section_heads, "conv": section_conv,
            "refdecomp": section_refdecomp, "vehbox": section_vehbox}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--section", action="append", choices=sorted(SECTIONS), help="repeatable; default all")
    ap.add_argument("--out", default=str(REPO / "runs" / "p3g2" / "audit"))
    ap.add_argument("--max-scenes", type=int, default=None, help="development only")
    a = ap.parse_args(argv)
    cfg = _load_cfg()
    sections = a.section or list(SECTIONS)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "AUDIT_RESULTS.json"
    results = json.loads(results_path.read_text()) if results_path.is_file() and a.section else {}
    for s in sections:
        t0 = time.perf_counter()
        results[s] = SECTIONS[s](cfg, a.max_scenes)
        results.setdefault("_runtime_s", {})[s] = round(time.perf_counter() - t0, 2)
        print(f"[{s}] done in {results['_runtime_s'][s]} s", flush=True)
    results["_meta"] = {"config": str(CFG_PATH.relative_to(REPO)), "config_sha256": _sha256(CFG_PATH),
                        "script_sha256": _sha256(Path(__file__).resolve()),
                        "sections_run_in_this_file": sections,
                        "cpu_only": True, "host_os": platform.system(), "python": platform.python_version(),
                        "max_scenes": a.max_scenes, "splits_opened": ["p3_train (purpose train)", "p3_val (purpose val)"]}
    results_path.write_text(json.dumps(results, indent=1, sort_keys=True, default=float) + "\n", encoding="utf-8")
    print(f"wrote {results_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
