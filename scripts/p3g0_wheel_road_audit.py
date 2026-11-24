#!/usr/bin/env python
"""P3-G0 wheel / road audit (A3). SCORING ONLY: the oracle is read here, never by src/. SYNTHETIC_BENCH.

Question: the camera-only pipeline labels vehicle tyre pixels as ground (P2.6, B2: 77 %). Is that a perception error,
a label error, or both?

Inputs (TUNE ONLY, enforced through the P3 split API: p26_tune allows purpose "audit" only):
    runs/p26/scenes/tune  (4 scenes, 80 frames, seeds 3101-3104). The data is read from disk for the camera-only
    pipeline (replay loader: RGB only). The ground-truth PART geometry (wheel / body / cabin boxes) is not in the
    P2.6 files (they were written before P3-G0), so each scene is RE-RENDERED in memory with the frozen P3 generator
    (export_part_geometry=True, the same scene parameters as make_bench_scenes). The re-render is checked against the
    on-disk files: RGB JPEG bytes, semantic, instance, depth (float16) and the occupancy grid must match exactly.

Predicted class: the labels the P2.6 pipeline itself produces (GroundSegmenter inside CameraGeometryPipeline.process,
captured by a subclass of the depth estimator, as in scripts/p26_b2_diag.py). Working resolution is upsampled by the
integer work scale (nearest) to full resolution.

Per full-resolution pixel with a GT depth in (0, 120] m:
    GT group  : wheel / body / cabin (vehicle pixels by part code), road_surface (sem 1, 2), other_ground (3, 7, 8),
                building_pole (4, 5), sky_unlabelled (0)
    distance  : bins 0-10, 10-20, 20-30, 30-50, 50-120 m (GT depth)
    height    : ego-frame z of the GT surface point, bins < 0.05, 0.05-0.15, 0.15-0.30, 0.30-1.0, > 1.0 m (vehicle groups)
    predicted : ROAD, OTHER_GROUND, OBSTACLE, SKY, UNKNOWN (LABEL_* of perception/segmentation.py)
    depth     : signed relative error (d_pipeline - z_gt) / z_gt of the pipeline depth map (vehicle groups; sampled)

GT-side checks (same frames):
    * wheel pixels carry semantic SEM_VEHICLE and a non-zero instance id (fraction must be 1.0)
    * teacher occupancy / drivable mask on the BEV cells under each wheel footprint (fractions)

Usage (repo root; CPU only; one process per scene, at most 4 in parallel)::

    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/p3g0_wheel_road_audit.py scene --scene-id p26_tune_3101
    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/p3g0_wheel_road_audit.py aggregate
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
FROZEN_SRC = REPO / "runs" / "p3g0" / "frozen" / "p3_gen" / "src"
MANIFEST = REPO / "runs" / "p3g0" / "splits" / "P3_SPLIT_MANIFEST.json"
SCENES_DIR = REPO / "runs" / "p26" / "scenes" / "tune" / "scenes"
OUT_DIR = REPO / "runs" / "p3g0" / "wheel_road_audit"
P26_CONFIG = REPO / "configs" / "p26_bench.yaml"

GROUPS = ["wheel", "body", "cabin", "road_surface", "other_ground", "building_pole", "sky_unlabelled"]
PRED = ["ROAD", "OTHER_GROUND", "OBSTACLE", "SKY", "UNKNOWN"]
DIST_EDGES = [0.0, 10.0, 20.0, 30.0, 50.0, 120.0]
DIST_NAMES = ["0-10", "10-20", "20-30", "30-50", "50-120"]
HEIGHT_EDGES = [-np.inf, 0.05, 0.15, 0.30, 1.0, np.inf]
HEIGHT_NAMES = ["<0.05", "0.05-0.15", "0.15-0.30", "0.30-1.0", ">1.0"]
SAMPLE_CAP = 20000  # depth-error values kept per (group, predicted, height) key per scene


def _setup_src():
    sys.path.insert(0, str(FROZEN_SRC))
    import openrealityview  # noqa: E402

    pkg = Path(openrealityview.__file__).resolve()
    if FROZEN_SRC.resolve() not in pkg.parents:
        raise SystemExit(f"openrealityview imported from {pkg}, expected under {FROZEN_SRC}")


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _scene_cfg(scene_id: str):
    """Scene parameters as make_bench_scenes builds them (configs/p26_bench.yaml + configs/synthetic.yaml)."""
    import yaml  # noqa: E402

    from openrealityview.datasets.synthetic import SyntheticConfig  # noqa: E402

    spec = yaml.safe_load(P26_CONFIG.read_text(encoding="utf-8"))
    gen = spec["scene_generation"]
    base = SyntheticConfig.from_yaml(REPO / "configs" / "synthetic.yaml")
    sc = next(s for s in spec["scenes"]["p26_tune"] if s["scene_id"] == scene_id)
    variation = {k: (tuple(float(x) for x in v) if isinstance(v, list) else float(v))
                 for k, v in (spec.get("variation") or {}).items()}
    town = "synthetic_straight" if sc["road_radius_m"] is None else f"synthetic_arc_r{int(sc['road_radius_m'])}"
    cfg = replace(
        base,
        seed=int(sc["seed"]),
        n_frames=int(gen["n_frames"]),
        dt_s=float(gen["dt_s"]),
        road_radius_m=(None if sc["road_radius_m"] is None else float(sc["road_radius_m"])),
        ego_v0_mps=float(sc["ego_v0_mps"]),
        weather=str(sc["weather"]),
        lighting=str(gen["lighting"]),
        noise_std=float(gen["noise_std"]),
        town=town,
        export_part_geometry=True,
        **variation,
    )
    return cfg, sc


def _check_split_policy(scene_id: str) -> None:
    from openrealityview.datasets import p3_splits as P3  # noqa: E402

    man = P3.load_p3_manifest(MANIFEST)
    P3.assert_split_allowed(man, "p26_tune", purpose="audit")  # raises for any other use of p26_tune
    if not scene_id.startswith("p26_tune_"):
        raise SystemExit(f"scene {scene_id} is not a p26_tune scene")


def cmd_scene(a) -> int:
    _setup_src()
    _check_split_policy(a.scene_id)
    import cv2  # noqa: E402
    import yaml  # noqa: E402

    from openrealityview.datasets.export import encode_jpeg  # noqa: E402
    from openrealityview.datasets.oracle_schema import PART_BODY, PART_CABIN, PART_WHEEL  # noqa: E402
    from openrealityview.datasets.oracle_loader import OracleTargetLoader  # noqa: E402
    from openrealityview.datasets.replay import ReplayInferenceLoader  # noqa: E402
    from openrealityview.datasets.synthetic import SyntheticSimulator, make_rig  # noqa: E402
    from openrealityview.geometry import BevGridSpec  # noqa: E402
    from openrealityview.perception.depth import GroundContactDepthEstimator  # noqa: E402
    from openrealityview.perception.pipeline import CameraGeometryPipeline  # noqa: E402

    sd = SCENES_DIR / a.scene_id
    cfg, sc_entry = _scene_cfg(a.scene_id)
    rig = make_rig(REPO / "configs" / "cameras_6.yaml")
    bev_spec = BevGridSpec.from_yaml(REPO / "configs" / "bev.yaml")
    sim = SyntheticSimulator(cfg, rig=rig, bev=bev_spec)
    disk = OracleTargetLoader(sd)
    replay = ReplayInferenceLoader(sd)
    n_frames = len(replay)

    # ---- 1. perception labels (camera-only pipeline, RGB from disk) ----
    class Capture(GroundContactDepthEstimator):
        last_labels = None

        def estimate(self, frame, history=None, labels=None):
            Capture.last_labels = labels
            return super().estimate(frame, history, labels=labels)

    pipe = CameraGeometryPipeline.from_frame_rig(replay[0], bev_spec, depth_estimator=None)
    pipe.depth_estimator = Capture(pipe.rig, pipe.cfg, geometry=pipe.geometry)
    pipe.mode = "CAMERA_GEOMETRY"
    s_work = int(pipe.geometry.scale)

    counts = {}   # (gt_group, dist, pred) -> n
    hcounts = {}  # (gt_group, height, pred) -> n   (vehicle groups only)
    dsamp = {}    # (gt_group, height, pred) -> list of signed relative depth errors (sampled)
    gt_checks = {"wheel_px": 0, "wheel_px_sem_vehicle": 0, "wheel_px_instance_nonzero": 0,
                 }
    occ_checks = {}
    identity = {"frames": 0, "rgb_jpeg_equal": 0, "semantic_equal": 0, "instance_equal": 0,
                "depth_f16_equal": 0, "occupancy_equal": 0, "part_present": 0}
    total_gt_px = {g: 0 for g in GROUPS}
    fmt_group = {"wheel": PART_WHEEL, "body": PART_BODY, "cabin": PART_CABIN}

    def _bump(d, key, n=1):
        d[key] = d.get(key, 0) + int(n)

    for fid in range(n_frames):
        fr = replay[fid]
        out = pipe.process(fr)
        labels = Capture.last_labels
        inf, ora = sim.render(fid)
        o_disk = disk.load(fid)
        identity["frames"] += 1
        # --- identity: the in-memory re-render reproduces the on-disk dataset ---
        ok_rgb = all(
            _sha_bytes(encode_jpeg(inf.images[c], cfg.jpeg_quality)) == _sha_bytes(
                (sd / "frames" / f"{fid:06d}" / "rgb" / f"{c}.jpg").read_bytes())
            for c in inf.images)
        identity["rgb_jpeg_equal"] += int(ok_rgb)
        identity["semantic_equal"] += int(all(np.array_equal(ora.semantic[c], o_disk.semantic[c]) for c in ora.semantic))
        identity["instance_equal"] += int(all(np.array_equal(ora.instance[c], o_disk.instance[c]) for c in ora.instance))
        identity["depth_f16_equal"] += int(all(
            np.array_equal(ora.depth[c].astype(np.float16), o_disk.depth[c].astype(np.float16), equal_nan=True)
            for c in ora.depth))
        identity["occupancy_equal"] += int(np.array_equal(ora.occupancy, o_disk.occupancy))
        identity["part_present"] += int(bool(ora.part))

        # --- teacher side on the BEV grid (GT wheel / body footprints vs occupancy and drivable teacher) ---
        T_we = np.asarray(json.loads((sd / "frames" / f"{fid:06d}" / "timestamp.json").read_text())["ego"]["T_world_ego"]["T"],
                          dtype=float)
        cells = bev_spec.centers()  # (rows, cols, 2) ego frame
        occ = o_disk.occupancy
        flat = cells.reshape(-1, 2)
        for act in ora.actors:
            if act.parts is None:
                continue
            T_wa = act.T_world_actor.matrix()
            T_ea = np.linalg.inv(T_we) @ T_wa
            yaw_rel = float(np.arctan2(T_ea[1, 0], T_ea[0, 0]))
            for p in act.parts:
                if p.part not in ("wheel", "body"):
                    continue
                c = (T_ea @ np.array([*p.centre_actor_m, 1.0]))[:2]
                h = np.asarray(p.extent_m[:2]) / 2.0
                rel = flat - c[None, :]
                cs, sn = np.cos(yaw_rel), np.sin(yaw_rel)
                lx = cs * rel[:, 0] + sn * rel[:, 1]
                ly = -sn * rel[:, 0] + cs * rel[:, 1]
                inside = (np.abs(lx) <= h[0]) & (np.abs(ly) <= h[1])
                idx = np.flatnonzero(inside)
                if idx.size == 0:
                    continue
                grid_ch0 = occ[0].reshape(-1)[idx]
                grid_ch1 = occ[1].reshape(-1)[idx]
                # The rig occupancy is built from the OTHER actors only (synthetic._occupancy uses the base set,
                # without the ego body), so ego footprints are class 0 by design. Count ego and non-ego apart.
                who = "ego_" if act.actor_id == 1 else ""
                key = who + ("wheel" if p.part == "wheel" else "body")
                _bump(occ_checks, f"{key}_footprint_cells", idx.size)
                _bump(occ_checks, f"{key}_cells_drivable", grid_ch1.sum())
                _bump(occ_checks, f"{key}_cells_occ_dynamic", (grid_ch0 == 2).sum())
                _bump(occ_checks, f"{key}_cells_occ_static", (grid_ch0 == 1).sum())
                _bump(occ_checks, f"{key}_cells_occ_free", (grid_ch0 == 0).sum())

        # --- image side: GT group per pixel, distance, height, predicted class, depth error ---
        for cam in inf.images:
            gt_sem = ora.semantic[cam]
            gt_part = ora.part[cam]
            gt_inst = ora.instance[cam]
            z = ora.depth[cam].astype(np.float16).astype(np.float32).astype(np.float64)
            lab = np.asarray(labels[cam])
            H, W = gt_sem.shape
            pred = np.repeat(np.repeat(lab, s_work, axis=0), s_work, axis=1)[:H, :W].astype(np.int64)
            pdepth = np.asarray(out.depth[cam], dtype=np.float64)

            # GT group
            g = np.full(gt_sem.shape, -1, dtype=np.int64)
            veh = gt_sem == 6
            g[veh & (gt_part == PART_WHEEL)] = GROUPS.index("wheel")
            g[veh & (gt_part == PART_BODY)] = GROUPS.index("body")
            g[veh & (gt_part == PART_CABIN)] = GROUPS.index("cabin")
            g[(gt_sem == 1) | (gt_sem == 2)] = GROUPS.index("road_surface")
            g[(gt_sem == 3) | (gt_sem == 7) | (gt_sem == 8)] = GROUPS.index("other_ground")
            g[(gt_sem == 4) | (gt_sem == 5)] = GROUPS.index("building_pole")
            g[gt_sem == 0] = GROUPS.index("sky_unlabelled")
            wheel = (gt_part == PART_WHEEL)
            gt_checks["wheel_px"] += int(wheel.sum())
            gt_checks["wheel_px_sem_vehicle"] += int((gt_sem[wheel] == 6).sum())
            gt_checks["wheel_px_instance_nonzero"] += int((gt_inst[wheel] != 0).sum())

            # height above the road (ego frame z) of every pixel with a GT depth
            K = pipe.rig[cam].K
            T_ec = np.asarray(pipe.rig[cam].T_ego_cam, dtype=float)
            vv, uu = np.mgrid[0:H, 0:W]
            zc = np.where(np.isfinite(z), z, 0.0)
            xc = (uu - K[0, 2]) / K[0, 0] * zc
            yc = (vv - K[1, 2]) / K[1, 1] * zc
            z_ego = T_ec[2, 0] * xc + T_ec[2, 1] * yc + T_ec[2, 2] * zc + T_ec[2, 3]
            hbin = np.digitize(z_ego, HEIGHT_EDGES[1:-1])  # 0..4

            valid = (g >= 0) & np.isfinite(z) & (z > 0) & (z <= DIST_EDGES[-1])
            dbin = np.digitize(z, DIST_EDGES[1:-1])  # 0..4
            gi = g[valid]
            di = dbin[valid]
            pi = pred[valid]
            code = (gi * len(DIST_NAMES) + di) * len(PRED) + pi
            cnt = np.bincount(code, minlength=len(GROUPS) * len(DIST_NAMES) * len(PRED))
            for k in np.flatnonzero(cnt):
                gg, rem = divmod(int(k), len(DIST_NAMES) * len(PRED))
                dd, pp = divmod(rem, len(PRED))
                _bump(counts, f"{GROUPS[gg]}|{DIST_NAMES[dd]}|{PRED[pp]}", cnt[k])
            for gname in GROUPS:
                total_gt_px[gname] += int((g[valid] == GROUPS.index(gname)).sum())

            # vehicle groups: by height, plus depth error of the pipeline
            vmask = valid & (g <= GROUPS.index("cabin")) & (g >= 0)
            hv = hbin[vmask]
            gv = g[vmask]
            pv = pred[vmask]
            code_h = (gv * len(HEIGHT_NAMES) + hv) * len(PRED) + pv
            cnth = np.bincount(code_h, minlength=3 * len(HEIGHT_NAMES) * len(PRED))
            for k in np.flatnonzero(cnth):
                gg, rem = divmod(int(k), len(HEIGHT_NAMES) * len(PRED))
                hh, pp = divmod(rem, len(PRED))
                _bump(hcounts, f"{GROUPS[gg]}|{HEIGHT_NAMES[hh]}|{PRED[pp]}", cnth[k])
            ok_d = vmask & np.isfinite(pdepth)
            rel = (pdepth[ok_d] - z[ok_d]) / z[ok_d]
            keys = (g[ok_d] * len(HEIGHT_NAMES) + hbin[ok_d]) * len(PRED) + pred[ok_d]
            for k in np.unique(keys):
                sel = rel[keys == k]
                gg, rem = divmod(int(k), len(HEIGHT_NAMES) * len(PRED))
                hh, pp = divmod(rem, len(PRED))
                name = f"{GROUPS[gg]}|{HEIGHT_NAMES[hh]}|{PRED[pp]}"
                buf = dsamp.setdefault(name, [])
                room = SAMPLE_CAP - sum(len(x) for x in buf) if buf else SAMPLE_CAP
                if room > 0:
                    buf.append(sel[:room].astype(np.float32))
        print(f"[p3g0_wheel_road_audit] {a.scene_id} frame {fid + 1}/{n_frames}", flush=True)

    dsummary = {}
    for name, parts in dsamp.items():
        v = np.concatenate(parts) if parts else np.zeros(0, np.float32)
        dsummary[name] = {"n_sampled": int(v.size),
                          "median_signed_rel_err": float(np.median(v)) if v.size else None}
    res = {
        "schema": "p3g0_wheel_road_audit_scene/1",
        "label": "SYNTHETIC_BENCH",
        "scene_id": a.scene_id,
        "split": "p26_tune",
        "policy": "p3_splits.assert_split_allowed(p26_tune, purpose='audit')",
        "scene_entry": sc_entry,
        "generator_src": str(FROZEN_SRC.relative_to(REPO)),
        "n_frames": n_frames,
        "identity_with_disk": identity,
        "gt_px_by_group_0_120m": total_gt_px,
        "gt_checks": gt_checks,
        "teacher_checks": occ_checks,
        "confusion_counts": counts,
        "height_confusion_counts_vehicle": hcounts,
        "depth_rel_err_vehicle_by_height_pred": dsummary,
        "work_scale": s_work,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"scene_{a.scene_id}.json"
    out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[p3g0_wheel_road_audit] wrote {out.relative_to(REPO)}")
    return 0


def _rate(num, den):
    return None if den == 0 else float(num) / float(den)


def cmd_aggregate(_a) -> int:
    files = sorted(OUT_DIR.glob("scene_p26_tune_*.json"))
    if len(files) != 4:
        raise SystemExit(f"expected 4 scene files, found {len(files)}")
    scenes = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    conf = {}
    hconf = {}
    dsum = {}
    ident = {}
    gtc = {}
    occ = {}
    gtpx = {g: 0 for g in GROUPS}
    for s in scenes:
        for k, v in s["confusion_counts"].items():
            conf[k] = conf.get(k, 0) + v
        for k, v in s["height_confusion_counts_vehicle"].items():
            hconf[k] = hconf.get(k, 0) + v
        for k, v in s["identity_with_disk"].items():
            ident[k] = ident.get(k, 0) + v
        for k, v in s["gt_checks"].items():
            gtc[k] = gtc.get(k, 0) + v
        for k, v in s["teacher_checks"].items():
            occ[k] = occ.get(k, 0) + v
        for k, v in s["gt_px_by_group_0_120m"].items():
            gtpx[k] += v
        for k, v in s["depth_rel_err_vehicle_by_height_pred"].items():
            dsum.setdefault(k, []).append(v)

    def tab_dist(group):
        rows = {}
        for dn in DIST_NAMES:
            tot = sum(conf.get(f"{group}|{dn}|{p}", 0) for p in PRED)
            rows[dn] = {"n": tot, **{p: _rate(conf.get(f"{group}|{dn}|{p}", 0), tot) for p in PRED}}
        tot = sum(conf.get(f"{group}|{dn}|{p}", 0) for dn in DIST_NAMES for p in PRED)
        rows["all"] = {"n": tot, **{p: _rate(sum(conf.get(f"{group}|{dn}|{p}", 0) for dn in DIST_NAMES), tot) for p in PRED}}
        return rows

    def tab_height(group):
        rows = {}
        for hn in HEIGHT_NAMES:
            tot = sum(hconf.get(f"{group}|{hn}|{p}", 0) for p in PRED)
            rows[hn] = {"n": tot, **{p: _rate(hconf.get(f"{group}|{hn}|{p}", 0), tot) for p in PRED}}
        return rows

    # depth: the sampled values are kept per scene only, so report the per-scene medians and their median
    depth_report = {}
    for k in sorted({k for s in scenes for k in s["depth_rel_err_vehicle_by_height_pred"]}):
        per = [s["depth_rel_err_vehicle_by_height_pred"][k] for s in scenes if k in s["depth_rel_err_vehicle_by_height_pred"]]
        meds = [p["median_signed_rel_err"] for p in per if p["median_signed_rel_err"] is not None]
        depth_report[k] = {"n_sampled": int(sum(p["n_sampled"] for p in per)),
                           "median_of_scene_medians": float(np.median(meds)) if meds else None,
                           "scene_medians": meds}
    out = {
        "schema": "p3g0_wheel_road_audit/1",
        "label": "SYNTHETIC_BENCH",
        "split": "p26_tune (4 scenes, 80 frames; development data, audit purpose only)",
        "scenes": [s["scene_id"] for s in scenes],
        "identity_with_disk_pooled": ident,
        "gt_px_by_group": gtpx,
        "gt_checks": gtc,
        "gt_checks_rates": {
            "wheel_px_sem_vehicle_rate": _rate(gtc["wheel_px_sem_vehicle"], gtc["wheel_px"]),
            "wheel_px_instance_nonzero_rate": _rate(gtc["wheel_px_instance_nonzero"], gtc["wheel_px"]),
        },
        "teacher_checks": occ,
        "teacher_checks_rates": {
            k: {
                "footprint_cells": occ.get(f"{k}_footprint_cells", 0),
                **{name: _rate(occ.get(f"{k}_cells_{name}", 0), occ.get(f"{k}_footprint_cells", 0))
                   for name in ("drivable", "occ_dynamic", "occ_static", "occ_free")},
            }
            for k in ("wheel", "body", "ego_wheel", "ego_body")
        },
        "confusion_by_distance": {g: tab_dist(g) for g in GROUPS},
        "confusion_by_height_vehicle": {g: tab_height(g) for g in ["wheel", "body", "cabin"]},
        "depth_rel_err_vehicle_by_height_pred": depth_report,
        "predicted_classes": PRED,
        "bins": {"distance_m": DIST_NAMES, "height_m": HEIGHT_NAMES},
    }
    (OUT_DIR / "WHEEL_ROAD_AUDIT.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"identity": ident, "gt_checks_rates": out["gt_checks_rates"],
                      "teacher_checks_rates": out["teacher_checks_rates"]}, indent=2))
    for g in ["wheel", "body", "cabin", "road_surface"]:
        r = out["confusion_by_distance"][g]["all"]
        print(f"{g:14s} n={r['n']:8d}  ROAD={r['ROAD']:.3f} OTHER={r['OTHER_GROUND']:.3f} "
              f"OBST={r['OBSTACLE']:.3f} SKY={r['SKY']:.3f} UNK={r['UNKNOWN']:.3f}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scene")
    s.add_argument("--scene-id", required=True)
    s.set_defaults(func=cmd_scene)
    sub.add_parser("aggregate").set_defaults(func=cmd_aggregate)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
