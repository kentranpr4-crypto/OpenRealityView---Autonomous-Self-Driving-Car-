#!/usr/bin/env python
"""Evaluate the CAMERA_GEOMETRY pipeline on a scene directory.

Usage (from the repository root)::

    .venv/bin/python scripts/evaluate.py examples/fixture/scenes/scene_0000
    .venv/bin/python scripts/evaluate.py examples/fixture/scenes/scene_0000 --frames 10 --out runs/eval/x.json
    .venv/bin/python scripts/evaluate.py examples/fixture/scenes/scene_0000 --oracle-depth   # labelled ablation

The pipeline itself only receives InferenceFrame objects (RGB + calibration + ego pose). The oracle
loader is used HERE, after the estimates are produced, to MEASURE them: depth vs oracle depth, BEV vs
oracle occupancy, actor footprints for the ghost test. With ``--oracle-depth`` the depth estimator is
replaced by the oracle depth (ablation); the output is then labelled ORACLE_DEBUG and must not be
reported as camera-only.

Writes a JSON report (default ``runs/evaluate/<scene_id>/<mode>.json``) and prints a status line.
No metric is filled in when its data is missing: it is reported as null with a reason.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import cv2  # noqa: E402

from openrealityview.datasets.replay import ReplayInferenceLoader  # noqa: E402
from openrealityview.geometry import BevGridSpec  # noqa: E402
from openrealityview.geometry.frames import invert, transform_points  # noqa: E402
from openrealityview.perception.pipeline import CameraGeometryPipeline  # noqa: E402
from openrealityview.training.metrics import bev_iou, latency_summary  # noqa: E402

STATUS_CAMERA = "UNTRAINED_BASELINE / CAMERA_GEOMETRY (synthetic fixture)"
STATUS_ORACLE = "ORACLE_DEBUG ABLATION (NOT camera-only) / ORACLE_DEPTH_ABLATION (synthetic fixture)"
GROUND_CLASSES = (1, 2, 3, 7, 8)
OBSTACLE_CLASSES = (4, 5, 6)


def _json_safe(x):
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def _grid_footprint(spec: BevGridSpec, centre_ego, ext=(4.6, 1.9)):
    C = spec.centers()
    return (np.abs(C[..., 0] - centre_ego[0]) <= ext[0] / 2) & (np.abs(C[..., 1] - centre_ego[1]) <= ext[1] / 2)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", help="scene directory, e.g. examples/fixture/scenes/scene_0000")
    ap.add_argument("--frames", type=int, default=0, help="number of frames (0 = all)")
    ap.add_argument("--bev", default=str(REPO / "configs" / "bev.yaml"))
    ap.add_argument("--oracle-depth", action="store_true", help="ablation: inject oracle depth (labelled)")
    ap.add_argument("--out", default="", help="JSON output path (default runs/evaluate/<scene>/<mode>.json)")
    args = ap.parse_args(argv)

    scene = Path(args.data)
    if not (scene / "metadata.json").is_file():
        print(f"ERROR: {scene} is not a scene directory", file=sys.stderr)
        return 2
    loader = ReplayInferenceLoader(scene)
    spec = BevGridSpec.from_yaml(args.bev)
    n = len(loader) if args.frames <= 0 else min(args.frames, len(loader))
    meta = loader.metadata

    estimator = None
    if args.oracle_depth:
        from openrealityview.perception.oracle_ablation import OracleDepthEstimator

        estimator = OracleDepthEstimator(scene_dir=scene)
    pipe = CameraGeometryPipeline.from_frame_rig(loader[0], spec, depth_estimator=estimator)
    mode = pipe.mode
    status = STATUS_ORACLE if mode == "ORACLE_DEBUG" else STATUS_CAMERA

    # ---------------------------------------------------------------- run (camera-only inputs)
    outs, wall = [], []
    for i in range(n):
        t0 = time.perf_counter()
        outs.append(pipe.process(loader[i]))
        wall.append((time.perf_counter() - t0) * 1000.0)

    # ---------------------------------------------------------------- measure (oracle, evaluation only)
    from openrealityview.datasets.oracle_loader import OracleLoadError, OracleTargetLoader

    reasons: dict = {}
    oracle_ok = True
    try:
        oracle = OracleTargetLoader(scene)
    except OracleLoadError as exc:
        oracle_ok = False
        reasons["oracle"] = str(exc)

    metrics: dict = {}
    g_err, o_err = [], []
    iou_drv, iou_st, iou_dyn = [], [], []
    coverage, unknown, visible = [], [], []
    per_class = {c: [] for c in OBSTACLE_CLASSES}
    reproj_px = []
    for o in outs:
        coverage.append(float(np.mean(o.bev["visibility"])))
        unknown.append(float(np.mean(o.bev["unknown"])))
        visible.append(float(np.mean(o.bev["visibility"] | ~o.bev["unknown"])))
        if not oracle_ok:
            continue
        try:
            t = oracle.load(o.frame_id)
        except OracleLoadError as exc:
            reasons["oracle"] = str(exc)
            oracle_ok = False
            continue
        for cam, d in o.depth.items():
            ref = np.asarray(t.depth[cam], dtype=np.float32)
            sem = cv2.imread(str(scene / "frames" / f"{o.frame_id:06d}" / "targets" / "semantic" / f"{cam}.png"),
                             cv2.IMREAD_UNCHANGED)
            ok = np.isfinite(ref) & (ref <= 50.0) & np.isfinite(d)
            g = ok & np.isin(sem, GROUND_CLASSES)
            ob = ok & np.isin(sem, OBSTACLE_CLASSES)
            if g.any():
                g_err.append(np.abs(d[g] - ref[g]) / ref[g])
            if ob.any():
                o_err.append(np.abs(d[ob] - ref[ob]) / ref[ob])
            for c in OBSTACLE_CLASSES:
                m = ok & (sem == c)
                if m.any():
                    per_class[c].append(np.abs(d[m] - ref[m]) / ref[m])
            # Round trip through the same calibration: lift our depth, project back (consistency check).
            cam_p = pipe.rig[cam]
            fin = np.argwhere(np.isfinite(d))
            if fin.size:
                sel = fin[:: max(1, len(fin) // 400)]
                rays = np.stack([(sel[:, 1] - cam_p.cx) / cam_p.fx, (sel[:, 0] - cam_p.cy) / cam_p.fy,
                                 np.ones(len(sel))], axis=-1)
                pc = rays * d[sel[:, 0], sel[:, 1]][:, None]
                from openrealityview.geometry.projection import project as _project

                back = _project(pc, cam_p.K, image_size=(cam_p.width, cam_p.height))
                reproj_px.append(np.linalg.norm(back.uv - sel[:, ::-1], axis=1))
        occ = t.occupancy
        observed = o.bev["visibility"] & ~o.bev["unknown"]
        iou_drv.append(bev_iou(o.bev["drivable"] > 0.5, occ[1].astype(bool), valid=observed))
        iou_st.append(bev_iou(o.bev["static_occupancy"] > 0.5, occ[0] == 1, valid=observed))
        iou_dyn.append(bev_iou(o.bev["dynamic_occupancy"] > 0, occ[0] == 2, valid=observed))

    lat_all = latency_summary(wall)
    lat_warm = latency_summary(wall[1:]) if len(wall) > 1 else latency_summary(wall)
    metrics["latency_ms"] = {
        "process_all_frames": lat_all,
        "process_excluding_first": lat_warm,
        "stage_p50_ms": {k: float(np.median([o.timings_ms[k] for o in outs[1:]])) for k in outs[0].timings_ms}
        if len(outs) > 1 else {},
    }
    metrics["coverage"] = {
        "visible_fraction_mean": float(np.mean(coverage)) if coverage else None,
        "unknown_fraction_mean": float(np.mean(unknown)) if unknown else None,
    }
    if oracle_ok and g_err:
        metrics["depth_abs_rel"] = {
            "ground_median": float(np.median(np.concatenate(g_err))),
            "obstacle_median": float(np.median(np.concatenate(o_err))) if o_err else None,
            "obstacle_by_class_median": {
                str(c): (float(np.median(np.concatenate(v))) if v else None) for c, v in per_class.items()
            },
            "range_limit_m": 50.0,
            "note": "oracle depth (targets/depth) and oracle semantic ids used ONLY for measurement",
        }
    else:
        metrics["depth_abs_rel"] = None
        reasons["depth_abs_rel"] = reasons.get("oracle", "oracle depth or semantic files unavailable")
    if oracle_ok and iou_drv:
        metrics["bev_iou_observed_cells"] = {
            "drivable_mean": float(np.nanmean(iou_drv)),
            "static_occupancy_mean": float(np.nanmean(iou_st)),
            "dynamic_occupancy_mean": float(np.nanmean(iou_dyn)),
            "note": "static IoU is against oracle footprints of static obstacles (box footprints, not visible faces)",
        }
    else:
        metrics["bev_iou_observed_cells"] = None
        reasons["bev_iou_observed_cells"] = reasons.get("oracle", "oracle occupancy unavailable")
    if reproj_px:
        allpx = np.concatenate(reproj_px)
        metrics["calibration_roundtrip_px"] = {
            "median": float(np.median(allpx)), "p95": float(np.percentile(allpx, 95)), "max": float(allpx.max()),
            "note": "consistency of K / T_ego_cam with the lifting code (same calibration both ways)",
        }
    metrics["reprojection_note"] = (
        "landmark reprojection on controlled fixtures is tested in tests/test_perception.py (AC04)"
    )

    # Tracks vs oracle moving actors (sign of velocity along x in the current ego frame).
    agree = []
    if oracle_ok:
        for i in range(1, len(outs) - 1):
            o = outs[i]
            Tew = invert(o.T_world_ego)
            try:
                acts_now = oracle.load(o.frame_id).actors
                prev = oracle.load(outs[i - 1].frame_id).actors
                nxt = oracle.load(outs[i + 1].frame_id).actors
            except OracleLoadError:
                continue
            prev_v = [a for a in prev if a.class_name == "vehicle"]
            nxt_v = [a for a in nxt if a.class_name == "vehicle"]
            for a in acts_now:
                if a.class_name != "vehicle" or not a.is_dynamic or not prev_v or not nxt_v:
                    continue
                pw = a.T_world_actor.matrix()[:3, 3]
                pp = min(prev_v, key=lambda b: np.linalg.norm(b.T_world_actor.matrix()[:3, 3] - pw))
                pn = min(nxt_v, key=lambda b: np.linalg.norm(b.T_world_actor.matrix()[:3, 3] - pw))
                v_w = (pn.T_world_actor.matrix()[:3, 3] - pp.T_world_actor.matrix()[:3, 3]) / 0.2
                v_e = Tew[:2, :2] @ v_w[:2]
                if np.hypot(*v_e) < 3.0:
                    continue
                pe = transform_points(Tew, pw[None])[0]
                for tr in o.tracks:
                    if tr.is_dynamic and np.hypot(tr.center_ego[0] - pe[0], tr.center_ego[1] - pe[1]) < 5.0:
                        agree.append(float(np.sign(tr.velocity_ego[0]) == np.sign(v_e[0])))
                        break
    # Dynamic-track precision / recall (same definitions as tests/test_perception.py).
    TP = FP = mov_hit = mov_tot = 0
    fp_frames = []
    if oracle_ok:
        for o in outs:
            Tew_o = invert(o.T_world_ego)
            try:
                acts_o = oracle.load(o.frame_id).actors
            except OracleLoadError:
                continue
            movers = [transform_points(Tew_o, a.T_world_actor.matrix()[:3, 3][None])[0][:2]
                      for a in acts_o if a.class_name == "vehicle" and a.is_dynamic]
            dyn = [t for t in o.tracks if t.is_dynamic]
            fp = 0
            for t in dyn:
                d = min([np.linalg.norm(np.asarray(t.center_ego[:2]) - m) for m in movers], default=np.inf)
                if d <= 4.0:
                    TP += 1
                else:
                    FP += 1
                    fp += 1
            fp_frames.append(fp)
            for m in movers:
                if abs(m[0]) <= 30 and abs(m[1]) <= 20 and np.hypot(*m) <= 16.0:
                    mov_tot += 1
                    mov_hit += int(any(np.linalg.norm(np.asarray(t.center_ego[:2]) - m) <= 4.0 for t in dyn))
    metrics["dynamic_tracks_vs_oracle_actors"] = {
        "precision": TP / max(TP + FP, 1) if oracle_ok else None,
        "tp": TP,
        "fp": FP,
        "false_dynamic_per_frame_median": float(np.median(fp_frames)) if fp_frames else None,
        "recall_within_16m": mov_hit / max(mov_tot, 1) if oracle_ok else None,
        "moving_vehicles_within_16m": mov_tot,
        "pairs": len(agree),
        "velocity_sign_agreement": float(np.mean(agree)) if agree else None,
        "dynamic_track_frames": int(sum(any(t.is_dynamic for t in o.tracks) for o in outs)),
    }

    report = {
        "status": status,
        "mode": mode,
        "depth_source": pipe.depth_estimator.name,
        "scene_id": meta.scene_id,
        "is_synthetic_fixture": bool(meta.is_synthetic_fixture),
        "frames_evaluated": n,
        "frame_ids": [o.frame_id for o in outs],
        "config": {k: v for k, v in pipe.cfg.items() if isinstance(v, (int, float, str, bool, tuple, list))},
        "metrics": _json_safe(metrics),
        "not_available": reasons,
        "limitations": [
            "flat-road (FLAT_ROAD_ASSUMPTION) ground plane; vehicles in the fixture float ~0.3 m above it (no wheels), "
            "which biases their stixel depth",
            "first frame has no photometric check (sidewalks can be labelled obstacle on frame 0)",
            "static IoU is limited by visible-face evidence versus oracle box footprints",
            "synthetic fixture only: not evidence of real-world perception performance",
        ],
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
                        "machine": platform.machine(), "cpu_count": __import__("os").cpu_count()},
    }
    out_path = Path(args.out) if args.out else REPO / "runs" / "evaluate" / meta.scene_id / (
        "camera_geometry.json" if mode == "CAMERA_GEOMETRY" else "oracle_depth_ablation.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    m = report["metrics"]
    print(f"STATUS: {status}")
    print(f"scene={meta.scene_id} frames={n} mode={mode} depth_source={pipe.depth_estimator.name}")
    lat = m["latency_ms"]["process_excluding_first"]
    print(f"latency process() ms: p50={lat['p50_ms']:.1f} p95={lat['p95_ms']:.1f} (n={lat['n']}, first frame excluded)")
    print(f"coverage visible={m['coverage']['visible_fraction_mean']:.3f} unknown={m['coverage']['unknown_fraction_mean']:.3f}")
    if m.get("depth_abs_rel"):
        d = m["depth_abs_rel"]
        print(f"depth abs-rel (oracle, <=50 m): ground median={d['ground_median']:.4f} obstacle median={d['obstacle_median']:.4f}")
    else:
        print(f"depth abs-rel: NOT AVAILABLE ({reasons.get('depth_abs_rel')})")
    if m.get("bev_iou_observed_cells"):
        b = m["bev_iou_observed_cells"]
        print(f"BEV IoU (observed): drivable={b['drivable_mean']:.3f} static={b['static_occupancy_mean']:.3f} "
              f"dynamic={b['dynamic_occupancy_mean']:.3f}")
    else:
        print(f"BEV IoU: NOT AVAILABLE ({reasons.get('bev_iou_observed_cells')})")
    tv = m["dynamic_tracks_vs_oracle_actors"]
    print(f"tracks: dynamic frames={tv['dynamic_track_frames']} precision={tv['precision']} tp={tv['tp']} fp={tv['fp']} "
          f"false_dynamic_per_frame_median={tv['false_dynamic_per_frame_median']} recall_within_16m={tv['recall_within_16m']} "
          f"(moving within 16m={tv['moving_vehicles_within_16m']}) velocity_sign_agreement={tv['velocity_sign_agreement']} "
          f"(pairs={tv['pairs']})")
    print(f"report: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
