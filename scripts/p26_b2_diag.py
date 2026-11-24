"""P26-B2 offline diagnostic (SCORING ONLY; never imported by src/).

Runs the camera-only pipeline on a split (default: p26_tune) and groups the vehicle pixels that have a
prediction by the stixel geometry of their column:

    grounded   column contact row is within ``--tol-px`` of the lowest contact row of its obstacle blob
               (the blob touches the road here, e.g. a tyre)
    floating   column contact row is higher than that (e.g. the body sill above the road)
    other      obstacle columns of non-vehicle blobs are reported separately as ``nonveh_*``

For every group it reports the pixel count, the median signed relative error (d - z)/z, and AbsRel, plus the
distribution of the height implied by the floating columns relative to their nearest grounded column
(z_b = h_cam * (1 - D_grounded / D_contact), the parallax relation of depth.py). The oracle is used ONLY here,
to score. The pipeline itself never sees it.

Usage:
    .venv/bin/python scripts/p26_b2_diag.py --split p26_tune --src runs/p26/frozen/p25_candidate/src \
        --out runs/p26/dev/diag_tune_baseline.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _setup(src: Path):
    sys.path.insert(0, str(src))
    import openrealityview  # noqa: E402

    pkg = Path(openrealityview.__file__).resolve()
    if src.resolve() not in pkg.parents:
        raise SystemExit(f"openrealityview imported from {pkg}, expected under {src}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="p26_tune")
    ap.add_argument("--src", default=str(ROOT / "runs/p26/frozen/p25_candidate/src"))
    ap.add_argument("--scenes-root", default=str(ROOT / "runs/p26/scenes"))
    ap.add_argument("--config", default=str(ROOT / "configs/p26_bench.yaml"))
    ap.add_argument("--tol-px", type=int, default=1, help="working-resolution rows for 'grounded'")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    _setup(Path(a.src).resolve())
    import yaml  # noqa: E402

    from openrealityview.datasets.oracle_loader import OracleTargetLoader  # noqa: E402
    from openrealityview.datasets.replay import ReplayInferenceLoader  # noqa: E402
    from openrealityview.geometry import BevGridSpec  # noqa: E402
    from openrealityview.perception.depth import GroundContactDepthEstimator, stixel_runs  # noqa: E402
    from openrealityview.perception.pipeline import CameraGeometryPipeline  # noqa: E402
    from openrealityview.perception.segmentation import LABEL_OBSTACLE  # noqa: E402
    import cv2  # noqa: E402

    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    scenes = cfg["scenes"][a.split]
    split_dir = {"p26_tune": "tune", "p26_val": "val"}[a.split]
    bev_cfg = ROOT / "configs/bev.yaml"
    spec = BevGridSpec.from_yaml(bev_cfg)
    lim = float(cfg["depth"]["range_limit_m"])
    VEH = int(cfg["depth"]["classes"]["vehicle"][0])

    class Capture(GroundContactDepthEstimator):
        """Records the working labels of the last call (no change to the estimate)."""
        last_labels = None

        def estimate(self, frame, history=None, labels=None):
            Capture.last_labels = labels
            return super().estimate(frame, history, labels=labels)

    groups = {}      # name -> dict of lists
    def add(name, sig, absrel, n):
        g = groups.setdefault(name, {"sig": [], "ar": [], "n": 0})
        g["sig"].append(sig)
        g["ar"].append(absrel)
        g["n"] += n

    contact_gt_h, contact_err = {}, {}
    floating_h = []   # implied heights of floating vehicle columns (m)
    floating_h_nonveh = []
    per_scene = {}
    for sc in scenes:
        sd = Path(a.scenes_root) / split_dir / "scenes" / sc["scene_id"]
        loader = ReplayInferenceLoader(sd)
        oracle = OracleTargetLoader(sd)
        pipe = CameraGeometryPipeline.from_frame_rig(loader[0], spec, depth_estimator=None)
        # replace the default estimator by the capturing subclass, sharing the same geometry
        est = Capture(pipe.rig, pipe.cfg, geometry=pipe.geometry)
        pipe.depth_estimator = est
        pipe.mode = "CAMERA_GEOMETRY"
        n_frames = len(loader)
        sc_counts = {}
        for i in range(n_frames):
            fr = loader[i]
            out = pipe.process(fr)
            labels = Capture.last_labels
            t = oracle.load(out.frame_id)
            for cam in out.depth:
                cg = pipe.geometry.cams[cam]
                lab = np.asarray(labels[cam])
                H, W = lab.shape
                obs = (lab == LABEL_OBSTACLE).astype(np.uint8)
                ncomp, comp = cv2.connectedComponents(obs, connectivity=8)
                run, contact = stixel_runs(lab, cg.depth)
                has = obs.any(axis=0)
                last = H - 1 - np.argmax(obs[::-1], axis=0)
                cols = np.arange(W)
                k_col = np.where(has, comp[last, cols], 0)
                # lowest contact row per component
                R = np.full(ncomp, -1, dtype=int)
                for c in range(W):
                    if has[c]:
                        R[k_col[c]] = max(R[k_col[c]], last[c])
                grounded = has & (last >= R[k_col] - a.tol_px)
                # vehicle label of the contact pixel (GT semantic of working pixel is not used by the pipeline)
                pred = np.asarray(out.depth[cam], dtype=np.float32)
                ref = np.asarray(t.depth[cam], dtype=np.float64)
                sem = np.asarray(t.semantic[cam])
                ok = np.isfinite(pred) & np.isfinite(ref) & (ref > 0) & (ref <= lim)
                # full-res column -> working column (work_scale is an integer factor)
                s = pipe.geometry.scale
                wc = np.arange(pred.shape[1]) // s
                gcol_grounded = grounded[np.minimum(wc, W - 1)]
                # nearest grounded column depth for every floating column (same component)
                g_depth = np.full(W, np.nan)
                for c in range(W):
                    if not has[c]:
                        continue
                    if grounded[c]:
                        g_depth[c] = contact[c]
                        continue
                    best = None
                    for d_ in range(1, W):
                        for cc in (c - d_, c + d_):
                            if 0 <= cc < W and grounded[cc] and k_col[cc] == k_col[c]:
                                best = cc
                                break
                        if best is not None:
                            break
                    if best is not None:
                        g_depth[c] = contact[best]
                # implied floating height above the road for the floating vehicle contact columns
                h_cam = float(cg.T_ego_cam[2, 3])
                veh_contact_cols = []
                for c in range(W):
                    if has[c] and not grounded[c] and np.isfinite(g_depth[c]) and np.isfinite(contact[c]):
                        zb = h_cam * (1.0 - g_depth[c] / contact[c])
                        # which class sits at the contact pixel (diagnostic only)
                        cls = int(sem[min(int(last[c]) * s, sem.shape[0] - 1), min(c * s, sem.shape[1] - 1)])
                        (floating_h if cls == VEH else floating_h_nonveh).append(float(zb))
                # GT height (ego z) of each column's contact pixel, and the contact-depth error at that pixel
                Kf = pipe.rig[cam].K
                Tf = np.asarray(pipe.rig[cam].T_ego_cam, dtype=float)
                for c in range(W):
                    if not has[c]:
                        continue
                    uf = min(c * s + s // 2, pred.shape[1] - 1)
                    vf = min(int(last[c]) * s + s // 2, pred.shape[0] - 1)
                    zg = float(ref[vf, uf]) if ok[vf, uf] else float("nan")
                    if not np.isfinite(zg):
                        continue
                    x = (uf - Kf[0, 2]) / Kf[0, 0] * zg
                    y = (vf - Kf[1, 2]) / Kf[1, 1] * zg
                    hz = float((Tf @ np.array([x, y, zg, 1.0]))[2])
                    cls = int(sem[vf, uf])
                    key = "veh" if cls == VEH else "nonveh"
                    kind = "grounded" if grounded[c] else "floating"
                    contact_gt_h.setdefault(f"{key}.{kind}", []).append(hz)
                    if np.isfinite(contact[c]):
                        contact_err.setdefault(f"{key}.{kind}", []).append((contact[c] - zg) / zg)
                # pixel groups for vehicle GT pixels
                fl_cols = has & ~grounded
                fl_full = fl_cols[np.minimum(wc, W - 1)]
                gr_full = gcol_grounded
                for name, colmask in (("vehicle.grounded", gr_full), ("vehicle.floating", fl_full)):
                    m = ok & (sem == VEH) & colmask
                    if m.any():
                        e = (pred[m].astype(np.float64) - ref[m]) / ref[m]
                        add(name, e, np.abs(e), int(m.sum()))
                        sc_counts[name] = sc_counts.get(name, 0) + int(m.sum())
                # obstacle (non-vehicle) pixels for reference
                m = ok & np.isin(sem, [4, 5]) & (np.isfinite(pred))
                if m.any():
                    e = (pred[m].astype(np.float64) - ref[m]) / ref[m]
                    add("nonveh_obstacle", e, np.abs(e), int(m.sum()))
        per_scene[sc["scene_id"]] = sc_counts

    def summ(v):
        v = np.asarray(v, dtype=float)
        if v.size == 0:
            return {"n": 0}
        return {"n": int(v.size), "p10": float(np.percentile(v, 10)), "median": float(np.median(v)),
                "p90": float(np.percentile(v, 90))}

    result = {
        "split": a.split,
        "src": str(Path(a.src).resolve()),
        "tol_px": a.tol_px,
        "groups": {k: {"n_pixels": g["n"],
                       "signed_rel_err_median": float(np.median(np.concatenate(g["sig"]))) if g["sig"] else None,
                       "absrel_mean": float(np.mean(np.concatenate(g["ar"]))) if g["ar"] else None}
                   for k, g in groups.items()},
        "implied_floating_height_m_vehicle_columns": summ(floating_h),
        "implied_floating_height_m_nonvehicle_columns": summ(floating_h_nonveh),
        "contact_pixel_gt_height_m": {k: summ(v) for k, v in contact_gt_h.items()},
        "contact_depth_signed_rel_err_median": {k: float(np.median(v)) for k, v in contact_err.items()},
        "contact_depth_signed_rel_err_n": {k: len(v) for k, v in contact_err.items()},
        "per_scene_pixels": per_scene,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
