"""P26-B2 offline diagnostic (SCORING ONLY; oracle used here, never in src/).

For every obstacle stixel column (working resolution) with a vehicle GT pixel at its contact pixel, compares the
stixel contact depth with the ground-plane depth of ground-labelled pixels directly BELOW the contact (the
tyre/shadow region under the body), against the GT depth of the vehicle surface at the contact pixel.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import cv2
import numpy as np
ROOT = Path(__file__).resolve().parents[1]

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="p26_tune")
    ap.add_argument("--src", default=str(ROOT / "runs/p26/frozen/p25_candidate/src"))
    ap.add_argument("--scenes-root", default=str(ROOT / "runs/p26/scenes"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(Path(a.src).resolve()))
    import yaml
    from openrealityview.datasets.oracle_loader import OracleTargetLoader
    from openrealityview.datasets.replay import ReplayInferenceLoader
    from openrealityview.geometry import BevGridSpec
    from openrealityview.perception.depth import stixel_runs
    from openrealityview.perception.segmentation import GroundGeometry, GroundSegmenter, SEG_DEFAULTS, LABEL_OBSTACLE, LABEL_ROAD, LABEL_OTHER_GROUND
    from openrealityview.perception.pipeline import rig_params_from_frame
    cfg = yaml.safe_load((ROOT / "configs/p26_bench.yaml").read_text())
    split_dir = {"p26_tune": "tune", "p26_val": "val"}[a.split]
    VEH = 6
    rows = {k: [] for k in ("contact", "under_first", "under_lowest")}
    gt_h = []
    for sc in cfg["scenes"][a.split]:
        sd = Path(a.scenes_root) / split_dir / "scenes" / sc["scene_id"]
        L = ReplayInferenceLoader(sd); O = OracleTargetLoader(sd)
        rig = rig_params_from_frame(L[0])
        geo = GroundGeometry(rig, SEG_DEFAULTS)
        seg = GroundSegmenter(rig, SEG_DEFAULTS, geometry=geo)
        for fi in range(len(L)):
            fr = L[fi]; t = O.load(fr.frame_id)
            res = seg.segment(fr)
            for cam in rig.names:
                if cam not in ("front", "front_left", "front_right"):
                    continue
                cg = geo.cams[cam]; lab = np.asarray(res.labels[cam]); H, W = lab.shape
                ref = np.asarray(t.depth[cam], float); sem = np.asarray(t.semantic[cam])
                run, contact = stixel_runs(lab, cg.depth)
                obs = lab == LABEL_OBSTACLE; has = obs.any(0)
                last = H - 1 - np.argmax(obs[::-1], 0)
                s = geo.scale
                for c in np.nonzero(has)[0]:
                    uf = c * s + s // 2; vf = min(int(last[c]) * s + s // 2, ref.shape[0] - 1)
                    if sem[vf, uf] != VEH or not np.isfinite(ref[vf, uf]) or ref[vf, uf] > 50:
                        continue
                    zg = float(ref[vf, uf])
                    # GT height of this contact pixel (diagnostic)
                    K = rig[cam].K; T = np.asarray(rig[cam].T_ego_cam, float)
                    P = np.array([(uf - K[0, 2]) / K[0, 0] * zg, (vf - K[1, 2]) / K[1, 1] * zg, zg, 1.0])
                    gt_h.append(float((T @ P)[2]))
                    rows["contact"].append((contact[c] - zg) / zg)
                    below = np.nonzero((lab[last[c] + 1:, c] == LABEL_ROAD) | (lab[last[c] + 1:, c] == LABEL_OTHER_GROUND))[0]
                    if below.size:
                        r1 = last[c] + 1 + below[0]
                        rows["under_first"].append((cg.depth[r1, c] - zg) / zg)
                        r2 = last[c] + 1 + below[-1]
                        rows["under_lowest"].append((cg.depth[r2, c] - zg) / zg)
    out = {"split": a.split, "src": str(Path(a.src).resolve()), "n_vehicle_contact_columns": len(gt_h),
           "contact_gt_height_m": [float(np.percentile(gt_h, q)) for q in (10, 50, 90)] if gt_h else None}
    for k, v in rows.items():
        v = np.asarray(v, float); v = v[np.isfinite(v)]
        out[k] = {"n": int(v.size), "median_signed_rel_err": float(np.median(v)) if v.size else None,
                  "frac_within_10pct": float(np.mean(np.abs(v) <= 0.10)) if v.size else None}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
