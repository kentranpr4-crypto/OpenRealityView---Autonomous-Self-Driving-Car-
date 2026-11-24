"""P26-B2 offline diagnostic (SCORING ONLY; oracle used here, never in src/).

For every dynamic track inside r16 (ego frame): distance to the nearest GT moving vehicle, distance to the nearest GT
vehicle of any kind, and its speed estimate. Explains why dyn recall r16 is 0 on tune.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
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
    from openrealityview.geometry.frames import invert, transform_points
    from openrealityview.perception.pipeline import CameraGeometryPipeline
    cfg = yaml.safe_load((ROOT / "configs/p26_bench.yaml").read_text())
    split_dir = {"p26_tune": "tune", "p26_val": "val"}[a.split]
    spec = BevGridSpec.from_yaml(ROOT / "configs/bev.yaml")
    rows = []
    for sc in cfg["scenes"][a.split]:
        sd = Path(a.scenes_root) / split_dir / "scenes" / sc["scene_id"]
        L = ReplayInferenceLoader(sd); O = OracleTargetLoader(sd)
        pipe = CameraGeometryPipeline.from_frame_rig(L[0], spec)
        for i in range(len(L)):
            out = pipe.process(L[i]); t = O.load(out.frame_id)
            Tew = invert(np.asarray(out.T_world_ego, float))
            mov, veh = [], []
            for act in t.actors:
                if act.class_name != "vehicle":
                    continue
                p = np.asarray(transform_points(Tew, act.T_world_actor.matrix()[:3, 3][None])[0][:2], float)
                veh.append(p)
                if act.is_dynamic:
                    mov.append(p)
            for tr in out.tracks:
                if not tr.is_dynamic:
                    continue
                xy = np.asarray(tr.center_ego[:2], float)
                if np.hypot(*xy) > 16:
                    continue
                dm = min([float(np.hypot(*(xy - m))) for m in mov], default=np.nan)
                dv = min([float(np.hypot(*(xy - v))) for v in veh], default=np.nan)
                rows.append({"scene": sc["scene_id"], "frame": i, "track": int(tr.track_id), "xy": xy.round(2).tolist(),
                             "d_nearest_gt_mover": round(dm, 2), "d_nearest_gt_vehicle": round(dv, 2),
                             "vel": None if getattr(tr, "velocity_mps", None) is None else np.round(np.asarray(tr.velocity_mps, float), 2).tolist()})
    dm = np.array([r["d_nearest_gt_mover"] for r in rows], float)
    dv = np.array([r["d_nearest_gt_vehicle"] for r in rows], float)
    out = {"n_dyn_tracks_r16": len(rows),
           "median_d_nearest_gt_mover": float(np.nanmedian(dm)) if rows else None,
           "median_d_nearest_gt_vehicle": float(np.nanmedian(dv)) if rows else None,
           "frac_within_4m_of_any_gt_vehicle": float(np.mean(dv <= 4.0)) if rows else None,
           "rows": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=2))
    for r in rows[:30]:
        print(r)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
