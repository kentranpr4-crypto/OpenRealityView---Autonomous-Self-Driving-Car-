"""P26-B2 offline diagnostic (SCORING ONLY; oracle used here, never in src/).

Counts, per tune scene and frame, the GT moving vehicles inside the r16 / r25 radius (ego frame) and the pipeline's
dynamic tracks (is_dynamic) inside the same radius. Shows whether dyn recall ~ 0 is a range/target-availability
issue or a detection issue.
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
    res = {"split": a.split, "per_scene": {}}
    tot = dict(frames=0, gt_mov_r16=0, gt_mov_r25=0, gt_mov_all_bev=0, trk_dyn_r16=0, trk_dyn_r25=0, trk_dyn_all=0, trk_all=0)
    for sc in cfg["scenes"][a.split]:
        sd = Path(a.scenes_root) / split_dir / "scenes" / sc["scene_id"]
        L = ReplayInferenceLoader(sd); O = OracleTargetLoader(sd)
        pipe = CameraGeometryPipeline.from_frame_rig(L[0], spec)
        c = dict(frames=0, gt_mov_r16=0, gt_mov_r25=0, gt_mov_all_bev=0, trk_dyn_r16=0, trk_dyn_r25=0, trk_dyn_all=0, trk_all=0)
        for i in range(len(L)):
            out = pipe.process(L[i]); t = O.load(out.frame_id)
            Tew = invert(np.asarray(out.T_world_ego, float))
            c["frames"] += 1
            for act in t.actors:
                if act.class_name != "vehicle" or not act.is_dynamic:
                    continue
                p = transform_points(Tew, act.T_world_actor.matrix()[:3, 3][None])[0][:2]
                r = float(np.hypot(*p))
                if r <= 16: c["gt_mov_r16"] += 1
                if r <= 25: c["gt_mov_r25"] += 1
                if abs(p[0]) <= 30 and abs(p[1]) <= 20: c["gt_mov_all_bev"] += 1
            for tr in out.tracks:
                c["trk_all"] += 1
                if tr.is_dynamic:
                    c["trk_dyn_all"] += 1
                    r = float(np.hypot(*np.asarray(tr.center_ego[:2], float)))
                    if r <= 16: c["trk_dyn_r16"] += 1
                    if r <= 25: c["trk_dyn_r25"] += 1
        res["per_scene"][sc["scene_id"]] = c
        for k in tot: tot[k] += c[k]
    res["total"] = tot
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
