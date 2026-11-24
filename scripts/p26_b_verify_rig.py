#!/usr/bin/env python
"""P26-B: exact check that the stored calibration of every scene is the nominal rig plus the RECORDED rig jitter.

The generator (datasets/synthetic.py, ``SyntheticSimulator._perturb_rig``) perturbs each camera before the calibration
is serialised:  T_new = T_lin @ T_nom @ inv(T_BODY_OPTICAL) @ R_pert @ T_BODY_OPTICAL, with R_pert from the recorded
yaw/pitch/roll and T_lin from the recorded translation (``SCENE_PARAMS.json`` -> ``variation_record.rig_jitter``).
This script rebuilds T_new from the nominal rig YAML and the record and compares it with ``calibration.json``.
The audit's generic tolerance (scripts/p26_sim_audit.py ``extrinsics_match_rig_yaml``) cannot express this, so it is
checked here exactly. Scenes without variation must match the nominal rig.

Usage (repo root)::

    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/p26_b_verify_rig.py runs/p26/scenes/tune --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SRC = REPO / "runs" / "p26" / "frozen" / "p25_candidate" / "src"
RIG_YAML = REPO / "configs" / "cameras_6.yaml"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="dataset root (contains scenes/ and SCENE_PARAMS.json)")
    ap.add_argument("--src", default=str(DEFAULT_SRC), help="generator src (must be the one that made the data)")
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(Path(a.src).resolve()))
    import openrealityview  # noqa: E402
    from openrealityview.datasets.synthetic import make_rig  # noqa: E402
    from openrealityview.geometry.frames import T_BODY_OPTICAL, invert, make_T, rotation_from_ypr  # noqa: E402

    pkg = Path(openrealityview.__file__).resolve()
    if Path(a.src).resolve() not in pkg.parents:
        print(f"ERROR: package imported from {pkg}, not under {a.src}")
        return 3
    root = Path(a.root)
    params = json.loads((root / "SCENE_PARAMS.json").read_text(encoding="utf-8"))
    rig = make_rig(RIG_YAML)
    results = []
    worst = 0.0
    for rec in params["scenes"]:
        sid = rec["scene_id"]
        cal = json.loads((root / "scenes" / sid / "calibration.json").read_text(encoding="utf-8"))
        vrec = rec.get("variation_record")
        jit = (vrec or {}).get("rig_jitter") or {}
        per_cam = {}
        scene_worst = 0.0
        for name, cam in rig.cameras.items():
            T_nom = np.asarray(cam.T_ego_cam, dtype=float)
            if name in jit:
                ypr = jit[name]["ypr_deg"]
                xyz = jit[name]["xyz_m"]
                R_pert = make_T(rotation_from_ypr(float(ypr[0]), float(ypr[1]), float(ypr[2]), degrees=True),
                                [0.0, 0.0, 0.0])
                T_lin = make_T(np.eye(3), [float(xyz[0]), float(xyz[1]), float(xyz[2])])
                T_exp = np.asarray(T_lin @ T_nom @ invert(T_BODY_OPTICAL) @ R_pert @ T_BODY_OPTICAL, dtype=float)
            else:
                T_exp = T_nom
            T_stored = np.asarray(cal["cameras"][name]["T_ego_camera"]["T"], dtype=float)
            d = float(np.max(np.abs(T_stored - T_exp)))
            per_cam[name] = d
            scene_worst = max(scene_worst, d)
        worst = max(worst, scene_worst)
        results.append({"scene_id": sid, "jittered": bool(jit), "max_abs_diff": scene_worst,
                        "per_camera": per_cam, "pass": scene_worst <= a.tol})
        print(f"{sid}: jittered={bool(jit)} max|stored - (nominal o recorded jitter)| = {scene_worst:.3e} "
              f"{'PASS' if scene_worst <= a.tol else 'FAIL'}")
    ok = all(r["pass"] for r in results)
    print(f"VERDICT {'PASS' if ok else 'FAIL'} scenes={len(results)} tol={a.tol} worst={worst:.3e} "
          f"package={pkg}")
    if a.json:
        Path(a.json).write_text(json.dumps({"root": str(root), "tol": a.tol, "worst": worst, "pass": ok,
                                            "package": str(pkg), "scenes": results}, indent=1) + "\n",
                                encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
