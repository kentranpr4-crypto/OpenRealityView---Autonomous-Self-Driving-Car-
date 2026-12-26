#!/usr/bin/env python3
"""Export the P6 results into static data for the Showcase page (frontend/showcase.html).

Reads only finished artifacts: world-model traces (scripts/p6_make_wm_trace.py), the replayed camera images of the
scene the traces were built from (frames/<id>/rgb/*.jpg; targets/ is never opened), closed-loop episode JSONs, the
lambda sweep choice, the throttle-sensitivity tests, the run report, the GPU budget pool and, for the later versions, the gate files
of v2, v3 and v4 with the GPU ledger. Every number on the page
comes from these files; nothing is typed in by hand.

    .venv/bin/python scripts/p6_export_showcase.py            # defaults: runs/p6/p6run1_final, runs/p6/demo
    cd frontend && npm run build                               # copies public/showcase into dist/showcase

Traces: --traces holds trace_wm_orig/ and trace_wm_navfix/ for the first scene, and <scene_id>/trace_wm_*/ for more
scenes; a scene is exported once both of its traces are complete.

Output: frontend/public/showcase/data/showcase.json and frontend/public/showcase/data/cams/<scene>/<frame>_<camera>.jpg
(git-ignored; rerun the script to refresh, e.g. while the local evaluation is still adding episodes).
"""

from __future__ import annotations

import argparse
import base64
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CAMERAS = ("front", "front_left", "front_right", "rear", "rear_left", "rear_right")
SIDE_WIDTH = 320  # px; the front camera keeps its recorded size


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _round(x: Any, nd: int = 3) -> Any:
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, list):
        return [_round(v, nd) for v in x]
    if isinstance(x, dict):
        return {k: _round(v, nd) for k, v in x.items()}
    return x


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).decode("ascii")


# ------------------------------------------------------------------ traces

def export_scene(variants: List[Dict[str, Any]], out: Path) -> Dict[str, Any]:
    """One scene: a frame list shared by every variant (they must replay the same scene and frames)."""
    metas = {v["id"]: _load(Path(v["trace"]) / "trace.json") for v in variants}
    first = metas[variants[0]["id"]]
    scene = Path(first["scene"]["path"])
    n = len(first["frames"])
    for vid, m in metas.items():
        if Path(m["scene"]["path"]) != scene or len(m["frames"]) != n:
            raise SystemExit(f"trace {vid} replays a different scene or frame range than {variants[0]['id']}")
    frames: List[Dict[str, Any]] = []
    for i in range(n):
        row0 = first["frames"][i]
        f0 = _load(Path(variants[0]["trace"]) / row0["file"])
        frame: Dict[str, Any] = {
            "index": i, "frame_id": int(row0["frame_id"]), "t": _round(float(f0["sim_time_s"]), 2),
            "speed_mps": _round(float(f0["nav_speed_mps"]), 3),
            "route_xy": _round(f0.get("nav_waypoints_ego_m") or [], 2), "models": {},
        }
        for v in variants:
            tdir = Path(v["trace"])
            row = metas[v["id"]]["frames"][i]
            fr = _load(tdir / row["file"])
            if int(fr["frame_id"]) != frame["frame_id"]:
                raise SystemExit(f"{v['id']}: frame {i} is frame_id {fr['frame_id']}, expected {frame['frame_id']}")
            npz = np.load(tdir / row["npz"])
            drv, occ = npz["drivable_q"], npz["occ_class"]  # (H, rows, cols) uint8
            best = fr["best_plan"]
            frame["models"][v["id"]] = _round({
                "action": fr["chosen_action"],
                "plan_xy": best["xy"], "plan_speed": best["speed_mps"],
                "cost": best["cost"], "terms": best["terms"],
                "p_collision_max": best["collision_prob_max"], "p_offroad_max": best["offroad_prob_max"],
                "candidates": [{"xy": c["xy"], "cost": c["total_cost"]} for c in fr["candidates"]],
                "drivable": _b64(drv[0]),            # imagined drivable probability at t+dt, 0-255
                "dynamic": _b64((occ[-1] == 2).astype(np.uint8)),  # imagined dynamic cells at the last step
            }, 3)
        frames.append(frame)
    scene_id = first["scene"]["scene_id"]
    copy_cameras(scene, [f["frame_id"] for f in frames], out / "cams" / scene_id)
    probe = first["probe"]
    thr = {v["id"]: float(np.mean([f["models"][v["id"]]["action"][1] for f in frames])) for v in variants}
    return {
        "scene_id": scene_id, "split": first["scene"].get("split"),
        "summary": _round({"duration_s": frames[-1]["t"] - frames[0]["t"] + first["planner"]["dt_s"],
                           "speed_mean_mps": float(np.mean([f["speed_mps"] for f in frames])),
                           "throttle_mean": thr}, 3),
        "dt_s": first["planner"]["dt_s"], "horizon": first["planner"]["horizon"],
        "probe": {"rows": probe["rows"], "cols": probe["cols"], "cell_m": probe["cell_m"],
                  "x_range_m": probe["x_range_m"], "y_range_m": probe["y_range_m"]},
        "cameras": list(CAMERAS),
        "variants": [{
            "id": v["id"], "name": v["name"], "note": v["note"],
            "labels": {k: metas[v["id"]]["labels"].get(k) for k in (
                "view_mode", "render_mode", "trajectory_model", "data_label", "checkpoint_label",
                "checkpoint_label_effective")},
            "step": metas[v["id"]]["checkpoint"]["step"], "sha12": metas[v["id"]]["checkpoint"]["sha256"][:12],
        } for v in variants],
        "frames": frames,
    }


def copy_cameras(scene: Path, frame_ids: List[int], out: Path) -> None:
    from PIL import Image

    out.mkdir(parents=True, exist_ok=True)
    for fid in frame_ids:
        rgb = scene / "frames" / f"{fid:06d}" / "rgb"
        for cam in CAMERAS:
            dst = out / f"{fid:06d}_{cam}.jpg"
            if dst.exists():
                continue
            img = Image.open(rgb / f"{cam}.jpg")
            if cam != "front":
                img = img.resize((SIDE_WIDTH, round(img.height * SIDE_WIDTH / img.width)), Image.LANCZOS)
            img.convert("RGB").save(dst, quality=82, optimize=True)


def find_scenes(traces: Path, ids: List[str]) -> List[Path]:
    """Trace roots holding one complete trace per variant: ``traces`` itself (first scene) and ``traces/<scene>/``."""
    roots = [traces] + sorted(d for d in traces.iterdir() if d.is_dir() and not d.name.startswith("trace_"))
    return [r for r in roots if all((r / f"trace_wm_{i}" / "trace.json").is_file() for i in ids)]


def export_drive(traces: Path, variants: List[Dict[str, Any]], out: Path) -> Dict[str, Any]:
    scenes = []
    for root in find_scenes(traces, [v["id"] for v in variants]):
        scenes.append(export_scene([{**v, "trace": root / f"trace_wm_{v['id']}"} for v in variants], out))
    if not scenes:
        raise SystemExit(f"no complete trace pair under {traces}")
    first = scenes[0]
    shared = {k: first[k] for k in ("dt_s", "horizon", "probe", "cameras", "variants")}
    for sc in scenes:
        if sc["probe"] != shared["probe"] or [v["sha12"] for v in sc["variants"]] != [v["sha12"] for v in shared["variants"]]:
            raise SystemExit(f"{sc['scene_id']}: traces were built from other checkpoints or another probe grid")
        for k in shared:
            sc.pop(k)
    return {**shared, "scenes": scenes}


# ------------------------------------------------------------------ closed loop

def summarize_episodes(ep_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Per policy: n, route completion (median, mean), collision / off-road / timeout rates, median distance."""
    by: Dict[str, List[dict]] = {}
    for p in sorted(ep_dir.glob("*.json")):
        try:
            e = _load(p)
        except (OSError, ValueError):
            continue
        if e.get("error"):
            continue
        by.setdefault(str(e.get("policy")), []).append(e)
    out = {}
    for pol, eps in by.items():
        rc = [float(e["route_completion"]) for e in eps]
        out[pol] = _round({
            "n": len(eps), "rc_median": statistics.median(rc), "rc_mean": statistics.fmean(rc),
            "collision": sum(bool(e.get("collision")) for e in eps) / len(eps),
            "offroad": sum(bool(e.get("offroad")) for e in eps) / len(eps),
            "dist_median_m": statistics.median(float(e.get("distance_m") or 0.0) for e in eps),
            "label": eps[0].get("label"), "split": eps[0].get("split"),
            "seeds": [min(int(e["seed"]) for e in eps), max(int(e["seed"]) for e in eps)],
        }, 3)
    return out


CLOSED_LOOP = [
    # (group id, title, directory relative to the final root, policies to keep -> display name)
    ("test_box", "Held-out test maps, 10 seeds (pre-registered models, RTX 4090 box)",
     "OpenRealityView_P6_Closed/runs/p6/p6run1/eval/s0", {"bc": "BC", "wm": "JEPA WM (pre-registered)"}),
    ("test_box_nosafety", "", "OpenRealityView_P6_Closed/runs/p6/p6run1/eval/wm_nosafety_s0",
     {"wm": "JEPA WM, safety costs off"}),
    ("val_fix", "Validation maps, 10 seeds (exploratory fixes after the test result)",
     "p6_navfix/eval_val/bc", {"bc": "BC"}),
    ("val_fix", "", "p6_navfix/eval_val/wm", {"wm": "WM nav-fix"}),
    ("val_fix", "", "p6_navfix/eval_val/wm_prior1.0", {"wm": "WM nav-fix + BC prior 1.0"}),
    ("val_fix", "", "p6_navfix/eval_val/wm_prior0.3", {"wm": "WM nav-fix + BC prior 0.3"}),
    ("val_fix", "", "p6_navfix_h10/eval_val/wm", {"wm": "WM nav-fix, H=10"}),
    ("val_fix", "", "p6_navfix_h10/eval_val/wm_prior1.0", {"wm": "WM nav-fix, H=10 + prior 1.0"}),
]
LOCAL = [  # phase A on this laptop: eval_local/<group>, BC side and references, 100 held-out seeds each
    ("s0", "BC, training seed 0"), ("s1", "BC, training seed 1"), ("s2", "BC, training seed 2"),
    ("law_s0", "LAW-style (BC + latent prediction)"), ("sub300", "BC, 300 training maps"),
    ("sub100", "BC, 100 training maps"), ("vn_s0", "VN stress"), ("refs", "References"),
]
REF_NAMES = {"expert": "Expert (privileged reference)", "random": "Random actions", "constant": "Constant throttle",
             "bc": "BC"}


def export_closed_loop(root: Path) -> Dict[str, Any]:
    groups: Dict[str, Dict[str, Any]] = {}
    for gid, title, rel, keep in CLOSED_LOOP:
        g = groups.setdefault(gid, {"id": gid, "title": title, "rows": []})
        if title:
            g["title"] = title
        d = root / rel / "episodes"
        if not d.is_dir():
            continue
        s = summarize_episodes(d)
        for pol, name in keep.items():
            if pol in s:
                g["rows"].append({"name": name, "policy": pol, **s[pol]})
    local = {"id": "test_local", "title": "Held-out test maps, 100 seeds (this laptop, Intel render; running)",
             "rows": []}
    run = root / "OpenRealityView_P6_Closed/runs/p6/p6run1/eval_local"
    for sub, title in LOCAL:
        d = run / sub / "episodes"
        if not d.is_dir():
            continue
        for pol, row in summarize_episodes(d).items():
            name = title if sub not in ("refs", "vn_s0") else f"{title}: {REF_NAMES.get(pol, pol)}"
            local["rows"].append({"name": name, "group": sub, "policy": pol, **row})
    groups["test_local"] = local
    return {"groups": list(groups.values())}


# ------------------------------------------------------------------ model studies

def export_studies(root: Path) -> Dict[str, Any]:
    run = root / "OpenRealityView_P6_Closed/runs/p6/p6run1"
    out: Dict[str, Any] = {}
    sens = []
    for name, path in (("Pre-registered WM", root / "action_sensitivity.json"),
                       ("WM nav-fix", root / "p6_navfix/action_sensitivity.json")):
        if path.is_file():
            d = _load(path)
            pts = sorted((float(k), v["all"]["progress_m_per_step"]) for k, v in d["by_throttle"].items())
            sens.append({"name": name, "points": _round(pts, 3), "n_states": d.get("n_states")})
    out["throttle_sensitivity"] = sens
    lam = run / "lambda_choice.json"
    if lam.is_file():
        d = _load(lam)
        out["lambda_sweep"] = {
            "chosen": d.get("lambda_sigreg"), "rule_choice": d.get("original_choice"), "status": d.get("status"),
            "points": _round([{
                "lambda": c["lambda_sigreg"], "effective_rank": c["val_z_effective_rank"],
                "rel_pred_error": c["val_pred"] / max(c["val_z_mean_std"], 1e-9) ** 2,
                "z_mean_std": c["val_z_mean_std"], "passes_collapse_gate": c["passes_collapse_gate"],
            } for c in d["candidates"]], 4),
        }
    rep = run / "report.json"
    if rep.is_file():
        out["report"] = _load(rep)
    pool = next(iter(sorted((root / "OpenRealityView_P6_Closed/runs/p6/budget").glob("pool_*.json"))), None)
    if pool is not None:
        d = _load(pool)
        used_s = sum(float(e.get("charged_s") or 0.0) for e in d.get("entries", []))
        out["gpu_budget"] = _round({"used_h": used_s / 3600.0, "cap_h": float(d["cap_h"]),
                                    "entries": len(d.get("entries", []))}, 2)
    return out


def export_versions(p6: Path) -> Optional[Dict[str, Any]]:
    """v2 to v4: driving of v2 (gate 3), offline check of v3 and v4 on the same drives (gate 1 of v4), GPU hours. None without the files."""
    files = {"drive": p6 / "v2/drive/gate3.json", "v3": p6 / "v3/runs/wm_v3_s0/gate1.json", "v4": p6 / "v4/runs/wm_v4_s0/gate1.json",
             "fit": p6 / "v4/runs/wm_v4_s0/fit_check.json", "ledger": p6 / "v2/gpu_ledger.tsv"}
    if not all(f.is_file() for f in files.values()):
        return None
    drive, v3, v4, fit = (_load(files[k]) for k in ("drive", "v3", "v4", "fit"))
    keep = ("n", "rc", "incident", "collision", "offroad")
    calls = {}
    for name in ("wm_v3_s0", "wm_v4_s0"):
        d = fit[f"{name}/gate1_drives"]
        own, brake = (d["pre10_own_course"], d["pre5_own_course"]), [d[k] for k in ("pre10_brake", "pre10_mild", "pre5_brake", "pre5_mild")]
        calls[name] = {"danger_seen": sum(r["incident"] - r["incident_missed"] for r in own), "dangers": sum(r["incident"] for r in own),
                       "false_alarms": sum(r["safe_called_incident"] for r in brake), "safe_brakes": sum(r["safe"] for r in brake)}
    hours = sum(float(line.split("\t")[3]) for line in files["ledger"].read_text(encoding="utf-8").splitlines() if line.strip()) / 3600.0
    return _round({
        "v2_drive": {"wm": {k: drive["rows"]["wm_p10_u0"][k] for k in keep}, "bc": {k: drive["bc"][k] for k in keep}},
        "need": v4["criteria"]["b_order_auroc"]["min"], "drives": v4["drives"],
        "v3_own_gate": v3["criteria"]["b_order_auroc"]["value"],
        "same_drives": {n: {"auroc": d["auroc"], "interval": d["interval"]} for n, d in
                        (("wm_v3_s0", v4["wm_v3_s0"]["planner_states"]), ("wm_v4_s0", v4["parts"]["planner_states"]))},
        "calls": calls, "local_gpu_h": hours,
    }, 3)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=REPO / "runs/p6/p6run1_final", help="unpacked final_p6run1.tar.gz")
    ap.add_argument("--traces", type=Path, default=REPO / "runs/p6/demo")
    ap.add_argument("--p6", type=Path, default=REPO / "runs/p6", help="holds v2/, v3/ and v4/")
    ap.add_argument("--out", type=Path, default=REPO / "frontend/public/showcase/data")
    args = ap.parse_args(argv)
    variants = [
        {"id": "orig", "name": "Pre-registered WM",
         "note": "trained with the logged future nav (incl. ego speed); the planner holds today's nav fixed"},
        {"id": "navfix", "name": "Nav-fix WM",
         "note": "retrained with the current nav held fixed, as the planner uses it (exploratory, after the test result)"},
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    data = {
        "format": "orv-p6-showcase-1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "drive": export_drive(args.traces, variants, args.out),
        "closed_loop": export_closed_loop(args.root),
        "studies": export_studies(args.root),
        "versions": export_versions(args.p6),
    }
    (args.out / "showcase.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    size = (args.out / "showcase.json").stat().st_size
    n_rows = sum(len(g["rows"]) for g in data["closed_loop"]["groups"])
    scenes = ", ".join(f"{sc['scene_id']} ({len(sc['frames'])} frames)" for sc in data["drive"]["scenes"])
    print(f"wrote {args.out / 'showcase.json'} ({size / 1e6:.2f} MB): {scenes}; {n_rows} closed-loop rows, "
          f"cams in {args.out / 'cams'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
