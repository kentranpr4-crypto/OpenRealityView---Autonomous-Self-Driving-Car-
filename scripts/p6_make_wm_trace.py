#!/usr/bin/env python3
"""Build an offline Reality View trace of a P6 world-model planner (OPEN_LOOP_REPLAY).

For each selected frame of one P6 scene, the checkpoint's planner is run on the RECORDED camera images and nav vector
(``policy.act``). The planner's actions are not executed: this is a replay for display. The trace records, per frame:
the chosen action, the best plan, the top-k candidate action sequences with the planner's cost and its per-term
breakdown (recomputed by ``worldmodel.introspect`` and checked against the planner's own totals), the imagined BEV
occupancy of the best plan (60 x 40 cells, 1 m, decoded by the occupancy probe), and a safety warning flag.

Inputs
    --checkpoint  P6 checkpoint (worldmodel.checkpoint.load_policy; mode must be "wm")
    --scene       one P6 scene directory (.../scenes/<scene_id>). Read ONLY through datasets/p6_replay.P6ReplayLoader,
                  which refuses targets/. Recorded actions (oracle) are not read, so no executed action is stored.

Outputs (TRACE_DIR)
    trace.json              meta: labels, checkpoint sha256, scene, planner settings, probe grid, frame index
    frames/NNNNNN.json      per frame: chosen action, best plan, top-k candidates (actions, xy, costs, terms), warning
    frames/NNNNNN.npz       per frame: occ_class (H, 60, 40) uint8, drivable_q (H, 60, 40) uint8

Labels: view_mode NEURAL_PREDICTED only for TRAINED_CHECKPOINT_LABELS, else NEURAL_UNTRAINED. Never ORACLE_DEBUG.
A GPU_RUN_APPROVED checkpoint counts as GPU_TRAINED only when <run>/run_manifest.json shows a finished run
(worldmodel_schemas.effective_checkpoint_label).
The trajectories are KINEMATIC_APPROX (a bicycle model on the actions), not model predictions.

Usage (CPU only; the script refuses any CUDA device):
    CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/p6_make_wm_trace.py \\
        --checkpoint runs/p6/smoke/wm_cpu_eval/checkpoints/last.pt \\
        --scene runs/p6/data/tiny/scenes/p6_val_01000 --out runs/p6/s2c/trace_smoke --frames 0:6 --top-k 8

Exit codes: 0 ok | 2 usage or refusal | 4 runtime error
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
_SRC = REPO / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))  # allow running from a checkout without an editable install

EXIT_OK, EXIT_USAGE, EXIT_RUNTIME = 0, 2, 4
SCRIPT_NAME = "scripts/p6_make_wm_trace.py"
ROUND = 6


def _r(x: Any) -> Any:
    """JSON-safe rounding for floats and nested lists of floats."""
    if isinstance(x, np.ndarray):
        return np.round(x.astype(np.float64), ROUND).tolist()
    if isinstance(x, (list, tuple)):
        return [_r(v) for v in x]
    if isinstance(x, dict):
        return {k: _r(v) for k, v in x.items()}
    if isinstance(x, (float, np.floating)):
        return round(float(x), ROUND)
    return x


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_frames(spec: Optional[str], n: int) -> Tuple[int, int]:
    """``a:b`` (half-open, loader indices) -> (a, b). Empty / None selects all frames."""
    if not spec:
        return 0, n
    if ":" not in spec:
        raise ValueError("--frames must look like a:b")
    lo_s, hi_s = spec.split(":", 1)
    lo = int(lo_s) if lo_s.strip() else 0
    hi = int(hi_s) if hi_s.strip() else n
    if not (0 <= lo < hi <= n):
        raise ValueError(f"--frames {spec} outside [0, {n})")
    return lo, hi


def read_control_dt(path: Path) -> float:
    """Control step = decision_repeat * physics_world_step_size from configs/p6_metadrive.yaml (0.2 s)."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    env = raw.get("env", {})
    return float(env["decision_repeat"]) * float(env["physics_world_step_size"])


def read_probe_geometry(bev_path: Path, factor: int) -> Dict[str, Any]:
    """Probe cell size and extent from configs/bev.yaml (ORV BEV grid) and the probe downsampling factor."""
    grid = (yaml.safe_load(bev_path.read_text(encoding="utf-8")) or {})["grid"]
    res = float(grid["resolution"]) * int(factor)
    x_min, x_max = float(grid["x_min"]), float(grid["x_max"])
    y_min, y_max = float(grid["y_min"]), float(grid["y_max"])
    rows = int(round((x_max - x_min) / res))
    cols = int(round((y_max - y_min) / res))
    return {"cell_m": res, "rows": rows, "cols": cols, "x_range_m": [x_min, x_max], "y_range_m": [y_min, y_max]}


def _check_device(device: str) -> None:
    if device != "cpu":
        raise ValueError("this trace builder is CPU-only; GPU use needs separate approval")


def build_trace(args: argparse.Namespace) -> int:
    import torch

    from openrealityview.datasets.p6_replay import P6ReplayLoader
    from openrealityview.server.worldmodel_schemas import (
        DATA_LABEL,
        ORACLE_INPUT_NOTE,
        RENDER_MODE,
        TRACE_JSON,
        TRAJECTORY_MODEL,
        WM_TRACE_FORMAT,
        effective_checkpoint_label,
        frame_stem,
        view_mode_for_label,
    )
    from openrealityview.worldmodel import introspect as I
    from openrealityview.worldmodel.checkpoint import load_policy

    _check_device(args.device)
    ckpt = Path(args.checkpoint)
    scene = Path(args.scene)
    out = Path(args.out)
    if not ckpt.is_file():
        print(f"REFUSED: checkpoint not found: {ckpt}", file=sys.stderr)
        return EXIT_USAGE
    if not (scene / "metadata.json").is_file():
        print(f"REFUSED: {scene} is not a scene directory (no metadata.json)", file=sys.stderr)
        return EXIT_USAGE
    if (out / TRACE_JSON).exists() and not args.force:
        print(f"REFUSED: {out / TRACE_JSON} exists (pass --force to rebuild this trace)", file=sys.stderr)
        return EXIT_USAGE

    scene_meta = json.loads((scene / "metadata.json").read_text(encoding="utf-8"))
    generator = str(scene_meta.get("generator", ""))
    if "metadrive" not in generator.lower():
        print(f"REFUSED: scene generator {generator!r} is not a P6 MetaDrive scene (label {DATA_LABEL})",
              file=sys.stderr)
        return EXIT_USAGE

    loader = P6ReplayLoader(scene)
    lo, hi = parse_frames(args.frames, len(loader))
    if not (1 <= args.top_k <= 4096):
        raise ValueError("--top-k must be in [1, 4096]")

    policy = load_policy(ckpt, device="cpu")
    if policy.mode != "wm":
        print(f"REFUSED: checkpoint mode is {policy.mode!r}; only world-model (wm) checkpoints have candidates",
              file=sys.stderr)
        return EXIT_USAGE
    planner = policy._planner
    planner.top_k = int(args.top_k)
    cfg = policy.cfg
    run_manifest_path = ckpt.resolve().parent.parent / "run_manifest.json"  # <run>/checkpoints/<name>.pt
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8")) if run_manifest_path.is_file() else None
    label_eff, label_reason = effective_checkpoint_label(policy.label, run_manifest)
    view_mode, view_reason = view_mode_for_label(label_eff)
    dt_s = read_control_dt(REPO / "configs" / "p6_metadrive.yaml")
    probe_cfg = cfg["probe"]
    geo = read_probe_geometry(REPO / "configs" / "bev.yaml", int(probe_cfg["factor"]))
    grid_hw = [int(v) for v in probe_cfg["grid_hw"]]
    if [geo["rows"], geo["cols"]] != grid_hw:
        raise RuntimeError(f"probe grid {grid_hw} does not match configs/bev.yaml at {geo['cell_m']} m: {geo}")
    horizon = int(planner.cem.horizon)
    warn_thr = float(args.warn_collision_prob)
    if not (0.0 < warn_thr < 1.0):
        raise ValueError("--warn-collision-prob must be in (0, 1)")

    if out.exists() and args.force:
        if (out / TRACE_JSON).exists():
            (out / TRACE_JSON).unlink()
        if (out / "frames").is_dir():
            shutil.rmtree(out / "frames")  # only this trace's own per-frame files
    (out / "frames").mkdir(parents=True, exist_ok=True)

    print(f"[{view_mode}] checkpoint label={policy.label!r} step={policy.meta.get('step')} frames {lo}:{hi} "
          f"of {len(loader)} top_k={args.top_k} H={horizon} dt={dt_s}s", flush=True)
    frame_rows: List[Dict[str, Any]] = []
    prev_fid: Optional[int] = None
    max_diff_all = 0.0
    occ_all_equal = True
    t_start = time.perf_counter()
    for i in range(lo, hi):
        fr = loader[i]
        fid = int(fr.frame_id)
        reset = prev_fid is None or fid != prev_fid + 1
        if reset:
            policy.reset()  # new contiguous segment: clear the latent history and the CEM stream (as at episode start)
        t0 = time.perf_counter()
        action, info = policy.act(fr.inference.images, fr.nav)
        t_act = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        z_hist = I.history_from_planner(planner)
        best_t: torch.Tensor = info["best_plan"]
        top_t: torch.Tensor = info["top_k_actions"]
        breakdown = I.candidate_breakdown(planner, z_hist, fr.nav, top_t)
        best_break = I.candidate_breakdown(planner, z_hist, fr.nav, best_t.unsqueeze(0))
        cls, drv = I.imagined_occupancy(planner, z_hist, fr.nav, best_t)
        planner_totals = info["top_k_costs"].double().numpy()
        diff = float(np.max(np.abs(breakdown["total"] - planner_totals)))
        max_diff_all = max(max_diff_all, diff)
        occ_equal = bool(np.array_equal(cls, info["imagined_occupancy"]))
        occ_all_equal = occ_all_equal and occ_equal
        drv_diff = float(np.max(np.abs(drv - info["imagined_drivable"])))
        v0 = float(fr.nav[-1])
        top_np = top_t.double().numpy()
        best_np = best_t.double().numpy()
        kin_best = I.kinematic_rollout(best_np, v0, dt_s)
        kin_top = I.kinematic_rollout(top_np, v0, dt_s)
        col_best = best_break["collision_prob"][0]
        off_best = best_break["offroad_prob"][0]
        best_cost = float(best_break["total"][0])
        chosen_index: Optional[int] = None
        for j in range(top_np.shape[0]):
            if np.allclose(top_np[j], best_np, atol=1e-6):
                chosen_index = j
                break
        candidates = []
        for j in range(top_np.shape[0]):
            candidates.append({
                "rank": j + 1,
                "actions": top_np[j],
                "xy": kin_top["xy"][j],
                "total_cost": float(breakdown["total"][j]),
                "terms": {k: float(breakdown[k][j]) for k in I.CANDIDATE_TERMS},
                "collision_prob": breakdown["collision_prob"][j],
                "offroad_prob": breakdown["offroad_prob"][j],
                "progress_step": breakdown["progress_step"][j],
                "collision_prob_max": float(breakdown["collision_prob"][j].max()),
                "offroad_prob_max": float(breakdown["offroad_prob"][j].max()),
                "is_best": bool(chosen_index == j),
            })
        warn_value = float(col_best.max())
        warning = {
            "safety_cost_high": bool(warn_value > warn_thr),
            "metric": "max over the horizon of P(collision) for the best plan",
            "value": warn_value,
            "threshold": warn_thr,
        }
        nav = np.asarray(fr.nav, dtype=np.float64)
        per_frame = {
            "trace_format": WM_TRACE_FORMAT,
            "index": i - lo,
            "loader_index": i,
            "frame_id": fid,
            "sim_time_s": float(fr.inference.sim_time_s),
            "history_reset": bool(reset),
            "nav_waypoints_ego_m": nav[:10].reshape(-1, 2),
            "nav_speed_mps": v0,
            "chosen_action": np.asarray(action, dtype=np.float64),
            "best_plan": {
                "actions": best_np,
                "xy": kin_best["xy"],
                "speed_mps": kin_best["speed"],
                "cost": best_cost,
                "terms": {k: float(best_break[k][0]) for k in I.CANDIDATE_TERMS},
                "collision_prob": col_best,
                "offroad_prob": off_best,
                "collision_prob_max": float(col_best.max()),
                "offroad_prob_max": float(off_best.max()),
            },
            "candidates": candidates,
            "chosen_index": chosen_index,
            "warning": warning,
            "verification": {
                "planner_top_k_cost_max_abs_diff": diff,
                "occupancy_equals_planner": occ_equal,
                "drivable_max_abs_diff": drv_diff,
                "note": "introspect totals re-rolled in a batch of K; planner totals come from its batch of N",
            },
            "timings_ms": {"act": t_act, "introspect": (time.perf_counter() - t1) * 1000.0},
        }
        stem = frame_stem(i - lo)
        (out / f"{stem}.json").write_text(json.dumps(_r(per_frame), indent=1), encoding="utf-8")
        np.savez_compressed(out / f"{stem}.npz", occ_class=cls.astype(np.uint8),
                            drivable_q=np.rint(np.clip(drv, 0, 1) * 255.0).astype(np.uint8))
        frame_rows.append({
            "index": i - lo, "frame_id": fid, "file": f"{stem}.json", "npz": f"{stem}.npz",
            "chosen_action": _r(np.asarray(action, dtype=np.float64)), "best_cost": round(best_cost, ROUND),
            "safety_cost_high": warning["safety_cost_high"], "history_reset": bool(reset),
        })
        prev_fid = fid
        print(f"  frame {fid:>6d}  action=({action[0]:+.3f}, {action[1]:+.3f})  best_cost={best_cost:.4f}  "
              f"col_max={warn_value:.3f}  warn={warning['safety_cost_high']}  act={t_act:.0f} ms  "
              f"|dcost|={diff:.1e}", flush=True)

    meta = {
        "trace_format": WM_TRACE_FORMAT,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "labels": {
            "view_mode": view_mode,
            "view_mode_reason": view_reason,
            "render_mode": RENDER_MODE,
            "trajectory_model": TRAJECTORY_MODEL,
            "data_label": DATA_LABEL,
            "checkpoint_label": policy.label,
            "checkpoint_label_effective": label_eff,
            "checkpoint_label_reason": label_reason,
            "oracle_input": ORACLE_INPUT_NOTE,
            "is_synthetic_fixture": False,
        },
        "checkpoint": {
            "path": str(ckpt.resolve()),
            "sha256": sha256_file(ckpt),
            "mode": policy.mode,
            "step": policy.meta.get("step"),
            "profile": policy.meta.get("profile"),
            "config_sha256": policy.meta.get("config_sha256"),
            "cache_manifest_sha256": policy.meta.get("cache_manifest_sha256"),
            "encoder": policy.meta.get("encoder", {}).get("name") if isinstance(policy.meta.get("encoder"), dict)
            else None,
        },
        "scene": {
            "path": str(scene.resolve()),
            "scene_id": scene_meta.get("scene_id", scene.name),
            "generator": generator,
            "split": scene_meta.get("split"),
            "frames_total": len(loader),
            "frame_selection": f"{lo}:{hi}",
            "frame_ids": [int(r["frame_id"]) for r in frame_rows],
        },
        "planner": {
            "horizon": horizon,
            "dt_s": dt_s,
            "top_k": int(args.top_k),
            "population": int(planner.cem.population),
            "elites": int(planner.cem.elites),
            "iterations": int(planner.cem.iterations),
            "seed": int(planner.cem.seed),
            "gamma": float(planner.cost.gamma),
            "weights": {"collision": float(planner.cost.w_collision), "offroad": float(planner.cost.w_offroad),
                        "progress": float(planner.cost.w_progress), "smooth_wm": float(planner.cost.w_smooth),
                        "smooth_cem": float(planner.cem.smooth_weight)},
            "use_collision": bool(planner.cost.use_collision),
            "use_offroad": bool(planner.cost.use_offroad),
        },
        "probe": {
            "rows": geo["rows"], "cols": geo["cols"], "cell_m": geo["cell_m"],
            "x_range_m": geo["x_range_m"], "y_range_m": geo["y_range_m"],
            "frame": "ORV ego: X forward, Y left, Z up; origin = rear-axle ground point",
            "row_axis": "row 0 = front edge (+X); row index increases toward the rear",
            "col_axis": "col 0 = left edge (+Y); col index increases toward the right",
            "classes": ["free", "static", "dynamic"],
            "drivable": "uint8 round(255 * P(drivable))",
        },
        "warning": {"metric": "max P(collision) over the horizon of the best plan", "threshold": warn_thr},
        "trajectory_model": {
            "name": TRAJECTORY_MODEL,
            "description": "kinematic bicycle model on the planner's actions (not a model prediction)",
            "start_speed_source": "nav[10] (3-D speed norm, sim/metadrive_env.py:395)",
            "steer_positive": "left (+Y)",
        },
        "summary": {
            "frames": len(frame_rows),
            "max_planner_cost_diff": max_diff_all,
            "occupancy_equals_planner_all": occ_all_equal,
            "elapsed_s": round(time.perf_counter() - t_start, 2),
            "frames_with_safety_warning": int(sum(r["safety_cost_high"] for r in frame_rows)),
        },
        "builder": {
            "script": SCRIPT_NAME,
            "argv": sys.argv[1:],
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": args.device,
        },
        "frames": frame_rows,
    }
    tmp = out / (TRACE_JSON + ".tmp")
    tmp.write_text(json.dumps(_r(meta), indent=1), encoding="utf-8")
    tmp.replace(out / TRACE_JSON)
    print(f"wrote {out / TRACE_JSON}: {len(frame_rows)} frames, max |planner cost - introspect| = "
          f"{max_diff_all:.2e}, occupancy identical to planner: {occ_all_equal}", flush=True)
    return EXIT_OK


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offline OPEN_LOOP_REPLAY trace of a P6 world-model planner.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--scene", required=True, help="one P6 scene directory (inference reads only)")
    p.add_argument("--out", required=True, help="trace output directory")
    p.add_argument("--frames", default=None, help="loader index range a:b (half-open); default all")
    p.add_argument("--top-k", type=int, default=8, dest="top_k")
    p.add_argument("--warn-collision-prob", type=float, default=0.5, dest="warn_collision_prob",
                   help="SAFETY COST HIGH when max P(collision) of the best plan exceeds this (default 0.5)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--force", action="store_true", help="rebuild an existing trace in --out (its own files only)")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    try:
        return build_trace(args)
    except (ValueError, FileNotFoundError, KeyError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_USAGE if isinstance(exc, ValueError) else EXIT_RUNTIME


if __name__ == "__main__":
    raise SystemExit(main())
