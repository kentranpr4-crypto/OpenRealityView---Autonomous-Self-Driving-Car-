#!/usr/bin/env python3
"""P26 CPU overfit sanity check (tiny batch, few steps). NOT training, NOT the gated entry points.

Pre-registration protocol (the criterion is fixed BEFORE any run):
  1. ``--register-only`` writes runs/p26/ml/OVERFIT_CRITERION.json from the PREREG constants below (with a UTC
     timestamp and the sha256 of the file). It refuses to overwrite an existing file.
  2. A normal run loads that file, refuses if its content differs from PREREG (any edit after registration is
     detected), prints its sha256, runs the 200-step CPU loop, and decides PASS/FAIL against the registered rule.
  The decision is never altered after the run; a FAIL is reported as FAIL.

Two registered criteria (chosen with --criterion):
  v1 (runs/p26/ml/OVERFIT_CRITERION.json): loss mask = LIFT-REACHABLE cells. Registered and run first.
  v2 (runs/p26/ml/OVERFIT_CRITERION_v2.json): loss mask = GROUND-FOV cells (the loader default). Registered after
     docs/logs/p26_c_lift_alias_check.log showed the lift-reachable mask covers 27 % of cells against 98 % by an
     independent ground-FOV projection. Everything else is identical to v1.

Refusals (exit 3, nothing is run): CUDA_VISIBLE_DEVICES not exactly empty (or unset); torch.cuda.is_available();
the criterion file missing (run --register-only first) or edited.

    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/p26_overfit_cpu.py --criterion v1 --register-only
    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/p26_overfit_cpu.py --criterion v1
    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/p26_overfit_cpu.py --criterion v2 --register-only
    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/p26_overfit_cpu.py --criterion v2

Exit codes: 0 run completed (see the PASS/FAIL line) | 3 refused | 4 criterion file missing/edited | 1 error.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ML_DIR = REPO / "runs" / "p26" / "ml"
CRITERION_PATHS = {"v1": ML_DIR / "OVERFIT_CRITERION.json", "v2": ML_DIR / "OVERFIT_CRITERION_v2.json"}
OUT_PATHS = {"v1": ("overfit_loss.json", "overfit_loss.csv"), "v2": ("overfit_loss_v2.json", "overfit_loss_v2.csv")}
BASE_CONFIG = REPO / "configs" / "train_bev.yaml"
SCENE = REPO / "examples" / "fixture" / "scenes" / "scene_0000"

EXIT_OK, EXIT_ERROR, EXIT_REFUSED, EXIT_CRITERION = 0, 1, 3, 4

#: PRE-REGISTERED criterion. Changing any value after the registration file exists makes the run refuse.
PREREG = {
    "criterion_id": "P26-OVERFIT-CPU-v1",
    "label": "SYNTHETIC_FIXTURE; implementation sanity check; NOT evidence of generalization",
    "data": {"scene": "examples/fixture/scenes/scene_0000", "frame_indices": [5, 12],
             "description": "fixed batch of 2 samples, the same 2 every step; fixture is legacy synthetic data"},
    "config": {"base": "configs/train_bev.yaml", "base_sha256": "c6ccc596b4a851b5b4cc6b6aaaede60066b5b872d16f0a1daeaa78bf0fee9ae1",
               "overrides": {"data.image_hw": [72, 128], "data.temporal_frames": 2},
               "grid": "unchanged (0.25 m, 240x160)"},
    "model": {"class": "openrealityview.models.lss_bev.LSSBEV", "init_seed": 0, "mode": "train (BatchNorm batch stats)"},
    "optimizer": {"name": "AdamW", "lr": 1e-3, "weight_decay": 0.0, "betas": [0.9, 0.999], "grad_clip_norm": 5.0},
    "loss": {"terms": "drivable BCE (w 1) + dynamic BCE (pos_weight 4.0, w 1)",
             "mask": "observable cells only (calibration-derived)", "unsupervised_heads": "semantic, uncertainty"},
    "steps": 200,
    "step_definition": "loss_k = loss of the forward pass at step k, before the optimizer update of step k; k = 0..199",
    "threads": 4,
    "seed": 0,
    "pass_rule": {
        "all_losses_finite": True,
        "loss_final_over_loss_initial_max": 0.30,
        "drivable_iou_observed_final_min": 0.80,
        "wall_seconds_max": 600,
        "combination": "PASS iff ALL conditions hold; otherwise FAIL",
    },
}


#: v2 = v1 with the loss mask replaced. Only the mask definition and its mode differ.
PREREG_V2 = copy.deepcopy(PREREG)
PREREG_V2["criterion_id"] = "P26-OVERFIT-CPU-v2"
PREREG_V2["loss"]["mask"] = ("observable = ground-FOV coverage: BEV cell centre at ego z=0 inside >=1 camera image "
                             "with depth in [1, 60] m (calibration only)")
PREREG_V2["loss"]["mask_mode"] = "ground_fov"
PREREG_V2["supersedes_mask_of"] = "P26-OVERFIT-CPU-v1 (lift_reachable, aliased; see docs/logs/p26_c_lift_alias_check.log)"
PREREG_BY_ID = {"v1": PREREG, "v2": PREREG_V2}
#: The v1 mask mode is NOT stored in the v1 registration file (kept byte-identical); it is recorded here.
MASK_MODE_V1 = "lift_reachable"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _refuse(msg: str) -> int:
    print(f"REFUSED: {msg}")
    return EXIT_REFUSED


def _preflight() -> str | None:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd != "":
        return f"CUDA_VISIBLE_DEVICES must be exactly empty for this CPU-only check (got {cvd!r})"
    base_sha = _sha256(BASE_CONFIG)
    if base_sha != PREREG["config"]["base_sha256"]:
        return f"configs/train_bev.yaml sha256 {base_sha} != registered {PREREG['config']['base_sha256']}"
    return None


def _register(cid: str) -> int:
    crit_path = CRITERION_PATHS[cid]
    if crit_path.exists():
        print(f"criterion already registered: {crit_path}")
        print(f"sha256 {_sha256(crit_path)}")
        return EXIT_OK
    crit_path.parent.mkdir(parents=True, exist_ok=True)
    rec = copy.deepcopy(PREREG_BY_ID[cid])
    rec["registered_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rec["registered_by"] = "scripts/p26_overfit_cpu.py --register-only"
    crit_path.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"registered: {crit_path.relative_to(REPO)}")
    print(f"registered_utc: {rec['registered_utc']}")
    print(f"criterion sha256: {_sha256(crit_path)}")
    return EXIT_OK


def _load_registered(cid: str) -> tuple:
    crit_path = CRITERION_PATHS[cid]
    if not crit_path.exists():
        raise FileNotFoundError("criterion not registered; run with --register-only first")
    rec = json.loads(crit_path.read_text(encoding="utf-8"))
    body = {k: v for k, v in rec.items() if k not in ("registered_utc", "registered_by")}
    if json.loads(json.dumps(PREREG_BY_ID[cid])) != body:
        raise ValueError("OVERFIT_CRITERION.json differs from the PREREG constants in this script (edited?)")
    return rec, _sha256(crit_path)


def _run(cid: str) -> int:
    reg = PREREG_BY_ID[cid]
    mask_mode = MASK_MODE_V1 if cid == "v1" else reg["loss"]["mask_mode"]
    out_json, out_csv = (ML_DIR / OUT_PATHS[cid][0], ML_DIR / OUT_PATHS[cid][1])
    sys.path.insert(0, str(REPO / "src"))
    os.environ.setdefault("OMP_NUM_THREADS", str(reg["threads"]))
    import numpy as np
    import torch
    import yaml

    if torch.cuda.is_available():
        return _refuse("torch.cuda.is_available() is True")
    torch.set_num_threads(reg["threads"])
    from openrealityview.training import baseline as BL
    from openrealityview.training import data as D
    from openrealityview.models.lss_bev import LSSBEV

    rec, crit_sha = _load_registered(cid)
    print(f"criterion {rec['criterion_id']} sha256 {crit_sha} registered {rec['registered_utc']}")
    print(f"torch {torch.__version__} cuda_available={torch.cuda.is_available()} threads={torch.get_num_threads()} "
          f"CUDA_VISIBLE_DEVICES='{os.environ.get('CUDA_VISIBLE_DEVICES')}'")

    base = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))
    cfg = D.tiny_config(base)
    src = D.BevSceneSource(SCENE, cfg, observable_mode=mask_mode)
    inputs, targets, masks = D.collate([src.sample(i) for i in reg["data"]["frame_indices"]])
    x = {k: torch.as_tensor(v) for k, v in inputs.items()}
    prior = BL.prior_reference_loss(targets, masks, dynamic_pos_weight=4.0)

    torch.manual_seed(reg["seed"])
    model = LSSBEV.from_config(cfg).train()
    opt = torch.optim.AdamW(model.parameters(), lr=reg["optimizer"]["lr"],
                            weight_decay=reg["optimizer"]["weight_decay"],
                            betas=tuple(reg["optimizer"]["betas"]))
    rows = []
    t_start = time.perf_counter()
    for step in range(reg["steps"]):
        t0 = time.perf_counter()
        out = BL.model_forward(model, x)                          # inputs only
        loss = BL.bev_loss(out, targets, masks, dynamic_pos_weight=4.0)   # targets/masks: loss only
        total = loss["total"]
        iou = []
        with torch.no_grad():
            for b in range(out["drivable"].shape[0]):
                iou.append(BL.observed_drivable_iou(out["drivable"][b, 0].detach().numpy(),
                                                   targets["drivable"][b], masks["observable"][b]))
        row = {"step": step, "total": float(total.detach()), "drivable_bce": float(loss["drivable_bce"].detach()),
               "dynamic_bce": float(loss["dynamic_bce"].detach()),
               "drivable_iou_observed_mean": float(np.nanmean(iou))}
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), reg["optimizer"]["grad_clip_norm"])
        opt.step()
        row["step_seconds"] = time.perf_counter() - t0
        rows.append(row)
        if step % 20 == 0 or step == reg["steps"] - 1:
            print(f"step {step:4d} total {row['total']:.5f} drivable {row['drivable_bce']:.5f} "
                  f"dynamic {row['dynamic_bce']:.5f} iou_obs {row['drivable_iou_observed_mean']:.4f} "
                  f"({row['step_seconds']:.2f} s)", flush=True)
    wall = time.perf_counter() - t_start

    totals = [r["total"] for r in rows]
    first, last = totals[0], totals[-1]
    ratio = last / first if first > 0 else float("nan")
    finite = all(np.isfinite(v) for r in rows for k, v in r.items() if k in ("total", "drivable_bce", "dynamic_bce"))
    final_iou = rows[-1]["drivable_iou_observed_mean"]
    pr = reg["pass_rule"]
    checks = {
        "all_losses_finite": bool(finite),
        "loss_ratio_final_over_initial": {"value": ratio, "max": pr["loss_final_over_loss_initial_max"],
                                          "ok": bool(np.isfinite(ratio) and ratio <= pr["loss_final_over_loss_initial_max"])},
        "drivable_iou_observed_final": {"value": final_iou, "min": pr["drivable_iou_observed_final_min"],
                                        "ok": bool(np.isfinite(final_iou) and final_iou >= pr["drivable_iou_observed_final_min"])},
        "wall_seconds": {"value": wall, "max": pr["wall_seconds_max"], "ok": wall <= pr["wall_seconds_max"]},
    }
    passed = bool(finite and checks["loss_ratio_final_over_initial"]["ok"]
                  and checks["drivable_iou_observed_final"]["ok"] and checks["wall_seconds"]["ok"])
    verdict = "PASS" if passed else "FAIL"

    out_json.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "verdict": verdict,
        "mask_mode": mask_mode,
        "criterion_id": rec["criterion_id"],
        "criterion_sha256": crit_sha,
        "criterion_registered_utc": rec["registered_utc"],
        "run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "label": reg["label"],
        "torch": torch.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_available": bool(torch.cuda.is_available()),
        "threads": int(torch.get_num_threads()),
        "frame_ids": [int(src.reader.frame_ids[i]) for i in reg["data"]["frame_indices"]],
        "loss_initial": first, "loss_final": last, "loss_min": min(totals),
        "loss_min_step": int(np.argmin(totals)), "loss_ratio": ratio,
        "prior_reference_loss_same_batch": prior,
        "checks": checks,
        "wall_seconds_total": wall,
        "steps": rows,
    }
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"loss initial {first:.5f} final {last:.5f} min {min(totals):.5f} (step {report['loss_min_step']}) "
          f"ratio final/initial {ratio:.4f} (max {pr['loss_final_over_loss_initial_max']})")
    print(f"drivable IoU observed at final step {final_iou:.4f} (min {pr['drivable_iou_observed_final_min']})")
    print(f"prior-only reference loss on this batch: total {prior['total']:.5f}")
    print(f"wall {wall:.1f} s; wrote {out_json.relative_to(REPO)} and {out_csv.relative_to(REPO)}")
    print(f"OVERFIT RESULT vs pre-registered {rec['criterion_id']}: {verdict}")
    return EXIT_OK


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="P26 CPU overfit sanity check against a pre-registered criterion.")
    ap.add_argument("--criterion", choices=("v1", "v2"), default="v1", help="which registered criterion (default v1)")
    ap.add_argument("--register-only", action="store_true", help="write the criterion file and exit")
    args = ap.parse_args(argv)
    err = _preflight()
    if err:
        return _refuse(err)
    if args.register_only:
        return _register(args.criterion)
    try:
        return _run(args.criterion)
    except FileNotFoundError as exc:
        print(f"error: {exc}")
        return EXIT_CRITERION
    except ValueError as exc:
        if "edited" in str(exc):
            print(f"error: {exc}")
            return EXIT_CRITERION
        raise


if __name__ == "__main__":
    sys.exit(main())
