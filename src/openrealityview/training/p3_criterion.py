"""P3-G0 CPU loss-reduction criterion (C11b): a registered pass rule on a tiny fixed batch.

Label: CPU_SMOKE_PLUMBING_ONLY. This is an implementation sanity check (the model can fit one batch with the trainer's
loss and gradient path). It is not evidence of generalization (docs/P3_TRAINING_PROTOCOL.md section 12).

Workflow (the registration must come BEFORE the run)::

    python -m openrealityview.training.p3_criterion register --criterion runs/p3g0/criteria/CPU_LOSS_REDUCTION_CRITERION.json
    python -m openrealityview.training.p3_criterion run      --criterion ... --out runs/p3g0/criteria/run_<id>

``register`` refuses to overwrite an existing criterion file. ``run`` refuses if the config sha256 differs from the one
registered, or if the criterion file has no registration timestamp. The pass rule is fixed in the file:

    PASS iff all losses finite AND loss_final / loss_initial <= threshold,
    where loss_initial is the batch loss before any update and loss_final is the same batch's loss after N updates.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .p3_repro import REPO_ROOT, code_tree_sha256, environment_record, sha256_file, utc_now, write_json_atomic

__all__ = ["CRITERION_ID", "DEFAULT_CRITERION", "DEFAULT_CONFIG", "register", "run", "main"]

CRITERION_ID = "P3G0-CPU-LOSS-REDUCTION-v1"
DEFAULT_CRITERION = REPO_ROOT / "runs" / "p3g0" / "criteria" / "CPU_LOSS_REDUCTION_CRITERION.json"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "p3_cpu_smoke.yaml"
#: Pre-registered values. Changing any of them requires a NEW criterion file (new id), never an edit.
REGISTERED = {
    "scene": "p3_train_4101",
    "split": "p3_train",
    "frame_index": 3,
    "n_steps": 60,
    "threshold_final_over_initial": 0.5,
    "optimizer": {"name": "AdamW", "lr": 1e-3, "weight_decay": 0.0, "betas": [0.9, 0.999], "grad_clip_norm": 5.0},
    "schedule": "constant lr (no warm-up, no cosine) so that the rule does not depend on the smoke schedule",
    "seed": 0,
    "threads": 4,
    "loss": "drivable BCE (w 1) + dynamic BCE (pos_weight 4.0, w 1); ground_fov mask; no depth, no uncertainty",
    "pass_rule": "PASS iff all losses finite AND final/initial <= threshold_final_over_initial",
}


def register(path: Path, cfg_path: Path) -> Dict[str, Any]:
    if path.exists():
        raise FileExistsError(f"criterion already registered: {path} (create a new id instead of editing)")
    rec = {
        "criterion_id": CRITERION_ID,
        "label": "CPU_SMOKE_PLUMBING_ONLY",
        "registered_utc": utc_now(),
        "registered_epoch_s": int(time.time()),
        "config": str(cfg_path.relative_to(REPO_ROOT)) if cfg_path.is_relative_to(REPO_ROOT) else str(cfg_path),
        "config_sha256": sha256_file(cfg_path),
        **REGISTERED,
    }
    write_json_atomic(path, rec)
    return rec


def _load_criterion(path: Path, cfg_path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"criterion file missing (register first): {path}")
    rec = json.loads(path.read_text(encoding="utf-8"))
    if rec.get("criterion_id") != CRITERION_ID or not rec.get("registered_utc"):
        raise ValueError("criterion file is not a registered P3G0 criterion")
    if rec.get("config_sha256") != sha256_file(cfg_path):
        raise ValueError("config sha256 differs from the registered criterion (config edited after registration)")
    for k, v in REGISTERED.items():
        if rec.get(k) != v:
            raise ValueError(f"registered field {k!r} differs from the code constant (refusing to run)")
    return rec


def run(criterion_path: Path, cfg_path: Path, out_dir: Path) -> Dict[str, Any]:
    """Run the registered criterion on CPU. Returns the result dict (also written to ``out_dir``)."""
    import numpy as np
    import torch
    import yaml

    from ..datasets.p3_splits import load_p3_manifest
    from ..models.lss_bev import LSSBEV
    from .data import BevSceneSource, collate
    from .p3_data import DEFAULT_MANIFEST, open_split
    from .p3_losses import LossWeights, compute_losses
    from .p3_trainer import CPU_SMOKE_CAPS, model_call

    rec = _load_criterion(criterion_path, cfg_path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("mode") != "cpu_smoke":
        raise ValueError("criterion runs only with a cpu_smoke config")
    torch.set_num_threads(min(int(rec["threads"]), CPU_SMOKE_CAPS["max_threads"]))
    torch.manual_seed(int(rec["seed"]))
    np.random.seed(int(rec["seed"]))
    torch.use_deterministic_algorithms(True)
    manifest = load_p3_manifest(DEFAULT_MANIFEST)
    dirs = open_split(manifest, "p3_train", "train")
    scene_dir = [d for d in dirs if d.name == rec["scene"]]
    if not scene_dir:
        raise ValueError(f"scene {rec['scene']} is not in p3_train")
    src = BevSceneSource(scene_dir[0], cfg)
    sample = src.sample(int(rec["frame_index"]))
    inputs, targets, masks = collate([sample])
    x = {k: torch.as_tensor(v) for k, v in inputs.items()}
    model = LSSBEV.from_config(cfg)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(rec["optimizer"]["lr"]), weight_decay=float(rec["optimizer"]["weight_decay"]),
                            betas=tuple(rec["optimizer"]["betas"]))
    w = LossWeights()
    curve: List[Dict[str, Any]] = []
    n = int(rec["n_steps"])
    t0 = time.perf_counter()
    finite_all = True
    for step in range(n + 1):
        out = model_call(model, x)
        lo = compute_losses(out, targets, masks, None, w, device="cpu")
        val = float(lo.total.detach())
        finite_all = finite_all and bool(np.isfinite(val)) and all(
            bool(np.isfinite(float(v))) for v in lo.terms.values())
        curve.append({"step": step, "loss_total": val, **{k: float(v) for k, v in lo.terms.items()}})
        if step == n:
            break
        opt.zero_grad(set_to_none=True)
        lo.total.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=float(rec["optimizer"]["grad_clip_norm"]))
        opt.step()
    wall = time.perf_counter() - t0
    initial = curve[0]["loss_total"]
    final = curve[-1]["loss_total"]
    ratio = final / initial if initial else float("nan")
    verdict = "PASS" if (finite_all and ratio <= float(rec["threshold_final_over_initial"])) else "FAIL"
    result = {
        "criterion_id": CRITERION_ID,
        "label": "CPU_SMOKE_PLUMBING_ONLY",
        "verdict": verdict,
        "loss_initial": initial,
        "loss_final": final,
        "ratio_final_over_initial": ratio,
        "threshold": rec["threshold_final_over_initial"],
        "all_losses_finite": finite_all,
        "n_steps": n,
        "scene": rec["scene"],
        "frame_index": rec["frame_index"],
        "criterion_registered_utc": rec["registered_utc"],
        "config_sha256": rec["config_sha256"],
        "code_tree_sha256": code_tree_sha256()["sha256"],
        "wall_s": round(wall, 3),
        "observable_fraction": float(sample.masks["observable"].mean()),
        "environment": environment_record(device="cpu", torch_threads=torch.get_num_threads(), cuda_queried=False),
        "loss_curve": curve,
        "finished_utc": utc_now(),
    }
    write_json_atomic(out_dir / "CRITERION_RESULT.json", result)
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="openrealityview.training.p3_criterion")
    p.add_argument("command", choices=["register", "run"])
    p.add_argument("--criterion", default=str(DEFAULT_CRITERION))
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--out", default=None)
    args = p.parse_args(list(argv) if argv is not None else None)
    crit, cfg = Path(args.criterion), Path(args.config)
    if args.command == "register":
        rec = register(crit, cfg)
        print(f"registered {rec['criterion_id']} at {rec['registered_utc']} -> {crit}")
        return 0
    if not args.out:
        print("usage: run needs --out")
        return 2
    res = run(crit, cfg, Path(args.out))
    print(f"CRITERION {res['criterion_id']} verdict {res['verdict']} initial {res['loss_initial']:.6f} "
          f"final {res['loss_final']:.6f} ratio {res['ratio_final_over_initial']:.4f} "
          f"(threshold {res['threshold']}) wall {res['wall_s']} s  [{res['label']}]")
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
