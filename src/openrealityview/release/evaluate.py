"""P3-G2 post-training evaluation: ``python -m openrealityview.release.evaluate``.

Called by the orchestrator stage ``evaluate`` (``training.p3_release_run``), which OPENS AND CLOSES the budget-ledger
segment itself. This module never writes ``budget/ledger.json`` and never touches the approval token.

What it does (full mode, label GPU_FULL on cuda, or CPU_MINI_DEV_ONLY on cpu)::

    1. loads checkpoints/best.pt through ``training.p3_checkpoint.load_checkpoint`` (sidecar sha256 first, then
       weights_only), checks its label, its config sha256 (or a stored budget-cap-only variant) and its split manifest
    2. verifies the validation scenes against DATA_LOCK (``p3_data.dataset_hash``, require_lock=True)
    3. evaluates best.pt on p3_val ONLY (``p3_data.open_split(..., "val")``): model.eval(), torch.no_grad, every scored
       frame, the same loss, targets and metric calls as the trainer's ``_evaluate``
    4. reports two SEPARATE mask tables: ``observable`` (the trainer's selection mask) and ``eval_cells`` (the reference
       protocol cells, taken from the reference artifacts of the same frames)
    5. compares with the camera-geometry reference only when the frame set is identical (``reference.score_learned`` and
       ``reference.comparison_report``, paired cluster bootstrap, 2000 resamples, seed 2026)
    6. writes metrics/final_validation.json, metrics/per_scene.json, metrics/evaluate_record.json, figures/*.png and
       REPORT.md into the run directory

``--report-only`` builds a PARTIAL report from the logs and CSVs of an interrupted, budget-stopped or failed run. It
imports no torch, runs no model and needs no approval. ``--report-only`` writes the loss and IoU curves only.

Approval (P3-G2-FIX D2): a CUDA evaluation (device cuda, not --report-only) requires the SAME approval as the trainer:
``gate.check_gpu_approval(scope="train_bev", config, flag_present=--approve-gpu)`` with the token and the approval file
from the environment (ORV_GPU_APPROVAL_TOKEN / ORV_GPU_APPROVAL_FILE, set by ``approval exec``). It is checked BEFORE any
CUDA call and refused with exit 3 (a REFUSED report is written). The CPU path is only ever the CPU_MINI_DEV_ONLY
developer label (the label/device rule rejects GPU_FULL on cpu) and runs no GPU.

Exit codes (the same table is in ``EXIT_CODES``)::

    0  ok: the evaluation completed and REPORT.md was written. A failure analysis (IoU zero or NaN) is still exit 0:
       the report says NO SUCCESS CLAIM. A reference comparison REFUSED because the frame sets differ is exit 0.
       --report-only: partial report written.
    1  unexpected error (traceback)
    2  usage: bad flags, missing run directory or config, label/device/run-directory mismatch
    3  refused: best.pt missing or unverifiable (sidecar, schema, label, config, split manifest), validation scenes
       fail DATA_LOCK, split policy, or the GPU approval gate refused a CUDA evaluation (no --approve-gpu, no token,
       approval file missing, scope or config sha256 mismatch). A PARTIAL or REFUSED report is written where possible.
    4  reference artifacts missing or failing verification, or the learned targets differ from the reference
       (comparison REFUSED; the rest of the report is still written)
    5  no usable CUDA for device cuda (no silent CPU fallback)
    6  CUDA out of memory during the validation pass (no retry)
    7  non-finite model output or loss on a validation frame (no report of success is written)

The holdout (p3_holdout) and p26_test are never opened: the only split this module asks for is ``p3_val``, purpose val.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import yaml

from ..training.p3_repro import REPO_ROOT, code_tree_sha256, sha256_file, utc_now, write_json_atomic
from . import figures as FG
from . import report as RP
from . import reference as REF

__all__ = ["main", "EXIT_CODES", "LABEL_FULL", "LABEL_MINI", "PROVENANCE_LABEL", "EvalStop"]

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_REFUSED, EXIT_REFERENCE = 0, 1, 2, 3, 4
EXIT_NO_CUDA, EXIT_OOM, EXIT_NONFINITE = 5, 6, 7
EXIT_CODES: Dict[int, str] = {
    0: "ok (report written; failure analysis or refused comparison is still exit 0 and is stated in the report)",
    1: "unexpected error", 2: "usage or configuration error", 3: "refused (checkpoint, split or data integrity)",
    4: "reference artifacts missing, failing verification, or targets differ from the reference",
    5: "no usable CUDA", 6: "CUDA out of memory", 7: "non-finite model output or loss",
}

LABEL_FULL = "GPU_FULL"
LABEL_MINI = "CPU_MINI_DEV_ONLY"
DEVICE_OF_LABEL = {LABEL_FULL: "cuda", LABEL_MINI: "cpu"}
MINI_DIR_PREFIX = "cpu-mini_"
PROVENANCE_LABEL = "PROCEDURAL_SYNTHETIC_OPENREALITYVIEW"
SPLIT_NAME = "p3_val"
PROB_THRESHOLD = 0.5
WARMUP_FORWARDS = 1
FIGURE_FRAMES = 3
REPRO_TOL_CPU = 1e-6
REPRO_TOL_CUDA = 1e-4
GB = 1024.0 ** 3
SCHEMA_FINAL = "p3_final_validation/1"
SCHEMA_PER_SCENE = "p3_final_per_scene/1"
SCHEMA_RECORD = "p3_evaluate_record/1"
GATE_SCOPE = "train_bev"          # the trainer's scope: the same approval covers the evaluation of its checkpoint


class EvalStop(Exception):
    """A controlled stop: exit code, status word and reason. The report has already been written by the time it is raised."""

    def __init__(self, code: int, status: str, reason: str):
        self.code, self.status, self.reason = int(code), status, reason
        super().__init__(f"{status} (exit {code}): {reason}")


# ============================================================================================== small helpers

def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict):
                out.append(rec)
    return out


def _num(v: Any) -> Any:
    if v is None:
        return None
    s = str(v).strip()
    if s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return s


def _read_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as fh:
        return [{k: (v if k in ("label", "device") else _num(v)) for k, v in row.items()}
                for row in csv.DictReader(fh)]


def _fin(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _ratio(a: float, b: float) -> float:
    return float(a) / float(b) if b else float("nan")


def _mean(vals: Sequence[float]) -> float:
    fin = [float(v) for v in vals if _fin(v)]
    return float(np.mean(fin)) if fin else float("nan")


def _gb(v: float) -> float:
    return round(float(v) / GB, 4)


# ============================================================================================== CLI

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="openrealityview.release.evaluate",
                                description="P3-G2 post-training evaluation of best.pt on p3_val (or a partial report).")
    p.add_argument("--run-dir", required=True, help="outputs/<run_id> (or outputs/cpu-mini_<run_id>)")
    p.add_argument("--config", default="config/p3_full.yaml", help="P3 full config, relative to --root")
    p.add_argument("--root", default=None, help="release root (default: the root of this package)")
    p.add_argument("--device", choices=["cuda", "cpu"], help="default: from the label")
    p.add_argument("--label", choices=sorted(DEVICE_OF_LABEL), help="GPU_FULL or CPU_MINI_DEV_ONLY")
    p.add_argument("--run-id", default=None, help="run identifier (checked against the run directory name)")
    p.add_argument("--report-only", action="store_true",
                   help="PARTIAL report from logs and CSVs only; no model, no torch, no approval")
    p.add_argument("--approve-gpu", action="store_true",
                   help="required for a CUDA evaluation: feeds the approval gate (scope train_bev); never bypasses it")
    p.add_argument("--reference-dir", default=None,
                   help="camera-geometry reference artifacts (default: <root>/manifests/geometric_reference)")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw = list(argv) if argv is not None else list(sys.argv[1:])
    try:
        args = build_parser().parse_args(raw)
    except SystemExit as exc:
        return EXIT_OK if exc.code in (0, None) else EXIT_USAGE
    try:
        return _run(args)
    except EvalStop as stop:
        print(f"[evaluate] {stop.status} (exit {stop.code}): {stop.reason}", flush=True)
        return stop.code
    except Exception:  # noqa: BLE001 - unexpected: show the traceback, report exit 1
        traceback.print_exc()
        print("[evaluate] FAILED_UNEXPECTED (exit 1)", flush=True)
        return EXIT_ERROR


def _usage(msg: str) -> EvalStop:
    return EvalStop(EXIT_USAGE, "USAGE", msg)


def _resolve_label(args: argparse.Namespace, status: Mapping[str, Any], run_dir: Path) -> str:
    run_label = status.get("label")
    label = args.label or run_label
    if not label:
        raise _usage("--label is required (no label in status.json to read)")
    if label not in DEVICE_OF_LABEL:
        raise _usage(f"unknown label {label!r}")
    if run_label and run_label != label:
        raise _usage(f"label {label!r} does not match the run's status.json label {run_label!r}")
    is_mini_dir = run_dir.name.startswith(MINI_DIR_PREFIX)
    if label == LABEL_MINI and not is_mini_dir:
        raise _usage("CPU_MINI_DEV_ONLY needs a cpu-mini_<run_id> directory")
    if label == LABEL_FULL and is_mini_dir:
        raise _usage("GPU_FULL cannot evaluate a cpu-mini_ directory")
    return label


def _resolve_device(args: argparse.Namespace, label: str) -> str:
    want = DEVICE_OF_LABEL[label]
    if args.device and args.device != want:
        raise _usage(f"label {label} requires device {want}, got {args.device}")
    return want


def _release_rel(path: Path, root: Path) -> str:
    """``path`` relative to the release root (POSIX). Host paths never go into a shipped report (D8)."""
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix() or "."
    except ValueError:
        return "<outside release root>/" + Path(path).name


def _require_gpu_approval(args: argparse.Namespace, root: Path) -> Optional[str]:
    """D2: None when the trainer's gate approves this CUDA evaluation, else the gate's reasons (never the token)."""
    from ..training.gate import check_gpu_approval

    decision = check_gpu_approval(scope=GATE_SCOPE, config_path=_cfg_path(root, args.config),
                                  flag_present=bool(getattr(args, "approve_gpu", False)))
    if decision.approved:
        return None
    return "GPU approval gate refused the CUDA evaluation: " + "; ".join(decision.reasons)


def _cfg_path(root: Path, arg: str) -> Path:
    p = Path(arg)
    return p if p.is_absolute() else root / p


# ============================================================================================== run logs (no torch)

def _log_sections(run_dir: Path, root: Path, label: str) -> Dict[str, Any]:
    st = _read_json(run_dir / "status.json") or {}
    man = _read_json(run_dir / "manifest.json") or {}
    led = _read_json(run_dir / "budget" / "ledger.json") or {}
    smoke = _read_json(run_dir / "smoke" / "SMOKE_RESULT.json") or {}
    train_rows = _read_csv(run_dir / "metrics" / "train.csv")
    val_rows = _read_csv(run_dir / "metrics" / "validation.csv")
    tlog = _read_jsonl(run_dir / "train_log.jsonl")
    trainer_per_scene = _read_json(run_dir / "metrics" / "per_scene.json")
    segs = led.get("segments", []) or []

    def seg_sum(kind: str) -> float:
        return round(sum(float(s.get("elapsed_s") or 0.0) for s in segs
                         if s.get("kind") == kind and s.get("status") != "OPEN"), 3)

    training = {
        "ledger_status": led.get("status"), "cap_s": (led.get("cap") or {}).get("effective_s"),
        "spent_s": round(sum(float(s.get("elapsed_s") or 0.0) for s in segs if s.get("status") != "OPEN"), 3),
        "smoke_s": seg_sum("smoke"), "train_s": seg_sum("train"), "evaluate_prior_s": seg_sum("evaluate"),
        "segments": [{"kind": s.get("kind"), "status": s.get("status"), "elapsed_s": s.get("elapsed_s"),
                      "outcome": s.get("outcome")} for s in segs],
        "trainer_elapsed_s": (tlog[-1].get("elapsed_s") if tlog else None),
    }
    by_epoch: Dict[int, List[float]] = {}
    last_t: Dict[int, Dict[str, List[float]]] = {}
    for r in train_rows:
        if _fin(r.get("loss_total")):
            by_epoch.setdefault(int(r["epoch"]), []).append(float(r["loss_total"]))
            last_t.setdefault(int(r["epoch"]), {"d": [], "y": []})
            if _fin(r.get("drivable_bce")):
                last_t[int(r["epoch"])]["d"].append(float(r["drivable_bce"]))
            if _fin(r.get("dynamic_bce")):
                last_t[int(r["epoch"])]["y"].append(float(r["dynamic_bce"]))
    finite_steps = [r for r in train_rows if _fin(r.get("loss_total"))]
    last_ep = max(by_epoch) if by_epoch else None
    train_loss = {
        "n_steps": len(train_rows),
        "first_step_loss": finite_steps[0]["loss_total"] if finite_steps else None,
        "last_step_loss": finite_steps[-1]["loss_total"] if finite_steps else None,
        "epoch_mean": {str(e): _mean(v) for e, v in sorted(by_epoch.items())},
        "last_epoch": last_ep,
        "last_epoch_mean": _mean(by_epoch[last_ep]) if last_ep is not None else None,
        "last_epoch_drivable_bce": _mean(last_t[last_ep]["d"]) if last_ep is not None else None,
        "last_epoch_dynamic_bce": _mean(last_t[last_ep]["y"]) if last_ep is not None else None,
    }
    reserved = [float(r["vram_reserved_gb"]) for r in tlog if _fin(r.get("vram_reserved_gb"))]
    smoke_vram = (smoke.get("checks") or {}).get("vram_measured") or {}
    vram = {
        "train_max_reserved_gb": max(reserved) if reserved else None,
        "smoke_max_reserved_gb": smoke_vram.get("max_memory_reserved_gb"),
        "smoke_status": smoke_vram.get("status"),
    }
    ck_dir = run_dir / "checkpoints"
    checkpoints = {}
    for name in ("best.pt", "last.pt"):
        side = _read_json(ck_dir / (name + ".sha256.json"))
        checkpoints[name] = {"present": (ck_dir / name).is_file(),
                             "sha256": (side or {}).get("sha256"), "step": (side or {}).get("step"),
                             "epoch": (side or {}).get("epoch")}
    approval = man.get("approval") or {}
    stop_record = None
    for name in ("STOP_RECORD.json", "OOM_RECORD.json", "FAILURE_RECORD.json"):
        r = _read_json(run_dir / name)
        if r:
            stop_record = {"file": name, "exit_code": r.get("exit_code"),
                           "reason": r.get("reason") or r.get("term") or r.get("error") or r.get("detail"),
                           "step": r.get("global_step", r.get("step_in_progress", r.get("step"))),
                           "last_checkpoint": r.get("last_checkpoint", r.get("last_good_checkpoint"))}
            break
    return {
        "stop_record": stop_record,
        "status": st, "manifest": man, "ledger": led, "smoke": smoke, "train_rows": train_rows, "val_rows": val_rows,
        "train_log": tlog, "trainer_per_scene": trainer_per_scene, "training": training, "train_loss": train_loss,
        "vram": vram, "checkpoints": checkpoints,
        "approval_file_sha256": approval.get("file_sha256"),
        "config_copy": sha256_file(run_dir / "config.yaml") if (run_dir / "config.yaml").is_file() else None,
        "dataset_train_val": (man.get("dataset") or {}).get("sha256"),
        "manifest_split_sha": (man.get("split_manifest") or {}).get("sha256"),
        "code_tree_now": code_tree_sha256()["sha256"],
        "provenance_file": _read_json(root / "manifests" / "PROVENANCE.json"),
        "reference_present": (root / "manifests" / "geometric_reference").is_dir(),
    }


def _base_record(run_dir: Path, root: Path, label: str, device: str, args: argparse.Namespace,
                 logs: Dict[str, Any]) -> Dict[str, Any]:
    st = logs["status"]
    cks = logs["checkpoints"]
    hashes = {
        "provenance label": PROVENANCE_LABEL,
        "provenance file (manifests/PROVENANCE.json)": ("present, label " + str((logs["provenance_file"] or {}).get("label")))
        if logs["provenance_file"] else "absent in this tree",
        "approval file sha256 (the token is never recorded)": logs["approval_file_sha256"],
        "training dataset sha256 (train + val, trainer)": logs["dataset_train_val"],
        "split manifest sha256 (run manifest)": logs["manifest_split_sha"],
        "code tree sha256 (evaluating code)": logs["code_tree_now"],
        "best.pt sha256 (sidecar)": cks["best.pt"]["sha256"],
        "last.pt sha256 (sidecar)": cks["last.pt"]["sha256"],
    }
    # The trainer's own outcome: the manifest's 'train-finished' entry. status.json is rewritten by every later stage
    # (evaluate included), so it is not used for the trainer status.
    finished = [e for e in (logs["manifest"].get("stage_history") or []) if e.get("stage") == "train-finished"]
    t_status = finished[-1].get("status") if finished else logs["manifest"].get("status", st.get("status", "NO_STATUS"))
    t_exit = finished[-1].get("exit_code") if finished else logs["manifest"].get("exit_code", st.get("exit_code"))
    trainer = {
        "stop_record": logs.get("stop_record"),
        "status": t_status, "exit_code": t_exit,
        "stop_reason": logs["manifest"].get("stop_reason", st.get("stop_reason")),
        "global_step": st.get("global_step"), "epoch": st.get("epoch"),
        "best_value": st.get("best_value"), "best_epoch": st.get("best_epoch"),
        "smoke_verdict": (logs["smoke"] or {}).get("verdict", "NOT_RUN"),
        "budget_status": (logs["ledger"] or {}).get("status"),
    }
    # D7: a cpu-mini report points at the EFFECTIVE config (MINI caps applied); config.yaml stays verbatim.
    if label == LABEL_MINI:
        hashes["config read by this report"] = "config_effective.yaml (CPU_MINI_DEV_ONLY; the mini caps actually applied)"
        eff = run_dir / "config_effective.yaml"
        if eff.is_file():
            hashes["config_effective.yaml sha256"] = sha256_file(eff)
    else:
        hashes["config read by this report"] = "config.yaml (verbatim copy of the GPU_FULL config)"
    return {
        "label": label, "device": device, "run_id": args.run_id or st.get("run_id") or run_dir.name,
        "run_dir": _release_rel(run_dir, root), "mode": "cpu-mini" if label == LABEL_MINI else "full",
        "report_kind": "PARTIAL", "status": "PARTIAL", "status_reason": "", "generated_utc": utc_now(),
        "trainer": trainer, "hashes": hashes, "final": None, "comparison": None, "reproduction": None,
        "latency": {"device": "NOT_MEASURED", "n": 0, "warmup": 0, "median_ms": None, "p90_ms": None},
        "vram": {"status": "NOT_MEASURED", **logs["vram"], "eval_max_allocated_gb": None,
                 "eval_max_reserved_gb": None},
        "training": logs["training"], "train_loss": logs["train_loss"],
        "history": logs["val_rows"], "failure_analysis": None, "figures": {}, "not_measured": [],
        "warnings": [],
        "_logs": logs,
    }


# ============================================================================================== figures from logs

def _log_figures(run_dir: Path, rec: Dict[str, Any]) -> None:
    logs = rec["_logs"]
    banner = FG.banner_text(rec["label"])
    fig_dir = run_dir / "figures"
    steps = [(float(r["step"]), float(r["loss_total"])) for r in logs["train_rows"] if _fin(r.get("loss_total"))]
    last_step_of = {}
    for r in logs["train_rows"]:
        if _fin(r.get("step")):
            last_step_of[int(r["epoch"])] = max(last_step_of.get(int(r["epoch"]), 0), float(r["step"]))
    vals = [(float(last_step_of[int(v["epoch"])]), float(v["val_loss"])) for v in logs["val_rows"]
            if _fin(v.get("val_loss")) and int(v["epoch"]) in last_step_of]
    out: Dict[str, str] = {}
    if steps or vals:
        FG.loss_curve(fig_dir / "loss_curve.png", step_points=steps, val_points=vals, banner=banner)
        out["loss_curve.png"] = "written (train per step, val per epoch)"
    else:
        FG.loss_curve(fig_dir / "loss_curve.png", step_points=[], val_points=[], banner=banner)
        out["loss_curve.png"] = "written with NO DATA (NOT_MEASURED)"
    ep = [float(v["epoch"]) for v in logs["val_rows"] if _fin(v.get("epoch"))]
    drv = [v.get("drv_iou_frame_mean") for v in logs["val_rows"] if _fin(v.get("epoch"))]
    dyn = [v.get("dyn_iou_frame_mean") for v in logs["val_rows"] if _fin(v.get("epoch"))]
    best = [float(v["epoch"]) for v in logs["val_rows"] if v.get("best") == 1.0]
    FG.iou_curve(fig_dir / "iou_curve.png", epochs=ep, drv=[x if _fin(x) else float("nan") for x in drv],
                 dyn=[x if _fin(x) else float("nan") for x in dyn], best_epoch=best[0] if best else None,
                 banner=banner)
    out["iou_curve.png"] = "written" if ep else "written with NO DATA (NOT_MEASURED)"
    rec["figures"].update(out)


# ============================================================================================== refusal and partial reports

def _final_exists(run_dir: Path) -> bool:
    """A completed final evaluation is on disk. Such a result is never overwritten by a partial or refused attempt."""
    d = _read_json(run_dir / "metrics" / "final_validation.json") or {}
    return str(d.get("status", "")).startswith("EVALUATED")


def _write_report(run_dir: Path, rec: Dict[str, Any]) -> None:
    clean = {k: v for k, v in rec.items() if not k.startswith("_")}
    if rec.get("report_kind") != "FINAL" and _final_exists(run_dir):
        RP.write_report(run_dir / f"REPORT_ATTEMPT_{rec.get('report_kind', 'OTHER')}.md", clean)
        return
    RP.write_report(run_dir / "REPORT.md", clean)


def _refuse(rec: Dict[str, Any], run_dir: Path, code: int, status: str, reason: str) -> None:
    """Write a REFUSED or PARTIAL report from the logs, then stop with ``code``."""
    rec["report_kind"] = "REFUSED"
    rec["status"] = status
    rec["status_reason"] = reason
    if not rec["figures"]:
        _log_figures(run_dir, rec)
    rec["not_measured"] = rec.get("not_measured") or ["final validation metrics (evaluation did not run)"]
    _write_report(run_dir, rec)
    raise EvalStop(code, status, reason)


# ============================================================================================== main flows

def _run(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir).resolve()
    if not run_dir.is_dir():
        raise _usage(f"no run directory {run_dir}")
    root = Path(args.root).resolve() if args.root else REPO_ROOT
    status = _read_json(run_dir / "status.json") or {}
    label = _resolve_label(args, status, run_dir)
    device = _resolve_device(args, label)
    if args.run_id and args.run_id not in (run_dir.name, run_dir.name.replace(MINI_DIR_PREFIX, "", 1)):
        raise _usage(f"--run-id {args.run_id!r} does not match the run directory {run_dir.name!r}")
    logs = _log_sections(run_dir, root, label)
    rec = _base_record(run_dir, root, label, device, args, logs)
    if args.report_only:
        return _report_only(rec, run_dir)
    return _full(rec, run_dir, root, label, device, args)


def _report_only(rec: Dict[str, Any], run_dir: Path) -> int:
    tr = rec["trainer"]["status"]
    rec["report_kind"] = "PARTIAL"
    rec["status"] = "PARTIAL"
    rec["status_reason"] = (f"partial; best checkpoint not evaluated (report-only; trainer status {tr}, "
                            f"stop reason {rec['trainer'].get('stop_reason')})")
    rec["not_measured"] = [
        "final validation metrics on the best checkpoint (no model inference in --report-only)",
        "reference comparison (no final evaluation)",
        "inference latency and evaluation VRAM (no model inference)",
        "predictions.png and confusion_matrix.png (need model outputs; not written)",
    ]
    _log_figures(run_dir, rec)
    if not _final_exists(run_dir):
        write_json_atomic(run_dir / "metrics" / "final_validation.json", {
            "schema": SCHEMA_FINAL, "label": rec["label"], "status": "NOT_EVALUATED",
            "reason": "partial; best checkpoint not evaluated (report-only)"})
    _write_report(run_dir, rec)
    print(f"[{rec['label']}] report-only: PARTIAL report written to {run_dir / 'REPORT.md'}", flush=True)
    return EXIT_OK


def _full(rec: Dict[str, Any], run_dir: Path, root: Path, label: str, device: str,
          args: argparse.Namespace) -> int:
    import torch

    from ..datasets.p3_splits import P3SplitError, load_p3_manifest
    from ..models.lss_bev import LSSBEV
    from ..training import p3_checkpoint as CK
    from ..training.data import BevSceneSource, collate
    from ..training.p3_data import (VAL_SPLIT, DataIntegrityError, DataPolicyError, build_items, dataset_hash,
                                    open_split)
    from ..training.p3_eval import aggregate, frame_metrics
    from ..training.p3_losses import compute_losses
    from ..training.p3_release_run import _run_cfg, _settings, _strip_budget_cap
    from ..training.p3_trainer import CUBLAS_DETERMINISM_ENV, model_call, p3_paths

    if device == "cuda":                       # first: a hidden GPU is exit 5 whatever the checkpoint state
        if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
            _refuse(rec, run_dir, EXIT_NO_CUDA, "REFUSED_NO_CUDA", "CUDA_VISIBLE_DEVICES is empty: the GPU is hidden")
        gate_reason = _require_gpu_approval(args, root)     # D2: before any CUDA call
        if gate_reason:
            _refuse(rec, run_dir, EXIT_REFUSED, "REFUSED_NO_APPROVAL", gate_reason)
        if not torch.cuda.is_available():
            _refuse(rec, run_dir, EXIT_NO_CUDA, "REFUSED_NO_CUDA",
                    "torch.cuda.is_available() is False: refusing to fall back to CPU")
        os.environ.setdefault(*CUBLAS_DETERMINISM_ENV)

    best = run_dir / "checkpoints" / "best.pt"
    if not best.is_file():
        rec.update(report_kind="PARTIAL", status="PARTIAL",
                   status_reason="partial; best checkpoint not evaluated: checkpoints/best.pt is absent")
        rec["not_measured"] = ["final validation metrics (best checkpoint absent)"]
        _log_figures(run_dir, rec)
        _write_report(run_dir, rec)
        raise EvalStop(EXIT_REFUSED, "REFUSED",
                       "no checkpoints/best.pt: nothing evaluated (a PARTIAL report was written)")

    cfg_path = _cfg_path(root, args.config)
    if not cfg_path.is_file():
        raise _usage(f"config not found: {cfg_path}")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or cfg.get("mode") != "gpu_full":
        raise _usage(f"{cfg_path} must be the mode 'gpu_full' config")
    cfg_sha = sha256_file(cfg_path)
    rec["hashes"]["config sha256 (file)"] = cfg_sha
    ns = SimpleNamespace(is_mini=(label == LABEL_MINI), cfg=cfg)
    cfg_run = _run_cfg(ns)                       # cpu-mini: the same in-memory caps as the trainer (never the file)
    S = _settings(ns, smoke=False)
    if S.label != label:
        raise _usage(f"settings label {S.label} != {label}")

    # ---- split manifest and the validation scenes (p3_val, purpose val, DATA_LOCK verified)
    paths = p3_paths(cfg_run, root)
    from ..training import p3_data as PD  # noqa: F401 - module attribute lookup at call time (tests spy on it)
    try:
        manifest = load_p3_manifest(root / S.manifest)
    except P3SplitError as exc:
        _refuse(rec, run_dir, EXIT_REFUSED, "REFUSED", f"split manifest: {exc}")
    if manifest["_manifest_sha256"] != S.manifest_sha256:
        _refuse(rec, run_dir, EXIT_REFUSED, "REFUSED", "split manifest sha256 differs from the config pin")
    rec["hashes"]["split manifest sha256 (pinned in config)"] = manifest["_manifest_sha256"]
    try:
        val_dirs = PD.open_split(manifest, *VAL_SPLIT, max_scenes=S.max_val_scenes, root=root,
                                 dataset_dir_map=paths["dir_map"])
    except (P3SplitError, DataPolicyError) as exc:
        _refuse(rec, run_dir, EXIT_REFUSED, "REFUSED", f"split policy: {exc}")
    try:
        val_ds = PD.dataset_hash(val_dirs, scenes_root=paths["scenes_root"], lock_path=paths["lock"],
                                 lock_record_path=paths["lock_record"], require_lock=True)
    except DataIntegrityError as exc:
        _refuse(rec, run_dir, EXIT_REFUSED, "REFUSED", f"data integrity: {exc}")
    rec["hashes"]["validation files sha256 (verified against DATA_LOCK now)"] = val_ds["sha256"]
    val_src = [BevSceneSource(d, cfg_run, observable_mode=S.observable_mode) for d in val_dirs]
    val_items = build_items(len(val_src), [s.sample_indices() for s in val_src], frames_cap=S.max_frames_per_scene)
    if not val_items:
        _refuse(rec, run_dir, EXIT_REFUSED, "REFUSED", "the validation item list is empty")

    # ---- checkpoint: sidecar sha256 first, weights_only, label, config and manifest
    try:
        ck = CK.load_checkpoint(best)
    except (CK.CheckpointMismatch, ValueError, OSError) as exc:
        _refuse(rec, run_dir, EXIT_REFUSED, "REFUSED", f"checkpoint integrity: {exc}")
    if ck.get("label") != S.label:
        _refuse(rec, run_dir, EXIT_REFUSED, "REFUSED", f"checkpoint label {ck.get('label')!r} != {S.label!r}")
    if ck.get("split_manifest_sha256") != manifest["_manifest_sha256"]:
        _refuse(rec, run_dir, EXIT_REFUSED, "REFUSED", "checkpoint was made with another split manifest")
    cfg_check = _config_check(ck, run_dir, cfg_sha, _strip_budget_cap(cfg))
    if cfg_check is None:
        _refuse(rec, run_dir, EXIT_REFUSED, "REFUSED",
                "checkpoint config sha256 matches neither the config nor a stored copy differing only in the budget cap")
    ck_code = ck.get("code_tree_sha256")
    if ck_code and ck_code != rec["hashes"]["code tree sha256 (evaluating code)"]:
        rec["warnings"].append("the evaluating code tree differs from the tree that trained best.pt "
                               f"(checkpoint {str(ck_code)[:12]}, now {rec['hashes']['code tree sha256 (evaluating code)'][:12]}); "
                               "the current code is used")
    rec["hashes"]["checkpoint config sha256"] = ck.get("config_sha256")
    rec["hashes"]["checkpoint code tree sha256"] = ck_code
    rec["hashes"]["checkpoint dataset sha256 (train + val, trainer)"] = ck.get("dataset_hash")
    rec["hashes"]["checkpoint step / epoch / best epoch"] = (
        f"{ck.get('step')} / {ck.get('epoch')} / {ck.get('best_epoch')}")
    rec["hashes"]["config check"] = cfg_check

    # ---- reference artifacts (verified here; the comparison is decided later)
    ref_dir = Path(args.reference_dir) if args.reference_dir else root / "manifests" / "geometric_reference"
    ref: Optional[REF.GeometricReference] = None
    ref_error: Optional[str] = None
    ref_integrity_failed = False
    try:
        ref = REF.load_reference(ref_dir)
    except REF.IntegrityError as exc:
        ref_error = str(exc)
        ref_integrity_failed = True
    if ref is not None:
        for name, sha in (ref.metrics.get("artifact_sha256") or {}).items():
            rec["hashes"][f"reference {name} sha256"] = sha

    # ---- the validation pass (model.eval, no_grad, every scored frame)
    torch.set_num_threads(S.threads)
    prev_det = torch.are_deterministic_algorithms_enabled()
    if S.deterministic:
        torch.use_deterministic_algorithms(True)
    try:
        dev = torch.device(device)
        model = LSSBEV.from_config(cfg_run)
        if device == "cuda" and S.deterministic:
            model.warp_impl = "gather"              # the trainer's CUDA-deterministic equivalents (same parameters)
            model.head_upsample = "fixed_conv"
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        model.load_state_dict(ck["model"])
        model = model.to(dev).eval()
        records, eval_mem, device_name = _validation_pass(model, S, dev, device, val_src, val_items, collate,
                                                          compute_losses, model_call, torch, rec, run_dir)
    finally:
        torch.use_deterministic_algorithms(prev_det)

    # ---- metrics
    grid = dict(cfg_run["grid"])
    meta_base = {"split": SPLIT_NAME, "bev_spec": grid, "temporal_frames": S.temporal_frames}
    keys = [(r["scene_id"], r["frame_index"]) for r in records]
    obs_rows = [frame_metrics({"drivable_prob": r["drv"], "dynamic_prob": r["dyn"]},
                              {"drivable": r["drv_t"], "dynamic": r["dyn_t"], "actors": r["actors"]},
                              {"observable": r["obs"]},
                              {**meta_base, "scene_id": r["scene_id"], "frame_index": r["frame_index"]})
                for r in records]
    obs_conf = _confusion(records, "obs")

    relation = "NO_REFERENCE"
    if ref is not None:
        kset = set(keys)
        if kset == ref.key_set():
            relation = "IDENTICAL"
        elif kset <= ref.key_set():
            relation = "SUBSET"
        else:
            relation = "NOT_IN_REFERENCE"
    rec["hashes"]["frames vs reference"] = relation
    if ref is not None:
        n_eq = sum(int(np.array_equal(ref.observable[ref.index[k]], r["obs"])) for k, r in zip(keys, records)
                   if k in ref.index)
        rec["data_observable_equals_reference"] = f"{n_eq} of {len(records)} frames"
        if n_eq != len(records) and relation != "NOT_IN_REFERENCE":
            rec["warnings"].append("the observable mask differs from the reference on some frames")

    if ref is not None and relation in ("IDENTICAL", "SUBSET"):
        for r, k in zip(records, keys):
            r["ev"] = ref.eval_cells[ref.index[k]]
        ev_rows = [frame_metrics({"drivable_prob": r["drv"], "dynamic_prob": r["dyn"]},
                                 {"drivable": r["drv_t"], "dynamic": r["dyn_t"], "actors": r["actors"]},
                                 {"observable": r["obs"], "eval_cells": r["ev"]},
                                 {**meta_base, "scene_id": r["scene_id"], "frame_index": r["frame_index"]})
                   for r in records]
        ev_table = _mask_table(ev_rows, _confusion(records, "ev"))
        if relation == "SUBSET":
            ev_table["subset_note"] = (f"SUBSET: these {len(records)} frames are part of the reference's "
                                       f"{ref.metrics.get('n_frames')}-frame set. The numbers are NOT comparable to the "
                                       "reference (the comparison is refused).")
    else:
        why = {"NO_REFERENCE": f"reference artifacts unavailable: {ref_error}",
               "NOT_IN_REFERENCE": "some evaluated frames are not in the reference frame set"}[relation]
        ev_table = {"status": "NOT_COMPUTABLE", "reason": why}
        ev_rows = None

    obs_table = _mask_table(obs_rows, obs_conf)
    rec["final"] = _final_dict(label, device, S, records, obs_table, ev_table, ck)

    comp = _comparison(ref, ref_error, relation, records, keys, label, ref_integrity_failed)
    rec["comparison"] = comp

    rec["reproduction"] = _reproduction(run_dir, ck, obs_table, device)

    lat = [r["latency_ms"] for r in records]
    rec["latency"] = {"device": device_name, "n": len(lat), "warmup": WARMUP_FORWARDS,
                      "median_ms": float(np.median(lat)) if lat else None,
                      "p90_ms": float(np.percentile(lat, 90)) if lat else None,
                      "mean_ms": float(np.mean(lat)) if lat else None}
    vr = dict(rec["vram"])
    vr.update(eval_mem)
    rec["vram"] = vr

    # ---- failure analysis and status (the status is set before the final dict and the report read it)
    fa = _failure_analysis(records, obs_table, ev_table, rec) if _iou_failed(obs_table, ev_table) else None
    rec["failure_analysis"] = fa
    rec["status"] = "EVALUATED_FAILURE_ANALYSIS" if fa else "EVALUATED"
    rec["status_reason"] = ("drivable IoU is zero or undefined on at least one mask: see the failure analysis, no success "
                            "claim" if fa else "evaluation completed; see the tables for the numbers")
    rec["report_kind"] = "FINAL"
    rec["final"]["status"] = rec["status"]
    rec["not_measured"] = _not_measured(rec, device)

    # ---- figures and outputs
    _log_figures(run_dir, rec)
    figs = _prediction_and_confusion_figures(run_dir, cfg_run, label, records, ref, rec, obs_table, ev_table)
    rec["figures"].update(figs)
    exit_code = EXIT_REFERENCE if (ref_integrity_failed or comp.get("integrity_failed")) else EXIT_OK
    rec["exit_code"] = exit_code
    _write_outputs(run_dir, rec, obs_table, ev_table, label, device, S, cfg_sha, ck, val_ds)
    _write_report(run_dir, rec)
    print(f"[{label}] evaluate {rec['status']} (exit {exit_code}); report {run_dir / 'REPORT.md'}", flush=True)
    return exit_code


def _config_check(ck: Mapping[str, Any], run_dir: Path, cfg_sha: str, cfg_stripped: Dict[str, Any]) -> Optional[str]:
    ck_sha = ck.get("config_sha256")
    if ck_sha == cfg_sha:
        return "identical: checkpoint and config sha256 are equal"
    stored = [run_dir / "config.yaml", *sorted(run_dir.glob("config_resume_*.yaml"))]
    for p in stored:
        if p.is_file() and sha256_file(p) == ck_sha:
            old = yaml.safe_load(p.read_text(encoding="utf-8"))
            if _strip_equal(old, cfg_stripped):
                return f"accepted: stored copy {p.name} differs from the config only in budget.max_gpu_hours_cap"
            return None
    return None


def _strip_equal(a: Any, b: Any) -> bool:
    from ..training.p3_release_run import _strip_budget_cap

    return _strip_budget_cap(a) == b


def _validation_pass(model: Any, S: Any, dev: Any, device: str, val_src: List[Any], val_items: List[Tuple[int, int]],
                     collate: Any, compute_losses: Any, model_call: Any, torch: Any, rec: Dict[str, Any],
                     run_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any], str]:
    is_cuda = device == "cuda"
    want_depth = S.weights.depth > 0
    oom_types = (torch.cuda.OutOfMemoryError,) if is_cuda else ()
    device_name = (f"cuda: {torch.cuda.get_device_name(dev)}" if is_cuda else
                   f"cpu ({S.threads} threads)")

    def to_dev(inputs: Mapping[str, Any]) -> Dict[str, Any]:
        return {k: torch.as_tensor(np.asarray(v), device=dev) for k, v in inputs.items()}

    def sync() -> None:
        if is_cuda:
            torch.cuda.synchronize(dev)

    records: List[Dict[str, Any]] = []
    mem: Dict[str, Any] = {"status": "NOT_MEASURED", "eval_max_allocated_gb": None, "eval_max_reserved_gb": None}
    try:
        with torch.no_grad():
            pos0, idx0 = val_items[0]
            inp0, _, _ = collate([val_src[pos0].sample(idx0)])
            for _ in range(WARMUP_FORWARDS):
                model_call(model, to_dev(inp0))
            sync()
            if is_cuda:
                torch.cuda.reset_peak_memory_stats(dev)
            for pos, idx in val_items:
                src = val_src[pos]
                sample = src.sample(idx)
                inputs, targets, masks = collate([sample])
                aux = None
                if want_depth:
                    aux = {"depth_bin": src.p3_targets(idx, depth=True)["depth_bin"][None]}
                x = to_dev(inputs)
                sync()
                t0 = time.perf_counter()
                out = model_call(model, x)
                sync()
                latency_ms = (time.perf_counter() - t0) * 1000.0
                lo = compute_losses(out, targets, masks, aux, S.weights, device=dev)
                drv = torch.sigmoid(out["drivable"][0, 0]).float().cpu().numpy()
                dyn = torch.sigmoid(out["dynamic"][0, 0]).float().cpu().numpy()
                loss = float(lo.total)
                if not (math.isfinite(loss) and np.isfinite(drv).all() and np.isfinite(dyn).all()):
                    raise _NonFinite(f"scene {sample.meta['scene_id']} frame {src.frame_id(idx)}: loss {loss}, "
                                     f"finite prob {bool(np.isfinite(drv).all())}")
                records.append({
                    "scene_id": str(sample.meta["scene_id"]), "frame_index": int(src.frame_id(idx)),
                    "idx": int(idx), "scene_dir": src.scene_dir, "drv": drv.astype(np.float32),
                    "dyn": dyn.astype(np.float32), "drv_t": np.asarray(targets["drivable"][0], dtype=np.float32),
                    "dyn_t": np.asarray(targets["dynamic"][0], dtype=np.float32),
                    "obs": np.asarray(masks["observable"][0], dtype=bool),
                    "actors": src.p3_targets(idx, actors=True)["actors"], "loss": loss, "latency_ms": latency_ms,
                })
            sync()
            if is_cuda:
                mem = {"status": "MEASURED",
                       "eval_max_allocated_gb": _gb(torch.cuda.max_memory_allocated(dev)),
                       "eval_max_reserved_gb": _gb(torch.cuda.max_memory_reserved(dev))}
    except _NonFinite as exc:
        _refuse(rec, run_dir, EXIT_NONFINITE, "FAILED_NONFINITE", f"non-finite model output or loss: {exc}")
    except oom_types as exc:
        _refuse(rec, run_dir, EXIT_OOM, "FAILED_OOM", f"CUDA out of memory during the validation pass: {exc}"[:400])
    return records, mem, device_name


class _NonFinite(RuntimeError):
    pass


def _confusion(records: Sequence[Mapping[str, Any]], mask_key: str) -> Dict[str, Dict[str, Any]]:
    """Pooled 2x2 counts per layer over the cells of ``mask_key`` ("obs" or "ev"). Rows = GT, columns = prediction."""
    out: Dict[str, Dict[str, Any]] = {}
    for layer, pk, tk in (("drivable", "drv", "drv_t"), ("dynamic", "dyn", "dyn_t")):
        tn = fp = fn = tp = 0
        for r in records:
            m = np.asarray(r[mask_key], dtype=bool)
            p = np.asarray(r[pk]) > PROB_THRESHOLD
            t = np.asarray(r[tk]) > 0.5
            tp += int(np.count_nonzero(p & t & m))
            fp += int(np.count_nonzero(p & ~t & m))
            fn += int(np.count_nonzero(~p & t & m))
            tn += int(np.count_nonzero(~p & ~t & m))
        cells = tn + fp + fn + tp
        out[layer] = {
            "counts": [[tn, fp], [fn, tp]],
            "normalized": [[_ratio(tn, tn + fp), _ratio(fp, tn + fp)], [_ratio(fn, fn + tp), _ratio(tp, fn + tp)]],
            "cells": cells, "pred_positive_fraction": _ratio(tp + fp, cells), "gt_positive_rate": _ratio(tp + fn, cells),
        }
    return out


def _mask_table(rows: Sequence[Mapping[str, Any]], conf: Mapping[str, Any]) -> Dict[str, Any]:
    from ..training.p3_eval import aggregate

    agg = aggregate(list(rows))
    fm, pool = agg["frame_mean"], agg["pooled"]
    nan_frames = sum(1 for r in rows if not _fin(r.get("drv_iou")))
    return {
        "n_frames": agg["n_frames"], "scenes": agg["scenes"],
        "drv_iou_frame_mean": fm["drv_iou_frame_mean"], "dyn_iou_frame_mean": fm["dyn_iou_frame_mean"],
        "drv_iou_pooled": pool["drv_iou_pooled"], "dyn_iou_pooled": pool["dyn_iou_pooled"],
        "drv_precision_pooled": pool["drv_precision_pooled"], "drv_recall_pooled": pool["drv_recall_pooled"],
        "dyn_precision_pooled": pool["dyn_precision_pooled"], "dyn_recall_pooled": pool["dyn_recall_pooled"],
        "det_precision": pool["det_precision"], "det_recall": pool["det_recall"],
        "det16_precision": pool["det16_precision"], "det16_recall": pool["det16_recall"],
        "n_frames_drv_iou_nan": nan_frames, "eval_cells_total": pool["eval_cells"],
        "by_distance": {k: {"drv_iou_pooled": v["drv_iou_pooled"], "dyn_iou_pooled": v["dyn_iou_pooled"]}
                        for k, v in agg["by_distance"].items()},
        "per_scene": agg["per_scene"],
        "confusion": conf,
    }


def _iou_failed(obs_table: Mapping[str, Any], ev_table: Mapping[str, Any]) -> bool:
    vals = [obs_table.get("drv_iou_frame_mean")]
    if "drv_iou_frame_mean" in ev_table:
        vals.append(ev_table.get("drv_iou_frame_mean"))
    return any((not _fin(v)) or float(v) <= 0.0 for v in vals)


def _final_dict(label: str, device: str, S: Any, records: Sequence[Mapping[str, Any]], obs_table: Dict[str, Any],
                ev_table: Dict[str, Any], ck: Mapping[str, Any]) -> Dict[str, Any]:
    losses = [r["loss"] for r in records]
    return {
        "schema": SCHEMA_FINAL, "label": label, "device": device, "status": None,
        "split": SPLIT_NAME, "purpose": "val", "provenance": PROVENANCE_LABEL,
        "n_frames": len(records), "frames": [{"scene_id": r["scene_id"], "frame_index": r["frame_index"]} for r in records],
        "val_loss_mean": _mean(losses),
        "val_loss_note": "mean over the scored frames of the trainer's loss (observable mask; the training objective). "
                         "Identical for both masks.",
        "masks": {
            "observable": {"description": RP.MASK_DESCRIPTIONS["observable"], **obs_table},
            "eval_cells": {"description": RP.MASK_DESCRIPTIONS["eval_cells"], **ev_table},
        },
        "depth": {"status": "NOT_APPLICABLE",
                  "reason": "depth is NOT supervised (depth_ce weight 0; no depth head); depth metrics are not reported"},
        "dynamic_pos_weight": S.weights.dynamic_pos_weight,
        "checkpoint": {"best_epoch": ck.get("best_epoch"), "best_value": ck.get("best_value"), "step": ck.get("step")},
    }


def _comparison(ref: Optional[REF.GeometricReference], ref_error: Optional[str], relation: str,
                records: Sequence[Mapping[str, Any]], keys: Sequence[Tuple[str, int]], label: str,
                ref_integrity_failed: bool) -> Dict[str, Any]:
    if ref is None:
        return {"status": "REFUSED", "reason": f"reference artifacts unavailable or failing verification: {ref_error}",
                "integrity_failed": True}
    preds = {k: {"drivable_prob": r["drv"], "dynamic_prob": r["dyn"]} for k, r in zip(keys, records)}
    tgts = {k: {"drivable": r["drv_t"], "dynamic": r["dyn_t"], "actors": r["actors"]} for k, r in zip(keys, records)}
    try:
        learned = REF.score_learned(ref, preds, tgts, name=label)
        comp = REF.comparison_report(learned, REF.reference_rows(ref))
    except REF.IntegrityError as exc:
        return {"status": "REFUSED", "reason": f"targets differ from the ones the reference was scored on: {exc}",
                "integrity_failed": True}
    except REF.FrameSetMismatchError as exc:
        return {"status": "REFUSED", "reason": f"frame sets differ ({exc}); no comparison on different frames",
                "relation": relation, "n_frames_learned": len(keys), "n_frames_reference": len(ref.keys)}
    except REF.MaskMismatchError as exc:
        return {"status": "REFUSED", "reason": f"masks differ: {exc}"}
    except REF.ReferenceError as exc:
        return {"status": "REFUSED", "reason": f"reference refused: {exc}"}
    p = comp["primary"]
    status = "COMPUTED" if p.get("verdict") != "NOT_COMPUTABLE" else "NOT_COMPUTABLE"
    return {
        "status": status,
        "reason": f"identical frame set ({len(keys)} frames) and identical mask digests (eval_cells and observable)",
        "n_frames_learned": len(keys), "n_frames_reference": len(ref.keys),
        "primary": {k: p.get(k) for k in ("metric", "statistic", "point_diff", "ci_low", "ci_high", "verdict",
                                          "n_resamples", "seed", "n_scenes", "n_frames", "n_failed_resamples")}
        | {"masks_checked": p.get("masks_checked")},
        "secondary": {k: {kk: v.get(kk) for kk in ("point_diff", "ci_low", "ci_high", "verdict")}
                      for k, v in comp["secondary_exploratory"].items()},
        "per_scene": {sc: {"learned": v["learned_drv_iou_frame_mean"], "reference": v["reference_drv_iou_frame_mean"],
                           "diff": v["diff_drv_iou_frame_mean"]} for sc, v in comp["per_scene"].items()},
        "learned_drv_frame_mean": comp["learned_aggregate_primary"]["drv_iou_frame_mean"],
        "reference_drv_frame_mean": comp["reference_aggregate_primary"]["drv_iou_frame_mean"],
        "reference_artifact_integrity_failed": ref_integrity_failed,
    }


def _reproduction(run_dir: Path, ck: Mapping[str, Any], obs_table: Mapping[str, Any], device: str) -> Dict[str, Any]:
    best_ep = ck.get("best_epoch")
    if best_ep is None:
        return {"status": "NOT_MEASURED", "reason": "the checkpoint records no best epoch"}
    agg = _read_json(run_dir / "eval" / f"epoch_{int(best_ep):03d}_aggregate.json")
    hist = [h for h in (ck.get("history") or []) if int(h.get("epoch", -1)) == int(best_ep)]
    if agg is None:
        return {"status": "NOT_MEASURED", "reason": f"eval/epoch_{int(best_ep):03d}_aggregate.json absent"}
    t_drv = (agg.get("frame_mean") or {}).get("drv_iou_frame_mean")
    t_loss = hist[-1].get("val_loss") if hist else None
    d_drv = abs(float(t_drv) - float(obs_table["drv_iou_frame_mean"])) if _fin(t_drv) and _fin(
        obs_table["drv_iou_frame_mean"]) else float("nan")
    tol = REPRO_TOL_CPU if device == "cpu" else REPRO_TOL_CUDA
    ok = _fin(d_drv) and d_drv <= tol
    return {"status": "MATCH" if ok else "DIFFERENT", "tolerance": tol,
            "trainer_best_epoch_drv_iou_frame_mean": t_drv,
            "re-evaluated_drv_iou_frame_mean_observable": obs_table["drv_iou_frame_mean"],
            "abs_difference_drv_iou": d_drv, "trainer_best_epoch_val_loss": t_loss,
            "note": "the trainer's validation of the best epoch uses the same frames and the observable mask; a DIFFERENT "
                    "status is reported, not hidden"}


def _failure_analysis(records: Sequence[Mapping[str, Any]], obs_table: Mapping[str, Any], ev_table: Mapping[str, Any],
                      rec: Dict[str, Any]) -> Dict[str, Any]:
    dp = np.concatenate([np.asarray(r["drv"])[r["obs"]] for r in records]) if records else np.zeros(0)
    yp = np.concatenate([np.asarray(r["dyn"])[r["obs"]] for r in records]) if records else np.zeros(0)
    gt_rate = obs_table["confusion"]["drivable"]["gt_positive_rate"]
    pred_rate = obs_table["confusion"]["drivable"]["pred_positive_fraction"]
    counts, edges = np.histogram(dp, bins=10, range=(0.0, 1.0))
    hist = [{"bin": f"[{edges[i]:.1f}, {edges[i + 1]:.1f}{')' if i < 9 else ']'}", "count": int(counts[i]),
             "fraction": _ratio(counts[i], dp.size)} for i in range(10)]
    summary = {
        "drivable prob min / median / max (observable cells)":
            f"{float(dp.min()):.4f} / {float(np.median(dp)):.4f} / {float(dp.max()):.4f}" if dp.size else "NOT_MEASURED",
        "drivable prob mean": round(float(dp.mean()), 6) if dp.size else None,
        "dynamic prob min / median / max (observable cells)":
            f"{float(yp.min()):.4f} / {float(np.median(yp)):.4f} / {float(yp.max()):.4f}" if yp.size else "NOT_MEASURED",
        "predicted drivable positive fraction at 0.5 (observable)": round(float(pred_rate), 6),
        "GT drivable positive rate (observable)": round(float(gt_rate), 6),
        "drivable IoU frame mean (observable)": obs_table["drv_iou_frame_mean"],
        "drivable IoU frame mean (eval_cells)": ev_table.get("drv_iou_frame_mean", ev_table.get("status")),
        "dynamic IoU frame mean (observable)": obs_table["dyn_iou_frame_mean"],
    }
    loss_trend = [{"epoch": v["epoch"], "val_loss": v.get("val_loss")} for v in rec["_logs"]["val_rows"]]
    notes = ["The IoU is zero when no predicted positive cell coincides with a GT positive: check the predicted "
             "positive fraction against the GT rate above.",
             "A predicted fraction near 0 with a probability histogram piled at low values means the head has not "
             "learned a positive decision yet (the pilot CPU smoke recorded IoU 0.0 for several epochs).",
             "Read the loss trend together with the train loss in section 7 before deciding anything."]
    return {"summary": summary, "histogram": hist, "loss_trend": loss_trend, "notes": notes}


def _not_measured(rec: Dict[str, Any], device: str) -> List[str]:
    out = ["depth metrics: NOT_APPLICABLE (depth is not supervised; depth_ce weight 0; no depth head)",
           "predictions of the trainer's per-step outputs: not stored (only the metrics are)"]
    if device == "cpu":
        out.append("CUDA peak VRAM: NOT_MEASURED on cpu (no CUDA counters on this device)")
        out.append("CUDA latency: NOT_MEASURED on cpu (latency is CPU wall time)")
    if rec.get("comparison", {}) and rec["comparison"].get("status") != "COMPUTED":
        out.append("reference comparison verdict: not computed (" + str(rec["comparison"].get("reason")) + ")")
    return out


def _prediction_and_confusion_figures(run_dir: Path, cfg_run: Mapping[str, Any], label: str,
                                      records: Sequence[Mapping[str, Any]], ref: Optional[REF.GeometricReference],
                                      rec: Dict[str, Any], obs_table: Mapping[str, Any],
                                      ev_table: Mapping[str, Any]) -> Dict[str, str]:
    banner = FG.banner_text(label)
    out: Dict[str, str] = {}
    chosen = [records[i] for i in _pick(len(records))]
    refmaps, rerun = _reference_maps(chosen, cfg_run, ref)
    rec["reference_rerun"] = rerun
    ref_note = rerun.get("reason", "reference unavailable")
    blocks = []
    for r in chosen:
        k = (r["scene_id"], r["frame_index"])
        rd = refmaps.get(k)
        valid = r.get("ev", r["obs"])
        art = ""
        if ref is not None and k in ref.index:
            art = f" | reference drv IoU (artifact) {float(ref.rows[ref.index[k]].get('drv_iou')):.3f}"
        blocks.append({"title": f"{r['scene_id']} frame {r['frame_index']} | learned drv IoU (observable) "
                                f"{_frame_iou(r, r['obs']):.3f}{art}",
                       "layers": [
                           {"name": "drivable", "gt": r["drv_t"] > 0.5, "learned": r["drv"] > PROB_THRESHOLD,
                            "reference": (rd["drv"] > PROB_THRESHOLD) if rd else None, "valid": valid,
                            "reference_note": ref_note},
                           {"name": "dynamic", "gt": r["dyn_t"] > 0.5, "learned": r["dyn"] > PROB_THRESHOLD,
                            "reference": (rd["dyn"] > PROB_THRESHOLD) if rd else None, "valid": valid,
                            "reference_note": ref_note}]})
    FG.predictions(run_dir / "figures" / "predictions.png", blocks=blocks, banner=banner)
    if rerun.get("ok"):
        out["predictions.png"] = f"written: {len(blocks)} frame(s); reference panel from a causal re-run that reproduces the artifacts"
    else:
        out["predictions.png"] = f"written: {len(blocks)} frame(s); reference panel NOT_AVAILABLE ({ref_note})"
    tables: Dict[str, Dict[str, Any]] = {"observable": obs_table["confusion"]}
    if "confusion" in ev_table:
        tables["eval_cells"] = ev_table["confusion"]
    else:
        na = {"status": "NOT_COMPUTABLE", "reason": ev_table.get("reason", "")}
        tables["eval_cells"] = {"drivable": na, "dynamic": na}
    FG.confusion_matrix(run_dir / "figures" / "confusion_matrix.png", tables=tables, banner=banner)
    out["confusion_matrix.png"] = "written (observable; eval_cells only if computed)"
    return out


def _frame_iou(r: Mapping[str, Any], mask: np.ndarray) -> float:
    p = np.asarray(r["drv"]) > PROB_THRESHOLD
    t = np.asarray(r["drv_t"]) > 0.5
    m = np.asarray(mask, dtype=bool)
    tp = np.count_nonzero(p & t & m)
    u = np.count_nonzero((p | t) & m)
    return float(tp) / float(u) if u else float("nan")


def _pick(n: int) -> List[int]:
    if n <= 0:
        return []
    cand = [0, n // 2, n - 1][:FIGURE_FRAMES]
    out: List[int] = []
    for c in cand:
        if c not in out:
            out.append(c)
    return out


def _reference_maps(chosen: Sequence[Mapping[str, Any]], cfg_run: Mapping[str, Any],
                    ref: Optional[REF.GeometricReference]) -> Tuple[Dict[Tuple[str, int], Dict[str, np.ndarray]], Dict[str, Any]]:
    """Causal re-run of the camera-geometry reference on the chosen scenes (same code path as the reference script).

    Returns the maps for the chosen frames and a status. The re-run is checked against the reference artifacts: the
    drivable IoU of every chosen frame must equal the artifact row (within 1e-6), otherwise the panel is marked
    DIFFERENT and not used as a reference result.
    """
    status: Dict[str, Any] = {"ok": False, "reason": "not run"}
    if ref is None or not chosen:
        status["reason"] = "reference artifacts unavailable"
        return {}, status
    try:
        from ..datasets.replay import ReplayInferenceLoader
        from ..geometry import BevGridSpec
        from ..perception.pipeline import CameraGeometryPipeline
    except Exception as exc:  # noqa: BLE001
        status["reason"] = f"reference pipeline import failed: {exc}"
        return {}, status
    spec = BevGridSpec.from_dict(dict(cfg_run["grid"]))
    maps: Dict[Tuple[str, int], Dict[str, np.ndarray]] = {}
    checks = []
    try:
        by_scene: Dict[str, List[Mapping[str, Any]]] = {}
        for r in chosen:
            by_scene.setdefault(str(r["scene_dir"]), []).append(r)
        for scene_dir, rs in by_scene.items():
            loader = ReplayInferenceLoader(Path(scene_dir))
            pipe = CameraGeometryPipeline.from_frame_rig(loader[0], spec, config=None)
            want = {int(r["idx"]): r for r in rs}
            last = max(want)
            for i in range(last + 1):
                o = pipe.process(loader[i])
                if str(o.mode) != "CAMERA_GEOMETRY":
                    raise RuntimeError(f"non-camera-only reference output: {o.mode}")
                if i in want:
                    r = want[i]
                    vis = np.asarray(o.bev["visibility"], dtype=bool)
                    unk = np.asarray(o.bev["unknown"], dtype=bool)
                    ev = vis & ~unk
                    k = (r["scene_id"], r["frame_index"])
                    maps[k] = {"drv": np.asarray(o.bev["drivable"], dtype=np.float32),
                               "dyn": np.asarray(o.bev["dynamic_occupancy"], dtype=np.float32), "ev": ev}
                    if ref is not None and k in ref.index:
                        art = ref.rows[ref.index[k]].get("drv_iou")
                        mine = _frame_iou({"drv": maps[k]["drv"], "drv_t": r["drv_t"]}, ev)
                        checks.append({"frame": list(k), "artifact_drv_iou": art, "rerun_drv_iou": mine,
                                       "match": bool(_fin(art) and _fin(mine) and abs(float(art) - mine) <= 1e-6)})
    except Exception as exc:  # noqa: BLE001 - the panel says why; the evaluation itself is not affected
        status["reason"] = f"reference re-run failed: {type(exc).__name__}: {str(exc)[:160]}"
        return {}, status
    all_match = bool(checks) and all(c["match"] for c in checks)
    status.update({"ok": all_match, "checks": checks,
                   "reason": ("re-run reproduces the reference artifacts" if all_match else
                              "re-run does not reproduce the artifacts (not used)")})
    return (maps if all_match else {}), status


def _write_outputs(run_dir: Path, rec: Dict[str, Any], obs_table: Dict[str, Any], ev_table: Dict[str, Any],
                   label: str, device: str, S: Any, cfg_sha: str, ck: Mapping[str, Any],
                   val_ds: Mapping[str, Any]) -> None:
    write_json_atomic(run_dir / "metrics" / "final_validation.json", REF.json_safe(rec["final"]))
    records_scenes = sorted(set(obs_table.get("scenes", [])))
    per_scene: Dict[str, Any] = {}
    for sc in records_scenes:
        entry: Dict[str, Any] = {"observable": (obs_table["per_scene"].get(sc) or {})}
        if "per_scene" in ev_table and sc in ev_table["per_scene"]:
            entry["eval_cells"] = ev_table["per_scene"][sc]
        else:
            entry["eval_cells"] = {"status": "NOT_COMPUTABLE", "reason": ev_table.get("reason", "")}
        comp = rec.get("comparison") or {}
        if comp.get("per_scene", {}).get(sc):
            entry["reference"] = comp["per_scene"][sc]
        per_scene[sc] = entry
    write_json_atomic(run_dir / "metrics" / "per_scene.json", REF.json_safe({
        "schema": SCHEMA_PER_SCENE, "label": label, "split": SPLIT_NAME, "per_scene": per_scene,
        "selection_epoch_per_scene_trainer": rec["_logs"]["trainer_per_scene"],
        "note": "final per-scene values for both masks. The trainer's selection-epoch record is kept under "
                "selection_epoch_per_scene_trainer."}))
    write_json_atomic(run_dir / "metrics" / "reference_comparison.json", REF.json_safe({
        "schema": "p3_reference_comparison/1", "label": label, "split": SPLIT_NAME,
        "masks_note": "the comparison uses the reference eval_cells on identical frames (protocol 5.2); the observable "
                      "mask tables are not part of it",
        "comparison": rec.get("comparison"), "reference_rerun": rec.get("reference_rerun"),
        "reference_sha256": {k: v for k, v in rec["hashes"].items() if k.startswith("reference ")}}))
    write_json_atomic(run_dir / "metrics" / "evaluate_record.json", REF.json_safe({
        "schema": SCHEMA_RECORD, "label": label, "device": device, "status": rec["status"],
        "run_dir": rec.get("run_dir"), "config_sha256": cfg_sha,   # release-relative (D8)
        "checkpoint_sha256": rec["_logs"]["checkpoints"]["best.pt"]["sha256"],
        "checkpoint_step": ck.get("step"), "checkpoint_best_epoch": ck.get("best_epoch"),
        "validation_files_sha256": val_ds.get("sha256"), "n_val_files": val_ds.get("n_files"),
        "latency": rec["latency"], "vram": rec["vram"], "reproduction": rec["reproduction"],
        "comparison_status": (rec.get("comparison") or {}).get("status"),
        "reference_rerun": rec.get("reference_rerun"), "figures": rec["figures"], "time_utc": utc_now(),
        "exit_code": rec.get("exit_code", EXIT_OK)}))


if __name__ == "__main__":
    sys.exit(main())
