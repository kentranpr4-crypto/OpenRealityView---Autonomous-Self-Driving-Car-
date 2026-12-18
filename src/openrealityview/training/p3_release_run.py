"""P3-G2 release orchestrator: ``python -m openrealityview.training.p3_release_run <stage> [options]``.

Stages (run with cwd = release root, PYTHONPATH=src; the code's REPO_ROOT is the release root)::

    smoke     4 real optimizer steps on the requested device in an ISOLATED directory outputs/<run_id>/smoke/.
              Writes smoke/SMOKE_RESULT.json (verdict PASS or FAIL). A FAIL is a nonzero exit and no training.
    train     the full run (up to 10 epochs) with the existing P3Trainer loop. Runs the smoke first unless a PASS smoke
              record with the same environment fingerprint exists. ``--resume`` continues an interrupted run.
    evaluate  post-training evaluation of checkpoints/best.pt on p3_val only. Implemented by
              openrealityview.release.evaluate.main(argv); if that module is not importable: NOT_IMPLEMENTED (exit 4).
    status    read-only summary of a run (no approval needed, no GPU).

Common options: ``--config config/p3_full.yaml --run-id ID [--device cuda|cpu] [--mode full|cpu-mini] [--resume]
[--approve-gpu] [--root DIR] [--preflight PREFLIGHT_JSON]``. ``--preflight`` (cuda only, passed by train.sh) names the
GPU that the hardware preflight selected: the torch device name must equal it, else exit 21 (no training).
The GPU-hour budget is CUMULATIVE PER APPROVAL (and mode): see ``openrealityview.training.p3_budget_ledger``. ``--approve-gpu`` only feeds the approval gate (``gate.check_gpu_approval``, scope
``train_bev``, env ORV_GPU_APPROVAL_TOKEN and ORV_GPU_APPROVAL_FILE, config sha256 match). It never bypasses the gate.
Mode ``cpu-mini`` (``--device cpu``) is a DEVELOPER mode: every artifact is labelled CPU_MINI_DEV_ONLY, the directory is
``outputs/cpu-mini_<run_id>/`` (so it can never be mistaken for a GPU result), the caps are tiny, and it still goes
through the same gate and the same ledger. In cpu-mini only, ``ORV_DEV_BUDGET_CAP_S`` (seconds) may lower the cap for tests.

Run directory (``outputs/<run_id>/``, cpu-mini: ``outputs/cpu-mini_<run_id>/``)::

    config.yaml (verbatim copy, read-only)   manifest.json   status.json   environment.json   RUN.lock (while running)
    config_effective.yaml (cpu-mini only: the config with the mini caps applied, label CPU_MINI_DEV_ONLY)
    smoke/SMOKE_RESULT.json (+ smoke/checkpoints, smoke/train_log.jsonl)
    checkpoints/{best.pt,last.pt} (+ .sha256.json sidecars)  train_log.jsonl  eval/  grad_report_step1.json
    metrics/train.csv  metrics/validation.csv  metrics/per_scene.json        logs/train.log
    budget/ledger.json                                                       (evaluate writes its own artifacts)

Exit codes (one table; also printed nowhere else)::

    0   ok (smoke PASS; train COMPLETED incl. early stopping; evaluate ok; status printed)
    1   unexpected error (traceback)
    2   usage or configuration error (bad flags, mode/device mismatch, missing config keys, run dir state)
    3   refused: approval gate (missing flag, token, approval file, config sha256, scope), resume without a checkpoint,
        resume of a COMPLETED run, config changed on resume (other than a budget cap raise after exhaustion),
        checkpoint integrity or compatibility mismatch, split policy, data integrity (DATA_LOCK), budget not renewed,
        run lock held by another process
    4   not implemented (evaluate: openrealityview.release.evaluate not importable)
    5   no usable CUDA (torch missing, GPU hidden, or torch.cuda.is_available() False). Never a silent CPU fallback
    6   CUDA out of memory (OOM_RECORD.json written; no retry)
    7   non-finite loss or gradient (FAILURE_RECORD.json written; the bad step was not applied)
    8   budget stop: GPU-time ledger cap (status BUDGET_EXHAUSTED) -- during training, OR at the start of a stage when
        the approval's cumulative pool is already spent (nothing started; renewal = a NEW approval file, and a config
        change to raise the cap). Also max_wall_minutes / max_vram_gb (STOPPED_BUDGET).
    9   smoke FAILED for a check that raised no exception (see smoke/SMOKE_RESULT.json); no training
    10  INTERRUPTED: SIGTERM/SIGINT honoured at an optimizer-step boundary; a resumable checkpoint was written
    11  FORCED STOP: a second signal arrived; the last checkpoint on disk is the resume point (may be older)
    21  GPU identity mismatch: torch.cuda.get_device_name(0) differs from the GPU named by the hardware preflight (no
        training; the same code as the launcher's stage A failure)

Status values (status.json ``status``): CREATED, SMOKE_PASSED, SMOKE_FAILED, RUNNING, COMPLETED, INTERRUPTED,
INTERRUPTED_FORCED, BUDGET_EXHAUSTED, STOPPED_BUDGET, FAILED_OOM, FAILED_NONFINITE, FAILED_UNEXPECTED, REFUSED_RESUME,
REFUSED_CONFIG, REFUSED_BUDGET, EVALUATED, NOT_IMPLEMENTED.

Labels: GPU_FULL (cuda, full mode) or CPU_MINI_DEV_ONLY (cpu-mini). Torch, numpy and the trainer are imported lazily.
Test hooks: ``main(argv, hooks=...)`` passes a trainer hook ``hook(event, step, out)`` (mock OOM, mock SIGTERM).
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import dataclasses
import hashlib
import importlib
import importlib.util
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

from .gate import DEFAULT_APPROVAL_FILE, ENV_APPROVAL_FILE, check_gpu_approval, read_approval_record, sha256_file
from .p3_budget_ledger import BudgetLedger, BudgetSpent, LedgerError, LedgerRefused, effective_cap
from .p3_repro import REPO_ROOT, code_tree_sha256, utc_now, write_json_atomic

__all__ = [
    "EXIT_CODES", "LABEL_FULL", "LABEL_MINI", "ForcedStop", "build_parser", "main", "run_id_dir_name",
    "smoke_checks_pass",
]

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_REFUSED, EXIT_NOT_IMPLEMENTED = 0, 1, 2, 3, 4
EXIT_NO_CUDA, EXIT_OOM, EXIT_NONFINITE, EXIT_BUDGET, EXIT_SMOKE_FAILED = 5, 6, 7, 8, 9
EXIT_INTERRUPTED, EXIT_FORCED = 10, 11
EXIT_GPU_IDENTITY = 21

#: The exit-code table, as data (tests and the launcher can read it).
EXIT_CODES: Dict[int, str] = {
    0: "ok", 1: "unexpected error", 2: "usage or configuration error", 3: "refused",
    4: "not implemented (evaluate module missing)", 5: "no usable CUDA", 6: "CUDA out of memory",
    7: "non-finite loss or gradient", 8: "budget stop", 9: "smoke failed", 10: "interrupted (resumable)",
    11: "forced stop (second signal)", 21: "GPU identity mismatch (torch device vs hardware preflight)",
}

LABEL_FULL = "GPU_FULL"
LABEL_MINI = "CPU_MINI_DEV_ONLY"
FULL_MODE_CONFIG = "gpu_full"
MINI_MODE_NAME = "cpu_mini"
SMOKE_STEPS = 4
SCOPE = "train_bev"
MINI_CAPS = {"max_train_scenes": 2, "max_val_scenes": 1, "max_frames_per_scene": 3, "epochs": 2, "warmup_steps": 1,
             "image_hw": [72, 128], "threads": 4}
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
SCHEMA_MANIFEST = "p3_release_manifest/1"
SCHEMA_SMOKE = "p3_release_smoke/1"
DEV_BUDGET_ENV = "ORV_DEV_BUDGET_CAP_S"
EVALUATE_MODULE = "openrealityview.release.evaluate"


class GpuIdentityMismatch(RuntimeError):
    """torch's CUDA device 0 is not the GPU that the hardware preflight selected (P3-G2-FIX D5). Exit 21."""


class ForcedStop(BaseException):
    """Raised by the signal handler on a second stop signal. BaseException so no ``except Exception`` swallows it."""

    def __init__(self, signal_name: str):
        self.signal_name = signal_name
        super().__init__(f"forced stop ({signal_name})")


# ============================================================================================== small helpers

def _clock() -> float:
    """Ledger clock. Tests replace this module attribute with a fake clock to make budget expiry deterministic."""
    return time.monotonic()


def run_id_dir_name(run_id: str, mode: str) -> str:
    """cpu-mini artifacts live in ``cpu-mini_<run_id>`` so they can never be confused with a GPU run."""
    if mode == MINI_MODE_NAME:
        return run_id if run_id.startswith("cpu-mini_") else f"cpu-mini_{run_id}"
    return run_id


def _sha_obj(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _strip_budget_cap(cfg: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(cfg)
    if isinstance(out.get("budget"), dict):
        out["budget"].pop("max_gpu_hours_cap", None)
    return out


class _Tee:
    def __init__(self, *streams: Any):
        self.streams = streams

    def write(self, s: str) -> int:
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self) -> None:
        for st in self.streams:
            st.flush()


class _RunLock:
    """``RUN.lock`` in the run directory: one process per run. A lock whose pid is dead is stale and is taken over."""

    def __init__(self, run_dir: Path):
        self.path = run_dir / "RUN.lock"
        self.held = False

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                with os.fdopen(fd, "w") as fh:
                    fh.write(str(os.getpid()) + "\n")
                self.held = True
                return
            except FileExistsError:
                try:
                    pid = int(self.path.read_text().strip())
                except (OSError, ValueError):
                    pid = -1
                alive = False
                if pid > 0 and pid != os.getpid():
                    try:
                        os.kill(pid, 0)
                        alive = True
                    except (OSError, ProcessLookupError):
                        alive = False
                if alive:
                    raise PermissionError(f"run lock held by live process {pid} ({self.path})")
                self.path.unlink(missing_ok=True)          # stale lock of a dead process
        raise PermissionError(f"could not acquire run lock {self.path}")

    def release(self) -> None:
        if self.held:
            self.path.unlink(missing_ok=True)
            self.held = False


# ============================================================================================== context

@dataclass
class Ctx:
    stage: str
    run_id: str
    mode: str                       # "full" or "cpu_mini"
    device: str                     # "cuda" or "cpu"
    label: str
    root: Path
    cfg_path: Path
    cfg: Dict[str, Any]
    cfg_sha: str
    run_dir: Path
    resume: bool
    cap: Dict[str, Any]
    approval_sha: Optional[str]
    approval_hours: Optional[float]
    preflight_gpu_name: Optional[str] = None
    hooks: Any = None
    stop_signal: Optional[str] = None
    trainer: Any = None
    ledger: Any = None

    @property
    def is_mini(self) -> bool:
        return self.mode == MINI_MODE_NAME

    def stop_check(self) -> Optional[str]:
        return self.stop_signal


def _run_cfg(ctx: Ctx) -> Dict[str, Any]:
    """The config dict the trainer receives. cpu-mini applies MINI_CAPS in memory ONLY (the file is unchanged and is
    the one the approval hashes). Every override is listed in the manifest."""
    cfg = copy.deepcopy(ctx.cfg)
    if ctx.is_mini:
        cfg["mode"] = MINI_MODE_NAME
        cfg.setdefault("p3", {})
        cfg["p3"]["max_train_scenes"] = MINI_CAPS["max_train_scenes"]
        cfg["p3"]["max_val_scenes"] = MINI_CAPS["max_val_scenes"]
        cfg["p3"]["max_frames_per_scene"] = MINI_CAPS["max_frames_per_scene"]
        cfg["schedule"]["epochs"] = MINI_CAPS["epochs"]
        cfg["schedule"]["warmup_steps"] = MINI_CAPS["warmup_steps"]
        cfg["data"]["image_hw"] = list(MINI_CAPS["image_hw"])
        cfg["runtime"]["threads"] = min(int(cfg["runtime"].get("threads", 4)), MINI_CAPS["threads"])
        cfg["runtime"]["checkpoint_every_steps"] = 0
    return cfg


def write_effective_config(ctx: Ctx) -> Optional[Path]:
    """cpu-mini only (D7): ``config_effective.yaml`` = the config the trainer really receives (MINI caps applied in
    memory), labelled CPU_MINI_DEV_ONLY. ``config.yaml`` stays the verbatim copy of the file the approval hashes."""
    if not ctx.is_mini:
        return None
    doc = {"label": LABEL_MINI, "mode": MINI_MODE_NAME, "device": "cpu",
           "source_config": "config.yaml (verbatim copy)", "source_config_sha256": ctx.cfg_sha,
           "mini_caps_applied": dict(MINI_CAPS), "note": "developer mode: NOT a GPU result",
           "config": _run_cfg(ctx)}
    path = ctx.run_dir / "config_effective.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    os.replace(tmp, path)
    return path


def _mini_overrides() -> Dict[str, Any]:
    return {"applied_in_memory_only": True, "caps": dict(MINI_CAPS),
            "note": "the config file on disk is unchanged; the approval hashes the file"}


def _settings(ctx: Ctx, *, smoke: bool) -> Any:
    from . import p3_trainer as T

    cfg = _run_cfg(ctx)
    threads = int(T._opt(cfg, "runtime", "threads", default=4))
    if ctx.is_mini:
        s = T.parse_settings(cfg, mode=MINI_MODE_NAME, device="cpu", threads=min(threads, 4))
        s = dataclasses.replace(s, label=LABEL_MINI)
    else:
        s = T.parse_settings(cfg, mode=FULL_MODE_CONFIG, device="cuda", threads=threads)
        s = dataclasses.replace(s, label=LABEL_FULL)
    if smoke:
        # smoke only: a 4-step schedule must be shorter than the warm-up (B6). Recorded in SMOKE_RESULT.json.
        s = dataclasses.replace(s, max_steps=SMOKE_STEPS, warmup_steps=min(s.warmup_steps, 1))
    return s


def _make_trainer(ctx: Ctx, *, out_dir: Path, evaluate: bool, resume: Optional[Path], hooks: Any = None,
                  accept_config_change_from: Optional[str] = None, smoke: bool = False) -> Any:
    from . import p3_trainer as T

    ledger = ctx.ledger  # set by the stage
    def budget_check() -> Optional[str]:
        ledger.heartbeat()
        return ledger.check()

    tr = T.P3Trainer(cfg=_run_cfg(ctx), cfg_path=ctx.cfg_path, settings=_settings(ctx, smoke=smoke), out_dir=out_dir,
                     argv=["p3_release_run", ctx.stage], resume=resume, evaluate=evaluate, hooks=hooks,
                     gpu_hours_cap=ctx.cap["effective_h"], root=ctx.root, budget_check=budget_check,
                     stop_check=ctx.stop_check, accept_config_change_from=accept_config_change_from)
    return tr


# ============================================================================================== fingerprint

def _nvidia_smi_driver() -> Optional[str]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=10, check=False).stdout.strip().splitlines()
        return out[0].strip() if out else None
    except (OSError, subprocess.SubprocessError):
        return None


def fingerprint(ctx: Ctx) -> Dict[str, Any]:
    """Environment fingerprint (also the key for skipping a smoke on resume). Dataset bytes are NOT in the fingerprint:
    the trainer verifies every byte against DATA_LOCK at each start and the checkpoint stores the dataset hash, so a
    resume with changed data is refused by check_resume_compatibility."""
    import platform

    import numpy as np
    import torch

    fp: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda_build": getattr(torch.version, "cuda", None),
        "cudnn_version": torch.backends.cudnn.version() if hasattr(torch.backends, "cudnn") else None,
        "numpy": np.__version__,
        "device": ctx.device,
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "code_tree_sha256": code_tree_sha256()["sha256"],
        "config_sha256": ctx.cfg_sha,
        "split_manifest_sha256": (ctx.cfg.get("p3") or {}).get("manifest_sha256"),
        "data_lock_sha256": _lock_sha(ctx),
        "mode": ctx.mode,
    }
    if ctx.device == "cuda":
        dev = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(dev)
        torch_name = torch.cuda.get_device_name(dev)
        fp.update({
            "gpu_name": torch_name,
            "gpu_capability": f"{props.major}.{props.minor}",
            "gpu_total_memory_bytes": int(props.total_memory),       # measured on this host, never assumed
            "driver_version": _nvidia_smi_driver(),
            "gpu_uuid_torch": (str(getattr(props, "uuid", None)) if getattr(props, "uuid", None) is not None else None),
            "preflight_gpu_name": ctx.preflight_gpu_name,
        })
        # D5: the device the trainer uses (CUDA index 0 under CUDA_VISIBLE_DEVICES=<selected>) must be the GPU that the
        # preflight measured. Refused (exit 21) on a mismatch; no training starts.
        if ctx.preflight_gpu_name is not None:
            ok, why = gpu_identity_matches(torch_name, ctx.preflight_gpu_name)
            fp["gpu_name_matches_preflight"] = ok
            if not ok:
                raise GpuIdentityMismatch(why)
    else:
        fp.update({"gpu_name": None, "gpu_capability": None, "gpu_total_memory_bytes": None, "driver_version": None})
    return fp


def gpu_identity_matches(torch_name: Optional[str], preflight_name: Optional[str]) -> tuple:
    """(ok, reason). Names compare after whitespace and case normalisation. A missing name on either side is a mismatch
    (the preflight is the authority for which GPU was measured)."""
    norm = lambda v: " ".join(str(v or "").split()).lower()  # noqa: E731
    if not norm(preflight_name):
        return False, "the hardware preflight recorded no GPU name"
    if norm(torch_name) != norm(preflight_name):
        return False, (f"GPU identity mismatch: torch device 0 is {torch_name!r} but the hardware preflight measured "
                       f"{preflight_name!r}. Refusing to train on a GPU that was not preflighted (exit 21).")
    return True, "torch device name equals the preflight name"


def _lock_sha(ctx: Ctx) -> Optional[str]:
    from .p3_trainer import p3_paths

    try:
        lock = p3_paths(ctx.cfg, ctx.root)["lock"]
    except Exception:  # noqa: BLE001 - a config problem is reported by the trainer itself
        return None
    return sha256_file(lock) if lock.is_file() else None


# ============================================================================================== smoke

def smoke_checks_pass(checks: Dict[str, Dict[str, Any]]) -> bool:
    """Every check entry must carry ``ok: True``. A NOT_MEASURED entry is ``ok: True`` with status NOT_MEASURED (CPU
    VRAM only) and is never a failure; on CUDA the VRAM entry must be measured (enforced by the caller)."""
    return all(bool(v.get("ok")) for v in checks.values())


def _smoke_result_path(run_dir: Path) -> Path:
    return run_dir / "smoke" / "SMOKE_RESULT.json"


def np_shape(v: Any) -> tuple:
    try:
        return tuple(v.shape)
    except AttributeError:
        return ()


def run_smoke(ctx: Ctx, *, fp: Dict[str, Any], sub_interval: bool) -> Dict[str, Any]:
    """Run SMOKE_STEPS optimizer steps in ``outputs/<run_id>/smoke/`` and write SMOKE_RESULT.json (verdict PASS/FAIL).
    The trainer's exceptions (OOMStop, NonFiniteError, BudgetStop, Interrupted, ...) propagate to the caller."""
    import torch

    from .baseline import MODEL_INPUT_KEYS
    from .data import collate
    from . import p3_checkpoint as CK

    smoke_dir = ctx.run_dir / "smoke"
    if smoke_dir.exists():
        superseded = ctx.run_dir / f"smoke_superseded_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
        shutil.move(str(smoke_dir), str(superseded))
    smoke_dir.mkdir(parents=True, exist_ok=True)
    is_cuda = ctx.device == "cuda"
    expected_dev = "cuda" if is_cuda else "cpu"
    t_start = time.monotonic()
    state: Dict[str, Any] = {"init": None, "first_forward": None}

    def hook(event: str, step: int, out: Any) -> Any:
        if ctx.hooks is not None:                  # test hook first (may raise, e.g. a mock OOM)
            out = ctx.hooks(event, step, out)
        if event == "after_forward" and state["first_forward"] is None:
            state["first_forward"] = {"step": step, "output_device": str(out["drivable"].device)}
            state["init"] = {k: v.detach().clone().cpu() for k, v in ctx.trainer.model.named_parameters()}
        return out

    tr = _make_trainer(ctx, out_dir=smoke_dir, evaluate=False, resume=None, hooks=hook, smoke=True)
    ctx.trainer = tr
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(torch.device("cuda"))
    outcome = tr.run()
    wall_total = time.monotonic() - t_start

    checks: Dict[str, Dict[str, Any]] = {}
    param_devs = sorted({p.device.type for p in tr.model.parameters()})
    out_dev = (state["first_forward"] or {}).get("output_device", "")
    checks["tensors_on_device"] = {"ok": param_devs == [expected_dev] and out_dev.startswith(expected_dev),
                                   "params_device": param_devs, "first_output_device": out_dev or None}
    checks["forward_backward_ok"] = {"ok": outcome.global_step == SMOKE_STEPS, "global_step": outcome.global_step,
                                     "planned_steps": SMOKE_STEPS}
    losses = [r["loss_total"] for r in tr.steps_log]
    terms_ok = all(v is not None and math.isfinite(v) for r in tr.steps_log for v in r["loss_terms"].values())
    checks["loss_finite"] = {"ok": bool(losses) and terms_ok and all(
        v is not None and math.isfinite(v) for v in losses), "loss_total_per_step": losses}
    gn = [r["grad_norm"] for r in tr.steps_log]
    gr = getattr(tr, "grad_report", None) or {}
    checks["grads_finite"] = {"ok": bool(gn) and all(math.isfinite(v) for v in gn) and gr.get("verdict") == "PASS",
                              "grad_norm_per_step": gn, "grad_report_verdict": gr.get("verdict"),
                              "unexpected": gr.get("unexpected_no_or_zero_gradient")}
    init = state["init"] or {}
    delta_max, delta_sum = 0.0, 0.0
    for name, p in tr.model.named_parameters():
        if name in init:
            d = (p.detach().cpu() - init[name]).abs()
            if d.numel():
                delta_max = max(delta_max, float(d.max()))
                delta_sum += float(d.sum())
    checks["optimizer_changed_weights"] = {"ok": delta_max > 0.0 and delta_sum > 0.0,
                                           "max_abs_delta": delta_max, "sum_abs_delta": delta_sum}
    checks["no_oom"] = {"ok": True, "note": "an OOM raises before this point and is recorded as exit 6"}
    ck_path = smoke_dir / "checkpoints" / "last.pt"
    try:
        ck = CK.load_checkpoint(ck_path)           # sidecar digest first, then weights_only
        fin = tr.model.state_dict()
        same = set(ck["model"]) == set(fin) and all(torch.equal(ck["model"][k], fin[k]) for k in fin)
        opt_keys_ok = set(ck["optimizer"]["state"]) == set(tr.optimizer.state_dict()["state"])
        rt = {"ok": bool(same and opt_keys_ok and int(ck["step"]) == SMOKE_STEPS),
              "checkpoint": str(ck_path), "sidecar": ck_path.with_name(ck_path.name + ".sha256.json").is_file(),
              "model_tensors_equal": bool(same), "optimizer_state_keys_equal": bool(opt_keys_ok),
              "step": int(ck["step"])}
    except Exception as exc:  # noqa: BLE001 - a failed check, recorded
        rt = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    checks["checkpoint_round_trip"] = rt
    pos, idx = tr.train_items[0]
    inputs, targets, masks = collate([tr.train_src[pos].sample(idx)])
    target_keys = sorted(set(targets) | set(masks))
    keys_ok = set(inputs) == set(MODEL_INPUT_KEYS) and not (set(inputs) & set(target_keys))
    checks["loader_keys_shapes"] = {"ok": keys_ok, "model_input_keys": sorted(inputs),
                                    "shapes": {k: list(np_shape(v)) for k, v in inputs.items()},
                                    "target_and_mask_keys_not_passed_to_model": target_keys}
    if is_cuda:
        alloc = torch.cuda.max_memory_allocated(torch.device("cuda")) / 1024 ** 3
        resv = torch.cuda.max_memory_reserved(torch.device("cuda")) / 1024 ** 3
        checks["vram_measured"] = {"ok": True, "status": "MEASURED", "max_memory_allocated_gb": round(alloc, 4),
                                   "max_memory_reserved_gb": round(resv, 4)}
    else:
        checks["vram_measured"] = {"ok": True, "status": "NOT_MEASURED", "note": "CPU run: no CUDA counters"}
    step_s = [r["wall_s"] for r in tr.steps_log]
    latency = {"per_step_wall_s": step_s, "median_s": (sorted(step_s)[len(step_s) // 2] if step_s else None),
               "note": "step 1 includes first-call overheads"}
    verdict = "PASS" if smoke_checks_pass(checks) and (not is_cuda or checks["vram_measured"]["status"] == "MEASURED") \
        else "FAIL"
    rec = {"schema": SCHEMA_SMOKE, "run_id": ctx.run_id, "label": ctx.label, "device": ctx.device, "verdict": verdict,
           "steps": outcome.global_step, "checks": checks, "step_latency": latency,
           "smoke_overrides": {"max_steps": SMOKE_STEPS, "warmup_steps": tr.s.warmup_steps,
                               "note": "smoke-only schedule (warm-up shortened to fit 4 steps); not the training schedule"},
           "fingerprint": fp, "fingerprint_sha256": _sha_obj(fp), "dataset_sha256": tr.ds["sha256"],
           "wall_s_total": round(wall_total, 3), "sub_interval_of_train_segment": sub_interval,
           "time_utc": utc_now()}
    write_json_atomic(_smoke_result_path(ctx.run_dir), rec)
    return rec


def _smoke_matches(run_dir: Path, fp_sha: str) -> bool:
    rec = _read_json(_smoke_result_path(run_dir))
    return bool(rec and rec.get("verdict") == "PASS" and rec.get("fingerprint_sha256") == fp_sha)


# ============================================================================================== artefacts

def _csv_write(path: Path, header: List[str], rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=header, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, path)


TRAIN_CSV_HEADER = ["label", "device", "epoch", "step", "cursor", "lr", "loss_total", "drivable_bce", "dynamic_bce",
                    "depth_ce", "uncertainty_bce", "grad_norm", "micro_batches", "mask_fraction", "observable_fraction",
                    "step_wall_s", "elapsed_s"]
VAL_CSV_HEADER = ["label", "device", "epoch", "val_loss", "drv_iou_frame_mean", "drv_iou_pooled", "dyn_iou_frame_mean",
                  "dyn_iou_pooled", "drv_precision_pooled", "drv_recall_pooled", "dyn_precision_pooled",
                  "dyn_recall_pooled", "n_frames", "best"]


def write_metrics(run_dir: Path, label: str, device: str, history: Optional[List[Dict[str, Any]]],
                  best_epoch: Optional[int]) -> Dict[str, int]:
    """metrics/train.csv: one row per optimizer step from train_log.jsonl (a step replayed after a resume keeps its
    last record). metrics/validation.csv: one row per evaluated epoch from eval/epoch_XXX_aggregate.json."""
    by_step: Dict[int, Dict[str, Any]] = {}
    log = run_dir / "train_log.jsonl"
    if log.is_file():
        for line in log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                by_step[int(rec["step"])] = rec
    rows = []
    for st in sorted(by_step):
        r = by_step[st]
        t = r.get("loss_terms", {})
        rows.append({"label": label, "device": device, "epoch": r["epoch"], "step": r["step"], "cursor": r["cursor"],
                     "lr": r["lr"], "loss_total": r["loss_total"], "drivable_bce": t.get("drivable_bce"),
                     "dynamic_bce": t.get("dynamic_bce"), "depth_ce": t.get("depth_ce"),
                     "uncertainty_bce": t.get("uncertainty_bce"), "grad_norm": r["grad_norm"],
                     "micro_batches": r["micro_batches"], "mask_fraction": r["mask_fraction"],
                     "observable_fraction": r["observable_fraction"], "step_wall_s": r["wall_s"],
                     "elapsed_s": r.get("elapsed_s")})
    _csv_write(run_dir / "metrics" / "train.csv", TRAIN_CSV_HEADER, rows)
    vrows: List[Dict[str, Any]] = []
    per_scene: Dict[str, Any] = {}
    for h in sorted(history or [], key=lambda x: int(x["epoch"])):
        ep = int(h["epoch"])
        agg = _read_json(run_dir / "eval" / f"epoch_{ep:03d}_aggregate.json") or {}
        pooled, fmean = agg.get("pooled", {}), agg.get("frame_mean", {})
        is_best = int(best_epoch is not None and ep == int(best_epoch))
        vrows.append({"label": label, "device": device, "epoch": ep, "val_loss": h.get("val_loss"),
                      "drv_iou_frame_mean": fmean.get("drv_iou_frame_mean"),
                      "drv_iou_pooled": pooled.get("drv_iou_pooled"),
                      "dyn_iou_frame_mean": fmean.get("dyn_iou_frame_mean"),
                      "dyn_iou_pooled": pooled.get("dyn_iou_pooled"),
                      "drv_precision_pooled": pooled.get("drv_precision_pooled"),
                      "drv_recall_pooled": pooled.get("drv_recall_pooled"),
                      "dyn_precision_pooled": pooled.get("dyn_precision_pooled"),
                      "dyn_recall_pooled": pooled.get("dyn_recall_pooled"),
                      "n_frames": agg.get("n_frames"), "best": is_best})
        if is_best:
            per_scene = {"label": label, "device": device, "epoch": ep, "per_scene": agg.get("per_scene", {}),
                         "note": "per-scene metrics of the selected (best) epoch on p3_val"}
    _csv_write(run_dir / "metrics" / "validation.csv", VAL_CSV_HEADER, vrows)
    if per_scene:
        write_json_atomic(run_dir / "metrics" / "per_scene.json", per_scene)
    return {"train_rows": len(rows), "validation_rows": len(vrows)}


def _write_status(ctx: Ctx, status: str, code: int, reason: Optional[str], ledger: Optional[BudgetLedger],
                  extra: Optional[Dict[str, Any]] = None) -> None:
    tr = ctx.trainer
    prev = _read_json(ctx.run_dir / "status.json") or {}
    data = {
        "schema": "p3_release_status/1", "run_id": ctx.run_id, "label": ctx.label, "mode": ctx.mode,
        "device": ctx.device, "status": status, "exit_code": code, "stop_reason": reason, "stage": ctx.stage,
        "global_step": getattr(tr, "global_step", prev.get("global_step")),
        "epoch": getattr(tr, "epoch", prev.get("epoch")),
        "cursor": getattr(tr, "cursor", prev.get("cursor")),
        "best_value": getattr(tr, "best_value", prev.get("best_value")),
        "best_epoch": getattr(tr, "best_epoch", prev.get("best_epoch")),
        "budget": ledger.summary() if ledger is not None else prev.get("budget"),
        "smoke_verdict": (_read_json(_smoke_result_path(ctx.run_dir)) or {}).get("verdict", "NOT_RUN"),
        "updated_utc": utc_now(),
    }
    if extra:
        data.update(extra)
    write_json_atomic(ctx.run_dir / "status.json", data)


def _write_manifest(ctx: Ctx, fields: Dict[str, Any], stage_entry: Optional[Dict[str, Any]] = None) -> None:
    path = ctx.run_dir / "manifest.json"
    man = _read_json(path) or {"schema": SCHEMA_MANIFEST, "run_id": ctx.run_id, "label": ctx.label, "mode": ctx.mode,
                               "device": ctx.device, "start_utc": utc_now(), "stage_history": []}
    man.update(fields)
    if stage_entry is not None:
        man.setdefault("stage_history", []).append(stage_entry)
    man["updated_utc"] = utc_now()
    write_json_atomic(path, man)


def _rel_path(path: Path, root: Path) -> str:
    """Release-relative path for shipped artefacts (D8): no host paths in manifests or reports."""
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return "<outside release root>/" + Path(path).name


def _approval_block(ctx: Ctx) -> Dict[str, Any]:
    return {"file_sha256": ctx.approval_sha, "scope": SCOPE, "max_gpu_hours": ctx.approval_hours,
            "token": "NOT RECORDED (never written to any file)"}


def _stored_configs(run_dir: Path) -> List[Path]:
    return [p for p in [run_dir / "config.yaml", *sorted(run_dir.glob("config_resume_*.yaml"))] if p.is_file()]


def _copy_config(ctx: Ctx) -> None:
    """config.yaml = the first config of the run (verbatim, read-only). A changed config on a budget resume is kept
    as config_resume_<utc>.yaml next to it, so every config a checkpoint may refer to stays on disk."""
    dst = ctx.run_dir / "config.yaml"
    if not dst.exists():
        shutil.copyfile(ctx.cfg_path, dst)
        os.chmod(dst, 0o444)
    elif sha256_file(dst) != ctx.cfg_sha:
        alt = ctx.run_dir / f"config_resume_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.yaml"
        shutil.copyfile(ctx.cfg_path, alt)
        os.chmod(alt, 0o444)


# ============================================================================================== exception mapping

def _map_exception(exc: BaseException) -> tuple:
    """(exit code, status, stop reason) for an exception raised by the trainer or the release code."""
    from . import p3_trainer as T
    from ..datasets.p3_splits import P3SplitError
    from .p3_checkpoint import CheckpointMismatch
    from .p3_data import DataIntegrityError, DataPolicyError

    if isinstance(exc, ForcedStop):
        return EXIT_FORCED, "INTERRUPTED_FORCED", f"forced by a second {exc.signal_name}"
    if isinstance(exc, T.Interrupted):
        return EXIT_INTERRUPTED, "INTERRUPTED", f"{exc.signal_name} honoured at step {exc.global_step}"
    if isinstance(exc, T.OOMStop):
        return EXIT_OOM, "FAILED_OOM", "CUDA out of memory (OOM_RECORD.json)"
    if isinstance(exc, T.NonFiniteError):
        return EXIT_NONFINITE, "FAILED_NONFINITE", f"non-finite {exc.term} at step {exc.step}"
    if isinstance(exc, GpuIdentityMismatch):
        return EXIT_GPU_IDENTITY, "REFUSED_GPU_IDENTITY", str(exc)
    if isinstance(exc, BudgetSpent):
        return EXIT_BUDGET, "BUDGET_EXHAUSTED", str(exc)
    if isinstance(exc, T.BudgetStop):
        if exc.reason == "gpu_budget_ledger":
            return EXIT_BUDGET, "BUDGET_EXHAUSTED", exc.detail
        return EXIT_BUDGET, "STOPPED_BUDGET", f"{exc.reason}: {exc.detail}"
    if isinstance(exc, LedgerRefused):
        return EXIT_REFUSED, "REFUSED_BUDGET", str(exc)
    if isinstance(exc, CheckpointMismatch):
        return EXIT_REFUSED, "REFUSED_RESUME", str(exc)
    if isinstance(exc, P3SplitError):
        return EXIT_REFUSED, "REFUSED_CONFIG", f"split policy: {exc}"
    if isinstance(exc, DataIntegrityError):
        return EXIT_REFUSED, "REFUSED_CONFIG", f"data integrity: {exc}"
    if isinstance(exc, (T.ConfigError, DataPolicyError)):
        return EXIT_USAGE, "REFUSED_CONFIG", str(exc)
    if isinstance(exc, LedgerError):
        return EXIT_REFUSED, "REFUSED_BUDGET", str(exc)
    if isinstance(exc, PermissionError):
        return EXIT_REFUSED, "REFUSED_CONFIG", str(exc)
    return EXIT_ERROR, "FAILED_UNEXPECTED", f"{type(exc).__name__}: {exc}"


def _record_trainer_stop(tr: Any, exc: BaseException) -> None:
    """Write the trainer's own stop records. Budget stops save the last checkpoint (the state after the last applied
    step); non-finite faults write FAILURE_RECORD (the bad step was not applied). Interrupted and OOM already wrote
    their checkpoint or record inside the trainer."""
    if tr is None:
        return
    from . import p3_trainer as T

    if isinstance(exc, T.BudgetStop):
        tr.record_budget(exc)
    elif isinstance(exc, T.NonFiniteError):
        tr.record_nonfinite(exc)


def _is_budget_ledger_stop(exc: BaseException) -> bool:
    from . import p3_trainer as T

    return isinstance(exc, T.BudgetStop) and exc.reason == "gpu_budget_ledger"


# ============================================================================================== stages

def _install_signals(ctx: Ctx) -> Dict[int, Any]:
    prev: Dict[int, Any] = {}
    count = {"n": 0}

    def handler(signum, frame):  # noqa: ARG001 - signal handler signature
        name = signal.Signals(signum).name
        count["n"] += 1
        if count["n"] == 1:
            ctx.stop_signal = name
            print(f"[signal] {name}: stop requested. A resumable checkpoint is written at the next optimizer-step "
                  "boundary. Send the signal again to force exit (11).", flush=True)
        else:
            raise ForcedStop(name)

    for sig in (signal.SIGTERM, signal.SIGINT):
        prev[sig] = signal.getsignal(sig)
        signal.signal(sig, handler)
    return prev


def _restore_signals(prev: Dict[int, Any]) -> None:
    for sig, h in prev.items():
        signal.signal(sig, h)


def _stage_smoke(ctx: Ctx, ledger: BudgetLedger) -> int:
    ledger.assert_can_start()
    ledger.open_segment("smoke", stage="smoke", pid=os.getpid())
    fp: Dict[str, Any] = {}
    code, status, reason = EXIT_OK, "SMOKE_PASSED", None
    try:
        fp = fingerprint(ctx)
        rec = run_smoke(ctx, fp=fp, sub_interval=False)
        if rec["verdict"] != "PASS":
            code, status, reason = EXIT_SMOKE_FAILED, "SMOKE_FAILED", "a smoke check failed (smoke/SMOKE_RESULT.json)"
    except BaseException as exc:  # noqa: BLE001 - mapped; the segment is always closed below
        code, status, reason = _map_exception(exc)
        _record_trainer_stop(ctx.trainer, exc)
        if _is_budget_ledger_stop(exc):
            ledger.mark_exhausted(exc.detail)
        if not _smoke_result_path(ctx.run_dir).exists():
            write_json_atomic(_smoke_result_path(ctx.run_dir), {
                "schema": SCHEMA_SMOKE, "run_id": ctx.run_id, "label": ctx.label, "verdict": "FAIL",
                "exit_code": code, "reason": reason, "fingerprint": fp, "fingerprint_sha256": _sha_obj(fp) if fp else None,
                "time_utc": utc_now(), "checks": {}, "note": "stopped by an exception; no training ran"})
        if code == EXIT_ERROR:
            traceback.print_exc()
    finally:
        ledger.close_segment(outcome=f"{status} exit {code}")
    prev = _read_json(ctx.run_dir / "status.json") or {}
    if prev.get("status") in (None, "CREATED", "SMOKE_PASSED", "SMOKE_FAILED"):
        _write_status(ctx, status, code, reason, ledger)
    _write_manifest(ctx, {"environment": fp or None, "config": {"path": _rel_path(ctx.cfg_path, ctx.root), "sha256": ctx.cfg_sha},
                          "approval": _approval_block(ctx), "budget": {"cap": ctx.cap, "ledger": "budget/ledger.json"},
                          "cpu_mini_overrides": _mini_overrides() if ctx.is_mini else None},
                    stage_entry={"stage": "smoke", "utc": utc_now(), "exit_code": code, "status": status})
    print(f"[{ctx.label}] smoke {status} (exit {code}) {reason or ''}".rstrip(), flush=True)
    return code


def _stage_train(ctx: Ctx, ledger: BudgetLedger) -> int:
    from . import p3_checkpoint as CK

    run_dir = ctx.run_dir
    last = run_dir / "checkpoints" / "last.pt"
    man = _read_json(run_dir / "manifest.json") or {}
    if ctx.resume:
        if not last.is_file():
            print(f"[{ctx.label}] refused: --resume but there is no checkpoint ({last}). Nothing to resume; the run is "
                  "never silently restarted from zero. Use a new --run-id for a fresh run.")
            return EXIT_REFUSED
        if man.get("status") in ("COMPLETED", "EVALUATED"):
            print(f"[{ctx.label}] refused: the run is {man.get('status')}; nothing to resume.")
            return EXIT_REFUSED
    elif last.is_file():
        print(f"[{ctx.label}] usage: {run_dir} already holds training progress (checkpoints/last.pt). "
              "Use --resume, or a new --run-id.")
        return EXIT_USAGE

    accept_from: Optional[str] = None
    if ctx.resume:
        ck_cfg = CK.load_checkpoint(last).get("config_sha256")       # sidecar verified before deserialising
        if ck_cfg != ctx.cfg_sha:
            # the config changed since the checkpoint: allowed ONLY as a budget-cap raise after exhaustion
            stored = [yaml.safe_load(p.read_text(encoding="utf-8")) for p in _stored_configs(run_dir)
                      if sha256_file(p) == ck_cfg]
            if not stored:
                print("[config] refused: no stored config copy matches the checkpoint's config sha256.")
                return EXIT_REFUSED
            if _strip_budget_cap(stored[0]) != _strip_budget_cap(ctx.cfg):
                print("[config] refused: the config changed on resume, and not only in budget.max_gpu_hours_cap. "
                      "A resume needs the same config sha256 (docs/P3_GPU_APPROVAL.md).")
                return EXIT_REFUSED
            if ledger.data["status"] != "BUDGET_EXHAUSTED":
                print("[config] refused: the config changed, but the run was not stopped by the budget. A changed "
                      "config is accepted only to raise the budget cap after BUDGET_EXHAUSTED.")
                return EXIT_REFUSED
            accept_from = ck_cfg
        raised = ledger.assert_resumable(ctx.cap)      # LedgerRefused unless the cap is strictly raised
        if raised:
            if accept_from is None:
                print(f"[{ctx.label}] refused: the cap was raised but the config sha256 did not change. Raising the "
                      "cap is a config edit (budget.max_gpu_hours_cap) with a renewed approval.")
                return EXIT_REFUSED
            ledger.set_cap(ctx.cap, reason=f"resume after exhaustion with config sha256 {ctx.cfg_sha[:12]}")
    ledger.assert_can_start()

    _copy_config(ctx)
    _write_manifest(ctx, {"config": {"path": _rel_path(ctx.cfg_path, ctx.root), "sha256": ctx.cfg_sha, "copy": "config.yaml"},
                          "approval": _approval_block(ctx), "budget": {"cap": ctx.cap, "ledger": "budget/ledger.json"},
                          "cpu_mini_overrides": _mini_overrides() if ctx.is_mini else None, "status": "RUNNING"},
                    stage_entry={"stage": "train", "utc": utc_now(), "resume": ctx.resume,
                                 "config_change_accepted_from": accept_from})
    _write_status(ctx, "RUNNING", 0, None, ledger)

    ledger.open_segment("train", stage="train", pid=os.getpid())
    code, status, reason = EXIT_OK, "COMPLETED", None
    smoke_s: Optional[float] = None
    try:
        fp = fingerprint(ctx)
        write_json_atomic(run_dir / "environment.json", fp)
        if not _smoke_matches(run_dir, _sha_obj(fp)):
            t0 = ledger.clock()
            rec = run_smoke(ctx, fp=fp, sub_interval=True)     # charged inside this train segment (sub-interval)
            smoke_s = round(ledger.clock() - t0, 4)
            if rec["verdict"] != "PASS":
                raise _SmokeFailed("smoke failed: no training was started")
        else:
            print(f"[{ctx.label}] smoke skipped: PASS record with the same environment fingerprint", flush=True)
        tr = _make_trainer(ctx, out_dir=run_dir, evaluate=True, resume=last if ctx.resume else None,
                           hooks=ctx.hooks, accept_config_change_from=accept_from)
        ctx.trainer = tr
        outcome = tr.run()
        code, status, reason = outcome.exit_code, "COMPLETED", outcome.stop_reason
        print(f"[{ctx.label}] status {outcome.status} stop_reason {outcome.stop_reason} global_step "
              f"{outcome.global_step} best {outcome.best_value} (epoch {outcome.best_epoch})", flush=True)
    except _SmokeFailed as exc:
        code, status, reason = EXIT_SMOKE_FAILED, "SMOKE_FAILED", str(exc)
    except BaseException as exc:  # noqa: BLE001 - mapped; the segment is always closed below
        code, status, reason = _map_exception(exc)
        _record_trainer_stop(ctx.trainer, exc)
        if _is_budget_ledger_stop(exc):
            ledger.mark_exhausted(exc.detail)
        if code == EXIT_ERROR:
            traceback.print_exc()
    finally:
        seg_elapsed = ledger.close_segment(outcome=f"{status} exit {code}")
        if ledger.data["segments"]:
            ledger.data["segments"][-1]["smoke_s_inside_segment"] = smoke_s
            ledger.flush()
    tr = ctx.trainer
    counts: Dict[str, Any]
    try:
        counts = write_metrics(run_dir, ctx.label, ctx.device, getattr(tr, "history", None),
                               getattr(tr, "best_epoch", None))
    except Exception:  # noqa: BLE001 - derived artefacts; a failure is shown, not hidden
        traceback.print_exc()
        counts = {"error": "metrics not written (see traceback)"}
    ds = getattr(tr, "ds", None) or {}
    _write_status(ctx, status, code, reason, ledger, {"metrics": counts, "segment_elapsed_s": seg_elapsed,
                                                       "smoke_s_inside_segment": smoke_s})
    _write_manifest(ctx, {
        "status": status, "exit_code": code, "stop_reason": reason,
        "steps": {"global_step": getattr(tr, "global_step", None), "total_steps_planned": getattr(tr, "total_steps", None),
                  "steps_per_epoch": getattr(tr, "steps_per_epoch", None), "epoch": getattr(tr, "epoch", None),
                  "cursor": getattr(tr, "cursor", None)},
        "dataset": {"sha256": ds.get("sha256"), "n_files": ds.get("n_files"),
                    "verified_against_lock": ds.get("verified_against_lock"), "lock_sha256": ds.get("lock_sha256"),
                    "scene_ids": ds.get("scene_ids")},
        "split_manifest": {"path": getattr(getattr(tr, "s", None), "manifest", None),
                           "sha256": (getattr(tr, "manifest", None) or {}).get("_manifest_sha256")},
        "code_tree": getattr(tr, "code", None),
        "best": {"value": getattr(tr, "best_value", None), "epoch": getattr(tr, "best_epoch", None),
                 "checkpoint": getattr(tr, "best_path", None)},
        "forced_resume_mismatches": getattr(tr, "forced_mismatches", []),
        "budget": ledger.summary(), "accounting": ACCOUNTING_NOTE,
        "eval_cells": "observable (ground_fov); candidate-pipeline visibility not computed (protocol 5.2 open)"},
        stage_entry={"stage": "train-finished", "utc": utc_now(), "exit_code": code, "status": status})
    print(f"[{ctx.label}] train {status} (exit {code}) {reason or ''}".rstrip(), flush=True)
    return code


ACCOUNTING_NOTE = ("GPU time = monotonic wall time of each process segment (smoke, train, evaluate) recorded in "
                   "budget/ledger.json; policy in openrealityview.training.p3_budget_ledger (module docstring).")


class _SmokeFailed(RuntimeError):
    pass


def _stage_evaluate(ctx: Ctx, ledger: BudgetLedger) -> int:
    man = _read_json(ctx.run_dir / "manifest.json") or {}
    if not (ctx.run_dir / "checkpoints" / "best.pt").is_file():
        print(f"[{ctx.label}] refused: no checkpoints/best.pt in {ctx.run_dir}.")
        return EXIT_REFUSED
    if man.get("status") not in ("COMPLETED", "EVALUATED"):
        print(f"[{ctx.label}] refused: training status is {man.get('status')!r}; evaluate needs COMPLETED.")
        return EXIT_REFUSED
    if man.get("config", {}).get("sha256") not in (None, ctx.cfg_sha):
        print(f"[{ctx.label}] refused: the config differs from the one the run was trained with.")
        return EXIT_REFUSED
    try:
        entry = getattr(importlib.import_module(EVALUATE_MODULE), "main")
    except (ImportError, AttributeError) as exc:
        print(f"[{ctx.label}] status: NOT_IMPLEMENTED. {EVALUATE_MODULE} is not importable ({exc}). "
              "No evaluation ran and no GPU time was charged.")
        _write_status(ctx, "NOT_IMPLEMENTED", EXIT_NOT_IMPLEMENTED, "evaluate module missing", ledger)
        return EXIT_NOT_IMPLEMENTED
    ledger.assert_can_start()
    ledger.open_segment("evaluate", stage="evaluate", pid=os.getpid())
    code, status, reason = EXIT_OK, "EVALUATED", None
    try:
        ret = entry(["--run-dir", str(ctx.run_dir), "--config", str(ctx.cfg_path), "--root", str(ctx.root),
                     "--device", ctx.device, "--label", ctx.label, "--run-id", ctx.run_id, "--approve-gpu"])
        code = int(ret) if ret is not None else EXIT_OK
        if code != EXIT_OK:
            status, reason = "EVAL_FAILED", f"evaluate returned {code}"
    except BaseException as exc:  # noqa: BLE001
        code, status, reason = _map_exception(exc)
        if _is_budget_ledger_stop(exc):
            ledger.mark_exhausted(exc.detail)
        if code == EXIT_ERROR:
            traceback.print_exc()
    finally:
        ledger.close_segment(outcome=f"{status} exit {code}")
    _write_status(ctx, status, code, reason, ledger)
    if code == EXIT_OK:
        _write_manifest(ctx, {"status": "EVALUATED"}, stage_entry={"stage": "evaluate", "utc": utc_now(), "exit_code": 0})
    print(f"[{ctx.label}] evaluate {status} (exit {code}) {reason or ''}".rstrip(), flush=True)
    return code


def _stage_status(root: Path, run_arg: str, mode: str) -> int:
    run_dir = root / "outputs" / run_id_dir_name(run_arg, mode)
    if not run_dir.is_dir():
        print(f"usage: no run directory {run_dir}")
        return EXIT_USAGE
    st = _read_json(run_dir / "status.json") or {}
    smoke = _read_json(_smoke_result_path(run_dir)) or {}
    ledger = _read_json(run_dir / "budget" / "ledger.json") or {}
    ck = run_dir / "checkpoints"
    segs = ledger.get("segments", [])
    print(json.dumps({
        "run_dir": str(run_dir), "label": st.get("label"), "status": st.get("status", "NO_STATUS"),
        "exit_code": st.get("exit_code"), "stop_reason": st.get("stop_reason"), "global_step": st.get("global_step"),
        "epoch": st.get("epoch"), "best_value": st.get("best_value"), "best_epoch": st.get("best_epoch"),
        "smoke_verdict": smoke.get("verdict", "NOT_RUN"),
        "checkpoints": sorted(p.name for p in ck.glob("*.pt")) if ck.is_dir() else [],
        "budget": {"status": ledger.get("status"), "cap_s": (ledger.get("cap") or {}).get("effective_s"),
                   "segments": len(segs),
                   "closed_or_recovered_s": round(sum(float(x.get("elapsed_s") or 0) for x in segs
                                                      if x.get("status") != "OPEN"), 3)},
    }, indent=2, sort_keys=True))
    return EXIT_OK


# ============================================================================================== CLI

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="openrealityview.training.p3_release_run",
                                description="P3-G2 release orchestrator (smoke | train | evaluate | status).")
    p.add_argument("stage", choices=["smoke", "train", "evaluate", "status"])
    p.add_argument("--config", default="config/p3_full.yaml", help="P3 config, relative to --root (default: %(default)s)")
    p.add_argument("--run-id", required=True, help="run identifier; the run directory is outputs/<run_id>/")
    p.add_argument("--device", choices=["cuda", "cpu"], help="default: cuda for --mode full, cpu for cpu-mini")
    p.add_argument("--mode", choices=["full", "cpu-mini"], default="full")
    p.add_argument("--resume", action="store_true", help="continue the run in its own directory (train only)")
    p.add_argument("--approve-gpu", action="store_true",
                   help="feed the approval gate (scope train_bev). Never bypasses the gate.")
    p.add_argument("--root", default=None, help="release root (default: the root of this module's package)")
    p.add_argument("--preflight", default=None,
                   help="cuda only: the preflight.json of this run; its gpu.name must equal torch's device name (exit 21)")
    return p


def _usage(msg: str) -> int:
    print(f"usage: {msg}")
    return EXIT_USAGE


def main(argv: Optional[Sequence[str]] = None, *, hooks: Any = None) -> int:
    raw = list(argv) if argv is not None else list(sys.argv[1:])
    try:
        args = build_parser().parse_args(raw)
    except SystemExit as exc:
        return EXIT_OK if exc.code in (0, None) else EXIT_USAGE
    root = Path(args.root).resolve() if args.root else REPO_ROOT
    if not RUN_ID_RE.match(args.run_id):
        return _usage("--run-id must match [A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
    mode = MINI_MODE_NAME if args.mode == "cpu-mini" else "full"
    if args.stage == "status":
        return _stage_status(root, args.run_id, mode)
    device = args.device or ("cpu" if mode == MINI_MODE_NAME else "cuda")
    if mode == "full" and device != "cuda":
        return _usage("--mode full is GPU only (--device cuda). Developer runs: --mode cpu-mini --device cpu.")
    if mode == MINI_MODE_NAME and device != "cpu":
        return _usage("--mode cpu-mini refuses --device cuda (developer mode runs on the CPU only).")
    if args.stage == "smoke" and args.resume:
        return _usage("smoke has no --resume (it always runs fresh in an isolated directory)")
    if args.stage != "train" and args.resume:
        return _usage("--resume applies to the train stage only")

    cfg_path = Path(args.config)
    cfg_path = cfg_path if cfg_path.is_absolute() else root / cfg_path
    if not cfg_path.is_file():
        return _usage(f"config not found: {cfg_path}")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or cfg.get("mode") != FULL_MODE_CONFIG:
        return _usage(f"{cfg_path} must be the mode {FULL_MODE_CONFIG!r} config (configs/p3_full.yaml)")
    try:
        cfg_cap = float((cfg.get("budget") or {})["max_gpu_hours_cap"])
    except (KeyError, TypeError, ValueError):
        return _usage("config budget.max_gpu_hours_cap is required (0.5 for the reviewed budget)")

    dev_env = os.environ.get(DEV_BUDGET_ENV)
    if dev_env is not None and mode != MINI_MODE_NAME:
        return _usage(f"{DEV_BUDGET_ENV} is honoured only in cpu-mini mode (refused in full mode)")
    dev_override: Optional[float] = None
    if dev_env is not None:
        try:
            dev_override = float(dev_env)
        except ValueError:
            return _usage(f"{DEV_BUDGET_ENV} must be a number of seconds")

    run_dir_name = run_id_dir_name(args.run_id, mode)
    run_dir = root / "outputs" / run_dir_name
    label = LABEL_MINI if mode == MINI_MODE_NAME else LABEL_FULL

    # ---- the approval gate: every GPU-using stage; the gate is never bypassed
    approval_sha: Optional[str] = None
    approval_hours: Optional[float] = None
    if args.stage in ("smoke", "train", "evaluate"):
        decision = check_gpu_approval(scope=SCOPE, config_path=cfg_path, flag_present=bool(args.approve_gpu))
        if not decision.approved:
            print(decision.as_text())
            print("No GPU stage was started (no directory created). See docs/P3_GPU_APPROVAL.md section 9.")
            return EXIT_REFUSED
        approval_file = Path(os.environ[ENV_APPROVAL_FILE]) if os.environ.get(ENV_APPROVAL_FILE) else DEFAULT_APPROVAL_FILE
        approval_sha = sha256_file(approval_file)
        approval_hours = float((read_approval_record() or {}).get("max_gpu_hours", 0))
    try:
        cap = effective_cap(approval_hours, cfg_cap, dev_override_s=dev_override if mode == MINI_MODE_NAME else None) \
            if args.stage != "status" else None
    except LedgerError as exc:
        return _usage(str(exc))

    # ---- device checks: never a silent fallback to another device
    from . import p3_trainer as T

    preflight_name: Optional[str] = None
    if device == "cuda":
        # D5: CUDA enumerates devices in the same order as nvidia-smi (PCI bus id), so the preflight index is the CUDA index
        order = os.environ.get("CUDA_DEVICE_ORDER")
        if order not in (None, "", "PCI_BUS_ID"):
            return _usage(f"CUDA_DEVICE_ORDER={order} is not supported; the release requires PCI_BUS_ID (nvidia-smi order)")
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if args.preflight:
            pf = _read_json(Path(args.preflight))
            preflight_name = ((pf or {}).get("gpu") or {}).get("name")
            if not preflight_name:
                return _usage(f"--preflight {args.preflight}: no gpu.name recorded (run the hardware preflight first)")
        os.environ.setdefault(*T.CUBLAS_DETERMINISM_ENV)
        code, msg = T.gpu_preflight(gate_approved=True, gate_text="", device="cuda", has_out=True, env=dict(os.environ),
                                    cuda_available=T._cuda_available, torch_present=T._torch_present)
        if code:
            print(msg)
            return code
    else:
        if args.preflight:
            return _usage("--preflight applies to --device cuda only")
        msg = T.cuda_visible_refusal(os.environ, lambda: False)   # CUDA is never queried on this path
        if msg:
            print(msg)
            return EXIT_REFUSED
        if not T._torch_present():
            print("error: torch is not installed; cpu-mini needs torch (nothing was run)")
            return EXIT_NO_CUDA

    ctx = Ctx(stage=args.stage, run_id=args.run_id, mode=mode, device=device, label=label, root=root, cfg_path=cfg_path,
              cfg=cfg, cfg_sha=sha256_file(cfg_path), run_dir=run_dir, resume=bool(args.resume), cap=cap,
              approval_sha=approval_sha, approval_hours=approval_hours, preflight_gpu_name=preflight_name, hooks=hooks)
    if args.stage == "evaluate" and not run_dir.is_dir():
        return _usage(f"no run directory {run_dir} (train first)")
    if args.stage == "train":          # refusals that must create nothing: checked before any directory exists
        last_ck = run_dir / "checkpoints" / "last.pt"
        if args.resume and not last_ck.is_file():
            print(f"[{label}] refused: --resume but there is no checkpoint ({last_ck}). Nothing to resume; the run "
                  "is never silently restarted from zero. Use a new --run-id for a fresh run.")
            return EXIT_REFUSED
        if not args.resume and last_ck.is_file():
            print(f"[{label}] usage: {run_dir} already holds training progress (checkpoints/last.pt). "
                  "Use --resume, or a new --run-id.")
            return EXIT_USAGE
    lock = _RunLock(run_dir)
    try:
        lock.acquire()
    except PermissionError as exc:
        print(f"refused: {exc}")
        return EXIT_REFUSED
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "logs").mkdir(exist_ok=True)
        write_effective_config(ctx)                     # D7: cpu-mini only; config.yaml is never rewritten
        try:
            ledger = BudgetLedger.load_or_create(run_dir / "budget" / "ledger.json", run_id=run_dir_name, label=label,
                                                 mode=mode, cap=cap, clock=_clock, approval_sha256=approval_sha)
            ctx.ledger = ledger
            recovered = ledger.recover_open_segments()
            # D3: the approval's pool = charged seconds of every other run under this approval sha and mode
            ledger.attach_approval_pool(root / "outputs")
        except LedgerError as exc:          # unreadable or foreign ledger: fail closed, nothing started
            print(f"[{label}] REFUSED_BUDGET: {exc}")
            return EXIT_REFUSED
        prev = _install_signals(ctx)
        log_fh = open(run_dir / "logs" / "train.log", "a", encoding="utf-8")
        try:
            with contextlib.redirect_stdout(_Tee(sys.stdout, log_fh)):
                print(f"== p3_release_run {args.stage} run_id={args.run_id} label={label} device={device} "
                      f"utc={utc_now()}", flush=True)
                if recovered:
                    print(f"[{label}] recovered {len(recovered)} segment(s) left open by a dead process "
                          "(charged last heartbeat + slack)", flush=True)
                print(f"[{label}] cap: effective {cap['effective_h']:.4f} h ({cap['source']}); this run spent "
                      f"{ledger.spent_s():.1f} s; approval pool {ledger.approval_spent_s():.1f} s (cumulative, same "
                      "approval and mode)", flush=True)
                if args.stage == "smoke":
                    return _stage_smoke(ctx, ledger)
                if args.stage == "train":
                    return _stage_train(ctx, ledger)
                return _stage_evaluate(ctx, ledger)
        except ForcedStop as exc:
            print(f"[{label}] FORCED STOP by a second {exc.signal_name}: exit 11. The last checkpoint on disk is "
                  "the resume point.")
            return EXIT_FORCED
        except BaseException as exc:  # noqa: BLE001 - refusals raised before a stage (e.g. LedgerRefused)
            code, status, reason = _map_exception(exc)
            print(f"[{label}] {status}: {reason}")
            if status == "BUDGET_EXHAUSTED" and ctx.stage in ("smoke", "train", "evaluate"):
                _write_status(ctx, status, code, reason, ledger)      # nothing started; the refusal is on record
            if code == EXIT_ERROR:
                traceback.print_exc()
            return code
        finally:
            _restore_signals(prev)
            log_fh.close()
    finally:
        lock.release()


if __name__ == "__main__":
    sys.exit(main())
