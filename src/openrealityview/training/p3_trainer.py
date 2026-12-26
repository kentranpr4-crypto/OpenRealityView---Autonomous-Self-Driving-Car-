"""P3 LSS-BEV trainer: CPU smoke path and the GATED GPU path share one loop.

Exit codes (``train_bev`` returns them unchanged)::

    0 ok (completed, early stopping, or a halt requested by a test hook)
    1 unexpected error (traceback)
    2 usage or configuration error (including caps exceeded, holdout/p26_test named in the config, bad batch size)
    3 refused (gate or policy; no training started)
    4 not implemented (legacy train_bev.yaml path only; see train_bev.py)
    5 torch missing, or the GPU path was requested but CUDA is unavailable (the run is NOT moved to CPU)
    6 CUDA out of memory (emergency record + last good checkpoint pointer written)
    7 non-finite loss or gradient (failure record with step, term and last good checkpoint written)
    8 budget stop: wall-clock, GPU-hours (approval file) or VRAM cap reached (stop record written)

Labels: every output is labelled ``CPU_SMOKE_PLUMBING_ONLY`` (cpu_smoke) or ``GPU_PILOT`` (gpu_pilot).
Torch and numpy are imported lazily; importing this module never imports torch and never touches CUDA.

Model call: ``model_call`` is the only place the trainer calls the network. It accepts exactly ``INPUT_KEYS``
(``training.baseline.MODEL_INPUT_KEYS``) and calls ``forward_with_aux`` with them. Targets, masks and actors are never
arguments of the call (tests/test_p3_train_leak.py).
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..datasets.p3_splits import P3SplitError, load_p3_manifest
from .gate import check_gpu_approval, read_approval_record
from .p3_repro import (REPO_ROOT, RunManifest, code_tree_sha256, environment_record, sha256_file, utc_now,
                       write_json_atomic)
from .p3_checkpoint import (CheckpointMismatch, capture_rng_state, check_resume_compatibility, load_checkpoint,
                            restore_rng_state, save_checkpoint)
from .p3_data import (DEFAULT_LOCK, DEFAULT_LOCK_RECORD, DataIntegrityError, DataPolicyError, EpochSampler, TRAIN_SPLIT, VAL_SPLIT,
                      build_items, dataset_hash, open_split)
from .p3_losses import TERM_NAMES, LossWeights, compute_losses

__all__ = [
    "EXIT_OK", "EXIT_ERROR", "EXIT_USAGE", "EXIT_REFUSED", "EXIT_NOT_IMPLEMENTED", "EXIT_NO_TORCH", "EXIT_OOM",
    "EXIT_NONFINITE", "EXIT_BUDGET",
    "LABEL_CPU", "LABEL_GPU", "CPU_SMOKE_CAPS", "ConfigError", "NonFiniteError", "BudgetStop", "OOMStop", "Interrupted",
    "p3_paths",
    "Settings", "parse_settings", "model_call", "cpu_preflight", "gpu_preflight", "cuda_visible_refusal",
    "budget_decision", "vram_decision", "exit_code_for", "P3Trainer", "Outcome", "run_cli",
    "expected_zero_grad_rows",
]

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_REFUSED = 0, 1, 2, 3
EXIT_NOT_IMPLEMENTED, EXIT_NO_TORCH, EXIT_OOM, EXIT_NONFINITE, EXIT_BUDGET = 4, 5, 6, 7, 8

LABEL_CPU = "CPU_SMOKE_PLUMBING_ONLY"
LABEL_GPU = "GPU_PILOT"

#: Hard caps for the CPU smoke path. Enforced in code; a config above a cap is a usage error (exit 2).
CPU_SMOKE_CAPS: Dict[str, Any] = {
    "max_steps": 40,
    "max_train_scenes": 4,
    "max_val_scenes": 2,
    "max_frames_per_scene": 4,
    "max_temporal_frames": 4,
    "max_image_hw": (72, 128),
    "max_threads": 4,
    "max_epochs": 5,
}


class ConfigError(ValueError):
    """Configuration or usage error: exit 2."""


class NonFiniteError(RuntimeError):
    def __init__(self, term: str, step: int, detail: str = ""):
        self.term, self.step, self.detail = term, int(step), detail
        super().__init__(f"non-finite {term} at step {step}" + (f": {detail}" if detail else ""))


class BudgetStop(RuntimeError):
    def __init__(self, reason: str, detail: str = ""):
        self.reason, self.detail = reason, detail
        super().__init__(f"budget stop: {reason}" + (f" ({detail})" if detail else ""))


class OOMStop(RuntimeError):
    pass


class Interrupted(RuntimeError):
    """A stop was requested (e.g. SIGTERM) and honoured at an optimizer-step boundary. The resumable checkpoint
    (``last_checkpoint``) was written before this is raised. Used by the release orchestrator (exit 10)."""

    def __init__(self, signal_name: str, global_step: int, epoch: int, cursor: int, last_checkpoint: Optional[str]):
        self.signal_name, self.global_step, self.epoch, self.cursor = signal_name, int(global_step), int(epoch), int(cursor)
        self.last_checkpoint = last_checkpoint
        super().__init__(f"interrupted by {signal_name} at step {global_step} (epoch {epoch}, cursor {cursor})")


# --------------------------------------------------------------------------------------------- settings

@dataclass(frozen=True)
class Settings:
    mode: str
    label: str
    run_name: str
    seed: int
    device: str
    threads: int
    deterministic: bool
    amp: bool
    lr: float
    weight_decay: float
    betas: Tuple[float, float]
    clip: float
    epochs: int
    warmup_steps: int
    min_lr_ratio: float
    patience: int
    accum: int
    batch_size: int
    weights: LossWeights
    observable_mode: str
    manifest: str
    manifest_sha256: str
    train_split: str
    val_split: str
    max_train_scenes: Optional[int]
    max_val_scenes: Optional[int]
    max_frames_per_scene: Optional[int]
    log_every_steps: int
    checkpoint_every_steps: int
    eval_every_epoch: bool
    max_wall_minutes: Optional[float]
    max_vram_gb: Optional[float]
    image_hw: Tuple[int, int]
    temporal_frames: int
    max_steps: Optional[int] = None
    context_overhead_gb: float = 0.0   # budget_inputs.context_overhead_gb: added to reserved VRAM for the cap check
    min_epochs: int = 0            # early stopping cannot trigger before this many epochs (counted from epoch 1)
    min_delta: float = 0.0         # an IoU gain must exceed best + min_delta to count as an improvement


def _opt(d: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, Mapping) or k not in cur or cur[k] is None:
            return default
        cur = cur[k]
    return cur


def parse_settings(cfg: Mapping[str, Any], *, mode: str, device: str, threads: int,
                   max_steps: Optional[int] = None) -> Settings:
    """Validate a P3 config and build :class:`Settings`. Raises :class:`ConfigError` (exit 2) on any problem."""
    if cfg.get("mode") != mode:
        raise ConfigError(f"config mode is {cfg.get('mode')!r}, expected {mode!r}")
    p3 = _opt(cfg, "p3", default=None)
    if not isinstance(p3, Mapping):
        raise ConfigError("config has no 'p3' section")
    train_split, val_split = str(p3.get("train_split")), str(p3.get("val_split"))
    if (train_split, val_split) != (TRAIN_SPLIT[0], VAL_SPLIT[0]):
        raise ConfigError(f"train_split/val_split must be {TRAIN_SPLIT[0]!r}/{VAL_SPLIT[0]!r}, "
                          f"got {train_split!r}/{val_split!r} (holdout and p26_test are never read by the trainer)")
    batch = _opt(cfg, "batch", default={})
    accum = int(batch.get("grad_accum_steps", 1))
    bsz = int(batch.get("size", 1))
    if bsz != 1:
        raise ConfigError("batch.size must be 1: scenes differ in calibration, and one batch must share one rig "
                          "(training.data.collate). Use grad_accum_steps for effective batch size.")
    if accum < 1:
        raise ConfigError("grad_accum_steps must be >= 1")
    amp = bool(batch.get("amp", False))
    if amp and device != "cuda":
        raise ConfigError("amp is only allowed on the GPU path")
    precision = str(batch.get("precision", "fp32"))
    if precision not in ("fp32",) and not (amp and device == "cuda"):
        raise ConfigError(f"precision {precision!r} is not supported without amp on the GPU path")
    opt = _opt(cfg, "optimizer", default={})
    if str(opt.get("name", "adamw")) != "adamw":
        raise ConfigError("only optimizer.name adamw is implemented")
    sch = _opt(cfg, "schedule", default={})
    if str(sch.get("scheduler", "cosine")) != "cosine":
        raise ConfigError("only schedule.scheduler cosine is implemented")
    epochs = int(sch["epochs"])
    warmup = int(sch.get("warmup_steps", 0))
    losses = _opt(cfg, "losses", default={})
    w = LossWeights(
        drivable=float(_opt(losses, "drivable_bce", "weight", default=1.0)),
        dynamic=float(_opt(losses, "dynamic_occupancy_bce", "weight", default=1.0)),
        dynamic_pos_weight=float(_opt(losses, "dynamic_occupancy_bce", "pos_weight", default=4.0)),
        depth=float(_opt(losses, "depth_ce", "weight", default=0.0)),
        uncertainty=float(_opt(losses, "uncertainty_bce", "weight", default=0.0)),
        use_warp_mask=bool(losses.get("use_warp_mask", False)),
    )
    observable_mode = str(losses.get("observable_mode", "ground_fov"))
    runtime = _opt(cfg, "runtime", default={})
    budget = _opt(cfg, "budget", default={})
    H, W = (int(v) for v in cfg["data"]["image_hw"])
    T = int(cfg["data"]["temporal_frames"])
    manifest_sha = str(p3.get("manifest_sha256", ""))
    s = Settings(
        mode=mode,
        label=LABEL_CPU if device == "cpu" else LABEL_GPU,
        run_name=str(cfg.get("run_name", "p3_run")),
        seed=int(cfg.get("seed", 0)),
        device=device,
        threads=int(threads),
        deterministic=bool(runtime.get("deterministic", True)),
        amp=amp,
        lr=float(opt.get("lr", 3e-4)),
        weight_decay=float(opt.get("weight_decay", 0.0)),
        betas=tuple(float(b) for b in opt.get("betas", [0.9, 0.999])),
        clip=float(opt.get("grad_clip_norm", 0.0) or 0.0),
        epochs=epochs,
        warmup_steps=warmup,
        min_lr_ratio=float(sch.get("min_lr_ratio", 0.0)),
        patience=int(_opt(cfg, "early_stopping", "patience", default=sch.get("early_stopping_patience", 3))),
        context_overhead_gb=float(_opt(cfg, "budget_inputs", "context_overhead_gb", default=0.0)),
        min_epochs=int(_opt(cfg, "early_stopping", "min_epochs", default=0)),
        min_delta=float(_opt(cfg, "early_stopping", "min_delta", default=0.0)),
        accum=accum,
        batch_size=bsz,
        weights=w,
        observable_mode=observable_mode,
        manifest=str(p3.get("manifest", "")),
        manifest_sha256=manifest_sha,
        train_split=train_split,
        val_split=val_split,
        max_train_scenes=_opt(p3, "max_train_scenes", default=None),
        max_val_scenes=_opt(p3, "max_val_scenes", default=None),
        max_frames_per_scene=_opt(p3, "max_frames_per_scene", default=None),
        log_every_steps=int(runtime.get("log_every_steps", 1)),
        checkpoint_every_steps=int(runtime.get("checkpoint_every_steps", 0)),
        eval_every_epoch=bool(runtime.get("eval_every_epoch", True)),
        max_wall_minutes=_opt(budget, "max_wall_minutes", default=None),
        max_vram_gb=_opt(budget, "max_vram_gb", default=None),
        image_hw=(H, W),
        temporal_frames=T,
        max_steps=max_steps,
    )
    if observable_mode not in ("ground_fov", "lift_reachable"):
        raise ConfigError("losses.observable_mode must be ground_fov or lift_reachable")
    if not s.manifest or not s.manifest_sha256:
        raise ConfigError("p3.manifest and p3.manifest_sha256 are required (the split manifest is pinned)")
    if s.epochs < 1:
        raise ConfigError("schedule.epochs must be >= 1")
    if s.warmup_steps < 0:
        raise ConfigError("schedule.warmup_steps must be >= 0")
    if str(_opt(cfg, "early_stopping", "tie_breaker", default="val_loss")) != "val_loss":
        raise ConfigError("early_stopping.tie_breaker must be val_loss (the only implemented rule)")
    if s.patience < 1 or s.min_epochs < 0 or s.min_delta < 0:
        raise ConfigError("early_stopping: patience must be >= 1, min_epochs and min_delta must be >= 0")
    return s


def _rel_under(root: Path, value: Any, what: str) -> Path:
    """A config path: relative to ``root``. Absolute paths are refused (the release config must be relocatable)."""
    p = Path(str(value))
    if p.is_absolute():
        raise ConfigError(f"{what} must be relative to the root directory, got an absolute path")
    return root / p


def p3_paths(cfg: Mapping[str, Any], root: Union[str, Path]) -> Dict[str, Any]:
    """Resolve the data paths of a P3 config against ``root``. Defaults equal the P3-G0 repository layout, so a config
    without the release keys (``configs/p3_pilot.yaml``, ``configs/p3_cpu_smoke.yaml``) resolves exactly as before.

    Keys (``p3`` section): ``scenes_root`` (default ``runs/p3g0/scenes``), ``data_lock`` (default
    ``<scenes_root>/DATA_LOCK.sha256``), ``data_lock_record`` (default ``runs/p3g0/splits/P3_DATA_LOCK_RECORD.json``),
    ``dataset_dir_map`` (default none: manifest dataset dirs are used as they are).
    """
    r = Path(root)
    p3 = cfg.get("p3") or {}
    scenes_root = _rel_under(r, p3["scenes_root"], "p3.scenes_root") if p3.get("scenes_root") else r / "runs/p3g0/scenes"
    lock = _rel_under(r, p3["data_lock"], "p3.data_lock") if p3.get("data_lock") else scenes_root / "DATA_LOCK.sha256"
    lock_rec = (_rel_under(r, p3["data_lock_record"], "p3.data_lock_record") if p3.get("data_lock_record")
                else r / "runs/p3g0/splits/P3_DATA_LOCK_RECORD.json")
    dmap = p3.get("dataset_dir_map") or None
    if dmap is not None:
        dmap = {str(k): str(v) for k, v in dict(dmap).items()}
        for k, v in dmap.items():
            if Path(v).is_absolute() or Path(k).is_absolute():
                raise ConfigError("p3.dataset_dir_map entries must be relative paths")
    return {"root": r, "scenes_root": scenes_root, "lock": lock, "lock_record": lock_rec, "dir_map": dmap}


#: cuBLAS needs this variable for deterministic algorithms (torch raises at the first cuBLAS call without it).
CUBLAS_DETERMINISM_ENV = ("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def cpu_caps_violations(s: Settings, total_steps: int) -> List[str]:
    caps = CPU_SMOKE_CAPS
    bad = []
    if total_steps > caps["max_steps"]:
        bad.append(f"total optimizer steps {total_steps} > cap {caps['max_steps']}")
    if s.max_train_scenes is None or int(s.max_train_scenes) > caps["max_train_scenes"]:
        bad.append(f"p3.max_train_scenes must be set and <= {caps['max_train_scenes']}")
    if s.max_val_scenes is None or int(s.max_val_scenes) > caps["max_val_scenes"]:
        bad.append(f"p3.max_val_scenes must be set and <= {caps['max_val_scenes']}")
    if s.max_frames_per_scene is None or int(s.max_frames_per_scene) > caps["max_frames_per_scene"]:
        bad.append(f"p3.max_frames_per_scene must be set and <= {caps['max_frames_per_scene']}")
    if s.temporal_frames > caps["max_temporal_frames"]:
        bad.append(f"temporal_frames {s.temporal_frames} > cap {caps['max_temporal_frames']}")
    if s.image_hw[0] > caps["max_image_hw"][0] or s.image_hw[1] > caps["max_image_hw"][1]:
        bad.append(f"image_hw {s.image_hw} > cap {caps['max_image_hw']}")
    if s.threads > caps["max_threads"]:
        bad.append(f"runtime.threads {s.threads} > cap {caps['max_threads']}")
    if s.epochs > caps["max_epochs"]:
        bad.append(f"schedule.epochs {s.epochs} > cap {caps['max_epochs']}")
    if s.amp or s.device != "cpu":
        bad.append("the CPU smoke path runs on CPU with amp off")
    return bad


# --------------------------------------------------------------------------------------------- decisions (pure)

def cuda_visible_refusal(env: Mapping[str, str], cuda_available: Callable[[], bool]) -> Optional[str]:
    """CPU-smoke refusal (F13): CUDA_VISIBLE_DEVICES must be exactly the empty string.

    Any other value, including an unset variable, is refused WITHOUT querying CUDA (``cuda_available`` is never called
    here). Only the exact empty string lets the CPU path run, and then CUDA is never queried by this code path.
    """
    visible = env.get("CUDA_VISIBLE_DEVICES")
    if visible != "":
        return ("refused: --cpu-smoke requires CUDA_VISIBLE_DEVICES to be exactly the empty string "
                f"(found {'unset' if visible is None else repr(visible)}); export CUDA_VISIBLE_DEVICES= "
                "(the GPU stays hidden; nothing was run)")
    return None


def cpu_preflight(cfg: Mapping[str, Any], *, has_out: bool, device: Optional[str], gpu_approval_flag: bool,
                  env: Mapping[str, str], cuda_available: Callable[[], bool],
                  torch_present: Callable[[], bool]) -> Tuple[int, str]:
    """Decision for ``--cpu-smoke``. Returns (exit code, message). Pure: all environment reads are injected."""
    if cfg.get("mode") != "cpu_smoke":
        return EXIT_REFUSED, (f"refused: config mode is {cfg.get('mode')!r}; --cpu-smoke needs 'mode: cpu_smoke'")
    if gpu_approval_flag:
        return EXIT_REFUSED, "refused: a cpu_smoke config is not a GPU run; drop --i-have-gpu-approval"
    if device not in (None, "cpu"):
        return EXIT_USAGE, "usage: --cpu-smoke always runs on the CPU; --device must be cpu or omitted"
    if not has_out:
        return EXIT_USAGE, "usage: --cpu-smoke needs --out <dir>"
    msg = cuda_visible_refusal(env, cuda_available)
    if msg:
        return EXIT_REFUSED, msg
    if not torch_present():
        return EXIT_NO_TORCH, "error: torch is not installed; the CPU smoke path needs torch (nothing was run)"
    return 0, "ok"


def gpu_preflight(*, gate_approved: bool, gate_text: str, device: Optional[str], has_out: bool,
                  env: Mapping[str, str], cuda_available: Callable[[], bool],
                  torch_present: Callable[[], bool]) -> Tuple[int, str]:
    """Decision for the GPU path (after the gate has been evaluated). Pure: environment reads are injected.

    With a valid approval but no usable CUDA, the run is NOT moved to CPU: exit 5 with a message.
    """
    if not gate_approved:
        return EXIT_REFUSED, gate_text
    if device not in (None, "cuda"):
        return EXIT_USAGE, "usage: the GPU path needs --device cuda (or omit it)"
    if not has_out:
        return EXIT_USAGE, "usage: the GPU path needs --out <dir>"
    if env.get("CUDA_VISIBLE_DEVICES") == "":
        return EXIT_NO_TORCH, ("error: CUDA_VISIBLE_DEVICES is empty (GPU hidden). Approved, but refusing to run on "
                               "CPU silently. Nothing was launched.")
    if not torch_present():
        return EXIT_NO_TORCH, "error: torch is not installed. Nothing was launched."
    if not cuda_available():
        return EXIT_NO_TORCH, ("error: approved, but torch.cuda.is_available() is False. Refusing to fall back to "
                               "CPU. Nothing was launched.")
    return 0, "ok"


def budget_decision(elapsed_s: float, max_wall_minutes: Optional[float], gpu_hours_cap: Optional[float]) -> Optional[str]:
    """Return a stop reason when the wall-clock or GPU-hours budget is reached, else None.

    GPU-hours are approximated by wall-clock hours of the GPU loop (no GPU-side accounting is implemented).
    """
    if max_wall_minutes is not None and elapsed_s / 60.0 > float(max_wall_minutes):
        return f"wall-clock {elapsed_s / 60.0:.2f} min > max_wall_minutes {max_wall_minutes}"
    if gpu_hours_cap is not None and elapsed_s / 3600.0 > float(gpu_hours_cap):
        return f"{elapsed_s / 3600.0:.4f} h > max_gpu_hours {gpu_hours_cap} (approval file)"
    return None


def vram_decision(reserved_gb: float, max_vram_gb: Optional[float], overhead_gb: float = 0.0) -> Optional[str]:
    """Stop if reserved VRAM plus the CUDA context/cuDNN overhead exceeds the cap (torch.cuda.memory_reserved)."""
    total = float(reserved_gb) + float(overhead_gb)
    if max_vram_gb is not None and total > float(max_vram_gb):
        return (f"reserved VRAM {reserved_gb:.3f} GB + overhead {overhead_gb:.3f} GB = {total:.3f} GB "
                f"> max_vram_gb {max_vram_gb}")
    return None


def exit_code_for(exc: BaseException) -> int:
    if isinstance(exc, NonFiniteError):
        return EXIT_NONFINITE
    if isinstance(exc, OOMStop):
        return EXIT_OOM
    if isinstance(exc, BudgetStop):
        return EXIT_BUDGET
    if isinstance(exc, (ConfigError,)):
        return EXIT_USAGE
    if isinstance(exc, (DataPolicyError,)):
        return EXIT_USAGE
    return EXIT_ERROR


def expected_zero_grad_rows(semantic_classes: int, uncertainty_weight: float) -> Dict[str, List[int]]:
    """Rows of the 1x1 head (drivable, dynamic, semantic[K], uncertainty) that get no gradient by design."""
    K = int(semantic_classes)
    rows = list(range(2, 2 + K))
    if float(uncertainty_weight) <= 0:
        rows.append(2 + K)
    return {"heads.weight": rows, "heads.bias": rows}


# --------------------------------------------------------------------------------------------- model call

def model_call(model: Any, inputs: Mapping[str, Any]) -> Dict[str, Any]:
    """The ONLY network call of the trainer. ``inputs`` must be exactly the model input keys (no targets)."""
    from ..training.baseline import MODEL_INPUT_KEYS

    if set(inputs) != set(MODEL_INPUT_KEYS):
        raise KeyError(f"model_call accepts exactly {sorted(MODEL_INPUT_KEYS)}, got {sorted(inputs)}")
    return model.forward_with_aux(images=inputs["images"], scatter_index=inputs["scatter_index"],
                                  warp_grids=inputs["warp_grids"])


def _finite_scalar(x: Any) -> bool:
    import torch

    return bool(torch.isfinite(x).all())


# --------------------------------------------------------------------------------------------- outcome

@dataclass
class Outcome:
    status: str
    exit_code: int
    stop_reason: Optional[str]
    global_step: int
    epoch: int
    best_value: Optional[float]
    best_epoch: Optional[int]
    last_checkpoint: Optional[str]
    best_checkpoint: Optional[str]
    model: Any = None
    optimizer: Any = None
    scheduler: Any = None
    steps_log: List[Dict[str, Any]] = field(default_factory=list)


# --------------------------------------------------------------------------------------------- trainer

class P3Trainer:
    """One training run in ``out_dir``. Construct, then call :meth:`run` (raises NonFiniteError / BudgetStop / OOMStop)."""

    def __init__(self, *, cfg: Mapping[str, Any], cfg_path: Union[str, Path], settings: Settings,
                 out_dir: Union[str, Path], argv: Sequence[str], resume: Optional[Union[str, Path]] = None,
                 force_resume: bool = False, hooks: Optional[Callable[[str, int, Any], Any]] = None,
                 evaluate: bool = True, halt_after_step: Optional[int] = None,
                 gpu_hours_cap: Optional[float] = None, root: Optional[Union[str, Path]] = None,
                 budget_check: Optional[Callable[[], Optional[str]]] = None,
                 stop_check: Optional[Callable[[], Optional[str]]] = None,
                 accept_config_change_from: Optional[str] = None):
        self.cfg = dict(cfg)
        # root: data and manifest paths are resolved against it (release layout); default = the repository root
        self.root = Path(root) if root is not None else REPO_ROOT
        # budget_check() -> reason or None, called after every optimizer step and after validation (release ledger)
        self.budget_check = budget_check
        # stop_check() -> signal name or None, honoured at optimizer-step boundaries (checkpoint, then Interrupted)
        self.stop_check = stop_check
        # resume only: the checkpoint's config sha256 may differ from this run's config (budget cap raise, see _restore)
        self.accept_config_change_from = accept_config_change_from
        self.cfg_path = Path(cfg_path)
        self.s = settings
        self.out = Path(out_dir)
        self.argv = list(argv)
        self.resume = Path(resume) if resume else None
        self.force_resume = bool(force_resume)
        self.hooks = hooks
        self.evaluate = bool(evaluate)
        self.halt_after_step = halt_after_step
        self.gpu_hours_cap = gpu_hours_cap
        self.prepared = False
        self.env: Optional[Dict[str, Any]] = None
        self.last_good: Optional[str] = None
        self.best_path: Optional[str] = None
        self.global_step = 0
        self.epoch = 0
        self.cursor = 0
        self.best_value: Optional[float] = None
        self.best_epoch: Optional[int] = None
        self.bad_epochs = 0
        self.best_val_loss: Optional[float] = None
        self.history: List[Dict[str, Any]] = []
        self.steps_log: List[Dict[str, Any]] = []
        self.forced_mismatches: List[str] = []
        self.clock: Callable[[], float] = time.monotonic   # injectable for tests (budget clock)
        self._t0: Optional[float] = None                  # start of the current process's train loop
        self.elapsed_prior = 0.0                          # cumulative train-loop seconds of earlier processes

    # ----------------------------------------------------------------- setup

    def _prepare(self) -> None:
        import torch

        s = self.s
        paths = p3_paths(self.cfg, self.root)
        self.paths = paths
        manifest = load_p3_manifest(self.root / s.manifest)
        if manifest["_manifest_sha256"] != s.manifest_sha256:
            raise ConfigError(f"split manifest sha256 {manifest['_manifest_sha256'][:12]} != pinned "
                              f"{s.manifest_sha256[:12]} in the config")
        self.manifest = manifest
        train_dirs = open_split(manifest, TRAIN_SPLIT[0], TRAIN_SPLIT[1], max_scenes=s.max_train_scenes,
                                root=self.root, dataset_dir_map=paths["dir_map"])
        val_dirs = open_split(manifest, VAL_SPLIT[0], VAL_SPLIT[1], max_scenes=s.max_val_scenes,
                              root=self.root, dataset_dir_map=paths["dir_map"])
        from ..training.data import BevSceneSource

        self.train_src = [BevSceneSource(d, self.cfg, observable_mode=s.observable_mode) for d in train_dirs]
        self.val_src = [BevSceneSource(d, self.cfg, observable_mode=s.observable_mode) for d in val_dirs]
        self.train_items = build_items(len(self.train_src), [src.sample_indices() for src in self.train_src],
                                       frames_cap=s.max_frames_per_scene)
        self.val_items = build_items(len(self.val_src), [src.sample_indices() for src in self.val_src],
                                     frames_cap=s.max_frames_per_scene)
        if not self.train_items or not self.val_items:
            raise DataPolicyError("train or val item list is empty")
        self.train_dirs, self.val_dirs = train_dirs, val_dirs
        # F2: every byte the run will read is verified against DATA_LOCK.sha256 (a mismatch raises DataIntegrityError)
        self.ds = dataset_hash(list(train_dirs) + list(val_dirs), scenes_root=paths["scenes_root"],
                               lock_path=paths["lock"], lock_record_path=paths["lock_record"], require_lock=True)
        self.cfg_sha = sha256_file(self.cfg_path)
        self.code = code_tree_sha256()
        self.sampler = EpochSampler(len(self.train_items), s.seed)
        self.steps_per_epoch = int(math.ceil(len(self.train_items) / s.accum))
        planned = s.epochs * self.steps_per_epoch
        self.total_steps = min(planned, int(s.max_steps)) if s.max_steps else planned
        if s.warmup_steps >= self.total_steps:
            raise ConfigError(f"schedule.warmup_steps {s.warmup_steps} must be < total optimizer steps "
                              f"{self.total_steps} (B6)")
        if s.device == "cpu":
            caps = cpu_caps_violations(s, self.total_steps)
            if caps:
                raise ConfigError("; ".join(caps))
        self.dev = torch.device(s.device)
        self.prepared = True

    def _build_objects(self) -> None:
        import torch

        from ..models.lss_bev import LSSBEV

        torch.set_num_threads(self.s.threads)
        torch.manual_seed(self.s.seed)
        np.random.seed(self.s.seed)
        self.model = LSSBEV.from_config(self.cfg)
        if self.s.device == "cuda" and self.s.deterministic:
            # Deterministic mode on CUDA raises for grid_sample backward and bilinear interpolate backward. The model
            # offers parameter-free equivalents (gather warp, fixed-conv 2x upsample; CPU-verified in tests). Only the
            # CUDA path uses them; the CPU path keeps the defaults.
            self.model.warp_impl = "gather"
            self.model.head_upsample = "fixed_conv"
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        self.model = self.model.to(self.dev)
        self.model.train()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        s = self.s
        self.optimizer = torch.optim.AdamW(self.params, lr=s.lr, weight_decay=s.weight_decay, betas=s.betas)
        warm, total, floor = s.warmup_steps, self.total_steps, s.min_lr_ratio

        def lr_factor(step: int) -> float:
            if warm > 0 and step < warm:
                return (step + 1) / warm
            progress = min(1.0, max(0.0, (step - warm) / max(1, total - warm)))
            return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_factor)
        self.scaler = torch.cuda.amp.GradScaler() if (s.amp and self.dev.type == "cuda") else None
        # captured while the run's flags are in effect (run() restores the process flags afterwards)
        self.env = environment_record(device=s.device, torch_threads=torch.get_num_threads(),
                                      cuda_queried=self.dev.type == "cuda")

    # ----------------------------------------------------------------- checkpoints

    def _payload(self, epoch: int, cursor: int) -> Dict[str, Any]:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict() if self.scaler is not None else None,
            "step": self.global_step,
            "epoch": int(epoch),
            "cursor": int(cursor),
            "best_value": self.best_value,
            "best_epoch": self.best_epoch,
            "bad_epochs": self.bad_epochs,
            "best_val_loss": self.best_val_loss,
            "best_path": self.best_path,
            "elapsed_s": self._elapsed(),
            "history": list(self.history),
            "rng": capture_rng_state(self.dev.type),
            "config_sha256": self.cfg_sha,
            "dataset_hash": self.ds["sha256"],
            "code_tree_sha256": self.code["sha256"],
            "split_manifest_sha256": self.manifest["_manifest_sha256"],
            "label": self.s.label,
            "total_steps": self.total_steps,
            "seed": self.s.seed,
        }

    def _save_last(self, epoch: int, cursor: int) -> None:
        rec = save_checkpoint(self.out / "checkpoints" / "last.pt", self._payload(epoch, cursor))
        self.last_good = rec["path"]

    def _save_best(self, epoch: int) -> None:
        # the weights are the end-of-epoch state, so the position is the start of the NEXT epoch (resumable as such)
        rec = save_checkpoint(self.out / "checkpoints" / "best.pt", self._payload(epoch + 1, 0))
        self.best_path = rec["path"]

    def _restore(self, path: Path) -> None:
        ck = load_checkpoint(path)
        if ck.get("label") != self.s.label:
            raise CheckpointMismatch([f"label {ck.get('label')!r} != {self.s.label!r} (a dev-run checkpoint is never "
                                      "resumed as a GPU run, or the reverse)"])
        ck_cfg = ck.get("config_sha256")
        if self.accept_config_change_from is not None and ck_cfg == self.accept_config_change_from:
            # Release budget-cap resume: the caller has verified that the only config change is
            # budget.max_gpu_hours_cap. The change is recorded; dataset and code-tree checks still apply.
            self.forced_mismatches = check_resume_compatibility(
                ck, config_sha256=ck_cfg, dataset_hash=self.ds["sha256"], code_tree_sha256=self.code["sha256"],
                force=self.force_resume)
            self.forced_mismatches.append(f"config_sha256 {str(ck_cfg)[:12]} -> {self.cfg_sha[:12]} "
                                          "(budget.max_gpu_hours_cap raised; accepted by the release orchestrator)")
        else:
            self.forced_mismatches = check_resume_compatibility(
                ck, config_sha256=self.cfg_sha, dataset_hash=self.ds["sha256"], code_tree_sha256=self.code["sha256"],
                force=self.force_resume)
        if int(ck.get("total_steps", -1)) != int(self.total_steps):
            mism = f"total_steps {ck.get('total_steps')} != {self.total_steps} (schedule differs)"
            if not self.force_resume:
                raise CheckpointMismatch([mism])
            self.forced_mismatches.append(mism)
        self.model.load_state_dict(ck["model"])
        self.optimizer.load_state_dict(ck["optimizer"])
        self.scheduler.load_state_dict(ck["scheduler"])
        if self.scaler is not None and ck.get("scaler") is not None:
            self.scaler.load_state_dict(ck["scaler"])
        self.global_step = int(ck["step"])
        self.epoch = int(ck["epoch"])
        self.cursor = int(ck["cursor"])
        self.best_value = ck.get("best_value")
        self.best_epoch = ck.get("best_epoch")
        self.bad_epochs = int(ck.get("bad_epochs", 0))
        self.best_val_loss = ck.get("best_val_loss")
        self.best_path = ck.get("best_path")
        self.elapsed_prior = float(ck.get("elapsed_s", 0.0))
        self.history = list(ck.get("history", []))
        restore_rng_state(ck["rng"], self.dev.type)
        self.last_good = str(path)

    # ----------------------------------------------------------------- one micro-batch and one optimizer step

    def _to_device(self, inputs: Mapping[str, Any]) -> Dict[str, Any]:
        import torch

        return {k: torch.as_tensor(np.asarray(v), device=self.dev) for k, v in inputs.items()}

    def _micro(self, item: Tuple[int, int], scale: float, want_depth: bool) -> Dict[str, Any]:
        """Forward, loss (checked finite term by term), backward scaled by 1/accum. Returns the logged values."""
        import torch

        from ..training.data import collate

        pos, idx = item
        src = self.train_src[pos]
        sample = src.sample(idx)
        inputs, targets, masks = collate([sample])
        aux = None
        if want_depth:
            depth = src.p3_targets(idx, depth=True)
            aux = {"depth_bin": depth["depth_bin"][None]}
        step_in_progress = self.global_step + 1
        ctx = (torch.autocast(device_type="cuda", dtype=torch.float16)
               if (self.s.amp and self.dev.type == "cuda") else contextlib.nullcontext())
        with ctx:
            out = model_call(self.model, self._to_device(inputs))
            if self.hooks is not None:
                out = self.hooks("after_forward", step_in_progress, out)
            lo = compute_losses(out, targets, masks, aux, self.s.weights, device=self.dev)
        for name in TERM_NAMES:
            if name in lo.terms and not _finite_scalar(lo.terms[name]):
                raise NonFiniteError(name, step_in_progress, f"epoch {self.epoch} cursor {self.cursor}")
        if not _finite_scalar(lo.total):
            raise NonFiniteError("total", step_in_progress, f"epoch {self.epoch} cursor {self.cursor}")
        loss = lo.total * scale
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()
        return {"terms": {k: float(v) for k, v in lo.terms.items()}, "total": float(lo.total.detach()),
                "mask_fraction": lo.mask_fraction, "observable_fraction": lo.observable_fraction,
                "enabled": lo.enabled}

    def _grad_report_step1(self) -> None:
        """C5: finite/nonzero check per parameter after step 1 (before the update). Expected zero rows are listed."""
        import torch

        K = int(self.cfg["model"]["heads"]["semantic_occupancy_classes"])
        names = dict(self.model.named_parameters())
        per = {}
        unexpected = []
        for name, p in names.items():
            g = p.grad
            if g is None:
                per[name] = {"grad": "none"}
                unexpected.append(name)
                continue
            fin = bool(torch.isfinite(g).all())
            nrm = float(g.norm())
            per[name] = {"grad": "finite" if fin else "NON_FINITE", "norm": nrm, "nonzero": nrm > 0.0}
            if not fin or nrm == 0.0:
                if name not in ("heads.weight", "heads.bias"):
                    unexpected.append(name)
        expected = expected_zero_grad_rows(K, self.s.weights.uncertainty)
        head_rows = {}
        for hname, rows in expected.items():
            g = names[hname].grad
            row_norm = g.reshape(g.shape[0], -1).norm(dim=1).tolist()
            zero_rows = [i for i, v in enumerate(row_norm) if v == 0.0]
            head_rows[hname] = {"zero_rows": zero_rows, "expected_zero_rows": rows,
                                "unexpected_zero_rows": sorted(set(zero_rows) - set(rows)),
                                "row_norms": [round(v, 9) for v in row_norm]}
            if head_rows[hname]["unexpected_zero_rows"]:
                unexpected.append(f"{hname} rows {head_rows[hname]['unexpected_zero_rows']}")
        rep = {"label": self.s.label, "step": 1, "per_parameter": per, "head_rows": head_rows,
               "unexpected_no_or_zero_gradient": unexpected,
               "verdict": "PASS" if not unexpected else "FAIL"}
        write_json_atomic(self.out / "grad_report_step1.json", rep)
        self.grad_report = rep

    def _optimizer_step(self, epoch: int, cursor_after: int, micro: List[Dict[str, Any]], t0: float) -> None:
        import torch

        step = self.global_step + 1
        if step == 1:
            self._grad_report_step1()
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
        if self.s.clip > 0:
            norm = torch.nn.utils.clip_grad_norm_(self.params, max_norm=self.s.clip)
        else:
            norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in self.params if p.grad is not None]))
        if not bool(torch.isfinite(norm)):
            bad = [n for n, p in self.model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
            raise NonFiniteError("grad_norm", step, f"first non-finite parameter(s): {bad[:3]}")
        lr = float(self.optimizer.param_groups[0]["lr"])
        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.global_step = step
        # position is updated before any check can raise, so a checkpoint written on a stop is consistent with the
        # applied step (resume continues at cursor_after, never re-applies the same micro-batches)
        self.epoch, self.cursor = epoch, cursor_after
        keys = TERM_NAMES
        terms = {k: float(np.mean([m["terms"][k] for m in micro])) for k in keys}
        rec = {
            "event": "optimizer_step", "label": self.s.label, "step": step, "epoch": epoch,
            "cursor": cursor_after, "lr": lr, "grad_norm": float(norm), "loss_total": float(np.mean([m["total"] for m in micro])),
            "elapsed_s": round(self._elapsed(), 4),
            "loss_terms": terms, "micro_batches": len(micro),
            "mask_fraction": float(np.mean([m["mask_fraction"] for m in micro])),
            "observable_fraction": float(np.mean([m["observable_fraction"] for m in micro])),
            "wall_s": round(time.perf_counter() - t0, 4),
        }
        self.steps_log.append(rec)
        if self.s.log_every_steps and step % self.s.log_every_steps == 0:
            with (self.out / "train_log.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
            print(f"[{self.s.label}] step {step}/{self.total_steps} epoch {epoch} "
                  f"loss {rec['loss_total']:.6f} grad_norm {rec['grad_norm']:.4f} lr {lr:.3e}", flush=True)
        if self.dev.type == "cuda":
            self._gpu_checks()
        self._external_budget_check()

    def _external_budget_check(self) -> None:
        """The release ledger check (both devices). Raises BudgetStop with reason ``gpu_budget_ledger``."""
        if self.budget_check is not None:
            why = self.budget_check()
            if why:
                raise BudgetStop("gpu_budget_ledger", why)

    def _stop_requested(self) -> Optional[str]:
        return self.stop_check() if self.stop_check is not None else None

    def _elapsed(self) -> float:
        """Cumulative train-loop seconds: earlier processes (from the checkpoint) plus this process."""
        if self._t0 is None:
            return float(self.elapsed_prior)
        return float(self.elapsed_prior + (self.clock() - self._t0))

    def _gpu_checks(self) -> None:
        import torch

        gb = 1024 ** 3
        allocated = torch.cuda.max_memory_allocated(self.dev) / gb     # logged for diagnosis
        reserved = torch.cuda.memory_reserved(self.dev) / gb           # the cap is checked on reserved + overhead
        overhead = float(self.s.context_overhead_gb)
        self.steps_log[-1].update({"vram_allocated_peak_gb": round(allocated, 4),
                                   "vram_reserved_gb": round(reserved, 4),
                                   "vram_overhead_gb": round(overhead, 4),
                                   "vram_check_gb": round(reserved + overhead, 4)})
        why = vram_decision(reserved, self.s.max_vram_gb, overhead_gb=overhead)
        if why:
            raise BudgetStop("max_vram_gb", why)
        why = budget_decision(self._elapsed(), self.s.max_wall_minutes, self.gpu_hours_cap)
        if why:
            raise BudgetStop("wall_or_gpu_hours", why)

    # ----------------------------------------------------------------- evaluation

    def _evaluate(self, epoch: int) -> Dict[str, Any]:
        import torch

        from ..training.data import collate
        from ..training.p3_eval import aggregate, frame_metrics

        rows: List[Dict[str, Any]] = []
        vloss: List[float] = []
        grid = dict(self.cfg["grid"])
        T = self.s.temporal_frames
        want_depth = self.s.weights.depth > 0
        self.model.eval()
        try:
            with torch.no_grad():
                for pos, idx in self.val_items:
                    src = self.val_src[pos]
                    sample = src.sample(idx)
                    inputs, targets, masks = collate([sample])
                    aux = None
                    if want_depth:
                        aux = {"depth_bin": src.p3_targets(idx, depth=True)["depth_bin"][None]}
                    out = model_call(self.model, self._to_device(inputs))
                    lo = compute_losses(out, targets, masks, aux, self.s.weights, device=self.dev)
                    vloss.append(float(lo.total))
                    actors = src.p3_targets(idx, actors=True)["actors"]
                    pred = {"drivable_prob": torch.sigmoid(out["drivable"][0, 0]).cpu().numpy(),
                            "dynamic_prob": torch.sigmoid(out["dynamic"][0, 0]).cpu().numpy()}
                    target = {"drivable": targets["drivable"][0], "dynamic": targets["dynamic"][0], "actors": actors}
                    mk = {"observable": masks["observable"][0]}
                    meta = {"scene_id": sample.meta["scene_id"], "frame_index": int(src.frame_id(idx)),
                            "split": self.s.val_split, "bev_spec": grid, "temporal_frames": T}
                    rows.append(frame_metrics(pred, target, mk, meta))
        finally:
            self.model.train()
        agg = aggregate(rows)
        tag = f"epoch_{epoch:03d}"
        write_json_atomic(self.out / "eval" / f"{tag}_rows.json",
                          {"label": self.s.label, "split": self.s.val_split, "eval_cells": "observable (ground_fov); "
                           "candidate-pipeline visibility&~unknown NOT computed (protocol 5.2 open)", "rows": rows})
        write_json_atomic(self.out / "eval" / f"{tag}_aggregate.json", {"label": self.s.label, **agg})
        finite = [v for v in vloss if math.isfinite(v)]
        return {"epoch": epoch, "label": self.s.label,
                "primary_drv_iou_frame_mean": agg["primary"]["drv_iou_frame_mean"],
                "val_loss": float(np.mean(finite)) if finite else None,
                "n_frames": agg["n_frames"], "scenes": agg["scenes"]}

    def _select(self, epoch: int, metrics: Dict[str, Any]) -> bool:
        """Early stopping and best-checkpoint selection on the val primary metric (per-frame mean IoU).

        Improvement (epoch index ``epoch``, 0-based):
          * primary > best + min_delta; or
          * tie-breaker: primary == best (within 1e-12) AND val loss < best val loss.
        The first finite epoch is always an improvement. Non-finite values never improve.
        Patience counting starts only after ``min_epochs`` epochs (epochs 1..min_epochs are not counted), so an
        all-zero IoU start cannot stop training before min_epochs. Returns True when training must stop.
        """
        self.history.append(metrics)
        val = metrics.get("primary_drv_iou_frame_mean")
        vloss = metrics.get("val_loss")
        val_ok = val is not None and math.isfinite(val)
        loss_ok = vloss is not None and math.isfinite(vloss)
        if not val_ok:
            improved = False
        elif self.best_value is None:
            improved = True
        elif val > self.best_value + self.s.min_delta:
            improved = True
        elif abs(val - self.best_value) <= 1e-12 and loss_ok and (
                self.best_val_loss is None or vloss < self.best_val_loss):
            improved = True
        else:
            improved = False
        counting = (epoch + 1) > self.s.min_epochs
        if improved:
            self.best_value = float(val)
            self.best_val_loss = float(vloss) if loss_ok else None
            self.best_epoch = epoch
            self.bad_epochs = 0
            self._save_best(epoch)
        elif counting:
            self.bad_epochs += 1
        return counting and self.bad_epochs >= self.s.patience

    # ----------------------------------------------------------------- run

    def run(self) -> Outcome:
        import torch

        prev_det = torch.are_deterministic_algorithms_enabled()
        try:
            return self._run()
        finally:
            # the deterministic flag is process-global; restore it so a run does not leak it into later code
            torch.use_deterministic_algorithms(prev_det)

    def _run(self) -> Outcome:
        import torch

        self._t0 = self.clock()
        self._prepare()
        if self.s.deterministic:
            torch.use_deterministic_algorithms(True)
        self._build_objects()
        self.out.mkdir(parents=True, exist_ok=True)
        if self.resume is not None:
            self._restore(self.resume)
        sig = self._stop_requested()
        if sig:                                   # stop before any step: the (possibly initial) state is saved
            self._save_last(self.epoch, self.cursor)
            raise Interrupted(sig, self.global_step, self.epoch, self.cursor, self.last_good)
        want_depth = self.s.weights.depth > 0
        oom_cls = torch.cuda.OutOfMemoryError
        stop_reason: Optional[str] = None
        halted = False
        epoch, cursor = self.epoch, self.cursor
        n = len(self.train_items)
        accum = self.s.accum
        while epoch < self.s.epochs and self.global_step < self.total_steps:
            order = self.sampler.order(epoch)
            micro: List[Dict[str, Any]] = []
            t_step = time.perf_counter()
            for c in range(cursor, n):
                item = self.train_items[int(order[c])]
                try:
                    micro.append(self._micro(item, 1.0 / accum, want_depth))
                except oom_cls as exc:
                    self._oom(exc, epoch, c)
                    raise OOMStop(str(exc)) from exc
                boundary = len(micro) == accum or c + 1 == n
                if boundary:
                    try:
                        self._optimizer_step(epoch, c + 1, micro, t_step)
                    except oom_cls as exc:
                        self._oom(exc, epoch, c + 1)
                        raise OOMStop(str(exc)) from exc
                    micro = []
                    t_step = time.perf_counter()
                    self.epoch, self.cursor = epoch, c + 1      # current position, used by budget/stop records
                    if self.halt_after_step is not None and self.global_step == self.halt_after_step:
                        self._save_last(epoch, c + 1)
                        halted = True
                        break
                    if (self.s.checkpoint_every_steps and self.global_step % self.s.checkpoint_every_steps == 0
                            and c + 1 < n):
                        self._save_last(epoch, c + 1)
                    if self.global_step >= self.total_steps:
                        break
                    sig = self._stop_requested()
                    if sig:                       # honoured at a step boundary: never mid accumulation group
                        self._save_last(epoch, c + 1)
                        raise Interrupted(sig, self.global_step, epoch, c + 1, self.last_good)
            if halted:
                break
            cursor = 0
            if self.evaluate and (self.s.eval_every_epoch or self.global_step >= self.total_steps):
                metrics = self._evaluate(epoch)
                self._external_budget_check()     # a validation pass can end past the cap: stop before selection
                if self._select(epoch, metrics):
                    stop_reason = "early_stopping"
                    self.epoch, self.cursor = epoch + 1, 0
                    self._save_last(epoch + 1, 0)
                    break
            epoch += 1
            self.epoch, self.cursor = epoch, 0
            self._save_last(epoch, 0)
        if halted:
            status, code = "HALTED_BY_TEST_HOOK", EXIT_OK
            stop_reason = "halt_requested"
        else:
            status, code = "COMPLETED", EXIT_OK
            if stop_reason is None:
                stop_reason = "max_steps" if self.global_step >= self.total_steps else "max_epochs"
        return Outcome(status=status, exit_code=code, stop_reason=stop_reason, global_step=self.global_step,
                       epoch=self.epoch, best_value=self.best_value, best_epoch=self.best_epoch,
                       last_checkpoint=self.last_good, best_checkpoint=self.best_path, model=self.model,
                       optimizer=self.optimizer, scheduler=self.scheduler, steps_log=self.steps_log)

    def _oom(self, exc: BaseException, epoch: int, cursor: int) -> None:
        write_json_atomic(self.out / "OOM_RECORD.json", {
            "label": self.s.label, "exit_code": EXIT_OOM, "step_in_progress": self.global_step + 1,
            "epoch": epoch, "cursor": cursor, "error": str(exc)[:500],
            "last_good_checkpoint": self.last_good, "time_utc": utc_now(),
        })

    def record_nonfinite(self, exc: NonFiniteError) -> None:
        write_json_atomic(self.out / "FAILURE_RECORD.json", {
            "label": self.s.label, "exit_code": EXIT_NONFINITE, "step": exc.step, "term": exc.term,
            "detail": exc.detail, "last_good_checkpoint": self.last_good, "time_utc": utc_now(),
            "note": "the non-finite step was NOT applied to the model; the last checkpoint above is the last good state",
        })

    def record_budget(self, exc: BudgetStop) -> None:
        self._save_last(self.epoch, self.cursor)
        write_json_atomic(self.out / "STOP_RECORD.json", {
            "label": self.s.label, "exit_code": EXIT_BUDGET, "reason": exc.reason, "detail": exc.detail,
            "global_step": self.global_step, "last_checkpoint": self.last_good, "time_utc": utc_now(),
        })


# --------------------------------------------------------------------------------------------- CLI driver

def _load_cfg(path: Path) -> Dict[str, Any]:
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return data


def _torch_present() -> bool:
    return importlib.util.find_spec("torch") is not None


def _cuda_available() -> bool:
    import torch

    return bool(torch.cuda.is_available())


def run_cli(*, cfg_path: Path, args: Any, argv: Sequence[str], hooks: Any = None) -> int:
    """Run ``--cpu-smoke`` or the GPU path (``args.gpu_approval`` True). Returns the process exit code.

    ``args`` has: out, resume, max_steps, force_resume, device, gpu_approval, cpu_smoke.
    """
    cfg = _load_cfg(cfg_path)
    env = os.environ
    out_dir = Path(args.out) if args.out else None
    if args.cpu_smoke:
        code, msg = cpu_preflight(cfg, has_out=out_dir is not None, device=args.device,
                                  gpu_approval_flag=bool(args.gpu_approval), env=env,
                                  cuda_available=_cuda_available, torch_present=_torch_present)
        if code:
            print(msg)
            return code
        mode, device, threads = "cpu_smoke", "cpu", int(_opt(cfg, "runtime", "threads", default=4))
        threads = min(threads, CPU_SMOKE_CAPS["max_threads"])
        gpu_hours_cap = None
    else:
        if cfg.get("mode") != "gpu_pilot":
            print(f"usage: the GPU path needs a config with 'mode: gpu_pilot' (this one has "
                  f"{cfg.get('mode')!r}). train_bev.yaml is a placeholder and is never trained.")
            return EXIT_USAGE
        decision = check_gpu_approval(scope="train_bev", config_path=cfg_path, flag_present=True)
        code, msg = gpu_preflight(
            gate_approved=decision.approved,
            gate_text=(decision.as_text() + "\nNo training was started. See docs/RUN_APPROVAL.md."),
            device=args.device, has_out=out_dir is not None, env=env,
            cuda_available=_cuda_available, torch_present=_torch_present)
        if code:
            print(msg)
            return code
        mode, device, threads = "gpu_pilot", "cuda", int(_opt(cfg, "runtime", "threads", default=4))
        os.environ.setdefault(*CUBLAS_DETERMINISM_ENV)     # set before any CUDA/cuBLAS initialisation
        rec = read_approval_record() or {}
        gpu_hours_cap = float(rec.get("max_gpu_hours", 0))
    try:
        # caps that depend on the total number of steps are checked in P3Trainer._prepare (CPU only)
        settings = parse_settings(cfg, mode=mode, device=device, threads=threads,
                                  max_steps=args.max_steps)
    except ConfigError as exc:
        print(f"config error: {exc}")
        return EXIT_USAGE
    if args.max_steps is not None and args.max_steps > CPU_SMOKE_CAPS["max_steps"] and args.cpu_smoke:
        print(f"usage: --max-steps {args.max_steps} > cap {CPU_SMOKE_CAPS['max_steps']}")
        return EXIT_USAGE
    if (out_dir / "RUN_MANIFEST.json").exists() and not args.resume:
        print(f"usage: {out_dir} already holds a run (RUN_MANIFEST.json). Use a new --out directory, or --resume.")
        return EXIT_USAGE
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = RunManifest(out_dir / "RUN_MANIFEST.json")
    manifest.update(
        run_name=settings.run_name, label=settings.label, mode=mode, command_line=" ".join(["python -m openrealityview.training.train_bev", *argv]),
        config_path=str(cfg_path), config_sha256=sha256_file(cfg_path), seed=settings.seed,
        device=device, out_dir=str(out_dir), resume_from=str(args.resume) if args.resume else None,
        force_resume=bool(args.force_resume), max_steps_requested=args.max_steps,
        note="written at start; rewritten at the end",
    )
    trainer = None
    try:
        trainer = P3Trainer(cfg=cfg, cfg_path=cfg_path, settings=settings, out_dir=out_dir, argv=argv,
                            resume=Path(args.resume) if args.resume else None, force_resume=args.force_resume,
                            hooks=hooks, evaluate=True, gpu_hours_cap=gpu_hours_cap)
        outcome = trainer.run()
        _finish_manifest(manifest, trainer, outcome.exit_code, outcome.stop_reason, outcome.status)
        print(f"[{settings.label}] status {outcome.status} stop_reason {outcome.stop_reason} "
              f"global_step {outcome.global_step} best {outcome.best_value} (epoch {outcome.best_epoch})", flush=True)
        return outcome.exit_code
    except NonFiniteError as exc:
        if trainer is not None:
            trainer.record_nonfinite(exc)
        print(f"[{settings.label}] EXIT 7: {exc}. Failure record written.")
        _finish_manifest(manifest, trainer, EXIT_NONFINITE, "non_finite", "FAILED_NONFINITE")
        return EXIT_NONFINITE
    except BudgetStop as exc:
        if trainer is not None:
            trainer.record_budget(exc)
        print(f"[{settings.label}] EXIT 8: {exc}")
        _finish_manifest(manifest, trainer, EXIT_BUDGET, exc.reason, "STOPPED_BUDGET")
        return EXIT_BUDGET
    except OOMStop as exc:
        print(f"[{settings.label}] EXIT 6: CUDA out of memory: {exc}")
        _finish_manifest(manifest, trainer, EXIT_OOM, "oom", "FAILED_OOM")
        return EXIT_OOM
    except CheckpointMismatch as exc:
        print(f"[{settings.label}] {exc}")
        _finish_manifest(manifest, trainer, EXIT_REFUSED, str(exc), "REFUSED_RESUME")
        return EXIT_REFUSED
    except P3SplitError as exc:
        print(f"[{settings.label}] refused by the split policy: {exc}")
        manifest.finish(EXIT_REFUSED, str(exc), "REFUSED_SPLIT_POLICY")
        return EXIT_REFUSED
    except ConfigError as exc:
        print(f"config error: {exc}")
        manifest.finish(EXIT_USAGE, str(exc), "REFUSED_CONFIG")
        return EXIT_USAGE
    except DataIntegrityError as exc:
        print(f"[{settings.label}] refused: data integrity: {exc}")
        manifest.finish(EXIT_REFUSED, str(exc), "REFUSED_DATA_INTEGRITY")
        return EXIT_REFUSED
    except DataPolicyError as exc:
        print(f"data policy: {exc}")
        manifest.finish(EXIT_USAGE, str(exc), "REFUSED_DATA")
        return EXIT_USAGE
    except Exception as exc:  # noqa: BLE001 - unexpected: record, then re-raise for the traceback
        manifest.finish(EXIT_ERROR, f"unexpected: {type(exc).__name__}", "FAILED_UNEXPECTED")
        raise


def _finish_manifest(manifest: RunManifest, trainer: Optional[P3Trainer], code: int, reason: Optional[str],
                     status: str) -> None:
    fields: Dict[str, Any] = {}
    if trainer is not None and trainer.prepared:
        fields.update({
            "dataset": {"sha256": trainer.ds["sha256"], "n_files": trainer.ds["n_files"],
                        "n_verified": trainer.ds["n_verified"], "n_unlocked": trainer.ds["n_unlocked"],
                        "verified_against_lock": trainer.ds["verified_against_lock"],
                        "scene_ids": trainer.ds["scene_ids"],
                        "lock_sha256": trainer.ds["lock_sha256"], "scheme": trainer.ds["scheme"]},
            "split_manifest": {"path": trainer.s.manifest, "sha256": trainer.manifest["_manifest_sha256"],
                               "train_split": trainer.s.train_split, "val_split": trainer.s.val_split,
                               "splits_read": [[trainer.s.train_split, "train"], [trainer.s.val_split, "val"]]},
            "code_tree": trainer.code,
            "environment": trainer.env or {"note": "not captured: the run stopped before model construction"},
            "steps": {"global_step": trainer.global_step, "total_steps_planned": trainer.total_steps,
                      "steps_per_epoch": trainer.steps_per_epoch, "epoch": trainer.epoch},
            "best": {"metric": "drv_iou_frame_mean (p3_val, per-frame mean)", "value": trainer.best_value,
                     "epoch": trainer.best_epoch, "checkpoint": trainer.best_path},
            "last_good_checkpoint": trainer.last_good,
            "forced_resume_mismatches": trainer.forced_mismatches,
            "loss_weights": {"drivable": trainer.s.weights.drivable, "dynamic": trainer.s.weights.dynamic,
                             "dynamic_pos_weight": trainer.s.weights.dynamic_pos_weight,
                             "depth": trainer.s.weights.depth, "uncertainty": trainer.s.weights.uncertainty,
                             "use_warp_mask": trainer.s.weights.use_warp_mask},
            "observable_mode": trainer.s.observable_mode,
            "history": trainer.history,
        })
    fields["policy_note"] = ("Eval cells = observable (ground_fov) because the camera-geometry candidate "
                             "visibility mask is not computed here (protocol section 5.2).")
    manifest.update(**fields)
    manifest.finish(code, reason, status)
