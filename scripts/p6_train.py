#!/usr/bin/env python3
"""Train the P6 world model (mode wm) or the BC baseline (mode bc) on CACHED features joined with oracle targets.

Usage (CPU, real DINOv2 cache; the label is a run-level claim, see --run-label):
    CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/p6_train.py --config configs/p6_worldmodel.yaml \\
        --profile gpu_main --cache runs/p6/cache/dinov2 --data runs/p6/data/p6v2 --mode wm \\
        --out runs/p6/wm_cpu --device cpu --run-label CPU_TRAINED --threads 8

--device cuda is REFUSED (exit 3, AWAITING_GPU_APPROVAL, nothing imported from CUDA) unless the ORV GPU gate passes
for scope "p6_train" (flag --i-have-gpu-approval, env ORV_GPU_APPROVAL_TOKEN, approval file, config sha256).

Outputs (in --out; the directory must be new unless --resume):
    metrics.jsonl            one JSON object per logged step / evaluation (losses, z_mean_std, effective_rank, val,
                             and for wm the H3 collapse gates of each evaluation)
    checkpoints/last.pt      model + optimizer state, written at the end (and on --max-minutes stop)
    checkpoints/best.pt      best validation checkpoint (wm: val_total; bc: val_bc), written whenever it improves
    checkpoints/step_*.pt    the most recent periodic checkpoint only (train.checkpoint_every); older ones are removed
    run_manifest.json        config sha256, cache manifest sha256, git commit + dirty flag, torch, device, seed, run label,
                             stop reason, steps, wall time, label balance per split, the pos_weight actually used,
                             the frame-0 rule, best checkpoint, collapse gates

Run labels (--run-label, CPU only; the GPU label is fixed by the gate and cannot be chosen):
    CPU_SMOKE_PLUMBING_ONLY  default. Plumbing and unit smokes (any encoder).
    CPU_FEASIBILITY_BENCH    timing / feasibility runs. Not a result (any encoder).
    CPU_TRAINED              a real CPU training run. Refused for the stub encoder (its features carry no pretrained
                             knowledge) and when the train split has fewer than --min-train-scenes scenes.
Exit codes: 0 ok | 2 usage / cache-config mismatch / existing run dir / label refused | 3 gate refused |
            4 runtime error.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from openrealityview.training.gate import check_gpu_approval  # noqa: E402  (pure python; no torch import)
from openrealityview.worldmodel.cache_format import CACHE_MANIFEST_NAME, read_cache_manifest, sha256_file  # noqa: E402

GATE_SCOPE = "p6_train"
LABEL_CPU_SMOKE = "CPU_SMOKE_PLUMBING_ONLY"
LABEL_CPU_BENCH = "CPU_FEASIBILITY_BENCH"
LABEL_CPU_TRAINED = "CPU_TRAINED"
LABEL_CPU_ALLOWED = (LABEL_CPU_SMOKE, LABEL_CPU_BENCH, LABEL_CPU_TRAINED)
LABEL_GPU = "GPU_RUN_APPROVED"
DEFAULT_MIN_TRAIN_SCENES = 100  # guard for CPU_TRAINED: smaller train splits (smoke / tiny data) cannot be "trained"
WM_EVAL_KEYS = ("total", "pred", "pred_1step", "pred_rollout", "cost", "probe", "sigreg_raw", "z_mean_std",
                "z_effective_rank", "z_min_std", "cost_collision", "cost_offroad", "cost_progress", "probe_occ_ce",
                "probe_drv_bce", "prior_bc")
EXIT_OK, EXIT_USAGE, EXIT_GATE, EXIT_RUNTIME = 0, 2, 3, 4


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(REPO / "configs" / "p6_worldmodel.yaml"))
    p.add_argument("--profile", default=None, help="profile name inside the config (e.g. gpu_main, cpu_eval)")
    p.add_argument("--cache", required=True, help="feature cache dir (scripts/p6_cache_features.py)")
    p.add_argument("--data", required=True, help="P6 dataset root (oracle targets are read from here)")
    p.add_argument("--mode", required=True, choices=("wm", "bc", "law"),
                   help="wm: JEPA world model; bc: behaviour cloning; law: BC + auxiliary next-latent loss (LAW-style, "
                        "saved and evaluated as BC)")
    p.add_argument("--out", required=True, help="new run directory")
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--run-label", default=None, choices=LABEL_CPU_ALLOWED,
                   help="CPU runs only (default CPU_SMOKE_PLUMBING_ONLY); see the module docstring")
    p.add_argument("--min-train-scenes", type=int, default=DEFAULT_MIN_TRAIN_SCENES,
                   help="CPU_TRAINED is refused below this many train scenes")
    p.add_argument("--threads", type=int, default=None, help="torch intra-op threads (CPU; default torch default)")
    p.add_argument("--batch-size", type=int, default=None,
                   help="windows per step (default: train.batch_size of the profile; CPU benchmark: 32 is the fastest)")
    p.add_argument("--max-steps", type=int, default=None, help="optimiser steps (default: train.steps of the config)")
    p.add_argument("--max-minutes", type=float, default=None, help="wall-clock hard stop; checkpoints then exits 0")
    p.add_argument("--seed", type=int, default=None, help="default: config seed")
    p.add_argument("--i-have-gpu-approval", dest="gpu_approval", action="store_true")
    p.add_argument("--resume", default=None, help="checkpoint to resume from (same mode and config)")
    p.add_argument("--train-subset", type=int, default=None,
                   help="use only this many train scenes (nested random subset; data-scaling curve). Val is unchanged")
    p.add_argument("--subset-seed", type=int, default=0, help="order of the nested train subsets (default 0)")
    p.add_argument("--num-workers", type=int, default=0,
                   help="DataLoader worker processes (default 0 = load in the main process). Loading the occupancy "
                        "targets from disk is about 1 ms per frame, so >0 keeps a GPU busy; batches are unchanged "
                        "(the sampler stays in the main process)")
    lam = p.add_mutually_exclusive_group()
    lam.add_argument("--lambda-sigreg", type=float, default=None,
                     help="override world_model.lambda_sigreg (target_mode sigreg only; the lambda sweep)")
    lam.add_argument("--lambda-from", default=None,
                     help="JSON written by scripts/p6_select_lambda.py; its lambda_sigreg overrides the config")
    return p


def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _gpu_gate(args, config_path: Path):
    decision = check_gpu_approval(scope=GATE_SCOPE, config_path=config_path, flag_present=args.gpu_approval)
    return decision


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    config_path = Path(args.config)
    if not config_path.is_absolute() and not config_path.exists():
        config_path = REPO / config_path
    if not config_path.is_file():
        print(f"error: config not found: {args.config}", file=sys.stderr)
        return EXIT_USAGE

    if args.device == "cuda":
        if args.run_label is not None:
            print("error: --run-label applies to CPU runs only; the GPU label is fixed by the gate", file=sys.stderr)
            return EXIT_USAGE
        decision = _gpu_gate(args, config_path)
        if not decision.approved:
            print(decision.as_text())
            print("status: AWAITING_GPU_APPROVAL (no training, no CUDA call)")
            return EXIT_GATE
        label = LABEL_GPU
        print(f"gate: GPU_APPROVED_NOT_LAUNCHED (scope={GATE_SCOPE}, config_sha256={decision.config_sha256[:12]}...)")
    else:
        label = args.run_label or LABEL_CPU_SMOKE
    return _run(args, config_path, label)


class _SpawnSafeDataset:
    """Wrap a P6WindowDataset for ``spawn`` DataLoader workers without copying its features to every worker.

    Forking workers after CUDA and the pin-memory threads are up can leave a child waiting forever on a lock it
    inherited (seen in lam_sweep_0p01). Spawned workers inherit no locks, but receive the dataset by pickling, so the
    cached features move into one shared-memory tensor and only a handle to it is pickled. Items are unchanged.
    """

    def __init__(self, ds) -> None:
        import torch

        scenes = ds._scenes
        self.bounds = [0]
        for sc in scenes:
            self.bounds.append(self.bounds[-1] + int(sc.feats.shape[0]))
        first = torch.from_numpy(scenes[0].feats)
        self.shared = torch.empty((self.bounds[-1], *first.shape[1:]), dtype=first.dtype).share_memory_()
        for i, sc in enumerate(scenes):
            self.shared[self.bounds[i]:self.bounds[i + 1]].copy_(torch.from_numpy(sc.feats))
        self.ds = ds
        self._attach()

    def _attach(self) -> None:
        for i, sc in enumerate(self.ds._scenes):
            object.__setattr__(sc, "feats", self.shared[self.bounds[i]:self.bounds[i + 1]].numpy())

    def __getstate__(self) -> dict:
        import copy

        ds = copy.copy(self.ds)
        ds._scenes = [copy.copy(sc) for sc in self.ds._scenes]
        for sc in ds._scenes:
            object.__setattr__(sc, "feats", None)
        return {"ds": ds, "shared": self.shared, "bounds": self.bounds}

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._attach()

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int):
        return self.ds[i]


def _run(args, config_path: Path, label: str) -> int:
    # torch and the training stack are imported only after the gate decision above.
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from openrealityview.worldmodel.checkpoint import plain, save_checkpoint
    from openrealityview.worldmodel.data import (
        DEFAULT_COST_LABEL_HORIZON_K,
        P6WindowDataset,
        incident_sampling_weights,
        suggested_pos_weight,
    )
    from openrealityview.worldmodel.diagnostics import collapse_gates
    from openrealityview.worldmodel.losses import bc_loss
    from openrealityview.worldmodel.provenance import git_info, library_versions
    from openrealityview.worldmodel.selection import ValSelector
    from openrealityview.worldmodel.trainer import (
        WorldModelSystem,
        bc_train_step,
        build_bc_policy,
        build_optimizer,
        load_config,
        wm_train_step,
    )

    try:
        cfg = load_config(str(config_path), args.profile)
    except KeyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    lambda_override = None
    if args.lambda_sigreg is not None or args.lambda_from is not None:
        if args.mode != "wm" or cfg["world_model"].get("target_mode") != "sigreg":
            print("error: --lambda-sigreg/--lambda-from need --mode wm and world_model.target_mode sigreg",
                  file=sys.stderr)
            return EXIT_USAGE
        if args.lambda_from is not None:
            try:
                choice = json.loads(Path(args.lambda_from).read_text(encoding="utf-8"))
                value = float(choice["lambda_sigreg"])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                print(f"error: --lambda-from {args.lambda_from}: {type(exc).__name__}: {exc}", file=sys.stderr)
                return EXIT_USAGE
            lambda_override = {"source": str(args.lambda_from), "status": choice.get("status"),
                               "sha256": sha256_file(Path(args.lambda_from))}
        else:
            value = float(args.lambda_sigreg)
            lambda_override = {"source": "--lambda-sigreg"}
        if not (value > 0.0 and value < 100.0):
            print(f"error: lambda_sigreg {value} outside (0, 100)", file=sys.stderr)
            return EXIT_USAGE
        lambda_override.update(value=value, config_value=cfg["world_model"].get("lambda_sigreg"))
        cfg["world_model"]["lambda_sigreg"] = value
    if args.batch_size is not None:
        if args.batch_size < 1:
            print("error: --batch-size must be >= 1", file=sys.stderr)
            return EXIT_USAGE
        cfg["train"]["batch_size"] = int(args.batch_size)
    seed = int(cfg["seed"] if args.seed is None else args.seed)
    cache_dir, data_dir = Path(args.cache), Path(args.data)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()) and args.resume is None:
        print(f"error: {out} exists and is not empty; choose a new --out (or --resume)", file=sys.stderr)
        return EXIT_USAGE

    try:
        cache_manifest = read_cache_manifest(cache_dir)
    except (OSError, ValueError) as exc:
        print(f"error: cannot read cache manifest in {cache_dir}: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if cache_manifest.get("degenerate_features"):
        print("error: cache is marked degenerate_features=true (constant features); refusing to train", file=sys.stderr)
        return EXIT_USAGE
    enc_c = cfg["encoder"]
    cache_enc = cache_manifest["encoder"]
    if str(enc_c["name"]).lower() != str(cache_enc["name"]).lower():
        print(f"error: config encoder {enc_c['name']!r} != cache encoder {cache_enc['name']!r}", file=sys.stderr)
        return EXIT_USAGE
    if int(enc_c["enc_dim"]) != int(cache_manifest["enc_dim"]):
        print(f"error: config enc_dim {enc_c['enc_dim']} != cache enc_dim {cache_manifest['enc_dim']}", file=sys.stderr)
        return EXIT_USAGE
    if list(enc_c.get("cache_grid", enc_c["grid"])) != list(cache_manifest["k_grid"]):
        print(f"error: config cache_grid {enc_c.get('cache_grid')} != cache k_grid {cache_manifest['k_grid']}",
              file=sys.stderr)
        return EXIT_USAGE
    if label == LABEL_CPU_TRAINED and str(cache_enc["name"]).lower() == "stub":
        print("error: run label CPU_TRAINED refused: the cache was built with the stub encoder (no pretrained "
              "knowledge). Use CPU_FEASIBILITY_BENCH or CPU_SMOKE_PLUMBING_ONLY.", file=sys.stderr)
        return EXIT_USAGE

    device = torch.device(args.device)
    if args.device == "cuda" and not torch.cuda.is_available():
        print("error: --device cuda passed the gate but CUDA is unavailable", file=sys.stderr)
        return EXIT_RUNTIME
    if args.threads is not None:
        if args.threads < 1:
            print("error: --threads must be >= 1", file=sys.stderr)
            return EXIT_USAGE
        torch.set_num_threads(int(args.threads))

    torch.manual_seed(seed)
    np.random.seed(seed)
    h = int(cfg["world_model"]["history"])
    horizon = int(cfg["train"]["H_train"])
    drop_first = bool(cfg["train"].get("drop_first_frame", True))
    label_k = int(cfg["train"].get("cost_label_horizon_k", DEFAULT_COST_LABEL_HORIZON_K))
    absorbing = bool(cfg["train"].get("terminal_absorbing", False)) and args.mode == "wm"  # bc / law: real states only
    incident_frac = float(cfg["train"].get("incident_sample_frac", 0.0)) if args.mode == "wm" else 0.0
    try:
        if args.train_subset is not None and args.train_subset < 1:
            raise ValueError("--train-subset must be >= 1")
        train_ds = P6WindowDataset(cache_dir, data_dir, "train", history=h, horizon=horizon,
                                   k_grid=tuple(enc_c["grid"]), purpose="train",
                                   expected_enc_dim=int(enc_c["enc_dim"]), drop_first_frame=drop_first,
                                   cost_label_horizon_k=label_k, terminal_absorbing=absorbing,
                                   max_scenes=args.train_subset,
                                   subset_seed=args.subset_seed if args.train_subset is not None else None)
        if args.train_subset is not None and len(train_ds.scene_ids) < args.train_subset:
            raise ValueError(f"--train-subset {args.train_subset} > {len(train_ds.scene_ids)} train scenes in the cache")
        val_ds = P6WindowDataset(cache_dir, data_dir, "val", history=h, horizon=horizon,
                                 k_grid=tuple(enc_c["grid"]), purpose="train",
                                 expected_enc_dim=int(enc_c["enc_dim"]), drop_first_frame=drop_first,
                                 cost_label_horizon_k=label_k, terminal_absorbing=absorbing)
    except Exception as exc:  # HeldoutSplitError cannot occur for train/val; other data problems are reported
        print(f"error: data: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_RUNTIME
    if label == LABEL_CPU_TRAINED and len(train_ds.scene_ids) < int(args.min_train_scenes):
        print(f"error: run label CPU_TRAINED refused: {len(train_ds.scene_ids)} train scenes < "
              f"--min-train-scenes {args.min_train_scenes}", file=sys.stderr)
        return EXIT_USAGE

    # class balance of the cost labels (training split reported; val reported for the record)
    balance = {"train": train_ds.label_balance(), "val": val_ds.label_balance()}
    tc = cfg["train"]
    pw_mode = str(tc.get("cost_pos_weight_mode", "auto"))
    pw_cap = float(tc.get("cost_pos_weight_cap", 50.0))
    if pw_mode not in ("auto", "fixed"):
        print(f"error: train.cost_pos_weight_mode must be 'auto' or 'fixed', got {pw_mode!r}", file=sys.stderr)
        return EXIT_USAGE
    sample_weights, n_incident = None, None
    if incident_frac > 0.0:
        incident = train_ds.incident_windows()
        n_incident = int(incident.sum())
        try:
            sample_weights = incident_sampling_weights(incident, incident_frac)
        except ValueError as exc:
            print(f"error: train.incident_sample_frac: {exc}", file=sys.stderr)
            return EXIT_USAGE
    if pw_mode == "auto":  # BCE pos_weight from the TRAIN split counts, capped (val never used to set a weight)
        for key in ("collision", "offroad"):
            pos, neg = balance["train"][key]["pos"], balance["train"][key]["neg"]
            if sample_weights is not None:  # the positive share the loss sees under incident sampling
                share = incident_frac * pos / (n_incident * horizon)
                pos, neg = share, 1.0 - share
            tc[f"cost_pos_weight_{key}"] = suggested_pos_weight(pos, neg, pw_cap)
    cost_pos_weight = {"mode": pw_mode, "cap": pw_cap,
                       "collision": float(tc["cost_pos_weight_collision"]),
                       "offroad": float(tc["cost_pos_weight_offroad"])}
    # A cost head with no positive training label cannot learn its event: say so in the manifest (the run still runs).
    label_warnings = []
    for key in ("collision", "offroad"):
        if balance["train"][key]["pos"] == 0:
            label_warnings.append(f"train split has 0 positive {key} labels at cost_label_horizon_k={label_k}")

    bs = int(cfg["train"]["batch_size"])
    gen = torch.Generator().manual_seed(seed)
    if args.num_workers < 0:
        print("error: --num-workers must be >= 0", file=sys.stderr)
        return EXIT_USAGE
    nw = int(args.num_workers)
    loader_kw = dict(num_workers=nw, persistent_workers=nw > 0, pin_memory=args.device == "cuda")
    train_src, val_src = train_ds, val_ds
    if nw > 0:  # spawn, not fork: see _SpawnSafeDataset
        loader_kw["multiprocessing_context"] = "spawn"
        if train_ds.pack is None:  # a pack is memory-mapped: its workers reopen the files
            train_src, val_src = _SpawnSafeDataset(train_ds), _SpawnSafeDataset(val_ds)
    if sample_weights is None:
        train_loader = DataLoader(train_src, batch_size=bs, shuffle=True, generator=gen, drop_last=False, **loader_kw)
    else:
        sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(sample_weights), len(train_ds), generator=gen)
        train_loader = DataLoader(train_src, batch_size=bs, sampler=sampler, drop_last=False, **loader_kw)
    # Validation windows spread evenly over the split. (p6run1 took the first val_max_windows: 256 of 8 908 windows, about
    # two of the fifty validation maps.)
    n_val_cap = int(cfg["train"]["val_max_windows"])
    val_idx = np.unique(np.linspace(0, len(val_ds) - 1, min(len(val_ds), n_val_cap)).round().astype(int)).tolist()
    val_loader = DataLoader(torch.utils.data.Subset(val_src, val_idx), batch_size=bs, shuffle=False, **loader_kw)

    if args.mode == "wm":
        model = WorldModelSystem(cfg, encoder=None)
        lr = float(cfg["train"]["lr"])
        wd = float(cfg["train"]["weight_decay"])
    else:
        model = build_bc_policy(cfg, encoder=None)
        lr = float(cfg["bc"]["lr"])
        wd = 0.0
    model = model.to(device)
    law_aux = None
    if args.mode == "law":
        from openrealityview.methods.law_style import build_law_aux, law_train_step

        law_aux = build_law_aux(cfg, model).to(device)  # training-only; not saved (the checkpoint is the BC policy)
        opt = build_optimizer(torch.nn.ModuleList([model, law_aux]), lr=lr, weight_decay=wd)
    else:
        opt = build_optimizer(model, lr=lr, weight_decay=wd)

    total_steps = int(args.max_steps if args.max_steps is not None else cfg["train"]["steps"])
    selector = ValSelector(patience=int(tc.get("early_stop_patience", 0)),
                           min_delta=float(tc.get("early_stop_min_delta", 0.0)))
    sel_key = "val_total" if args.mode == "wm" else "val_bc"
    warmup_steps = int(float(tc.get("collapse_warmup_frac", 0.1)) * total_steps)
    gate_min_z = float(tc.get("collapse_min_z_mean_std", 0.5))
    gate_min_er = float(tc.get("collapse_min_erank_frac", 0.25))
    collapse_init_erank = None

    start_step = 0
    if args.resume and args.mode == "law":
        print("error: --resume is not supported for --mode law (the auxiliary predictor is not checkpointed)",
              file=sys.stderr)
        return EXIT_USAGE
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=True)
        if ck.get("mode") != args.mode:
            print(f"error: resume checkpoint mode {ck.get('mode')!r} != --mode {args.mode!r}", file=sys.stderr)
            return EXIT_USAGE
        model.load_state_dict(ck["state_dict"], strict=True)
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        meta_ck = ck.get("meta", {}) or {}
        start_step = int(meta_ck.get("step", 0))
        if meta_ck.get("selection"):
            selector.load_state_dict(meta_ck["selection"])
        collapse_init_erank = meta_ck.get("collapse_init_erank")
        print(f"resumed from {args.resume} at step {start_step}")

    if start_step:  # a resumed run draws new batches instead of replaying the first ones
        gen.manual_seed(seed + 1_000_003 * start_step)

    eval_every = int(cfg["train"]["eval_every"])
    ckpt_every = int(cfg["train"]["checkpoint_every"])
    grad_clip = float(cfg["train"]["grad_clip"])
    chunk = int(cfg["bc"]["chunk"])

    out.mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(exist_ok=True)
    metrics_path = out / "metrics.jsonl"
    manifest_path = out / "run_manifest.json"
    cfg_sha = sha256_file(config_path)
    enc_spec = {
        "name": cache_enc["name"],
        "kwargs": cache_enc["kwargs"],
        "enc_dim": int(cache_enc["enc_dim"]),
        "grid": list(cache_manifest["k_grid"]),
        "cache_grid": list(cache_manifest["k_grid"]),
        "weights_sha256": cache_enc.get("weights_sha256"),
        "weights_revision": cache_enc.get("weights_revision"),
        "weights_file_sha256": cache_enc.get("weights_file_sha256"),
    }
    manifest = {
        "status": "RUNNING", "label": label, "mode": args.mode, "profile": args.profile, "device": args.device,
        "seed": seed, "config": str(config_path), "config_sha256": cfg_sha,
        "config_resolved_sha256": _resolved_cfg_sha256(cfg),
        "cache_dir": str(cache_dir), "cache_manifest_sha256": sha256_file(cache_dir / CACHE_MANIFEST_NAME),
        "cache_encoder": enc_spec, "data_dir": str(data_dir),
        "train_windows": len(train_ds), "val_windows": len(val_idx), "val_windows_total": len(val_ds),
        "lambda_sigreg_override": lambda_override, "num_workers": nw,
        "train_subset": ({"n": args.train_subset, "subset_seed": args.subset_seed}
                         if args.train_subset is not None else None),
        "train_scenes": train_ds.scene_ids, "val_scenes": val_ds.scene_ids, "history": h, "horizon": horizon,
        "batch_size": bs, "drop_first_frame": drop_first, "dropped_first_frames": {
            "train": train_ds.dropped_first_frames, "val": val_ds.dropped_first_frames},
        "label_balance": balance, "cost_pos_weight": cost_pos_weight,
        "nav_mode": cfg["train"].get("nav_mode"), "terminal_absorbing": absorbing,
        "incident_sampling": ({"frac": incident_frac, "incident_windows": n_incident}
                              if sample_weights is not None else None),
        "val_selection": "evenly spaced over the split's windows",
        "cost_label_horizon_k": label_k, "cost_label_definition": "horizon: event on outcome rows q-1..q+k-2 of state q",
        "label_warnings": label_warnings,
        "selection": {"key": sel_key, "patience": selector.patience, "min_delta": selector.min_delta,
                      "collapse_warmup_steps": warmup_steps, "collapse_min_z_mean_std": gate_min_z,
                      "collapse_min_erank_frac": gate_min_er},
        "git": git_info(REPO), "versions": library_versions(),
        "torch_threads": int(torch.get_num_threads()),
        "started_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "resume_from": args.resume, "start_step": start_step, "target_steps": total_steps,
        "max_minutes": args.max_minutes,
    }
    _write_json(manifest_path, plain(manifest))

    def log(record: dict) -> None:
        record = {"label": label, **record}
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(plain(record), sort_keys=True) + "\n")

    def evaluate(step: int) -> dict:
        model.eval()
        acc, n = {}, 0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}
                if args.mode == "wm":
                    res = model.compute(batch)
                    keys = tuple(k for k in WM_EVAL_KEYS if k in res)
                else:
                    batch = dict(batch, actions=batch["expert_actions"])
                    n_hist = h
                    tokens = batch["feats"][:, n_hist - 1]
                    pred = model(tokens, batch["nav"][:, n_hist - 1])
                    res = {"bc": bc_loss(pred, batch["actions"][:, n_hist - 1:n_hist - 1 + chunk])}
                    keys = ("bc",)
                bsz = int(batch["feats"].shape[0])
                for k in keys:
                    v = res[k]
                    v = float(v.detach()) if torch.is_tensor(v) else float(v)
                    acc[k] = acc.get(k, 0.0) + v * bsz
                n += bsz
        model.train()
        out_rec = {f"val_{k}": acc[k] / max(n, 1) for k in acc}
        out_rec.update({"step": step, "phase": "val", "val_windows": len(val_idx)})
        return out_rec

    def save(step: int, stop_reason: str | None, path: Path) -> None:
        meta = {"step": step, "seed": seed, "label": label, "profile": args.profile, "mode": args.mode,
                "config_sha256": cfg_sha, "cache_manifest_sha256": manifest["cache_manifest_sha256"],
                "encoder": enc_spec, "stop_reason": stop_reason, "device": args.device,
                "optimizer_state": opt.state_dict(), "git": manifest["git"], "versions": manifest["versions"],
                "selection": selector.state_dict(), "collapse_init_erank": collapse_init_erank}
        save_checkpoint(path, model, cfg, meta)

    def run_eval(step: int) -> None:
        nonlocal collapse_init_erank
        rec = evaluate(step)
        if args.mode == "wm":
            if step == 0 and collapse_init_erank is None:
                collapse_init_erank = rec.get("val_z_effective_rank")
            rec["collapse_gates"] = collapse_gates(
                {"z_mean_std": rec.get("val_z_mean_std"), "z_effective_rank": rec.get("val_z_effective_rank")},
                step=step, warmup_steps=warmup_steps, init_effective_rank=collapse_init_erank,
                min_z_mean_std=gate_min_z, min_erank_frac=gate_min_er)
        rec["wall_s"] = round(time.monotonic() - t0, 3)
        improved = selector.update(step, rec[sel_key])
        rec["best_so_far"] = {"key": sel_key, "step": selector.best_step, "value": selector.best_value,
                              "is_best": bool(improved)}
        log(rec)
        if improved:
            save(step, None, out / "checkpoints" / "best.pt")

    t0 = time.monotonic()
    deadline = t0 + args.max_minutes * 60.0 if args.max_minutes is not None else None
    stop_reason = "max_steps"
    step = start_step
    train_iter = iter(train_loader)
    model.train()
    last_eval_step = None
    last_periodic: Path | None = None
    try:
        if start_step == 0:  # step-0 validation: the initial effective rank (collapse gate reference), before any update
            run_eval(0)
            last_eval_step = 0
        while step < total_steps:
            if deadline is not None and time.monotonic() >= deadline:
                stop_reason = "max_minutes"
                break
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)
            batch = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}
            if args.mode == "wm":
                stats = wm_train_step(model, batch, opt, grad_clip=grad_clip)
            elif args.mode == "law":
                stats = law_train_step(model, law_aux, opt, batch, n_hist=h, chunk=chunk,
                                       w_aux=float((cfg.get("law") or {}).get("w_aux", 1.0)), grad_clip=grad_clip)
            else:
                stats = bc_train_step(model, opt, dict(batch, actions=batch["expert_actions"]), n_hist=h,
                                      chunk=chunk, grad_clip=grad_clip)
            step += 1
            log({"step": step, "phase": "train", "wall_s": round(time.monotonic() - t0, 3),
                 **{k: v for k, v in stats.items()}})
            if step % eval_every == 0:
                run_eval(step)
                last_eval_step = step
                if selector.should_stop():
                    stop_reason = "early_stop"
                    break
            if step % ckpt_every == 0:
                new_periodic = out / "checkpoints" / f"step_{step:07d}.pt"
                save(step, None, new_periodic)
                if last_periodic is not None and last_periodic.exists() and last_periodic != new_periodic:
                    last_periodic.unlink()  # keep only the latest periodic checkpoint (last + best are kept too)
                last_periodic = new_periodic
        if last_eval_step != step:  # final evaluation (skipped when the periodic one just ran at this step)
            run_eval(step)
        save(step, stop_reason, out / "checkpoints" / "last.pt")
        best_path = out / "checkpoints" / "best.pt"
        manifest.update({"status": "DONE", "stop_reason": stop_reason, "steps_completed": step,
                         "wall_s": round(time.monotonic() - t0, 3), "checkpoint": "checkpoints/last.pt",
                         "best_checkpoint": {"path": "checkpoints/best.pt" if best_path.exists() else None,
                                             "key": sel_key, "step": selector.best_step,
                                             "value": selector.best_value},
                         "collapse_init_effective_rank": collapse_init_erank,
                         "metrics": "metrics.jsonl",
                         "finished_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")})
        _write_json(manifest_path, plain(manifest))
    except Exception as exc:
        manifest.update({"status": "FAILED", "error": f"{type(exc).__name__}: {exc}", "steps_completed": step})
        _write_json(manifest_path, plain(manifest))
        print(f"error: training failed at step {step}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_RUNTIME

    print(f"[{label}] mode={args.mode} steps={step} stop_reason={stop_reason} wall={time.monotonic() - t0:.1f}s "
          f"checkpoint={out / 'checkpoints' / 'last.pt'}")
    return EXIT_OK


def _resolved_cfg_sha256(cfg: dict) -> str:
    import hashlib

    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
