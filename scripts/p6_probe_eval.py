#!/usr/bin/env python3
"""H4 offline probe evaluation: BEV occupancy read from the world-model latent, against a per-cell training prior.

Training-side and offline only (reads the oracle occupancy of the scenes through worldmodel.data and
datasets.p6_oracle_loader). No simulator, no GPU. The held-out split is never read (val only).

Primary test (P6_SPEC H4): on the VAL split, the BEV IoU of the probe (current frame) minus the IoU of a per-cell prior
must have a scene-cluster bootstrap 95% CI entirely above 0, for BOTH targets (dynamic-occupied and drivable).

* probe (current frame): the latent of the LAST state of each val window (z_t of the recorded frame, not an imagined
  one). Each window's last state is a distinct row, so every val row L-1 .. N-1 is evaluated once (rows 0 .. L-2 of a
  scene are never the last state of a window, so they are not evaluated).
* prior: per cell, the TRAIN-split frequency of the target (frames after the frame-0 rule). Two thresholds: the best one
  on TRAIN (primary; the stronger comparator) and 0.5 (the spec's default). The threshold is never chosen on val.
* targets: occupancy downsampled to the probe grid (60 x 40, 1 m cells) with worldmodel.losses.downsample_bev_targets.
  dynamic-occupied = class 2 (block max); drivable = block mean > 0.5. Probe prediction: dynamic = argmax class 2,
  drivable = sigmoid > 0.5.
* secondary (imagined): the probe on the rollout latent at horizon steps 1..10 along the RECORDED executed actions
  (open loop), against the occupancy of the corresponding recorded frame.

Usage::
    CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/p6_probe_eval.py \\
        --checkpoint runs/p6/wm_cpu/checkpoints/best.pt --cache runs/p6/cache/dinov2_p6v2 --data runs/p6/data/p6v2 \\
        --split val --out runs/p6/s2d/probe_wm

Exit codes: 0 ok | 2 usage, configuration or checkpoint error | 4 runtime error.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

EXIT_OK, EXIT_USAGE, EXIT_RUNTIME = 0, 2, 4
SCHEMA = "p6-probe-eval/1"
PRIOR_THRESHOLDS = np.round(np.linspace(0.0, 1.0, 101), 4)
DEFAULT_THR_05 = 0.5
IMAGINED_STEPS = 10
REPORT_STEPS = (1, 5, 10)
TARGETS = ("dynamic", "drivable")


def _load_offline_helpers():
    """The statistics and checkpoint helpers live in scripts/p6_offline_eval.py (scripts are not a package)."""
    spec = importlib.util.spec_from_file_location("p6_offline_eval", REPO / "scripts" / "p6_offline_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


OFF = _load_offline_helpers()


# ================================================================================================ targets and prior
def downsampled_targets(occupancy, factor: int):
    """(cls (N, gh, gw) long, drivable (N, gh, gw) bool) for a batch of (N, 2, H, W) uint8 occupancy."""
    import torch

    from openrealityview.worldmodel.losses import downsample_bev_targets

    cls, drv = downsample_bev_targets(torch.as_tensor(occupancy), factor=factor)
    return cls.numpy(), (drv.numpy() > 0.5)


def probe_predictions(system, z):
    """(dynamic (N, gh, gw) bool, drivable (N, gh, gw) bool) from latents z (N, S, d)."""
    import torch

    with torch.no_grad():
        occ_logits, drv_logit = system.probe(z)  # the probe reads z.detach() (detach_input)
        dyn = occ_logits.argmax(dim=1).numpy() == 2
        drv = (torch.sigmoid(drv_logit.squeeze(1)).numpy() > DEFAULT_THR_05)
    return dyn, drv


def pooled_counts(pred: np.ndarray, tgt: np.ndarray):
    """(intersection, union) summed over the leading (frame) axis of (N, gh, gw) boolean arrays."""
    return int(np.logical_and(pred, tgt).sum()), int(np.logical_or(pred, tgt).sum())


def train_prior_counts(data_dir: Path, scene_ids: Sequence[str], drop_first: bool, factor: int,
                       batch: int = 64) -> Dict[str, Any]:
    """Per-cell counts over the TRAIN frames (the frame-0 rule applied): how often each cell is dynamic / drivable."""
    from openrealityview.datasets.p6_oracle_loader import frame_ids_with_targets, load_occupancy

    n = 0
    dyn_cnt = drv_cnt = None
    used_scenes = []
    for sid in sorted(scene_ids):
        sdir = Path(data_dir) / "scenes" / sid
        fids = frame_ids_with_targets(sdir)
        if drop_first and fids:
            fids = fids[1:]
        if not fids:
            continue
        used_scenes.append(sid)
        for i in range(0, len(fids), batch):
            grids = np.stack([load_occupancy(sdir, f)[0] for f in fids[i:i + batch]])
            cls, drv = downsampled_targets(grids, factor)
            if dyn_cnt is None:
                dyn_cnt = np.zeros(cls.shape[1:], np.int64)
                drv_cnt = np.zeros(cls.shape[1:], np.int64)
            dyn_cnt += (cls == 2).sum(axis=0)
            drv_cnt += drv.sum(axis=0)
            n += int(cls.shape[0])
    if n == 0 or dyn_cnt is None:
        raise ValueError("no train frames found for the prior")
    return {"n_frames": n, "scenes": used_scenes, "dynamic": dyn_cnt, "drivable": drv_cnt}


def prior_pred(cnt: np.ndarray, n: int, thr: float) -> np.ndarray:
    return (cnt / float(n)) > float(thr)


def prior_train_iou(cnt: np.ndarray, n: int, thr: float) -> float:
    """Pooled train IoU of the per-cell prior at ``thr`` (train counts only)."""
    pred = prior_pred(cnt, n, thr)
    inter = float(cnt[pred].sum())
    union = float(n) * float(pred.sum()) + float(cnt[~pred].sum())
    return OFF.iou(inter, union)


def best_prior_threshold(cnt: np.ndarray, n: int) -> Dict[str, float]:
    ious = np.array([prior_train_iou(cnt, n, t) for t in PRIOR_THRESHOLDS])
    finite = np.where(np.isfinite(ious), ious, -1.0)
    i = int(np.argmax(finite))  # first maximum
    return {"thr": float(PRIOR_THRESHOLDS[i]), "train_iou": float(ious[i])}


# ================================================================================================ evaluation
def current_frame_counts(system, ds, prior: Dict[str, Any], thr_best: Dict[str, float], batch_size: int) -> Dict[str, Any]:
    """Per-window pooled counts for the probe and the two priors, on the last state of each window (current frame)."""
    import torch
    from torch.utils.data import DataLoader

    factor = int(system.factor)
    pred_prior = {}
    for tgt in TARGETS:
        pred_prior[f"{tgt}_best"] = prior_pred(prior[tgt], prior["n_frames"], thr_best[tgt]["thr"])
        pred_prior[f"{tgt}_05"] = prior_pred(prior[tgt], prior["n_frames"], DEFAULT_THR_05)
    rows: Dict[str, List[np.ndarray]] = {k: [] for k in (
        "scene", "probe_dynamic_I", "probe_dynamic_U", "probe_drivable_I", "probe_drivable_U",
        "best_dynamic_I", "best_dynamic_U", "best_drivable_I", "best_drivable_U",
        "thr05_dynamic_I", "thr05_dynamic_U", "thr05_drivable_I", "thr05_drivable_U",
        "allpos_dynamic_I", "allpos_dynamic_U", "allpos_drivable_I", "allpos_drivable_U",
        "pos_dynamic", "pos_drivable", "cells")}
    system.eval()
    with torch.no_grad():
        for batch in DataLoader(ds, batch_size=batch_size, shuffle=False):
            feats = batch["feats"][:, -1].float()  # current frame = last state of the window
            occ = batch["occupancy"][:, -1]
            z = system.wm.latent(feats)  # (B, S, d): the online latent of the recorded frame
            dyn_p, drv_p = probe_predictions(system, z)
            cls_t, drv_t = downsampled_targets(occ.numpy(), factor)
            dyn_t = cls_t == 2
            per_target = {"dynamic": (dyn_p, dyn_t), "drivable": (drv_p, drv_t)}
            rows["scene"].append(batch["scene_index"].numpy())
            for tgt, (p, t) in per_target.items():
                n_b = p.shape[0]
                flat = lambda a: a.reshape(n_b, -1).sum(axis=1)  # noqa: E731  (per-window count)
                rows[f"probe_{tgt}_I"].append(flat(np.logical_and(p, t)))
                rows[f"probe_{tgt}_U"].append(flat(np.logical_or(p, t)))
                rows[f"pos_{tgt}"].append(flat(t))
                for key, short in (("best", "best"), ("05", "thr05")):
                    pp = pred_prior[f"{tgt}_{key}"][None]
                    rows[f"{short}_{tgt}_I"].append(flat(np.logical_and(pp, t)))
                    rows[f"{short}_{tgt}_U"].append(flat(np.logical_or(pp, t)))
                allpos = np.ones_like(t)
                rows[f"allpos_{tgt}_I"].append(flat(t))
                rows[f"allpos_{tgt}_U"].append(flat(np.logical_or(allpos, t)))
            rows["cells"].append(np.full(batch["feats"].shape[0], int(np.prod(cls_t.shape[1:])), dtype=np.int64))
    return {k: np.concatenate(v) for k, v in rows.items() if v}


def imagined_counts(system, ds, batch_size: int) -> Dict[str, Any]:
    """Open-loop imagined occupancy: probe on the rollout latent at steps 1..10 along the recorded executed actions."""
    import torch
    from torch.utils.data import DataLoader

    h = system.h
    factor = int(system.factor)
    rows: Dict[str, List[np.ndarray]] = {"scene": []}
    for m in range(1, IMAGINED_STEPS + 1):
        for tgt in TARGETS:
            rows[f"{tgt}_I_{m}"] = []
            rows[f"{tgt}_U_{m}"] = []
    system.eval()
    with torch.no_grad():
        for batch in DataLoader(ds, batch_size=batch_size, shuffle=False):
            feats = batch["feats"].float()
            z_hist = system.wm.latent(feats[:, :h])  # (B, h, S, d) the recorded history
            actions = batch["actions"][:, h - 1:h - 1 + IMAGINED_STEPS].float()  # executed actions, recorded
            nav = batch["nav"][:, h - 1:h - 1 + IMAGINED_STEPS].float()
            z_roll = system.wm.rollout(z_hist, actions, nav)  # (B, 10, S, d)
            rows["scene"].append(batch["scene_index"].numpy())
            for m in range(1, IMAGINED_STEPS + 1):
                dyn_p, drv_p = probe_predictions(system, z_roll[:, m - 1])
                cls_t, drv_t = downsampled_targets(batch["occupancy"][:, h + m - 1].numpy(), factor)
                for tgt, p, t in (("dynamic", dyn_p, cls_t == 2), ("drivable", drv_p, drv_t)):
                    rows[f"{tgt}_I_{m}"].append(np.logical_and(p, t).reshape(p.shape[0], -1).sum(axis=1))
                    rows[f"{tgt}_U_{m}"].append(np.logical_or(p, t).reshape(p.shape[0], -1).sum(axis=1))
    return {k: np.concatenate(v) for k, v in rows.items()}


def _per_scene(counts: Dict[str, np.ndarray], keys: Sequence[str]) -> List[Dict[str, Any]]:
    scene = counts["scene"]
    out = []
    for si in np.unique(scene):
        sel = scene == si
        out.append({k: int(np.asarray(counts[k])[sel].sum()) for k in keys})
    return out


def _ratio(items, num: str, den: str) -> float:
    return OFF.iou(sum(it[num] for it in items), sum(it[den] for it in items))


def summarise_current(counts: Dict[str, Any], prior: Dict[str, Any], thr_best: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    keys = [k for k in counts if k not in ("scene",)]
    per = _per_scene(counts, keys)
    out: Dict[str, Any] = {"n_frames": int(counts["scene"].size), "n_scenes": len(per), "targets": {}}
    for tgt in TARGETS:
        pI, pU = f"probe_{tgt}_I", f"probe_{tgt}_U"
        positives = int(counts[f"pos_{tgt}"].sum())
        cells = int(counts["cells"].sum())
        block: Dict[str, Any] = {
            "positive_fraction_val": positives / max(cells, 1),
            "probe_iou": OFF.cluster_bootstrap(per, lambda it, a=pI, b=pU: _ratio(it, a, b)),
        }
        for name, label in (("best", "prior_best_train_threshold"), ("thr05", "prior_threshold_0.5")):
            bI, bU = f"{name}_{tgt}_I", f"{name}_{tgt}_U"
            block[label] = {"threshold": thr_best[tgt]["thr"] if name == "best" else DEFAULT_THR_05,
                            "iou": OFF.cluster_bootstrap(per, lambda it, a=bI, b=bU: _ratio(it, a, b))}
            diff = OFF.cluster_bootstrap(
                per, lambda it, a=pI, b=pU, c=bI, d=bU: _ratio(it, a, b) - _ratio(it, c, d))
            block[f"diff_probe_minus_{label}"] = diff
        block["reference_all_positive_iou"] = OFF.cluster_bootstrap(
            per, lambda it, a=f"allpos_{tgt}_I", b=f"allpos_{tgt}_U": _ratio(it, a, b))
        block["prior_train_iou_at_best_threshold"] = thr_best[tgt]["train_iou"]
        out["targets"][tgt] = block
    return out


def summarise_imagined(counts: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n_windows": int(counts["scene"].size), "steps": {}}
    for m in range(1, IMAGINED_STEPS + 1):
        keys = [f"dynamic_I_{m}", f"dynamic_U_{m}", f"drivable_I_{m}", f"drivable_U_{m}"]
        per = _per_scene(counts, keys)
        out["steps"][str(m)] = {
            tgt: OFF.cluster_bootstrap(per, lambda it, a=f"{tgt}_I_{m}", b=f"{tgt}_U_{m}": _ratio(it, a, b))
            for tgt in TARGETS
        }
    return out


def h4_verdict(current: Dict[str, Any]) -> Dict[str, Any]:
    """SUPPORTED iff, for both targets, the CI of (probe - best-train-threshold prior) lies entirely above 0."""
    per_target = {}
    for tgt in TARGETS:
        d = current["targets"][tgt]["diff_probe_minus_prior_best_train_threshold"]
        lo = d["ci_lo"]
        per_target[tgt] = {"diff": d["point"], "ci_lo": lo, "ci_hi": d["ci_hi"],
                           "ci_above_zero": (lo is not None and not math.isnan(lo) and lo > 0.0)}
    nan_any = any(math.isnan(v["ci_lo"]) for v in per_target.values())
    if nan_any:
        verdict = "NOT_ESTIMABLE"
    elif all(v["ci_above_zero"] for v in per_target.values()):
        verdict = "SUPPORTED"
    else:
        verdict = "NOT_SUPPORTED"
    return {"verdict": verdict, "rule": "SUPPORTED iff the 95% scene-cluster CI of IoU(probe) - IoU(prior, best train "
                                          "threshold) is entirely above 0 for both dynamic and drivable targets",
            "per_target": per_target,
            "label_note": "the probe reads 2x4 pooled tokens: a negative result is informative about the features"}


# ================================================================================================ CLI
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--split", default="val", choices=list(OFF.SPLITS_ALLOWED))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--skip-imagined", action="store_true", help="skip the horizon-10 rollouts (current frame only)")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    out = args.out if args.out.is_absolute() else (REPO / args.out)
    if out.exists() and any(out.iterdir()):
        print(f"error: {out} exists and is not empty; choose a new --out", file=sys.stderr)
        return EXIT_USAGE
    try:
        import torch

        from openrealityview.worldmodel.cache_format import CACHE_MANIFEST_NAME, read_cache_manifest, sha256_file
    except ImportError as exc:  # pragma: no cover
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_RUNTIME
    torch.set_num_threads(max(1, int(args.threads)))
    t0 = time.monotonic()
    try:
        ck = OFF.load_offline_checkpoint(args.checkpoint)
        if ck["mode"] != "wm":
            print(f"error: --checkpoint must be a world-model checkpoint, got mode {ck['mode']!r}", file=sys.stderr)
            return EXIT_USAGE
        manifest = read_cache_manifest(args.cache)
        OFF.check_cache_matches(ck, manifest)
    except (OSError, ValueError, KeyError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    system = ck["module"]
    cfg = ck["cfg"]
    factor = int(cfg["probe"]["factor"])
    drop_first = bool(cfg["train"].get("drop_first_frame", True))
    train_scene_ids = [sid for sid, m in manifest["scenes"].items() if m["split"] == "train"]
    try:
        prior = train_prior_counts(args.data, train_scene_ids, drop_first, factor)
        thr_best = {tgt: best_prior_threshold(prior[tgt], prior["n_frames"]) for tgt in TARGETS}
        ds = OFF.make_dataset(args.cache, args.data, args.split, cfg, horizon=int(cfg["train"]["H_train"]))
        counts = current_frame_counts(system, ds, prior, thr_best, args.batch_size)
        current = summarise_current(counts, prior, thr_best)
        imagined = None
        if not args.skip_imagined:
            ds10 = OFF.make_dataset(args.cache, args.data, args.split, cfg, horizon=IMAGINED_STEPS)
            imagined = summarise_imagined(imagined_counts(system, ds10, args.batch_size))
    except (OSError, ValueError, KeyError, RuntimeError, IndexError) as exc:
        print(f"error: probe evaluation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_RUNTIME

    h4 = h4_verdict(current)
    result = {
        "schema": SCHEMA, "label": ck["label"], "split": args.split,
        "checkpoint": {"path": ck["path"], "file_sha256": ck["file_sha256"], "state_sha256": ck["state_sha256"],
                       "label": ck["label"], **ck["meta"]},
        "cache": {"dir": str(args.cache), "manifest_sha256": sha256_file(args.cache / CACHE_MANIFEST_NAME),
                  "encoder": manifest["encoder"]["name"]},
        "data_dir": str(args.data), "probe_grid": list(cfg["probe"]["grid_hw"]), "factor": factor,
        "prior": {"definition": "per cell, TRAIN-split frequency of the target over frames after the frame-0 rule; "
                                "predicted positive when frequency > threshold",
                  "train_frames": prior["n_frames"], "train_scenes": len(prior["scenes"]),
                  "thresholds_grid": [float(PRIOR_THRESHOLDS[0]), float(PRIOR_THRESHOLDS[-1]), len(PRIOR_THRESHOLDS)],
                  "best_train_threshold": thr_best},
        "current_frame": current,
        "imagined": imagined,
        "H4": h4,
        "bootstrap": {"n_resamples": OFF.N_RESAMPLES, "seed": OFF.BOOT_SEED, "confidence": OFF.CONFIDENCE,
                      "method": "percentile, scene-cluster"},
        "wall_s": round(time.monotonic() - t0, 2),
        "not_verified": ["no closed-loop test (held-out split untouched)",
                         "probe on 2x4 pooled DINOv2 tokens: a 1 m grid is coarse (P6_SPEC section 10)"],
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe_eval.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    _print_short(result)
    return EXIT_OK


def _fmt(d: Dict[str, Any]) -> str:
    if d is None:
        return "n/a"
    f = lambda v: "nan" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.4f}"  # noqa: E731
    return f"{f(d['point'])} [{f(d['ci_lo'])}, {f(d['ci_hi'])}]"


def _print_short(res: Dict[str, Any]) -> None:
    cur = res["current_frame"]
    print(f"[probe] label={res['label']} split={res['split']} frames={cur['n_frames']} scenes={cur['n_scenes']} "
          f"train_frames={res['prior']['train_frames']}")
    for tgt in TARGETS:
        b = cur["targets"][tgt]
        print(f"[probe] {tgt}: probe_iou={_fmt(b['probe_iou'])} prior_best={_fmt(b['prior_best_train_threshold']['iou'])} "
              f"(thr {b['prior_best_train_threshold']['threshold']}) diff={_fmt(b['diff_probe_minus_prior_best_train_threshold'])}")
    if res["imagined"]:
        for m in REPORT_STEPS:
            s = res["imagined"]["steps"][str(m)]
            print(f"[imagined] step={m} dynamic={_fmt(s['dynamic'])} drivable={_fmt(s['drivable'])}")
    print(f"[H4] {res['H4']['verdict']}")


if __name__ == "__main__":
    raise SystemExit(main())
