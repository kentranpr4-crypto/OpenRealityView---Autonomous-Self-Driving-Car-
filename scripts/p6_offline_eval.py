#!/usr/bin/env python3
"""Offline evaluation of P6 checkpoints on the VALIDATION split: latent prediction, cost heads, BC. No simulator, no GPU.

Reads the cached features (scripts/p6_cache_features.py) and the oracle targets of the val scenes (training side, through
worldmodel.data). The held-out split is refused: it is evaluated once, in closed loop (P6_SPEC section 2).

Usage (CPU; the label written in the output is the checkpoint's own label, never upgraded here)::

    CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/p6_offline_eval.py \\
        --checkpoint runs/p6/wm_cpu/checkpoints/best.pt --bc runs/p6/bc_cpu/checkpoints/best.pt \\
        --cache runs/p6/cache/dinov2_p6v2 --data runs/p6/data/p6v2 --split val --out runs/p6/s2d/offline_wm

Reports, in <out>/offline_eval.json (new directory; every number has n and a scene-cluster bootstrap CI):
  latent  prediction error of the rollout latent against the target latent of the same frame, per horizon step k = 1..H,
          with the persistence baseline (the last observed latent repeated).
  cost    AUROC and AUPRC of the collision and off-road heads against the HORIZON labels (train.cost_label_horizon_k of
          the checkpoint), with positive / negative counts, and the progress MAE.
  bc      (with --bc) BC action MSE against the expert action on the same windows, and the zero-action reference.

Bootstrap: percentile CI, resampling SCENES with replacement (cluster bootstrap), 2000 resamples, seed 0. A CI estimated from
fewer than 5 scenes with a positive label is flagged CI_UNRELIABLE (the val split has few crash and off-road episodes).

Exit codes: 0 ok | 2 usage, configuration or checkpoint error | 4 runtime error.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

EXIT_OK, EXIT_USAGE, EXIT_RUNTIME = 0, 2, 4
SCHEMA = "p6-offline-eval/1"
SPLITS_ALLOWED = ("val", "train")  # the held-out split is never read offline
N_RESAMPLES = 2000
BOOT_SEED = 0
CONFIDENCE = 0.95
MIN_POS_SCENES = 5
DEFAULT_HORIZON_K = 5  # configs/p6_worldmodel.yaml train.cost_label_horizon_k (used only for checkpoints that lack it)


# ================================================================================================ statistics (pure)
def auroc(y: Sequence, s: Sequence) -> float:
    """Area under the ROC curve (Mann-Whitney U with average ranks for ties). NaN when a class is missing."""
    y = np.asarray(y, dtype=bool).reshape(-1)
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    n1 = int(y.sum())
    n0 = int(y.size - n1)
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    _, inv, counts = np.unique(ss, return_inverse=True, return_counts=True)
    avg_rank_of_group = np.cumsum(counts) - (counts - 1) / 2.0  # 1-based average rank of each tied group
    ranks = np.empty(s.size, dtype=np.float64)
    ranks[order] = avg_rank_of_group[inv]
    r1 = float(ranks[y].sum())
    return (r1 - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def average_precision(y: Sequence, s: Sequence) -> float:
    """Average precision (step-wise area under the precision-recall curve over distinct score thresholds).
    NaN when there is no positive."""
    y = np.asarray(y, dtype=bool).reshape(-1)
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    ys, ss = y[order], s[order]
    last_of_group = np.r_[np.nonzero(np.diff(ss))[0], ys.size - 1]  # index of the last sample of each distinct score
    tp = np.cumsum(ys)[last_of_group].astype(np.float64)
    fp = (last_of_group + 1) - tp
    precision = tp / (tp + fp)
    recall = tp / n_pos
    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))


def iou(intersection: float, union: float) -> float:
    """Intersection over union of pooled counts. NaN when the union is empty."""
    return float(intersection) / float(union) if union else float("nan")


def cluster_bootstrap(per_scene: Sequence[Any], stat: Callable[[Sequence[Any]], float], *,
                      n_resamples: int = N_RESAMPLES, seed: int = BOOT_SEED, confidence: float = CONFIDENCE) -> Dict[str, Any]:
    """Percentile bootstrap that resamples SCENES (clusters of correlated windows) with replacement.

    ``per_scene``: one item per scene; ``stat(items)`` computes the statistic from a list of items (repeats allowed).
    Returns the point estimate on all scenes and the percentile interval over the finite resamples.
    """
    m = len(per_scene)
    point = float(stat(list(per_scene))) if m else float("nan")
    rng = np.random.default_rng(int(seed))
    draws = np.empty(int(n_resamples), dtype=np.float64)
    for b in range(int(n_resamples)):
        idx = rng.integers(0, m, size=m) if m else np.zeros(0, dtype=np.int64)
        draws[b] = float(stat([per_scene[i] for i in idx])) if m else float("nan")
    finite = draws[np.isfinite(draws)]
    alpha = (1.0 - confidence) / 2.0
    if finite.size >= max(2, int(0.5 * n_resamples)):
        lo, hi = (float(v) for v in np.percentile(finite, [100 * alpha, 100 * (1 - alpha)]))
    else:
        lo, hi = float("nan"), float("nan")
    return {"point": point, "ci_lo": lo, "ci_hi": hi, "n_scenes": int(m), "n_resamples": int(n_resamples),
            "n_finite_resamples": int(finite.size), "confidence": confidence,
            "method": "percentile, scene-cluster bootstrap (resample scenes with replacement)"}


def ci_reliability(positive_scenes: int) -> str:
    return "OK" if positive_scenes >= MIN_POS_SCENES else f"CI_UNRELIABLE (positive scenes {positive_scenes} < {MIN_POS_SCENES})"


# ================================================================================================ checkpoints
def load_offline_checkpoint(path: Path) -> Dict[str, Any]:
    """Rebuild the checkpoint's module WITHOUT an encoder (features are cached; no encoder weights are needed).

    The payload is read with weights_only=True, the same format check as worldmodel.checkpoint.load_policy."""
    import torch

    from openrealityview.worldmodel.checkpoint import CHECKPOINT_FORMAT, CHECKPOINT_VERSION, MODES, state_sha256
    from openrealityview.worldmodel.trainer import WorldModelSystem, build_bc_policy

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != CHECKPOINT_FORMAT or payload.get("format_version") != CHECKPOINT_VERSION:
        raise ValueError(f"{path}: not a {CHECKPOINT_FORMAT} v{CHECKPOINT_VERSION} checkpoint")
    mode = payload["mode"]
    if mode not in MODES:
        raise ValueError(f"{path}: unknown mode {mode!r}")
    cfg = payload["cfg"]
    module = WorldModelSystem(cfg, encoder=None) if mode == "wm" else build_bc_policy(cfg, encoder=None)
    module.load_state_dict(payload["state_dict"], strict=True)
    module.eval()
    meta = dict(payload.get("meta", {}) or {})
    return {"path": str(path), "file_sha256": _file_sha256(path), "mode": mode, "cfg": cfg, "module": module,
            "label": str(meta.get("label", "UNLABELED")), "encoder": payload.get("encoder", {}),
            "meta": {k: meta.get(k) for k in ("step", "seed", "config_sha256", "cache_manifest_sha256", "stop_reason",
                                              "profile", "label")},
            "state_sha256": state_sha256(module)}


def _file_sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_cache_matches(ckpt: Dict[str, Any], manifest: Dict[str, Any]) -> None:
    """Same encoder family and feature width as the checkpoint (the rule scripts/p6_train.py enforces)."""
    name_c = str(ckpt["cfg"]["encoder"]["name"]).lower()
    name_k = str(manifest["encoder"]["name"]).lower()
    if name_c != name_k:
        raise ValueError(f"checkpoint encoder {name_c!r} != cache encoder {name_k!r}")
    if int(ckpt["cfg"]["encoder"]["enc_dim"]) != int(manifest["enc_dim"]):
        raise ValueError(f"checkpoint enc_dim {ckpt['cfg']['encoder']['enc_dim']} != cache enc_dim {manifest['enc_dim']}")


def make_dataset(cache: Path, data: Path, split: str, cfg: Dict[str, Any], *, horizon: int):
    from openrealityview.worldmodel.data import P6WindowDataset

    tr = cfg["train"]
    return P6WindowDataset(
        cache, data, split, history=int(cfg["world_model"]["history"]), horizon=int(horizon),
        k_grid=tuple(int(x) for x in cfg["encoder"]["grid"]), purpose="train",
        expected_enc_dim=int(cfg["encoder"]["enc_dim"]), drop_first_frame=bool(tr.get("drop_first_frame", True)),
        cost_label_horizon_k=int(tr.get("cost_label_horizon_k", DEFAULT_HORIZON_K)),
    )


# ================================================================================================ evaluation
def _group_scenes(scene_index: np.ndarray, values: Dict[str, np.ndarray]) -> List[Dict[str, np.ndarray]]:
    """Split per-window arrays into one dict per scene (scenes with no window are absent)."""
    out = []
    for si in np.unique(scene_index):
        sel = scene_index == si
        out.append({k: v[sel] for k, v in values.items()})
    return out


def eval_latent_and_cost(system, ds, batch_size: int, nav_mode: str = "constant") -> Dict[str, Any]:
    """Per-window quantities of the world model on the val windows (rollout over H steps, cost heads, progress)."""
    import torch
    from torch.utils.data import DataLoader

    # nav_mode "constant": the nav of the current frame for every imagined step, as in the planner. "future": the logged
    # nav of each later frame (contains the future ego speed); this is what results without a "nav_mode" field used.
    if nav_mode not in ("constant", "future"):
        raise ValueError(f"unknown nav_mode {nav_mode!r}")
    h, T = system.h, ds.length
    H = T - h
    rows: Dict[str, List[np.ndarray]] = {k: [] for k in ("scene", "se", "persist", "col_p", "off_p", "prog", "col_y",
                                                          "off_y", "prog_y")}
    system.eval()
    with torch.no_grad():
        for batch in DataLoader(ds, batch_size=batch_size, shuffle=False):
            feats = batch["feats"].float()
            b = feats.shape[0]
            z = system.wm.latent(feats)  # (B, T, S, d) online path
            zt = system.wm.latent(feats, target=True)  # (B, T, S, d) target path (= the training target)
            nav = batch["nav"].float()
            if nav_mode == "constant":
                nav_in = nav_out = nav[:, h - 1:h].expand(b, H, -1)
            else:
                nav_in, nav_out = nav[:, h - 1:T - 1], nav[:, h:T]
            z_roll = system.wm.rollout(z[:, :h], batch["actions"][:, h - 1:].float(), nav_in)  # (B,H,S,d)
            tgt = zt[:, h:T]
            se = ((z_roll - tgt) ** 2).mean(dim=(-2, -1))  # (B, H)
            persist = ((z[:, h - 1:h] - tgt) ** 2).mean(dim=(-2, -1))  # (B, H)
            s, d = z_roll.shape[-2], z_roll.shape[-1]
            out = system.heads(z_roll.reshape(b * H, s, d), nav_out.reshape(b * H, -1))
            rows["scene"].append(batch["scene_index"].numpy())
            rows["se"].append(se.numpy())
            rows["persist"].append(persist.numpy())
            rows["col_p"].append(torch.sigmoid(out["collision_logit"]).reshape(b, H).numpy())
            rows["off_p"].append(torch.sigmoid(out["offroad_logit"]).reshape(b, H).numpy())
            rows["prog"].append(out["progress"].reshape(b, H).numpy())
            rows["col_y"].append(batch["collision"][:, h:T].numpy())
            rows["off_y"].append(batch["offroad"][:, h:T].numpy())
            rows["prog_y"].append(batch["progress"][:, h:T].numpy())
    cat = {k: np.concatenate(v, axis=0) for k, v in rows.items()}
    return {"H": H, "h": h, "arrays": cat}


def eval_bc(bc, ds, batch_size: int) -> Dict[str, Any]:
    """BC action MSE against the expert action of the current frame (index h-1), and the zero-action reference."""
    import torch
    from torch.utils.data import DataLoader

    h = int(bc["cfg"]["world_model"]["history"])
    policy = bc["module"]
    chunk = int(bc["cfg"]["bc"]["chunk"])
    scenes, sq, sq0, n = [], [], [], []
    with torch.no_grad():
        for batch in DataLoader(ds, batch_size=batch_size, shuffle=False):
            tokens = batch["feats"][:, h - 1].float()
            pred = policy(tokens, batch["nav"][:, h - 1].float())  # (B, chunk, 2)
            target = batch["expert_actions"][:, h - 1:h - 1 + chunk].float()
            if pred.shape != target.shape:
                raise ValueError(f"BC shape mismatch {tuple(pred.shape)} vs {tuple(target.shape)}")
            scenes.append(batch["scene_index"].numpy())
            sq.append(((pred - target) ** 2).sum(dim=1).numpy())  # (B, 2) squared error per action dim
            sq0.append((target ** 2).sum(dim=1).numpy())
    return {"chunk": chunk, "scene_index": np.concatenate(scenes), "sq": np.concatenate(sq), "sq0": np.concatenate(sq0)}


def summarise_latent(arrays: Dict[str, np.ndarray], scene_index: np.ndarray, H: int) -> List[Dict[str, Any]]:
    per_scene = []
    for si in np.unique(scene_index):
        sel = scene_index == si
        per_scene.append({"se_sum": arrays["se"][sel].sum(axis=0), "pe_sum": arrays["persist"][sel].sum(axis=0),
                          "n": int(sel.sum())})
    out = []
    for k in range(H):
        def stat_wm(items, k=k):
            return sum(float(it["se_sum"][k]) for it in items) / max(sum(it["n"] for it in items), 1)

        def stat_persist(items, k=k):
            return sum(float(it["pe_sum"][k]) for it in items) / max(sum(it["n"] for it in items), 1)

        out.append({"k": k + 1, "mse": cluster_bootstrap(per_scene, stat_wm),
                    "persistence_mse": cluster_bootstrap(per_scene, stat_persist)})
    return out


def summarise_cost(arrays: Dict[str, np.ndarray], scene_index: np.ndarray, horizon_k: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {"cost_label_horizon_k": int(horizon_k), "states_per_window": int(arrays["col_y"].shape[1])}
    for key, p_key, y_key, title in (("collision", "col_p", "col_y", "collision"), ("offroad", "off_p", "off_y", "offroad")):
        y_all = arrays[y_key].reshape(-1) > 0.5
        p_all = arrays[p_key].reshape(-1)
        pos = int(y_all.sum())
        neg = int(y_all.size - pos)
        per_scene, pos_scenes = [], 0
        for si in np.unique(scene_index):
            sel = scene_index == si
            ys = arrays[y_key][sel].reshape(-1) > 0.5
            pos_scenes += int(ys.any())
            per_scene.append({"y": ys, "p": arrays[p_key][sel].reshape(-1)})

        def stat_auroc(items):
            return auroc(np.concatenate([it["y"] for it in items]), np.concatenate([it["p"] for it in items]))

        def stat_auprc(items):
            return average_precision(np.concatenate([it["y"] for it in items]), np.concatenate([it["p"] for it in items]))

        out[title] = {
            "label": f"horizon-{horizon_k} {title} event within the next {horizon_k} steps (predicted states)",
            "positives": pos, "negatives": neg, "positive_scenes": pos_scenes,
            "positive_scenes_total": int(sum(1 for it in per_scene if it["y"].any())),
            "ci_reliability": ci_reliability(pos_scenes),
            "auroc": cluster_bootstrap(per_scene, stat_auroc),
            "auprc": cluster_bootstrap(per_scene, stat_auprc),
            "mean_predicted_probability": float(p_all.mean()) if p_all.size else float("nan"),
        }
    # progress: MAE in metres per control step (label = progress_m of the step that produced the state)
    per_scene = []
    for si in np.unique(scene_index):
        sel = scene_index == si
        err = np.abs(arrays["prog"][sel] - arrays["prog_y"][sel])
        per_scene.append({"abs_sum": float(err.sum()), "n": int(err.size)})

    def stat_mae(items):
        return sum(it["abs_sum"] for it in items) / max(sum(it["n"] for it in items), 1)

    out["progress_mae_m_per_step"] = cluster_bootstrap(per_scene, stat_mae)
    out["progress_label_mean_m_per_step"] = float(arrays["prog_y"].mean())
    return out


def summarise_bc(bc_res: Dict[str, Any]) -> Dict[str, Any]:
    scene_index = bc_res["scene_index"]
    per_scene = []
    for si in np.unique(scene_index):
        sel = scene_index == si
        per_scene.append({"sq_sum": bc_res["sq"][sel].sum(axis=0), "sq0_sum": bc_res["sq0"][sel].sum(axis=0),
                          "n": int(sel.sum())})

    def mse(items, key="sq_sum", dims=(0, 1)):
        n = max(sum(it["n"] for it in items), 1)
        return sum(float(np.sum(it[key][list(dims)])) for it in items) / (n * len(dims))

    return {
        "windows": int(scene_index.size), "chunk": bc_res["chunk"],
        "mse_mean_over_dims": cluster_bootstrap(per_scene, lambda it: mse(it)),
        "mse_steering": cluster_bootstrap(per_scene, lambda it: mse(it, dims=(0,))),
        "mse_throttle_brake": cluster_bootstrap(per_scene, lambda it: mse(it, dims=(1,))),
        "reference_zero_action_mse": cluster_bootstrap(per_scene, lambda it: mse(it, key="sq0_sum")),
    }


# ================================================================================================ CLI
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, type=Path, help="world-model checkpoint (mode wm)")
    p.add_argument("--bc", type=Path, default=None, help="optional BC checkpoint (mode bc), evaluated on the same windows")
    p.add_argument("--cache", required=True, type=Path, help="feature cache directory (scripts/p6_cache_features.py)")
    p.add_argument("--data", required=True, type=Path, help="P6 dataset root (oracle targets are read here)")
    p.add_argument("--split", default="val", choices=list(SPLITS_ALLOWED))
    p.add_argument("--out", required=True, type=Path, help="new output directory (offline_eval.json)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--nav-mode", choices=("constant", "future"), default="constant",
                   help="nav of the imagined steps: constant = current frame, as in the planner; future = logged later navs")
    p.add_argument("--threads", type=int, default=4, help="torch intra-op threads (CPU)")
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
    except ImportError as exc:  # pragma: no cover - environment problem
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_RUNTIME
    torch.set_num_threads(max(1, int(args.threads)))
    t0 = time.monotonic()
    try:
        wm = load_offline_checkpoint(args.checkpoint)
        if wm["mode"] != "wm":
            print(f"error: --checkpoint must be a world-model checkpoint, got mode {wm['mode']!r} (use --bc)",
                  file=sys.stderr)
            return EXIT_USAGE
        bc = load_offline_checkpoint(args.bc) if args.bc is not None else None
        if bc is not None and bc["mode"] != "bc":
            print(f"error: --bc must be a BC checkpoint, got mode {bc['mode']!r}", file=sys.stderr)
            return EXIT_USAGE
        manifest = read_cache_manifest(args.cache)
        check_cache_matches(wm, manifest)
        if bc is not None:
            check_cache_matches(bc, manifest)
    except (OSError, ValueError, KeyError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    cfg = wm["cfg"]
    horizon_k = int(cfg["train"].get("cost_label_horizon_k", DEFAULT_HORIZON_K))
    try:
        ds = make_dataset(args.cache, args.data, args.split, cfg, horizon=int(cfg["train"]["H_train"]))
        res = eval_latent_and_cost(wm["module"], ds, args.batch_size, args.nav_mode)
        scene_index = res["arrays"].pop("scene")
        latent = summarise_latent(res["arrays"], scene_index, res["H"])
        cost = summarise_cost(res["arrays"], scene_index, horizon_k)
        bc_summary = None
        if bc is not None:
            bc_ds = make_dataset(args.cache, args.data, args.split, bc["cfg"], horizon=int(bc["cfg"]["train"]["H_train"]))
            bc_summary = summarise_bc(eval_bc(bc, bc_ds, args.batch_size))
    except (OSError, ValueError, KeyError, RuntimeError, IndexError) as exc:
        print(f"error: offline evaluation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_RUNTIME

    label = wm["label"]
    result = {
        "schema": SCHEMA, "label": label, "split": args.split,
        "checkpoint": {"path": wm["path"], "file_sha256": wm["file_sha256"], "state_sha256": wm["state_sha256"],
                       "label": label, **wm["meta"]},
        "bc_checkpoint": None if bc is None else {"path": bc["path"], "file_sha256": bc["file_sha256"],
                                                  "label": bc["label"], **bc["meta"]},
        "cache": {"dir": str(args.cache), "manifest_sha256": sha256_file(args.cache / CACHE_MANIFEST_NAME),
                  "encoder": manifest["encoder"]["name"]},
        "data_dir": str(args.data),
        "nav_mode": args.nav_mode, "history": ds.history, "horizon": ds.horizon, "drop_first_frame": ds.drop_first_frame,
        "n_windows": int(scene_index.size), "n_scenes": int(np.unique(scene_index).size),
        "latent": {"definition": "MSE over tokens and dims of rollout latent vs target latent of the same frame, per step k",
                   "per_step": latent},
        "cost": cost,
        "bc": bc_summary,
        "bootstrap": {"n_resamples": N_RESAMPLES, "seed": BOOT_SEED, "confidence": CONFIDENCE,
                      "method": "percentile, scene-cluster"},
        "wall_s": round(time.monotonic() - t0, 2),
        "not_verified": ["no simulator closed-loop metric (see p6_closed_loop_eval.py)",
                         "val has few positive scenes: see ci_reliability per label"],
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "offline_eval.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    _print_short(result)
    return EXIT_OK


def _fmt(d: Dict[str, Any]) -> str:
    if d is None:
        return "n/a"
    p, lo, hi = d.get("point"), d.get("ci_lo"), d.get("ci_hi")
    f = lambda v: "nan" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.4f}"  # noqa: E731
    return f"{f(p)} [{f(lo)}, {f(hi)}]"


def _print_short(res: Dict[str, Any]) -> None:
    print(f"[offline] label={res['label']} split={res['split']} windows={res['n_windows']} scenes={res['n_scenes']}")
    for row in res["latent"]["per_step"]:
        print(f"[latent] k={row['k']} mse={_fmt(row['mse'])} persistence={_fmt(row['persistence_mse'])}")
    for key in ("collision", "offroad"):
        c = res["cost"][key]
        print(f"[cost] {key} positives={c['positives']} negatives={c['negatives']} "
              f"positive_scenes={c['positive_scenes']} auroc={_fmt(c['auroc'])} auprc={_fmt(c['auprc'])} "
              f"{c['ci_reliability']}")
    print(f"[cost] progress_mae={_fmt(res['cost']['progress_mae_m_per_step'])}")
    if res["bc"] is not None:
        print(f"[bc] mse={_fmt(res['bc']['mse_mean_over_dims'])} zero_action_ref={_fmt(res['bc']['reference_zero_action_mse'])}")


if __name__ == "__main__":
    raise SystemExit(main())
