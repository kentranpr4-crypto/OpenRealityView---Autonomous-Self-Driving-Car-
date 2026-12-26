#!/usr/bin/env python3
"""Can the pooled front-camera tokens tell that a vehicle is ahead? (design check for the token grid; CPU only)

For frames of a P6 dataset, the frozen DINOv2-small patch features of the front camera are average-pooled to several
token grids. For each grid the same probe (the cost heads' AttentionPool + MLP) is trained to predict whether the oracle
BEV has a dynamic cell in a region ahead of the ego. Scenes are split into train / test folds, so no scene is in both.
Reports AUROC and average precision per grid and region, mean over --seeds probe initialisations.

TRAINING-SIDE diagnostic: it reads targets/ through the P6 oracle loader. Nothing here is used at inference.

    CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/p6_token_resolution_probe.py --data runs/p6/data/p6v2 \\
        --out runs/p6/v2/token_probe.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

GRIDS = ((2, 4), (4, 8), (8, 16))
# ego frame metres: (x_min, x_max, |y| max). BEV row 0 = +30 m ahead, column 0 = +20 m left, 0.25 m cells
REGIONS = {"corridor_3_15m": (3.0, 15.0, 2.0), "corridor_3_25m": (3.0, 25.0, 2.0), "wide_3_25m": (3.0, 25.0, 6.0)}


def region_has_dynamic(occ: np.ndarray, region) -> bool:
    x0, x1, y = region
    rows = slice(int((30.0 - x1) / 0.25), int((30.0 - x0) / 0.25))
    cols = slice(int((20.0 - y) / 0.25), int((20.0 + y) / 0.25))
    return bool((occ[0, rows, cols] == 2).any())


def auroc_ap(score: np.ndarray, y: np.ndarray):
    order = np.argsort(-score, kind="stable")
    y = y[order].astype(float)
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    tpr, fpr = np.r_[0, tp / tp[-1]], np.r_[0, fp / fp[-1]]
    auroc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2))
    return auroc, float(np.sum((tp / (tp + fp)) * y) / y.sum())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, default=None,
                    help="also probe the 2x4 tokens after the trained projector of this world-model checkpoint")
    ap.add_argument("--features", type=Path, default=None, help="reuse / write the encoded features here (.npz)")
    ap.add_argument("--every", type=int, default=16, help="use every Nth frame of a scene")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(argv)

    import torch
    import torch.nn as nn
    from PIL import Image

    from openrealityview.datasets.p6_oracle_loader import load_occupancy
    from openrealityview.worldmodel.encoders import build_encoder
    from openrealityview.worldmodel.model import AttentionPool
    from openrealityview.worldmodel.tokens import pool_tokens

    torch.set_num_threads(args.threads)
    finest = GRIDS[-1]
    cached = args.features is not None and args.features.is_file()
    enc = None if cached else build_encoder("dinov2", grid=finest)
    items = []
    for sd in sorted(p for p in (args.data / "scenes").iterdir() if p.is_dir()):
        frames = sorted(p.name for p in (sd / "frames").iterdir())
        items += [(sd, int(f)) for f in frames[1::args.every]]
    t0 = time.time()
    feats, labels, fold = [], {k: [] for k in REGIONS}, []
    if cached:
        with np.load(args.features) as z:
            if z["ids"].tolist() != [f"{sd.name}/{f}" for sd, f in items]:
                raise SystemExit(f"{args.features} holds other frames")
            X, fold, labels = torch.from_numpy(z["x"]).float(), z["fold"], {k: z[k] for k in REGIONS}
    for i in range(0, 0 if cached else len(items), 32):
        chunk = items[i:i + 32]
        imgs = np.stack([np.asarray(Image.open(sd / "frames" / f"{f:06d}" / "rgb" / "front.jpg")) for sd, f in chunk])
        x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float().div_(255.0)  # as TokenEncoder.encode does
        with torch.no_grad():
            fm = enc._features(x)  # (n, D, 16, 28)
            feats.append(torch.nn.functional.adaptive_avg_pool2d(fm, finest).flatten(2).permute(0, 2, 1).half())
        for sd, f in chunk:
            occ = load_occupancy(sd, f)[0]
            for k, r in REGIONS.items():
                labels[k].append(region_has_dynamic(occ, r))
            fold.append(int(hashlib.sha256(sd.name.encode()).hexdigest(), 16) % 4 == 0)
    if not cached:
        X = torch.cat(feats).float()
    if not bool(torch.isfinite(X).all()):
        raise SystemExit("non-finite features")
    fold = np.array(fold)
    if args.features is not None and not cached:
        args.features.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.features, x=X.half().numpy(), fold=fold, ids=[f"{sd.name}/{f}" for sd, f in items], **labels)
    print(f"{len(items)} frames encoded in {time.time() - t0:.0f} s; test fold {fold.mean():.2f}", flush=True)

    class Probe(nn.Module):
        def __init__(self, k: int, width: int, d: int = 128) -> None:
            super().__init__()
            self.proj, self.pool = nn.Linear(width, d), AttentionPool(k, d, 4)
            self.mlp = nn.Sequential(nn.Linear(5 * d, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, len(REGIONS)))

        def forward(self, z):
            return self.mlp(self.pool(self.proj(z)))

    Y = torch.tensor(np.stack([labels[k] for k in REGIONS], 1), dtype=torch.float32)
    tr, te = torch.from_numpy(np.where(~fold)[0]), torch.from_numpy(np.where(fold)[0])
    pw = ((1 - Y[tr]).sum(0) / Y[tr].sum(0).clamp_min(1)).clamp(1, 50)
    out = {"data": str(args.data), "frames": len(items), "train": len(tr), "test": len(te), "epochs": args.epochs,
           "positives_train": Y[tr].mean(0).tolist(), "positives_test": Y[te].mean(0).tolist(),
           "regions": {k: list(v) for k, v in REGIONS.items()}, "grids": {}}
    inputs = {f"{g[0]}x{g[1]}": pool_tokens(X, finest, g) for g in GRIDS}
    if args.checkpoint is not None:
        from openrealityview.worldmodel.checkpoint import load_policy

        with torch.no_grad():  # the latent the predictor and the cost heads read
            inputs["2x4 + trained projector (d=128)"] = load_policy(args.checkpoint).module.wm.projector(inputs["2x4"])
        out["checkpoint"] = str(args.checkpoint)
    for name, Z in inputs.items():
        res = {k: [] for k in REGIONS}
        for seed in range(args.seeds):
            torch.manual_seed(seed)
            m = Probe(Z.shape[1], Z.shape[2])
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.05)
            for _ in range(args.epochs):
                m.train()
                for idx in tr[torch.randperm(len(tr))].split(128):
                    loss = nn.functional.binary_cross_entropy_with_logits(m(Z[idx]), Y[idx], pos_weight=pw)
                    opt.zero_grad(); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                s = m(Z[te]).numpy()
            for j, k in enumerate(REGIONS):
                res[k].append(auroc_ap(s[:, j], Y[te, j].numpy()))
        out["grids"][name] = {k: {"auroc": [round(a, 4) for a, _ in v], "ap": [round(b, 4) for _, b in v]}
                                          for k, v in res.items()}
        print(name, {k: (round(float(np.mean([a for a, _ in v])), 3), round(float(np.mean([b for _, b in v])), 3))
                  for k, v in res.items()}, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
