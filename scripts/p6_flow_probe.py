#!/usr/bin/env python3
"""Step 1 of docs/P6_FLOW_PLAN.md: does optical flow tell more about a coming collision than two frames of DINOv2 tokens? CPU only.

    CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/p6_flow_probe.py flow  --data runs/p6/data/p6v4 --pack PACK --work DIR
    CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/p6_flow_probe.py probe --work DIR --out runs/p6/flow/probe.json

`flow` samples frames (every 5th, plus every frame with a vehicle collision within 10 steps), computes DIS flow for the six
cameras and stores it with the cached tokens. `probe` trains the arms in 5-fold cross-validation by scene and applies the rule
of the plan. TRAINING-SIDE diagnostic: the collision labels are oracle targets. Flow itself uses camera images only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

CAMS = ("front", "front_left", "front_right", "rear", "rear_left", "rear_right")  # the order of the feature cache
GRID, EVERY, HORIZONS = (2, 4), 5, (10, 5)  # token grid, frame stride, label horizons in steps (0.2 s)
ARMS = ("A_tokens", "B_tokens_flow", "C_tokens_shuffled_flow", "D_flow")
FOLDS = 5


def pool_flow(fl: np.ndarray, grid=GRID) -> np.ndarray:
    """(H, W, 2) flow in pixels -> (rows * cols, 5): mean u, mean v, mean magnitude, spread, expansion (divergence x 100)."""
    u, v = fl[..., 0], fl[..., 1]
    div = (np.gradient(u, axis=1) + np.gradient(v, axis=0)) * 100
    out = []
    for r in np.array_split(np.arange(fl.shape[0]), grid[0]):
        for c in np.array_split(np.arange(fl.shape[1]), grid[1]):
            s = np.s_[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
            out.append((u[s].mean(), v[s].mean(), np.hypot(u[s], v[s]).mean(), np.hypot(u[s].std(), v[s].std()), div[s].mean()))
    return np.array(out, np.float32)


def sample_frames(crash: np.ndarray, horizon: int = max(HORIZONS), every: int = EVERY):
    """Frames t >= 1 of one episode, their weight, and steps to the collision (large if none). Weight 1 / sampling rate."""
    hit = np.flatnonzero(crash)
    first = int(hit[0]) if len(hit) else 10 ** 6
    t = np.arange(1, min(len(crash), first))  # only frames before the collision
    gap = first - t
    near = gap <= horizon
    keep = near | (t % every == 0)
    return t[keep], np.where(near, 1.0, float(every))[keep], np.minimum(gap, 10 ** 6)[keep]


def weighted_ap(score, y, w) -> float:
    o = np.argsort(-score, kind="stable")
    y, w = y[o].astype(float), w[o]
    tp = np.cumsum(y * w)
    return float(np.sum(tp / np.cumsum(w) * y * w) / max(tp[-1], 1e-12))


def _scene_flow(job):
    import cv2

    cv2.setNumThreads(1)
    sd, ts = job
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    out = np.empty((len(ts), len(CAMS), GRID[0] * GRID[1], 5), np.float32)
    for i, t in enumerate(ts):
        for c, cam in enumerate(CAMS):
            a, b = (cv2.imread(str(sd / "frames" / f"{k:06d}" / "rgb" / f"{cam}.jpg"), 0) for k in (t - 1, t))
            out[i, c] = pool_flow(dis.calc(a, b, None))
    return out


def run_flow(args) -> int:
    pack = json.loads((args.pack / "pack.json").read_text())
    z = np.load(args.pack / "steps.npz")
    crash, nav = z["crash"], z["nav"]
    feats = np.load(args.pack / "feats.npy", mmap_mode="r")
    jobs, rows, w, gap, scene = [], [], [], [], []
    names = sorted(p.name for p in (args.data / "scenes").iterdir() if p.is_dir())
    for n, name in enumerate(names):
        s = pack["scenes"][name]
        t, wt, g = sample_frames(crash[s["start"]:s["stop"]].astype(bool))
        assert np.array_equal(z["frame_ids"][s["start"]:s["stop"]], np.arange(s["stop"] - s["start"])), name
        jobs.append((args.data / "scenes" / name, t))
        rows.append(s["start"] + t); w.append(wt); gap.append(g); scene.append(np.full(len(t), n))
    rows = np.concatenate(rows)
    t0 = time.time()
    with mp.Pool(args.workers) as pool:
        flow = np.concatenate(list(pool.imap(_scene_flow, jobs, chunksize=4)))
    print(f"{len(rows)} frames of {len(names)} scenes, flow in {time.time() - t0:.0f} s", flush=True)
    args.work.mkdir(parents=True, exist_ok=True)
    tok = np.lib.format.open_memmap(args.work / "tokens.npy", "w+", np.float16, (len(rows), 2, 48, feats.shape[-1]))
    for i in range(0, len(rows), 512):
        r = rows[i:i + 512]
        for k, d in enumerate((1, 0)):
            tok[i:i + 512, k] = np.asarray(feats[r - d]).reshape(len(r), 48, -1)
    tok.flush()
    np.savez(args.work / "rest.npz", flow=flow, nav=np.concatenate([nav[rows - 1], nav[rows]], 1), w=np.concatenate(w),
             gap=np.concatenate(gap), scene=np.concatenate(scene), names=np.array(names))
    print(f"stored in {time.time() - t0:.0f} s", flush=True)
    return 0


def fold_of(names) -> np.ndarray:
    return np.array([int(hashlib.sha256(str(n).encode()).hexdigest(), 16) % FOLDS for n in names])


def _fit(job):
    work, arm, fold, seed, epochs, threads = job
    import torch
    import torch.nn as nn

    torch.set_num_threads(threads)
    r = np.load(work / "rest.npz")
    tok = np.load(work / "tokens.npy", mmap_mode="r")
    test = fold_of(r["names"])[r["scene"]] == fold
    tr, te = np.flatnonzero(~test), np.flatnonzero(test)
    n = len(test)
    flow = r["flow"].reshape(n, 48, -1)
    if arm.startswith("C"):  # flow of another frame of the same side of the split
        rng, flow = np.random.default_rng(seed), flow.copy()
        for side in (tr, te):
            flow[side] = flow[rng.permutation(side)]
    m, s = flow[tr].mean((0, 1)), flow[tr].std((0, 1)) + 1e-6
    F = torch.from_numpy(((flow - m) / s).clip(-5, 5)).float()
    nm, ns = r["nav"][tr].mean(0), r["nav"][tr].std(0) + 1e-6
    N = torch.from_numpy(((r["nav"] - nm) / ns).clip(-5, 5)).float()
    Y = torch.from_numpy(np.stack([r["gap"] <= h for h in HORIZONS], 1)).float()
    W = torch.from_numpy(r["w"]).float()
    use_tok, use_flow, d = arm[0] != "D", arm[0] != "A", 64

    class Probe(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, d)) if use_tok else None
            self.flow = nn.Linear(F.shape[-1], d) if use_flow else None
            self.pos = nn.Parameter(torch.randn(48, d) * 0.02)
            self.mix = nn.Sequential(nn.GELU(), nn.Linear(d, d), nn.GELU())
            self.att = nn.Linear(d, 4)
            self.head = nn.Sequential(nn.Linear(4 * d + N.shape[1], 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, len(HORIZONS)))

        def forward(self, i):
            x = self.pos
            if use_tok:
                t = torch.from_numpy(np.asarray(tok[i.numpy()], np.float32))
                x = x + self.tok(t.permute(0, 2, 1, 3).flatten(2))
            if use_flow:
                x = x + self.flow(F[i])
            x = self.mix(x)
            p = torch.einsum("bsk,bsd->bkd", self.att(x).softmax(1), x).flatten(1)
            return self.head(torch.cat([p, N[i]], 1))

    torch.manual_seed(seed)
    net = Probe()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
    T = torch.from_numpy(tr)
    steps = epochs * (len(tr) // 256)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for _ in range(epochs):
        for b in T[torch.randperm(len(T))][:len(tr) // 256 * 256].split(256):
            b = b.sort().values
            loss = (nn.functional.binary_cross_entropy_with_logits(net(b), Y[b], reduction="none").mean(1)).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    with torch.no_grad():
        s = torch.cat([net(b) for b in torch.from_numpy(te).split(512)]).numpy()
    return arm, fold, seed, te, s


def run_probe(args) -> int:
    r = np.load(args.work / "rest.npz")
    n, w, scene, t0 = len(r["w"]), r["w"], r["scene"], time.time()
    arms = [a for a in ARMS if a[0] in args.arms]
    jobs = [(args.work, a, f, s, args.epochs, args.threads) for s in range(args.seeds) for f in range(args.folds) for a in arms]
    score = {a: np.zeros((n, len(HORIZONS))) for a in arms}
    seen = np.zeros(n, bool)
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for a, f, s, te, out in pool.imap_unordered(_fit, jobs):
            score[a][te] += out / args.seeds
            seen[te] = True
            print(f"{time.time() - t0:5.0f} s  {a} fold {f} seed {s}", flush=True)
    idx = [np.flatnonzero(seen & (scene == k)) for k in range(len(r["names"]))]
    idx = [i for i in idx if len(i)]
    rng, res = np.random.default_rng(0), {}
    boots = [np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))]) for _ in range(args.boot)]
    for j, h in enumerate(HORIZONS):
        y = r["gap"] <= h
        ap = {a: weighted_ap(score[a][seen, j], y[seen], w[seen]) for a in arms}
        bs = {a: np.array([weighted_ap(score[a][b, j], y[b], w[b]) for b in boots]) for a in arms}
        diff = {}
        for p, q in (("B", "A"), ("B", "C"), ("D", "A")):
            P, Q = (next((a for a in arms if a[0] == x), None) for x in (p, q))
            if P and Q:
                diff[f"{p}-{q}"] = [round(float(v), 4) for v in (ap[P] - ap[Q], *np.percentile(bs[P] - bs[Q], [2.5, 97.5]))]
        res[f"{h * 0.2:g}s"] = {"positives": int(y[seen].sum()), "prevalence": round(float((y * w)[seen].sum() / w[seen].sum()), 4),
                                "ap": {a: round(v, 4) for a, v in ap.items()}, "ap_diff_mean_ci95": diff}
    main = res[f"{HORIZONS[0] * 0.2:g}s"]["ap_diff_mean_ci95"]
    complete = args.folds == FOLDS and {"B-A", "B-C"} <= set(main)
    ok = complete and main["B-A"][0] >= 0.03 and main["B-A"][1] > 0 and main["B-C"][1] > 0
    out = {"frames": int(seen.sum()), "scenes": len(idx), "crash_scenes": int(sum((r["gap"][i] <= 10).any() for i in idx)),
           "seeds": args.seeds, "epochs": args.epochs, "results": res, "pass": bool(ok) if complete else None}
    print(json.dumps(out, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("flow", "probe"))
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--pack", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--folds", type=int, default=FOLDS, help="fewer folds = timing check only, no verdict")
    ap.add_argument("--arms", default="ABCD")
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    return run_flow(args) if args.stage == "flow" else run_probe(args)


if __name__ == "__main__":
    raise SystemExit(main())
