#!/usr/bin/env python3
"""Step 1b of docs/P6_FLOW_PLAN.md: does optical flow or a longer history tell whether braking is enough to avoid the incident? CPU only.

    CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/p6_brake_probe.py data  --pack PACK_V4 --work DIR   # about 2 min
    CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/p6_brake_probe.py probe --work DIR --out runs/p6/flow/brake_probe.json
    CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/p6_brake_probe.py models --work DIR                 # the world models on braking alone

TRAINING-SIDE diagnostic: whether an incident followed is simulator truth. Inputs are camera images, the nav vector and the action only.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
import p6_flow_probe as flow1  # noqa: E402

DATA = {"p6v5": REPO / "runs/p6/data/p6v5", "p6v6": REPO / "runs/p6/data/p6v6"}
BRAKES = ("hard_brake", "gentle_brake", "brake_left", "brake_right")
KINDS = ("pre15", "pre10", "pre5")
OWN_BACK = (1, 3, 5, 8, 10, 12, 15, 18, 21, 25)  # own-course rows: steps before the incident
HISTORY, WITHIN, MAX_NAV, FOLDS, STEPS, BATCH = 5, 10, 0.05, 5, 384, 256
ARMS = ("N", "A", "B", "C", "H", "K")
MIN_GAIN, LEVEL = 0.03, 97.5


def auroc(y, s) -> float:
    """Ties count half."""
    from scipy.stats import rankdata

    y = np.asarray(y, bool)
    r, p = rankdata(s), y.sum()
    return float((r[y].sum() - p * (p + 1) / 2) / (p * (len(y) - p)))


def own_rows(n: int) -> list:
    """(index of the state, steps to the incident) in a recorded drive of n frames that ends with its incident; full history needed."""
    return [(n - b, b) for b in OWN_BACK if n - b >= HISTORY - 1]


def verdict(diff: dict) -> dict:
    """The rule of the plan. diff: {"B-A": [gain, low, high], ...}"""
    return {name: "PASS" if diff[f"{x}-A"][0] >= MIN_GAIN and diff[f"{x}-A"][1] > 0 and diff[f"{x}-{c}"][1] > 0 else "FAIL"
            for name, x, c in (("flow", "B", "C"), ("history", "H", "K"))}


def _flow(job):
    import cv2

    cv2.setNumThreads(1)
    frames, t = job
    dis, out = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM), []
    for cam in flow1.CAMS:
        a, b = (cv2.imread(str(Path(frames) / f"{k:06d}" / "rgb" / f"{cam}.jpg"), 0) for k in (t - 1, t))
        out.append(flow1.pool_flow(dis.calc(a, b, None)))
    return np.stack(out)


def run_data(args) -> int:
    t0 = time.time()
    where, z = json.loads((args.pack / "pack.json").read_text())["scenes"], np.load(args.pack / "steps.npz")
    nav, executed, ids = z["nav"], z["executed"], z["frame_ids"]
    feats = np.load(args.pack / "feats.npy", mmap_mode="r")
    branches = [(d, json.loads(f.read_text())["branch"]) for d, p in DATA.items() for f in sorted((p / "scenes").glob("*/episode_done.json"))]
    recorded = {b["source"]: b["scene_id"] for _, b in branches if b["action"] == "own_course"}
    row = {k: [] for k in ("state", "act", "y", "seed", "kind", "action", "data")}
    states, dropped = {}, 0  # (scene, frame) -> (index of the state, row of the pack)

    def add(scene, i, act, y, seed, kind, action, data):
        s = where[scene]
        key = (scene, int(ids[s["start"] + i]))
        states.setdefault(key, (len(states), s["start"] + i))
        for k, v in zip(row, (states[key][0], act, y, seed, kind, action, data)):
            row[k].append(v)

    done = set()
    for data, b in branches:
        if b["kind"] not in KINDS and b["action"] != "own_course":
            continue
        scene = recorded.get(b["source"], b["source"])
        s, w = where[scene], where[b["scene_id"]]
        if scene not in done:
            done.add(scene)
            for i, back in own_rows(s["stop"] - s["start"]):
                add(scene, i, (*executed[s["start"] + i], 0.0), back <= WITHIN, b["seed"], "own", f"back{back}", data)
        if b["action"] not in BRAKES:
            continue
        i, j = (int(np.flatnonzero(ids[x["start"]:x["stop"]] == b["t"])[0]) for x in (s, w))
        if i < HISTORY - 1 or np.abs(nav[s["start"] + i] - nav[w["start"] + j]).max() > MAX_NAV:
            dropped += 1
            continue
        add(scene, i, (*executed[w["start"] + j], 1.0), b["incident_2s"], b["seed"], b["kind"], b["action"], data)
    at = np.array([p for _, p in states.values()])
    args.work.mkdir(parents=True, exist_ok=True)
    tok = np.lib.format.open_memmap(args.work / "tokens.npy", "w+", np.float16, (len(at), HISTORY, 48, feats.shape[-1]))
    for n in np.argsort(at):
        tok[n] = np.asarray(feats[at[n] - HISTORY + 1:at[n] + 1]).reshape(HISTORY, 48, -1)
    tok.flush()
    print(f"{len(row['y'])} rows, {len(at)} states, {dropped} branches dropped, tokens in {time.time() - t0:.0f} s", flush=True)
    folder = {n: next(p / "scenes" / n / "frames" for p in (*DATA.values(), REPO / "runs/p6/data/p6v4") if (p / "scenes" / n).is_dir()) for n, _ in states}
    with mp.Pool(args.workers) as pool:
        fl = np.stack(list(pool.imap(_flow, [(str(folder[n]), t) for n, t in states], chunksize=16)))
    np.savez(args.work / "rest.npz", flow=fl, nav=np.stack([nav[at - k] for k in range(HISTORY)], 1), dropped=dropped, **{k: np.array(v) for k, v in row.items()})
    print(f"stored in {time.time() - t0:.0f} s", flush=True)
    return 0


def _fit(job):
    work, arm, fold, seed, threads = job
    import torch
    import torch.nn as nn

    torch.set_num_threads(threads)
    r, tok = np.load(work / "rest.npz"), torch.from_numpy(np.load(work / "tokens.npy", mmap_mode="c"))  # shared between the processes, never written
    state, own = r["state"], r["kind"] == "own"
    test = flow1.fold_of(r["seed"])[...] == fold
    tr, te = np.flatnonzero(~test), np.flatnonzero(test & ~own)
    sides = [np.unique(state[~test]), np.unique(state[test])]
    other = np.arange(len(tok))  # the controls take a part of the input from another state of the same side of the split
    for side in sides:
        other[side] = np.random.default_rng(seed).permutation(side)
    use_tok, use_flow, d = arm != "N", arm in "BC", 64
    frames = {"A": 2, "B": 2, "C": 2, "H": HISTORY, "K": HISTORY}.get(arm, 0)

    def norm(x):
        m, s = x[sides[0]].mean(0), x[sides[0]].std(0) + 1e-6
        return torch.from_numpy(((x - m) / s).clip(-5, 5)).float()

    f = r["flow"].reshape(len(tok), 48, -1)
    m, s = f[sides[0]].mean((0, 1)), f[sides[0]].std((0, 1)) + 1e-6
    F = torch.from_numpy(((f - m) / s).clip(-5, 5)).float()[other if arm == "C" else slice(None)]
    N, A = norm(r["nav"].reshape(len(tok), -1)), torch.from_numpy(r["act"]).float()
    Y, S, O = torch.from_numpy(r["y"]).float(), torch.from_numpy(state), torch.from_numpy(other)
    weight = torch.from_numpy(np.where(own, 0.5 / own[tr].sum(), 0.5 / (~own[tr]).sum()) * len(tr)).float()

    class Probe(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok = nn.Sequential(nn.LayerNorm(384 * frames), nn.Linear(384 * frames, d)) if use_tok else None
            self.flow = nn.Linear(F.shape[-1], d) if use_flow else None
            self.pos = nn.Parameter(torch.randn(48, d) * 0.02)
            self.mix = nn.Sequential(nn.GELU(), nn.Linear(d, d), nn.GELU())
            self.att = nn.Linear(d, 4)
            self.head = nn.Sequential(nn.Linear((4 * d if use_tok else 0) + N.shape[1] + A.shape[1], 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 1))

        def forward(self, i):
            q, parts = S[i], [N[S[i]], A[i]]
            if use_tok:
                t = tok[:, HISTORY - frames:][q]
                if arm == "K":
                    t[:, :HISTORY - 2] = tok[:, :HISTORY - 2][O[q]]
                x = self.pos + self.tok(t.float().permute(0, 2, 1, 3).flatten(2))
                x = self.mix(x + self.flow(F[q]) if use_flow else x)
                parts.insert(0, torch.einsum("bsk,bsd->bkd", self.att(x).softmax(1), x).flatten(1))
            return self.head(torch.cat(parts, 1))[:, 0]

    torch.manual_seed(seed)
    net = Probe()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
    sched, T, step = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=STEPS), torch.from_numpy(tr), 0
    while step < STEPS:
        for b in T[torch.randperm(len(T))][:len(tr) // BATCH * BATCH].split(BATCH)[:STEPS - step]:
            loss = (nn.functional.binary_cross_entropy_with_logits(net(b), Y[b], reduction="none") * weight[b]).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            step += 1
    net.eval()
    with torch.no_grad():
        return arm, fold, seed, te, torch.cat([net(b) for b in torch.from_numpy(te).split(512)]).numpy()


def score(y, scores: dict, seeds, boot: int = 1000) -> dict:
    """AUROC of every arm and the differences of the rule, with intervals over maps."""
    maps = [np.flatnonzero(seeds == k) for k in np.unique(seeds)]
    rng = np.random.default_rng(0)
    draws = [np.concatenate([maps[k] for k in rng.integers(0, len(maps), len(maps))]) for _ in range(boot)]
    value, bs = {a: auroc(y, s) for a, s in scores.items()}, {a: np.array([auroc(y[b], s[b]) for b in draws]) for a, s in scores.items()}
    q = [50 - LEVEL / 2, 50 + LEVEL / 2]
    diff = {f"{p}-{c}": [round(float(v), 4) for v in (value[p] - value[c], *np.percentile(bs[p] - bs[c], q))]
            for p, c in (("A", "N"), ("B", "A"), ("B", "C"), ("H", "A"), ("H", "K")) if p in scores and c in scores}
    return {"branches": len(y), "incidents": int(np.sum(y)), "maps": len(maps), "auroc": {a: round(v, 4) for a, v in value.items()},
            "interval": {a: [round(float(v), 3) for v in np.percentile(x, q)] for a, x in bs.items()}, "difference": diff}


def run_probe(args) -> int:
    r, t0 = np.load(args.work / "rest.npz"), time.time()
    total, count = {a: np.zeros(len(r["y"])) for a in args.arms}, np.zeros(len(r["y"]))
    jobs = [(args.work, a, f, s, args.threads) for s in range(args.seeds) for f in range(args.folds) for a in args.arms]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for n, (a, f, s, te, out) in enumerate(pool.imap_unordered(_fit, jobs), 1):
            total[a][te] += out / args.seeds
            count[te] += 1
            if n % 10 == 0 or n == len(jobs):
                print(f"{time.time() - t0:5.0f} s  {n}/{len(jobs)} fits", flush=True)
    if args.folds < FOLDS or set(args.arms) != set(ARMS):
        print("timing check only, nothing scored")
        return 0
    use = count > 0
    subsets = {"all": use, "1s_before": use & (r["kind"] == "pre5"), "p6v6": use & (r["data"] == "p6v6"), "p6v5": use & (r["data"] == "p6v5"),
               "p6v6_hard_and_gentle_1s_2s": use & (r["data"] == "p6v6") & np.isin(r["action"], BRAKES[:2]) & np.isin(r["kind"], KINDS[1:])}
    out = {"rows": len(r["y"]), "dropped": int(r["dropped"]), "seeds": args.seeds, "steps": STEPS, "interval_level": LEVEL,
           "results": {k: score(r["y"][m], {a: v[m] for a, v in total.items()}, r["seed"][m]) for k, m in subsets.items()}}
    out["verdict"] = verdict(out["results"]["all"]["difference"])
    print(json.dumps(out, indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    np.savez(args.work / "scores.npz", **total)
    return 0


def run_models(args) -> int:
    """The trained world models on hard and gentle braking alone, 2 s and 1 s before, on planner drives they did not train on (and v4 on those it did)."""
    import p6_v4_fit_check as fit
    import p6_v4_gate as gate4
    import p6_v4_step0 as step0
    import torch

    from openrealityview.worldmodel.checkpoint import load_policy

    torch.set_num_threads(6)
    r = np.load(args.work / "rest.npz")
    recorded = {(int(s), k, a) for s, k, a, d in zip(r["seed"], r["kind"], r["action"], r["data"]) if d == "p6v6"}
    name, out = {"brake": "hard_brake", "mild": "gentle_brake"}, {}
    for model, checkpoint in fit.MODELS.items():
        pl = load_policy(checkpoint)._planner
        for part, folders in fit.PARTS.items():
            rows = []
            for step0.OUT in folders:
                new = gate4.planner_states(step0.OUT)
                step0.predict(pl, new)
                rows += new
            sets = {part: rows}
            if part == "training_drives":  # the same branches as the subset p6v6_hard_and_gentle_1s_2s of the probe
                sets["same_branches_as_probe"] = [x for x in rows if (x["seed"], x["kind"], name[x["action"]]) in recorded]
            for k, x in sets.items():
                y = np.array([b["result"] != "none" for b in x])
                m = score(y, {model: np.array([b["p"]["p"][0] for b in x])}, np.array([b["seed"] for b in x]))
                out[f"{model}/{k}"] = {"branches": m["branches"], "incidents": m["incidents"], "auroc": m["auroc"][model], "interval": m["interval"][model]}
                print(f"{model} {k}", json.dumps(out[f"{model}/{k}"]), flush=True)
    args.out.with_name("brake_models.json").write_text(json.dumps(out, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("data", "probe", "models"))
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--pack", type=Path)
    ap.add_argument("--out", type=Path, default=REPO / "runs/p6/flow/brake_probe.json")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--folds", type=int, default=FOLDS, help="fewer folds = timing check only, nothing is scored")
    ap.add_argument("--arms", default="".join(ARMS))
    args = ap.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    return {"data": run_data, "probe": run_probe, "models": run_models}[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
