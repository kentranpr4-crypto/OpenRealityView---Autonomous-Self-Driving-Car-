#!/usr/bin/env python3
"""Gate 1 of docs/P6_V2_PLAN.md: is a trained world model fit for planning? Validation data only (CPU).

(a) throttle     predicted progress of a constant straight 10-step plan is higher at throttle +0.5 than at -0.5
(b) collision    AUROC of P(collision) on imagined states of logged windows, against the absorbing labels, >= 0.80
(c) pre-crash    from the state 3 steps before a real collision, under the logged actions, the median over scenes of the
                 highest P(collision) in those 3 steps is >= 0.30

Imagined states come from the planner's own path (WorldModel.rollout with the current nav held). Reads targets/ through
the training dataset; the held-out split cannot be selected. Exit codes: 0 all pass, 5 a criterion fails, 2 usage.

    CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/p6_v2_gate.py --checkpoint RUN/checkpoints/best.pt \\
        --cache CACHE --data DATA --out RUN/gate1.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
MIN_AUROC, MIN_PRECRASH, LEAD = 0.80, 0.30, 3


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-windows", type=int, default=1500, help="cap per class (incident / other), evenly spaced")
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args(argv)

    import torch
    from p6_offline_eval import auroc, load_offline_checkpoint

    from openrealityview.worldmodel.data import P6WindowDataset

    torch.set_num_threads(args.threads)
    ck = load_offline_checkpoint(args.checkpoint)
    system, cfg = ck["module"].eval(), ck["cfg"]
    h, horizon = system.h, int(cfg["planner"]["horizon"])
    ds = P6WindowDataset(args.cache, args.data, "val", history=h, horizon=horizon, k_grid=tuple(cfg["encoder"]["grid"]),
                         expected_enc_dim=int(cfg["encoder"]["enc_dim"]), cost_label_horizon_k=1, terminal_absorbing=True)

    def imagine(idx, throttle=None):
        """P(collision), progress (n, horizon) and labels of windows ``idx``; ``throttle``: constant straight plan."""
        out = {"p": [], "prog": [], "y": []}
        for part in np.array_split(np.asarray(idx), max(1, len(idx) // 64)):
            items = [ds[int(i)] for i in part]
            b = {k: torch.stack([it[k] for it in items]) for k in ("feats", "nav", "actions", "collision")}
            a = b["actions"][:, h - 1:]
            if throttle is not None:
                a = torch.zeros_like(a)
                a[..., 1] = throttle
            nav = b["nav"][:, h - 1]
            with torch.no_grad():
                z = system.wm.rollout(system.wm.latent(b["feats"][:, :h]), a, nav)
                o = system.heads(z.flatten(0, 1), nav.repeat_interleave(horizon, dim=0))
            out["p"].append(torch.sigmoid(o["collision_logit"]).reshape(len(part), horizon))
            out["prog"].append(o["progress"].reshape(len(part), horizon))
            out["y"].append(b["collision"][:, h:])
        return {k: torch.cat(v).numpy() for k, v in out.items()}

    def spread(idx, cap):
        return idx if len(idx) <= cap else idx[np.linspace(0, len(idx) - 1, cap).round().astype(int)]

    states = spread(np.arange(len(ds)), 200)
    prog = {t: float(imagine(states, t)["prog"].mean()) for t in (-0.5, 0.5)}
    incident = ds.incident_windows()
    logged = imagine(np.concatenate([spread(np.flatnonzero(m), args.max_windows) for m in (incident, ~incident)]))
    n_pos = int(logged["y"].sum())
    roc = float(auroc(logged["y"].reshape(-1), logged["p"].reshape(-1))) if 0 < n_pos < logged["y"].size else None
    # the window whose current frame (position h-1) is LEAD steps before the state the collision produced (row N)
    lead_idx = []
    for i, (si, s) in enumerate(ds._index):
        sc = ds._scenes[si]
        if sc.crash[-1] and s + h - 1 == sc.frame_ids.shape[0] - LEAD:
            lead_idx.append(i)
    pre = imagine(lead_idx)["p"][:, :LEAD].max(axis=1) if lead_idx else np.array([])
    med = float(np.median(pre)) if len(pre) else None
    crit = {
        "a_throttle_sign": {"progress": {str(k): v for k, v in prog.items()}, "states": len(states),
                            "pass": prog[0.5] > prog[-0.5]},
        "b_collision_auroc": {"auroc": roc, "positives": n_pos, "min": MIN_AUROC,
                              "pass": roc is not None and roc >= MIN_AUROC},
        "c_pre_crash_probability": {"median": med, "scenes": len(pre), "min": MIN_PRECRASH, "values": pre.tolist(),
                                    "pass": med is not None and med >= MIN_PRECRASH},
    }
    ok = all(bool(c["pass"]) for c in crit.values())
    res = {"checkpoint": str(args.checkpoint), "step": ck["meta"].get("step"), "val_scenes": len(ds.scene_ids),
           "windows": len(ds), "criteria": crit, "pass": ok}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for k, c in crit.items():
        print(f"{'PASS' if c['pass'] else 'FAIL'}  {k}  " + json.dumps({a: b for a, b in c.items() if a not in ("values", "pass")}))
    print(f"GATE 1: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 5


if __name__ == "__main__":
    raise SystemExit(main())
