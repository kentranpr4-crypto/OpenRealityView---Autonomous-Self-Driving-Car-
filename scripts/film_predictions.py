#!/usr/bin/env python3
"""What world model v4 predicts at every step of a filmed drive, for a fan of held actions. CPU. Presentation only.

    CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/film_predictions.py 6122:120:151 6126:20:76

For each step t of runs/p6/v4/collect/gate1/record_<seed>.npz: the highest predicted incident probability within 2 s for the plan the driver (v3) chose, for the car's real
next actions ("own course"), for hard and gentle braking, and for the chosen plan with its steering shifted.
Output: runs/film/pred_<seed>_<first>.json
"""

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
import p6_v2_diagnose as v2  # noqa: E402


SHIFTS = (-0.09, -0.06, -0.03, 0.0, 0.03, 0.06, 0.09)


def main() -> None:
    import torch

    from openrealityview.worldmodel.checkpoint import load_policy

    torch.set_num_threads(3)
    pl = load_policy(REPO / "runs/p6/v4/runs/wm_v4_s0/checkpoints/best.pt")._planner
    wm = pl.world_model
    for seed, first, last in (map(int, a.split(":")) for a in sys.argv[1:]):
        r = np.load(REPO / f"runs/p6/v4/collect/gate1/record_{seed}.npz")
        with torch.no_grad():
            z = wm.latent(torch.from_numpy(r["tokens"].astype(np.float32)))
        act, plan, nav, rows = r["action"], r["plan"], r["nav"], []
        for t in range(first, min(last, len(act))):
            s = float(np.clip(act[t, 0], -1, 1))
            plans = [plan[t], v2.logged(act, t), np.tile(np.float32([s, -1.0]), (10, 1)), np.tile(np.float32([s, -0.3]), (10, 1))]
            for d in SHIFTS:
                p = plan[t].copy()
                p[:, 0] = np.clip(p[:, 0] + d, -1, 1)
                plans.append(p)
            p = v2.predict(pl, z[t - wm.history + 1:t + 1].unsqueeze(0), nav[t], plans)["p"]
            speed = float(nav[t][-1])
            rows.append({"t": t, "speed_nav": speed, "p": [round(x, 3) for x in p]})
        (REPO / f"runs/film/pred_{seed}_{first}.json").write_text(json.dumps({"seed": seed, "order": ["plan", "own", "hard_brake", "gentle_brake"] + [f"shift{d:+.2f}" for d in SHIFTS],
                                                                       "shifts": SHIFTS, "plan": np.round(plan, 3).tolist(), "action": np.round(act, 3).tolist(), "rows": rows}))
        print(seed, len(rows)); [print(x["t"], x["p"]) for x in rows[::5]]


if __name__ == "__main__":
    main()
