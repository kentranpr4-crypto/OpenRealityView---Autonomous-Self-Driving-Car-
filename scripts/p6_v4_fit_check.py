#!/usr/bin/env python3
"""After gate 1 of docs/P6_V4_PLAN.md: the measures (b)-(d) on the planner's TRAINING incident drives, next to the unseen ones. Diagnosis only, never a gate.

High on the training drives and low on the unseen ones means that the model fits the lesson but does not carry it to new maps; low on both would mean
that it cannot fit it. The same rows are also split by time before the incident and by action. CPU, about 1 minute.

    CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/p6_v4_fit_check.py [--out FILE]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
import p6_v2_diagnose as v2  # noqa: E402
import p6_v3_gate as gate  # noqa: E402
import p6_v4_gate as gate4  # noqa: E402
import p6_v4_step0 as step0  # noqa: E402

V4 = REPO / "runs/p6/v4"
MODELS = {"wm_v4_s0": V4 / "runs/wm_v4_s0/checkpoints/best.pt", "wm_v3_s0": step0.DRIVER}
PARTS = {"training_drives": [V4 / "step0", V4 / "collect/train"], "gate1_drives": [V4 / "collect/gate1"]}


def split(rows: list) -> dict:
    """The AUROC by time and action, and how often each kind of mistake is made (an incident is predicted from v2.SEEN on)."""
    out = {}
    for name, keep in (("2s", lambda r: r["kind"] == "pre10"), ("1s", lambda r: r["kind"] == "pre5"),
                       ("hard_brake", lambda r: r["action"] == "brake"), ("gentle_brake", lambda r: r["action"] == "mild")):
        out[f"auroc_{name}"] = v2.ranking([r for r in rows if keep(r)], "p")["auroc"]
    for kind in ("pre10", "pre5"):
        for action in ("brake", "mild"):
            p = np.array([[r["p"]["p"][0], r["result"] != "none"] for r in rows if (r["kind"], r["action"]) == (kind, action)])
            safe, bad = p[p[:, 1] == 0, 0], p[p[:, 1] == 1, 0]
            out[f"{kind}_{action}"] = {"safe": len(safe), "safe_called_incident": int((safe >= v2.SEEN).sum()),
                                       "incident": len(bad), "incident_missed": int((bad < v2.SEEN).sum())}
        own = np.array([r["p"]["p"][2] for r in rows if (r["kind"], r["action"]) == (kind, "brake")])
        out[f"{kind}_own_course"] = {"incident": len(own), "incident_missed": int((own < v2.SEEN).sum())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=V4 / "runs/wm_v4_s0/fit_check.json")
    args = ap.parse_args()
    import torch

    from openrealityview.worldmodel.checkpoint import load_policy

    torch.set_num_threads(6)
    out = {}
    for model, checkpoint in MODELS.items():
        pl = load_policy(checkpoint)._planner
        for part, folders in PARTS.items():
            rows = []
            for step0.OUT in folders:  # where step0.predict finds the recorded inputs
                new = gate4.planner_states(step0.OUT)
                step0.predict(pl, new)
                rows += new
            out[f"{model}/{part}"] = m = {"drives": len({r["seed"] for r in rows}), **gate.measures(rows, "p"), "interval": step0.interval(rows), **split(rows)}
            print(model, part, json.dumps(m))
    args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
