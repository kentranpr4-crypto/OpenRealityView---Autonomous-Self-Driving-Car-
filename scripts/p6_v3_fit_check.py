#!/usr/bin/env python3
"""After gate 1 of docs/P6_V3_PLAN.md: the measures (b)-(d) on the TRAINING branches of p6v5. Diagnosis only, never a gate.

High here and low on the validation states means that the model fits the lesson but does not carry it to new maps; low here too would mean
that it cannot fit it. CPU, about 1 minute.

    CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/p6_v3_fit_check.py --checkpoint RUN/checkpoints/best.pt --pack PACK_V3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
import p6_v3_branches as branches  # noqa: E402
import p6_v3_gate as gate  # noqa: E402


def training_table(pack: Path, data: Path) -> list:
    where, out = json.loads((pack / "pack.json").read_text())["scenes"], []
    for f in sorted((data / "scenes").glob("p6_*/episode_done.json")):
        b = json.loads(f.read_text())["branch"]
        if b["kind"] in ("pre10", "pre5") and b["action"] in gate.ACTIONS and where[b["scene_id"]]["split"] == "train":
            name, throttle = gate.ACTIONS[b["action"]]
            out.append({"run": "p6v5", "seed": b["seed"], "kind": b["kind"], "action": name, "source": b["source"], "t": b["t"], "throttle": throttle,
                        "result": b["reason"] if b["incident_2s"] else "none", "start": where[b["scene_id"]]["start"]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=branches.OUT)
    args = ap.parse_args()
    import torch

    from openrealityview.worldmodel.checkpoint import load_policy

    torch.set_num_threads(6)
    rows = training_table(args.pack, args.data)
    gate.predict_branches(load_policy(args.checkpoint)._planner, rows, args.pack, "p")
    print(json.dumps({"checkpoint": str(args.checkpoint), "training_branches": len(rows), **gate.measures(rows, "p")}))


if __name__ == "__main__":
    main()
