#!/usr/bin/env python3
"""Gate 1 of docs/P6_V4_PLAN.md: does the model order its choices in states a planner drives into, on maps it has never seen? Offline, CPU.

(a) v2's gate 1       the three criteria of scripts/p6_v2_gate.py, on the same data as for v2 (--v2-pack)
(b) order             AUROC over own course, hard and gentle braking, 2 s and 1 s before an incident, >= 0.80
(c) braking is safer  2 s before, where hard braking really is safe: own course scored riskier than hard braking, >= 80% of states
(d) sees the danger   1 s before: own course gets at least 0.3, >= 70% of states
(e) nothing forgotten the AUROC of (b) on the validation branches of p6v5, >= 0.75

(b) to (d) use only the incident drives of wm_v3_s0 on maps 6100-6199 (scripts/p6_v4_collect.py), at least 30 that replay exactly. Also reported: a
bootstrap interval over maps, v2's 19 incident drives, and the same measures for wm_v3_s0 (its own failures, so being better than it is no success by itself).
Simulator truth is used for scoring only. Exit codes: 0 pass, 5 fail, 2 usage, 3 too few drives.

    CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/p6_v4_gate.py --checkpoint RUN/checkpoints/best.pt --pack PACK_V4 --v2-pack PACK_V2 --out RUN/gate1.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
import p6_v2_diagnose as v2  # noqa: E402
import p6_v3_branches as branches  # noqa: E402
import p6_v3_gate as gate  # noqa: E402
import p6_v4_step0 as step0  # noqa: E402

STATES = REPO / "runs/p6/v4/collect/gate1"
MIN_DRIVES, MIN_VALIDATION = 30, 0.75


def planner_states(folder: Path) -> list:
    """The rows of all incident drives in ``folder`` that replay exactly."""
    files = [json.loads(f.read_text()) for f in sorted((folder / "branch").glob("*.json"))]
    return [r for f in files if f["same"] for r in f["rows"]]


def verdict(a: bool, planner: dict, validation: dict) -> dict:
    e = validation["auroc"]
    return {"a_v2_gate_1": {"pass": a}, **gate.verdict(planner), "e_p6v5_validation_auroc": {"value": e, "min": MIN_VALIDATION, "pass": e >= MIN_VALIDATION}}


def score(checkpoint: Path, pack: Path, states: Path) -> tuple:
    """(measures by part, rows of the planner states) for one model."""
    from openrealityview.worldmodel.checkpoint import load_policy

    pl = load_policy(checkpoint)._planner
    rows, val = planner_states(states), gate.branch_table(pack, branches.OUT)
    old = [b for b in v2.branch_rows()[1] if b["kind"] in ("pre10", "pre5") and b["action"] != "brake_steer"]
    step0.OUT = states  # where step0.predict finds the recorded inputs
    step0.predict(pl, rows)
    gate.predict_branches(pl, val, pack, "p")
    v2.predict_drives(pl, old, "p")
    parts = {"planner_states": rows, "p6v5_validation_branches": val, "v2_incident_drives": old}
    return {k: dict(gate.measures(v, "p"), interval=step0.interval(v)) for k, v in parts.items()}, rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--pack", type=Path, required=True, help="pack that holds the p6v5 validation branches")
    ap.add_argument("--v2-pack", type=Path, required=True, help="pack_v2: rule (a) on the data v2 was judged on")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    drives = len({r["seed"] for r in planner_states(STATES)})
    if drives < MIN_DRIVES:
        print(f"V4 GATE 1: NOT SCORED, {drives} exact incident drives, {MIN_DRIVES} needed")
        return 3

    import p6_v2_gate
    import torch

    a_file = args.out.with_name(args.out.stem + "_v2rules.json")
    a = p6_v2_gate.main(["--checkpoint", str(args.checkpoint), "--cache", str(args.v2_pack), "--data", str(args.v2_pack), "--out", str(a_file)]) == 0
    torch.set_num_threads(6)
    parts, rows = score(args.checkpoint, args.pack, STATES)
    before, _ = score(step0.DRIVER, args.pack, STATES)
    crit = verdict(a, parts["planner_states"], parts["p6v5_validation_branches"])
    ok = all(c["pass"] for c in crit.values())
    args.out.write_text(json.dumps({"checkpoint": str(args.checkpoint), "drives": drives, "criteria": crit, "parts": parts, "wm_v3_s0": before, "pass": ok,
                                    "rows": rows}, indent=1))
    for name, p in (("this model", parts), ("wm_v3_s0", before)):
        for k, m in p.items():
            print(f"{name:10s} {k:25s} AUROC {m['auroc']:.3f} {m['interval']} ({m['incidents']} incidents, {m['safe']} safe) | own course riskier "
                  f"{m['own_riskier']}/{m['states']} | danger seen {m['seen']}/{m['seen_states']}")
    for k, c in crit.items():
        print("PASS" if c["pass"] else "FAIL", k, f"{c['value']:.3f} (min {c['min']})" if "value" in c else "")
    print(f"V4 GATE 1: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 5


if __name__ == "__main__":
    raise SystemExit(main())
