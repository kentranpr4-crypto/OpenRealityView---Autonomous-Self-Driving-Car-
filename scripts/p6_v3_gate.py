#!/usr/bin/env python3
"""Gate 1 of docs/P6_V3_PLAN.md: does the model know what braking does? Offline, CPU, validation data only.

(a) v2's gate 1       the three criteria of scripts/p6_v2_gate.py, on the same data as for v2 (--v2-pack)
(b) order             AUROC of the predicted incident probability over own course, hard and gentle braking, 2 s and 1 s before
                      an incident, >= 0.80
(c) braking is safer  2 s before, where hard braking really is safe: own course scored riskier than hard braking, >= 80% of states
(d) sees the danger   1 s before: own course gets at least 0.3, >= 70% of states

States: the validation branches of p6v5 (``--pack``) pooled with the 19 drives in which v2 had an incident (scripts/p6_v2_diagnose.py).
The pooled numbers decide; both parts are also reported. "Own course" is what the car really did, which ended in the incident.
What happened after each choice is simulator truth, used for scoring only. Exit codes: 0 pass, 5 fail, 2 usage.

    CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/p6_v3_gate.py --checkpoint RUN/checkpoints/best.pt --pack PACK_V3 --v2-pack PACK_V2 --out RUN/gate1.json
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
import p6_v3_branches as branches  # noqa: E402

MIN_AUROC, MIN_OWN_RISKIER, MIN_SEEN = 0.80, 0.80, 0.70
ACTIONS = {"hard_brake": ("brake", -1.0), "gentle_brake": ("mild", -0.3)}  # name in p6_v2_diagnose, throttle


def branch_table(pack: Path, data: Path) -> list:
    """The validation branches of rule (b) in the format of p6_v2_diagnose.branch, with their place in the pack."""
    where, out = json.loads((pack / "pack.json").read_text())["scenes"], []
    for f in sorted((data / "scenes").glob("p6_val_*/episode_done.json")):
        b = json.loads(f.read_text())["branch"]
        if b["kind"] in ("pre10", "pre5") and b["action"] in ACTIONS:
            if where[b["scene_id"]]["split"] != "val":
                raise ValueError(f"{b['scene_id']} is not a validation scene of {pack}")
            out.append({"run": "p6v5", "seed": b["seed"], "kind": b["kind"], "action": ACTIONS[b["action"]][0], "source": b["source"], "t": b["t"],
                        "throttle": ACTIONS[b["action"]][1], "result": b["reason"] if b["incident_2s"] else "none", "start": where[b["scene_id"]]["start"]})
    return out


def predict_branches(pl, rows: list, pack: Path, key: str) -> None:
    import torch

    feats, steps, h = np.load(pack / "feats.npy", mmap_mode="r"), np.load(pack / "steps.npz"), pl.world_model.history
    nav, executed, frames, own = steps["nav"], steps["executed"], steps["frame_ids"], {}
    for b in rows:
        i = b["start"] + branches.LEAD_IN  # the state in which the action changes
        if int(frames[i]) != b["t"] or not np.isclose(executed[i, 1], b["throttle"]):
            raise ValueError(f"{b['source']} step {b['t']}: the pack does not hold the change of action where it should")
        if b["source"] not in own:
            own[b["source"]] = branches.recording(b["source"])[0]
        with torch.no_grad():
            z = pl.world_model.latent(torch.from_numpy(np.asarray(feats[i - h + 1:i + 1], np.float32))).unsqueeze(0)
        course = v2.logged(own[b["source"]], b["t"])
        b[key] = v2.predict(pl, z, nav[i], [np.tile(executed[i], (10, 1)), course, course])


def measures(rows: list, key: str) -> dict:
    out = v2.ranking(rows, key)
    seen = {(b["run"], b["seed"]): b[key]["p"][2] >= v2.SEEN for b in rows if b["kind"] == "pre5"}
    return dict(out, seen=int(sum(seen.values())), seen_states=len(seen))


def verdict(m: dict) -> dict:
    return {"b_order_auroc": {"value": m["auroc"], "min": MIN_AUROC, "pass": m["auroc"] >= MIN_AUROC},
            "c_own_course_riskier": {"value": m["own_riskier"] / m["states"], "min": MIN_OWN_RISKIER, "pass": m["own_riskier"] >= MIN_OWN_RISKIER * m["states"]},
            "d_danger_seen": {"value": m["seen"] / m["seen_states"], "min": MIN_SEEN, "pass": m["seen"] >= MIN_SEEN * m["seen_states"]}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--pack", type=Path, required=True, help="pack that holds the p6v5 validation branches")
    ap.add_argument("--v2-pack", type=Path, required=True, help="pack_v2: rule (a) on the data v2 was judged on")
    ap.add_argument("--data", type=Path, default=branches.OUT)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    import p6_v2_gate
    import torch

    from openrealityview.worldmodel.checkpoint import load_policy

    a_file = args.out.with_name(args.out.stem + "_v2rules.json")
    a = p6_v2_gate.main(["--checkpoint", str(args.checkpoint), "--cache", str(args.v2_pack), "--data", str(args.v2_pack), "--out", str(a_file)]) == 0
    torch.set_num_threads(6)
    pl = load_policy(args.checkpoint)._planner
    new = branch_table(args.pack, args.data)
    old = [b for b in v2.branch_rows()[1] if b["kind"] in ("pre10", "pre5") and b["action"] != "brake_steer"]
    predict_branches(pl, new, args.pack, "p")
    v2.predict_drives(pl, old, "p")
    parts = {"pooled": measures(new + old, "p"), "p6v5_validation_branches": measures(new, "p"), "v2_incident_drives": measures(old, "p")}
    crit = {"a_v2_gate_1": {"pass": a, "file": str(a_file)}, **verdict(parts["pooled"])}
    ok = all(c["pass"] for c in crit.values())
    args.out.write_text(json.dumps({"checkpoint": str(args.checkpoint), "criteria": crit, "parts": parts, "pass": ok, "rows": new + old}, indent=1))
    for k, m in parts.items():
        print(f"{k:26s} AUROC {m['auroc']:.3f} ({m['incidents']} incidents, {m['safe']} safe) | own course riskier than hard braking "
              f"{m['own_riskier']}/{m['states']} | danger seen 1 s before {m['seen']}/{m['seen_states']}")
    for k, c in crit.items():
        print("PASS" if c["pass"] else "FAIL", k, "" if k[0] == "a" else f"{c['value']:.3f} (min {c['min']})")
    print(f"V3 GATE 1: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 5


if __name__ == "__main__":
    raise SystemExit(main())
