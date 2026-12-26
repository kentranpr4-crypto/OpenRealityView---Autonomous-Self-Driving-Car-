#!/usr/bin/env python3
"""Collect the poses and predictions of the filmed takes in runs/film/data.js for film/film.html."""
import json
from pathlib import Path

F = Path(__file__).resolve().parents[1] / "runs/film"
data = {"takes": {}, "pred": {}}
for d in ("own", "brake", "round", "arrive", "open"):
    m = json.loads((F / d / "frames.json").read_text())
    if not m["exact"]:
        raise SystemExit(f"{d} is not an exact replay")
    data["takes"][d] = [{k: r[k] for k in ("step", "speed", "ego", "cam", "fov")} for r in m["frames"]]
for f in F.glob("pred_*.json"):
    p = json.loads(f.read_text())
    data["pred"][str(p["seed"]) + f"_{p['rows'][0]['t']}"] = {"shifts": p["shifts"], "t0": p["rows"][0]["t"], "p": [r["p"] for r in p["rows"]],
                                                                "plan": p["plan"][p["rows"][0]["t"]:p["rows"][-1]["t"] + 1]}
(F / "data.js").write_text("window.FILM=" + json.dumps(data, separators=(",", ":")))
print({k: len(v) for k, v in data["takes"].items()}, list(data["pred"]))
