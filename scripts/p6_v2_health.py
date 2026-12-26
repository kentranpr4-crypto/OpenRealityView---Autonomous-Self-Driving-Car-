#!/usr/bin/env python3
"""One-screen health report of the local v2 or v3 work (collection, queue, training, driving). Read-only.

Prints facts, then one line per problem starting with "PROBLEM". Exit code 1 if there is any.
    .venv/bin/python scripts/p6_v2_health.py [v3]
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
VERSION = "v3" if sys.argv[1:] == ["v3"] else "v2"
V2 = REPO / "runs/p6" / VERSION
DRIVE = Path("/media/dinh_tran/New Volume/OpenRealityView_p6")


def last(path: Path, n=1):
    return path.read_text(errors="replace").splitlines()[-n:] if path.is_file() else []


def alive(pattern: str) -> bool:
    out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    return any(re.search(pattern, a) and "ps -eo" not in a for a in out.splitlines())


def main() -> int:
    bad, now = [], time.time()
    q = [x for x in last(V2 / "queue.log", 200) if x.startswith("[")]
    queue_on = alive(rf"p6_{VERSION}_local_queue\.sh run")
    ended = bool(q) and re.search(r"shift over|QUEUE_DONE", q[-1]) is not None
    print("time", time.strftime("%F %T"), "| queue", "running" if queue_on else "stopped", "|", q[-1] if q else "no log")
    if not queue_on and not ended:
        bad.append(f"queue stopped unexpectedly: {q[-1] if q else 'no log'}")
    if VERSION == "v2":
        out = last(V2 / "collect_p6v4.out")
        done = bool(out) and "COLLECT_DONE" in out[-1]
        log = (V2 / "collect_p6v4.log").read_text(errors="replace") if (V2 / "collect_p6v4.log").is_file() else ""
        print("collection:", log.count('"scene_id"'), "of 440 episodes |", out[-1] if out else "")
        if not done and not alive(r"bash scripts/p6_collect_p6v4\.sh"):
            bad.append("the v4 collection stopped before COLLECT_DONE")
    else:
        print("p6v5 features:", len(list((DRIVE / "cache_v5").glob("*.npz"))), "of 2017 scenes | pack", "done" if (DRIVE / "pack_v3").is_dir() else "not yet")
    for d in sorted((V2 / "runs").glob("*/run_manifest.json")):
        m = json.loads(d.read_text())
        rows = [json.loads(x) for x in last(d.parent / "metrics.jsonl", 2500)]
        tr, va = [r for r in rows if r["phase"] == "train"], [r for r in rows if r["phase"] == "val"]
        if not tr:
            continue
        step, target = tr[-1]["step"], m["target_steps"]
        a = next((r for r in tr[-600:] if r["wall_s"] <= tr[-1]["wall_s"]), tr[0])
        rate = (tr[-1]["wall_s"] - a["wall_s"]) / max(1, step - a["step"])
        v = va[-1] if va else {}
        keys = [k for k in ("val_total", "val_pred", "val_cost_collision", "val_cost_offroad", "val_cost_progress", "val_prior_bc",
                            "val_bc", "val_z_mean_std", "val_z_effective_rank") if k in v]
        print(f"{d.parent.name}: {m['status']} step {step}/{target}, {rate:.3f} s/step, {max(0, target - step) * rate / 3600:.1f} h left"
              f" | val@{v.get('step')} " + " ".join(f"{k[4:]}={v[k]:.3f}" for k in keys) + f" | best@{(v.get('best_so_far') or {}).get('step')}")
        if not math.isfinite(tr[-1].get("total", tr[-1].get("bc", 0.0))) or any(not math.isfinite(v[k]) for k in keys):
            bad.append(f"{d.parent.name}: non-finite loss")
        if m["status"] == "FAILED":
            bad.append(f"{d.parent.name}: {m.get('error')}")
        if m["status"] == "RUNNING" and queue_on and now - (d.parent / "metrics.jsonl").stat().st_mtime > 600:
            bad.append(f"{d.parent.name}: no new step for {(now - (d.parent / 'metrics.jsonl').stat().st_mtime) / 60:.0f} min")
        if m["mode"] == "wm" and step > 2000 and v.get("val_z_mean_std", 1) < 0.5:
            bad.append(f"{d.parent.name}: latent collapse (std {v['val_z_mean_std']:.2f})")
    dlog, drive_on = last(V2 / "drive.log", 40), alive(r"scripts/p6_v2_drive\.py (select|confirm)")
    if dlog or drive_on:
        eps = {g.name: {s.name: len(list(s.glob("episodes/*.json"))) for s in sorted(g.iterdir()) if s.is_dir()}
               for g in sorted((V2 / "drive").glob("gate*")) if g.is_dir()}
        print("driving", "running" if drive_on else "stopped", "|", dlog[-1] if dlog else "waiting for the queue", "|", eps)
        ended = any(re.search(r"DRIVE_DONE|stopped at the deadline|stopped by the user", x) for x in dlog[-1:])
        if not drive_on and not ended:
            bad.append("driving stopped unexpectedly: see runs/p6/v2/drive.log")
        err = [str(f.relative_to(V2)) for f in (V2 / "drive").glob("gate*/*/episodes/*.json") if json.loads(f.read_text()).get("error")]
        if err:
            bad.append(f"{len(err)} driving episode(s) with an error, first {err[0]}")
        busy = [f.stat().st_mtime for f in (V2 / "drive").glob("gate*/*/episodes/*.json")] + [(V2 / "drive.log").stat().st_mtime]
        if drive_on and not queue_on and now - max(busy) > 1800:
            bad.append(f"driving: no new episode for {(now - max(busy)) / 60:.0f} min")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    mem = {x.split(":")[0]: int(x.split()[1]) / 1e6 for x in Path("/proc/meminfo").read_text().splitlines()}
    free = shutil.disk_usage("/").free / 1e9
    ac = [p.read_text().strip() for p in Path("/sys/class/power_supply").glob("A*/online")]
    bat = [(int((p / "capacity").read_text()), (p / "status").read_text().strip()) for p in Path("/sys/class/power_supply").glob("BAT*")]
    print(f"gpu {gpu} | RAM available {mem['MemAvailable']:.1f} GB, swap used {mem['SwapTotal'] - mem['SwapFree']:.1f} GB | "
          f"disk {free:.1f} GB | charger {'on' if '1' in ac else 'OFF'}, battery "
          + ", ".join(f"{c}% {st}" for c, st in bat))
    if free < 4:
        bad.append(f"internal disk low: {free:.1f} GB")
    if mem["MemAvailable"] < 1.0:
        bad.append(f"RAM low: {mem['MemAvailable']:.1f} GB")
    if "1" not in ac:
        bad.append("running on battery")
    if not (DRIVE / "pack_p6all").is_dir():
        bad.append("the external drive is not mounted")
    for b in bad:
        print("PROBLEM:", b)
    print("OK" if not bad else f"{len(bad)} problem(s)")
    return bool(bad)


if __name__ == "__main__":
    raise SystemExit(main())
