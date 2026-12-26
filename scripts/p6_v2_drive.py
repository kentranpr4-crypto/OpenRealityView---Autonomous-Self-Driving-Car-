#!/usr/bin/env python3
"""Gates 2 and 3 of docs/P6_V2_PLAN.md: closed-loop driving of world model v2 on validation maps, on this workstation.

    .venv/bin/python scripts/p6_v2_drive.py select  [--until 07:30] [--wait-queue]   # gate 2: planner weights, maps 1000-1019
    .venv/bin/python scripts/p6_v2_drive.py confirm [--until ...]                    # gate 3: chosen setting, maps 1020-1049
    .venv/bin/python scripts/p6_v2_drive.py report                                   # tables and verdicts from the episode files

Policies run on the RTX 3050 (approval/local/gpu_approval_p6_eval.json), cameras on the Intel iGPU. Finished episodes are
skipped, so it can be stopped at any time; at --until the running episode is dropped. It also stops when the approved GPU
hours are used up (runs/p6/v2/gpu_ledger.tsv, scope p6_eval, since the approval was typed). Settings are visited in turn, five
maps at a time, so that a partial night compares all of them on the same maps. The rules are coded here
(choose_setting, confirm_verdict) and applied only to complete sets. The test split is not reachable from this script.
"""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import fmean

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs/p6/v2/runs"
OUT = REPO / "runs/p6/v2/drive"
LEDGER = REPO / "runs/p6/v2/gpu_ledger.tsv"
APPROVAL = REPO / "approval/local/gpu_approval_p6_eval.json"
SELECT = {"seed_start": 1000, "maps": 20}
CONFIRM = {"seed_start": 1020, "maps": 30}
GRID = [(p, u) for p in (0.0, 3.0, 10.0, 30.0) for u in (0.0, 1.0)]  # w_prior, w_uncertainty
STEP = 5  # maps per turn


def name_of(setting) -> str:
    return "bc" if setting is None else f"wm_p{setting[0]:g}_u{setting[1]:g}"


def summarize(ep_dir: Path) -> dict:
    eps = [json.loads(p.read_text()) for p in sorted(ep_dir.glob("*.json"))]
    err = sum(bool(e.get("error")) for e in eps)
    eps = [e for e in eps if not e.get("error")]
    if not eps:
        return {"n": 0, "errors": err}
    return {"n": len(eps), "errors": err, "rc": fmean(e["route_completion"] for e in eps),
            "incident": fmean(bool(e["collision"] or e["offroad"]) for e in eps),
            "collision": fmean(bool(e["collision"]) for e in eps), "offroad": fmean(bool(e["offroad"]) for e in eps)}


def choose_setting(bc: dict, rows: dict):
    """Gate 2: the lowest incident rate among the settings with mean route completion >= 80% of BC's; ties: higher route
    completion. None if no setting qualifies."""
    ok = {k: r for k, r in rows.items() if r["rc"] >= 0.8 * bc["rc"]}
    return min(ok, key=lambda k: (round(ok[k]["incident"], 9), -ok[k]["rc"])) if ok else None


def confirm_verdict(bc: dict, wm: dict) -> bool:
    """Gate 3: route completion >= BC - 0.10 and incidents <= BC + 10 points."""
    return wm["rc"] >= bc["rc"] - 0.10 - 1e-9 and wm["incident"] <= bc["incident"] + 0.10 + 1e-9


def command(setting, stage: dict, maps: int, out: Path) -> list:
    run = RUNS / ("bc_v2_s0" if setting is None else "wm_v2_s0")
    cmd = [str(REPO / ".venv-cuda/bin/python"), "scripts/p6_closed_loop_eval.py", "--policy", "bc" if setting is None else "wm",
           "--checkpoint", str(run / "checkpoints/best.pt"), "--split", "val", "--seed-start", str(stage["seed_start"]),
           "--episodes", str(maps), "--out", str(out), "--device", "cuda", "--i-have-gpu-approval", "--resume",
           "--fresh-env-per-episode", "--no-store-steps", "--render-backend", "hardware", "--hardware-egl-vendor", "mesa",
           "--require-renderer-regex", "Intel"]
    if setting is not None:  # population 128 / elites 16: the evaluation planner of p6run1
        for kv in ("population=128", "elites=16", f"w_prior={setting[0]:g}", f"w_uncertainty={setting[1]:g}"):
            cmd += ["--planner-override", kv]
    return cmd


def cap_seconds_left(approval: dict, ledger: Path) -> float:
    """Approved GPU seconds of p6_eval still unused under this approval, from the ledger rows started since it was typed."""
    since = calendar.timegm(time.strptime(approval["approved_at_utc"], "%Y-%m-%dT%H:%M:%SZ"))
    rows = [r.split("\t") for r in ledger.read_text().splitlines()] if ledger.is_file() else []
    return approval["max_gpu_hours"] * 3600 - sum(int(r[3]) for r in rows if r[0] == "p6_eval" and int(r[2]) >= since)


def chosen() -> tuple | None:
    f = OUT / "gate2.json"
    c = json.loads(f.read_text()).get("chosen") if f.is_file() else None
    return next((s for s in GRID if name_of(s) == c), None)


def drive(stage_name: str, stage: dict, settings: list, deadline: float | None) -> bool:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", ORV_GPU_APPROVAL_FILE=str(APPROVAL), OMP_NUM_THREADS="4",
               ORV_GPU_APPROVAL_TOKEN=json.loads(APPROVAL.read_text())["token"])
    for maps in range(STEP, stage["maps"] + 1, STEP):
        for s in settings:
            out = OUT / stage_name / name_of(s)
            if summarize(out / "episodes")["n"] >= maps:
                continue
            left = cap_seconds_left(json.loads(APPROVAL.read_text()), LEDGER)
            if left < 120:
                print("STOP: the approved p6_eval GPU hours are used up", flush=True)
                return False
            if deadline is not None:
                left = min(left, deadline - time.time())
            if left < 120:
                return False
            t0 = time.time()
            print(f"[{time.strftime('%T')}] {stage_name} {name_of(s)}: first {maps} maps", flush=True)
            out.mkdir(parents=True, exist_ok=True)
            with (out / "log.txt").open("a") as fh:
                p = subprocess.Popen(command(s, stage, maps, out), cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT)
                try:
                    rc = p.wait(timeout=left)
                except subprocess.TimeoutExpired:
                    p.terminate()
                    p.wait()
                    rc = None
            with LEDGER.open("a") as fh:
                fh.write(f"p6_eval\t{stage_name}_{name_of(s)}\t{int(t0)}\t{int(time.time() - t0)}\n")
            if rc is None:
                return False
            if rc != 0:
                raise SystemExit(f"{name_of(s)} failed (exit {rc}): see {out / 'log.txt'}")
    return True


def report() -> None:
    for stage_name, stage in (("gate2", SELECT), ("gate3", CONFIRM)):
        settings = [None, *GRID] if stage_name == "gate2" else [None, chosen()]
        if None in settings[1:]:
            continue
        rows = {name_of(s): summarize(OUT / stage_name / name_of(s) / "episodes") for s in settings}
        if not any(r["n"] for r in rows.values()):
            continue
        print(f"{stage_name}: validation maps {stage['seed_start']}-{stage['seed_start'] + stage['maps'] - 1}")
        for k, r in rows.items():
            print(f"  {k:12s} n={r['n']:2d}" + (f" route={r['rc']:.3f} incidents={r['incident']:.0%} (collision {r['collision']:.0%}, "
                                              f"off-road {r['offroad']:.0%})" if r["n"] else "") + (f" ERRORS {r['errors']}" if r["errors"] else ""))
        if any(r["n"] < stage["maps"] for r in rows.values()):
            print("  incomplete: no verdict")
            continue
        bc = rows.pop("bc")
        res = {"maps": stage, "bc": bc, "rows": rows}
        if stage_name == "gate2":
            res["chosen"] = choose_setting(bc, rows)
            print("  GATE 2:", f"chosen {res['chosen']}" if res["chosen"] else "FAIL, no setting reaches 80% of BC's route completion")
        else:
            res["pass"] = confirm_verdict(bc, next(iter(rows.values())))
            print("  GATE 3:", "PASS" if res["pass"] else "FAIL")
        (OUT / f"{stage_name}.json").write_text(json.dumps(res, indent=1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("select", "confirm", "report"))
    ap.add_argument("--until", default=None, metavar="HH:MM")
    ap.add_argument("--wait-queue", action="store_true", help="start when the training queue has ended")
    args = ap.parse_args(argv)
    if args.stage == "report":
        report()
        return 0
    deadline = None
    if args.until:
        now = dt.datetime.now()
        t = dt.datetime.combine(now.date(), dt.time.fromisoformat(args.until))
        deadline = (t if t > now else t + dt.timedelta(days=1)).timestamp()
    while args.wait_queue and subprocess.run(["pgrep", "-f", "p6_v2_local_queue.sh run"], capture_output=True).returncode == 0:
        time.sleep(30)
    if args.stage == "select":
        done = drive("gate2", SELECT, [None, *GRID], deadline)
    else:
        if chosen() is None:
            print("gate 2 has chosen no setting yet", file=sys.stderr)
            return 2
        done = drive("gate3", CONFIRM, [None, chosen()], deadline)
    report()
    print(f"[{time.strftime('%T')}] " + ("DRIVE_DONE" if done else "stopped at the deadline or the GPU-hour cap; rerun to continue"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
