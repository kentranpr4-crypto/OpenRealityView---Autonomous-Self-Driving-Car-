#!/usr/bin/env python3
"""Step 1 of docs/P6_V4_PLAN.md: wm_v3_s0 drives on new maps; branches from its own incidents become the training data p6v6.

    .venv/bin/python scripts/p6_v4_collect.py drive [--until HH:MM]   # RTX 3050: training drives, then the drives for gate 1; restartable
    .venv/bin/python scripts/p6_v4_collect.py record [--jobs 1] [--branches N]   # CPU + iGPU: branches of all training drives so far
    .venv/bin/python scripts/p6_v4_collect.py finish                  # record the rest with 2 processes, manifest, check, verdict of step 1
    .venv/bin/python scripts/p6_v4_collect.py status
    (internal) ... planner <arguments of p6_closed_loop_eval.py> | branch-one GROUP SEED | worker record FILE

Training drives: the incident drives of step 0 (maps 4000-4399) and of maps 4500-4699, until there are 100. Gate-1 drives: maps 6100-6199, until 40.
Every incident drive is replayed without cameras and must repeat exactly; for gate 1 that replay with its real braking is all that is needed, so those
maps are never rendered for a dataset. The incident counts are not a driving result.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
import p6_v2_diagnose as v2  # noqa: E402
import p6_v2_drive as v2drive  # noqa: E402
import p6_v3_branches as branches  # noqa: E402
import p6_v4_step0 as step0  # noqa: E402

CONFIG = REPO / "configs/p6_metadrive_v6.yaml"
WORK = REPO / "runs/p6/v4/collect"
STEP0 = REPO / "runs/p6/v4/step0"
DATA = REPO / "runs/p6/data/p6v6"
SEEDS = {"train": range(4500, 4700), "gate1": range(6100, 6200)}
WANTED = {"train": 100, "gate1": 40}  # incident drives; "train" counts those of step 0
CAP_HOURS = {"train": 6.0, "gate1": 2.5}  # GPU hours; "train" counts step 0
MIN_EXACT, MIN_GATE1, MIN_BRAKE_SAFE = 80, 30, 0.70
OWN_FRAMES = 30


def w_prior(seed: int) -> float:
    return 10.0 if seed % 4 == 3 else 3.0


def episode(group: str, seed: int) -> dict | None:
    d = WORK / group
    f = d / f"drive/episodes/{group}_{seed}_wm.json"
    return json.loads(f.read_text()) if f.is_file() and (d / f"record_{seed}.npz").is_file() else None


def finished(group: str) -> dict:
    return {s: e for s in SEEDS[group] if (e := episode(group, s))}


def incidents(group: str) -> int:
    extra = sum(map(step0.usable, step0.finished().values())) if group == "train" else 0
    return extra + sum(map(step0.usable, finished(group).values()))


def hours_used(group: str) -> float:
    names = ("v4_step0_", "v4_train_") if group == "train" else ("v4_gate1_",)
    rows = [r.split("\t") for r in v2drive.LEDGER.read_text().splitlines()] if v2drive.LEDGER.is_file() else []
    return sum(int(r[3]) for r in rows if r[1].startswith(names)) / 3600


def next_map(group: str) -> int | None:
    """The next map, or None: enough incident drives, or all maps driven."""
    if incidents(group) >= WANTED[group]:
        return None
    return next((s for s in SEEDS[group] if episode(group, s) is None), None)


def planner(argv: list) -> int:
    """p6_closed_loop_eval.py on the maps of CONFIG, with the planner's inputs recorded to $P6_RECORD (as in step 0)."""
    from openrealityview.closed_loop import config

    load_config, load_script = config.load_eval_config, v2._load

    def load_eval_config(path):
        cfg = load_config(path)
        cfg["_paths"]["metadrive"] = str(CONFIG)
        return cfg

    def load(name):
        module = load_script(name)
        module.ALL_SPLITS = tuple(SEEDS)
        return module

    config.load_eval_config, v2._load = load_eval_config, load
    return v2.record(argv)


def command(group: str, seed: int) -> list:
    cmd = step0.command(seed, w_prior(seed))
    cmd[1:3] = [__file__, "planner"]
    cmd[cmd.index("--split") + 1] = group
    cmd[cmd.index("--out") + 1] = str(WORK / group / "drive")
    return cmd


def drive(group: str, deadline: float | None) -> bool:
    """True when the group is complete or its own cap is reached; False when the shift or the approval ends first."""
    approval, out = json.loads(v2drive.APPROVAL.read_text()), WORK / group
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", ORV_GPU_APPROVAL_FILE=str(v2drive.APPROVAL), ORV_GPU_APPROVAL_TOKEN=approval["token"], OMP_NUM_THREADS="4")
    (out / "drive").mkdir(parents=True, exist_ok=True)
    while (seed := next_map(group)) is not None:
        if hours_used(group) >= CAP_HOURS[group]:
            log(f"{group}: cap of {CAP_HOURS[group]} GPU hours reached with {incidents(group)} incident drives")
            return True
        if v2drive.cap_seconds_left(approval, v2drive.LEDGER) < 900:
            log("STOP: the approved p6_eval GPU hours are used up")
            return False
        if deadline and deadline - time.time() < 300:
            log("shift over")
            return False
        (out / f"drive/episodes/{group}_{seed}_wm.json").unlink(missing_ok=True)  # an episode without its record is repeated
        t0 = time.time()
        with (out / "drive/log.txt").open("a") as fh:
            rc = subprocess.run(command(group, seed), cwd=REPO, env=dict(env, P6_RECORD=str(out / f"record_{seed}.npz")), stdout=fh, stderr=subprocess.STDOUT).returncode
        with v2drive.LEDGER.open("a") as fh:
            fh.write(f"p6_eval\tv4_{group}_{seed}\t{int(t0)}\t{int(time.time() - t0)}\n")
        e = episode(group, seed)
        if rc or e is None or e["error"]:
            log(f"FAILED: map {seed} (exit {rc}), see {out / 'drive/log.txt'}")
            raise SystemExit(1)
        log(f"map {seed} w_prior {w_prior(seed):g}: {e['termination']} after {e['steps']} steps; {group}: {len(finished(group))} new maps, "
            f"{incidents(group)}/{WANTED[group]} incident drives, {hours_used(group):.2f} h")
    return True


def folder(group: str, seed: int) -> Path:
    return STEP0 if group == "train" and seed < SEEDS["train"][0] else WORK / group


def branch_one(group: str, seed: int) -> int:
    step0.OUT, step0.SPLIT = folder(group, seed), group
    return step0.branch_one(seed)


def replay(group: str) -> dict:
    """{seed: replay file} of all incident drives of the group; the missing ones are made now (CPU, no cameras)."""
    seeds = [s for s, e in finished(group).items() if step0.usable(e)]
    if group == "train":
        seeds = [s for s, e in step0.finished().items() if step0.usable(e)] + seeds
    files = {s: folder(group, s) / f"branch/{s}.json" for s in seeds}
    env = dict(os.environ, OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")

    def one(s):
        return subprocess.run([sys.executable, __file__, "branch-one", group, str(s)], cwd=REPO, env=env, capture_output=True, text=True)

    todo = [s for s, f in files.items() if not f.is_file()]
    with ThreadPoolExecutor(3) as ex:
        failed = [(s, p.stderr[-500:]) for s, p in zip(todo, ex.map(one, todo)) if p.returncode]
    if failed:
        log(f"FAILED: replays of {failed}")
        raise SystemExit(1)
    return {s: json.loads(f.read_text()) for s, f in files.items()}


def plan(steps: int, index: int) -> list:
    """The plan of p6v5 plus the planner's own course: the last OWN_FRAMES frames up to the incident."""
    return branches.plan(steps, index) + [(max(branches.LEAD_IN, steps - OWN_FRAMES + branches.LEAD_IN), "own", "own_course")]


def record_jobs(replays: dict) -> list:
    """Branches of the drives that repeat exactly. The index counts all drives in their fixed order, so later drives do not change earlier plans."""
    return [{"scene": f"p6_train_{seed:05d}_wmv3", "split": "train", "seed": seed, "steps": r["replay"]["k"], "reason": r["termination"], "t": t, "kind": kind,
             "action": a, "out": str(DATA), "record": str(folder("train", seed) / f"record_{seed}.npz")}
            for i, (seed, r) in enumerate(replays.items()) if r["same"] for t, kind, a in plan(r["replay"]["k"], i)]


def worker(path: str) -> int:
    state: dict = {}
    for job in json.loads(Path(path).read_text()):
        if job["scene"] not in state:
            r = np.load(job["record"])
            state[job["scene"]] = r["action"].astype(float), r["nav"].astype(float)
        print("ROW " + json.dumps(branches.collect_one(job, state)), flush=True)
    return 0


def record(processes: int, limit: int = 0) -> bool:
    jobs = record_jobs(replay("train"))
    if limit:
        jobs = branches.sample(jobs, limit)
    todo = [j for j in jobs if not (DATA / "scenes" / branches.scene_id(j["scene"], j["t"], j["action"]) / "episode_done.json").is_file()]
    (DATA / "scenes").mkdir(parents=True, exist_ok=True)
    log(f"record: {len(jobs)} branches planned, {len(todo)} to do")
    t0 = time.time()
    rows = branches.run("record", todo, processes, branches.CHUNK, script=__file__, work=WORK)
    status = [r["status"] for r in rows]
    log(f"record: { {s: status.count(s) for s in sorted(set(status))} } in {time.time() - t0:.0f} s")
    return len(rows) == len(todo)


def verdict(exact: int, brake_safe: float, check_ok: bool, gate_exact: int) -> dict:
    return {"exact_training_drives": {"value": exact, "min": MIN_EXACT, "pass": exact >= MIN_EXACT},
            "hard_brake_pre10_no_incident": {"value": brake_safe, "min": MIN_BRAKE_SAFE, "pass": brake_safe >= MIN_BRAKE_SAFE},
            "dataset_check": {"pass": check_ok},
            "gate1_drives": {"value": gate_exact, "min": MIN_GATE1, "pass": gate_exact >= MIN_GATE1}}


def finish() -> int:
    gate, train = replay("gate1"), replay("train")
    if not record(2):
        log("FAILED: not all branches were recorded")
        return 1
    py = [sys.executable]
    subprocess.run(py + ["scripts/p6_collect_metadrive.py", "--manifest-only", "--out", str(DATA)], cwd=REPO, check=True)
    check = subprocess.run(py + ["scripts/check_p6_dataset.py", str(DATA), "--require-renderer-regex", "Intel"], cwd=REPO, capture_output=True, text=True)
    (WORK / "check.txt").write_text(check.stdout + check.stderr)
    rows = [json.loads(f.read_text())["branch"] for f in sorted((DATA / "scenes").glob("*/episode_done.json"))]
    brake = [not r["incident_2s"] for r in rows if (r["kind"], r["action"]) == ("pre10", "hard_brake")]
    out = {"incident_drives": {"train": len(train), "gate1": len(gate)}, "branches": len(rows), "frames": sum(r["frames"] for r in rows),
           "gpu_hours": {g: round(hours_used(g), 2) for g in SEEDS},
           "criteria": verdict(sum(r["same"] for r in train.values()), float(np.mean(brake)), check.returncode == 0, sum(r["same"] for r in gate.values()))}
    out["verdict"] = "PASS" if all(c["pass"] for c in out["criteria"].values()) else "FAIL"
    (WORK / "step1.json").write_text(json.dumps(out, indent=1))
    log(json.dumps(out))
    log(f"V4 STEP 1: {out['verdict']}")
    log("STEP1_DONE")
    return 0 if out["verdict"] == "PASS" else 5


def log(msg: str) -> None:
    print(f"[{time.strftime('%T')}] {msg}", flush=True)


def main() -> int:
    a = sys.argv[1:]
    if a[:1] == ["planner"]:
        return planner(a[1:])
    if a[:1] == ["branch-one"]:
        return branch_one(a[1], int(a[2]))
    if a[:1] == ["worker"]:
        return worker(a[2])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["drive", "record", "finish", "status"])
    ap.add_argument("--until", help="HH:MM; no new map is started in the last 5 minutes")
    ap.add_argument("--jobs", type=int, default=1, help="recording processes, about 4.5 GB each")
    ap.add_argument("--branches", type=int, default=0, help="record only this many, spread over the plan")
    args = ap.parse_args()
    if args.what == "status":
        for g in SEEDS:
            print(f"{g}: {len(finished(g))} new maps, {incidents(g)}/{WANTED[g]} incident drives, {hours_used(g):.2f} of {CAP_HOURS[g]} GPU h, next map {next_map(g)}")
        return 0
    if args.what == "record":
        return 0 if record(args.jobs, args.branches) else 1
    if args.what == "finish":
        return finish()
    deadline = None
    if args.until:
        end = dt.datetime.combine(dt.date.today(), dt.time.fromisoformat(args.until))
        deadline = (end if end > dt.datetime.now() else end + dt.timedelta(days=1)).timestamp()
    if all(drive(g, deadline) for g in SEEDS):
        log("DRIVES_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
