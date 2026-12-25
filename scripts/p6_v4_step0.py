#!/usr/bin/env python3
"""Step 0 of docs/P6_V4_PLAN.md: is it the driver? wm_v3_s0 drives on maps it was trained on; a diagnosis, not an evaluation.

    .venv/bin/python scripts/p6_v4_step0.py run [--until HH:MM]   # drive (RTX 3050), then branch and score (CPU); restartable
    .venv/bin/python scripts/p6_v4_step0.py status
    (internal) ... record <arguments of p6_closed_loop_eval.py> | branch-one SEED

drive   one process per map; the planner's inputs are recorded (scripts/p6_v2_diagnose.py record). 40 maps, and up to 60 while there are fewer
        than 20 incidents. Finished maps are skipped.
branch  every incident drive is replayed without cameras; it must repeat exactly. Then, 2 s and 1 s before the incident, the car really brakes hard or
        gently for 2 s, with the steering held as in p6v5.
score   rule (b) of gate 1 on these states for wm_v3_s0 (decides) and wm_v2 seeds 0-2 (they did not drive), and p6v5 on the same maps.

The maps are the training maps of p6v4 and p6v5, read from configs/p6_metadrive_v4.yaml. They are not a split of the evaluation config, so nothing here
can be mistaken for an evaluation. Simulator truth is used for scoring only.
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
import p6_v3_fit_check as fit  # noqa: E402
import p6_v3_gate as gate  # noqa: E402

OUT = REPO / "runs/p6/v4/step0"
PACK = Path("/media/dinh_tran/New Volume/OpenRealityView_p6/pack_v3")
DRIVER = REPO / "runs/p6/v3/runs/wm_v3_s0/checkpoints/best.pt"
MODELS = {"wm_v3_s0": DRIVER, **{f"wm_v2_s{i}": REPO / f"runs/p6/v2/runs/wm_v2_s{i}/checkpoints/best.pt" for i in range(3)}}
MAPS, MAX_MAPS, MIN_DRIVES, LIMIT = 40, 60, 20, 0.85
BACK = {"pre10": 10, "pre5": 5}  # steps before the incident
SPLIT = "train"  # in the names of the episode files; scripts/p6_v4_collect.py also uses branch_one for "gate1"


def maps() -> list:
    """[(seed, w_prior)]: 60 of the training maps of p6v5 in a fixed random order; every fourth is driven with w_prior 10."""
    seeds = sorted({r["seed"] for r in json.loads((REPO / "runs/p6/v3/replay.json").read_text()) if r["same"] and r["split"] == "train"})
    order = np.random.default_rng(0).permutation(len(seeds))[:MAX_MAPS]
    return [(seeds[int(i)], 10.0 if k % 4 == 3 else 3.0) for k, i in enumerate(order)]


def episode(seed: int) -> dict | None:
    f = OUT / f"drive/episodes/{SPLIT}_{seed}_wm.json"
    return json.loads(f.read_text()) if f.is_file() and (OUT / f"record_{seed}.npz").is_file() else None


def finished() -> dict:
    return {s: e for s, _ in maps() if (e := episode(s))}


def usable(e: dict) -> bool:
    return bool((e["collision"] or e["offroad"]) and e["steps"] >= branches.MIN_STEPS)


def next_map() -> tuple | None:
    """The next map to drive, or None: 40 maps, then more only while there are too few incidents."""
    done = finished()
    todo = [(s, w) for s, w in maps() if s not in done]
    enough = len(done) >= MAPS and sum(map(usable, done.values())) >= MIN_DRIVES
    return None if enough or not todo else todo[0]


def record(argv: list) -> int:
    """p6_closed_loop_eval.py on the training maps of the p6v4 collection config, with the planner's inputs recorded to $P6_RECORD."""
    from openrealityview.closed_loop import config

    load_config, load_script = config.load_eval_config, v2._load

    def load_eval_config(path):
        cfg = load_config(path)
        cfg["_paths"]["metadrive"] = str(branches.CONFIG)
        return cfg

    def load(name):
        module = load_script(name)
        module.ALL_SPLITS = ("train",)
        return module

    config.load_eval_config, v2._load = load_eval_config, load
    return v2.record(argv)


def command(seed: int, w_prior: float) -> list:
    cmd = [str(REPO / ".venv-cuda/bin/python"), __file__, "record", "--policy", "wm", "--checkpoint", str(DRIVER), "--split", "train", "--seed-start", str(seed),
           "--episodes", "1", "--out", str(OUT / "drive"), "--device", "cuda", "--i-have-gpu-approval", "--fresh-env-per-episode", "--render-backend", "hardware",
           "--hardware-egl-vendor", "mesa", "--require-renderer-regex", "Intel"]
    for kv in ("population=128", "elites=16", f"w_prior={w_prior:g}", "w_uncertainty=0"):
        cmd += ["--planner-override", kv]
    return cmd


def drive(deadline: float | None) -> bool:
    """True when enough maps are driven; False when time or the approved hours end first."""
    approval = json.loads(v2drive.APPROVAL.read_text())
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", ORV_GPU_APPROVAL_FILE=str(v2drive.APPROVAL), ORV_GPU_APPROVAL_TOKEN=approval["token"], OMP_NUM_THREADS="4")
    (OUT / "drive").mkdir(parents=True, exist_ok=True)
    while job := next_map():
        seed, w_prior = job
        if v2drive.cap_seconds_left(approval, v2drive.LEDGER) < 900:
            log("STOP: the approved p6_eval GPU hours are used up")
            return False
        if deadline and deadline - time.time() < 300:
            log("shift over")
            return False
        (OUT / f"drive/episodes/train_{seed}_wm.json").unlink(missing_ok=True)  # an episode without its record is repeated
        t0 = time.time()
        with (OUT / "drive/log.txt").open("a") as fh:
            rc = subprocess.run(command(seed, w_prior), cwd=REPO, env=dict(env, P6_RECORD=str(OUT / f"record_{seed}.npz")), stdout=fh, stderr=subprocess.STDOUT).returncode
        with v2drive.LEDGER.open("a") as fh:
            fh.write(f"p6_eval\tv4_step0_{seed}\t{int(t0)}\t{int(time.time() - t0)}\n")
        e = episode(seed)
        if rc or e is None or e["error"]:
            log(f"FAILED: map {seed} (exit {rc}), see {OUT / 'drive/log.txt'}")
            raise SystemExit(1)
        done = finished()
        log(f"map {seed} w_prior {w_prior:g}: {e['termination']} after {e['steps']} steps; {len(done)} maps, {sum(map(usable, done.values()))} incident drives")
    return True


def branch_one(seed: int) -> int:
    from openrealityview.closed_loop.harness import _termination_from_supervision
    from openrealityview.sim.metadrive_env import P6MetaDriveEnv

    e, r = episode(seed), np.load(OUT / f"record_{seed}.npz")
    cfg, actions = dict(e["env_config"], render=False), r["action"].astype(float)

    def run(t0, held):
        """The recorded actions for t0 steps, then ``held`` for the 10 steps of the plan, in a new engine."""
        env = P6MetaDriveEnv(cfg)
        try:
            obs, err = env.reset(seed), 0.0
            for t in range(t0 + (10 if held is not None else 0)):
                if t < t0:
                    err = max(err, branches.nav_error(obs, r["nav"][t]))
                obs, sup, done, _ = env.step(actions[t] if t < t0 else np.array(held))
                if done:
                    return {"result": _termination_from_supervision(sup), "k": t + 1, "nav_error": err}
            return {"result": "none", "k": t0, "nav_error": err}
        finally:
            env.close()

    again = run(len(actions), None)
    same = again["result"] == e["termination"] and again["k"] == e["steps"] and again["nav_error"] <= branches.NAV_TOLERANCE
    rows = []
    for kind, back in BACK.items() if same else ():
        t = len(actions) - back
        for name, (action, _) in gate.ACTIONS.items():
            rows.append({"run": "planner", "seed": seed, "kind": kind, "action": action, "t": t, **run(t, branches.held_action(name, actions[t, 0]))})
    (OUT / "branch").mkdir(exist_ok=True)
    (OUT / f"branch/{seed}.json").write_text(json.dumps({"seed": seed, "same": same, "replay": again, "termination": e["termination"], "rows": rows}, indent=1))
    return 0


def branch() -> None:
    todo = [s for s, e in finished().items() if usable(e) and not (OUT / f"branch/{s}.json").is_file()]
    env = dict(os.environ, OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")

    def one(s):
        return subprocess.run([sys.executable, __file__, "branch-one", str(s)], cwd=REPO, env=env, capture_output=True, text=True)

    with ThreadPoolExecutor(5) as ex:
        failed = [(s, p.stderr[-500:]) for s, p in zip(todo, ex.map(one, todo)) if p.returncode]
    if failed:
        log(f"FAILED: branches of {failed}")
        raise SystemExit(1)


def predict(pl, rows: list) -> None:
    """row["p"] = predictions of (branch action, chosen plan, own course), from the recorded inputs of the planner."""
    import torch

    wm, seen = pl.world_model, {}
    for b in rows:
        if b["seed"] not in seen:
            r = np.load(OUT / f"record_{b['seed']}.npz")
            with torch.no_grad():
                seen[b["seed"]] = wm.latent(torch.from_numpy(r["tokens"].astype(np.float32))), r["nav"], r["action"], r["plan"]
        z, nav, act, plan = seen[b["seed"]]
        t, throttle = b["t"], {a: th for a, th in gate.ACTIONS.values()}[b["action"]]
        held = np.float32([np.clip(act[t, 0], -1, 1), throttle])
        b["p"] = v2.predict(pl, z[t - wm.history + 1:t + 1].unsqueeze(0), nav[t], [np.tile(held, (10, 1)), plan[t], v2.logged(act, t)])


def interval(rows: list) -> list:
    """95% bootstrap interval of the AUROC over maps."""
    by_map, rng = {}, np.random.default_rng(0)
    for r in rows:
        by_map.setdefault(r["seed"], []).append(r)
    maps_ = list(by_map.values())
    draws = [v2.ranking([dict(r, seed=j) for j, i in enumerate(rng.integers(len(maps_), size=len(maps_))) for r in maps_[i]], "p")["auroc"] for _ in range(1000)]
    return [round(float(x), 3) for x in np.percentile(draws, [2.5, 97.5])]


def verdict(auroc: float, drives: int) -> str:
    if drives < MIN_DRIVES:
        return "TOO FEW DRIVES"
    return "GO ON" if auroc < LIMIT else "STOP"


def score() -> dict:
    import torch

    from openrealityview.worldmodel.checkpoint import load_policy

    torch.set_num_threads(6)
    files = [json.loads(f.read_text()) for f in sorted((OUT / "branch").glob("*.json"))]
    states = [r for f in files if f["same"] for r in f["rows"]]
    seeds = {r["seed"] for r in states}
    reference = [r for r in fit.training_table(PACK, branches.OUT) if r["seed"] in seeds]
    out = {"maps": len(finished()), "incident_drives": len(files), "exact_replays": len(seeds), "models": {}}
    for name, ck in MODELS.items():
        pl = load_policy(ck)._planner
        x, y = [dict(r) for r in states], [dict(r) for r in reference]
        predict(pl, x)
        gate.predict_branches(pl, y, PACK, "p")
        parts = {"planner_states": x, "p6v5_same_maps": y}
        parts.update({f"{k}_hard_brake_only": [r for r in v if r["action"] == "brake"] for k, v in list(parts.items())})
        out["models"][name] = {k: dict(gate.measures(v, "p"), interval=interval(v)) for k, v in parts.items()}
        if name == "wm_v3_s0":
            out["rows"] = x
        for k, m in out["models"][name].items():
            log(f"{name} {k:32s} AUROC {m['auroc']:.3f} {m['interval']} ({m['incidents']} incidents, {m['safe']} safe) | own course riskier "
                f"{m['own_riskier']}/{m['states']} | danger seen {m['seen']}/{m['seen_states']}")
    out["verdict"] = verdict(out["models"]["wm_v3_s0"]["planner_states"]["auroc"], len(seeds))
    (OUT / "step0.json").write_text(json.dumps(out, indent=1))
    log(f"V4 STEP 0: {out['verdict']} ({len(seeds)} drives, limit {LIMIT})")
    return out


def log(msg: str) -> None:
    print(f"[{time.strftime('%T')}] {msg}", flush=True)


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "record":
        return record(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["run", "status", "branch-one"])
    ap.add_argument("seed", type=int, nargs="?")
    ap.add_argument("--until", help="HH:MM; no new map is started in the last 5 minutes")
    args = ap.parse_args()
    if args.what == "branch-one":
        return branch_one(args.seed)
    done = finished()
    if args.what == "status":
        print(f"{len(done)} maps driven, {sum(map(usable, done.values()))} incident drives, next: {next_map()}")
        return 0
    deadline = None
    if args.until:
        end = dt.datetime.combine(dt.date.today(), dt.time.fromisoformat(args.until))
        deadline = (end if end > dt.datetime.now() else end + dt.timedelta(days=1)).timestamp()
    if drive(deadline):
        log("branches")
        branch()
        score()
        log("STEP0_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
