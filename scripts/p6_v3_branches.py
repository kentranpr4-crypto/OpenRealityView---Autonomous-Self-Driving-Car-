#!/usr/bin/env python3
"""Data p6v5 of docs/P6_V3_PLAN.md: replay a recorded p6v4 drive to shortly before its incident, then act differently and record it.

    .venv/bin/python scripts/p6_v3_branches.py replay [--render N] [--jobs 4]     # step 0: which drives repeat their incident?
    .venv/bin/python scripts/p6_v3_branches.py collect --split train [--branches 40] [--jobs 2]
    .venv/bin/python scripts/p6_v3_branches.py physics --split train --kind pre10 --action hard_brake   # no cameras, nothing written
    .venv/bin/python scripts/p6_v3_branches.py summary                            # what happened after each action
    (internal) ... worker replay|collect FILE

CPU and Intel iGPU only. Finished scenes are skipped, so it can be stopped and restarted. Every branch runs in a new engine, as in the
replay check. A branch keeps the split of its source map. After `collect`: p6_collect_metadrive.py --manifest-only, check_p6_dataset.py.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
SOURCE = REPO / "runs/p6/data/p6v4"
OUT = REPO / "runs/p6/data/p6v5"
WORK = REPO / "runs/p6/v3"
CONFIG = REPO / "configs/p6_metadrive_v4.yaml"
INCIDENTS = ("crash_vehicle", "crash_object", "out_of_road")
HOLD, TOTAL, LEAD_IN = 10, 20, 2  # steps the action is held, steps after the change of action, frames before it
MIN_STEPS = 20
NAV_TOLERANCE = 1e-6  # against the step 0 replay in a new engine, not against the recording: p6v4 ran 20 episodes per engine, and the
# engine's leftovers make later recorded episodes differ a little from a clean replay
MIN_FREE_GB = 5
CHUNK = 8  # branches per process (each process needs about 4.5 GB from the start: 2 at once on 15 GB; 3 once left 0.4 GB free)


def plan(steps: int, index: int) -> list:
    """[(step, kind, action)] for a drive whose incident ends it after ``steps`` steps; ``index`` rotates the second action."""
    out = []
    for k, back in enumerate((15, 10, 5)):
        out.append((steps - back, f"pre{back}", "hard_brake"))
        out.append((steps - back, f"pre{back}", ("gentle_brake", "brake_left", "brake_right")[(index + k) % 3]))
    out.append((steps - 10, "pre10", "expert"))
    if steps - 25 >= 10:
        out.append((10 + (7 * index) % (steps - 25 - 10 + 1), "calm", "hard_brake"))
    return out


def held_action(name: str, steer: float):
    """The action held for HOLD steps, given the steering at the change of action (+ is left, as in MetaDrive); None: the expert drives."""
    s = float(np.clip(steer, -1, 1))
    return {"hard_brake": (s, -1.0), "gentle_brake": (s, -0.3), "brake_left": (min(s + 0.3, 1.0), -0.5),
            "brake_right": (max(s - 0.3, -1.0), -0.5), "expert": None}[name]


def scene_id(source: str, step: int, action: str) -> str:
    return f"{source}_t{step:03d}_{action}"


def drives(split: str) -> list:
    """[{scene, seed, steps, reason}] of the p6v4 drives that end in an incident after at least MIN_STEPS steps."""
    out = []
    for f in sorted((SOURCE / "scenes").glob(f"p6_{split}_*/episode_done.json")):
        d = json.loads(f.read_text())
        if d["terminal_reason"] in INCIDENTS and d["n_frames"] >= MIN_STEPS:
            out.append({"scene": d["scene_id"], "split": split, "seed": d["seed"], "steps": d["n_frames"], "reason": d["terminal_reason"]})
    return out


def recording(scene: str) -> tuple:
    frames = sorted((SOURCE / "scenes" / scene / "frames").iterdir())
    actions = [json.loads((f / "targets/p6_step.json").read_text())["executed_action"] for f in frames]
    return np.array(actions, float), [np.array(json.loads((f / "nav.json").read_text())["nav"], float) for f in frames]


def env_config(split: str, render: bool) -> dict:
    from openrealityview.closed_loop.config import env_config_for, load_splits, load_yaml

    cfg = env_config_for(load_yaml(CONFIG), load_splits(CONFIG), split, max_steps=200, render=render)
    if render:
        cfg.update(render_backend="hardware", hardware_egl_vendor="mesa", require_renderer_regex="Intel")
    return cfg


def nav_error(obs, nav) -> float:
    return float(np.abs(np.asarray(obs.nav, float).reshape(-1) - nav).max())


def replay_one(job: dict) -> dict:
    from openrealityview.sim.metadrive_env import P6MetaDriveEnv

    actions, navs = recording(job["scene"])
    env, err, image, seen = P6MetaDriveEnv(env_config(job["split"], job["render"])), 0.0, [], []
    try:
        obs = env.reset(job["seed"])
        for t, a in enumerate(actions):
            err = max(err, nav_error(obs, navs[t]))
            seen.append(np.asarray(obs.nav, float).reshape(-1))
            if job["render"] and t >= len(actions) - 3:  # the same picture as the recorded one (JPEG)?
                import cv2

                ref = cv2.imread(str(SOURCE / "scenes" / job["scene"] / f"frames/{t:06d}/rgb/front.jpg"))[..., ::-1]
                image.append(float(np.abs(obs.images["front"].astype(int) - ref.astype(int)).mean()))
            obs, _, done, info = env.step(a)
            if done:
                break
        end, reason = t + 1, info["terminal_reason"]
    finally:
        env.close()
    if not job["render"]:
        (WORK / "replay_nav").mkdir(exist_ok=True)
        np.save(WORK / "replay_nav" / f"{job['scene']}.npy", np.stack(seen))
    return dict(job, replay_steps=end, replay_reason=reason, nav_error=err, image_error=max(image, default=None),
                same=bool(end == job["steps"] and reason == job["reason"]))


def collect_one(job: dict, state: dict) -> dict:
    from p6_collect_metadrive import _discard_scene, _renderer_problem

    from openrealityview.geometry.warp import BevGridSpec
    from openrealityview.sim.metadrive_env import P6MetaDriveEnv
    from openrealityview.sim.writer import P6EpisodeWriter, scene_is_complete, scene_metadata

    render = job.get("render", True)
    out = Path(job["out"])
    sid = scene_id(job["scene"], job["t"], job["action"])
    if render and scene_is_complete(out / "scenes" / sid, sid, job["split"], job["seed"]):
        return {"scene_id": sid, "status": "exists"}
    if render and shutil.disk_usage(out).free < MIN_FREE_GB * 2**30:
        raise SystemExit(f"STOP: less than {MIN_FREE_GB} GB free")
    if job["scene"] not in state:
        state[job["scene"]] = recording(job["scene"])[0], np.load(WORK / "replay_nav" / f"{job['scene']}.npy")
    actions, navs = state[job["scene"]]
    t0, t_change, err = time.time(), job["t"], 0.0
    env = P6MetaDriveEnv(env_config(job["split"], render))
    try:
        obs = env.reset(job["seed"])
        t_reset = time.time() - t0
        problem = _renderer_problem(env) if render else None
        if problem:
            raise SystemExit(f"renderer refused: {problem}")
        writer = P6EpisodeWriter(out, BevGridSpec.from_yaml(REPO / "configs/bev.yaml"), env.rig)
        own = job["action"] == "own_course"  # v4: the recorded drive itself, up to its incident
        held = None if own else held_action(job["action"], actions[t_change][0])
        scene_dir, reason, within, info, done = None, "branch_end", None, {}, False
        for t in range(job["steps"] if own else t_change + TOTAL):
            before = own or t < t_change
            if own or t <= t_change:
                err = max(err, nav_error(obs, navs[t]))
                if err > NAV_TOLERANCE:
                    if scene_dir is not None:
                        _discard_scene(out, scene_dir)
                    return {"scene_id": sid, "status": "dropped", "nav_error": err, "wall_s": time.time() - t0}
            hold = held is not None and t_change <= t < t_change + HOLD
            a = actions[t] if before else np.array(held) if hold else env.expert_action()
            if render and t == max(0, t_change - LEAD_IN):
                scene_dir = writer.begin(scene_metadata(sid, job["split"], job["seed"], env.cfg.map, env.dt, env.render_method), first_frame=t)
            nxt, sup, done, info = env.step(a)
            if scene_dir is not None:
                writer.frame(obs, sup, env.dt, 0.0, hold)
            obs = nxt
            if done:
                reason = info["terminal_reason"]
                within = t - t_change + 1
                break
        if own and (reason, within) != (job["reason"], job["steps"] - t_change):
            if scene_dir is not None:
                _discard_scene(out, scene_dir)
            return {"scene_id": sid, "status": "dropped", "nav_error": err, "wall_s": time.time() - t0}
        incident = reason in INCIDENTS
        row = {"scene_id": sid, "status": "written", "source": job["scene"], "split": job["split"], "seed": job["seed"], "t": t_change,
               "kind": job["kind"], "action": job["action"], "frames": writer.n_frames if render else 0, "reason": reason, "steps_after_change": within,
               "incident_2s": bool(incident and within <= HOLD), "incident": incident, "nav_error": err, "source_reason": job["reason"],
               "reset_s": round(t_reset, 2), "wall_s": round(time.time() - t0, 2),
               "rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)}
        if render:
            writer.finish_scene({"split": job["split"], "seed": job["seed"], "terminal_reason": reason, "route_completion": float(info["route_completion"]),
                                 "render_backend": env.render_backend, "gl_renderer": env.gl_renderer, "render_method": env.render_method,
                                 "msaa_samples": int(env.cfg.msaa_samples), "renderer_mismatch": False, "branch": row})
        return row
    finally:
        env.close()


def worker(kind: str, path: str) -> int:
    sys.path.insert(0, str(REPO / "scripts"))
    state: dict = {}
    for job in json.loads(Path(path).read_text()):
        print("ROW " + json.dumps(replay_one(job) if kind == "replay" else collect_one(job, state)), flush=True)
    return 0


def run(kind: str, jobs: list, processes: int, chunk: int, script: str = __file__, work: Path = WORK) -> list:
    """Run the jobs in worker processes of ``chunk`` jobs each; returns their rows. A failed worker is reported, not hidden."""
    tmp = work / "jobs"
    tmp.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="2", CUDA_VISIBLE_DEVICES="")

    def one(i):
        f = tmp / f"{kind}_{i:04d}.json"
        f.write_text(json.dumps(jobs[i:i + chunk]))
        p = subprocess.run([sys.executable, script, "worker", kind, str(f)], cwd=REPO, env=env, capture_output=True, text=True)
        (tmp / f"{kind}_{i:04d}.log").write_text(p.stdout + p.stderr)
        rows = [json.loads(line[4:]) for line in p.stdout.splitlines() if line.startswith("ROW ")]
        print(f"[{time.strftime('%T')}] {kind} {i + len(rows)}/{len(jobs)}" + ("" if p.returncode == 0 else f" FAILED (exit {p.returncode}), see {f.with_suffix('.log')}"), flush=True)
        return rows, p.returncode

    with ThreadPoolExecutor(processes) as ex:
        done = list(ex.map(one, range(0, len(jobs), chunk)))
    if any(rc for _, rc in done):
        print("WARNING: at least one worker failed; its remaining jobs were not run", flush=True)
    return [r for rows, _ in done for r in rows]


def replay(args) -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    jobs = [dict(d, render=False) for s in ("train", "val") for d in drives(s)]
    if args.render:
        jobs = [dict(jobs[int(i)], render=True) for i in np.linspace(0, len(jobs) - 1, args.render)]
    rows = run("replay", jobs, args.jobs, 5)
    (WORK / ("replay_cameras.json" if args.render else "replay.json")).write_text(json.dumps(rows, indent=1))
    for s in ("train", "val"):
        x = [r for r in rows if r["split"] == s]
        ok = [r for r in x if r["same"]]
        print(f"{s}: {len(ok)} of {len(x)} drives repeat their incident at the same step; largest nav difference among them "
              f"{max((r['nav_error'] for r in ok), default=0):.3g}")
    if args.render:
        print("largest mean front-image difference to the recorded JPEG (grey levels):", max(r["image_error"] for r in rows))
    return 0 if len(rows) == len(jobs) else 1


def branch_jobs(split: str) -> list:
    good = [r for r in json.loads((WORK / "replay.json").read_text()) if r["same"] and r["split"] == split]
    return [{**{k: r[k] for k in ("scene", "split", "seed", "steps", "reason")}, "t": t, "kind": kind, "action": a, "out": str(OUT)}
            for i, r in enumerate(good) for t, kind, a in plan(r["steps"], i)]


def sample(jobs: list, n: int) -> list:
    """n jobs that cover every (kind, action) in turn, each time from a random drive (fixed seed). Even spacing would skip whole kinds."""
    rng, groups = np.random.default_rng(0), defaultdict(list)
    for i in rng.permutation(len(jobs)):
        groups[(jobs[i]["kind"], jobs[i]["action"])].append(jobs[i])
    order = [g[k] for k in range(max(map(len, groups.values()))) for _, g in sorted(groups.items()) if k < len(g)]
    return order[:n]


def physics(args) -> int:
    jobs = [dict(j, render=False) for j in branch_jobs(args.split) if j["kind"] == args.kind and j["action"] == args.action]
    rows = run("collect", jobs, args.jobs, 10)
    x = [r for r in rows if r["status"] == "written"]
    name = f"physics_{args.split}_{args.kind}_{args.action}.json"
    (WORK / name).write_text(json.dumps(rows, indent=1))
    print(f"{args.split} {args.kind} {args.action}: {len(x)} of {len(jobs)} branches; no incident within 2 s: "
          f"{np.mean([not r['incident_2s'] for r in x]):.3f}, within 4 s: {np.mean([not r['incident'] for r in x]):.3f}")
    return 0 if len(x) == len(jobs) else 1


def collect(args) -> int:
    jobs = branch_jobs(args.split)
    print(f"{args.split}: {len(jobs)} branches planned")
    if args.branches:
        jobs = sample(jobs, args.branches)
    (OUT / "scenes").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = run("collect", jobs, args.jobs, CHUNK)
    n = defaultdict(int)
    for r in rows:
        n[r["status"]] += 1
    print(f"{dict(n)} in {time.time() - t0:.0f} s with {args.jobs} processes")
    return 0 if len(rows) == len(jobs) else 1


def summary(_args) -> int:
    rows = [json.loads(f.read_text())["branch"] for f in sorted((OUT / "scenes").glob("*/episode_done.json"))]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["split"], r["kind"], r["action"])].append(r)
    for k, x in sorted(groups.items()):
        print(f"{k[0]:6s}{k[1]:6s}{k[2]:13s} n={len(x):4d}  incident within 2 s {np.mean([r['incident_2s'] for r in x]):.2f}, "
              f"within 4 s {np.mean([r['incident'] for r in x]):.2f}")
    if rows:
        print(f"{len(rows)} branches, {sum(r['frames'] for r in rows)} frames, median {np.median([r['wall_s'] for r in rows]):.1f} s each "
              f"(reset {np.median([r['reset_s'] for r in rows]):.1f} s), peak memory {max(r['rss_mb'] for r in rows)} MB, largest nav error {max(r['nav_error'] for r in rows):.3g}")
    return 0


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "worker":
        return worker(sys.argv[2], sys.argv[3])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("replay")
    p.add_argument("--render", type=int, default=0, help="replay only this many drives, with cameras, and compare the pictures")
    p.add_argument("--jobs", type=int, default=4)
    p = sub.add_parser("collect")
    p.add_argument("--split", choices=("train", "val"), required=True)
    p.add_argument("--branches", type=int, default=0, help="only this many, spread over the plan")
    p.add_argument("--jobs", type=int, default=2)
    p = sub.add_parser("physics")
    p.add_argument("--split", choices=("train", "val"), default="train")
    p.add_argument("--kind", default="pre10")
    p.add_argument("--action", default="hard_brake")
    p.add_argument("--jobs", type=int, default=6)
    sub.add_parser("summary")
    args = ap.parse_args()
    return {"replay": replay, "collect": collect, "physics": physics, "summary": summary}[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
