#!/usr/bin/env python3
"""Physics-only pilot of a collection config: how do its episodes end, and which actions do they cover? (no rendering)

Runs the expert with the config's noise on --episodes map seeds of the train split and reports terminal reasons, episode
length, and the share of 10-step windows with the throttle above 0.8. Nothing is written except --out (JSON).

    .venv/bin/python scripts/p6_noise_pilot.py --config configs/p6_metadrive_v4.yaml --episodes 40 --procs 5
"""

from __future__ import annotations

import argparse
import collections
import json
import multiprocessing as mp
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def run(job):
    import numpy as np
    import yaml

    from openrealityview.sim.expert import ExecutedActionSampler, ManeuverActionSampler, ManeuverConfig, P6NoiseConfig
    from openrealityview.sim.metadrive_env import P6MetaDriveEnv

    path, seeds, sigma, density = job
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    env_cfg = dict(cfg["env"], **cfg["splits"]["train"].get("env", {}), render=False)
    env_cfg["rig_yaml"] = str(REPO / env_cfg["rig_yaml"])
    if density is not None:
        env_cfg["traffic_density"] = density
    n = dict(cfg["noise"])
    man = ManeuverConfig.from_mapping(n.pop("maneuvers", None))
    if sigma is not None:
        n["sigma"] = sigma
    noise = P6NoiseConfig(**n)
    out = []
    for seed in seeds:
        env = P6MetaDriveEnv(env_cfg)
        env.reset(seed)
        ep = 10_007 * (seed + 1)
        s = (ManeuverActionSampler(noise, man, ep, env.cfg.max_steps) if man
             else ExecutedActionSampler(noise, ep, env.cfg.max_steps))
        acts, off, done, info, t = [], 0, False, {}, 0
        while not done:
            a, _, in_burst = s(t, env.expert_action())
            _, _, done, info = env.step(a)
            acts.append(a)
            off += in_burst
            t += 1
        env.close()
        thr = np.array(acts)[:, 1]
        win = [bool((thr[i:i + 10] > 0.8).all()) for i in range(len(thr) - 9)]
        out.append(dict(seed=seed, steps=t, end=info["terminal_reason"], maneuver_steps=int(off), windows=len(win),
                        full_throttle_windows=sum(win)))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--sigma", type=float, default=None, help="override noise.sigma")
    ap.add_argument("--traffic-density", type=float, default=None)
    ap.add_argument("--procs", type=int, default=5)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    import yaml

    lo = int(yaml.safe_load(args.config.read_text(encoding="utf-8"))["splits"]["train"]["seeds"][0])
    seeds = list(range(lo, lo + args.episodes))
    jobs = [(str(args.config), seeds[i::args.procs], args.sigma, args.traffic_density) for i in range(args.procs)]
    with mp.get_context("spawn").Pool(args.procs) as pool:
        rows = sorted((r for part in pool.map(run, jobs) for r in part), key=lambda r: r["seed"])
    n = len(rows)
    res = {"config": str(args.config), "sigma": args.sigma, "traffic_density": args.traffic_density, "episodes": n,
           "ends": dict(collections.Counter(r["end"] for r in rows)),
           "steps_mean": sum(r["steps"] for r in rows) / n,
           "maneuver_step_frac": sum(r["maneuver_steps"] for r in rows) / sum(r["steps"] for r in rows),
           "full_throttle_10step_windows": sum(r["full_throttle_windows"] for r in rows) / max(1, sum(r["windows"] for r in rows))}
    print("RESULT " + json.dumps(res))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(res, rows=rows), indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
