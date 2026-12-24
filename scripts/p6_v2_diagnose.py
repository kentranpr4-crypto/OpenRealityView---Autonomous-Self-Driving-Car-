#!/usr/bin/env python3
"""Why does the v2 planner have incidents? Post-hoc diagnosis on VALIDATION maps (after gate 3 failed). Not a gate, not a result.

    .venv/bin/python scripts/p6_v2_diagnose.py drive            # approved GPU eval; one process per map, finished maps are skipped
    .venv-cuda/bin/python scripts/p6_v2_diagnose.py analyze     # CPU: what the planner predicted before each incident
    .venv/bin/python scripts/p6_v2_diagnose.py branch            # CPU, no rendering: brake for real at recorded states
    .venv-cuda/bin/python scripts/p6_v2_diagnose.py compare     # CPU: predicted incident probability of braking against `branch`
    .venv/bin/python scripts/p6_v2_diagnose.py data             # how often the training data brakes hard, and what follows
    (internal) ... record <eval arguments>                      # the closed-loop script with the planner's inputs recorded
    (internal) ... branch-one <run> <seed>

`drive` repeats maps of gates 2 and 3 with the same planner and stores, per step, the encoder tokens, nav, executed action and
chosen plan. `analyze` recomputes the predicted terms of the chosen plan, of the actions that were really executed, and of full
braking, for the last 10 steps before the incident. The `x10` runs repeat the same maps with ten times the incident weights.
`branch` replays the recorded actions in the simulator up to a step, then holds a fixed action for the 10 steps of the plan. It uses
simulator truth to judge the model, never as a model input. An incident after those 10 steps is not counted.
The maps are chosen because v2 failed on them, so incident counts here are biased and only compare runs on the same maps.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "runs/p6/v2/diagnose"
SEEN = 0.3  # the threshold of gate 1c


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def crash_maps(gate: str, setting: str) -> list:
    out = []
    for f in sorted((REPO / f"runs/p6/v2/drive/{gate}/{setting}/episodes").glob("*.json")):
        e = json.loads(f.read_text())
        if e["collision"] or e["offroad"]:
            out.append(int(e["seed"]))
    return out


def jobs() -> list:
    """(run name, w_prior, incident weight, seeds)"""
    tied, pure = crash_maps("gate3", "wm_p10_u0"), list(range(1000, 1008))
    return [("p10", 10.0, 1.0, tied), ("p0", 0.0, 1.0, pure), ("p10_x10", 10.0, 10.0, tied), ("p0_x10", 0.0, 10.0, pure)]


def record(argv: list) -> int:
    """scripts/p6_closed_loop_eval.py with WorldModelPlanner recording its inputs and plans to $P6_RECORD (one episode)."""
    sys.path.insert(0, str(REPO / "src"))
    from openrealityview.worldmodel.planner import WorldModelPlanner

    rows = {"tokens": [], "nav": [], "action": [], "plan": []}
    tokens_of, act = WorldModelPlanner._tokens, WorldModelPlanner.act

    def _tokens(self, obs):
        t = tokens_of(self, obs)
        rows["tokens"].append(t.detach().cpu().numpy().astype(np.float16))
        return t

    def _act(self, obs, nav):
        a, info = act(self, obs, nav)
        rows["nav"].append(np.asarray(nav, np.float32).reshape(-1))
        rows["action"].append(np.asarray(a, np.float32))
        rows["plan"].append(info["best_plan"].cpu().numpy().astype(np.float32))
        return a, info

    WorldModelPlanner._tokens, WorldModelPlanner.act = _tokens, _act
    rc = _load("p6_closed_loop_eval").main(argv)
    if rc == 0 and rows["action"]:
        np.savez(os.environ["P6_RECORD"], **{k: np.stack(v) for k, v in rows.items()})
    return rc


def drive() -> int:
    d = _load("p6_v2_drive")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", ORV_GPU_APPROVAL_FILE=str(d.APPROVAL), OMP_NUM_THREADS="4",
               ORV_GPU_APPROVAL_TOKEN=json.loads(d.APPROVAL.read_text())["token"])
    for name, w_prior, w_inc, seeds in jobs():
        for seed in seeds:
            out = OUT / name
            rec = out / f"record_{seed}.npz"
            if rec.is_file():
                continue
            left = d.cap_seconds_left(json.loads(d.APPROVAL.read_text()), d.LEDGER)
            if left < 1200:
                print("STOP: fewer than 20 approved p6_eval GPU minutes are left", flush=True)
                return 3
            cmd = d.command((w_prior, 0.0), {"seed_start": seed}, 1, out)
            cmd = [cmd[0], __file__, "record", *cmd[2:], "--planner-override", f"w_collision={w_inc:g}",
                   "--planner-override", f"w_offroad={w_inc:g}"]
            cmd.remove("--no-store-steps")
            out.mkdir(parents=True, exist_ok=True)
            for old in (out / "episodes").glob(f"*_{seed}_*.json"):  # an episode without its record is repeated
                old.unlink()
            t0 = time.time()
            with (out / "log.txt").open("a") as fh:
                rc = subprocess.run(cmd, cwd=REPO, env=dict(env, P6_RECORD=str(rec)), stdout=fh, stderr=subprocess.STDOUT).returncode
            with d.LEDGER.open("a") as fh:
                fh.write(f"p6_eval\tdiagnose_{name}_{seed}\t{int(t0)}\t{int(time.time() - t0)}\n")
            if rc != 0 or not rec.is_file():
                print(f"{name} {seed} failed (exit {rc}): see {out / 'log.txt'}", flush=True)
                return 1
            e = json.loads(next((out / "episodes").glob(f"*_{seed}_*.json")).read_text())
            print(f"[{time.strftime('%T')}] {name} {seed}: {e['termination']} steps {e['steps']} route {e['route_completion']:.3f}", flush=True)
    print("DIAGNOSE_DRIVE_DONE", flush=True)
    return 0


def classify(plan: float, executed: float, brake: float, seen: float = SEEN) -> str:
    """Highest predicted incident probability in the steps before an incident, for the chosen plan, the executed actions, braking."""
    if plan >= seen:
        return "accepted" if brake < seen else "brake_also_high"  # `branch` tells whether braking really was unsafe
    return "plan_optimistic" if executed >= seen else "unseen"


def analyze() -> int:
    import torch

    sys.path.insert(0, str(REPO / "src"))
    from openrealityview.worldmodel.checkpoint import load_policy

    torch.set_num_threads(6)
    pol = load_policy(REPO / "runs/p6/v2/runs/wm_v2_s0/checkpoints/best.pt")
    pl = pol._planner
    H, h = pl.cem.horizon, pl.world_model.history
    disc = 0.95 ** np.arange(H)
    result = {}

    @torch.no_grad()
    def terms(z_hist, nav, plans):
        n = len(plans)
        a, nv = torch.from_numpy(np.stack(plans)), torch.from_numpy(nav).reshape(1, 1, -1).expand(n, H, -1)
        z = pl.world_model.rollout(z_hist.expand(n, -1, -1, -1), a, nv)
        o = pl.heads(z.flatten(0, 1), nv.reshape(n * H, -1))
        return [x.numpy() for x in pl.cost.step_terms(*(o[k].reshape(n, H) for k in ("collision_logit", "offroad_logit", "progress")))]

    for name, *_ in jobs():
        eps = []
        for f in sorted((OUT / name).glob("record_*.npz")):
            seed = int(f.stem.split("_")[1])
            e = json.loads(next((OUT / name / "episodes").glob(f"*_{seed}_*.json")).read_text())
            r = np.load(f)
            T = len(r["action"])
            with torch.no_grad():
                z = pl.world_model.latent(torch.from_numpy(r["tokens"].astype(np.float32)))
            kind = "collision" if e["collision"] else "offroad" if e["offroad"] else None
            rows = []
            for t in range(max(0, T - H), T) if kind else range(5, T, 5):  # with an incident: its last H steps
                hist = torch.stack([z[max(0, t - k)] for k in range(h - 1, -1, -1)]).unsqueeze(0)
                ex = r["action"][t:t + H]
                ex = np.concatenate([ex, np.repeat(ex[-1:], H - len(ex), 0)])
                c, o, p = terms(hist, r["nav"][t], [r["plan"][t], ex, np.tile(np.float32([0, -1]), (H, 1))])
                bad = np.maximum(c, o)
                real = float(sum(r["nav"][t:t + H, -1]) * 0.2) if t + H <= T else None  # metres driven, from the ego speed
                rows.append({"to_end": T - t, "speed": float(r["nav"][t, -1]), "throttle": float(r["action"][t, 1]),
                             "p": bad.max(1).tolist(), "progress": p.sum(1).tolist(), "driven": real,
                             "cost_incident": (np.minimum(c + o, 2) @ disc).tolist(), "cost_progress": (0.5 * p @ disc).tolist()})
            rec = {"seed": seed, "incident": kind, "steps": T, "route": e["route_completion"], "rows": rows}
            if kind:
                early = [x for x in rows if x["to_end"] >= 3] or rows  # the last two steps are too late to act
                rec["p_max_3_to_10"] = [max(x["p"][i] for x in early) for i in range(3)]
                rec["class"] = classify(*rec["p_max_3_to_10"])
            eps.append(rec)
        if not eps:
            continue
        inc = [x for x in eps if x["incident"]]
        result[name] = {"episodes": eps, "n": len(eps), "incidents": len(inc),
                        "classes": {k: sum(x["class"] == k for x in inc) for k in ("accepted", "brake_also_high", "plan_optimistic", "unseen")}}
        print(f"\n{name}: {len(inc)} incidents on {len(eps)} maps {result[name]['classes']}")
        for x in eps:
            if x["incident"]:
                print(f"  {x['seed']} {x['incident']:9s} step {x['steps']:3d} | P plan {x['p_max_3_to_10'][0]:.2f} executed "
                      f"{x['p_max_3_to_10'][1]:.2f} braking {x['p_max_3_to_10'][2]:.2f} | speed {x['rows'][0]['speed']:4.1f} m/s | {x['class']}")
    (OUT / "analysis.json").write_text(json.dumps(result, indent=1))
    return 0


BRANCHES = ("brake", "brake_steer", "mild")
BRANCH_RUNS = ("p10", "p0")
INCIDENTS = ("crash_vehicle", "crash_object", "out_of_road")


def branch_action(name: str, steer: float) -> tuple:
    return {"brake": (0.0, -1.0), "brake_steer": (float(steer), -1.0), "mild": (0.0, -0.3)}[name]


def branch_steps(steps: int, incident: bool) -> dict:
    """{step: kind}: four steps spread over the part that stays free of incidents for 2 s, and 15, 10, 5 steps before an incident."""
    calm = range(10, steps - 25 if incident else steps - 12)
    out = {calm[int(i)]: "safe" for i in np.linspace(0, len(calm) - 1, 4)} if len(calm) >= 4 else {}
    if incident:
        out.update({steps - k: f"pre{k}" for k in (15, 10, 5) if steps > k})
    return out


def branch_one(name: str, seed: int) -> int:
    sys.path.insert(0, str(REPO / "src"))
    from openrealityview.closed_loop.harness import _termination_from_supervision
    from openrealityview.sim.metadrive_env import P6MetaDriveEnv

    e = json.loads(next((OUT / name / "episodes").glob(f"*_{seed}_*.json")).read_text())
    r = np.load(OUT / name / f"record_{seed}.npz")
    cfg, actions = dict(e["env_config"], render=False), r["action"].astype(float)

    def nav(obs):
        return np.asarray(obs["nav"] if isinstance(obs, dict) else obs.nav, float).reshape(-1)

    def run(t0, action):
        """Recorded actions for t0 steps, then ``action`` for 10. nav_error: largest difference to the recorded nav."""
        env = P6MetaDriveEnv(cfg)  # a new engine per branch, like --fresh-env-per-episode
        try:
            obs, err = env.reset(seed), 0.0
            for t in range(t0):
                err = max(err, float(np.abs(nav(obs) - r["nav"][t]).max()))
                obs, sup, done, _ = env.step(actions[t])
                if done:
                    return {"result": _termination_from_supervision(sup), "k": t + 1, "nav_error": err}
            for k in range(10 if action is not None else 0):
                obs, sup, done, _ = env.step(np.array(action))
                if done:
                    return {"result": _termination_from_supervision(sup), "k": k + 1, "nav_error": err}
            return {"result": "none", "k": t0 if action is None else 10, "nav_error": err}
        finally:
            env.close()

    rows = [{"kind": "replay", **run(len(actions), None)}]
    for t, kind in sorted(branch_steps(len(actions), e["collision"] or e["offroad"]).items()):
        for b in BRANCHES:
            rows.append({"kind": kind, "t": t, "action": b, **run(t, branch_action(b, actions[t, 0]))})
    (OUT / "branch").mkdir(exist_ok=True)
    (OUT / "branch" / f"{name}_{seed}.json").write_text(json.dumps(
        {"run": name, "seed": seed, "steps": len(actions), "termination": e["termination"], "rows": rows}, indent=1))
    return 0


def branch() -> int:
    from concurrent.futures import ThreadPoolExecutor

    todo = [(n, int(f.stem.split("_")[1])) for n in BRANCH_RUNS for f in sorted((OUT / n).glob("record_*.npz"))]
    env = dict(os.environ, OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    with ThreadPoolExecutor(6) as ex:
        rcs = list(ex.map(lambda j: subprocess.run([sys.executable, __file__, "branch-one", j[0], str(j[1])], cwd=REPO, env=env,
                                                   capture_output=True).returncode, todo))
    failed = [j for j, rc in zip(todo, rcs) if rc]
    print(f"{len(todo) - len(failed)} drives branched, failed: {failed}")
    return 1 if failed else 0


def auroc(positive, negative) -> float:
    a, b = np.asarray(positive, float)[:, None], np.asarray(negative, float)[None, :]
    return float((a > b).mean() + 0.5 * (a == b).mean())


def ranking(rows: list, key: str) -> dict:
    """Does the model order the choices right? Unlike the probabilities, this does not depend on a common shift of the logits (class
    weights, incident sampling). States 2 s and 1 s before an incident; choices: the own course (it did end in the incident), hard
    braking, gentle braking. own_riskier: 2 s before, states where hard braking was safe and the own course was scored riskier."""
    near = [b for b in rows if b["kind"] in ("pre10", "pre5") and b["action"] != "brake_steer"]
    pos = list({(b["run"], b["seed"], b["kind"]): b[key]["p"][2] for b in near}.values())
    pos += [b[key]["p"][0] for b in near if b["result"] in INCIDENTS]
    neg = [b[key]["p"][0] for b in near if b["result"] not in INCIDENTS]
    safe = [b[key]["p"] for b in near if b["kind"] == "pre10" and b["action"] == "brake" and b["result"] not in INCIDENTS]
    return {"auroc": auroc(pos, neg), "incidents": len(pos), "safe": len(neg), "own_riskier": sum(p[2] > p[0] for p in safe), "states": len(safe)}


def predict(pl, z_hist, nav, plans) -> dict:
    """Predicted terms of ``plans`` (n, 10, 2) from one state (z_hist: (1, history, ...) latents; nav: the current nav, held)."""
    import torch

    n, a = len(plans), torch.from_numpy(np.asarray(plans, np.float32))
    nv = torch.from_numpy(np.asarray(nav, np.float32)).reshape(1, -1)
    nvs = nv.unsqueeze(1).expand(n, 10, -1)
    with torch.no_grad():
        roll = pl.world_model.rollout(z_hist.expand(n, -1, -1, -1), a, nvs)
        o = pl.heads(roll.flatten(0, 1), nvs.reshape(n * 10, -1))
        c, f, p = (x.numpy() for x in pl.cost.step_terms(*(o[k].reshape(n, 10) for k in ("collision_logit", "offroad_logit", "progress"))))
        gap = pl.cost.prior_gap(z_hist, roll, nv, a).numpy()
    gamma = 0.95 ** np.arange(10)
    return {"p": np.maximum(c, f).max(1).tolist(), "incident_cost": ((c + f) @ gamma).tolist(),
            "progress_cost": (-0.5 * p @ gamma).tolist(), "prior_gap": gap.tolist()}


def logged(actions, t: int) -> np.ndarray:
    """The 10 recorded actions from step t; the last one is repeated when the drive ends earlier."""
    x = np.asarray(actions, np.float32)[t:t + 10]
    return np.concatenate([x, np.repeat(x[-1:], 10 - len(x), 0)])


def predict_drives(pl, rows: list, key: str) -> None:
    """Adds row[key] = predictions of (branch action, chosen plan, own course) to the rows of ``branch``."""
    import torch

    wm, latents = pl.world_model, {}
    for b in rows:
        d = (b["run"], b["seed"])
        if d not in latents:
            r = np.load(OUT / d[0] / f"record_{d[1]}.npz")
            with torch.no_grad():
                latents[d] = wm.latent(torch.from_numpy(r["tokens"].astype(np.float32))), r["nav"], r["action"], r["plan"]
        z, nav, act, plan = latents[d]
        t = b["t"]
        hist = torch.stack([z[max(0, t - k)] for k in range(wm.history - 1, -1, -1)]).unsqueeze(0)
        b[key] = predict(pl, hist, nav[t], [np.tile(np.float32(branch_action(b["action"], act[t, 0])), (10, 1)), plan[t], logged(act, t)])


def branch_rows() -> tuple:
    files = [json.loads(f.read_text()) for f in sorted((OUT / "branch").glob("*.json"))]
    return files, [dict(r, run=f["run"], seed=f["seed"]) for f in files for r in f["rows"][1:]]


def compare() -> int:
    import torch

    sys.path.insert(0, str(REPO / "src"))
    from openrealityview.worldmodel.checkpoint import load_policy

    torch.set_num_threads(6)
    files, rows = branch_rows()
    replays = [(f, f["rows"][0]) for f in files]
    exact = sum(r["nav_error"] == 0 and r["k"] == f["steps"] and r["result"] in (f["termination"], "none") for f, r in replays)
    print(f"replay identical to the recorded drive: {exact} of {len(files)}")
    gamma = 0.95 ** np.arange(10)
    for s in range(3):
        predict_drives(load_policy(REPO / f"runs/p6/v2/runs/wm_v2_s{s}/checkpoints/best.pt")._planner, rows, f"s{s}")
    table = []
    for run in BRANCH_RUNS:
        for kind in ("safe", "pre15", "pre10", "pre5"):
            for a in BRANCHES:
                x = [b for b in rows if (b["run"], b["kind"], b["action"]) == (run, kind, a)]
                if not x:
                    continue
                p = np.array([[b[f"s{s}"]["p"][0] for s in range(3)] for b in x])
                own = np.array([b["s0"]["p"][2] for b in x])
                row = {"run": run, "kind": kind, "action": a, "n": len(x), "real": float(np.mean([b["result"] in INCIDENTS for b in x])),
                       "predicted_s0_s1_s2": p.mean(0).tolist(), "executed_predicted_s0": float(own.mean()),
                       "executed_seen_s0": int((own >= SEEN).sum())}
                if run == "p10" and kind != "safe":  # would braking win at w_prior 10, among the branches that really were safe
                    ok = [b["s0"] for b in x if b["result"] not in INCIDENTS]
                    rest = [q["progress_cost"][0] - q["progress_cost"][1] + 10 * (q["prior_gap"][0] - q["prior_gap"][1]) for q in ok]
                    model = [q["incident_cost"][0] - q["incident_cost"][1] for q in ok]
                    row["safe_branches"] = len(ok)
                    row["chosen"] = {f"model_w{w}": int(sum(w * m + r < 0 for m, r in zip(model, rest))) for w in (1, 10)}
                    row["chosen"] |= {f"truth_w{w}": int(sum(r - w * gamma.sum() < 0 for r in rest)) for w in (1, 10)}
                table.append(row)
                print(f"{run:4s}{kind:6s}{a:12s} n={len(x):2d} real {row['real']:.2f} predicted "
                      + " ".join(f"{v:.2f}" for v in row["predicted_s0_s1_s2"])
                      + f" | own course {row['executed_predicted_s0']:.2f}, seen {row['executed_seen_s0']} | {row.get('chosen', '')}")
    order = {f"s{s}": ranking(rows, f"s{s}") for s in range(3)}
    for s, o in order.items():
        print(f"ranking {s}: AUROC {o['auroc']:.2f} ({o['incidents']} incidents, {o['safe']} safe) | 2 s before, own course scored riskier "
              f"than hard braking: {o['own_riskier']} of {o['states']}")
    (OUT / "branch_compare.json").write_text(json.dumps({"ranking": order, "exact_replays": exact, "drives": len(files), "table": table, "rows": rows}, indent=1))
    return 0


def data(pack: str = "/media/dinh_tran/New Volume/OpenRealityView_p6/pack_v2") -> int:
    s, scenes = np.load(f"{pack}/steps.npz"), json.loads(Path(pack, "pack.json").read_text())["scenes"]
    ex, inc, speed = s["executed"][:, 1], s["crash"] | s["offroad"], s["nav"][:, -1]
    rows = []
    for c in (c for c in scenes.values() if c["split"] == "train"):
        i = inc[c["start"]:c["stop"]]
        n = c["stop"] - c["start"]
        first = int(np.argmax(i)) if i.any() else n + 100
        rows += [(ex[c["start"] + t:c["start"] + t + 5].mean(), first - t <= 10, speed[c["start"] + t]) for t in range(min(first, n - 4))]
    w, bad, v = map(np.array, zip(*rows))
    hard = (w < -0.8) & (v >= 5)
    out = {"windows": len(w), "incident_rate": float(bad.mean()), "hard_brake_from_5mps": int(hard.sum()), "hard_brake_incident_rate": float(bad[hard].mean())}
    print(out)
    (OUT / "data.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "record":
        raise SystemExit(record(sys.argv[2:]))
    if stage == "branch-one":
        raise SystemExit(branch_one(sys.argv[2], int(sys.argv[3])))
    stages = {"drive": drive, "analyze": analyze, "branch": branch, "compare": compare, "data": data}
    if stage not in stages:
        print(__doc__)
        raise SystemExit(2)
    raise SystemExit(stages[stage]())
