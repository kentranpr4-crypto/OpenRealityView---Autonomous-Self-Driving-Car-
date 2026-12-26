#!/usr/bin/env python3
"""Offline action sensitivity of a P6 world model on VAL states (CPU): roll out H steps with a fixed throttle.

Uses the planner's own path: history latents, constant nav, WorldModel.rollout, CostHeads. Straight steering (0).
Writes JSON: per throttle the mean predicted progress (m/step), collision and off-road probability, planner cost terms;
per state the cost-optimal throttle; and the recorded progress of the same windows as a reference."""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
from p6_offline_eval import load_offline_checkpoint, make_dataset  # noqa: E402

p = argparse.ArgumentParser(); p.add_argument("--checkpoint", type=Path, required=True)
p.add_argument("--cache", type=Path, required=True); p.add_argument("--data", type=Path, required=True)
p.add_argument("--states", type=int, default=200); p.add_argument("--horizon", type=int, default=10)
p.add_argument("--throttles", type=float, nargs="+", default=[-1.0, -0.5, 0.0, 0.5, 1.0])
p.add_argument("--out", type=Path, required=True); a = p.parse_args()
torch.set_num_threads(8)
ck = load_offline_checkpoint(a.checkpoint); sy = ck["module"]; cfg = ck["cfg"]; pl = cfg["planner"]; h = sy.h; H = a.horizon
ds = make_dataset(a.cache, a.data, "val", cfg, horizon=H)
idx = np.unique(np.linspace(0, len(ds) - 1, a.states).round().astype(int))
B = [ds[int(i)] for i in idx]
g = lambda k: torch.stack([torch.as_tensor(b[k]) for b in B]).float()
feats, nav, act, prog = g("feats"), g("nav"), g("actions"), g("progress"); n = len(B)
disc = pl["gamma"] ** torch.arange(H).float()
def roll(actions, nav_seq):
    with torch.no_grad():
        z = sy.wm.rollout(sy.wm.latent(feats[:, :h]), actions, nav_seq); s, d = z.shape[-2:]
        o = sy.heads(z.reshape(n * H, s, d), nav_seq.reshape(n * H, -1))
        return (o["progress"].reshape(n, H), torch.sigmoid(o["collision_logit"]).reshape(n, H), torch.sigmoid(o["offroad_logit"]).reshape(n, H), z)
def terms(P, C, O):
    t = {"progress": -pl["w_progress"] * (P * disc).sum(1), "collision": pl["w_collision"] * (C * disc).sum(1), "offroad": pl["w_offroad"] * (O * disc).sum(1)}
    t["total"] = t["progress"] + t["collision"] + t["offroad"]; return t
nav0 = nav[:, h - 1:h].expand(n, H, -1)
recent = prog[:, h - 1]  # metres moved in the step that produced the current state (state h-1)
moving = recent > 0.5
res, tot, prg, zs = {}, [], [], []
for t in a.throttles:
    A = torch.zeros(n, H, 2); A[..., 1] = t
    P, C, O, z = roll(A, nav0); T = terms(P, C, O); tot.append(T["total"]); prg.append(P.mean(1)); zs.append(z)
    row = lambda m: {"n": int(m.sum()), "progress_m_per_step": float(P[m].mean()), "progress_last_step": float(P[m][:, -1].mean()), "p_collision": float(C[m].mean()), "p_offroad": float(O[m].mean()), "cost": {k: float(v[m].mean()) for k, v in T.items()}}
    res[str(t)] = {"all": row(torch.ones(n, dtype=torch.bool)), "moving": row(moving), "near_stationary": row(~moving)}
tot, prg = torch.stack(tot, 1), torch.stack(prg, 1)
P, C, O, _ = roll(act[:, h - 1:h - 1 + H], nav0); Y = prog[:, h:h + H]
cc = lambda x, y: float(np.corrcoef(x.reshape(-1).numpy(), y.reshape(-1).numpy())[0, 1])
pick = lambda M, best: {str(t): int((best(M, 1).indices == i).sum()) for i, t in enumerate(a.throttles)}
out = {"checkpoint": str(a.checkpoint), "step": ck["meta"]["step"], "n_states": n, "horizon": H, "planner_weights": {k: pl[k] for k in ("gamma", "w_progress", "w_collision", "w_offroad")},
       "by_throttle": res, "cheapest_throttle_count": pick(tot, torch.min), "highest_progress_throttle_count": pick(prg, torch.max),
       "progress_diff_per_state_max_minus_min_throttle": {"mean": float((prg[:, -1] - prg[:, 0]).mean()), "frac_positive": float((prg[:, -1] > prg[:, 0]).float().mean())},
       "latent_change_full_throttle_vs_full_brake_rms_last_step": float((zs[-1][:, -1] - zs[0][:, -1]).square().mean().sqrt()), "latent_std": float(zs[0][:, -1].std()),
       "recorded_actions": {"throttle_mean": float(act[:, h - 1:, 1].mean()), "throttle_p05_p50_p95": [float(x) for x in torch.quantile(act[:, h - 1:, 1].reshape(-1), torch.tensor([.05, .5, .95]))], "progress_label_m_per_step": float(Y.mean()), "progress_pred_m_per_step": float(P.mean()), "corr_pred_label": cc(P, Y), "corr_throttle_label": cc(act[:, h - 1:h - 1 + H, 1], Y), "corr_throttle_label_change": cc(act[:, h - 1:h - 1 + H, 1], Y - prog[:, h - 1:h - 1 + H]), "p_collision": float(C.mean()), "p_offroad": float(O.mean())}}
a.out.write_text(json.dumps(out, indent=2) + "\n"); print(json.dumps(out, indent=1))
