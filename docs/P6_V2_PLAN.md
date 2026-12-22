# P6 world model v2: plan and acceptance rules (written before any v2 training)

2026-12-22. Follows `docs/P6_REPORT.md` (why the p6run1 planner failed). Code: profile `gpu_v2` in
`configs/p6_worldmodel.yaml`, data config `configs/p6_metadrive_v4.yaml`, tests `tests/test_p6_v2.py`. Everything is off
in the p6run1 profiles, and p6run1 checkpoints give bit-identical actions under the new code (checked on 4 checkpoints).

## What changes, and which failure it answers

| Failure in p6run1 | Change | Where |
|---|---|---|
| The rollout and the heads read the logged future nav (ego speed) | `train.nav_mode: current`: the nav at planning time is held for every imagined step | `model.py`, `trainer.py`, `value.py` |
| Episodes stop at the incident, so in 10-step windows most rollout steps never see one | `train.terminal_absorbing`: windows run past the incident; later states keep the incident label, earn no progress, and are masked out of the latent, SIGReg and probe losses. The label horizon goes back to k = 1 | `data.py` |
| Few incidents: 1,107 of 513,204 collision labels positive (0.2%, 123 of 1,000 scenes) | New data `p6v4` (400 maps with deliberate maneuvers) and `train.incident_sample_frac: 0.25` | `sim/expert.py`, `p6_train.py` |
| The planner picks plans the data does not cover | A committee of 5 cost heads (each skips one fifth of the scenes); the std of their step cost is a planning cost | `heads.py`, `planner.py` |
| The BC prior repeated one action over the horizon and was too weak | A behaviour prior in latent space, followed step by step inside the imagined rollout | `heads.py`, `planner.py` |
| Training horizon 3, planning horizon 10 | `H_train: 10` | config |
| Best checkpoint and the λ sweep were judged on the first 256 of 8,908 validation windows (about 2 of 50 maps) | 1,024 windows spread evenly over the split | `p6_train.py` |

**Not changed: the token grid.** Finer front-camera tokens were on the list because the report blamed pooling. A direct
measurement says otherwise (`scripts/p6_token_resolution_probe.py`, 2,183 frames, folds split by scene): "a vehicle is in
the corridor 3-15 m ahead" is read from the 2x4 tokens with AUROC 0.982, against 0.986 at 4x8 and 0.989 at 8x16.
After the trained 128-d projector of p6run1 it is still 0.964. The information reaches the cost heads; the labels did not.

## Data

`p6v4`: 400 training maps (seeds 4000-4399) and 40 validation maps (4400-4439), used nowhere else. Traffic density 0.2, sigma 0.05 plus full-throttle, hard-brake,
steering-bias and held-random stretches of 8-20 steps, about a third of all steps. The expert action is recorded as the
label in every state. Physics-only pilot (40 maps, `runs/p6/v2/pilot_v4.json`): 45% of episodes end in a vehicle
collision and 20% off the road; 8.2% of the 10-step windows hold the throttle above 0.8.

The BC baseline is retrained on the same data (p6all + p6v4). Comparing v2 with the old BC would credit the world model
with the extra data. The denser traffic of p6v4 also means that density 0.2 is no longer unseen at test time, for both.

## Decisions, in order. Each gate is checked once, on the split named; a failed gate stops the run.

1. **Offline, validation maps** (`scripts/p6_v2_gate.py`; the 50 p6v3 maps, which hold about 5 collisions, plus the 40 of
   p6v4). (a) Predicted progress of a constant plan is higher at throttle +0.5 than at −0.5.
   (b) Collision head on imagined states of logged windows: AUROC ≥ 0.80. (c) From the state 3 steps before a real
   collision, under the logged actions, the median over scenes of max P(collision) in those 3 steps is ≥ 0.3 (p6run1:
   0.022 at most, on 5 scenes).
2. **Planner weights, validation maps 1000-1019.** Grid: `w_prior` ∈ {0, 3, 10, 30} × `w_uncertainty` ∈ {0, 1}. Pick the
   lowest incident rate among settings with route completion ≥ 80% of BC's; ties: higher route completion.
   `w_prior = 0` is the pure world-model planner and is always reported next to the chosen setting.
   Clarified on 2026-12-22, before any v2 model has driven: both gates use training seed 0 of WM and BC; route completion
   is the mean over maps; an incident is a collision or leaving the road; the CEM population is 128 with 16 elites, as in
   the p6run1 evaluation. The rules are coded in `scripts/p6_v2_drive.py`. No qualifying setting means the gate fails.
3. **Confirmation, validation maps 1020-1049, chosen setting only.** Go to the test only if route completion ≥ BC − 0.10
   and incidents ≤ BC + 10 points.
4. **Test, once: `test_v2`, 100 new maps (seeds 5000-5099, density 0.2).** The old test maps 2000-2099 are not reused: the
   design of v2 was informed by them. Rule, as H1 of p6run1: collision rate WM − BC with the 95% CI entirely below 0,
   and route completion WM − BC with a CI lower bound above −0.05; per-map means over training seeds 0, 1, 2.
   VN stress maps 3000-3099 are reported as a secondary result.

If a gate fails, the result is written up as it is. No further change to v2 is tested on `test_v2`.

## Budget (ESTIMATE; rates measured in p6run1 on the RTX 4090)

| Stage | GPU-h |
|---|---|
| DINOv2 cache of p6v4 (400 scenes) | 0.3 |
| WM v2, 3 seeds at H = 10 (0.76 each; the committee and the prior add some) | 2.5-3 |
| BC, 3 seeds | 0.3 |
| Ablations, seed 0: without p6v4; without absorbing windows | 1.6 |
| Total | about 5 of the 11.4 GPU-h left in the approved pool |

Closed-loop evaluation runs on the workstation (WM about 0.9 s per action). GPU training needs a new typed approval,
because the config hash changed.
