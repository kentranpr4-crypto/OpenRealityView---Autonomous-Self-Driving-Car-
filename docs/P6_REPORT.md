# P6 report: a camera-only JEPA world model for driving, and why its planner failed

> This is the report of the first version, `p6run1`, with a section on v2. The whole project, v1 to v4: [`P6_FINAL_REPORT.md`](P6_FINAL_REPORT.md).

Run `p6run1` (December 2026). Simulator data only (MetaDrive 0.4.3). Every number below comes from a run artifact;
the source is named in each section. Spec and pre-registered hypotheses: `docs/P6_SPEC.md`. Day-to-day status:
`docs/STATUS.md`. Interactive results: `frontend/showcase.html` (data from `scripts/p6_export_showcase.py`).

## 1. Summary

* **Question.** Does planning with a learned latent world model beat behaviour cloning (BC) when both see only six
  surround cameras through the same frozen encoder?
* **Answer for this run: no.** The pre-registered world model (WM) stood still on every test map (route completion
  median 0.008 vs BC 0.471, 10 held-out maps). The cause was a train/plan mismatch: during training, the predictor
  and the cost heads received the logged *future* nav vector, which contains the ego speed after each step. The
  planner cannot know it. A retrain without the leak drives, but floors the throttle into traffic and off the road on
  10/10 validation maps. Two further fixes (a BC action prior, a 10-step training horizon) did not change that.
* **What does work.** The encoder + latent pipeline trains without collapse (SIGReg); BC on the same tokens comes
  close to the privileged expert's route completion on 100 held-out maps (0.554 pooled over three training seeds vs
  0.577) but collides more often (50% [44%, 57%] vs 31% [22%, 40%]). Ten times more maps lower BC's collision rate
  (training seed 0: 80% to 38%; the three seeds with all maps span 38-68%).

## 2. Setup

| | |
|---|---|
| Simulator | MetaDrive 0.4.3, IDM traffic, density 0.1 in training and validation, 0.2 on the held-out test maps; control step 0.2 s, 200-step episodes |
| Sensors | 6 cameras, 256 x 144, rendered on an Intel iGPU (Mesa) for data; no LiDAR, no map input |
| Data | 1,070 recorded scenes from a privileged expert with action noise: 1,000 train (map seeds 0-999), 50 validation (1000-1049), 20 held-out test. Closed-loop evaluation generates its own held-out maps (seeds 2000-2099) |
| Nav input | 11-d vector: 5 route waypoints in the ego frame + ego speed (`nav[10]`) |
| Stress split | `test_vn_stress` (seeds 3000-3099): aggressive IDM parameters and motorbike proxies with 2.6 m lateral clearance, an approximation of Vietnamese mixed traffic; evaluation only |

### Model

```
6 cameras ─► DINOv2-S (frozen) ─► 2x4 pooled tokens / camera (48 x 384) ─► projector 384→128 (SIGReg)
                                                                     │
                       action, nav ─► JEPA predictor (4-layer transformer, history 2) ─► latent rollout
                                                                     │
                cost heads: collision · off-road · progress   (+ BEV occupancy probe, detached, 60 x 40 @ 1 m)
                                                                     │
                        CEM planner: horizon 10, 256 candidates, 32 elites, 6 iterations, γ = 0.95 ─► action
```

Baselines, each in its own package (`src/openrealityview/methods/`): BC (same frozen tokens → attention pooling →
MLP), LAW-style (BC + auxiliary next-latent prediction), TD-MPC2-style (stop-gradient target, value head by TD(0),
terminal γᴴ·V in the planner).

### Training

A 25-stage gated plan on a rented RTX 4090 (`release/p6/run_plan.yaml`), 19 training runs in total: a SIGReg λ sweep (4 runs, 3,000 steps), BC and WM
on 3 training seeds, data scaling (100 / 300 / 1,000 maps), ablations (no SIGReg, frozen predictor, λ = 0.1),
LAW-style and TD-MPC2-style. GPU budget pool: **8.58 of 20 approved GPU-h** charged (training + box evaluation).

**λ choice.** The pre-registered rule (pass the collapse gate, then the highest effective rank) picked λ = 0.1. After
seeing the sweep, and before any closed-loop result, the user chose λ = 0.01: relative prediction error grows with λ.

| λ | effective rank (val) | relative prediction error | latent std |
|---|---|---|---|
| 0.003 | 27.1 | 0.068 | 0.88 |
| **0.01 (used)** | 37.5 | 0.121 | 0.96 |
| 0.03 | 50.7 | 0.220 | 0.99 |
| 0.1 (rule pick) | 61.2 | 0.402 | 1.02 |

## 3. Pre-registered hypotheses

From `runs/p6/.../p6run1/report.json` (H1, H2 on 10 test seeds only; the full matrix was stopped, see section 5).

| | Rule | Result | Verdict |
|---|---|---|---|
| H1 WM beats BC | WM − BC: collision CI hi < 0 and route-completion CI lo > −0.05 | route completion −0.501 [−0.590, −0.419] | NOT_SUPPORTED |
| H2 safety costs matter | no-safety − full: collision CI lo > 0 | +0.000 [0.000, 0.000] (the WM never moves) | NOT_SUPPORTED |
| H3 SIGReg prevents collapse | SIGReg: std ≥ 0.5 and rank ≥ 25% of step 0; none: std < 0.1 | SIGReg std 0.983, rank 25.7 (≥ 15.9); none std **0.1034** | NOT_SUPPORTED (the no-SIGReg arm missed its threshold by 0.003) |
| H4 the latent holds the BEV | probe IoU − prior IoU, scene-cluster CI above 0 for both targets | drivable +0.158 [0.148, 0.168]; dynamic −0.023 [−0.031, −0.016] | NOT_SUPPORTED |

H4 says that the probe cannot place other vehicles in the BEV at 1 m cells (in imagined rollouts the dynamic-object IoU
is 0.000). It does not say that the tokens miss them: see 5.2.

## 4. Closed-loop results (100 held-out maps, this workstation)

Policies on the RTX 3050, rendering on the Intel iGPU (same renderer as the training data), a fresh simulator engine
per episode, 0 errored episodes of 1,100. Route completion mean with 95% bootstrap CI over episodes.

| Policy | Route completion | Collision | Off-road |
|---|---|---|---|
| Expert (privileged reference, no rendering) | 0.577 [0.533, 0.623] | 31% | 3% |
| BC, three training seeds pooled per map | 0.554 [0.514, 0.593] | 50% | 0% |
| BC, training seed 0 | 0.572 [0.530, 0.614] | 38% | 0% |
| BC, training seed 1 | 0.526 [0.478, 0.572] | 68% | 1% |
| BC, training seed 2 | 0.563 [0.517, 0.609] | 45% | 0% |
| LAW-style | 0.509 [0.464, 0.556] | 73% | 2% |
| BC, 300 training maps | 0.491 [0.446, 0.538] | 64% | 4% |
| BC, 100 training maps | 0.483 [0.435, 0.531] | 80% | 1% |
| Constant throttle | 0.318 [0.284, 0.352] | 28% | 72% |
| Random actions | 0.038 [0.036, 0.041] | 2% | 0% |
| **VN stress:** BC | 0.598 [0.556, 0.640] | 51% | 0% |
| **VN stress:** expert | 0.469 [0.434, 0.504] | 41% | 0% |

Reading: collisions are frequent for every policy; even the privileged expert collides in 31% of episodes in this
dense IDM traffic. Seed-to-seed variance in BC collisions is large (38-68%), so single-seed comparisons are not conclusive.
Data scaling lowers collisions monotonically; route-completion intervals overlap. The auxiliary latent loss of the
LAW-style baseline does not help. The pre-registered WM was not run on 100 seeds: it stands still on every test seed.

## 5. Diagnosis

All exploratory work below happened **after** the 10-seed test result was seen. It used validation seeds only and is
reported as exploration, not as a pre-registered test.

**5.1 The planner brakes because the model learned the wrong sign.** Constant 10-step plans on 200 validation states,
progress predicted by the cost head (m per step):

| throttle | −1 | −0.5 | 0 | +0.5 | +1 |
|---|---|---|---|---|---|
| pre-registered WM | 1.60 | 1.55 | 1.34 | 1.29 | 1.27 |
| nav-fix WM | 0.15 | 0.27 | 1.25 | 1.57 | 1.79 |

`nav[10]` correlates 0.94 with ego speed. Given the speed *after* a step, more throttle goes with less progress in the
data (coefficient −0.125); given the speed *before* the step, which is what the planner has, the sign is positive
(+0.099). With the future nav the 10-step progress error is 0.052 m; with the nav held fixed, as in planning, it is
0.386 m, no better than repeating the last progress (0.375 m). Every WM and TD-MPC2-style checkpoint showed the same
inverted preference. Fix: hold the current nav fixed in the rollout and in every head during training.

**5.2 After the fix the planner exploits the model.** Validation seeds 1000-1009, BC median 0.813 with no incidents:

| Variant | Route completion (median) | Mean throttle | Collision / off-road |
|---|---|---|---|
| nav-fix WM | 0.115 | +0.91 | 4 / 6 |
| nav-fix + BC prior (w = 1.0) | 0.239 | +0.80 | 4 / 6 |
| nav-fix + BC prior (w = 0.3) | 0.223 | +0.87 | 2 / 8 |
| nav-fix, H_train = 10 | 0.082 | +0.89 | 0 / 10 |
| nav-fix, H_train = 10 + prior 1.0 | 0.074 | +0.90 | 1 / 9 |

* The collision head peaks at P = 0.022 in the states right before real crashes, at any horizon. It had little to learn
  from: 1,107 of its 513,204 training labels were positive (0.2%, 123 of 1,000 scenes). The input is not the limit. A
  later check (`scripts/p6_token_resolution_probe.py`, 2,183 frames, folds split by scene) reads "a vehicle is 3-15 m
  ahead" from the 2x4 tokens with AUROC 0.98, against 0.99 for an 8x16 grid, and 0.96 after the trained projector. **Correction:** the first version of this
  report blamed the token pooling; that was an inference from H4 and it was wrong.
* The off-road head works at 3 steps (P = 0.14-0.96 before real exits) but falls below 0.004 at 10 steps in 4 of 5
  scenes: the planner looks 10 steps ahead, training looked 3.
* Only 0.4% of validation windows hold the throttle above 0.8 for 10 steps. The planner always picks such plans, where
  the model's predictions are least reliable.
* Training with a 10-step horizon made it worse: incidents sit on the last frame of an episode, so in 10-step windows
  most rollout steps never see an incident label.

## 6. What would be tried next

1. Terminal-absorbing windows: repeat the incident frame with its label and a done flag, so every rollout step can see
   it (the Dreamer-style continuation flag).
2. Failure data: a noisy-expert collection (throttle bursts, steering offsets) so that the model sees the outcome of
   aggressive actions.
3. Uncertainty-aware planning: an ensemble of cost heads with a disagreement penalty (PETS / MOPO style), and a learned
   latent policy prior to sample candidates near the data.
Finer front-camera tokens were item 4 here; the check in 5.2 removed the reason for them. The plan that came out of this
list, with acceptance rules fixed in advance: `docs/P6_V2_PLAN.md`.

Each would be accepted on validation seeds against a criterion fixed before touching the test split.

## 6b. World model v2 (2026-12-22 to 24): the offline failures are fixed, the driving is still worse than BC

Plan and rules, written before training: `docs/P6_V2_PLAN.md`. Log: `docs/P6_V2_LOG.md`. Trained and driven on the RTX 3050 laptop.
v2 removes the nav leak, lets training windows run past an incident, samples incidents more often, uses five cost heads and a
latent behaviour prior, and adds 440 denser episodes. BC was retrained on the same data.

| Gate | Result |
|---|---|
| 1, offline, three training seeds | **PASS.** Collision AUROC on imagined states 0.991-0.992; median P(collision) in the 3 steps before a real collision 0.54-0.70 (p6run1: at most 0.022, on 5 other scenes). One ablation seed without windows past the incident fails: 0.0002 |
| 2, planner weights, 20 validation maps, seed 0 | Picks behaviour-prior weight 10, no uncertainty penalty: route completion 0.714, incidents 45% (BC 0.815, 15%). With the prior off, every map ends in an incident |
| 3, that setting on 30 other validation maps, seed 0 | **FAIL.** Route completion 0.794 against 0.865 (allowed), incidents 40% against 17% (23 points more, 95% CI [3, 43]; at most 10 allowed) |
| 4, test `test_v2` | **Not run**: a failed gate stops the plan. The split is unused |

So a collision head that is right on logged windows was not enough for a planner that is safe in the closed loop. The less the planner
is tied to the behaviour prior, the worse it drives. One planning step takes 1.0 s, five times real time.

**Why (diagnosed afterwards on maps where v2 failed).** The recorded drives were replayed in the simulator and the car really braked. Two
seconds before 11 incidents, hard braking avoided all 11 within the 2 s of the plan, but the model gave it an incident probability of 0.77 /
0.53 / 0.68 (training seeds 0 / 1 / 2). It gave its own course, which did end in the incident, 0.16 (seed 0). The model is wrong about actions
that are rare in its data: hard braking from 5 m/s or more is 0.18% of the training windows (the likely reason, not proven). The
behaviour-prior weight makes it worse: hard braking costs more than a certain collision. Ten times higher incident weights did not
fix it (9 incidents instead of 11 on the same 12 maps). Gate 1 scores logged actions and could not show this.
Details: the last section of `docs/P6_V2_LOG.md`.

## 7. Engineering notes

* Limitation: checkpoint selection, the λ table and the H3 numbers used the first 256 of 8,908 validation windows, about 2
  of the 50 validation maps. The closed-loop numbers are real measurements of the checkpoints
  chosen that way; a better choice may have existed. Later runs use evenly spaced windows.
* Training ran through an approval gate (typed phrase, sha256-bound config, GPU-hour budget pool) and a manifest-checked
  bundle. A DataLoader worker forked after CUDA started hung one sweep stage; workers are now spawned over shared memory.
* The renderer differs between data (Intel Mesa) and the box evaluation (NVIDIA): on 20 scenes the DINOv2 token cosine
  median is 0.991 (5th percentile 0.975).
* A fresh MetaDrive engine per episode removes order dependence (20/20 scenes bit-identical across shuffles) but leaks
  memory inside one process; local evaluation runs at most 25 episodes per process.
* Oracle separation is enforced by tests: perception, rendering and the camera server path never import simulator
  ground truth (`tests/test_no_oracle_leak.py`).

## 8. Reproduce

```bash
bash scripts/p6_phase_a_eval.sh            # closed loop on this workstation (needs approval/local, see the script)
.venv/bin/python scripts/p6_export_showcase.py && (cd frontend && npm run build)
python3 -m http.server 8000 --bind 127.0.0.1 -d frontend/dist  # then open http://127.0.0.1:8000/showcase.html
```

The GPU training plan and its runbook: `release/p6/run_plan.yaml`, `docs/P6_REMOTE_GPU_RUNBOOK.md`.
