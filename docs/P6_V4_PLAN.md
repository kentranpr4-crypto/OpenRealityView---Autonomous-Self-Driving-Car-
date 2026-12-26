# P6 world model v4: learn from the planner's own mistakes (plan and rules, written before any v4 code, driving or training)

2026-12-25. **Status: step 0 done, verdict GO ON (AUROC 0.638, limit 0.85; results at the end); step 1 PASS, step 2 done and GATE 1 FAILED (2026-12-26, AUROC 0.755, needs 0.80; results at the end). The run stopped as planned; other seeds, BC and driving of v4: NOT_RUN.** Follows gate 1 of
`docs/P6_V3_PLAN.md`, which failed. Numbers marked ESTIMATE are not measured. All rules are fixed now; a failed gate stops the run and is written up as it is.

## The problem, in one table

`wm_v3_s0`: does it order own course, hard and gentle braking correctly, 2 s and 1 s before an incident? (1 is perfect, 0.5 is guessing)

| States | AUROC | Maps seen in training? | Who drove into the state? | Traffic density |
|---|---|---|---|---|
| p6v5 training branches (234 maps) | 0.904 | yes | expert with disturbances | 0.2 |
| p6v5 validation branches (21 maps) | 0.768 | no | expert with disturbances | 0.2 |
| 19 incident drives of v2 | 0.522 | no | v2's planner | 0.1 |

The model can fit the lesson but does not carry it over. Between the first and the last row **three things change at once**: the maps, the driver and the
traffic density. So "the planner gets into states the data does not contain" is a guess so far. Step 0 tests it before most of the money is spent.

**Hypothesis.** The planner drives into dangerous states that a disturbed expert does not reach. With branches from the planner's own incidents in the training set
(the DAgger idea: collect data where the learned policy goes, label it with the expert) the model orders the choices correctly there too, and the planner has fewer incidents.
**It is false** if step 0 shows no effect of the driver, or if gate 1 fails.

## What changes

**Data `p6v6` only.** `wm_v3_s0` drives on training maps. For every incident it causes, the scene is replayed and recorded with cameras as in p6v5:

| From each incident drive | Recorded |
|---|---|
| 15, 10 and 5 steps before the incident | hard brake; and in turn gentle brake, or brake with steering to the left or right |
| 10 steps before | the expert takes over |
| one calm state, at least 25 steps before | hard brake |
| **new:** the last 30 steps up to the incident | the planner's own course, as it was driven |

In all of them the expert's action is recorded as the label. The planner drives with `w_prior` 3 on three of four maps and 10 on the fourth (`w_uncertainty` 0): with 3, v2 had an
incident on 85% of the maps, nearly always a collision, and 10 is the setting v2 was judged with. `w_prior` 0 is not used: 95% of its drives simply leave the road.

**Nothing else changes:** architecture, 20,000 steps, incident sampling, class weights, history of 2 frames, seeds. The training set is `pack_v3` plus p6v6; the profile stays
`gpu_v3`, so `configs/p6_worldmodel.yaml` is not edited. Planner cost: the grid of v3 (`w_prior` {3, 10} x incident weight {3, 10}).
Optical flow stays out, so that only one thing changes.

## Maps

| Maps (all density 0.2) | Use | State |
|---|---|---|
| 40 of the 234 training maps of p6v5 (4000-4399) | step 0, then training | the model was trained on them |
| 4500-4699 | more training drives | unused |
| 6100-6199 | states for gate 1 | unused |
| 6000-6019, 6020-6069 | gates 2 and 3, as reserved in v3 | unused |
| 5000-5099 (`test_v2`) | gate 4, once | unused |

The 19 drives of v2 have been looked at twice. They are still reported, but no longer decide anything.

## Steps and gates

**Step 0: is it the driver? (about 1.5 GPU hours ESTIMATE, then the decision.)** `wm_v3_s0` drives on 40 maps it was **trained on**. Every incident drive is replayed without
cameras and the car really brakes, as in the diagnosis of v2. Map and density are then the same as in the first row above, only the driver differs. AUROC (b) on these states:

| Result | Meaning | Next |
|---|---|---|
| below 0.85 | the planner's states are harder, even on known maps | go on with step 1 |
| 0.85 or more | the driver is not the cause; new maps or density are | **stop this plan.** The better data is then more maps with p6v5's method, which needs no GPU driving |

At least 20 incident drives are needed; with fewer, add maps from the same list, up to 60. Reported next to it: the same maps' p6v5 branches, and `wm_v2` seeds 0, 1 and 2 on the same states.
*Known weakness:* the drives are selected, they are the ones in which v3 did not see the danger, so v3 looks worse here than it is in general. The v2 seeds did not
drive and show how much of the effect is selection.

**Step 1: collect.** Drive on until there are 100 training incident drives (cap: 6 GPU hours with step 0), then record the branches (CPU and iGPU, 2 processes).
*Go on* with at least 80 drives that replay exactly (nav difference 0), `check_p6_dataset.py` PASS, and hard braking 10 steps before free of incidents in at least 70% of the branches.
Then the drives for gate 1: maps from 6100 on, until 40 incident drives (cap 2.5 GPU hours); at least 30 are needed. They never enter a training or validation pack.

**Step 2: train seed 0 only, then gate 1 (offline, CPU).** All must hold for `wm_v4_s0`:

| | Measure | States | Rule | v3 seed 0 |
|---|---|---|---|---|
| a | v2's gate 1 | as before | still passes | passes |
| b | AUROC over own course, hard and gentle braking, 2 s and 1 s before | planner drives from 6100 on | >= **0.80** | 0.52 on v2's drives |
| c | 2 s before, where hard braking is safe: own course scored riskier | the same | >= **80%** of states | 5 of 19 on v2's drives |
| d | 1 s before: own course gets at least 0.3 | the same | >= **70%** of states | 6 of 19 on v2's drives |
| e | AUROC as in b | p6v5 validation branches | not below **0.75** | 0.768 |

(b) to (d) keep the thresholds of v3 but are now decided by the hard states alone, without pooling them with easier ones. (e) guards against forgetting. Also reported: a bootstrap interval over
maps, and `wm_v3_s0` on the same states. That last comparison favours v4, because these are v3's own failures, so an improvement over v3 is **not** a success by itself.

Pass: train seeds 1 and 2 and BC seeds 0-2 on the same data. Fail: stop.

**Steps 3 to 5: gates 2, 3 and 4** exactly as in `docs/P6_V3_PLAN.md`: planner weights on maps 6000-6019, confirmation against the new BC on 6020-6069, `test_v2` once and only after asking the user.
These are the real test: there v4 drives itself, and nothing is selected.

## Cost

| Step | Where | Time | Basis |
|---|---|---|---|
| Code and tests | CPU | no GPU | `scripts/p6_v4_step0.py` for step 0; later small changes to `p6_v3_branches.py` and `p6_v3_gate.py` |
| 0 drive on 40 maps | RTX 3050 | 1.5 h ESTIMATE | v2: 2.0 min per map with `w_prior` 3, 3.0 min with 10 |
| 1 the other training drives | RTX 3050 | 3.5 h ESTIMATE | about 3 min per incident at v2's rates; v3 may differ |
| 1 drives for gate 1 | RTX 3050 | 2.0 h ESTIMATE | the same |
| 1 about 900 branches | CPU + iGPU | 1.4 h, 1.5 GB, ESTIMATE | p6v5: 5.7 s per branch with 2 processes; 17 GB are free |
| 2 features | RTX 3050 | 0.4 h ESTIMATE | p6v5: 41 min for 40,431 frames |
| 2 seed 0, then the decision | RTX 3050 | 1.9 h | v3 |
| **Up to gate 1** | | **about 9.3 GPU hours, 11 h in all** | step 0 decides after 1.5 h |
| after a pass: seeds 1, 2 and BC x 3 | RTX 3050 | 4.4 h | v2 |
| gates 2 and 3 | RTX 3050 | up to 8.6 h | v3 plan |
| gate 4 | RTX 3050 | about 17 h | v3 plan |

Everything can stop and continue in shifts: finished drives, branches and training checkpoints are kept.

**Approvals.** Still open under the present ones: 9.8 h evaluation, 6.1 h training, 0.8 h features. That covers everything up to gate 1 (8.5, 1.9 and 0.4 h at most by the caps and estimates above).
But they were typed for evaluation and for v3, and driving to collect data is neither. **So no GPU work starts before the user agrees to use them for v4.** Seeds 1 and 2 with BC do not fit fully
(6.3 h needed, 6.1 h left), and gates 2 and 3 do not fit either: new approvals after gate 1.

## Risks

* **It may not work.** From 0.52 to 0.80 is a long way, and one round of the planner's own data may not be enough.
* The new data is only about a tenth of the training windows and 20,000 steps show each window about once. If the model does not even fit p6v6 (checked with
  `scripts/p6_v3_fit_check.py` after the gate), the sampling is the first suspect, not the idea.
* v4 will drive differently from v3 and may find new kinds of mistakes. Only gates 2 and 3 can show that.
* New maps and planner drives come together in p6v6. A success shows that the package works, step 0 says how much the driver matters.
* The replay must repeat the planner's drive exactly. It did in 20 of 20 of v2's drives, each in a new engine; drives that do not are dropped.
* Incident counts from the collection are not a result: the maps are training maps and `w_prior` 3 is chosen to fail often.
* Simulator truth is used for labels and scoring only, never as a model input. `tests/test_no_oracle_leak.py` stays unchanged and green.
* The planner still needs about 1.0 s per step, five times real time, and must not be presented as real-time.

## If gate 1 fails

Then two rounds of better data did not teach this model what its actions lead to, and there is **no third round of the same kind**. The result is written up as it is: a world model that predicts
well offline and drives worse than imitation, with the cause narrowed down step by step. The next idea is then the input: optical flow (`docs/P6_FLOW_PLAN.md`, whose probe
passed) or a longer history, because two frames at 5 Hz carry little about how fast things approach.

## How step 0 is run (written 2026-12-25, before the first drive)

The user agreed on 2026-12-25 to step 0 on this machine and set no limit on the GPU hours here. The approval file still carries its own limit (9.8 h left), which step 0 respects.

* `scripts/p6_v4_step0.py run`. The maps are 60 of the 234 in a fixed random order (seed 0); 40 are driven, more only while there are fewer than 20 incidents.
* The maps come from the collection config of p6v4 and are **not** added to the evaluation splits: `tests/test_p6_v2.py` forbids that, rightly.
* Braking holds the steering of the moment, as in p6v5. The diagnosis of v2 braked with the wheel straight, which was a fourth difference between the rows of the table above.
* Hard **and** gentle braking are tried in every state; p6v5 has gentle braking in a third of its states. So the AUROC is also given for hard braking alone, where both sets are built
  alike. That number is reported; the rule uses the one with both.
* A drive counts if its incident comes after at least 20 steps and its replay is exact (same step, same ending, nav difference 0).

## Step 0, result (2026-12-25): GO ON

40 maps, 31 incident drives (26 collisions with a vehicle, 5 off the road), **31 of 31 replays exact**, 1.54 GPU hours. Data: `runs/p6/v4/step0/step0.json`.

AUROC over own course, hard and gentle braking, 2 s and 1 s before the incident, with the 95% bootstrap interval over maps:

| Model | Planner's states | p6v5 branches, same maps | Planner's states, hard brake only | p6v5, hard brake only |
|---|---|---|---|---|
| `wm_v3_s0` (drove; decides) | **0.638** [0.55, 0.71] | 0.880 [0.80, 0.94] | 0.553 [0.43, 0.66] | 0.892 [0.81, 0.96] |
| `wm_v2` seed 0 | 0.518 [0.42, 0.59] | 0.634 [0.55, 0.71] | 0.358 [0.25, 0.45] | 0.594 [0.50, 0.69] |
| `wm_v2` seed 1 | 0.565 [0.46, 0.66] | 0.792 [0.70, 0.87] | 0.437 [0.33, 0.54] | 0.792 [0.70, 0.88] |
| `wm_v2` seed 2 | 0.541 [0.43, 0.64] | 0.723 [0.61, 0.81] | 0.454 [0.33, 0.57] | 0.739 [0.64, 0.83] |

0.638 is below the limit of 0.85, so by the rule the plan goes on with step 1.

* **Same maps, same density, other driver: the model gets much worse.** The two intervals of `wm_v3_s0` do not overlap. The different share of gentle braking does not explain it: with hard braking alone the gap is larger.
* **Selection is probably not the whole explanation.** The v2 seeds did not drive here and also lose 0.12 to 0.23 (v3 loses 0.24). They are related models and may share blind spots, so this is a sign and not a proof.
* **Both kinds of mistake are there** (`wm_v3_s0`, incident means a prediction of at least 0.3): its own course, which ends in an incident every time, is recognised in 16 of 31 states 2 s before and in
  16 of 31 states 1 s before. Safe hard braking is wrongly called an incident in 21 of 31 states 2 s before and in 10 of 22 states 1 s before.
* **Braking really helps:** hard braking 2 s before avoids the incident within the 2 s plan in 31 of 31 states, gentle braking in 29 of 31; 1 s before in 22 and 16 of 31. So the recordings of step 1
  will contain the contrast the model has to learn (its rule asks for 70%).
* **What it does not show:** that training on such states repairs the model. That is gate 1. It also does not say that the maps play no part: on unseen maps v3 was already lower on p6v5's own branches (0.768).
* 31 incidents on 40 maps is not a driving result: these are training maps, and `w_prior` 3 is chosen to fail often.

**What step 1 costs at the measured rate** (20 incident drives per GPU hour), ESTIMATE: 69 more training drives 3.4 h and 40 drives for gate 1 2.0 h.

## How step 1 is run (written 2026-12-25, before its first drive)

The user agreed on 2026-12-25 to step 1 on this machine, about 5.4 GPU hours of the present evaluation approval (8.3 h left).

* `scripts/p6_v4_collect.py`: `drive` (RTX 3050), `record` (CPU and iGPU, may run beside the drives), `finish` (rest of the branches, manifest, check, verdict). Maps from `configs/p6_metadrive_v6.yaml`,
  whose environment is the one of p6v4 and p6v5.
* Training drives: the 31 of step 0, then maps from 4500 upwards until there are 100. Gate 1: maps from 6100 upwards until 40. In both, every fourth map uses `w_prior` 10. The driver is `wm_v3_s0` in both.
* A drive that does not replay exactly is dropped. Each incident drive gives the branches of p6v5's plan and one scene with the planner's own last 30 frames, which must end in the same incident at the same step.
* The scenes are named `p6_train_SEED_wmv3_...`, because p6v5 already has branches of the maps of step 0. p6v6 has no validation part.
* The drives for gate 1 are only replayed without cameras, with real braking, as in step 0. They are never written as a dataset.

## Step 1, result (2026-12-26): PASS

Data: `runs/p6/data/p6v6`; verdict: `runs/p6/v4/collect/step1.json`. The criteria were also recomputed from the scene files, apart from the script that scores them, with the same values.

| Criterion | Rule | Measured |
|---|---|---|
| Training incident drives that replay exactly | >= 80 | **100 of 100** (31 of step 0, 69 on maps 4500-4575) |
| Hard braking 2 s before: no incident within 2 s | >= 70% | **97 of 100** |
| `check_p6_dataset.py` | PASS | PASS, 0 errors, 0 warnings |
| Incident drives for gate 1 that replay exactly | >= 30 | **40 of 40** (46 maps driven from 6100 on) |

* 899 branches, 19,201 frames, 1.6 GB, all in the training split. All 100 maps lie in the two training ranges; largest nav error 0. One calm state is missing (99 of 100).
* The 100 training drives end in 88 collisions with a vehicle and 12 times off the road. This is **not** a driving result: training maps, and `w_prior` 3 is chosen to fail often.
* GPU: 4.56 h for the training drives with step 0 (cap 6 h), 1.96 h for gate 1 (cap 2.5 h).
* Recording: the last 642 branches took 4,157 s with 2 processes (6.5 s each). The laptop was shut down during the recording on 2026-12-25; finished branches were kept and nothing was damaged.

Incidents within 2 s, by the state and the action taken (branches with an incident / all):

| Action | 3 s before | 2 s before | 1 s before |
|---|---|---|---|
| Hard brake | 1 / 100 | 3 / 100 | 23 / 100 |
| Gentle brake | 1 / 34 | 2 / 33 | 12 / 33 |
| Brake and steer left | 1 / 33 | 0 / 34 | 8 / 33 |
| Brake and steer right | 2 / 33 | 2 / 33 | 11 / 34 |
| Expert takes over | not recorded | 13 / 100 | not recorded |

* The planner's own course ends in the incident in 100 of 100 scenes, so the contrast the model has to learn is in the data.
* **What it does not show:** that training on it repairs the model. That is gate 1.

## Step 2, result (2026-12-26): GATE 1 FAILED

`wm_v4_s0`, 20,000 steps, best checkpoint at step 18,000; 0.35 GPU hours for the features and 1.75 for the training. The 40 planner drives are on maps the model never saw.
Data: `runs/p6/v4/runs/wm_v4_s0/gate1.json`.

| | Measure | Rule | `wm_v4_s0` | | `wm_v3_s0`, same states |
|---|---|---|---|---|---|
| a | v2's gate 1 | passes | passes | PASS | |
| b | AUROC, planner drives | >= 0.80 | **0.755** [0.68, 0.82] | **FAIL** | 0.597 [0.53, 0.67] |
| c | 2 s before: own course scored riskier than safe hard braking | >= 80% | 32 of 39 (82%) | PASS | 20 of 39 |
| d | 1 s before: danger seen in its own course | >= 70% | 34 of 40 (85%) | PASS | 19 of 40 |
| e | AUROC, p6v5 validation branches | >= 0.75 | 0.806 [0.72, 0.89] | PASS | 0.768 |

All five must hold, so the gate fails and the run stops: no seeds 1 and 2, no BC, no driving. The interval of (b) reaches above 0.80, so a true value there is not excluded; the rule was
fixed on the measured value and is not reopened. The comparison with v3 favours v4, because the drives are v3's own failures. On v2's 19 drives, which decide nothing, v4 has 0.578 and v3 0.522.

**Why (b) fails** (`scripts/p6_v4_fit_check.py`, `fit_check.json` beside the gate; diagnosis only, made after the verdict). "Incident" means a prediction of at least 0.3:

| `wm_v4_s0` | 100 training drives | 40 unseen drives | v3, unseen drives |
|---|---|---|---|
| AUROC | 0.857 [0.83, 0.89] | 0.755 [0.68, 0.82] | 0.597 |
| own course 2 s before, incident missed | 10 of 100 | 10 of 40 | 25 of 40 |
| own course 1 s before, incident missed | 2 of 100 | 6 of 40 | 21 of 40 |
| safe hard braking 2 s before, called an incident | 54 of 97 | 16 of 39 | 12 of 39 |
| safe hard braking 1 s before, called an incident | 53 of 77 | 15 of 34 | 14 of 34 |
| safe gentle braking 1 s before, called an incident | 44 of 66 | 20 of 27 | 9 of 27 |

* **One half of the problem got better: the model now sees most of the dangers it drives into.** That holds on unseen maps.
* **The other half did not: it still raises the alarm when the car would brake in time,** for gentle braking 1 s before even more often than v3. It has learned "this state is dangerous" better than
  "this action gets me out of it". The false alarms are there on the training drives too, so new maps are not their cause. The counts depend on the 0.3 threshold and on the incident sampling, the AUROC does not.
* **There is also a loss from training to unseen maps** (0.857 to 0.755). More maps could narrow it, but the training value itself is only a little above the 0.80 that was asked for.
* Not tested: whether the missing piece is motion. Telling whether braking is enough needs distance and closing speed, and two frames at 5 Hz carry little of that. This is a guess that fits the pattern, not a finding. **Tested the same day (step 1b of `docs/P6_FLOW_PLAN.md`): not confirmed, neither flow nor 5 frames helps.**

As fixed above, there is **no third round of the same kind**. Next idea: optical flow or a longer history (`docs/P6_FLOW_PLAN.md`), with a cheap offline check on exactly these states before any training.
