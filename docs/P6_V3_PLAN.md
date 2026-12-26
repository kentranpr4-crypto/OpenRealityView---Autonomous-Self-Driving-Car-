# P6 world model v3: teach the model what braking does (plan and rules, written before any v3 code, data or training)

2026-12-24. **Status: steps 0 and 1 PASS, data `p6v5` collected, step 2 done and GATE 1 FAILED on 2026-12-25 (results at the end); other seeds, BC and driving NOT_RUN.** Follows the diagnosis at the end of `docs/P6_V2_LOG.md`. Numbers marked
ESTIMATE are not measured. All rules below are fixed now; a failed gate stops the run and is written up as it is.

## The problem, in one table

States shortly before 19 real incidents of v2 on validation maps (11 with `w_prior` 10, 8 with `w_prior` 0). The simulator says what really
happens over the next 2 s, the model says what it expects (`scripts/p6_v2_diagnose.py compare`):

| | Truth | v2, seeds 0 / 1 / 2 |
|---|---|---|
| 2 s before: is the own course riskier than hard braking? | yes in 19 of 19 | yes in 0 / 4 / 3 of 19 |
| AUROC over own course, hard and gentle braking (53 incidents, 61 safe) | 1 is perfect, 0.5 is guessing | 0.38 / 0.45 / 0.42 |

The **order** is wrong, not only the size of the probabilities. So no recalibration and no common change of the class weights at
planning time can repair v2. Higher incident weights alone were tried: 9 incidents instead of 11 on the same 12 maps.

**Hypothesis.** The model has not seen what braking and evading lead to in dangerous states (hard braking from 5 m/s or more: 401 of 219,337
one-second training windows), so it links them with the danger around them. With such data it orders the choices correctly, and the
planner then has fewer incidents than v2. **It is false** if gate 1 fails with the new data in the training set.

## What changes

1. **Data `p6v5`: branches.** Replay a recorded p6v4 drive up to shortly before its incident, then do something else and record what
   happens, with cameras. The model sees the same state with different actions and different endings.

   | From each p6v4 drive with an incident | Action, held 10 steps; then the expert drives, 20 steps in total |
   |---|---|
   | 15, 10 and 5 steps before the incident | hard brake (throttle -1) |
   | the same three states | in turn: gentle brake (-0.3), or brake -0.5 with a steering offset of 0.3 to the left or right |
   | 10 steps before | the expert takes over at once |
   | one calm state, at least 25 steps before | hard brake (so that braking is not tied to danger) |

   Training: the 284 usable incident drives of maps 4000-4399, about 2,270 branches, at most 50,000 frames (p6v4 has 53,602). Validation:
   the same from the 28 of maps 4400-4439. Each branch is its own scene, starts 2 frames before the change of action, and records the
   expert action as the label, as in p6v4. A branch belongs to the split of its source map.
2. **Planner cost.** At `w_prior` 10, hard braking costs 12-13 points and a certain collision at most 8, so v2 could not brake hard even
   with perfect predictions. v3 tries incident weights (`w_collision` = `w_offroad`) of 3 and 10. No code change.

**Nothing else changes:** architecture, 20,000 steps, incident sampling, class weights, seeds 0, 1, 2. v3 against `wm_v2` then shows the
effect of the data alone. BC is retrained on the same data, because the expert's actions in the new states help it too.
Optical flow stays out: it does not supply the missing data and would mix two changes (`docs/P6_FLOW_PLAN.md`, after v3).

## Steps and gates

**Step 0, CPU: can the drives be replayed?** Checked on 8 drives so far: 4 of 4 from p6v4 end in the same incident at the same step
(largest nav difference 0.064); **only 1 of 4 from p6v3 does, so p6v3 is not used**. Replay all 312 p6v4 incident drives. A drive that does
not repeat its incident at the same step is dropped. *Go on* with at least 200 training and 20 validation drives. Also check on 10 drives
that replay is the same with cameras on.

**Step 1: collect.** New script plus tests (split of a branch, leak test, short scenes in the window builder), then a pilot of 40 branches: look at
the images, measure time and disk, run `check_p6_dataset.py`. Then the full set. *Go on* if hard braking 10 steps before the incident is
free of incidents in at least 70% of the training branches; otherwise the data does not hold the lesson and the branch times are wrong.

**Step 2: train WM seed 0 only, then gate 1 (offline).** States: the validation branches of p6v5 pooled with the 19 drives above; both parts are also
reported apart. All must hold:

| | Measure | Rule |
|---|---|---|
| a | the three criteria of v2's gate 1 (`docs/P6_V2_PLAN.md`) | still pass |
| b | AUROC over own course, hard and gentle braking, 2 s and 1 s before | >= **0.80** (v2: 0.38 / 0.45 / 0.42) |
| c | 2 s before, where hard braking is safe: own course scored riskier than hard braking | >= **80%** of states (v2: 0 / 21 / 16%) |
| d | 1 s before: own course gets at least 0.3 | >= **70%** of states (v2 seed 0: 7 of 19) |

Pass: train seeds 1 and 2 and BC seeds 0-2; seeds 1 and 2 are reported against the same rules. Fail: stop. It would mean that data alone does
not fix the model; the next suspects are the incident sampling with class weight 10 and the 2-frame history.

**Step 3, gate 2: planner weights.** 20 **new** validation maps, 6000-6019, seed 0. Maps 1000-1049 are used up: they led to this plan. Density 0.2, as in
the final test (v2 was validated at 0.1). Grid: `w_prior` {3, 10} x incident weight {3, 10}, `w_uncertainty` 0. The v2 rule:
lowest incident rate among settings with at least 80% of BC's route completion; ties: higher route completion.

**Step 4, gate 3: confirmation.** 50 new maps, 6020-6069 (v2 used 30, and its interval was 40 points wide), chosen setting, against the new BC. The v2 rule:
route completion at least BC - 0.10 and incidents at most BC + 10 points. Reported but not part of the rule: `wm_v2_s0` with the same planner
weights on the first 30 maps, to separate the data from the cost.

**Step 5, gate 4: test, once.** `test_v2` (maps 5000-5099), never used so far, with the rule of `docs/P6_V2_PLAN.md`: collision rate WM - BC with
the 95% CI below 0, route completion with a lower bound above -0.05, seeds 0, 1, 2. Only after asking the user.

## Cost

| Step | Where | Time | Basis |
|---|---|---|---|
| 0 replay 312 drives | CPU | about 10 min | 25 ms per step, 4 processes |
| 1 collect about 2,500 branches | CPU + Intel iGPU | 4-8 h ESTIMATE | 8 s reset, 100 replayed and 22 rendered steps each; one or two processes, the pilot decides |
| 1 disk | laptop, 24 GB free | about 4 GB ESTIMATE | p6v4: 4.3 GB |
| 2 DINOv2 features | RTX 3050 | 1.0 h ESTIMATE | p6v4: 0.90 h |
| 2 WM seed 0, then the decision | RTX 3050 | 1.9 h | v2 |
| 2 WM seeds 1, 2 and BC x 3 | RTX 3050 | 4.4 h | v2: 1.9 and 0.2 h each |
| 3 gate 2 | RTX 3050 | up to 4.2 h | v2: 1.0 h per setting, BC 0.2 h |
| 4 gate 3, plus v2 on 30 maps | RTX 3050 | 4.4 h | v2: 2.9 min per map, BC 0.6 min |
| 5 test | RTX 3050 | about 17 h | the same rates, 3 seeds x 100 maps |

If step 0 or gate 1 fails, at most 2.9 GPU hours are spent.

**Approvals the user must type (not before the code and the data are ready):** features 1.5 h and training 8 h. The remaining 10.3 training hours do not carry
over, because the new profile changes the hash of `configs/p6_worldmodel.yaml`. Gates 2 and 3 need up to 8.6 h of the 9.8 evaluation hours left; the test
needs a new approval. The new validation maps are added as a split in `configs/p6_metadrive.yaml`; `configs/p6_eval.yaml` stays as it is.

## How to run step 2 (written 2026-12-24, before any v3 model exists)

`configs/p6_worldmodel.yaml` has the profile `gpu_v3`: `gpu_v2` without any change, so that only the data differs. The user types the two approvals
(`scripts/p6_local_eval_approve.py`), then `bash scripts/p6_v3_local_queue.sh start [HH:MM]` makes the p6v5 features, the combined pack and
`wm_v3_s0`, scores gate 1 on the CPU and **stops**. `rest` trains seeds 1 and 2 and BC and is refused unless gate 1 passed.

How `scripts/p6_v3_gate.py` reads the rules, fixed before training:

* (a) runs `scripts/p6_v2_gate.py` unchanged on `pack_v2`, the 90 maps on which v2 was judged.
* (b), (c), (d) use the 21 validation drives of p6v5 and the 19 drives of v2, 40 states each at 2 s and 1 s before. The pooled numbers decide. The two
  parts have different sizes: p6v5 has gentle braking in only a third of its states.
* The probability of a choice is the highest predicted incident probability within the 2 s of the plan, as in the diagnosis. An incident later than 2 s counts as none.
* Swerving branches and the expert's takeover are not part of the rule, as in the diagnosis.
* `best.pt` is chosen by the validation loss, and the validation set now contains the p6v5 validation branches. They are never trained on, but the choice of the
  checkpoint sees them. The 19 drives of v2 are not in any training or validation set.

## Risks

* **The branches start from perturbed expert drives, not from v2's own driving.** Gate 1 therefore includes the 19 states v2 really got into.
* Braking is judged over 2 s. A car that stops may be hit later; the closed-loop gates count that.
* "Always brake" would pass (c). Rule (a), the calm branches and the route completion rules guard against it.
* The planner still needs 1.0 s per step, five times real time. v3 does not change that and must not be presented as real-time.
* Simulator truth is used only for labels and for scoring, never as a model input (`tests/test_no_oracle_leak.py`).

## Results

**Step 0 (2026-12-24, CPU): PASS.** `scripts/p6_v3_branches.py replay`, `runs/p6/v3/replay.json`.

* 234 of 284 training drives and **21 of 28 validation drives** (20 needed: close) repeat their incident at the same step. The rest are dropped.
* Why some differ: p6v4 was recorded with 20 episodes per engine, and an engine keeps something of the episodes before. The first drive of each batch
  repeats in 18 of 18 cases, later ones in 237 of 294. The replay in a new engine is itself exact: two full runs agree on all 312 drives, and 10
  drives give the same result with cameras on. So a branch is compared with the clean replay (nav difference must be 0), not with the recording.

**Step 1, pilot (2026-12-24, CPU and Intel iGPU).** 53 training branches in `runs/p6/data/p6v5`: 40, then 13 more because evenly spaced picks had missed
whole kinds of branches, among them hard braking 10 steps before. Sampling now covers every kind.

* All 53 agree exactly with the replay up to the change of action. `check_p6_dataset.py` PASS. Pictures of six kinds looked at: correct.
* Through the stub feature cache, the training pack and the window builder: in 53 of 53 branches the first training window acts at the change of action.
* **The "go on" rule is met.** Hard braking 10 steps before the incident, all 234 drives, physics only: no incident within 2 s in **93.6%** (rule: 70%);
  96.5% from 5 m/s or more (171 drives), 85.7% when slower (63 drives, mostly a nearly standing car that is hit). Within 4 s: 88.5%.
* When the expert takes over 10 steps before, 2 of 11 pilot branches still end in an incident within 2 s.
* **Full set: 1,851 training and 166 validation branches**, fewer than estimated because 50 drives were dropped. 74% (train) start at 5 m/s or more; 689 of
  them brake hard. Measured rate: 6.4 s per branch with 3 processes, so about 3.5 h; about 3.5 GB. Each process needs about 4.5 GB of memory:
  at most 3 at once (2.9 GB were free at the lowest point).

**Step 1, full set (2026-12-24, CPU and Intel iGPU): PASS.** `runs/p6/data/p6v5`, 2,017 branches, 40,431 frames, 3.4 GB on disk.

* Every planned branch is there, none dropped: 1,851 training (234 maps, 36,969 frames) and 166 validation (21 maps, 3,462 frames), no map in both.
  Largest nav difference to the clean replay: 0. `check_p6_dataset.py` PASS, 0 errors, 0 warnings. In 3,000 random pictures none is blank; seven branches looked at: correct.
* **The "go on" rule is met on the rendered data:** hard braking 10 steps before the incident has no incident within 2 s in **219 of 234** training
  branches (93.6%; rule: 70%) and 21 of 21 validation branches. All 234 end exactly as in the physics-only run.

  | Training branches without an incident within 2 s | 15 steps before | 10 steps | 5 steps |
  |---|---|---|---|
  | hard brake (234 each) | 232 | 219 | 178 |
  | the expert takes over (234) | not collected | 181 | not collected |

* So braking hard is safer than what the expert does 10 steps before (93.6% against 77.4%). The BC label in these states is the expert's action, so BC learns less
  from them than the world model can.
* Within 2 s, 240 of the 1,851 training branches and 11 of the 166 validation branches end in an incident. **Gate 1 has few validation incidents from the
  branches**; the 19 states of v2's own driving add more, and both parts are reported apart as planned.
* 3 h 12 min with 2 processes. Three processes left only 0.4 GB of memory free, so 2 is the limit on this laptop.

**Step 2, preparation (2026-12-24, CPU only): READY, waits for the user's approvals.** Features of 56 validation branches made on the CPU, a small pack, six
training steps with `gpu_v3` and the gate script ran through without an error (plumbing only, no result). The baseline to beat, v2 under the new gate 1 (all three seeds pass (a) and **fail** (b), (c) and (d)):

| v2, seeds 0 / 1 / 2 | Pooled (decides) | p6v5 validation branches | v2's 19 incident drives |
|---|---|---|---|
| (b) AUROC, min 0.80 | 0.46 / 0.60 / 0.53 | 0.55 / 0.77 / 0.66 | 0.38 / 0.45 / 0.42 |
| (c) own course riskier, min 80% | 11 / 20 / 12 of 40 | 11 / 16 / 9 of 21 | 0 / 4 / 3 of 19 |
| (d) danger seen 1 s before, min 70% | 23 / 26 / 25 of 40 | 16 / 17 / 17 of 21 | 7 / 9 / 8 of 19 |

* The numbers for the 19 drives equal those of the diagnosis. v2 is less wrong in the states of p6v5 than in the states it drove itself into, so the third column is the harder
  test and must be read next to the pooled number.
* These features come from the CPU; the ones for the real gate come from the GPU and can differ in the last digits.

**Step 2, shift 1 (2026-12-24, 18:38-20:08, RTX 3050).** Approvals typed by the user: features 1.5 h, training 8 h. No result yet.

* Features of all 2,017 branches: 41 min. Combined pack `pack_v3`: 3,507 scenes, 279,259 frames (`pack_v2` plus p6v5).
* `wm_v3_s0` stopped as planned at step 6,559 of 20,000 (0.63 GPU hours used) and resumes from there; the checkpoint loads, is finite and holds the optimiser
  state. The charger was off from about 20:00 for a few minutes. Next: `bash scripts/p6_v3_local_queue.sh start [HH:MM]`, about 1 h 20 min to gate 1 (ESTIMATE).

**Step 2, result (2026-12-25): GATE 1 FAILS. The run stops here, as the plan says.** `wm_v3_s0` finished its 20,000 steps at 11:37 (1.90 GPU hours in two shifts;
with the features 2.59 hours). Best checkpoint: step 18,000. Seeds 1 and 2, BC, and gates 2 to 4: NOT_RUN.

| | Rule | v3 seed 0 | v2 seeds 0 / 1 / 2 | |
|---|---|---|---|---|
| (a) v2's gate 1 | pass | AUROC 0.993, median 0.83, throttle sign right | pass | PASS |
| (b) AUROC, pooled | >= 0.80 | **0.649** | 0.46 / 0.60 / 0.53 | FAIL |
| (c) own course riskier, pooled | >= 80% | **23 of 40** (57.5%) | 11 / 20 / 12 | FAIL |
| (d) danger seen, pooled | >= 70% | **25 of 40** (62.5%) | 23 / 26 / 25 | FAIL |

The parts, and for diagnosis only (after the gate, not part of any rule) the same measures on the **training** branches (`scripts/p6_v3_fit_check.py`):

| | (b) AUROC | (c) | (d) |
|---|---|---|---|
| v3, training branches (234 maps) | 0.904 | 209 of 219 | 231 of 234 |
| v3, validation branches (21 maps) | 0.768 | 18 of 21 | 19 of 21 |
| v3, v2's 19 incident drives | 0.522 | 5 of 19 | 6 of 19 |
| v2 seed 0, training branches | 0.669 | 125 of 219 | 229 of 234 |

* **By its own rule the hypothesis of this plan is false:** this data alone does not make the order of the choices right.
* The gain over v2 is not certain. Difference in pooled AUROC, bootstrap over the 40 maps, 1,000 draws: +0.19 [0.13, 0.26], +0.05 [-0.02, 0.11] and +0.12 [0.03, 0.20]
  against v2 seeds 0, 1 and 2. v3 has one seed only. On the validation branches v3 equals v2 seed 1 (0.77).
* The model fits the lesson on the maps it was trained on, loses part of it on new maps, and nearly all of it in the states v2 drove itself into, where an AUROC of
  0.52 is chance. So it **can** represent the lesson with the present history and loss; what is missing is that it carries over. This makes the suspects of step 2 (sampling with
  class weight 10, 2-frame history) less likely as the first cause, but does not exclude them: a fit on 234 maps can also be memory.
* A likely reason, NOT tested: every branch starts from an expert drive with noise, none from the driving of a world-model planner. A second one, also not tested: the 19 drives
  are selected, they are the drives in which v2's planner did not see the danger. That makes them hard for any model with the same features.

**Proposal, needs the user's decision and a new plan with its own gate:** let the planner drive on training maps, and take the branches from the incidents it causes itself (the DAgger
idea). The gate must then use incident drives on new maps, since these 19 have now been looked at twice. Written on the user's request: `docs/P6_V4_PLAN.md`.
