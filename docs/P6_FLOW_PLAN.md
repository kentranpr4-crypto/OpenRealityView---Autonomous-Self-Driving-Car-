# P6 next step: optical flow as an input of the world model

**Status: steps 2-4 SAVED FOR LATER (asked by the user on 2026-12-23), only after the v2 gates (`docs/P6_V2_PLAN.md`) have a
result. Step 1, the offline CPU probe, runs while v2 is driving; it touches nothing of v2.** **Step 1b (2026-12-26, after gate 1 of v4 failed): neither flow nor a longer history passes, so steps 2-4 are not worth GPU time; see the end.** This file does not change v2: its configs, gates and test split stay as they are.

## Why it could help

The model sees motion only through two frames of frozen DINOv2-S features (0.2 s apart, 2x4 tokens per camera). Those features
describe what is in an image, not how it moves. Flow gives motion directly: how fast a car ahead grows in the image (time to
contact), and which image regions move differently from the road (other traffic).

Hypothesis: with flow the model predicts collisions earlier, and the planner has fewer collisions at the same route completion.
It is false if the probe in step 1 shows no gain, or if closed-loop collisions do not drop.

## Steps. Each one decides whether the next is worth doing

1. **Offline probe (CPU, no training of the world model).** Compute flow between consecutive frames of validation and some training
   scenes with OpenCV (DIS or Farneback, already installed). Pool it per token cell: mean (u, v), magnitude, expansion (divergence),
   and the residual after removing ego motion. Compare small probes on DINOv2 features of two frames, with and without flow, for:
   a collision within 1 and 2 s, and the closing speed to the nearest vehicle (labels from `targets/`, for scoring only).
   *Go on* only if flow clearly improves them on held-out scenes. The rule, fixed on 2026-12-23 before any probe was trained:

   * Data: the 440 p6v4 scenes (dense traffic, the only set with many crashes), 5-fold cross-validation by scene. The 40 validation
     scenes alone hold too few crashes. DINOv2 is frozen and never saw them, so no trained world model is involved.
   * Label: a vehicle collision within the next 10 steps (2 s, primary) and 5 steps (1 s, secondary).
   * Arms, same probe otherwise, all with the nav vector and ego speed of both frames: DINOv2 tokens of frames t-1 and t (A); A + flow
     pooled to the token grid (B); A + the same flow taken from other frames (C, control for the extra inputs); flow only (D).
     Flow is OpenCV DIS; channels per cell: mean u, v, mean magnitude, spread, expansion.
   * PASS if average precision at 2 s of B minus A is at least +0.03 with a scene-bootstrap 95% CI above 0, and B minus C has a CI above 0.
   * Dropped from the plan above: the closing-speed target (the BEV labels are too coarse for a speed over 0.2 s) and ego-motion removal
     (it needs yaw rate and depth, which the model does not get; the probe sees the ego speed instead).
2. **Model.** Append the pooled flow channels to each token before the projector (384 -> 384 + n); everything else as in v2. The
   predictor then also has to predict future motion. Cache flow next to the features.
3. **Training.** Same data, steps and seeds (0, 1, 2) as `wm_v2`, one change only. Also give the BC baseline the flow input,
   otherwise the comparison is unfair. About 1 h 55 min per world model seed on the RTX 3050 (measured for v2), plus BC.
4. **Driving.** The same gates as v2 on validation maps, against `wm_v2` and BC. A final test needs a **new** seed range, since
   `test_v2` is used once, for v2.

## Risks to check

* At 5 Hz and 256x144, near objects move many pixels between frames; flow may fail exactly there. Look at samples first.
* Rendered MetaDrive textures are plain, so classical flow may be empty on the road. A learned model (RAFT) needs `torchvision`, weights
  to download, and GPU time: ask the user first.
* Flow adds time to every driving step (6 cameras). Measure it; at 5 Hz the budget is 0.2 s per step.
* Oracle rule: flow and ego-motion removal may use only camera images, calibration and the ego speed the model already gets. No
  simulator flow, depth or object motion as an input (`tests/test_no_oracle_leak.py`).
* The raw images are needed: do not delete `p6all` (external drive) or `runs/p6/data/p6v4` before the flow is cached.

## Result of step 1 (2026-12-23, CPU): PASS, with a modest gain

`scripts/p6_flow_probe.py`, 440 p6v4 scenes (220 with a collision), 12,124 sampled frames, 5-fold cross-validation by scene, mean score
of 2 seeds; `runs/p6/flow/probe.json`. Average precision (AP), differences with a scene-bootstrap 95% CI:

| Collision within | Frames positive | A: tokens | B: tokens + flow | C: tokens + shuffled flow | D: flow only | B − A | B − C |
|---|---|---|---|---|---|---|---|
| 2 s (primary) | 4.3% | 0.323 | 0.361 | 0.331 | 0.115 | +0.038 [0.015, 0.059] | +0.030 [0.007, 0.052] |
| 1 s | 2.1% | 0.358 | 0.410 | 0.365 | 0.078 | +0.051 [0.019, 0.082] | +0.045 [0.014, 0.076] |

* The gain is real on these scenes (both intervals are above 0) but the primary one is close to the +0.03 threshold, and its interval
  reaches below it. Flow alone is far worse than the tokens: it adds to them and cannot replace them.
* It is a probe on logged frames. It does not show that a world model with flow drives better.
* DIS flow on these images: warping halves the photometric error between frames (front camera 7.05 to 3.64 grey levels, 100 frame
  pairs), about 5 ms per camera including JPEG decoding on one CPU thread, so about 30 ms per step for six cameras.
* Hint from the unfinished gate 2 of v2: the v2 planner drives faster than BC where it crashes. If that is the main cause, better motion
  input alone will not fix it. Settle that before spending GPU time on step 2.
* **Settled on 2026-12-24 (last section of `docs/P6_V2_LOG.md`):** the model wrongly predicts that hard braking causes an incident, probably because
  its data has almost no hard braking. Flow does not add that data. Order: data with braking and evasion first (`docs/P6_V3_PLAN.md`), flow after.

## Step 1b: does flow or a longer history tell whether braking is enough? (rule written 2026-12-26, before any probe of it was trained)

Gate 1 of `docs/P6_V4_PLAN.md` failed because the model still calls safe braking an incident. The guess is that two frames do not show distance and closing speed well enough.
Step 1 does not answer this: it asked whether a crash is coming, not whether an action avoids it. This probe asks exactly that. CPU only, no world model is trained, no GPU. The user agreed on 2026-12-26.

* **States:** 3, 2 and 1 s before the incident of 355 drives (255 of p6v4 with the branches of p6v5, 100 of the planner in p6v6). Every arm sees the same frames, those of the recorded drive up to the state.
* **Question (primary score):** the car now brakes hard, brakes gently, or brakes and steers (the branches): is there an incident within 2 s? About 2,130 branches, 261 with an incident. AUROC, out of fold.
* **Action input:** steering, throttle and whether they are held. The future of the drive is not given: its length would give the answer away.
* **More training rows:** frames of the recorded drives themselves with their own action, up to 5 s before the incident. They get half of the loss and are not part of the primary score.
* **5-fold cross-validation by map**, because p6v5 and p6v6 share maps. 3 seeds, mean score. Bootstrap over maps. Network, optimiser and number of steps are those of step 1; nothing is tuned on the result.
* Branches of p6v5 whose replay differs from the recorded drive by more than 0.05 in the nav vector are dropped, for all arms alike.

| Arm | Images | Every arm also gets |
|---|---|---|
| N | none | nav and ego speed of 5 frames, the action |
| A | tokens of 2 frames, as the model has today | same |
| B | A + flow between the two | same |
| C | A + flow of another state (control) | same |
| H | tokens of 5 frames (0.8 s) | same |
| K | as H, the 3 older frames from another state (control) | same |

**Rule.** Two ideas are tested, so the intervals are 97.5%.

* Flow PASSES if B - A >= +0.03 with its interval above 0, and B - C has its interval above 0.
* History PASSES if H - A >= +0.03 with its interval above 0, and H - K has its interval above 0.
* One passes: a plan for a world model with that input may follow, after asking the user. Both: the one with the larger gain first. **Neither: no GPU time for either.**

Reported, not decisive: only 1 s before; only p6v6; the level of A. The trained world models are scored on braking alone as well. If A is clearly better than they are, the two frames
do hold the answer and the loss is in how the world model is trained, not in its input.

*Weak points, known before:* a pass shows information in the input, not better driving. The states come from drives that ended in an incident. 261 incidents are few for tokens of 384 numbers, so a small real gain can be missed.

### Result of step 1b (2026-12-26, CPU): flow FAIL, history FAIL

`runs/p6/flow/brake_probe.json`. 1,942 branches on 300 maps, 224 with an incident; 188 branches of p6v5 dropped for a differing replay. Three seeds, 97.5% intervals over maps.

| | N: no images | A: 2 frames | B: A + flow | C: A + other flow | H: 5 frames | K: 5 frames, 3 from elsewhere |
|---|---|---|---|---|---|---|
| AUROC | 0.790 | 0.841 | 0.842 | 0.829 | 0.840 | 0.827 |

| Difference | Gain | Needed |
|---|---|---|
| B - A (flow) | +0.001 [-0.018, 0.019] | >= +0.03, interval above 0 |
| B - C | +0.013 [-0.009, 0.034] | interval above 0 |
| H - A (history) | -0.001 [-0.019, 0.024] | >= +0.03, interval above 0 |
| H - K | +0.013 [-0.007, 0.035] | interval above 0 |

* **The guess was wrong as far as this probe can tell:** more motion in the input does not help to say whether braking is enough. For both ideas the interval of the gain ends below the +0.03 asked for.
* 1 s before the incident alone (175 incidents) shows no gain either: flow -0.012, history +0.002. On p6v6 alone (66 incidents) both are positive (+0.008, +0.023) with intervals across 0.
* No conflict with step 1: there flow helped to see *that* a crash is coming. Here the question is whether an action avoids it.
* Even without images (N) the score is 0.79: action, own speed and route carry much of the answer. The images add 0.05, an interval across 0.

The trained world models on the same question (hard and gentle braking, 2 s and 1 s before; `brake_models.json`):

| | Same 266 branches of p6v6 (40 incidents) | 40 gate-1 drives, unseen (21 incidents) |
|---|---|---|
| Probe A, out of fold | 0.879 [0.77, 0.97] | not scored |
| `wm_v3_s0` (never saw p6v6; knows 31 of the 100 maps) | 0.893 [0.78, 0.98] | 0.742 [0.53, 0.89] |
| `wm_v4_s0` (trained on these branches) | 0.946 [0.90, 0.98] | 0.798 [0.66, 0.91] |

The probe is not better than the world models, so there is no sign either that they leave information of the two frames unused. All these intervals are wide.

**Looked at afterwards, a hint and not a result:** in the gate-1 states `wm_v4_s0` scores its own course riskier than a safe braking of the *same* state in 117 of 139 cases (84%), but over *all* states mixed that comparison
has an AUROC of only 0.743. The model orders the choices inside one state better than it compares different states. The planner chooses inside one state, so rule (b) may measure more than driving needs.
This does not reopen gate 1 of v4. Whoever wants to use it needs a new rule, fixed beforehand, and maps nobody has looked at.
