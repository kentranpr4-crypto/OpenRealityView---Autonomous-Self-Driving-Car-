# P6 world model v2: run log

What happened during the local training of v2 (plan and gates: `docs/P6_V2_PLAN.md`). Newest entry last. Times are local.
The user asked on 2026-12-22 for a check every 30 minutes, failures to be fixed and training continued without asking,
and everything to be written down here. Changes to a gate, a model setting or the test split are not "fixes": they stop
the run and wait for the user.

## Shift 1, 2026-12-22, 11:42-20:30

* **11:42** Approvals typed by the user (training 20 h, feature caching 1 h). Queue started; first job `abl_nov4_s0` (profile
  `gpu_v2`, p6all only). The v4 collection runs at the same time (109 of 440 episodes).
* **12:58** v4 collection finished: 440 episodes (400 train, 40 validation), 53,602 frames, 4.3 GB; `check_p6_dataset.py` PASS.
  Train endings: 203 vehicle collisions (51%), 82 off-road (21%), 104 step limit, 11 arrived. Validation: 17 collisions,
  13 off-road, 10 step limit. p6all had 123 collision scenes in 1,000, so the training set now has about 326.
* **13:19** `abl_nov4_s0` finished: 20,000 steps in 97 min (0.28 s/step). Last validation (50 p6v3 maps): total 0.853, latent
  prediction 0.165, collision 0.079, off-road 0.027, progress 0.012, prior 0.051, latent std 0.89, effective rank 40.8;
  best checkpoint at step 14,500. These are losses, not driving results.
* **13:19** Feature caching of the v4 data started on the GPU, about 16 frames/s, so 55-60 min against the approved 60. If the
  hour runs out, the last scenes are encoded on the CPU (same script, `--resume`) and the queue restarts by itself.
* **13:32** Gate 1 of the ablation `abl_nov4_s0` (recorded only; the gate decides about `wm_v2`). On the 50 p6v3 validation maps:
  (a) throttle sign PASS, 1.61 m/step at +0.5 against 0.39 at -0.5; (b) collision AUROC 0.993 PASS (275 positives from 5
  scenes); (c) median pre-crash P(collision) 0.21 on those 5 scenes, FAIL (needs 0.30; p6run1 reached 0.022 at most).
* **14:13** v4 features finished on the GPU in 54 min, inside the approved hour (the CPU fallback was not needed).
* **14:22** Combined pack written: 1,490 scenes (1,400 train, 90 validation), 238,828 frames. Main run `wm_v2_s0` started.
  Collision-positive labels are now 0.84% of all label positions (0.22% in p6run1); 5,285 of 213,427 windows hold an incident.
* **16:17** Main run `wm_v2_s0` finished: 20,000 steps in 115 min (0.34 s/step). Last validation (90 maps): total 1.041, latent
  prediction 0.219, collision 0.092, off-road 0.080, progress 0.024, prior 0.064, latent std 0.91, effective rank 44.8; best
  checkpoint at step 19,500. The validation total swung between 1.1 and 2.2 during training, mostly through the SIGReg term.
  `bc_v2_s0` started.
* **16:28** **Gate 1 of `wm_v2_s0`: PASS** (`best.pt`, 90 validation maps, checked once with the default settings).
  (a) progress 1.57 m/step at throttle +0.5 against 0.60 at -0.5; (b) collision AUROC 0.991 (1,210 positives); (c) median
  pre-crash P(collision) 0.59 over 22 collision scenes (needs 0.30). 5 of the 22 scenes stay at 0.20 or below. This is an
  offline check: it says nothing yet about driving.
* **16:30** `bc_v2_s0` finished: 20,000 steps in 13 min, validation action MSE 0.048, best checkpoint at step 19,700.
  `wm_v2_s1` started.
* **18:22** `wm_v2_s1` finished: 20,000 steps in 112 min. Last validation: total 0.883, latent prediction 0.169, collision
  0.052, off-road 0.076, progress 0.017, prior 0.059, latent std 0.91, effective rank 42.3; best checkpoint at step 18,000.
  Gate 1 PASS: throttle 1.61 against 0.33 m/step, collision AUROC 0.992, median pre-crash P(collision) 0.70 (22 scenes).
  `bc_v2_s1` started.
* **18:33** `bc_v2_s1` finished: 20,000 steps in 11 min, validation action MSE 0.043, best checkpoint at step 15,600.
  `abl_noabsorb_s0` started; it needs until about 20:26 and may be cut by the end of the shift (it resumes).
* **20:01** Shift 1 ended at the user's request, right after a checkpoint. `abl_noabsorb_s0` stands at step 16,000 of 20,000 and
  resumes from there (checked: the file loads and holds the optimiser state).

**Shift 1 summary.** Finished: the v4 data (440 episodes), its features, the combined pack, `wm_v2` seeds 0 and 1, `bc_v2` seeds
0 and 1, the ablation without v4 data. Gate 1: PASS for both `wm_v2` seeds. GPU time under the current approvals: 7.26 of 20 h
(training), 0.90 of 1 h (features). No training failure. Nothing has driven yet.

**Next.** `bash scripts/p6_v2_local_queue.sh start [HH:MM]` (rest of the ablation, then seed 2 of both), and
`.venv/bin/python scripts/p6_v2_drive.py select --wait-queue [--until HH:MM]` (gate 2).

## Shift 2 (2026-12-23)

* **10:22** Queue restarted without a time limit; `abl_noabsorb_s0` resumed at step 16,000. Next: `wm_v2_s2`, `bc_v2_s2`, then gate 2
  driving (`p6_v2_drive.py select --wait-queue`, already waiting).
* The driving script did not enforce the approved evaluation hours. It now stops at the cap, like the queue. The local evaluation of
  2026-12-21 (11:37 to 16:13, wall time of the GPU) was missing from the ledger and is charged as 4.6 h: 19.4 of 24 h remain.
* **10:43** `abl_noabsorb_s0` finished (resumed from 16,000). Last validation: total 0.892, latent prediction 0.171, collision 0.057,
  off-road 0.046, progress 0.026, prior 0.058, latent std 0.90, effective rank 42.6; best checkpoint at step 18,500.
  Gate 1 (recorded only) FAIL: throttle 1.54 against 0.31 m/step, collision AUROC 0.896, median pre-crash P(collision) 0.0002
  (22 scenes, the same as for `wm_v2`: 0.59 and 0.70). One seed: without windows that run past the incident, the collision head
  hardly reacts before a crash. `wm_v2_s2` started.
* **12:35** `wm_v2_s2` finished: 20,000 steps in 111 min. Last validation: total 0.900, latent prediction 0.171, collision 0.054,
  off-road 0.062, progress 0.015, prior 0.059, latent std 0.90, effective rank 41.9; best checkpoint at step 15,500.
  Gate 1 PASS: throttle 1.53 against 0.24 m/step, collision AUROC 0.991, median pre-crash P(collision) 0.54 (22 scenes).
* **12:47** `bc_v2_s2` finished: 20,000 steps in 12 min, validation action MSE 0.049, best checkpoint at step 14,900. All training of
  the v2 plan is done; gate 1 passed for the three `wm_v2` seeds. Gate 2 driving started at 12:47 (BC first, about 30 s per map).
* **19:10** **Gate 2 finished** (validation maps 1000-1019, training seed 0, 180 episodes, no error; `runs/p6/v2/drive/gate2.json`).
  Threshold: route completion of at least 0.652 (80% of BC). Rule: lowest incident rate among the settings above it.

  | Policy | Route completion | Incidents | Collision | Off-road |
  |---|---|---|---|---|
  | BC | 0.815 | 15% | 15% | 0% |
  | v2, w_prior 0, w_uncertainty 0 (pure planner) | 0.266 | 100% | 5% | 95% |
  | v2, 0, 1 | 0.344 | 100% | 20% | 80% |
  | v2, 3, 0 | 0.528 | 85% | 80% | 5% |
  | v2, 3, 1 | 0.604 | 70% | 70% | 0% |
  | **v2, 10, 0 (chosen)** | **0.714** | **45%** | 45% | 0% |
  | v2, 10, 1 | 0.694 | 55% | 55% | 0% |
  | v2, 30, 0 | 0.696 | 50% | 50% | 0% |
  | v2, 30, 1 | 0.706 | 55% | 55% | 0% |

  **PASS: gate 2 only picks a setting; it does not say v2 is good.** Every v2 setting is worse than BC on both numbers. The pure
  planner leaves the road or crashes on every map. One planning step takes 1.0 s (median, RTX 3050), five times the 0.2 s step.
* **19:19** Gate 3 started: `w_prior` 10, `w_uncertainty` 0 against BC on maps 1020-1049. 13.0 of 24 evaluation hours were left.
* **20:06** Shift 2 stopped at the user's request, right after an episode was written. Gate 3 stands at 28 of 60 episodes (BC 15,
  v2 13): **no verdict**. 12.2 of 24 evaluation hours are left.

**Shift 2 summary.** Finished: the no-absorb ablation, `wm_v2_s2` (gate 1 PASS), `bc_v2_s2`, all of gate 2, step 1 of the optical-flow
plan (`docs/P6_FLOW_PLAN.md`). No failure.

**Next.** `.venv/bin/python scripts/p6_v2_drive.py confirm` (detached; finished episodes are skipped; about 1 h), then the gate 3
verdict. If it fails: no test run; look for the cause of the pure planner's failures.

## Shift 3 (2026-12-24)

* **10:05** Gate 3 resumed at 28 of 60 episodes.
* **10:11** Paused at 32 of 60: the charger had no power and the battery was at 0%. The machine was restarted.
* **10:19** Resumed on mains power. The health report now shows the battery level.
* **11:08** **Gate 3 finished: FAIL** (validation maps 1020-1049, training seed 0, 60 episodes, no error; `runs/p6/v2/drive/gate3.json`).

  | Policy | Route completion | Incidents | Collision | Off-road | Arrived |
  |---|---|---|---|---|---|
  | BC | 0.865 | 17% (5 of 30) | 17% | 0% | 11 of 30 |
  | v2, `w_prior` 10, `w_uncertainty` 0 | 0.794 | 40% (12 of 30) | 37% | 3% | 11 of 30 |

  Rule: route completion at least BC - 0.10 (**met**, -0.071) and incidents at most BC + 10 points (**not met**, +23 points). Paired
  over maps, bootstrap 95% CI: incidents +23 points [+3, +43], route completion -0.071 [-0.137, -0.008]. On 9 maps only v2 has an
  incident, on 2 only BC. v2 drives faster on average: 8.7 against 8.3 m/s.
* **Gate 4 is not run**, as the plan says. `test_v2` was never touched and stays unused.

**Shift 3 summary.** World model v2 is finished: better offline (gate 1 passed for three seeds), worse than BC in the closed loop.
11.3 of 24 evaluation hours and 10.3 of 20 training hours are left.
