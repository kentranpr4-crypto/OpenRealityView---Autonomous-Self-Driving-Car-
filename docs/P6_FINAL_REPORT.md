# P6 final report: planning with a camera-only world model, four versions, and why none of them beats imitation

December 2026. Simulator only (MetaDrive 0.4.3). Every number comes from a run artifact or a dated log; the sources are in section 8.
The first version has its own report with all tables: [`P6_REPORT.md`](P6_REPORT.md). This one covers the whole project and closes it.

## 1. In short

* **Question.** A car sees only six cameras. Does it drive better if it learns a world model and plans with it, than if it imitates an expert (behaviour cloning, BC)?
* **Answer here: no.** In the only full closed-loop comparison (v2, 30 validation maps, one training seed), the planner had an incident on 40% of the maps, BC on 17%.
* **What went right.** The model predicts well on recorded driving (collision AUROC 0.99), and each failure was narrowed down with a measurement. Offline tests written after v2
  stopped v3 and v4 before any driving test was spent on them.
* **What is left open.** The planner's mistakes come from states and actions its data barely covers. Data from its own incidents helped offline (AUROC 0.597 to 0.755 on unseen maps, a comparison that favours the newer model) but not enough (0.80 was required).
  Optical flow or a longer image history did not help on that question.

## 2. The system

```
6 cameras ─► DINOv2-S (frozen) ─► 48 tokens ─► projector (SIGReg) ─► JEPA predictor (2 frames of history) ─► imagined latent states
                                                      action, route ─┘                                              │
                    CEM planner: 256 candidate plans, 2 s ahead ◄─ predicted collision, leaving the road, progress ◄─┘
```

BC uses the same frozen tokens and the same data. The cameras are 256 x 144, there is no lidar and no map image; both get route waypoints and the car's own speed. An *incident* is a collision or leaving the road.

## 3. Four versions, one failure each

| | What was new | Where it stopped | Key number | Cause found |
|---|---|---|---|---|
| **v1** | pre-registered run, 1,000 training maps | test, 10 held-out maps | route completion (median) 0.008, BC 0.471: it stands still | training showed the model the *future* speed, which the planner does not have. Throttle looked harmful |
| **v2** | leak removed, training windows continue past an incident, 440 dense-traffic episodes, prior towards expert-like driving | gate 3, driving | incidents 40%, BC 17% (+23 points [+3, +43]; at most +10 allowed) | the model expects a crash from hard braking, which in reality avoided 11 of 11 incidents |
| **v3** | 2,017 recorded branches: replay a drive to just before its incident, then brake or steer instead | gate 1, offline | orders the choices with AUROC 0.649 (0.80 needed) | works on known maps (0.904), is chance in the states a planner drives into (0.522) |
| **v4** | 899 such branches from the planner's *own* incidents on training maps (the DAgger idea) | gate 1, offline | AUROC 0.755 [0.68, 0.82] (0.80 needed), other four criteria pass | sees its own dangers now, but still calls safe braking an incident |

Notes: v1 was tested on 10 seeds of the test split, v2 on validation maps with training seed 0. v3 and v4 have one training seed each and were **never driven in a gate**. The v3 and v4 AUROCs come from different
states and must not be compared; on the same 40 drives v3 has 0.597 and v4 0.755, which favours v4 because they are v3's own failures. The final test split `test_v2` was never used.

For scale, 100 held-out maps with v1's data: BC 0.554 route completion and 50% collisions (three seeds pooled), the expert that sees the simulator state 0.577 and 31%.

## 4. How the failures were traced

1. **Leak (v1).** Constant plans on 200 states showed that predicted progress *fell* with more throttle. The route input contained the speed after each step. With the present speed held, the error of the
   10-step progress was no better than repeating the last value.
2. **Rare actions (v2).** Recorded drives were replayed exactly in the simulator, and the car really braked 2 s before the incident. It avoided all 11 incidents, while the model predicted an incident with 0.53 to 0.77.
   Only 0.18% of the training windows brake hard at speed. The offline test had scored only actions that were logged, so it could not show this.
3. **Whose states? (v3, v4).** Same maps, same traffic, only the driver differs: v3 orders the choices with 0.880 in states of the expert with noise and with 0.638 in its own. So the driver matters.
4. **Data or input? (v4).** v4 calls safe hard braking an incident in 54 of 97 of its *training* states too, so new maps are not the only problem. The next guess was that two frames do not show distance and closing speed.
5. **Not the input, as far as a small probe can tell.** 1,942 branches on 300 maps, cross-validated by map: 0.841 with two frames, 0.842 with optical flow, 0.840 with five frames; +0.03 was required. The probe
   is also no better than the world models on the same branches, so there is no sign of unused information in the two frames.

**A hint, found afterwards and not tested:** v4 scores its own course riskier than a safe braking of the *same* state in 117 of 139 cases, but over different states mixed the AUROC is 0.743. A planner chooses inside one state,
so the pooled rule may ask for more than driving needs. This does not change the verdict on v4.

## 5. How the work was controlled

* **Rules before runs.** Thresholds, maps and stopping rules were written and committed before the run they judge. A failed gate ended the run, also when it was close (0.755 against 0.80).
* **Cheap tests first.** After v2 (14.2 GPU hours of driving and diagnosis) came an offline gate that takes minutes. It stopped v3 after 2.6 and v4 after 8.6 GPU hours; driving v3 and v4 through all gates was estimated at about 26 hours each.
* **Counterfactuals from exact replay.** A drive is only used if it repeats its incident at the same step in a new simulator engine: 255 of 312 for v3, 140 of 140 for v4.
* **No simulator truth in the model.** Tests fail the build if perception or the world model imports ground truth. It is used for labels and scoring only.
* **Cost.** 8.6 GPU hours on a rented RTX 4090 for v1, then 36.0 on a laptop RTX 3050 (4 GB): v2 24.7, v3 2.6, v4 8.6 (rounded). Every GPU step needed a typed approval and was charged to a budget.

## 6. Limits

* One simulator with plain textures and scripted traffic. Nothing here says anything about real roads.
* Small numbers decide the later gates: 30 maps in gate 3, 40 drives in gate 1 of v4, one training seed. The interval of v4's AUROC reaches 0.82, so a true value above 0.80 is not excluded.
* The planner is not real-time: 1.0 s per step on the RTX 3050, 0.2 s would be needed.
* The planner drives were chosen because an incident happened. They measure whether the model understands its mistakes, not how often it makes them.
* The probe of section 4.5 has 224 incidents and could miss a small gain. It says nothing about larger encoders, a higher frame rate, or end-to-end training of the encoder.

## 7. Lessons

1. **Good prediction on recorded data says little about planning.** The planner looks for exactly the actions the data does not contain. Test those first.
2. **Ask of every input whether the planner will have it.** One leaked number decided the whole of v1.
3. **Let the simulator answer "what if".** Replaying and really braking settled in hours what loss curves could not.
4. **Collect data where the learned driver goes.** It gave the largest offline gain, although one round was not enough and the driving was never tested.
5. **Imitation is a strong baseline.** With the same tokens and the same data it was cheaper (0.2 against 1.9 GPU hours of training) and safer.

**If someone continues:** first check the hint of section 4 with a rule that compares choices inside one state, on maps nobody has looked at (6200 and up), then drive v4 against BC only if it passes. After that, a planner
fast enough for 5 Hz. Another round of the same data, optical flow and longer history are not recommended.

## 8. Sources

| Topic | Document | Main artifact (kept locally, not in git) |
|---|---|---|
| v1, baselines, 100-map results | `docs/P6_REPORT.md`, `docs/P6_SPEC.md` | `runs/p6/p6run1_final/` |
| v2 plan, log, diagnosis | `docs/P6_V2_PLAN.md`, `docs/P6_V2_LOG.md` | `runs/p6/v2/drive/gate3.json`, `runs/p6/v2/diagnose/` |
| v3 plan and result | `docs/P6_V3_PLAN.md` | `runs/p6/v3/runs/wm_v3_s0/gate1.json` |
| v4 plan and result | `docs/P6_V4_PLAN.md` | `runs/p6/v4/runs/wm_v4_s0/gate1.json`, `fit_check.json` |
| flow and history probe | `docs/P6_FLOW_PLAN.md`, step 1b | `runs/p6/flow/brake_probe.json` |
| GPU hours | | `runs/p6/v2/gpu_ledger.tsv` |
| tests and status | `docs/STATUS.md` | |

Code: `src/openrealityview/worldmodel/` (model, training, planner), `src/openrealityview/methods/` (baselines), `scripts/p6_v2_diagnose.py`, `scripts/p6_v3_branches.py`, `scripts/p6_v4_collect.py`, `scripts/p6_v4_gate.py`,
`scripts/p6_brake_probe.py`. Data and weights are not published.
