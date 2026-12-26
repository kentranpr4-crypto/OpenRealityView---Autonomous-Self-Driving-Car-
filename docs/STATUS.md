# STATUS: 2026-11-23 (measured on this workstation; CPU only)

Phase status: **P0_PASS, P1_PASS (synthetic; CARLA UNVERIFIED), P2_PASS (baseline with documented limits), P2.5 PASS_WITH_LIMITATIONS (`docs/P25_GATE.md`), P2.6 PASS_WITH_LIMITATIONS (A PASS, B PASS / improvement UNSUPPORTED, C PASS, D PASS_WITH_LIMITATIONS, E PASS feasibility only; `docs/P26_GATE.md`), P3-G0 preflight DONE on CPU (GO for the approval request, NO-GO for GPU execution; `docs/P3_G0_REPORT.md`), P3/P4 GPU training AWAITING_GPU_APPROVAL (not started), P5 NOT_RUN.**
Data: `examples/fixture` (one scene, a procedural **SYNTHETIC_FIXTURE**, 20 frames, 6 x 640x360, 15 MB) plus the P25 benchmark scenes (procedural, 3 tune and 6 eval scenes, `runs/p25/scenes/`). All of it is synthetic. Nothing here is real-world perception evidence.

Machine: Ubuntu, Python 3.10.12, 16 CPU threads, 15.3 GB RAM, RTX 3050 Laptop 4 GB (**not used**; `CUDA_VISIBLE_DEVICES=''` for every command). Node v20.20.2 / npm 11.15. **torch 2.14.1+cpu is installed in `.venv`** (CPU wheel; P25-E; setuptools in `.venv` was upgraded 59.6.0 → 84.2.1 by that install, `docs/logs/p25_e_post_install_pip_list.log`). No CARLA module or server. Load average (1-min) was about 3.4-6.4 in the pre-fix eval run and 2.9-3.5 in the post-fix eval run (`docs/P25_METRICS.json`, `splits.eval` and `splits.eval_postfix`); timings are advisory, not a controlled benchmark.

**P6 is closed (2026-12-26). Summary of v1 to v4: `docs/P6_FINAL_REPORT.md`.** No version of the world-model planner beats BC; `test_v2` was never used.

## P6 world model v2: trained on this laptop, gate 3 FAILED, worse than BC in the closed loop (2026-12-24; log `docs/P6_V2_LOG.md`)
* **Training (RTX 3050, approved, `runs/p6/v2/gpu_ledger.tsv`):** `wm_v2` and `bc_v2` seeds 0, 1, 2 and two ablations, 20,000 steps each, no failed run.
* **Gate 1 (offline, validation maps): PASS for the three `wm_v2` seeds.** Collision AUROC on imagined states 0.991 / 0.992 / 0.991; median P(collision) in the 3 steps before a real collision 0.59 / 0.70 / 0.54 over 22 scenes (threshold 0.30). Without windows that run past the incident (`abl_noabsorb`, one seed) it FAILS: 0.896 and 0.0002.
* **Gate 2 (validation maps 1000-1019, seed 0): PASS as a selection step**, `w_prior` 10, `w_uncertainty` 0: route completion 0.714, incidents 45%. BC on the same maps: 0.815 and 15%. All eight v2 settings are worse than BC; the pure planner (`w_prior` 0) has an incident on every map. A planning step takes 1.0 s (RTX 3050), not real time.
* **Gate 3 (validation maps 1020-1049, seed 0): FAIL.** v2 0.794 route completion and 40% incidents, BC 0.865 and 17%; the rule allows 10 points more incidents, v2 has 23 more [+3, +43].
* **Gate 4: NOT_RUN** (a failed gate stops the plan). `test_v2` is unused.
* **Diagnosis (validation maps where v2 failed; simulator replays, 20 of 20 identical; `scripts/p6_v2_diagnose.py`):** 2 s before 11 incidents, hard braking really avoids all 11 within the 2 s plan, but the model predicts an incident with 0.77 / 0.53 / 0.68 (seeds 0 / 1 / 2); its own course gets 0.16 (seed 0). Ten times the incident weights: 9 incidents instead of 11 on the same 12 maps.

* **Tests (2026-12-24, all of `make smoke` in three parallel parts, 4 threads each): 1952 passed, 3 failed, 3 skipped**, imports and dataset check PASS. The 3 failures are the known stale P3 pins (`tests/test_p3g0_gpu_bundle.py`). Fixed: a training-CLI test left torch at 6 threads instead of 10, which made a later overfit test fail; `tests/conftest.py` now restores the count.
* **v3 (`docs/P6_V3_PLAN.md`, data with braking from dangerous states): steps 0 and 1 PASS, data `p6v5` collected.** 2,017 branches (1,851 train, 166 validation), 40,431 frames, `check_p6_dataset.py` PASS, all exact against the replay. 255 of 312 drives replay (234 train, 21 validation; 200 and 20 needed). Hard braking 2 s before the incident avoids it within 2 s in 219 of 234 training branches (93.6%; rule 70%). Step 2 (profile `gpu_v3`, `scripts/p6_v3_gate.py`, `scripts/p6_v3_local_queue.sh`): v2 fails the new gate 1 with all three seeds: AUROC 0.46 / 0.60 / 0.53 (needs 0.80). **`wm_v3_s0` is trained (2026-12-25) and gate 1 FAILS:** pooled AUROC 0.649 (needs 0.80), own course riskier than hard braking 23 of 40 (needs 80%), danger seen 25 of 40 (needs 70%); v2's own gate 1 still passes. AUROC by part: training branches 0.904, validation branches 0.768, v2's 19 incident drives 0.522. The run stopped as planned; other seeds, BC and driving of v3: NOT_RUN. Full suite on 2026-12-25: 1965 passed, the same 3 P3-pin failures, 3 skipped. Tests after preparing step 2 (all 1,971, in parallel parts): 1965 passed, 3 known P3-pin failures, 3 skipped.
* **v4 (`docs/P6_V4_PLAN.md`): step 0 done (2026-12-25), verdict GO ON; step 1 PASS and GATE 1 FAILED (2026-12-26); other seeds, BC and driving of v4 NOT_RUN.** Branches from the incidents the world-model planner causes itself on training maps. Step 0 tested whether the driver matters when maps and traffic density stay the same: on 40 training maps `wm_v3_s0` had 31 incident drives (31 of 31 replays exact), and orders its own course, hard and gentle braking there with AUROC 0.638 [0.55, 0.71], against 0.880 [0.80, 0.94] on p6v5's branches from the same maps (limit 0.85). Hard braking 2 s before really avoids the incident within 2 s in 31 of 31. This shows the weakness, not that training on such states repairs it. 1.54 GPU hours. Step 1: 100 training incident drives and 40 for gate 1, all replays exact; 899 branches (19,201 frames) in `p6v6`, dataset check PASS; hard braking 2 s before free of incidents within 2 s in 97 of 100 (rule 70%). 4.56 GPU hours for training drives with step 0, 1.96 for gate 1. **Gate 1 of `wm_v4_s0`: AUROC 0.755 [0.68, 0.82] on 40 planner drives on unseen maps, 0.80 needed; the other four criteria pass** (`wm_v3_s0` on the same drives, which are its own failures: 0.597). It now sees its own dangers (34 of 40 at 1 s, v3 19) but still calls safe braking an incident (16 of 39 at 2 s, v3 12). 2.1 GPU hours. Full suite on 2026-12-26 after this (all 1,992, in parallel parts): 1986 passed, the same 3 P3-pin failures, 3 skipped (one SIGHUP test failed under `nohup`, which blocks that signal, and passed when rerun without it); imports and fixture dataset check PASS.
* **Flow or longer history (step 1b of `docs/P6_FLOW_PLAN.md`, 2026-12-26, CPU): both FAIL.** Does an extra input tell whether braking avoids the incident? 1,942 branches, 300 maps, cross-validated by map: AUROC 0.841 with two frames, 0.842 with flow (+0.001 [-0.018, 0.019]), 0.840 with five frames (-0.001 [-0.019, 0.024]); +0.03 was needed. A world model with either input: NOT_RUN and not recommended. Full suite after adding it and the final report (all 1,996, in parallel parts, 2026-12-26 17:31): 1989 passed, 3 skipped, the same 3 P3-pin failures, and **1 without a valid result**: nine `tests/release/test_rel_launcher.py` tests refuse to run with less than 12 GB free (9 GB were left); eight passed with their temporary folder on the external drive, the ninth (`test_interactive_correct_phrase_full_chain_...`) needs file mode 0600, which that NTFS drive does not have. It passed twice earlier the same day; the release code has not changed since. Imports and fixture dataset check PASS.
* **Presentation (2026-12-26):** README rewritten, 90-second film (`docs/media/openrealityview_film.mp4`, `film/`), every architecture with its parameters (`docs/ARCHITECTURES_TRIED.md`), v2 to v4 on the showcase page. No model or result changed. Full suite, 1,998 tests in six parallel groups: 1,990 passed, 3 skipped, the same 3 P3-pin failures, **2 without a valid local result** (`test_rel_launcher.py`, file mode 0600: too little free disk, and the external drive is NTFS; both passed on CI). Counted after repeats: two tests first failed because `git status` took longer than 30 s on the loaded machine, four DINOv2 tests were first skipped because `test_p6_remote_deps.py` left environment variables behind (fixed). `test_overfit_one_batch_sigreg_default_lambda_pred_drops_by_80_percent` failed once on CI at 79%: it depends on CPU rounding (82-88% over 12 local settings after 200 steps, 90-97% after 300) and now takes 300 steps with the same threshold.

## P6 world model v2: code and data plan (2026-12-22, CPU only; `docs/P6_V2_PLAN.md`)
* **Status on 2026-12-22: CODE READY, NOT TRAINED** (trained since, see above). Profile `gpu_v2`: held nav, terminal-absorbing windows, incident sampling, a 5-member cost-head committee, a latent behaviour prior, H_train 10. The p6run1 profiles keep their behaviour; 4 p6run1 checkpoints give bit-identical actions under the old and new code.
* **Measured on CPU:** a vehicle 3-15 m ahead is read from the 2x4 front tokens with AUROC 0.982 (4x8: 0.986; 8x16: 0.989; 2x4 after the trained projector: 0.964), `runs/p6/v2/token_probe.json`. Physics-only pilot of the v4 collection config, 40 maps: 45% vehicle collisions, 20% off-road, 8.2% of 10-step windows with throttle above 0.8, `runs/p6/v2/pilot_v4.json`. Two rendered v4 scenes pass `check_p6_dataset.py`.
* **Corrections to the p6run1 write-up:** cameras are 256 x 144 (not 640 x 360); training traffic density is 0.1 (0.2 is the test density); BC over three training seeds is 0.554 [0.514, 0.593] with 50% [44%, 57%] collisions (the 38% first quoted is the best seed); token pooling is not why the collision head failed; checkpoint selection used the first 256 of 8,908 validation windows.
* **Tests:** all P6 tests **848 passed, 3 skipped**.

## P6 run p6run1 and phase A (2026-12-21; GPU training on a rented RTX 4090, evaluation on this laptop)
* **Training (rented box):** 25/25 stages rc=0, then exploratory WM retrains (nav-fix, nav-fix H=10). GPU budget pool: 8.58 of 20 approved GPU-h charged (training + box evaluation, `runs/p6/p6run1_final/OpenRealityView_P6_Closed/runs/p6/budget/pool_2083df02a690.json`). Results archive `final_p6run1.tar.gz` sha256 `7b3e2e03…6c6d` (copy on the external drive).
* **Pre-registered WM fails closed loop:** 10 held-out test seeds, route completion median 0.008 vs BC 0.471; the planner brakes on every frame. Cause measured on the box: the predictor and cost heads were trained on the logged future nav (ego speed); the planner holds today's nav fixed. Nav-fix retrain (exploratory, after the test result, validation seeds 1000-1009): median 0.115, 10/10 episodes end in a collision or off-road; best variant (nav-fix + BC prior 1.0) 0.239 vs BC 0.813. Details: run `REPORT.md`, `EVAL_LOG.md`, `FIXES.md`.
* **Phase A closed loop (this laptop, Intel iGPU render, policies on the RTX 3050 under `approval/local`, 100 held-out seeds 2000-2099, fresh simulator engine per episode, 0 errored episodes of 1 100).** Route completion mean [95% bootstrap CI] / collision / off-road:
  BC s0 0.572 [0.530, 0.614] / 38% / 0%; BC s1 0.526 [0.478, 0.572] / 68% / 1%; BC s2 0.563 [0.517, 0.609] / 45% / 0%;
  LAW-style 0.509 [0.464, 0.556] / 73% / 2%; BC 300 maps 0.491 [0.446, 0.538] / 64% / 4%; BC 100 maps 0.483 [0.435, 0.531] / 80% / 1%;
  expert (privileged reference, no render) 0.577 [0.533, 0.623] / 31% / 3%; constant 0.318 / 28% / 72%; random 0.038 / 2% / 0%.
  VN stress (seeds 3000-3099): BC 0.598 [0.556, 0.640] / 51% / 0%; expert 0.469 [0.434, 0.504] / 41% / 0%.
  The pre-registered WM was not rerun on 100 seeds (it stands still on every test seed). Episode files: `runs/p6/p6run1_final/OpenRealityView_P6_Closed/runs/p6/p6run1/eval_local/`.
* **Evaluation fixes:** a fresh MetaDrive engine per episode leaks memory inside one process (3.9 GB at start, 5.3 GB after 62 episodes, one OOM kill with two streams); `scripts/p6_eval_local.sh` now runs at most CHUNK=25 new episodes per process. `pair()` needs only the checkpoints of the policies it runs.
* **Showcase:** `frontend/showcase.html` (data from `scripts/p6_export_showcase.py`): open-loop replay of both world models on 4 validation scenes (1000, 1003, 1006, 1008; 60 frames each), closed-loop tables, diagnosis charts. A GPU_RUN_APPROVED checkpoint is shown as GPU_TRAINED only when its run_manifest shows a finished run (`worldmodel_schemas.effective_checkpoint_label`).
* **`make smoke` (2026-12-21, `docs/logs/p6_phaseA_smoke.log`, 15 min 17 s): 1907 passed, 13 failed, 3 skipped.** 12 failures are the pre-existing ones (9 `tests/release/test_rel_launcher.py`, which also need >= 12 GB free disk and this disk had 0.7 GB; 3 `tests/test_p3g0_gpu_bundle.py` stale P3 pins). The 13th (`tests/test_p6_viz_frontend.py`, the main bundle renamed by the showcase entry) was fixed and rerun: 6 passed.
  After that, `scripts/p6_train.py` was replaced by the version the box trained with (spawned DataLoader workers over shared memory, FIXES.md mark 2) and its worker test now runs the script as a program: all P6 tests `tests/test_p6_*.py` **805 passed, 3 skipped** (7 min 48 s).

## P6 slice 2 update (2026-12-18; details and next steps `docs/P6_NEXT.md`)
* **Data:** `runs/p6/data/p6v2`, 230 MetaDrive scenes (200 train, 20 val, 10 test_heldout), rendered on the Intel iGPU (Mesa, all 230 scenes checked). Both validators PASS; 32 leak tests pass; the planted-leak self-check fails the leak tests as intended.
* **Encoder:** DINOv2-small (user decision D2). The CPU feature cache is INCOMPLETE (resumable with `--resume`).
* **Reality View:** the "World model (P6)" tab serves an offline trace (`scripts/run_demo.py --wm-trace`). Only a NEURAL_UNTRAINED smoke trace exists.
* **Not run:** any training on real features, closed-loop eval of trained models, any GPU.

## P6 slice 1 update (2026-12-18, Lead-verified; spec `docs/P6_SPEC.md`)
* **Status: P6 slice 1 CPU_READY, not GPU-run.** JEPA world model + MetaDrive closed loop. No GPU, cloud or paid resource was used. No model was trained to a result. Every learned number is CPU_SMOKE_PLUMBING_ONLY.
* **Install:** MetaDrive 0.4.3 in `.venv` with `--no-deps` (its `opencv-python` dependency conflicts with `opencv-python-headless`). 29 packages added, 0 changed (`runs/p6/logs/pip_freeze_{before,after}.txt`). numpy, opencv-headless, torch and pydantic unchanged.
* **Data:** `runs/p6/data/tiny` (SIMULATOR_METADRIVE, 4 scenes, 96 frames, 3 splits). It passes `check_dataset.py --no-targets` and `check_p6_dataset.py`. Size 43 KiB per frame. The projection of known 3D points through the written calibration lands within 0.58 px max on rendered targets.
* **Rendering (software GL, llvmpipe, six cameras 256x144):** 2.6-3.1 s per control step steady. The first step after spawn takes 182-202 s. Resets take about 50 s. Peak RSS is 5.3 GB per process. Physics alone takes 10-36 ms per step. NVIDIA EGL is UNMEASURED. The Intel iGPU was measured at about 0.03 s per frame; slice 2 adopted it (user decision D1 = B, OpenGL only, no CUDA).
* **Closed-loop smoke:** physics-only expert/random runs on 3 val seeds and rendered untrained BC/WM runs on 1 held-out seed each (`runs/p6/smoke/plumbing_val`, `runs/p6/a2/eval_{bc,wm}`) wrote per-episode JSON and bootstrap summaries.
* **Tests:** existing suite (P6 files ignored) **1100 passed, 12 failed**, the same 12 tests that failed before P6 began (pre-existing: 9 `tests/release/test_rel_launcher.py`, 3 `tests/test_p3g0_gpu_bundle.py`). P6 tests (`-m "not slow"`): **465 passed, 2 skipped**, 10 slow deselected.
* **GPU bundle:** `runs/p6/bundle/OpenRealityView_P6_Closed.tar.gz` (sha256 `68f5cef1…`). Built, NOT launched. Its dry-run sums to 10.58 GPU-h against a 20 GPU-h cap. The spec's full plan is 18.3 GPU-h (ESTIMATE, section 7) and needs the run plan extended before approval.

## P3-G0 update (2026-11-23, Lead-verified; details `docs/P3_G0_REPORT.md`)
* **No GPU was used. No model was trained to a result.** Every training number is CPU_SMOKE_PLUMBING_ONLY.
* **Tests:** final `make smoke` **859 passed, 0 failed, 0 skipped**, dataset PASS (`docs/logs/p3g0_lead_final_smoke2.log`). At the start of this package: 545 passed (`docs/logs/p3g0_lead_pre_smoke.log`).
* **Data:**
  * New split manifest `runs/p3g0/splits/P3_SPLIT_MANIFEST.json` (sha256 `d2d1c3a2…`), written before generation.
  * p3_train: 12 scenes, 240 frames. p3_val: 6 scenes, 120 frames. Both are locked (`runs/p3g0/scenes/DATA_LOCK.sha256`, 13,378 files, verifies).
  * **New untouched holdout family** (100 m road radius, seeds 4301-4306): NOT generated.
  * p26_test is NOT_PRISTINE.
  * Optional GT fields `body_clearance_m` and body/wheel part geometry are added (opt-in; old data still validates).
  * The seven P2.5 manifest discrepancies are reconciled by an addendum. No old file was edited.
* **Wheel vs road (tune-only audit):** both a perception error and a label-definition issue (`docs/P3G0_WHEEL_ROAD_AUDIT.md`).
* **Model:**
  * The LSS audit is written (`docs/P3_LSS_AUDIT.md`). The ego-warp direction was verified (error ≤ 0.002 m).
  * The default forward is bit-identical to P2.6, with 142,219 params.
  * Optional additions: depth aux output, uncertainty, and CUDA-deterministic variants.
* **Trainer** (`training/p3_trainer.py`):
  * The CPU smoke exits 0: 12 steps, loss 1.949 → 1.693, val IoU 0.0 (nothing learned; plumbing only).
  * Registered one-sample loss criterion: PASS (ratio 0.104; memorization, not generalization).
  * Resume is bit-identical on CPU. Checkpoints load only with a verified sidecar and `weights_only=True`; data bytes are verified against DATA_LOCK at start (independent-review fixes F1/F2).
  * The GPU path refuses without approval (exit 3).
* **Eval protocol:** `docs/P3_TRAINING_PROTOCOL.md`. No BEATS verdict is possible until the camera-geometry reference is run on P3 frames.
* **GPU plan (ESTIMATES):**
  * VRAM: batch 1 0.65-1.42 GB; batch 2 0.99-1.94 GB; batch 4 1.69-2.98 GB.
  * Pilot time: 2.5-14.3 min. Cap 0.5 GPU-h.
  * fp32. fp16 is untestable here.
  * Bundle: `runs/p3g0/gpu_bundle/`, not launched.
* **SLP:**
  * The 5 rollback-test failures are diagnosed as stale test expectations and fixed in the test only (ALL PASS + 5 WARN).
  * The hook diff is exact and NOT applied.
  * Dashboard: 62 unit tests and 49 browser tests pass; loopback-only, read-only.
  * Settings are unchanged.

## P2.6 update (2026-11-23, Lead-verified; details `docs/P26_REPORT.md`)
* **Generator fixed at source:** vehicles had no wheels and the oracle box floated 0.3 m above the road. Vehicles now have 4 wheels at z=0, and the bbox bottom is 0 (`docs/P26_SIM_FIDELITY.md`). The fixture (`examples/fixture`) and the P2.5 scenes are **LEGACY / HISTORICAL** (old generator). New data is in `runs/p26/scenes` (split manifest sha256 `f1c4d95a…`).
* **Tests:** final `make smoke` **545 passed, 0 failed, 0 skipped**, dataset PASS (`docs/logs/p26_lead_final_smoke.log`).
* **Untouched test (10 new scenes, evaluated once; baseline == P2.5 candidate exactly):**
  * vehicle AbsRel 0.393 [0.308, 0.523]; ground 0.0079; obstacle 0.245
  * vehicle signed bias +0.248 [0.204, 0.312]
  * dyn precision 0.394 [0.149, 0.537], recall@16 0.487 [0.233, 0.652], MOTA@16 -0.30 [-1.32, 0.05]
  * drivable IoU 0.852
  * On val, dyn precision and recall are 0.000. Dynamic detection is scene-dependent and unreliable.
  * **No perception improvement: UNSUPPORTED.**
* **Fidelity ablation:** the generator fix lowers the vehicle far bias (signed median 0.407 → 0.338, diff -0.069 [-0.097, -0.033]). The rest is a perception limitation: the pipeline labels tyres as ground and uses the body sill as contact.
* **Flaky backpressure test: FIXED** (test-timing, not a server bug; deterministic end condition, same assertions). Stress: legacy 98/240 and 6/45 (Lead) failures; fixed 0/200 and 0/45.
* **Controlled latency** (pinned cores 0-3, 1 thread, warmup 30, 10 × 200 frames, ABAB; shared host, load about 5, powersave):
  * baseline p50 145.8 ms [133.8, 147.4]
  * candidate p50 151.7 ms [142.9, 160.7]
  * paired p50 +8.1 [-0.9, 22.5] ms; p95 +20.0 [14.1, 23.5] ms
  * Source: `runs/p26/reliability/latency_final.json`.
* **ML readiness (CPU only):** training loader with input/target separation; 31 leak tests and 6 smoke tests; pre-registered overfit check PASS. No GPU was used. Training still refuses (make exit 2).
* **Hook:** PermissionRequest logger prototype, 52 tests. NOT wired; settings unchanged; proposal in `docs/SLP_HOOK_PROPOSAL.md`.

## Tests
| Command | Result |
|---|---|
| `make smoke` (imports, full pytest, dataset validator), final tree (Lead) | First full run: **1 failed, 399 passed** (known flaky timing test, see Pending; `docs/logs/p25_lead_final_smoke.log`). Full rerun: **400 passed, 0 skipped**, 1 warning; check_dataset `RESULT: PASS`; exit 0 per Lead (`docs/logs/p25_lead_final_smoke2.log`). Earlier P25-R run: 398 passed (`docs/logs/p25_r_smoke_final.log`) |
| Earlier smoke (before P25) | `307 passed, 5 skipped` (torch-gated; `docs/logs/p25_pre_smoke.log`). Superseded: torch is now installed, and the 5 tests pass (`docs/logs/p25_e_five_formerly_skipped.log`) |
| Warning | Starlette TestClient deprecation (httpx) only |
| `make train-bev` / `make train-renderer` | refused. The modules exit 3 (`AWAITING_GPU_APPROVAL`); `make` itself exits 2 and prints `Error 3` (`docs/logs/p25_e_gate_exit_codes.log`). Lead re-checked the refusal output (`docs/logs/p25_lead_gate_bev.log`, `docs/logs/p25_lead_gate_rend.log`) |
| `make train-bev-dry-run` / `make train-renderer-dry-run` | exit 0 (budget printed; ESTIMATES, not measurements) |
| `make collect` | exit 3: "`carla` Python module is not installed" (correct, helpful) |
| `cd frontend && npm run build` | PASS (tsc clean; bundle 555 kB, 141 kB gzip) (P2, not re-run in P25) |
| Torch model tests | 34 tests in `tests/test_torch_models.py` (collected by P25-R, `docs/logs/p25_r_torch_count.log`). They run the models on CPU. They do **not** train anything |
| Leak-test self-check (Lead): planted `import oracle_loader` and planted `.actors` access in perception/ | both FAILED the test as intended; clean tree passes (P2 record) |

## Measured numbers: held-out eval (P25 benchmark, SYNTHETIC_BENCH)
Source: `runs/p25/compare_eval_postfix/eval_summary.json` (primary: post-fix candidate, tree 062f70f3; 6 scenes, 120 frames, paired two-stage bootstrap, 2000 resamples, seed 2026). The pre-fix run `runs/p25/compare_eval_final/eval_summary.json` has the same accuracy numbers. Full table: `docs/P25_METRICS.json` (`splits.eval_postfix`).

* **Dynamic tracking (held out):** precision **0.125 [0.000, 0.438]**, recall at 16 m **0.044 [0.000, 0.131]**, MOTA at 16 m **-0.263** [-0.571, -0.025], IDF1 at 16 m 0.065 [0.000, 0.188]. These are the reference numbers. Negative MOTA means the tracker does worse than no tracks on these scenes.
* **Camera-only depth (held out, pooled AbsRel):** ground 0.0080, obstacle 0.268, vehicle 0.436. Vehicle depth is biased far: median signed relative error +0.418 [0.379, 0.440].
* **BEV IoU (held out, observed cells):** drivable 0.851 [0.824, 0.881]; static 0.019 [0.016, 0.022]; dynamic 0.007 [0.001, 0.013].
* **Candidate (current defaults) vs P2 baseline:** every accuracy metric has zero paired difference, CI [0, 0]. No accuracy improvement.
* **Latency (ADVISORY, load-dependent; paired within each run):** post-fix run (primary): process() p50 109.2 → 122.9 ms (+13.7 [10.8, 15.9]); p95 121.5 → 133.6 ms (+12.1 [-1.4, 23.9]); FPS 9.07 → 8.10 (-0.97 [-1.14, -0.79]). Pre-fix run at higher load: p50 135.5 → 165.5 ms (+30.1 [16.9, 47.8]); p95 170.6 → 265.5 ms (+94.9 [40.5, 152.6]); FPS 7.38 → 5.67 (-1.71 [-2.18, -1.20]). The baseline's own p50 was 109.2 to 135.5 ms across runs, so absolute levels depend on load. The provenance pass alone measured p50 11.6 ms (`docs/logs/p25_b2_prov_timing.log`); the full paired difference is not isolated. Advisory only.

## Dynamic tracking: fixture numbers are DEV-ONLY
The fixture (`examples/fixture/scenes/scene_0000`) was seen during P2 development: the dynamic thresholds were iterated on its oracle metrics. It is **not** held-out evidence. Its numbers are kept for continuity only:
* Protocol (i), `evaluate.py` and the benchmark harness, frames 0-19: precision **0.70** [0.40, 1.00], recall **0.35** [0.15, 0.55] (TP 7 / FP 3; 7 velocity sign pairs, agreement 1.0). Source: `runs/p25/compare_fixture_final/fixture_summary.json`, `docs/logs/p25_ac_a2_eval.log`.
* Protocol (ii), the in-test computation in `tests/test_perception.py`, frames 0-15: precision **0.625** (TP 5, FP 3), recall 0.312 (5/16) (`docs/logs/p25_ac_a2_test_perception_prints.log`). Both protocols are fixture/dev-only; the held-out reference is precision 0.125 (eval).
* Ghost test (fixture): static > 0.5 on past footprints of moving vehicles, median 0.000 (n=30); parked footprint max-cell median 0.952 (`docs/logs/p25_ac_a2_test_perception_prints.log`).

## Measured numbers: fixture scene_0000 (dev-only; `docs/logs/p25_ac_a2_eval.log`)
- Camera-only depth, AbsRel vs oracle (evaluation only, <= 50 m): ground median **0.0041**, obstacle median **0.252** (vehicles about 0.42, biased far).
- BEV IoU on observed cells: drivable **0.840**, static **0.026** (the static layer holds visible faces, not box footprints), dynamic **0.010**.
- Coverage: visible fraction **0.801**, unknown **0.115** (of the 60x40 m grid).
- Fixture regeneration: 20 frames in 38.8 s (CPU; `docs/logs/p25_ac_a2_fixture_regen.log`). Live `--source synthetic` precompute is about 1.7 s/frame.
- Server view render 512x288: CAMERA_GEOMETRY p50 **51 ms** / p95 84 ms; NEURAL_UNTRAINED p50 **22 ms** / p95 25 ms (P2 record). A later single-run bench (`runs/p25/a_verify/bench_stdout_after_numpy_default.json`) gives NEURAL_UNTRAINED p50 18.8 ms / p95 22.1 ms with the NumPy default. CLAIMED: the log `docs/logs/p25_ac_a2_bench_after_numpy_default.log` is empty, and the JSON does not record the backend.
- WebSocket frame events: **10.0/s** (playback target 10 Hz), 0 drops (P2 record).
- Virtual camera at 4 poses: views all different. CAMERA_GEOMETRY view coverage is about 0.27-0.50 (large hatched holes) (P2 record).
- Browser FPS: **UNVERIFIED on GPU hardware.** Peer E measured 24 rAF FPS in headless Chrome with SwiftShader software WebGL. The >= 20 FPS target is not established on real hardware.

## Perception assumptions (explicit)
* **Perfect odometry (inference assumption).** The ego pose and ego velocity come from the dataset's localization state (`datasets/schema.py` lines 247-250, `T_world_ego` and `velocity_ego_mps`), and `perception/pipeline.py` line 137 reads `frame.ego.T_world_ego`. Nothing estimates odometry from the images. "Camera-only" in this project covers depth, BEV and tracking, not odometry. Pose noise robustness is NOT_RUN.
* Flat-road assumption, vertical obstacles, online colour model (P2 design; see DECISIONS).
* **Masks (P25-B):** BEV cells are split into four exclusive masks: observed / occluded / generated / unknown. Self-checks are 0 (`cov.mask_violation_cells = 0`, `vir.mask_violation_pixels = 0`, `docs/logs/p25_b_b6_masks.log`).
* **Depth provenance (`depth_inferred`): FIXED (P25-B2).** Before the fix, the pre-fix eval flagged 21,891,416 pixels where depth is NaN (42 % of flagged pixels; `runs/p25/compare_eval_final/eval_summary.json`). The fix in `src/openrealityview/perception/pipeline.py` line 181 gives `depth.inferred_on_nan_px` = 0 on the post-fix eval (`runs/p25/compare_eval_postfix/eval_summary.json`). The regression test fails before and passes after (`docs/logs/p25_b2_test_before_fix.log`, `docs/logs/p25_b2_test_after_fix.log`). See `docs/P25_REPORT.md` section 6.
* **Vehicle far bias** (P2.5 record; legacy generator): it came partly from generator geometry (floating vehicles), which is **fixed at source in P2.6**. The residual bias (+0.24 median on the new data) is a perception limitation (sill contact; see the P2.6 update).
* **Ablation (labelled, OFF by default, tune-defined; not pre-registered):** `static_outside_vel_range=True` improves eval `bev.static.iou_pooled` by +0.0058 [0.0045, 0.0073] and worsens the primary `tmp.static_flip_rate` by +0.00075 [0.00053, 0.00097]. Measured on the pre-fix code only (not re-run after the fix). The absolute gain is small. It stays OFF.
* Night lighting is not generated (NOT_RUN). The appearance model is untested at night, in rain (one cosmetic rain scene only), or on real data.

## Acceptance criteria
| AC | Status | Evidence |
|---|---|---|
| AC01 make smoke on CPU | PASS | P2.6 final: 545 passed, 0 failed, 0 skipped (`docs/logs/p26_lead_final_smoke.log`). The flaky backpressure test is fixed (P2.6-D). P2.5 history: `docs/logs/p25_lead_final_smoke.log` |
| AC02 demo-synthetic playable 20-frame 6-cam + movable virtual cam | PASS (server/API verified by Lead); browser interaction verified only by Peer (headless Chrome) | live synthetic server: status/scene/camera/view/oracle/WS all 200; 20 frames; labels present (P2 record) |
| AC03 same frame id across 6 cams, consistent calibration | PASS (synthetic + replay); CARLA path UNVERIFIED (mock tests only) | test_sync.py, validator, WS events 50/50 synchronized (P2 record) |
| AC04 reprojection < 1 px, handedness, z-buffer occlusion | PASS | round trip about 1e-13 px; tests in test_projection/test_coordinates/test_render (P2 record) |
| AC05 camera-only inference, tests fail on oracle use | PASS | test_no_oracle_leak.py (AST scan, runtime open guard, targets/ removed gives identical output, sys.modules), Lead planted-leak check |
| AC06 moving car without stationary ghosts | PASS (on fixture, dev-only) | ghost median 0.000 vs parked 0.952 (`docs/logs/p25_ac_a2_test_perception_prints.log`) |
| AC07 >= 3 distinct poses, changed projections | PASS | 4 poses, distinct images; known-point projection tests (P2 record) |
| AC08 STATUS.md truthful | PASS (re-checked by P25-R and P25-R2; the Lead's DIFFERS list is in `docs/P25_REPORT.md` section 10) | n/a |
| AC09 GPU configs and budgets prepared, no training run | PASS | `docs/RUN_APPROVAL.md`; dry runs (ESTIMATES); training refused (`docs/logs/p25_e_gate_exit_codes.log`) |
| AC10 no git push / unrelated changes | PASS (Lead) | not a git repo; no push; `~/.claude/settings*.json` not checked by P25-R |

## Pending / stubs (honest)
- **NEURAL_UNTRAINED** has random weights and its output is meaningless. The torch models (`models/lss_bev.py`, `models/novel_view_unet.py`), torch losses and the training loops run on CPU in tests only. The training loop body is NOT_IMPLEMENTED behind the gate. **No model has been trained.**
- **CARLA**: the adapter and `collect_carla.py` are tested with a mocked `carla` only. The module is not installed. There is no collection loop, and the version pins ("1.0", "0.9.16") were not checked against real releases.
- Perception relies on a flat-road assumption, vertical obstacles, and perfect odometry (above). Vehicle depth is biased far. Dynamic recall is low and scene-dependent (P2.5 eval 0.044 at 16 m; P2.6 val 0.000, test 0.487 at 16 m). Nothing beyond 16 m is confirmed static. Untested on night, real data, and pose noise.
- **Depth provenance contract** is fixed (above). Verified on the held-out eval run only.
- **Former flaky test (FIXED in P2.6):** `tests/test_server.py::test_backpressure_slow_consumer_drops_and_stays_bounded`. It was a timing dependence (a fixed 1.5 s window). The test is now deterministic with the same assertions (`runs/p26/reliability/README.md`).
- Warp drift (nearest-neighbour carried state) is quantified (centroid error 2.08-3.37 m at k=39 on the synthetic cases) and **not fixed**. A partial bilinear prototype helped the turn case and hurt the straight case; it is not adopted.
- The geometry view is a point splat with large holes. There is no mesh or BEV ground overlay server-side (the Three.js UI does draw the BEV ground plane).
- P5 evaluation (held-out splits, PSNR/SSIM of neural view, LPIPS) is NOT_RUN. All results cells in EXPERIMENTS.md are NOT_RUN.
- Pose-noise robustness (P25-B) is NOT_RUN.
- RESEARCH.md: sources 2 (eletric-vehicles, 403) and 11 (nuScenes) could not be fetched, so claims about Tesla UVE and the ~1B diffusion pathway are UNVERIFIED.
- Dashboard (`~/.claude/slp/dashboard`): 62 unit tests and a 49/49 browser suite, Lead-verified. Not re-run by P25-R2; no log file in `docs/logs/`. Real-data run, own browser and screen sizes, live coexistence on 8765 and 8780, and accessibility are open. Hook/settings proposal (activity logger) NOT applied; needs approval.
