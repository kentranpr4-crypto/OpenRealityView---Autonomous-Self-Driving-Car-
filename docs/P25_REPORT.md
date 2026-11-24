# P25 Report: fixed-seed camera-geometry benchmark, verification and documentation (P25-R, amended by P25-R2)

Date: 2026-11-23. Label: SYNTHETIC_BENCH (procedural scenes from `datasets/synthetic.py`). Nothing here is real-world evidence.
Authors: P25-R (export, metrics, first checks); P25-R2 (amendment with Lead-verified facts). Gate statuses are the Lead's decisions. Every amendment is tagged **[R2]**.

Companion files: `docs/P25_GATE.md` (gate table, contradictions, next approval gate), `docs/P25_METRICS.json` (machine-readable metrics, verdicts, provenance), `runs/p25/P25_METRICS_SOURCE.json` (export from `benchmark_p25.py export-source`, four blocks), original P25-R logs `docs/logs/p25_r_*.log`, amendment logs `docs/logs/p25_r2_*.log`.

## 0. Summary

* Overall (Lead decision): **PASS_WITH_LIMITATIONS** for P2.5 (A PASS, B PARTIAL, C PASS, D PASS, E PASS). Next gate: **P3 GPU training, AWAITING_APPROVAL, not started.**
* **[R2] Depth provenance contract violation: FIXED.** Peer B2 changed `src/openrealityview/perception/pipeline.py` line 181 to `depth_inferred_full[n] = inf_f & np.isfinite(depth_out[n])`. The regression test fails before and passes after. Post-fix eval: `depth.inferred_on_nan_px` = 0 (pre-fix 21,891,416). Self-check: PASS.
* **[R2] Primary eval result = post-fix run** (`docs/P25_METRICS.json`, `splits.eval_postfix`). The pre-fix run (`splits.eval`) is kept because it holds the `static_outside_vel_range` ablation.
* **[R2] Accuracy: no change.** On the post-fix default candidate, every metric with a defined paired difference has diff 0 (97 metrics; `runs/p25/compare_eval_postfix/eval_summary.json`). No accuracy improvement is claimed.
* **[R2] Latency: advisory and load-dependent.** Post-fix paired p50 109.2 → 122.9 ms (+13.7 [10.8, 15.9]); pre-fix run 135.5 → 165.5 ms (+30.1 [16.9, 47.8]) at higher load.
* Item 1 (export and metrics JSON): done. Item 2 (`depth.inferred_on_nan_px`): fixed (above). Item 3 (`make smoke`): see below.
* **[R2] Smoke:** the Lead's first full run of the integrated tree had 1 failure among 400 tests: `tests/test_server.py::test_backpressure_slow_consumer_drops_and_stays_bounded`, a timing-dependent test. It passed in 5 isolated reruns and in the next full run (400 passed, 0 skipped). **KNOWN FLAKY, open item.**

## 1. Task A: dataset, baseline freeze, leakage audit, STATUS check (Lead: PASS)

**Done (Lead):** pre-change smoke, dataset validation, baseline freeze, leakage audit F1–F12, STATUS numbers check.

**Evidence and P25-R / P25-R2 checks**

| item | result | evidence |
|---|---|---|
| pre-change smoke | 307 passed, 5 skipped (torch-gated) | `docs/logs/p25_pre_smoke.log` |
| dataset validation | fixture PASS (623 files); tune PASS (3 scenes, 1870 files); eval PASS (6 scenes, 3739 files) | `docs/logs/p25_ac_check_dataset_fixture_a1.log`, `..._scenes_tune.log`, `..._scenes_eval.log` |
| baseline snapshot | sha256 `70e3d4fe…f6d30`, recomputed by P25-R2 (matches `SNAPSHOT_SHA256.txt`); baseline tree hash `e7a8bcac…` recomputed | `runs/baseline_p2/SNAPSHOT_SHA256.txt`, `docs/logs/p25_r2_hashes_now.log` |
| F3 (fixture was the only eval scene; thresholds iterated on it) | the fixture is labelled "seen during P2 development"; held-out dynamic numbers are much lower than on the fixture | `configs/p25_bench.yaml` lines 9-10; `runs/p25/compare_eval_postfix/eval_summary.json`; `runs/p25/compare_fixture_final/fixture_summary.json` |
| STATUS fixture numbers | ground AbsRel median 0.0041, obstacle median 0.2522, BEV IoU drivable 0.840 / static 0.026 / dynamic 0.010, visible 0.801, unknown 0.115, ghost 0.000 vs parked 0.952, precision 0.70, recall 0.35, sign agreement 1.0 reproduce | `docs/logs/p25_ac_a2_eval.log`, `docs/logs/p25_ac_a2_test_perception_prints.log` |
| fixture regeneration | 20 frames in 38.8 s | `docs/logs/p25_ac_a2_fixture_regen.log` |

**Measured held-out numbers (eval, 6 scenes, 120 frames).** Identical in the pre-fix and post-fix runs (all accuracy metrics): dynamic precision 0.125 [0.000, 0.438]; dynamic recall at 16 m 0.044 [0.000, 0.131]; MOTA at 16 m -0.263 [-0.571, -0.025]; IDF1 at 16 m 0.065 [0.000, 0.188]. Source: `runs/p25/compare_eval_postfix/eval_summary.json` (also `runs/p25/compare_eval_final/eval_summary.json`).

**STATUS discrepancies (status after P25-R2)**

* **[R2] RESOLVED, latency range.** STATUS no longer contains the old "p50 121-157 ms" range (checked by P25-R2; it survives only as a quote in the original P25-R text). STATUS now quotes the measured P25 runs, labelled advisory and load-dependent. Two single-run figures are listed as load-dependent too: the A(2) fixture run p50 204.3 ms (`docs/logs/p25_ac_a2_eval.log`, no loadavg recorded) and the in-test p50 158.3 ms, n=14 (`docs/logs/p25_ac_a2_test_perception_prints.log`).
* **[R2] RESOLVED by naming, dynamic precision on the fixture.** Two protocols, both fixture-only (dev), neither held out:
  * (i) `evaluate.py` and the benchmark harness, all 20 frames (0-19): TP 7, FP 3, precision **0.70 [0.40, 1.00]**, recall 0.35 [0.15, 0.55] (`docs/logs/p25_ac_a2_eval.log`; `runs/p25/compare_fixture_final/fixture_summary.json`, `dyn.precision` and `dyn.recall.r16`).
  * (ii) the in-test computation, frames 0-15 (`tests/test_perception.py` line 59, `for i in range(16)`; print at line 87): TP 5, FP 3, precision **0.625**, recall 0.312 (5/16) (`docs/logs/p25_ac_a2_test_perception_prints.log`).
  * STATUS quotes (i). The held-out reference is 0.125 on eval.
* DIFFERS (definition): STATUS gives AbsRel as a per-frame median; the P25 benchmark pools pixels (fixture ground 0.0082, obstacle 0.2684; `runs/p25/compare_fixture_final/fixture_summary.json`). Both are valid; they are not directly comparable.
* **[R2]** The STATUS DIFFERS / NOT_REPRODUCIBLE list was not in P25-R's inputs. The Lead supplied it; it is recorded in section 10.
* NOT VERIFIED by P25-R or P25-R2: browser FPS, WebSocket rate on real hardware, the F1–F12 leakage audit (no artefact in the inputs).

**Limitations:** the fixture is one synthetic scene, seen during development. Held-out evidence is 6 synthetic eval scenes.

## 2. Task B: audits, fixes and regression (Lead: PARTIAL)

**Done (Lead):** audits B1, B2, B5 with findings; masks B6; B7 leak test strengthened; **[R2] depth provenance fix (Peer B2, section 6)**. No accuracy improvement; regression recorded.

**P25-R2 verified**

* **[R2] Provenance fix (was FAIL, now FIXED).** Regression test `tests/test_p25_geometry.py::test_depth_inferred_is_subset_of_finite_depth_and_depth_unchanged` (2 parameter sets) fails before the fix (`docs/logs/p25_b2_test_before_fix.log`: 2 failed) and passes after (`docs/logs/p25_b2_test_after_fix.log`: 2 passed). The diff is `docs/logs/p25_b2_pipeline.diff`. The post-fix eval shows `depth.inferred_on_nan_px` 0.0 [0, 0] (`runs/p25/compare_eval_postfix/eval_summary.json`).
* **[R2] Post-fix eval, the other provenance metrics are unchanged:** `depth.inferred_pixel_fraction` 0.2468, `depth.inferred_point_fraction` 0.2389, `vir.inferred_fraction` 0.2082 (identical in both runs; the fix touches only the per-pixel flag).
* **[R2] Masks (B6):** eval post-fix `cov.mask_violation_cells` 0.0 and `vir.mask_violation_pixels` 0.0 (`runs/p25/compare_eval_postfix/eval_summary.json`); partition violations 0 on fixture and tune_101 (`docs/logs/p25_b_b6_masks.log`).
* **No accuracy change (default candidate vs P2 baseline, eval, post-fix):** all 97 metrics with a defined paired difference (verdicts NO_SIGNIFICANT_CHANGE or REPORT_ONLY) have diff exactly 0 (P25-R2 check: `docs/logs/p25_r2_postfix_vs_final.log`, `docs/logs/p25_r2_key_metrics_extract.log`). Accuracy-related "IMPROVED" claims for the default candidate: **none; UNSUPPORTED if claimed**.
* **[R2] Pre- vs post-fix eval.** The only `src` change recorded between the two candidate runs is the B2 one-line fix (`docs/logs/p25_b2_pipeline.diff`); the candidate tree hash moved from 6688bb to 062f70f3. Of 232 per-variant points (116 metrics × baseline and candidate), 225 are identical. The 7 that differ are `depth.inferred_on_nan_px` (21,891,416 → 0.0) and six latency points (`docs/logs/p25_r2_postfix_vs_final.log`).
* **Vehicle far bias (B2):** signed relative error (d-z)/z of vehicle pixels has median +0.422 (0-10 m), +0.551 (10-20 m), +0.583 (20-30 m) on the fixture (`docs/logs/p25_ac_diag_signed_bias_fixture.log`; `docs/logs/p25_b_b2_depth_error.log`). Eval median over all vehicle pixels: +0.418 [0.379, 0.440] (`runs/p25/compare_eval_postfix/eval_summary.json`, `bias.vehicle_signed_median.ALL`).
* **Root cause (B2b):** the predicted contact sits a median 5 px above the GT bottom (fixture and tune_101/102/103; `docs/logs/p25_b_b2b_bottom_band.log`). At offsets -4 to -1 px from the GT bottom, OTHER_GROUND holds about 50-73 % of the labels. The generator places the car centre 0.3 m above the ground: `CAR_CENTRE_Z_M = 1.1` with the comment "clearance 0.3 m" (`runs/baseline_p2/code/src/openrealityview/datasets/synthetic.py:131`). The 0.3 m is verified from source. **Not fixed (Lead decision):** a fix would overfit the generator's clearance.
* **Warp and ego motion (B5):** nearest-neighbour carried-state centroid error at k=39 is 2.08 m (2 m/s straight), 3.37 m (5 m/s, 10 deg/s); the partial bilinear prototype is better in the turn case (1.48 m vs 3.37 m) and worse in the straight case (2.80 m vs 2.08 m) (`docs/logs/p25_b_b5b_warp_drift.log`, `docs/logs/p25_b_b5c_bilinear_proto.log`, `docs/logs/p25_b_b5_ego_motion.log`). The sign-flipped negative control gives 8.68 m, so the check can fail. Bilinear is **not** adopted. Drift quantified, not fixed.
* **Tracking (B4):** on the fixture, 31 of 120 GT vehicle-frames are matched within 4 m (0.258); 11 id switches; median distinct track ids per GT vehicle 3.5 (`docs/logs/p25_b_b4b_fragmentation.log`).
* **[R2] Regression (advisory, ADVISORY verdicts), primary = post-fix run** (`runs/p25/compare_eval_postfix/eval_summary.json`):
  * `lat.p50_ms` 109.2 → 122.9 ms, diff +13.7 [10.8, 15.9]; `lat.p95_ms` 121.5 → 133.6 ms, diff +12.1 [-1.4, 23.9]; `lat.fps` 9.07 → 8.10, diff -0.97 [-1.14, -0.79]. Worker 1-min loadavg 2.94-3.52 (`docs/P25_METRICS.json`, `splits.eval_postfix.worker_loadavg_1min_range`).
  * **Pre-fix run** (`runs/p25/compare_eval_final/eval_summary.json`): p50 135.5 → 165.5 (+30.1 [16.9, 47.8]); p95 170.6 → 265.5 (+94.9 [40.5, 152.6]); fps 7.38 → 5.67 (-1.71 [-2.18, -1.20]). Worker 1-min loadavg 3.44-6.36 (`docs/P25_METRICS.json`, `splits.eval.worker_loadavg_1min_range`).
  * **Attribution (Lead interpretation, supported in part).** The baseline's own p50 moved from 135.5 ms (pre-fix run) to 109.2 ms (post-fix run) on a lighter machine, and the paired difference shrank from +30 to +14 ms. The provenance pass alone measured p50 11.6 ms (min 10.9, max 12.8; `docs/logs/p25_b2_prov_timing.log`, no loadavg recorded). That is consistent with part of the +14 ms. No isolated ablation of the pass was run, and other candidate changes are not isolated, so the full paired difference is not attributed to the pass by measurement.
  * p95 has noise of the same order as the effect (the baseline's p95 was 312.6 ms in `runs/p25/baseline/eval_summary.json` and 170.6 ms in the final run). The p50 comparison is more stable.
* **Ablation `static_outside_vel_range=True` (labelled, OFF by default, tune-defined; section 3).** Eval paired vs baseline, from the pre-fix run (`runs/p25/compare_eval_final/eval_summary.json`):
  * `bev.static.iou_pooled` 0.0189 → 0.0247, diff +0.00584 [0.00447, 0.00733] IMPROVED. The absolute effect is small.
  * `bev.static.precision` +0.0271 [0.0153, 0.0404] IMPROVED; `bev.static.recall` +0.0061 [0.0046, 0.0076] IMPROVED; `bev.dynamic.iou_pooled` +0.00035 [0.00006, 0.00086] IMPROVED.
  * **Primary `tmp.static_flip_rate` WORSE:** +0.00075 [0.00053, 0.00097]. Latency verdict ADVISORY: p50 +27.8 ms [9.5, 51.0].
  * Eval has 11 IMPROVED and 1 WORSE verdicts across 116 metrics, with no multiple-comparison correction. The IMPROVED rows are correlated (several are views of the same static and drivable layers).
  * **[R2]** The ablation was run on the pre-fix code only (tree 6688bb). It was not re-run after the fix. The fix changes only the provenance flag, and the default candidate's other metrics did not change (above), so the ablation's accuracy rows are not expected to change. That is an inference, not a measurement.
  * The ablation is a trade-off, not a claimed improvement. It stays OFF.
* Pose-noise robustness: NOT_RUN.

**Limitations:** the masks are synthetic-only. Night is not tested. Latency numbers are advisory and not a controlled benchmark.

## 3. Task C: benchmark harness (Lead: PASS)

**Evidence:** `scripts/benchmark_p25.py` (help: `docs/logs/p25_r_help_export.log`, `docs/logs/p25_r_help_analyze.log`); scenes `runs/p25/scenes/{tune,eval}` with `SCENE_PARAMS.json` (`runs/p25/README.md`); configuration `configs/p25_bench.yaml` (sha256 `533ab95e…`, the hash used by the final runs); results `runs/p25/compare_{fixture,tune,eval}_final/` and `runs/p25/compare_eval_postfix/`.

**Design:** tune seeds 101-103; eval seeds 201-206 (held out); fixture scene_0000 seed 1234 (not held out). 20 frames per scene, dt 0.1 s, six cameras, day lighting. Two-stage cluster bootstrap, 2000 resamples, seed 2026, 95 % percentile CI, paired (same resample indices for every variant). Inference and oracle scoring are separate steps; each worker verifies that it imported the requested `src` root.

**P25-R verified**

* Sanity baseline vs identical re-run: 0 non-latency non-zero differences (`docs/logs/p25_ac_sanity_check.log`).
* Re-analysis of the final eval raw file to a new summary: 116 metrics, 580 values, 0 mismatches (`docs/logs/p25_r_reanalysis_eval.log`). Earlier AC3 re-analysis: 98 metrics, 294 values, 0 mismatches (`docs/logs/p25_ac3_reanalysis.log`).
* Baseline metrics across the config hash change (pinned 8e4e5c18 → used 533ab95e): all non-latency metrics reproduce exactly; the 9 mismatches are latency values (`docs/logs/p25_r_cmp_baseline_vs_final_eval.log`).
* Unit tests of the metric math: 24 passed (`docs/logs/p25_ac3_unit.log`).
* **[R2] Export regeneration:** `export-source` with the same three blocks reproduces the previous `P25_METRICS_SOURCE.json` byte for byte. With the `eval_postfix` block added, the three old blocks are unchanged (`docs/logs/p25_r2_export_check.log`, `docs/logs/p25_r2_export_source.log`).

**[R2] Ablation: tune-defined, not pre-registered.** The earlier term "pre-registered" is withdrawn. No pre-registration file exists (`docs/logs/p25_r_prereg_check.log`). What the record shows:

* The flag and its expected trade-off were defined by Peer B on tune. The flag's code comment in `src/openrealityview/perception/tracks.py` lines 73-75 cites `docs/logs/p25_b_harness_tune*.log`.
* `runs/p25/compare_tune_final/tune.json` (tune, flag variant, code 6688bb) has `created_utc` 2026-11-23T07:51:54Z. `runs/p25/compare_eval_final/eval.json` (eval, one run, same code) has `created_utc` 07:54:56Z. So the flag was run on tune with the final code before the single eval run. The JSON times are run starts; the summary file mtimes (14:53 / 14:58 local, the times P25-R originally cited) are run ends.
* Intermediate candidate hashes (`runs/baseline_p2/README.md`, appended section): `814d8d59` and `35a5f007` are the tune runs below; `c2b750ce` appears in `runs/p25/diagnostics_b/paired/{fixture_final,tune_final}`.
* The earlier tune logs `docs/logs/p25_b_harness_tune.log` (candidate code 814d8d59, 06:53Z) and `..._v2.log` (code 35a5f007, 06:55Z) show the same direction (static IoU up, flip rate WORSE) but record no flag variant. The v2 candidate numbers equal the final tune flag-on numbers exactly (static precision 0.44673, IoU 0.01976, flip rate 0.00374; `runs/p25/diagnostics_b/paired/tune_v2/tune_summary.json` vs `runs/p25/compare_tune_final/tune_summary.json`). That suggests v2 ran with the flag on, but this is inferred, not recorded.

**Caveats (Lead):** 6 eval scenes; synthetic only; day only; latency advisory; no multiple-comparison correction.

## 4. Task D: SLP dashboard (Lead: PASS)

**[R2] Lead-verified, not re-run by P25-R2.** Lead re-verified this session: 62 unit tests pass (`python3 -I -m pytest -q ~/.claude/slp/dashboard/tests`); real headless Chrome CDP browser suite 49/49 (`python3 -I ~/.claude/slp/dashboard/tests/browser_check.py`). P25-R2 confirmed the test files exist (`~/.claude/slp/dashboard/tests/test_dashboard.py`, `browser_check.py`). No log file for these runs is in `docs/logs/`; the source is the Lead report. Default port 8780; permission-wait marked INFERRED; `HARNESS.md` updated.

**Open items (Lead):** real-data run; own browser and screen sizes; live coexistence on ports 8765 and 8780; accessibility. The hook and settings proposal (activity logger) is NOT applied and needs approval.

## 5. Task E: torch CPU, shape check, budgets, training gate (Lead: PASS)

**P25-R verified**

* torch 2.14.1+cpu installed in `.venv`. Installation log and pip list: setuptools 59.6.0 → 84.2.1, torch 2.14.1+cpu (`docs/logs/p25_e_install_torch_cpu.log`, `docs/logs/p25_e_pre_install_pip_list.log`, `docs/logs/p25_e_post_install_pip_list.log`). [R2] Lead re-check: `torch.version.cuda` None (Lead report; no log file).
* 5 formerly skipped tests now pass (`docs/logs/p25_e_five_formerly_skipped.log`). 34 tests in `tests/test_torch_models.py` (`docs/logs/p25_r_torch_count.log`).
* Shape and wiring check on CPU: `docs/logs/p25_e_shape_check.log` (images (1,4,6,3,144,256); splat BEV (1,64,240,160); BEV encoder out (1,32,120,80)); fixture calibration matches `cameras_6.yaml` (max |dK| = 0).
* Resize convention: measured intrinsics scale differs from the convention by +0.3 px (`docs/logs/p25_e_resize_convention.log`).

**[R2] Training gate (correction).** The training modules refuse with **exit 3**: `openrealityview.training.train_bev` and `train_renderer`, direct invocation (`docs/logs/p25_e_gate_exit_codes.log`); the Lead re-checked the `AWAITING_GPU_APPROVAL` status and refusal reasons (`docs/logs/p25_lead_gate_bev.log`, `docs/logs/p25_lead_gate_rend.log`). Through `make`, the recipe prints "Error 3" and **make exits 2** (`docs/logs/p25_e_gate_exit_codes.log`, "EXIT=2"). The original text "make exits 3" was wrong and is corrected here. Dry runs exit 0 (module and make).

**[R2] Budget numbers are ESTIMATES, not measurements:** VRAM batch 4 about 2.9 GB fp32 (estimate, 4 GB GPU); GPU-hours 1.38-5.51 h for 20,000 samples x 20 epochs; storage pilot 20 scenes 6.57 GB with fp16 depth; medium 100 scenes 65.7 GB (`docs/logs/p25_e_dryrun_train_bev.log`).

**Latency on CPU:** the P25-E timing was taken with 1-min load average 14.3 before and 15.2 after on 16 CPUs (`docs/logs/p25_e_load_before_timing.log`). Advisory only.

**[R2] NumPy-default renderer latency: CLAIMED, partially supported.**

* `docs/logs/p25_ac_a2_bench_after_numpy_default.log` is **0 bytes** (unchanged).
* A non-empty artefact exists: `runs/p25/a_verify/bench_stdout_after_numpy_default.json`. It records NEURAL_UNTRAINED p50 **18.824 ms**, p95 **22.109 ms** (n=18) and CAMERA_GEOMETRY p50 39.003 ms, with 1-min loadavg 4.24 at start (`docs/logs/p25_r2_checks_misc.log` holds the file content).
* The JSON does not record the renderer backend. "numpy default" is inferred from the file name. The earlier run `runs/p25/a_verify/bench_stdout.json` gives NEURAL_UNTRAINED p50 201.8 ms with 1-min loadavg 7.4 (see section 10, DIFFERS).
* Status: the numbers match the Lead's 18.8/22.1 ms and have a file, but no log, and the backend setting is not recorded. Treat as CLAIMED, single run, not a controlled measurement.

**Claims not re-verified by P25-R or P25-R2:** LSS lift 3.5 px cell-centre offset fix; U-Net He init; unseeded renderer seeded; the 206 MB download. These come from the Lead's Task E record and the test suite.

**NEURAL_UNTRAINED** is still untrained. The torch models have never been trained; they are executed only in tests and shape checks.

## 6. `depth.inferred_on_nan_px` (depth provenance): history and resolution

**6.1 Definition.** `scripts/benchmark_p25.py` (`depth_provenance_sums`, lines 444-462): per frame, `dep|inf_on_nan` = count of pixels where the provenance flag `depth_inferred` is True and `depth` is not finite. Summed over frames and scenes. Direction `none`, verdict `REPORT_ONLY`; the note says "must be 0".

**6.2 Pre-fix measurement (P25-R).**
* Summary: candidate 21,891,416 (`runs/p25/compare_eval_final/eval_summary.json`). Independent re-sum from the raw per-frame sums in `runs/p25/compare_eval_final/eval.json`: 21,891,416, exact match. Per scene: 201: 3,108,780; 202: 3,399,164; 203: 3,988,456; 204: 3,547,740; 205: 3,936,620; 206: 3,910,656 (`docs/logs/p25_r_inf_recount.log`).
* Flagged pixels in total 52,139,524, of which 30,248,108 have finite depth and 21,891,416 have NaN depth: 42.0 % of flagged pixels sit on NaN depth.

**6.3 Root cause.** `src/openrealityview/perception/contracts.py` line 101 says the flag is "Never True where depth is NaN". The provenance pass built `depth_inferred_full` from `stixel_inferred(lab_w, run_w)` alone. `stixel_depth` (`perception/depth.py` lines 135 and 137) sets depth to NaN beyond `max_range_m`, while the run flag stays True there. Reproduction (synthetic labels, no pipeline run): with `max_range_m = 40`, 76 of 76 flagged pixels have NaN depth; with 1000, 0 of 76 (`docs/logs/p25_r_repro_inf_nan.log`).

**6.4 Impact (unchanged by the fix).** Depth error metrics use finite pixels only. `depth.inferred_pixel_fraction` and `depth.inferred_point_fraction` use finite-masked counts. `lift_points` requires finite depth (`perception/multiview.py` line 110), and `vir.inferred_fraction` uses `hit & flag`. Only the per-pixel `PerceptionOutput.depth_inferred` was wrong.

**6.5 [R2] Fix and verification.**
* **Fix (Peer B2, `src/openrealityview/perception/pipeline.py` line 181):** `depth_inferred_full[n] = inf_f & np.isfinite(depth_out[n])`, with a contract comment (diff: `docs/logs/p25_b2_pipeline.diff`). Candidate tree hash now `062f70f3…` (`docs/logs/p25_r2_hashes_now.log`, recomputed by P25-R2 on the current `src`; matches `runs/p25/compare_eval_postfix/eval_summary.json`).
* **Regression test:** fails before (2 failed, `docs/logs/p25_b2_test_before_fix.log`), passes after (2 passed, `docs/logs/p25_b2_test_after_fix.log`).
* **Post-fix eval (Lead run, read by P25-R2):** `depth.inferred_on_nan_px` = 0.0 [0.0, 0.0] (`runs/p25/compare_eval_postfix/eval_summary.json`; log `docs/logs/p25_lead_eval_postfix.log`). Mask violations 0. Accuracy paired differences 0 (section 2).
* **Self-check: PASS** (pre-fix FAIL kept as history). The SCOPE_CHANGE_REQUEST in the original P25-R report has been resolved by this fix.

## 7. Contradictions and resolutions

| # | item | status after P25-R2 | evidence |
|---|---|---|---|
| 1 | B: provenance FAIL | **RESOLVED**: FIXED and verified. B stays PARTIAL (no accuracy improvement; no improvement claimed) | section 2, section 6; `runs/p25/compare_eval_postfix/eval_summary.json` |
| 2 | STATUS latency range | **RESOLVED**: STATUS quotes measured P25 numbers, advisory and load-dependent | section 1; `runs/p25/compare_eval_postfix/eval_summary.json`, `compare_eval_final/eval_summary.json` |
| 3 | dynamic precision: two protocols (0.70 vs 0.625) | **RESOLVED by naming**: both fixture-only (dev). Held-out reference 0.125 | section 1; `docs/logs/p25_ac_a2_eval.log`; `tests/test_perception.py` lines 59, 87 |
| 4 | ablation "pre-registered" | **RESOLVED by renaming**: "tune-defined"; no pre-registration file exists | section 3 |
| 5 | empty log `p25_ac_a2_bench_after_numpy_default.log` | **PARTIALLY RESOLVED**: a non-empty JSON artefact exists with matching numbers; log still empty; backend not recorded. CLAIMED | section 5; `runs/p25/a_verify/bench_stdout_after_numpy_default.json` |
| 6 | stale hashes in `runs/baseline_p2/README.md` | **RESOLVED**: "hash refresh (P25 final)" section appended; historical pins kept | `runs/baseline_p2/README.md`; `docs/logs/p25_r2_hashes_now.log` |
| 7 | smoke count (398) | **UPDATED**: 400 collected after the B2 tests (+2). One known flaky failure, open | section 8 |
| 8 | ablation IMPROVED verdicts | Unchanged: supported by paired CIs under the stated rule; not a default-candidate improvement; primary `tmp.static_flip_rate` WORSE | section 2 |
| 9 | [R2 new] `make` exit code | **CORRECTED**: module exit 3; `make` exit 2 | section 5; `docs/logs/p25_e_gate_exit_codes.log` |
| 10 | [R2 new] tune v1/v2 logs record no flag and ran other code hashes | **DOCUMENTED**: "tune-defined" wording used; the flag-on match in v2 is inferred | section 3; `runs/p25/diagnostics_b/paired/tune_v2/tune_summary.json` |
| 11 | [R2 new] ablation not re-run after the fix | **OPEN** (low risk; inference that the ablation rows are unaffected) | section 2 |
| 12 | [R2 new] "about 0.42" vs 0.425 (Lead DIFFERS item) | **RESOLVED as a source**: 0.4249 is `runs/p25/compare_fixture_final/fixture_summary.json` (`bias.vehicle_signed_median.ALL`). Not found in `docs/logs/` | section 10 |
| 13 | [R2 new] per-pose hit fraction 0.30-0.55 (Lead) | **CORRECTED**: per-pose values in files are 0.285-0.547 across splits (eval 0.296-0.547) | section 10; `docs/logs/p25_r2_checks_misc.log` |

## 8. Smoke (final; Lead run)

| run | result | file |
|---|---|---|
| first full run, final integrated tree | **1 failed, 399 passed**, 57.27 s; `make: *** [Makefile:43: smoke] Error 1` | `docs/logs/p25_lead_final_smoke.log` |
| isolated reruns of the failing test | 5 of 5 passed | `docs/logs/p25_lead_backpressure_rerun.log` |
| full rerun | **400 passed, 0 skipped**, 1 warning, 61.66 s; `check_dataset` RESULT PASS; exit 0 (Lead report; the exit code is not printed in the log) | `docs/logs/p25_lead_final_smoke2.log` |
| earlier P25-R smoke (before the B2 tests) | 398 passed, 0 skipped | `docs/logs/p25_r_smoke_final.log` |

**Known flaky test (open item, not hidden).** `tests/test_server.py::test_backpressure_slow_consumer_drops_and_stays_bounded` asserts `conn.dropped_frame_events > 0` after a 1.5 s window in which a slow consumer (0.2 s per message) meets a fast producer. The outcome depends on scheduling, so the test is timing-dependent. It is a P2-era test that P25 did not change: `runs/baseline_p2/code/tests/test_server.py` and `tests/test_server.py` are identical (P25-R2 `diff`). The Lead reports 1 failure in 7 full-suite runs; P25-R2 could check only the two logs above.

## 9. Reproduction commands

* Original P25-R commands: `docs/logs/p25_r_commands.log`.
* [R2] Amended list, with the post-fix run and the four-block export: `docs/logs/p25_r2_commands.log`. The `eval_postfix` run's argv is reconstructed from its raw `variants` block, as the Lead's argv was not recorded.
* [R2] Metrics JSON build (not in the repository): a small Python script in the P25-R2 scratch directory that reads `runs/p25/P25_METRICS_SOURCE.json` and the raw summaries and writes `docs/P25_METRICS.json`. Output: `docs/logs/p25_r2_metrics_build.log`; integrity check (old blocks unchanged): `docs/logs/p25_r2_metrics_json_check.log`.
* Run from the repository root with `CUDA_VISIBLE_DEVICES=`.

## 10. A(2) DIFFERS / NOT_REPRODUCIBLE / NOT_CHECKED (Lead list, checked by P25-R2)

**DIFFERS**

* Vehicles "about 0.42" in STATUS: the value is 0.425 on the fixture (`runs/p25/compare_fixture_final/fixture_summary.json`, `bias.vehicle_signed_median.ALL` 0.4249), 0.422 in the 0-10 m bin (`docs/logs/p25_ac_diag_signed_bias_fixture.log`), 0.419 in the in-test print (`docs/logs/p25_ac_a2_test_perception_prints.log`). "About 0.42" is consistent with all three.
* NEURAL_UNTRAINED latency differed under the torch auto backend: 201.8 ms p50 (`runs/p25/a_verify/bench_stdout.json`, loadavg 7.4) vs 18.8 ms (`runs/p25/a_verify/bench_stdout_after_numpy_default.json`, loadavg 4.24). The backend is not recorded in either file; the cause is the Lead's attribution.
* "No torch" environment: earlier records say torch is not installed; it is now torch 2.14.1+cpu in `.venv` (`docs/logs/p25_e_install_torch_cpu.log`). Earlier STATUS/DECISIONS lines are historical.
* pytest counts: 307 passed + 5 skipped (pre-P25, torch absent; `docs/logs/p25_pre_smoke.log`) → 389 (Peer B final, torch installed; `docs/logs/p25_b_final_smoke.log`) → 398 (P25-R, +9 benchmark tests, 15 → 24 collected; `docs/logs/p25_r_smoke_final.log`) → 400 (current, +2 provenance tests; `docs/logs/p25_lead_final_smoke2.log`). The 307 → 389 step mixes torch-enabled tests and P25-B tests; the logs do not split it further.

**NOT_REPRODUCIBLE**

* Pre-fix precision 0.05 and about 23 false-dynamic tracks per frame: no artefact in `docs/logs/` or `runs/p25/`. Current held-out values are precision 0.125 and `dyn.false_per_frame` 0.292 (`runs/p25/compare_eval_postfix/eval_summary.json`). Not reproduced.
* CAMERA_GEOMETRY view coverage 0.27-0.50: the pose set is undocumented. The harness per-pose hit fraction (`vir.hit_fraction.*`) is 0.296-0.547 on eval (`runs/p25/compare_eval_final/eval_summary.json`), 0.305-0.537 on the fixture (`runs/p25/compare_fixture_final/fixture_summary.json`), 0.285-0.526 on tune (`runs/p25/compare_tune_final/tune_summary.json`). These are harness measurements, not the P2 record.

**NOT_CHECKED:** virtual-camera pixel diffs, browser FPS, live precompute timing, npm build.

## 11. Not verified / NOT_RUN

* Night lighting (not generated). NOT_RUN.
* Pose-noise robustness (B). NOT_RUN.
* Real-world data of any kind. None used.
* Controlled latency benchmark. Only advisory timings under load (2.9-15).
* GPU measurements of any kind: none. All GPU budget figures are estimates.
* CARLA: not installed; `make collect` exits 3 (`docs/logs/p25_ac_a2_make_collect.log`).
* Dashboard: Lead-verified (section 4), not re-run by P25-R2. Browser suite on GPU hardware not run.
* Leakage audit F1–F12: not in P25-R or P25-R2 inputs.
* Ablation re-run on the fixed tree: NOT_RUN (section 2).
* Flaky test root cause: not investigated (open).
* `git push`: not a git repo, not checked. `~/.claude/settings*.json`: not checked.
* The 206 MB download size and the 3.5 px LSS offset fix: not re-verified.
