# P25 Gate (P25-R, amended by P25-R2, 2026-11-23)

Label: SYNTHETIC_BENCH. Statuses are the Lead's decisions. P25-R and P25-R2 did not change them. **[R2]** marks amendments. Full detail: `docs/P25_REPORT.md`; metrics: `docs/P25_METRICS.json`.

## 1. Per-task gate

| task | status | evidence | verified-by |
|---|---|---|---|
| A: dataset, baseline freeze, leakage audit, STATUS check | PASS | `docs/logs/p25_pre_smoke.log` (307 passed, 5 skipped); `docs/logs/p25_ac_check_dataset_*.log`; `runs/baseline_p2/SNAPSHOT_SHA256.txt`; `docs/logs/p25_r2_hashes_now.log`; `docs/logs/p25_ac_a2_eval.log`; `docs/P25_REPORT.md` section 1 | Lead decided. P25-R: snapshot sha, fixture STATUS numbers, F3 eval numbers. P25-R2: snapshot and baseline tree recomputed. NOT verified: F1–F12 audit (no artefact in inputs). **[R2]** STATUS latency range and dynamic-precision protocols resolved (section 2). |
| B: audits B1/B2/B5, masks B6, leak test B7, regression | PARTIAL | `docs/logs/p25_b_*.log`; `runs/p25/compare_eval_postfix/eval_summary.json` (primary); `docs/logs/p25_b_b6_masks.log`; `docs/logs/p25_b2_*.log` | Lead decided. **[R2] Provenance FAIL is now FIXED and verified** (P25-B2 fix, `src/openrealityview/perception/pipeline.py` line 181; regression test fails before and passes after; post-fix eval `depth.inferred_on_nan_px` = 0). B stays PARTIAL: no accuracy improvement (all paired diffs 0); no improvement claimed. |
| C: benchmark harness, held-out split, paired bootstrap | PASS | `scripts/benchmark_p25.py`; `configs/p25_bench.yaml`; `runs/p25/README.md`; `runs/p25/compare_{fixture,tune,eval}_final/`; `runs/p25/compare_eval_postfix/`; `docs/logs/p25_r_reanalysis_eval.log`; `docs/logs/p25_r2_export_check.log` | Lead decided. P25-R: re-analysis 116 metrics, 580 values, 0 mismatches. **[R2]** export regenerated: old blocks unchanged, `eval_postfix` added. Caveats kept: 6 eval scenes, synthetic, day only, no multiplicity correction. **[R2]** ablation is "tune-defined", not pre-registered (section 2, item d). |
| D: SLP dashboard | PASS | Lead report (`~/.claude/slp/dashboard`) | **[R2] Lead-verified** this session: 62 unit tests pass; browser suite 49/49. Not re-run by P25-R2. No log file in `docs/logs/`. Hook/settings proposal NOT applied. |
| E: torch CPU, shape check, budgets, train gate | PASS | `docs/logs/p25_e_install_torch_cpu.log`; `docs/logs/p25_e_post_install_pip_list.log`; `docs/logs/p25_e_five_formerly_skipped.log`; `docs/logs/p25_e_gate_exit_codes.log`; `docs/logs/p25_e_shape_check.log`; `docs/logs/p25_lead_gate_bev.log`; `docs/logs/p25_lead_gate_rend.log` | Lead decided. **[R2] Lead re-verified** the training gates: module status `AWAITING_GPU_APPROVAL`, refused; module exit 3 (`p25_e_gate_exit_codes.log`); **`make` exits 2** (prints "Error 3"); corrects the earlier "make exit 3". torch 2.14.1+cpu. Budget numbers are ESTIMATES. Renderer numpy-default latency: CLAIMED (section 2, item e). |
| P25-R item 1: export source and metrics JSON | PASS | `runs/p25/P25_METRICS_SOURCE.json` (4 blocks); `docs/P25_METRICS.json`; `docs/logs/p25_r2_export_source.log`; `docs/logs/p25_r2_metrics_build.log`; `docs/logs/p25_r2_metrics_json_check.log` | P25-R, updated P25-R2. Built from the exported source. Reconstructed argv for the post-fix run is marked. |
| P25-R item 2: `depth.inferred_on_nan_px` | **PASS** (was FAIL) | `runs/p25/compare_eval_postfix/eval_summary.json` (0.0 [0,0]); `runs/p25/compare_eval_final/eval_summary.json` (pre-fix 21,891,416); `docs/logs/p25_b2_test_before_fix.log`; `docs/logs/p25_b2_test_after_fix.log`; `docs/logs/p25_lead_eval_postfix.log` | **[R2]** Fixed by P25-B2. Pre-fix FAIL kept as history. Paired diffs on the default candidate remain 0 (`docs/logs/p25_r2_postfix_vs_final.log`). |
| P25-R item 3: `make smoke` | PASS, with **KNOWN FLAKY** open item | `docs/logs/p25_lead_final_smoke.log` (1 failed, 399 passed); `docs/logs/p25_lead_backpressure_rerun.log` (5/5 passed); `docs/logs/p25_lead_final_smoke2.log` (400 passed, 0 skipped, dataset PASS) | **[R2]** Lead verified. Flaky test: `tests/test_server.py::test_backpressure_slow_consumer_drops_and_stays_bounded`, timing-dependent, P2-era (unchanged in P25: `tests/test_server.py` identical to the frozen baseline), not fixed in P25. |

**Overall (Lead decided): PASS_WITH_LIMITATIONS for P2.5** (A PASS, B PARTIAL, C PASS, D PASS, E PASS).

Limitations behind the overall status: synthetic data only (fixture and procedural scenes); held-out evidence is 6 eval scenes; no accuracy improvement in the default candidate; latency is advisory and load-dependent; night, pose noise, real data, and GPU measurements are NOT_RUN; one known flaky timing test (open).

## 2. Contradictions and resolutions

Lead items (a)–(g) first, then the contradictions P25-R2 found.

**(a) B provenance FAIL → FIXED and verified.** B stays PARTIAL. No improvement claim is made from the fix: the fix changes only the provenance flag. Evidence: `docs/P25_REPORT.md` section 6; `docs/logs/p25_b2_test_before_fix.log` (2 failed), `docs/logs/p25_b2_test_after_fix.log` (2 passed); `runs/p25/compare_eval_postfix/eval_summary.json`.

**(b) STATUS latency range → replaced with measured P25 numbers, labelled advisory and load-dependent.** The old "p50 121-157 ms" range was already absent from STATUS. STATUS now quotes the post-fix run (p50 109.2 → 122.9 ms, +13.7 [10.8, 15.9]) and the pre-fix run (135.5 → 165.5 ms, +30.1 [16.9, 47.8]), with loadavg. Source: `runs/p25/compare_eval_postfix/eval_summary.json`, `runs/p25/compare_eval_final/eval_summary.json`. The single-run figures 204.3 ms (`docs/logs/p25_ac_a2_eval.log`) and 158.3 ms (`docs/logs/p25_ac_a2_test_perception_prints.log`) are also listed as load-dependent.

**(c) Dynamic precision: two protocols, both fixture/dev-only, not held out.**
* `evaluate.py` and the benchmark harness, frames 0-19 (all 20): TP 7, FP 3, precision **0.70** [0.40, 1.00], recall 0.35 [0.15, 0.55]. Sources: `docs/logs/p25_ac_a2_eval.log`; `runs/p25/compare_fixture_final/fixture_summary.json`.
* In-test computation, frames 0-15 (`tests/test_perception.py` line 59, `range(16)`): TP 5, FP 3, precision **0.625**, recall 0.312 (5/16). Source: `docs/logs/p25_ac_a2_test_perception_prints.log`.
* Held-out reference: eval precision 0.125 [0.000, 0.438] (`runs/p25/compare_eval_postfix/eval_summary.json`).

**(d) Ablation "pre-registered" → renamed "tune-defined".** The flag and its expected trade-off were defined by Peer B on tune: the code comment in `src/openrealityview/perception/tracks.py` lines 73-75 cites `docs/logs/p25_b_harness_tune*.log`. The tune logs `docs/logs/p25_b_harness_tune.log` and `_v2.log` ran earlier code states (hashes 814d8d59 and 35a5f007) and record no flag. The flag variant was run on tune with the final code (`runs/p25/compare_tune_final/tune.json`, created 07:51:54Z) before the single eval run (`runs/p25/compare_eval_final/eval.json`, created 07:54:56Z). **No formal pre-registration file exists** (`docs/logs/p25_r_prereg_check.log`).

**(e) Empty log `docs/logs/p25_ac_a2_bench_after_numpy_default.log` (0 bytes).** The numpy-default renderer latency (18.8 / 22.1 ms) is **CLAIMED, not verified**. A non-empty JSON artefact exists with the same numbers (`runs/p25/a_verify/bench_stdout_after_numpy_default.json`: NEURAL_UNTRAINED p50 18.824, p95 22.109, n=18), but the renderer backend is not recorded in it. Single run, shared host.

**(f) Stale hashes in `runs/baseline_p2/README.md`.** A "hash refresh (P25 final)" section is appended; the original pinned values are kept and labelled historical. Current values (`docs/logs/p25_r2_hashes_now.log`): config `533ab95e…` (matches the file and the final runs); candidate tree `062f70f3…` (post-fix; pre-fix `6688bb…`); baseline tree `e7a8bcac…`; snapshot `70e3d4fe…` unchanged.

**(g) A(2) DIFFERS / NOT_REPRODUCIBLE / NOT_CHECKED (Lead list).**
* DIFFERS:
  * "Vehicles about 0.42" is 0.425 on the fixture (`runs/p25/compare_fixture_final/fixture_summary.json`, `bias.vehicle_signed_median.ALL` 0.4249). 0.422 in the 0-10 m bin (`docs/logs/p25_ac_diag_signed_bias_fixture.log`).
  * NEURAL_UNTRAINED latency differed under torch auto backend: 201.8 ms (`runs/p25/a_verify/bench_stdout.json`) vs 18.8 ms (`runs/p25/a_verify/bench_stdout_after_numpy_default.json`). Backend not recorded in either file; the cause is the Lead's attribution.
  * "No torch" environment: earlier records; torch 2.14.1+cpu is now installed (`docs/logs/p25_e_install_torch_cpu.log`).
  * pytest counts: 307 (pre-P25) → 389 → 398 → 400 (current). Explained in `docs/P25_REPORT.md` section 10.
* NOT_REPRODUCIBLE:
  * Pre-fix precision 0.05 and about 23 FP per frame: no artefact in `docs/logs/` or `runs/p25/`. Current `dyn.false_per_frame` is 0.292 (`runs/p25/compare_eval_postfix/eval_summary.json`).
  * CAMERA_GEOMETRY view coverage 0.27-0.50: pose set undocumented. The harness per-pose hit fraction is 0.296-0.547 on eval (`runs/p25/compare_eval_final/eval_summary.json`), 0.285-0.526 on tune (`runs/p25/compare_tune_final/tune_summary.json`). The Lead's "0.30-0.55" is a rounded summary of these per-split ranges (tune min 0.285 is outside it).
* NOT_CHECKED: virtual-camera pixel diffs, browser FPS, live precompute timing, npm build.

**Contradictions found by P25-R2 (not in the Lead list):**
* `make train-bev` / `make train-renderer` exit code: STATUS and the P25-R gate said 3. The module exits 3; `make` exits 2 (`docs/logs/p25_e_gate_exit_codes.log`). Corrected.
* Ablation was run on the pre-fix code only; not re-run after the fix (open; inferred unaffected).
* Dashboard evidence: the Lead's 62 and 49/49 results have no log in `docs/logs/`. Marked Lead-verified.

## 3. Fix status: depth provenance (formerly the SCOPE_CHANGE_REQUEST)

**Resolved.** Peer B2 made the change in `src/openrealityview/perception/pipeline.py` line 181: `depth_inferred_full[n] = inf_f & np.isfinite(depth_out[n])`. Acceptance met: `depth.inferred_on_nan_px` = 0 on eval; mask violations 0; the default candidate's paired differences stay 0 for all accuracy metrics (`docs/logs/p25_r2_postfix_vs_final.log`). Evidence: `docs/logs/p25_lead_eval_postfix.log`, `runs/p25/compare_eval_postfix/eval_summary.json`.

## 4. Next gate: P3 GPU training, AWAITING_APPROVAL (NOT started)

Nothing has been trained. No GPU was used. P25-R and P25-R2 do not start, approve, or schedule training. Modules refuse (exit 3; `make` exit 2).

What the user must approve before any GPU job (see `docs/RUN_APPROVAL.md` for the checklist):

1. Start of GPU training for `make train-bev` (`configs/train_bev.yaml`, sha256 `c6ccc596…`) and/or `make train-renderer` (`configs/renderer.yaml`, sha256 `61f71ad6…`). Both currently refuse. The gate needs the CLI flag `--i-have-gpu-approval`, the env token `ORV_GPU_APPROVAL_TOKEN`, and an untracked `.local/gpu_approval.json`.
2. Hardware: RTX 3050 Laptop, 4 GB. Budget is an ESTIMATE only: 1.38-5.51 GPU-hours for 20,000 samples x 20 epochs; VRAM about 2.9 GB at batch 4 (fp32, estimate).
3. Data scale: pilot (20 scenes, +depth fp16 about 6.6 GB) or medium (100 scenes, about 65.7 GB with depth). Both are estimates from `docs/logs/p25_e_dryrun_train_bev.log`.
4. Whether training on synthetic data alone is acceptable. All evidence is synthetic (SYNTHETIC_BENCH).

Approval of a GPU job also means approving cloud or expensive compute if the job is moved off this machine. This package has not requested that.

## 5. NOT_RUN and open items

* Night lighting, pose-noise robustness, real data, controlled latency benchmark, GPU measurements, CARLA (not installed; `make collect` exits 3), P5 held-out evaluation (PSNR/SSIM/LPIPS).
* Flaky test `test_backpressure_slow_consumer_drops_and_stays_bounded`: open; root cause not investigated.
* Dashboard tests not re-run by P25-R2 (Lead-verified). Browser on GPU hardware not run.
* Leakage audit F1–F12: not in P25-R or P25-R2 inputs.
* Ablation `static_outside_vel_range=True`: OFF by default; tune-defined; its eval IMPROVED verdicts are supported by paired CIs under the stated rule, but the primary `tmp.static_flip_rate` is WORSE. Not re-run on the post-fix code.
