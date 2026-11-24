# P26 Report: simulation fidelity and generalization recovery

Date: 2026-11-23. Label: SYNTHETIC_BENCH and SYNTHETIC_FIXTURE. All data is procedural. Nothing here is real-world evidence.
Author: P26 Lead (integration and verification). Peers: P26-A and A2 (generator), P26-B (evaluation), P26-B2 (perception attempt), P26-C (ML readiness), P26-D (reliability), P26-E (hook feasibility).
Companion files: `docs/P26_GATE.md`, `docs/P26_METRICS.json`, `docs/P26_SIM_FIDELITY.md`, `docs/P26_DATA_AUDIT.md`, `docs/P3_GPU_APPROVAL.md`, `docs/SLP_HOOK_PROPOSAL.md`, `runs/p26/README.md`, `runs/p26/reliability/README.md`, `docs/logs/p26_*.log`. Commands: `docs/logs/p26_commands.log`.

## 0. Summary

* **Overall: PASS_WITH_LIMITATIONS.** A PASS, B PASS (the verdict on improvement is UNSUPPORTED), C PASS, D PASS_WITH_LIMITATIONS, E PASS (feasibility only; not wired). Next gate: P3 GPU, AWAITING_APPROVAL, with blockers (`docs/P3_GPU_APPROVAL.md`).
* **Floating-vehicle defect fixed at the source** (the generator, not perception). Cause: vehicles had no wheels, and the oracle box was the floating body (bottom at 0.3 m). Vehicles now have four wheels touching z = 0, and the oracle box bottom is at road level. 80 invariant tests were added. 26 of them fail on the old generator, which shows the tests catch the defect.
* **The data fix explains part of the far bias, not all of it.** In a seed-paired ablation with baseline perception, the vehicle signed-bias median drops from 0.407 to 0.338 (diff **-0.069 [-0.097, -0.033]**). The rest is a perception limitation: the pipeline segments tyres as ground, so its "contact" is the body sill (median GT height 0.31 m).
* **Generalization evidence rebuilt.** The split manifest was hashed before any data or tuning (sha256 `f1c4d95a…`). New fixed-generator scenes: tune 4, val 6, test 10. The test split was evaluated **once** (ledger has 1 line). The frozen P2.5 candidate equals the frozen P2 baseline on every non-latency metric on all splits. **Improvement: UNSUPPORTED.** No new perception candidate was produced.
* **Flaky test root-caused.** It was a test-timing dependence, not a server bug. The test is now deterministic, and its assertions are unchanged. Independent Lead stress run: legacy test 6/45 failures, fixed test 0/45. Peer campaign: 98/240 vs 0/200.
* **ML readiness (CPU).** A loader separates inputs from targets, and leak tests catch planted leaks. The forward/backward smoke test passes. The pre-registered overfit check PASSES (loss 1.479 → 0.039 in 200 steps). No GPU was used, and the gates still refuse.
* **Hook prototype.** 52 tests pass. It never emits a decision and fails open. Active settings are unchanged (sha256 `f53b8a63…` before and after). The settings diff is in the proposal, not applied.
* **Final integrated `make smoke`: 545 passed, 0 failed, 0 skipped, dataset PASS** (`docs/logs/p26_lead_final_smoke.log`). Pre-change: 400 passed (`docs/logs/p26_lead_pre_smoke.log`).

## 1. Section A: simulation fidelity (PASS)

**Root cause (verified).** `CAR_CENTRE_Z_M = 1.1` with extent 1.6 m put the oracle box bottom at 0.3 m. The 0.3 m was body clearance, but wheels were never modelled. Renderer and oracle shared the floating geometry, so the existing GT-vs-render tests could not detect it. Evidence: `docs/logs/p26_a_probe_baseline_geometry.log` (lowest vehicle pixel median z 0.386 m; road directly below in 15 of 15 columns). The legacy fixture audit finds 140 bottom violations (7 actors × 20 frames at 0.3 m; `docs/logs/p26_a_audit_legacy_fixture.log`). P26-C independently found all 1,200 legacy vehicle boxes at a 0.30 m bottom (`runs/p26/ml/audit_labels.json`).

**Fix (`src/openrealityview/datasets/synthetic.py`).**
* Vehicles and the ego are now body + cabin + four wheel boxes. Wheels are SEM_VEHICLE with the same instance id, and wheel bottoms are at z = 0.
* `CAR_CENTRE_Z_M` = 0.8 = extent/2. The oracle box bottom is 0, and the actor extent equals the union of the rendered primitives.
* Body sill (clearance) is 0.3 m by default. The cabin top is 1.6 m (it was 1.9 m, above the documented 1.6 m extent).
* Seeded, recorded variation fields were added: vehicle size scale, s/lateral jitter, sun azimuth, ambient/diffuse scale, rig rotation/translation jitter, and a per-vehicle clearance range (A2). All default to no variation; the default output is byte-identical to before A2 (`docs/logs/p26_a2_default_digest_*.log`).
* Rig jitter is applied before the calibration is written. The stored calibration equals the rendering rig exactly (`scripts/p26_b_verify_rig.py`, max error 0.0).

**Lead decision:** keep the physics (the sill gap is real) and do not lower clearance to flatter perception. Clearance varies per vehicle in [0.12, 0.30] m for the P26 scenes. This range is a DESIGN_ASSUMPTION (plausible car-to-SUV range, not sourced).

**Evidence.**
* `tests/test_sim_invariants.py`: 80 tests. They cover grounding (wheel contact z = 0, bbox bottom 0) for all vehicles and frames, extent = union of primitives, dimensions, GT-depth reprojection, segmentation vs projection, six-camera extrinsics (det +1, orthonormal, optical convention, YAML mounts), handedness, variation determinism, and byte identity.
* On the frozen baseline generator: 26 failed, 16 passed (`docs/logs/p26_a_invariants_BASELINE_regression.log`).
* `scripts/p26_sim_audit.py` (dataset-on-disk audit):
  * PASS on the fixed-generator exports and the fidelity-ablation fixed data.
  * FAIL on the legacy fixture and the legacy-generator ablation (560 bottom violations), as expected.
  * On P26 tune/val/test, the only FAIL is `dimension_plausible`. Vehicle scale up to 1.20 gives widths up to 2.27 m, against the audit's 2.2 m window. Lead decision: such widths are plausible for vans and light trucks, and the window is an assumption. The data is kept (manifest v1 unchanged), and this is recorded as a known audit deviation, not a geometry defect.
* One existing test (`tests/test_dataset.py::test_renderer_geometry_reverse_check`) did not allow for wheel pixels. A2 added wheel membership with an unchanged 0.1 margin; the inside fraction went from 0.946 to 1.000.

**Correction recorded (Lead).** `docs/P26_SIM_FIDELITY.md` section 8 reports "+0.010 at tyre columns". That figure uses the oracle mask. The camera-only pipeline segments tyre pixels as ground 77 % of the time (B2, `docs/logs/p26_b2_veh_label_by_height.log`), so it does not achieve that. An amendment note was added in the file.

**Limitations.** Box wheels, no shadows, flat road. The 0.3 m default and the [0.12, 0.30] range are unsourced. The per-vehicle clearance is not in the on-disk oracle schema; it is only in `SCENE_PARAMS.json` / `variation_record()`. Rain is cosmetic. Night is not generated. The byte-identity test digests are machine-specific (numpy 2.2.6).

## 2. Section B: generalization evidence (PASS; improvement UNSUPPORTED)

**Partitions.** `runs/p26/splits/SPLIT_MANIFEST.json`, sha256 `f1c4d95a082689c48d57c0dc7e045e1736556964c170118f05880d3797dda54e`, created 2026-11-23T09:47:20Z. Generation started at 09:48:55Z. There was no tuning before or after it.

| split | seeds | scenes / frames | role |
|---|---|---|---|
| p26_tune | 3101-3104 | 4 / 80 | development |
| p26_val | 3201-3206 | 6 / 120 | selection only (no candidate was submitted) |
| p26_test | 3301-3310 | 10 / 200 (2 out-of-family radii: 220 m, 450 m) | untouched; evaluated once by the Lead |
| historical | 201-206 (P2.5 eval) | 6 / 120 | HISTORICAL_LEGACY_GENERATOR, not pristine |
| fidelity ablation | 3101-3104, variation off | 4 / 80 × 2 generators | data-only attribution |

* Scene parameters are drawn from the manifest seed:
  * road radius from {straight, 150, 300, 600} m
  * ego speed 8-13 m/s
  * rain with p = 0.2 (drawn only once, see limitations)
  * all variation fields on
* Config `configs/p26_bench.yaml` (sha256 `9ecee428…`) has metric definitions identical to P2.5.
* Disjointness was checked over 8 seed groups.

**Test guard.** `scripts/benchmark_p25.py` refuses `p26_test` without `--final-test` and a matching freeze record. The Lead verified the refusal (`docs/logs/p26_lead_test_guard_refusal.log`, exit 1). Freeze record: `runs/p26/frozen/p26_test_freeze.json` (baseline tree `e7a8bcac…`, p25cand tree `cfdf6ad3…`). Ledger: 1 line.

**Back-compatibility.**
* Re-analysis of the P2.5 post-fix eval raw data: 0 mismatches in 348 values.
* Historical rerun vs the stored P2.5 numbers: 0 non-latency mismatches.
* P2.5 scene regeneration through the edited script: byte-identical.
* Tune sanity (baseline vs baseline rerun): 0/98 non-zero differences.

**Results (baseline point [95 % CI]; p25cand − baseline = 0 exactly on every non-latency metric in every split).** Sources: `runs/p26/bench/{tune,val,test,historical}/*_summary.json`, `runs/p26/bench/test_subsets/`, `runs/p26/bench/KEY_METRICS.md`.

| metric | val (6) | **test (10, once)** | test in-family (8) | test OOD radius (2) | historical (6, legacy gen) |
|---|---|---|---|---|---|
| depth AbsRel ground | 0.0078 [0.0073, 0.0084] | 0.0079 [0.0075, 0.0084] | 0.0080 | 0.0076 | 0.0080 [0.0075, 0.0086] |
| depth AbsRel obstacle | 0.261 [0.232, 0.298] | 0.245 [0.229, 0.262] | – | – | 0.268 [0.257, 0.280] |
| depth AbsRel vehicle | 0.514 [0.308, 0.929] | 0.393 [0.308, 0.523] | 0.404 | 0.347 | 0.436 [0.423, 0.452] |
| depth RMSE vehicle (m) | 5.89 [4.11, 8.34] | 4.85 [4.09, 5.69] | – | – | – |
| vehicle AbsRel by GT depth 0-10 / 10-20 / 20-30 / 30-50 m (test) | | 0.381 / 0.502 / 0.448 / 0.210 | | | |
| vehicle signed-bias median | +0.237 [0.208, 0.342] | +0.248 [0.204, 0.312] | +0.239 | +0.302 | +0.418 [0.379, 0.440] |
| dyn precision | 0.000 [0, 0] | 0.394 [0.149, 0.537] | 0.421 | 0.000 | 0.125 [0, 0.438] |
| dyn recall ≤16 m | 0.000 [0, 0] | 0.487 [0.233, 0.652] | 0.487 | not computable | 0.044 [0, 0.131] |
| MOTA ≤16 m | -1.41 [-5.55, -0.02] | -0.30 [-1.32, 0.05] | -0.22 | not computable | -0.26 [-0.57, -0.03] |
| IDF1 ≤16 m | 0.000 | 0.388 [0.154, 0.541] | – | – | 0.065 [0, 0.188] |
| BEV IoU drivable / static / dynamic | 0.808 / 0.023 / 0.008 | 0.852 / 0.026 / 0.012 | 0.847 / – / – | 0.869 / – / – | 0.851 / 0.019 / 0.007 |
| BEV unknown fraction (D) | – | 0.097 [0.081, 0.112] | | | |
| mask violations (cells / pixels), inferred-on-NaN px | – | 0 / 0, 0 | | | 0 / 0, 0 |

Reading:
* There is no difference between baseline and p25cand anywhere (all non-latency CIs are [0, 0]). **Improvement over the P2 baseline: UNSUPPORTED.**
* Dynamic detection is highly scene-dependent: recall ≤16 m is 0.000 on val but 0.487 [0.233, 0.652] on test. With 6-10 scenes, this spread means held-out dynamic performance is not reliably estimated. Neither number should be quoted alone.
* B2 found that on tune the dynamic tracks are mostly spurious: 4.2 % lie within 4 m of any GT vehicle, and 0 of 36 movers within 16 m are matched (`docs/logs/p26_b2_diag_dyn_match_tune.log`).
* Vehicle depth stays biased far (median +0.24 on new data, +0.42 on legacy data).

**Fidelity ablation (legacy vs fixed generator; baseline perception; seed-paired, 4 scenes, 80 frames; `runs/p26/bench/ablation/ablation_table.md`).**
* Vehicle signed-bias median: 0.407 → 0.338, diff -0.069 [-0.097, -0.033]. The 20-30 m bin drops by 0.183 [0.101, 0.255].
* Vehicle AbsRel overall: -0.017 [-0.051, +0.022], no significant change. At 30-50 m: -0.140 [-0.176, -0.099].
* Vehicle RMSE: +0.51 m [+0.21, +0.82] (worse). Obstacle RMSE: +0.30 m [+0.25, +0.36] (worse).
* Drivable IoU: -0.009 [-0.014, -0.003].
* Dynamic and tracking: no significant change.

These are changes in the data, not in perception. The new wheel pixels add low, near vehicle pixels that the stixel model gets wrong in its own way. Attribution: the data defect accounts for part of the P2.5 far bias. The remaining bias of about +0.34 at 0.3 m clearance comes from the sill contact.

**Perception attempt (P26-B2, bounded): no candidate produced.**
* Idea (a), blob-lowest ground contact, was falsified on tune. Every lowest obstacle pixel is the sill, and "grounded" columns are not better (+0.37 vs +0.29).
* Idea (b), dynamic detection, was diagnosed on tune as a detection failure (spurious tracks, not a matching-radius issue). The root cause was not found.
* Val was not run for any candidate, and no selection rule was needed. The `src` perception tree is unchanged (tree hash `cfdf6ad3…` = p25cand).

**Limitations.**
* 4/6/10 scenes, so scene-level CIs are wide.
* Rain was drawn for 1 of 20 new scenes (0 in val and test), so weather is effectively untested.
* Day only.
* Two OOD scenes are too few for a family claim.
* No multiple-comparison correction.
* Latency in these runs is advisory (load up to about 21 during B's runs).
* Pre-existing issue: `runs/baseline_p2/MANIFEST.sha256` mismatches 7 `runs/p25` summaries that were rewritten during P2.5 (13:29 local, after the manifest at 13:28). They were not modified in P26; the full pre-P26 hash list `runs/p26/PRESERVED_PRE_P26.sha256` (7,123 files) still verifies.

## 3. Section C: P3 ML readiness (PASS)

* **Loader:** `src/openrealityview/training/data.py` builds inputs only from `InferenceFrame` (allow-list validated), and targets and masks from `OracleTargets`. `training/baseline.py`: `model_forward` takes inputs only, and `bev_loss` is the only consumer of targets.
* **Leak tests:** `tests/test_p26_ml_leak.py` (31 tests). Static import checks, forward-signature checks, a target-perturbation invariance test, and an input allow-list. In a scratch copy, the planted leaks (an oracle import in `lss_bev.py` and a target inside the inputs) gave 10 failures as intended (`docs/logs/p26_c_planted_leak_run.log`). `tests/test_no_oracle_leak.py` was not weakened.
* **CPU forward/backward smoke:** `tests/test_p26_ml_smoke.py`, 6 tests.
* **Overfit sanity (pre-registered).** Criterion `runs/p26/ml/OVERFIT_CRITERION_v2.json` (registered 08:52:57Z, sha256 `2dc1f8f7…`, run 08:55:02Z): finite losses, final/initial ≤ 0.30, drivable IoU ≥ 0.80, wall time ≤ 600 s. Setup: 2 fixture frames, 72×128, T = 2, 200 AdamW steps, 4 threads.
  * Loss 1.479 → 0.0393 (ratio 0.027), IoU 0.999. **PASS.**
  * v1 (lift mask; registered earlier) also PASSES: 1.481 → 0.0382.
  * The change from v1 to v2 is documented: the lift mask aliased observability (27 % vs 98 %).
  * This is memorization of a fixed batch, not generalization.
* **Model fix (accepted):** `models/lss_bev.py` now accepts per-sample warp grids. Before, sample 0's ego motion was applied to the whole batch, a latent bug for batch > 1. A regression test covers it.
* **Measured on CPU** (144×256, T = 4, 6 cameras, 4 threads, under load): 142,219 params; training step 0.68 / 1.75 / 3.83 s at batch 1 / 2 / 4; saved-for-backward 347 / 693 / 1384 MB.
* **ESTIMATED:** GPU VRAM at batch 4 fp32 is 2.0-3.4 GB (borderline on 4 GB). The other GPU-time estimates are in `docs/P3_GPU_APPROVAL.md`.
* **Gate:** `make train-bev` still refuses (make exit 2, module exit 3; `docs/logs/p26_lead_gate_bev.log`). `training/gate.py` and `train_*.py` are unchanged.
* **Blockers for P3:**
  * no training loop exists (B1)
  * torch is CPU-only, and a CUDA wheel is an approval item (B2)
  * no held-out road family (B4)
  * the config is a placeholder (B5/B6)
  * `docs/RUN_APPROVAL.md` is stale (B7)
  * B3 (legacy labels) is resolved for new data.

## 4. Section D: reliability (PASS_WITH_LIMITATIONS)

**Flaky test.**
* `test_backpressure_slow_consumer_drops_and_stays_bounded` ran a fixed 1.5 s wall window. If the producer starts slowly (cold first call or a host stall), no drop occurs in time and the test reads `assert 0 > 0`.
* No server defect: counters, lane bounds and connection cleanup held in all runs.
* Fix: the test now ends on observed state (≥ 1 drop and ≥ 1 send, minimum window 1.5 s, deadline 30 s), with the same five assertions. `src/openrealityview/server/` is unchanged.
* Peer stress: legacy 98/240 (40.8 %), fixed 0/200 (Wilson 95 % upper bound 1.9 %) across none / jitter / stall / GIL-hog / cpu-burn / combined (`runs/p26/reliability/stress_{before,after}.json`).
* Lead independent rerun (seed 7777, 15 per block, none / producer_stall / cpu_burn): legacy 6/45 (all producer_stall, all the drops assertion), fixed 0/45 (`docs/logs/p26_lead_stress_{legacy,current}.log`).
* `tests/test_server.py` passed 20 of 20 in a loop.

**Controlled latency** (`runs/p26/reliability/latency_final.json`, `docs/logs/p26_lead_latency_final.log`; Lead run, no Peers active).
* Host: i7-12650H, 16 logical CPUs, governor powersave (not changeable without root), turbo on, 15.3 GB RAM.
* Setup: cores 0-3 pinned, 1 BLAS thread, 30 warmup frames, 200 timed frames per run, 10 runs per variant, interleaved ABAB on the fixture scene.
* Load: average 5.2 at start. A foreign Python process used about 100 % of one core, plus Chrome. Neither is ours, and neither was stopped.

| variant | p50 median of 10 runs [boot 95 %] (min-max) | p95 median | run-to-run CV of p50 |
|---|---|---|---|
| baseline (P2) | 145.8 ms [133.8, 147.4] (121.3-148.9) | 159.6 ms | 6.9 % |
| candidate (`src`) | 151.7 ms [142.9, 160.7] (138.8-166.0) | 176.5 ms | – |
| paired (cand − base) | p50 +8.1 ms [-0.9, 22.5] (per-pair -8.4 to +37.8) | p95 +20.0 ms [14.1, 23.5] | – |

* The p50 difference is not significant. The p95 increase is consistent with the P2.5 provenance pass (about 11.6 ms, measured in P2.5).
* It is still a shared host, so these numbers do not transfer to another machine.
* The script reports `threads_per_core: 1`; lscpu says 2. That field is not trusted.

**Dashboard.**
* Lead re-run: unit tests 62 passed; real headless Chrome suite 49 of 49 passed (`docs/logs/p26_lead_dashboard_{tests,browser}.log`).
* Peer D read-only security review found no defect: loopback-only bind, mutating methods 405, foreign Host 403, fixed-name static whitelist, no shell execution.
* Non-defect notes: discovery follows symlinks under `~/.claude/projects` (only `*.jsonl`, redacted); a demo instance killed with SIGTERM leaves a `/tmp` demo tree. No dashboard file was changed.

## 5. Section E: SLP PermissionRequest hook feasibility (PASS, feasibility only)

* **Verified against the local Claude Code 2.1.214 binary** (strings, read-only):
  * the event name `PermissionRequest`
  * the stdin fields
  * the decision parser path `hookSpecificOutput.decision`, applied only if present
  * the timeout in seconds, default 600 s
* **UNVERIFIED for 2.1.214** (from current docs only): exit 2 not honoured; matcher `*` semantics; firing on auto-deny; sandboxed network not reported; async; settings merge. Facts table: `docs/SLP_HOOK_PROPOSAL.md` section 2.
* **Prototype** `~/.claude/slp/harness/hooks_proto/permission_request_logger.py` (stdlib only):
  * stdout always empty, stderr silent, always exit 0
  * internal deadline; stdin capped, with a timeout
  * allow-listed metadata only: hashed session and cwd, tool name, input key names, suggestion types (no `ruleContent`, no tool input values); a redaction pass on top
  * 0600/0700 permissions; size rotation (1 MB, keep 3); kill switch
* **Tests:** 52 passed (Peer log and Lead re-run, `docs/logs/p26_lead_hook_tests.log`), including planted secrets absent from the log bytes and stdin held open < 1.5 s.
* **Not wired.** `~/.claude/settings.json` sha256 `f53b8a63…` is unchanged; it has no PermissionRequest entry. No real log directory was created.
* **Proposal:** the exact settings diff (matcher `*`, timeout 5) is in `docs/SLP_HOOK_PROPOSAL.md`, status PROPOSED, AWAITING USER APPROVAL. Live behaviour is UNVERIFIED until a supervised install test.
* **Side finding:** `~/.claude/slp/harness` `test_rollback.py` has 5 failures from pre-existing drift (the backup fixture no longer matches live `~/.claude`). It was not caused by P26 and is not fixed.

## 6. Plan changes and decisions (Lead)

1. Peer A's open decision → keep the physical sill and add per-vehicle clearance variation (A2). Reason: lowering the constant would tune the data to perception.
2. Peer C's challenge "regenerate fixture and P25 scenes" → rejected. The user required legacy data to stay as labelled legacy. New data is in `runs/p26/scenes`.
3. Peer A declined my follow-up through a resumed message (it would not widen its ownership that way). I re-issued the work as a formal package (A2). Not a disagreement on substance.
4. Peer B challenge 1 (`dimension_plausible` FAIL from widths up to 2.27 m) → accepted as an audit-window deviation. Manifest v1 kept.
5. Peer B2 found no legitimate candidate → accepted. The test was run on the frozen baseline and p25cand only.
6. An evaluation-time amendment was added to `docs/P26_SIM_FIDELITY.md` (tyre-column claim vs pipeline behaviour).

Open disagreements: none outstanding.

## 7. Not verified / NOT_RUN

* Real data of any kind; GPU of any kind; CARLA; night; pose-noise robustness; weather (rain only 1 of 20 scenes).
* Live hook behaviour in Claude Code; hook firing on auto-deny.
* The flaky test's field cause in P2.5 is inferred: the same mechanism is reproduced, but the original failure was not observed again.
* The dynamic-detection root cause was not found.
* The latency benchmark is not on a quiet host. The governor could not be set.
* Ego pose is still perfect odometry (a stated assumption, unchanged).
* The P2.5 ablation `static_outside_vel_range` was not re-run.
