# runs/p26: P26-B generalization evidence (SYNTHETIC_BENCH)

Label: every scene here is procedural (`src/openrealityview/datasets/synthetic.py`). The numbers compare the frozen P2
baseline with the frozen P2.5 candidate on identical frames. They are not real-world evidence and do not measure
generalization to real vehicles or cameras. Package P26-B (Lead's work package), 2026-11-23.

## Labels (use these words; do not mix them)

| label | data | status |
|---|---|---|
| `SYNTHETIC_BENCH` (new) | `scenes/tune`, `scenes/val`, `scenes/test` (P26 generator, fixed geometry, variation on) | `p26_tune` = tuning; `p26_val` = validation / selection; `p26_test` = **untouched test** (see Final test below) |
| `HISTORICAL_LEGACY_GENERATOR` | `runs/p25/scenes/eval` (seeds 201-206) | the six P2.5 evaluation scenes. Used in P2.5 reporting, so **not pristine and not a test set**. Floating-car generator. Reproduced here, not regenerated. |
| `LEGACY_TUNE` | `runs/p25/scenes/tune` (seeds 101-103) | P2.5 development data (not used here) |
| `FIDELITY_ABLATION` | `scenes/ablation_legacygen` and `scenes/ablation_fixedgen` (seeds 3101-3104, variation OFF) | data-only attribution test; same seeds, two generators |
| `test_ood_radius` | 2 of the 10 test scenes (3309: 220 m, 3310: 450 m) | mild out-of-family roads, reported separately from `test_in_family` |
| `SYNTHETIC_FIXTURE_LEGACY` | `examples/fixture` (seed 1234) | legacy geometry, not used here |

## Split manifest (written before any generation or tuning)

| item | value |
|---|---|
| file | `runs/p26/splits/SPLIT_MANIFEST.json` (v1, never edited) |
| sha256 | `f1c4d95a082689c48d57c0dc7e045e1736556964c170118f05880d3797dda54e` (`SPLIT_MANIFEST.sha256`) |
| created_utc | 2026-11-23T09:47:20Z (generation started 09:48:55Z; first benchmark 09:55Z) |
| manifest seed | 2611; per split k, `numpy.default_rng([2611, k])` |
| config | `configs/p26_bench.yaml`, sha256 `9ecee428938845968091c57d1d080214cae08c55753b9bd2a812527c8d9fb604`, generated from the manifest by `scripts/p26_b_manifest.py write-config` |
| verify | `scripts/p26_b_manifest.py verify` (sidecar match, config equal to manifest, global disjointness; log `docs/logs/p26_b_manifest_verify.log`) |

| split | role | seeds | scenes | frames |
|---|---|---|---|---|
| `p26_tune` | tuning | 3101-3104 | 4 | 80 |
| `p26_val` | validation / selection | 3201-3206 | 6 | 120 |
| `p26_test` | untouched test | 3301-3310 | 10 (8 in family, 2 `test_ood_radius`) | 200 |
| `p26_abl_legacygen` / `p26_abl_fixedgen` | data-only ablation (declared to share the tune seeds) | 3101-3104 | 4 each | 80 each |
| historical (`p25 eval`) | HISTORICAL_LEGACY_GENERATOR | 201-206 | 6 | 120 |

Per-scene parameters (identical distributions for tune/val/test): road radius uniform over {straight, 150, 300, 600} m,
ego v0 uniform 8-13 m/s (0.1 m/s steps), weather rain with p = 0.2 (drawn; see limitations), day lighting. Variation on
(`configs/p26_bench.yaml` `variation:`): vehicle scale per axis [0.85, 1.20]; vehicle s-jitter 8 m; lateral jitter 0.5 m;
sun azimuth +-25 deg; ambient [0.7, 1.3]; diffuse [0.7, 1.3]; rig rotation +-2 deg per axis; rig translation +-0.05 m;
body clearance [0.12, 0.30] m. 20 frames, dt 0.1 s, noise 2.0, six cameras. Each scene records its resolved variation
(`SCENE_PARAMS.json`, `variation_record`).

Rules (also in the manifest): `p26_tune` may be looked at; `p26_val` is for selection only; `p26_test` is evaluated once,
by the Lead, for frozen candidates. Disjointness of seeds and scene ids is checked across every split, the historical
splits and the fixture (`benchmark_p25.check_global_disjoint`; 8 seed groups, OK).

## Frozen candidates

| variant | source | tree sha256 (`code_tree_sha256`) | notes |
|---|---|---|---|
| `baseline` | `runs/baseline_p2/code/src` | `e7a8bcac3ef8af6a3ce5750886e6591506d182159f1b41d8651bb2a913be0b31` | unchanged (matches P25 README) |
| `p25cand` (`candidate` in the historical file) | `runs/p26/frozen/p25_candidate/src` (copy of working-tree `src` at 09:44Z) | `cfdf6ad35ee88eb476f767ad3ea16b26fe72375fc8831b0a17adabd1148897d7` | differs from the P2.5 post-fix hash `062f70f3…` (`runs/p25/compare_eval_postfix`). Cause: non-metric-path modules changed after P2.5 (`datasets/synthetic.py` by P26-A2, `training/`, `server/`, `models/`). Evidence that the metric path is unchanged: the historical reproduction below matches every non-latency number. |
| generator (fixed) | `runs/p26/frozen/p25_candidate/src` (its `synthetic.py` is byte-identical to `src`) | `cfdf6ad3…` | used for all P26 scene generation (`--src` of the frozen copy, not of the live `src`) |
| generator (legacy) | `runs/baseline_p2/code/src` | `e7a8bcac…` | ablation only |

Freeze hashes: `docs/logs/p26_b_freeze_hashes_pre.log`. Freeze record helper (for the Lead's final step only):
`scripts/p26_b_make_freeze.py`.

## Final test (not run in this package)

`p26_test` is generated and data-validated (`check_dataset`, the exact rig check, `p26_sim_audit`; none of these run
perception). No perception inference or benchmark has been run on it.

```bash
# Lead, once, for the frozen candidate(s):
.venv/bin/python scripts/p26_b_make_freeze.py --out runs/p26/frozen/p26_test_freeze.json \
    --variant baseline=runs/baseline_p2/code/src --variant p25cand=runs/p26/frozen/p25_candidate/src \
    --reason "<why this candidate>"
.venv/bin/python scripts/benchmark_p25.py run --config configs/p26_bench.yaml --split p26_test \
    --scenes-root runs/p26/scenes --variant baseline=runs/baseline_p2/code/src \
    --variant p25cand=runs/p26/frozen/p25_candidate/src --out runs/p26/bench/test --all-metrics \
    --final-test --freeze-record runs/p26/frozen/p26_test_freeze.json
```

Without `--final-test` the harness refuses the split and writes nothing. With it, every attempt (accepted or refused)
appends one line to `runs/p26/TEST_RUN_LEDGER.jsonl` before anything runs. The guard refuses a freeze record whose
split, config hash, manifest hash or variant tree hashes do not match. `runs/p26/TEST_RUN_LEDGER.jsonl` is **empty**
(0 bytes) at the end of this package. Workers refuse the test split unless the guard passed (`P26_FINAL_TEST_TOKEN`).

## Layout

| path | content |
|---|---|
| `splits/` | `SPLIT_MANIFEST.json` (v1), `SPLIT_MANIFEST.sha256` |
| `scenes/tune`, `scenes/val`, `scenes/test` | dataset roots (`scenes/<id>/`, `manifest.json`, `SCENE_PARAMS.json`) |
| `scenes/ablation_legacygen`, `scenes/ablation_fixedgen` | FIDELITY_ABLATION dataset roots |
| `scenes/audit_*.json`, `scenes/rig_check_*.json` | sim audit and exact rig-calibration check outputs |
| `bench/tune`, `bench/tune_sanity`, `bench/val`, `bench/historical` | benchmark raw JSON (`*.json`), summaries (`*_summary.json`), `_worker_json/` |
| `bench/ablation_legacygen`, `bench/ablation_fixedgen`, `bench/ablation` | single-variant raw runs and the paired ablation (`ablation_summary.json`, `ablation_table.md`, `ablation_rows.json`) |
| `bench/KEY_METRICS.md` | key metric tables with CIs (generated by `scripts/p26_b_key_metrics.py`) |
| `bench/P26_METRICS_SOURCE.json` | machine-readable export (`benchmark_p25.py export-source`); one block per run, each with its own config hash |
| `bench/COMMANDS.txt` | the exact benchmark commands |
| `frozen/p25_candidate/src` | frozen copy of the candidate source (copied from `src`; `__pycache__` excluded) |
| `TEST_RUN_LEDGER.jsonl` | final-test ledger (empty) |

Logs: `docs/logs/p26_b_*`. Manifest log: `docs/logs/p26_b_manifest.log`.

## Commands (repo root; `export CUDA_VISIBLE_DEVICES=`)

Exit codes: all benchmark, generation, manifest and test commands exited 0. The sim audit exits 1 on the
`dimension_plausible` finding (tune, val, test, see limitations) and on the legacy generator (expected).

```bash
# 1. split manifest and config (written once, before generation)
.venv/bin/python scripts/p26_b_manifest.py write          # docs/logs/p26_b_manifest_write.log
.venv/bin/python scripts/p26_b_manifest.py write-config   # docs/logs/p26_b_config_write.log
.venv/bin/python scripts/p26_b_manifest.py verify        # docs/logs/p26_b_manifest_verify.log

# 2. scenes (3 parallel streams; logs docs/logs/p26_b_gen_stream{A,B,C}.log)
.venv/bin/python scripts/make_bench_scenes.py --config configs/p26_bench.yaml --split p26_tune \
    --src runs/p26/frozen/p25_candidate/src --out runs/p26/scenes/tune
.venv/bin/python scripts/make_bench_scenes.py --config configs/p26_bench.yaml --split p26_val \
    --src runs/p26/frozen/p25_candidate/src --out runs/p26/scenes/val
.venv/bin/python scripts/make_bench_scenes.py --config configs/p26_bench.yaml --split p26_test \
    --src runs/p26/frozen/p25_candidate/src --out runs/p26/scenes/test
.venv/bin/python scripts/make_bench_scenes.py --config configs/p26_bench.yaml --split p26_abl_legacygen \
    --src runs/baseline_p2/code/src --out runs/p26/scenes/ablation_legacygen
.venv/bin/python scripts/make_bench_scenes.py --config configs/p26_bench.yaml --split p26_abl_fixedgen \
    --src runs/p26/frozen/p25_candidate/src --out runs/p26/scenes/ablation_fixedgen

# 3. validation (data only)
.venv/bin/python scripts/check_dataset.py runs/p26/scenes/<set>              # all five PASS
.venv/bin/python scripts/p26_b_verify_rig.py runs/p26/scenes/<set>           # exact: stored calibration = nominal + recorded jitter
.venv/bin/python scripts/p26_sim_audit.py --root runs/p26/scenes/<set> --rig-tol-m 0.1 --rig-tol-deg 6.0   # see limitations
#    ablation sets use the default tolerances (variation off)

# 4. benchmarks (paired; all with --all-metrics)
.venv/bin/python scripts/benchmark_p25.py run --config configs/p26_bench.yaml --split p26_tune --scenes-root runs/p26/scenes --variant baseline=runs/baseline_p2/code/src --variant p25cand=runs/p26/frozen/p25_candidate/src --out runs/p26/bench/tune --all-metrics
.venv/bin/python scripts/benchmark_p25.py run --config configs/p26_bench.yaml --split p26_tune --scenes-root runs/p26/scenes --variant baseline=runs/baseline_p2/code/src --variant baseline_rerun=runs/baseline_p2/code/src --out runs/p26/bench/tune_sanity --all-metrics
.venv/bin/python scripts/benchmark_p25.py run --config configs/p26_bench.yaml --split p26_val --scenes-root runs/p26/scenes --variant baseline=runs/baseline_p2/code/src --variant p25cand=runs/p26/frozen/p25_candidate/src --out runs/p26/bench/val --all-metrics
.venv/bin/python scripts/benchmark_p25.py run --config configs/p25_bench.yaml --split eval --scenes-root runs/p25/scenes --variant baseline=runs/baseline_p2/code/src --variant candidate=runs/p26/frozen/p25_candidate/src --out runs/p26/bench/historical --all-metrics
.venv/bin/python scripts/benchmark_p25.py run --config configs/p26_bench.yaml --split p26_abl_legacygen --scenes-root runs/p26/scenes --variant baseline=runs/baseline_p2/code/src --out runs/p26/bench/ablation_legacygen --all-metrics
.venv/bin/python scripts/benchmark_p25.py run --config configs/p26_bench.yaml --split p26_abl_fixedgen --scenes-root runs/p26/scenes --variant baseline=runs/baseline_p2/code/src --out runs/p26/bench/ablation_fixedgen --all-metrics
.venv/bin/python scripts/p26_data_ablation.py --legacy-raw runs/p26/bench/ablation_legacygen/p26_abl_legacygen.json --fixed-raw runs/p26/bench/ablation_fixedgen/p26_abl_fixedgen.json --out runs/p26/bench/ablation

# 5. back-compat of the harness (P25 numbers unchanged)
.venv/bin/python scripts/benchmark_p25.py analyze --raw runs/p25/compare_eval_postfix/eval.json --out <scratch>/eval_summary.json
.venv/bin/python scripts/benchmark_p25.py compare-summaries --old runs/p25/compare_eval_postfix/eval_summary.json --new <scratch>/eval_summary.json   # 0 mismatches
.venv/bin/python scripts/benchmark_p25.py compare-summaries --old runs/p25/compare_eval_postfix/eval_summary.json --new runs/p26/bench/historical/eval_summary.json   # only lat.* differ

# 6. tables and source
.venv/bin/python scripts/p26_b_key_metrics.py ...        # bench/KEY_METRICS.md (full command in bench/COMMANDS.txt)
.venv/bin/python scripts/benchmark_p25.py export-source --config configs/p26_bench.yaml ...   # bench/P26_METRICS_SOURCE.json

# 7. tests
.venv/bin/python -m pytest -q tests/test_benchmark_p25.py tests/test_benchmark_p26.py   # 52 passed (log docs/logs/p26_b_tests.log)
```

## Results (summary; full tables with CIs in `bench/KEY_METRICS.md`)

* Tune (4 scenes): the candidate equals the baseline on all 98 defined non-latency metrics (every paired difference exactly
  0, CI [0, 0]). The sanity rerun (baseline vs baseline) also gives 0 differences.
* Validation (6 scenes, 120 frames): the candidate equals the baseline on every non-latency metric. Vehicle AbsRel
  0.514 [0.308, 0.929]; obstacle AbsRel 0.261 [0.232, 0.298]; dynamic recall r16 0; IDF1 r16 0.
* Historical (P2.5 eval, legacy generator): reproduces the P2.5 post-fix numbers exactly (348 checked values, 0 mismatches
  on the back-compat check; the historical run differs only in `lat.*`, as expected).
* Fidelity ablation (same seeds, variation off, baseline perception; 4 scenes, 80 frames): the fixed generator lowers the
  pooled vehicle signed bias median from +0.407 to +0.338 (difference -0.069, CI [-0.097, -0.033]; the absolute bias is
  closer to zero in all five bias rows, largest change -0.183 in the 20-30 m bin). The bias does not vanish, so the geometry defect
  explains part of the far bias, not all of it. Vehicle RMSE is worse overall (+0.51 m, CI [+0.21, +0.82]), with
  30-50 m better (-3.5 m). Dynamic and tracking metrics show no significant change. Table: `bench/ablation/ablation_table.md`.

## Limitations (read before using the numbers)

* Four to six scenes per split: scene-level CIs are wide. Dynamic detection is nearly absent on these data (recall ~0), so
  the dynamic and tracking CIs are not informative.
* Weather: rain was drawn in 1 of 20 tune/val/test scenes (0 in val and test). The generator's rain is a mild albedo and
  fog change. Lighting variation is sun azimuth and ambient/diffuse scalars only.
* Vehicle width: `vehicle_scale_range` [0.85, 1.20] per axis on a 1.9 m base gives widths up to 2.27 m. 12-14 % of vehicles
  exceed the audit's plausible-width window (2.2 m), so `p26_sim_audit` reports `dimension_plausible` FAIL on tune, val
  and test (and nothing else). The geometry checks (grounding, tyre contact, projection, depth) all pass.
* `p26_sim_audit` compares the stored extrinsics with the nominal YAML (exact by default). Rig jitter is applied by design,
  so the audit was run with `--rig-tol-m 0.1 --rig-tol-deg 6.0`. The bound is the sum of three +-2 deg rotations.
  The exact check is `scripts/p26_b_verify_rig.py` (stored == nominal o recorded jitter, max difference 0.0 on every scene).
* The legacy generator fails the audit as expected: oracle bottom at 0.3 m on every vehicle box (560 of 560 vehicle-frames
  in the ablation) and no tyre-contact pixels.
* Clearance is per vehicle (0.12-0.30 m body sill). Ego clearance and ego size are not varied (P26-A2 decision).
* `dyn.recall` and `trk.*` are near zero on both the legacy and the new data for the frozen baseline and candidate.
