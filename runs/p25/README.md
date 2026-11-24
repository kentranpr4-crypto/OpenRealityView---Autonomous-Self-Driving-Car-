# runs/p25: P25 benchmark outputs (SYNTHETIC_BENCH)

Label: every scene here is procedural (`datasets/synthetic.py`). Results compare variants with each other. They are not
real-world evidence. Commands and provenance are in `runs/baseline_p2/README.md`. Config: `configs/p25_bench.yaml`.

## Layout

| path | content |
|---|---|
| `scenes/tune/` | TUNE split: dataset root (`scenes/<id>/`, `manifest.json`, `SCENE_PARAMS.json`), seeds 101-103 |
| `scenes/eval/` | EVAL split (held out): dataset root, seeds 201-206 |
| `a_verify/` | P25-A(2) reruns of `evaluate.py` (camera geometry, oracle-depth ablation), the bench JSONs, and a fixture regeneration |
| `baseline/` | baseline (frozen P2 snapshot) raw JSON and summaries: `{fixture,tune,eval}.json`, `*_summary.json` |
| `compare_baseline_vs_candidate/` | paired baseline vs working tree (candidate) on fixture, tune, eval |
| `sanity_baseline_vs_baseline/` | baseline vs an identical re-run (must show exactly zero paired differences) |
| `*/_worker_json/` | per-worker JSON written by the harness (identical content to the raw files; kept for traceability) |

`SCENE_PARAMS.json` in each split root records, per scene: seed, road radius (null = straight), ego v0, weather, town,
lighting, generation seconds and the generator source tree. Scenes are generated with the frozen baseline generator
(`--src runs/baseline_p2/code/src`) so they do not change when perception changes.

## Scene parameters (generated; validated with `scripts/check_dataset.py`: PASS for both roots)

| split | scene_id | seed | road radius (m) | ego v0 (m/s) | weather | gen. time (s) |
|---|---|---|---|---|---|---|
| tune | p25_tune_101 | 101 | 300 | 10 | clear | 40.5 |
| tune | p25_tune_102 | 102 | straight | 8 | clear | 44.1 |
| tune | p25_tune_103 | 103 | 150 | 12 | clear | 59.9 |
| eval | p25_eval_201 | 201 | 300 | 10 | clear | 49.0 |
| eval | p25_eval_202 | 202 | 600 | 10 | clear | 39.5 |
| eval | p25_eval_203 | 203 | straight | 12 | clear | 44.0 |
| eval | p25_eval_204 | 204 | 150 | 8 | clear | 60.2 |
| eval | p25_eval_205 | 205 | 300 | 11 | rain (cosmetic) | 50.6 |
| eval | p25_eval_206 | 206 | straight | 9 | clear | 47.7 |
| fixture | scene_0000 | 1234 | 300 | 10 | clear | not held out (seen during P2) |

All scenes: 20 frames, dt 0.1 s, six cameras, day lighting. Night lighting was not generated: the STATUS notes that
night breaks the appearance model, so it was left out of this scope (NOT_RUN, not evaluated).

## Commands

See `runs/baseline_p2/README.md` (section "Commands"). Re-analysis from an existing raw file needs no pipeline run:

```bash
.venv/bin/python scripts/benchmark_p25.py analyze --raw runs/p25/compare_baseline_vs_candidate/eval.json --all-metrics
```

## Reading the outputs

* `*_summary.json`: for each metric, `per_variant[name].point` and `ci95` (two-stage cluster bootstrap), and
  `paired_vs_reference[name]` with `point_diff`, `ci95`, `exact_zero_point_diff` and `verdict`.
* Verdicts: `IMPROVED` / `WORSE` / `NO_SIGNIFICANT_CHANGE` use the metric direction (CI excludes zero or not). `REPORT_ONLY`
  for descriptive quantities without a preferred direction, `ADVISORY` for latency and FPS, `NOT_COMPUTABLE` when a metric has no
  data (for example no vehicle pixels in a camera), `NOT_AVAILABLE_IN_BASELINE` for the inferred virtual-view fraction.
* `n_nan_resamples` counts bootstrap replicates with undefined values (for example no dynamic track in a resample).
* Frames: 120 in eval (6 scenes), 60 in tune (3 scenes), 20 in fixture (1 scene). With so few scenes the scene-level CI
  is wide. The fixture has one scene, so its CI reflects frame sampling only and is not a substitute for held-out evidence.
* No multiple-comparison correction is applied. Non-primary metrics are descriptive.
