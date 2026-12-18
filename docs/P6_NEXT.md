# P6: where it stopped and how to continue (2026-12-18)

Branch `feat/p6-jepa-world-model`. Nothing is committed. The pre-existing uncommitted P3 edits on this branch are the user's work and were left alone.

## Verified state (re-checked on 2026-12-18)

| Item | State | Evidence |
|---|---|---|
| Dataset `runs/p6/data/p6v2` | 230 scenes (200 train, 20 val, 10 test_heldout), 2.6 GB on disk | `runs/p6/s2a/dataset_stats.json` |
| Renderer | Mesa Intel(R) Graphics (ADL GT2) for all 230 scenes, checked by `--require-renderer-regex Intel` | `dataset_stats.json` (`gl_renderer_counts`) |
| Validators | `check_dataset.py` PASS, `check_p6_dataset.py` PASS (0 errors, 0 warnings) | `runs/p6/s2a/logs/check_*_p6v2.log` |
| Leak tests on p6v2 | 32 passed | `runs/p6/s2a/logs/leak_tests.log` |
| Planted-leak self-check | A planted oracle import + target path in `worldmodel/planner.py` fails 4 tests in `test_p6_wm_no_oracle_leak.py`; the same plant in `closed_loop/policies.py` fails 2 tests in `test_p6_eval_policies.py`. Both files restored byte-identical (sha256 checked); clean reruns pass | this session |
| DINOv2-small feature cache | **Incomplete**: 57 of 230 scenes in `runs/p6/cache/dinov2_p6v2` (about 0.7 scene/min on CPU, 6 threads). No `cache_manifest.json` yet | directory listing |
| Cache resume | `scripts/p6_cache_features.py --resume` reuses finished per-scene `.npz` files (written atomically) | `tests/test_p6_cache_resume.py` (3 tests) |
| Reality View world-model tab | Works in the browser on the smoke trace; labels show `NEURAL_UNTRAINED` / `CPU_SMOKE_PLUMBING_ONLY` as intended. `scripts/run_demo.py --wm-trace <dir>` serves it | this session; `tests/test_p6_viz_*.py` + planner override: 81 passed; `npm run build` OK |
| Training | **NOT RUN** on real features. CPU training time per run is **not measured** yet | |
| GPU | Not used. Bundle not launched. The bundle plan (10.58 GPU-h) and the spec table (18.3 GPU-h) are **not yet reconciled** | `docs/P6_SPEC.md` section 7 |

## Next steps, in order

1. Finish the feature cache (about 4 h on CPU; resumable, safe to stop at any time):

```bash
CUDA_VISIBLE_DEVICES= nohup .venv/bin/python scripts/p6_cache_features.py --data runs/p6/data/p6v2 --encoder dinov2 --device cpu --batch 4 --threads 6 --out runs/p6/cache/dinov2_p6v2 --resume > runs/p6/lead/cache_dinov2_resume.log 2>&1 &
```

2. Time a short CPU training run (WM and BC, a few hundred steps) to measure seconds per step. Then decide whether the main runs fit on CPU (target: at most about 12 h each) or go into the GPU plan. Flags: `scripts/p6_train.py --cache ... --data runs/p6/data/p6v2 --mode wm|bc --profile ... --out ... --max-steps N`.
3. Reconcile `release/p6/run_plan.yaml` with the spec's GPU table into one number: at most 20 GPU-h planned, 24 GPU-h hard cap.
4. After training: closed-loop eval on `test_heldout` with the hardware renderer on the Intel iGPU (`scripts/p6_closed_loop_eval.py --render-backend hardware --hardware-egl-vendor mesa --require-renderer-regex Intel ...`). Then write a trace from the trained checkpoint with `scripts/p6_make_wm_trace.py` for the Reality View demo.

## Risks seen in the data

* The expert is weak on held-out maps: mean route completion 0.33, and 6 of 10 episodes end out of road. H1 compares WM against BC, not against the expert, but a weak teacher limits BC.
* Collisions are rare: 35 collision frames in 29,183 train frames. The collision cost head has very few positives. Check class balance before trusting H2.
* The held-out split has only 10 episodes, so confidence intervals will be wide. Consider collecting more `test_heldout` seeds before the final eval.
