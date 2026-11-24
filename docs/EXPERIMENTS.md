# EXPERIMENTS.md: planned experiments, ablations, metrics, and split policy

**Status: all result cells are NOT_RUN.** Runtime numbers for the non-learned renderer are reported separately in section 0. No checkpoint exists, no training dataset exists, GPU
training is not approved (see `docs/RUN_APPROVAL.md`). No metric cell below contains a number, and none may
be filled in from a fixture, a smoke test, or an untrained model. `NOT_RUN` is never promoted to PASS.

---

## 0. Measured, NON-learned runtime (the only numbers in this file)

These measure the NumPy random-weight renderer (`rendering/neural_renderer.py`, label NEURAL_UNTRAINED).
They say nothing about quality and nothing about a learned model.

Conditions: CPU only (16 logical threads), shared host with other agents running (load average 3 to 7 across runs; variance between runs is contention, not the renderer),
no GPU, no torch. Virtual view 512x288, BEV features 32 x 120 x 80 (0.5 m), random features, previous frame
supplied after the first call.

| Configuration | Calls | p50 | p95 | max | Notes |
|---|---|---|---|---|---|
| `internal_scale: 0.25` (shipped default), run A, load avg about 4 | 200 | **24.25 ms** | **45.19 ms** | 64.17 ms | ground projection median 2.69 ms, network median 20.71 ms |
| `internal_scale: 0.25` (shipped default), run B, load avg about 5 to 7 | 200 | **21.21 ms** | **27.32 ms** | 37.53 ms | ground projection median 2.53 ms, network median 17.06 ms (timing fixed after run A; run B is the post-fix code) |
| `internal_scale: 0.25` (earlier run, 40 calls) | 40 | 24.6 ms | 31.3 ms | n/a | same code, different load |
| `internal_scale: 0.5` (earlier run, 40 calls) | 40 | 86.4 ms | 126.6 ms | n/a | p95 over the 100 ms target, so 0.25 was chosen |

Reproduce: the benchmark script is not part of the repository (scripts/ is not owned by this package). The
measurement is `NeuralRenderer().render(...)` timed with `time.perf_counter` around each call, summarized by
`training.metrics.latency_summary`.

Test-suite results (CPU, same session): see the summary in the report that accompanies this document.

---

## 1. Splits policy (applies to every learned experiment)

1. **Unit of split = scene** (a recorded or simulated run with one town, one weather, one time of day, one seed).
   Never a random frame-level split: adjacent frames are strongly correlated and would leak.
2. **Route and seed**: all frames and all teacher viewpoints of one scene stay in one split. Different random seeds of
   the same scene are the same scene and must not be split apart.
3. **Held-out combinations** for any generalization claim: at least one held-out town, weather, time-of-day, or
   traffic-density combination is absent from train and val (fields in `configs/train_bev.yaml` under `splits.held_out`).
4. **Validation** is used for model selection and hyperparameter choice. **Test** is evaluated once per final
   configuration and is not used for tuning.
5. **Teacher-only assets** (depth, semantic, instance, occupancy, actors, teacher RGB) belong to the same scene
   split and are used for training or evaluation only, never at inference.
6. **Leakage checks** must run before any training: `scripts/check_dataset.py` (owned by the dataset package)
   verifies that no scene id appears in two splits and that the manifest hashes match.
7. Splits are written to a manifest file once and never regenerated silently. The manifest hash is stored with
   every checkpoint's eval metadata.

---

## 2. Planned experiments (all NOT_RUN)

Prerequisites for every row: a dataset that passes `check_dataset.py`, held-out splits, an approved run, and a
recorded config hash.

### 2.1 BEV (LSS-BEV, P3)

| ID | Experiment | Question | Config key | Status |
|---|---|---|---|---|
| B0 | Baseline: P2 ground-plane IPM drivable mask | How good is the flat-road baseline? | geometry only | NOT_RUN |
| B1 | single_camera_vs_six | Does six-camera lifting help coverage and IoU? | `ablations B1` | NOT_RUN |
| B2 | no_temporal_vs_T4_vs_T8 | Does ego-warped temporal fusion help? Does T=8 help more than T=4? | `ablations B2` | NOT_RUN |
| B3 | camera_only_vs_oracle_depth | Upper bound with teacher depth in the lift. **ORACLE_DEBUG label; ablation only, never a camera-only claim.** | `ablations B3` | NOT_RUN |
| B4 | depth_bins 24 / 48 / 96 | Sensitivity of the depth distribution. | `ablations B4` | NOT_RUN |
| B5 | static_vs_dynamic_split | Does a separate dynamic-occupancy head change drivable or occupancy IoU? | `ablations B5` | NOT_RUN |

### 2.2 Novel view (U-Net, P4)

| ID | Experiment | Question | Config key | Status |
|---|---|---|---|---|
| R0 | Untrained NumPy renderer | Lower bound (random weights). Should score near chance. | `renderer.yaml` | NOT_RUN (no held-out eval; measured only for latency, section 0) |
| R1 | single_camera_vs_six | Does six-camera encoding help the rendered view? | `ablations R1` | NOT_RUN |
| R2 | no_time_vs_temporal | Does the recurrent previous-view input help temporal flicker? | `ablations R2` | NOT_RUN |
| R3 | camera_only_vs_oracle | Teacher geometry in the encoder: **ORACLE_DEBUG label, ablation only.** | `ablations R3` | NOT_RUN |
| R4 | feed_forward_vs_autoregressive | T=1 vs recurrent rollout (T=3 to 6). | `ablations R4` | NOT_RUN |
| R5 | static_vs_moving_traffic | Error split by actor dynamics. | `ablations R5` | NOT_RUN |
| R6 | viewpoint_diversity | Train on 1 vs 4 teacher viewpoints per frame. Tests view generalization, not one fixed overhead screenshot. | `ablations R6` | NOT_RUN |
| R7 | copy-previous-frame baseline | Naive temporal baseline (no learning). | none | NOT_RUN |
| R8 | flow matching / mean flow | **NOT IMPLEMENTED** (design only). | `flow_matching` | NOT_RUN (not implemented) |

Each ablation must keep the same split, seed set, and budget as the reference configuration.

---

## 3. Metrics table

Every result cell is `NOT_RUN`. The "requirement" column says what evidence is needed before a cell can be filled.

| Metric | Definition (where implemented) | System / experiment | Split | Result | Requirement |
|---|---|---|---|---|---|
| Drivable IoU | `training.metrics.bev_iou` on the 0.25 m grid, valid mask | LSS-BEV (B0, B1 to B5) | test | NOT_RUN | approved training, held-out test |
| Dynamic-occupancy IoU | `bev_iou` | LSS-BEV | test | NOT_RUN | same |
| Semantic occupancy mIoU | `training.metrics.bev_miou` | LSS-BEV | test | NOT_RUN | same, class list from exporter |
| Coverage ratio | `metrics.coverage_ratio` on observed cells | LSS-BEV | test | NOT_RUN | same |
| Unknown ratio | `metrics.unknown_ratio` | LSS-BEV | test | NOT_RUN | same |
| 3D centre error | not implemented (only if boxes are predicted) | LSS-BEV | test | NOT_RUN | box head not designed yet |
| Calibration reprojection error (px) | geometry test, not learned | rig | synthetic | NOT_RUN | `tests/test_projection.py` owned by the geometry package |
| Novel-view PSNR (dB) | `metrics.psnr` on visibility-masked pixels | U-Net (R0 to R7) | test | NOT_RUN | approved training, held-out views |
| Novel-view SSIM | `metrics.ssim` | U-Net | test | NOT_RUN | same |
| Novel-view LPIPS | not implemented (needs external weights, approval item) | U-Net | test | NOT_RUN | approval for weights |
| Temporal flicker | `metrics.temporal_flicker` with ego-motion + view warp maps | U-Net (R2, R4) | test | NOT_RUN | warp maps from the renderer's pose sequence |
| Latency p50 (ms), CPU, NumPy renderer | `metrics.latency_summary` | NumPy renderer | fixture | NOT_RUN (measured in §0, non-learned) | runtime only, not a model result |
| Latency p95 (ms), CPU, NumPy renderer | `metrics.latency_summary` | NumPy renderer | fixture | NOT_RUN (measured in §0, non-learned) | runtime only, not a model result |
| Latency p50 / p95, GPU | `metrics.latency_summary` | LSS-BEV, U-Net | test | NOT_RUN | approved GPU benchmark with contention check |
| Peak VRAM (GB) | `torch.cuda.max_memory_allocated` (not called in this package) | LSS-BEV, U-Net | test | NOT_RUN | approved GPU benchmark |
| FPS (interactive) | timed UI loop | UI | fixture | NOT_RUN | server and frontend packages (not this WP) |

Budget analytics that are **not** metrics (EXACT parameter counts and ESTIMATE resources) are in
`docs/RUN_APPROVAL.md` section 3. They are not experimental results.

---

## 4. Reporting rules

* A row is filled only from a run that has: a config hash, a dataset manifest hash, a seed, the split used, the
  measured environment (GPU model, driver, load), and the exact command.
* Plots and videos must show `6 RGB cameras | teacher / oracle target | geometry estimate | neural predicted | error and coverage`
  side by side, each panel labelled with its ViewMode. The `NEURAL_UNTRAINED` label is shown on any untrained render.
* A result computed on the synthetic fixture is labelled `SYNTHETIC_FIXTURE` and is **not** a perception result.
* Failed or missing evidence is reported as `FAIL` or `UNVERIFIED`, never filled in.
