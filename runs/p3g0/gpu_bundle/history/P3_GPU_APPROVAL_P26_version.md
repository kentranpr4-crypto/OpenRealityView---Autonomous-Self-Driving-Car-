# P3 GPU approval request (LSS-BEV pilot)

**Status: AWAITING_APPROVAL.** This document requests approval. It does not start, approve or prepare any GPU run.
Nothing here has been executed on a GPU. The training entry points remain gated and still refuse
(`docs/P26_DATA_AUDIT.md` section 9). Approving this text by itself launches nothing, because the approved path
does not train yet (blocker B1). Labels: SYNTHETIC_FIXTURE and SYNTHETIC_BENCH data only.

Labels used below: **MEASURED** = measured on this CPU in this session (file given). **EXACT** = counted from the
torch module or config. **ESTIMATE** = formula or assumption, stated. **ASSUMPTION** = input that is not verified.

---

## 0. Decision requested

1. Clear the blockers in section 1 first. Each one needs work or a decision, not only an approval.
2. Decide the pilot design points in section 2.3 (the proposed defaults are marked).
3. Only then issue the approval file described in section 6, bound to the hash of the pilot config.

No approval is requested today for: a GPU run, a CUDA torch wheel, a download, a new config, or any push.

---

## 1. Blockers (must clear before the approval can be used)

| id | blocker | evidence | owner / action |
|---|---|---|---|
| **B1** | **No training loop exists.** Even with a valid approval the entry point exits 4 (`NOT_IMPLEMENTED`). | `training/gate.py` `run_gated_cli` returns `EXIT_NOT_IMPLEMENTED` after the checks; `docs/RUN_APPROVAL.md` section 5 | Lead: a separate work package to implement the loop (data from `training/data.py`, forward via `baseline.model_forward`, loss via `baseline.bev_loss`, checkpoint, eval sidecar). Verify on CPU first. |
| **B2** | **torch is CPU-only.** `torch 2.14.1+cpu`, `torch.version.cuda` is None. GPU use needs a CUDA wheel. | `python -c "import torch; print(torch.version.cuda)"` (this session: `cuda_available=False`) | User decision. Installing a wheel is approval item 4.1. Its size was not measured here. Downloads are not done by this package. |
| **B3** | **Legacy labels.** Vehicles float 0.30 m above the road in all 1,200 vehicle boxes. A generator fix is in progress by another Peer. | `runs/p26/ml/audit_labels.json` (`vehicle_box_bottom_height_m`); `docs/P26_DATA_AUDIT.md` section 4 | Generator owner: fix, regenerate fixture and P25 scenes, re-pin manifests. The pilot must use the regenerated data. **Lead update (P26 integration): generator FIXED at source (`docs/P26_SIM_FIDELITY.md`). New fixed-generator scenes are in `runs/p26/scenes/{tune,val,test}` (split manifest sha256 `f1c4d95a…`). Lead decision: the fixture and the P25 scenes are NOT regenerated; they stay labelled LEGACY or HISTORICAL. A pilot must train on fixed-generator data (new training seeds or `p26_tune`) and must never use `p26_test`. B3 is resolved for new data.** |
| **B4** | **No held-out family.** Tune and eval share all three (town, weather) families. `held_out` lists in the config are empty. | `docs/P26_DATA_AUDIT.md` section 5; RUN_APPROVAL 4.7 | Generator owner: add a held-out family. Until then, the pilot can report in-family results only. **Lead update: partially addressed. `p26_test` has 2 out-of-family radius scenes (220 m, 450 m; group `test_ood_radius`). That is too small for a family-level claim. Still open.** |
| **B5** | **Config is a placeholder for data.** `data.root: datasets/PLACEHOLDER_NOT_PRESENT`, `train_scenes: []`. A pilot needs a new config, so the config hash changes. | `configs/train_bev.yaml` | Lead / user: create a pilot config (section 2.2). Its hash must appear in the approval file. |
| **B6** | **Config schedule is inconsistent with the pilot.** `warmup_steps: 500`, but the pilot has 85 optimizer steps (section 2.2), so warmup would never finish. | `configs/train_bev.yaml` `schedule`; section 2.2 arithmetic | Fixed in the pilot config (section 2.2). |
| **B7** | **Stale documentation.** `docs/RUN_APPROVAL.md` says torch is not installed and uses analytic activation counts that the measurement contradicts (section 4). | `docs/RUN_APPROVAL.md` sections 2-3 | RUN_APPROVAL owner: update with the MEASURED values (`runs/p26/ml/cpu_measure.json`). |

---

## 2. What exactly would be approved

### 2.1 Model and code

| item | value | label |
|---|---|---|
| model | LSS-BEV small: `openrealityview.models.lss_bev.LSSBEV` | EXACT (code) |
| parameters | **142,219** | EXACT (torch count, `docs/logs/p26_c_cpu_measure.log`; `training/budget.py` agrees) |
| code hashes (sha256, first 16) | `lss_bev.py` 0fbec655dc629f3f; `data.py` 2f10d2f293f9a5a9; `baseline.py` 9d2795afb6963e7c; `p26_cpu_measure.py` 66935c173ce1092f | EXACT (files at the time of writing; re-hash before approval) |
| loss | drivable BCE (weight 1) + dynamic BCE (pos_weight 4.0, weight 1), observable cells only | proposal (section 2.3) |
| unsupervised heads | semantic (K=8) and uncertainty: no target (C4 in the audit) | fact of the data |

### 2.2 Pilot configuration (proposed; NOT created here)

A pilot config is a new file (for example `configs/train_bev_pilot.yaml`). It must be created by the Lead and must keep
`configs/train_bev.yaml` unchanged. Proposed values:

* data: train = `p25_tune_101`, `p25_tune_102`; validation = `p25_tune_103`; test = `p25_eval_201`...`p25_eval_206`.
  The test scenes are read once, after the checkpoint is frozen.
* temporal frames T = 4 (config); image 144 x 256 (config); BEV 240 x 160 at 0.25 m (config).
* batch 1, gradient accumulation 4 (config). Precision **fp32** for the pilot (fp16 is not measured; see section 3).
* optimizer AdamW, lr 3e-4, weight decay 1e-4 (config). Warmup **reduced to 20 optimizer steps** (B6); cosine to 5 % (config).
* epochs **10**. Samples per epoch: 2 scenes x 17 = 34. Optimizer steps: 10 x 34 / 4 = 85 (ARITHMETIC).
* seed 0. Checkpoint at the best validation epoch only.
* no pretrained weights (config `pretrained: false`).

### 2.3 Pilot design points needing a decision

| point | proposed default | why |
|---|---|---|
| loss mask | **ground-FOV** (`observable_mode="ground_fov"`) | The lift-reachable mask covers 27 % of cells due to aliasing; ground-FOV covers 98 % (C1, `docs/logs/p26_c_lift_alias_check.log`). |
| dynamic `pos_weight` | keep 4.0, **or** set about 140 | Dynamic cells are 0.7 % of cells (C3). The choice needs held-out data, not the fixture. |
| semantic and uncertainty heads | disable in the pilot | No teacher (C4). The config's loss weights for them would otherwise be inert. |
| evaluation mask | **P25 observed cells** (visibility and not unknown, from the candidate pipeline) on the same 17 frames per test scene | The P25 per-frame IoU is defined on observed cells; the learned model must use the same definition (section 5). |
| fp16 AMP | off | Not measured (section 3). |

### 2.4 Commands (future; not runnable today)

```
# 1. dry run (always allowed): config, EXACT counts, ESTIMATE budget; no GPU, no torch import
.venv/bin/python -m openrealityview.training.train_bev --config configs/train_bev_pilot.yaml --dry-run

# 2. CPU verification of the loop (before any GPU approval, if the user agrees to CPU work of this size)
#    not defined here; requires the loop from blocker B1

# 3. GPU pilot: refused unless section 6 is complete AND the loop exists (B1)
ORV_GPU_APPROVAL_TOKEN=<token> .venv/bin/python -m openrealityview.training.train_bev \
    --config configs/train_bev_pilot.yaml --i-have-gpu-approval
```

Today command 3 exits 3 (refused) without a valid approval. With a valid approval it would exit 4 (B1), because the loop does not exist. Command 1 exits 0.

---

## 3. Resource estimates versus measurements

### 3.1 Measured on CPU (MEASURED, `runs/p26/ml/cpu_measure.json`)

Configured shapes (144 x 256, T = 4, 6 cameras), fp32, 4 threads, 3 timed steps after warm-up, load about 5-8 on 16 cores.

| batch | train step median (s) | eval forward median (s) | saved-for-backward fp32 (MB) | peak RSS growth over model build (MB) |
|---|---|---|---|---|
| 1 | 0.683 | 0.168 | 347.3 | 824 |
| 2 | 1.746 | 0.384 | 692.7 | 1,547 |
| 4 | 3.834 | 0.734 | 1,383.6 | 2,794 |

Sample build (loader, uncached, one sample): about 0.15 s (one measurement, `docs/logs/p26_c_cpu_measure.log`).
Measured CPU training throughput: 26-36 GFLOP/s (analytic 24.8 GFLOP per sample).

### 3.2 GPU memory (ESTIMATE, based on the CPU measurements above)

Formula: `VRAM = 0.6 GB (context and cuDNN, ESTIMATE from budget.py) + saved activations`. Two variants are shown.
"saved only" counts tensors kept for backward. "RSS proxy" uses the CPU peak RSS growth, which also includes transient
buffers; it is a rough upper proxy and not a GPU measurement. fp16 assumes activations are half size (ESTIMATE, not measured).
Weights, gradients and AdamW states (16 bytes per parameter, 2.3 MB) are included.

| batch | fp32 saved only | fp32 RSS proxy | fp16 saved only (assumed) | fp16 RSS proxy (assumed) | fits 4 GB (3.5 GB margin)? |
|---|---|---|---|---|---|
| 1 | 0.95 GB | 1.42 GB | 0.78 GB | 1.01 GB | yes |
| 2 | 1.30 GB | 2.15 GB | 0.95 GB | 1.37 GB | yes (fp32 proxy is 61 % of 3.5 GB) |
| 4 | 1.99 GB | **3.39 GB** | 1.29 GB | 2.00 GB | fp32 borderline (97 % of 3.5 GB by the proxy); fp16 yes |

For comparison, the analytic table in `docs/RUN_APPROVAL.md` section 3.2 gives 2.92 GB for fp32 batch 4. It is
conservative: the analytic activation count (580 MB per sample at fp32) is 1.7 x the measured 347 MB.

**Recommendation:** pilot at batch 1 (the config's value) with fp32. Do not use batch 4 fp32 on the 4 GB GPU.

### 3.3 GPU time (ESTIMATE)

Formula (from `training/budget.py`): `hours = samples x epochs x train GFLOP per sample / (effective TFLOP/s x 3600e3)`.
Train GFLOP per sample = 24.8 (EXACT from the analytic FLOP count). Effective throughput **0.5 to 2.0 TFLOP/s**
(ESTIMATE, from `budget.py`, not measured on the GPU).

Datasheet context (third-party database, not NVIDIA's page, read in this session via web search): the RTX 3050 Laptop
GPU's FP32 peak is 5.5 to 7.1 TFLOP/s depending on the power limit (gpu-benchmark.com via a search snippet; not
independently checked). The effective 0.5 to 2.0 TFLOP/s range is therefore 7 to 36 % of peak. It is a planning range.

| run | samples x epochs | GPU compute ESTIMATE | CPU measured-rate extrapolation (MEASURED step time x samples) |
|---|---|---|---|
| **pilot (proposed)** | 34 x 10 = 340 sample-steps (train), + 17 validation per epoch | 340 x 24.8 GFLOP = 8.4 TFLOP -> **4 to 17 s** of compute; with data loading (about 0.15 s per sample, uncached) the wall time is minutes | 340 x 0.683 s = **3.9 min** on CPU |
| medium (budget.py plan) | 20,000 x 20 | **1.4 to 5.5 GPU-hours** | 20,000 x 20 x 0.683 s = **76 h** on CPU |

**Data generation is a prerequisite for the medium plan.** Fixture generation measured 40 s for 20 frames (about 2 s per
frame, `DATASET_SCHEMA.md` section 8), so 20,000 frames take about 11 CPU-hours (ESTIMATE from that one timing).

Proposed cap: `max_gpu_hours: 0.5` for the pilot. Enforcement is not implemented (RUN_APPROVAL section 1 note).

### 3.4 Storage (ESTIMATE; from `training/budget.py`, not re-measured)

Pilot data is the existing P25 scenes (tune 3 + eval 6 scenes, 20 frames each; about 128 MB for tune plus eval on disk,
from `du`). No new data is needed for the pilot. The medium plan's storage estimate (65.7 GB with depth) is in RUN_APPROVAL 3.3.

---

## 4. Budget summary

| item | value | status |
|---|---|---|
| GPU | RTX 3050 Laptop, 4 GB (name from config) | target, not used |
| pilot GPU hours | under 0.01 h of compute; cap 0.5 h | ESTIMATE |
| peak VRAM (batch 1, fp32) | 0.95 to 1.42 GB | ESTIMATE from CPU measurement |
| CPU work this session | logged wall time about 5 minutes in total: tests 28 s; overfit 47 s + 64 s + 49 s (v1, v1 re-run, v2); CPU measurement 47 s; label audit 2 x about 10 s; tune/alias checks a few seconds each | MEASURED from logs |
| cloud | not used, not priced | - |
| network downloads | none (torch CPU already installed) | - |

---

## 5. Evaluation and the pre-registered comparison rule

### 5.1 Reference: the camera-geometry baseline

P25 CAMERA_GEOMETRY pipeline. Per-frame BEV IoU values already exist for the six eval scenes (verified in
`runs/p25/compare_eval_postfix/eval.json`, `variants.candidate.scenes.<scene>.frames[*].iou` with keys `drivable`,
`dynamic`, `static`). The candidate is the default post-fix pipeline and is the reference. The `baseline` variant is the
P2 pipeline and is reported for context only.

### 5.2 Same frames and same cells

* Frames: the learned model needs 3 frames of history, so frames 0-2 of each eval scene cannot be scored. Both sides use
  **frames 3-19** (17 per scene, 102 in total).
* Cells: P25 scores on observed cells (visibility and not unknown). The learned model must be scored on the same cells,
  using visibility and unknown from the candidate pipeline on the same frames. This is a computation the pilot must run and
  record; it is not available from the raw JSON alone.

### 5.3 Rule

Metric: observed-cell **drivable IoU** (primary, higher is better), per frame, then pooled per scene.
Statistic: paired two-stage cluster bootstrap as in `scripts/benchmark_p25.py` (scenes resampled with replacement, then
frames within each drawn scene; 2000 resamples; seed 2026; 95 % percentile CI; the same indices for both variants).
Implemented as `training/baseline.paired_cluster_bootstrap` (unit-tested for the two extremes; see the smoke tests).

* **BEATS_BASELINE** only if the CI lower bound of (learned - camera-geometry) is greater than 0.
* WORSE_THAN_BASELINE if the upper bound is below 0; otherwise NO_SIGNIFICANT_DIFFERENCE.
* Dynamic IoU is reported with the same rule but is secondary: the dynamic class has 0.7 % positives.
* Power: there are **6 eval clusters**. A bootstrap CI over 6 clusters is wide. A "BEATS" verdict needs a large, consistent
  effect. A null result is expected to be the common outcome, and it must be reported as such.
* Held-out limits: the test scenes share road families with the training scenes (B4). Any BEATS verdict is an in-family result.

---

## 6. Approval file, stop criteria, rollback

### 6.1 Approval file (the user writes it; not created here)

`.local/gpu_approval.json` with `scope: "train_bev"`, the pilot config's sha256 (not the current
`c6ccc596...`), `max_gpu_hours: 0.5`, and a token of at least 16 characters, exported as `ORV_GPU_APPROVAL_TOKEN`
(RUN_APPROVAL section 1.1). The file must stay untracked.

### 6.2 Stop criteria (proposed; to be implemented with the loop, B1)

1. Any non-finite loss or gradient: stop and record.
2. Validation loss has not improved for 3 epochs: stop (early stop), keep the best checkpoint.
3. Wall time above 60 minutes, or GPU hours above the cap: stop.
4. Peak VRAM above 3.5 GB (checked with `nvidia-smi` during the run): stop.
5. Any other process on the GPU (`nvidia-smi`): stop and record the contention.
6. Any read of a `targets/` path by the input path (the loader refuses it; any refusal is a stop).
7. Exit codes other than 0 are reported as failures; the run is not repeated with changed settings.

### 6.3 Rollback

* Outputs go only to a new run directory (`runs/<pilot_run_name>/`), not to `runs/p25`, `runs/baseline_p2` or `docs/`.
* Revocation: delete `.local/gpu_approval.json` and unset `ORV_GPU_APPROVAL_TOKEN`; the gate refuses again.
* Nothing is deployed, pushed or served. The checkpoint is not used by the server, and any evaluation output stays labelled
  `NEURAL_UNTRAINED` until a checkpoint with a held-out sidecar exists (`configs/renderer.yaml` checkpoint rule).

---

## 7. Risks

| risk | evidence | mitigation |
|---|---|---|
| Labels wrong or biased (floating vehicles; full-coverage teacher) | section 1 B3; `docs/P26_DATA_AUDIT.md` sections 3-4 | Regenerate after the generator fix; do not supervise depth on vehicles |
| Lift too sparse for a 0.25 m grid | 18 % of in-view cells hit (front camera) | Design decision before a long run (C2); the pilot is a sanity run, not an accuracy claim |
| Dynamic class imbalance | 0.7 % positives vs `pos_weight` 4.0 | Decide the weight on held-out data (C3) |
| Overfitting to few families | 6 eval scenes, 3 shared families | B4; report in-family results only |
| Overconfident claims from overfit checks | `runs/p26/ml/overfit_loss*.json` (2-sample memorization, PASS) | Not evidence; reported as a sanity check only |
| fp16 behaviour unknown | not measured | fp32 pilot |
| Stale docs mislead the approver | B7 | Update RUN_APPROVAL before issuing the file |
| Budget not enforced | RUN_APPROVAL section 1 note | Stop criteria in 6.2 must be implemented with the loop |

---

## 8. Checklist against `docs/RUN_APPROVAL.md` section 4

| item | status for this pilot |
|---|---|
| 4.1 torch installation | **OPEN** (B2): CPU wheel installed; CUDA wheel needs approval |
| 4.2 local GPU use | **OPEN**: the user must approve RTX 3050 for the pilot with the batch and precision in 3.2 |
| 4.3 dataset export | **OPEN** (B3, B4): regenerate after the fix; held-out family missing |
| 4.4 downloads | none needed (no pretrained weights) |
| 4.5 cloud GPU | not requested |
| 4.6 approval file | **OPEN**: the user writes it after B1-B7 are closed |
| 4.7 held-out evaluation | **OPEN** (B4) |
| 4.8 benchmarks | CPU numbers in 3.1 were taken under load 5-8 (not isolated); a GPU benchmark needs `nvidia-smi` checks first |
| 4.9 scope | pilot would not push, install or touch other projects |

---

## 9. Hashes bound by this request (sha256, first 16 characters; re-hash before any approval)

| file | sha256 (prefix) |
|---|---|
| `configs/train_bev.yaml` (current, gated) | c6ccc596b4a851b5 |
| `configs/renderer.yaml` | 61f71ad6df5e8a04 |
| `examples/fixture/manifest.json` (legacy, B3) | a781b4cf0f160115 |
| `runs/p25/scenes/tune/SCENE_PARAMS.json` | c31f8ab062519333 |
| `runs/p25/scenes/eval/SCENE_PARAMS.json` | 578db14c4f9ded3b |
| `runs/p25/scenes/tune/manifest.json` | 3e5c78b424a465b7 |
| `runs/p25/scenes/eval/manifest.json` | 3ed62ac34c970484 |
| `src/openrealityview/training/gate.py` (unchanged) | a231ce26b4a782b5 |
| `src/openrealityview/models/lss_bev.py` (P26 per-sample warp change) | 0fbec655dc629f3f |
| `runs/p26/ml/audit_labels.json` | 6fa6941b5313d59f |
| `runs/p26/ml/cpu_measure.json` | d6361bcdcfd64ce5 |

---

## 10. What this document does NOT approve

* Any GPU training, CUDA installation, download, cloud job, or new config file.
* The use of the fixture or P25 scenes for claims beyond in-family sanity checks.
* Any change to the gate, to `configs/train_bev.yaml`, to `training/train_bev.py` or to `training/train_renderer.py`.
* Any claim of generalization, Tesla-like performance, or NEURAL_PREDICTED output.
