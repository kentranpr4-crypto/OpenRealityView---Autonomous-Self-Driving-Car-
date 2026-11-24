# P3 GPU approval request (LSS-BEV pilot): P3-G0 version

**Status: AWAITING_APPROVAL (GO for approval request; NO-GO for execution until the items in section 8 are closed).**
Owner: P3G0-GPU peer (Peer). Living document: the Lead and the user update it. Nothing in this document has run on a GPU.
No CUDA call, no GPU allocation, no download, no pip install, no cloud call and no training was performed to write it.
All numbers are from the CPU with `CUDA_VISIBLE_DEVICES=''`, or are labelled ESTIMATE / ASSUMPTION.

**History.** The P2.6 version of this request (sections 1-10, written before the P3 trainer existed) is kept verbatim at
`runs/p3g0/gpu_bundle/history/P3_GPU_APPROVAL_P26_version.md` (sha256 `eb3360428d5a07169e2914155363cbf9a93beec4c82ef8f77f563fcc565e4635`).
Its MEASURED CPU table (P2.6, fixture scene, `runs/p26/ml/cpu_measure.json`) is repeated in section 3.1 of this version. Blocker
history: B1 (no loop) is **closed on CPU** by the P3 trainer; B2 (CPU torch) is unchanged for the GPU; B3 is closed for new data; B4 is
open; B5 and B6 are closed by `configs/p3_pilot.yaml`; B7 is updated in `docs/RUN_APPROVAL.md`.

Labels used: **MEASURED** = measured in this session on this CPU (file given). **EXACT** = counted by torch or a file size.
**ESTIMATE** = formula over measured or exact inputs (inputs stated). **ASSUMPTION** = an input that is not verified (stated).
**PARTIAL** = only part of the claim was checked. **UNVERIFIED** = not checkable locally. **TO_VERIFY** = must be checked before use.

---

## 0. Decision requested

1. **Approve the pilot path** (the P3 trainer, `configs/p3_pilot.yaml`, sha256 `8f6e263e3954f34638826ff0b684571da773b3065723ba5fa9f81524da4e47ad`).
2. **Approve the proposed budget**: `max_gpu_hours: 0.5` (section 4), `max_wall_minutes: 60` (config), `max_vram_gb: 3.5` (config, allocated memory).
3. **Choose the target host**: local RTX 3050 Laptop (4 GB) or a remote GPU host. The user prefers remote (section 4.3). **Not chosen.**
4. **Approve the CUDA torch install** (approval item 4.1): size UNVERIFIED, and the wheel is TO_VERIFY (section 6).
5. **Lead verdicts (P3-G0 follow-up, recorded):** D1-D5 are decided (section 7). Trainer and gate findings S1-S3 are fixed; S4 is noted with no change (section 5.3). The open B-list is section 8.
6. Only then the user writes `.local/gpu_approval.json` (template: `runs/p3g0/gpu_bundle/APPROVAL_TEMPLATE.json`, section 9).

Not requested: a GPU run today, a CUDA install today, a download, a cloud job, or a push. Approving this text by itself launches nothing.

---

## 1. Blocker table (updated for P3-G0)

| id | blocker | status (2026-11-23) | evidence | owner / action |
|---|---|---|---|---|
| B1 | no training loop | **CLOSED on CPU.** `p3_trainer.py` (1075 lines) runs the CPU smoke to exit 0 (12 steps; gradient report PASS with only the expected zero rows of the unused semantic head; checkpoints; per-epoch eval). The GPU path is implemented, **not executed** | `runs/p3g0/cpu_smoke/run_20261123T133324Z/RUN_MANIFEST.json` (status COMPLETED, exit 0, global_step 12) | GPU path untested on hardware: see B-list item G5 |
| B2 | torch is CPU-only | **OPEN** (unchanged). `torch 2.14.1+cpu`; `torch.version.cuda` is None | `.venv` package list (read-only); `runs/p3g0/gpu_bundle/requirements-gpu.lock.txt` | approval item 4.1 (CUDA wheel) |
| B3 | legacy floating-vehicle labels | **CLOSED for new data.** P3 scenes come from the frozen generator (`runs/p3g0/frozen/p3_gen`) | `docs/P3_DATASET_MANIFEST.md` section 2; `runs/p3g0/scenes/DATA_LOCK.sha256` | legacy data stays excluded |
| B4 | no held-out family in tune/eval | **OPEN.** The P3 holdout is a different road radius (100 m) and is **not generated** (must stay absent until the single final evaluation) | `docs/P3_TRAINING_PROTOCOL.md` section 2; `runs/p3g0/scenes/holdout` absent (checked) | final evaluation step, not this pilot |
| B5 | config is a placeholder | **CLOSED.** `configs/p3_pilot.yaml` (mode `gpu_pilot`, train 12 scenes, val 6 scenes) | section 2 | — |
| B6 | warm-up longer than the run | **CLOSED.** warmup 20 steps, 510 total | `configs/p3_pilot.yaml` `schedule` | — |
| B7 | stale `docs/RUN_APPROVAL.md` | **CLOSED** in this package (superseded statements marked) | `docs/RUN_APPROVAL.md` | — |
| G1 | GPU VRAM not measured | **OPEN** (ESTIMATE from CPU tensors, section 3.3) | `runs/p3g0/resource/pilot_derived_estimates.json` | 1-epoch GPU smoke (B-list G5) |
| G2 | host not chosen | **OPEN** (user) | section 4.3 | user |
| G3 | CUDA/driver compatibility | **UNVERIFIED** locally (section 6.3) | `nvidia-smi` driver 595.99.02 (read-only); no `/usr/local/cuda*` | user / TO_VERIFY |
| G4 | camera-geometry reference not run on P3 frames | **OPEN** (protocol 4.4, 5.2). The BEATS rule cannot be applied yet | `docs/P3_TRAINING_PROTOCOL.md` section 14 item 4 | P25 owner (inference only) |

---

## 2. What would be approved

### 2.1 Model, code and config (EXACT unless stated)

| item | value | source |
|---|---|---|
| model | `openrealityview.models.lss_bev.LSSBEV` (`from_config`, pilot config) | code |
| **parameters** | **142,219** (EXACT, torch count, trainable = all) | `runs/p3g0/resource/cpu_pilot_b1.json` `params_EXACT` |
| parameter groups | backbone stem 464, block1 4,672, block2 18,560, block3 36,992, neck 7,280, bev_enc 18,496, ConvGRU 55,392, heads 363 | same JSON `params_by_group_EXACT` |
| config | `configs/p3_pilot.yaml`, sha256 `8f6e263e3954f34638826ff0b684571da773b3065723ba5fa9f81524da4e47ad` (section 9) | `sha256sum` |
| split manifest | `runs/p3g0/splits/P3_SPLIT_MANIFEST.json` sha256 `d2d1c3a2...23da` (matches the config pin) | `sha256sum` |
| data lock | `runs/p3g0/scenes/DATA_LOCK.sha256` sha256 `4d96c25c...796d14`, **verified now** (`sha256sum -c`, 13,378 files, exit 0) | `docs/logs/p3g0_gpu_data_lock_check.log` |
| code tree | `src/openrealityview`, 61 files, sha256 `9ea47d0f...a761a` (p3_repro.code_tree_sha256; equal to the smoke run) | `runs/p3g0/gpu_bundle/common.sh` |

### 2.2 Pilot schedule and data (config values; PROPOSED = the Lead's pre-registration, see section 7)

| item | value | note |
|---|---|---|
| train | `p3_train`: 12 scenes x 17 scored frames = **204 items per epoch** (frames 3..19; frames 0-2 are history) | `docs/P3_TRAINING_PROTOCOL.md` section 2.2; data-lock verified |
| validation | `p3_val`: 6 scenes x 17 = **102 frames per epoch** | same |
| holdout | `p3_holdout` **not read** (guard refuses; directory absent) | `runs/p3g0/scenes/holdout` absent |
| input | 6 cameras, 144 x 256, T = 4 (fp32) | config |
| batch | size 1 (loader requirement), **grad_accum_steps 4** = effective batch 4 | config; `p3_trainer.parse_settings` refuses batch > 1 |
| optimizer | AdamW lr 3e-4, weight decay 1e-4, betas (0.9, 0.999), grad clip 5.0 | config |
| schedule | cosine to 5 %; warm-up 20 steps; **10 epochs; 51 optimizer steps per epoch; 510 steps** (ARITHMETIC: 204 / 4 = 51) | config |
| precision | **fp32**, AMP off | config; section 3.4 |
| loss | drivable BCE (1.0) + dynamic BCE (pos_weight 4.0, weight 1.0), mask `ground_fov`; depth CE, uncertainty and warp mask OFF | config |
| seed, threads, determinism | seed 0; 4 threads; `use_deterministic_algorithms(True)`; CUBLAS_WORKSPACE_CONFIG set by the trainer and by launch.sh | config; `p3_trainer.py` |
| checkpoints | epoch ends only: `last.pt` each epoch; `best.pt` on a new best `drv_iou_frame_mean` | `p3_trainer._save_last`, `_save_best` |

**Finding (MEASURED, code reading + CPU):** the trainer calls `model.forward_with_aux` through `p3_trainer.model_call`, not
`forward`. The aux path adds 2.15 MB of saved-for-backward tensors (347.31 MB vs 345.16 MB; +0.62 %). Negligible for VRAM.
The request "forward_with_aux not needed" would need a trainer change (not requested; not blocking).

---

## 3. Resource estimates (E1-E5)

### 3.1 MEASURED on the CPU (this session, P3-G0), pilot path

Measurement: `scripts/p3g0_resource_measure.py` (`step`, `autocast`, `checkpoint`, `storage`, `drive`, `derive`). Each batch
size in its own process; `CUDA_VISIBLE_DEVICES=''`; 4 torch threads; real P3 train scenes through the split guard; the
trainer's own functions (`model_call` = forward_with_aux, `compute_losses`, `collate`, `BevSceneSource.sample`,
`frame_metrics`). Load before/after recorded (`runs/p3g0/resource/drive_summary.json`: load 2.6 to 4.3 on 16 logical
cores; the run took 53 s in total, far under the 20 min budget). Logs: `docs/logs/p3g0_gpu_cpu_measure.log`.

| quantity | B = 1 (supported) | B = 2 (model-level) | B = 4 (model-level) | note |
|---|---|---|---|---|
| micro step fwd + loss + bwd, median (s) | **0.527** (n = 8, range 0.504-0.540) | 1.089 (n = 3) | 2.405 (n = 3) | MEASURED; load 2.7-3.5 |
| saved-for-backward, trainer path (MB) | **347.31** (activations and inputs 346.74 + params 0.57) | 692.73 | 1,383.55 | MEASURED (`saved_tensors_hooks`, unique storages) |
| saved-for-backward, forward only (MB) | 345.16 (equals the P2.6 value in `budget.py`) | 688.42 | 1,374.95 | MEASURED |
| train FLOPs per micro step (torch FlopCounter, conv and matmul family) | 24.10 GFLOP | 48.20 | 96.40 | MEASURED (`FlopCounterMode`) |
| forward FLOPs | 8.10 GFLOP | 16.19 | 32.39 | MEASURED |
| CPU achieved rate (train FLOPs / micro median) | 45.8 GFLOP/s | 44.3 | 40.1 | MEASURED, derived |
| data load per sample, steady (s) | **0.094** (median of 8; first touch 0.10-0.11; same index again 0.09) | 0.103 | 0.162 (n = 3) | MEASURED; OS page cache not controlled |
| AdamW step (clip + step), extra timing (ms) | 1.3 (n = 5) | 1.1 | 1.5 | MEASURED (values not affected by timing) |
| eval per val frame: sample + actors JSON (s) | 0.082 | - | - | MEASURED |
| eval per val frame: forward + loss, no grad (s) | 0.116 | - | - | MEASURED |
| eval per val frame: `frame_metrics` (s) | 0.002 | - | - | MEASURED |
| peak RSS after build to peak (MB) | +1,247 (peak 1,498) | +2,410 (peak 2,661) | +4,553 (peak 4,804) | MEASURED, CPU process; NOT VRAM |

**Measurement provenance note (P3-G0 follow-up):** `p3_trainer.py` changed after these measurements (budget persistence and the reserved-VRAM stop; findings S2 and S3). The measured path (`models/lss_bev.py`, `training/p3_losses.py`, `training/data.py` are byte-identical by hash; the `model_call` body in `p3_trainer.py` was re-read and is unchanged, calling `forward_with_aux` with the same three keys); the JSON records the pre-change trainer hash `21d6bb327c8d5a0b6c70fa6d54df75f5f03a83fc57becc7d4884ed0f9fdabf5a`. Numbers are not re-measured.

The P2.6 measurement (history, MEASURED 2026-11-23 08:55, `runs/p26/ml/cpu_measure.json`, fixture scene, `model_forward` and
`bev_loss`, load 5-8): step median 0.683 / 1.746 / 3.834 s for B = 1 / 2 / 4; saved fp32 347.3 / 692.7 / 1,383.6 MB; RSS growth
824 / 1,547 / 2,794 MB. The P3-G0 values differ in RSS (different scenes, the data path and load), not in saved bytes (identical
to 1 byte for B = 1).

Checkpoint size (EXACT file size; section 3.5): a trainer-format checkpoint for the pilot model is **1,757,443 bytes**.

### 3.2 Mixed precision (E2): CPU bf16 autocast check, MEASURED; fp16 on CUDA UNTESTABLE here

CPU check (`runs/p3g0/resource/autocast_cpu_bf16.json`): one train forward + loss + backward, smoke size (72 x 128, T = 2), real
P3 train frame, identical weights and input, fp32 vs `torch.autocast('cpu', dtype=torch.bfloat16)`.

| result | value |
|---|---|
| finite loss, outputs and gradients under bf16 | **yes, yes, yes** |
| loss fp32 vs bf16 | 1.48210 vs 1.47907 (0.2 % relative) |
| max relative difference of the outputs vs fp32 (max abs diff / max abs of fp32) | drivable **3.8 %**, dynamic **2.9 %**, semantic 2.2 %, uncertainty 3.7 % |
| sigmoid > 0.5 decisions that agree with fp32 | drivable **99.94 %**, dynamic **99.99 %** |
| gradient relative L2 difference | **0.66 %** |
| ops whose floating outputs stay **fp32** under CPU autocast | `binary_cross_entropy_with_logits`, `div`, `grid_sampler_2d`, `mean` |
| ops with bf16 outputs (sample) | `convolution`, `native_batch_norm`, `relu`, `sigmoid`, `tanh`, `_softmax`, `index_add_` (the splat scatter), `cat`, `upsample_bilinear2d`, `sum` |

Interpretation: CPU bf16 is **not** CUDA fp16 (different kernels and accumulation). The result shows that the scatter
(`index_add_`) accumulates in reduced precision under autocast, the same risk as the LSS audit F9 (section 8 there).

**fp16 on CUDA: UNTESTABLE here** (no GPU use). Known risks from code reading (not measured):
1. `index_add_` in `LSSBEV.splat` accumulates in the tensor dtype; under fp16 autocast the BEV sums are fp16. LSS audit F9:
   fp16 CPU emulation gave max relative error 9.3e-4 for random values, so the risk is moderate, not proven for real data.
2. `_softmax` over the 48 depth bins runs in reduced precision under autocast (bf16 output on CPU above). fp16 softmax is
   less accurate; the lift weights are then also fp16.
3. `BCE-with-logits` is autocast-safe (fp32 on CPU; fp16 on CUDA per autocast policy, not verified here).
4. **GradScaler is required** for fp16 (the trainer uses `torch.cuda.amp.GradScaler`, which is deprecated in recent torch;
   UNVERIFIED on torch 2.14). Without a scaler, small fp16 gradients underflow.
5. The trainer's `_gpu_checks` reads `max_memory_allocated` only after an optimizer step; a precision change is a new config.

**Recommendation (PARTIAL evidence): fp32 for the pilot.** It is the configured and tested path, the VRAM estimate fits
without it, and the speed gain of fp16 is unmeasured. Any fp16 test is a new config and a new approval.

### 3.3 VRAM at batch 1, 2, 4 (E1): ESTIMATE from MEASURED CPU tensors

Formula (per batch B): `VRAM = context + 16 bytes x params + transient_factor x saved_activation_bytes(B)`.
* params = 142,219 (EXACT); 16 bytes per parameter = fp32 weight + grad + Adam m + v (ESTIMATE, the standard AdamW layout).
  Gives 2.28 MB, negligible.
* saved activation bytes: MEASURED on CPU (section 3.1, activations and inputs, parameter storage removed). For B = 2 and 4 they
  are MEASURED model-level (the same sample repeated, because the loader supports only B = 1).
* context = CUDA context plus cuDNN and cuBLAS workspace: **ASSUMPTION** 0.3 (low), 0.6 (central, the value in `budget.py`),
  0.9 (high) GB. Not measured (no CUDA call was made).
* transient factor on saved tensors: **ASSUMPTION** 1.0 / 1.2 / 1.5 (backward buffers and allocator fragmentation).

| batch | saved activations, MEASURED (MB) | VRAM low (GB) | **central (GB)** | high (GB) | CPU RSS growth, MEASURED proxy (MB; not VRAM) | fits 3.5 GB (central) |
|---|---|---|---|---|---|---|
| **1** (supported) | 346.7 | 0.65 | **1.02** | 1.42 | 1,247 | yes |
| 2 (model-level; loader does not support) | 692.2 | 0.99 | **1.43** | 1.94 | 2,410 | yes |
| 4 (model-level; loader does not support) | 1,383.0 | 1.69 | **2.26** | 2.98 | 4,553 | yes (by the estimate; the 4 GB card also drives the display) |

Notes. (a) **S3 resolved:** the trainer's stop now uses `torch.cuda.memory_reserved()` plus `budget_inputs.context_overhead_gb` (0.6 GB) against `max_vram_gb` 3.5, so the context and allocator reserve are counted. The 4,096 MiB card still has less than 4.0 GB for the run; the monitor's nvidia-smi cap (3,584 MiB) is stricter still. (b) B = 2 and
B = 4 are not supported by `training.data.collate` (one rig per batch) and by `parse_settings` (`batch.size` must be 1). They are
listed only for the decision. (c) The P2.6 analytic table (`docs/RUN_APPROVAL.md` section 3.2) is superseded: its activation count
was 1.7 times the measured one. (d) cuDNN workspace sizes depend on the algorithms chosen at run time: a GPU measurement is needed.

**Recommendation:** batch 1 with grad accumulation 4, fp32 (the config). Do not use the B = 4 row as a plan.

### 3.4 Parameters (E3): EXACT

142,219 trainable parameters (torch count, `model.parameters()`), all with `requires_grad`. Groups in section 2.1. The P2.6 value
(142,219) and `training/budget.py` (analytic) agree.

### 3.5 Dataset size, storage, checkpoints (E4): MEASURED file sizes, ESTIMATE for outputs

| item | value | basis |
|---|---|---|
| `runs/p3g0/scenes/train` | **195,224,294 bytes** of files (8,918 files, 12 scenes); `du -sb` 203,195,110 (the difference is directory entries) | EXACT (`os.walk`; `docs/logs/p3g0_gpu_storage.log`, `docs/logs/p3g0_gpu_du.log`) |
| `runs/p3g0/scenes/val` | **97,417,242 bytes** (4,460 files, 6 scenes); `du -sb` 101,406,746 | EXACT |
| per scene | train mean 16.13 MB (min 15.14, max 17.09); val mean 16.10 MB (min 15.53, max 16.63) | EXACT |
| per scene, per frame | about 0.8 MB per frame (6 JPEG RGB, 4 depth npz, occupancy, actors JSON, masks) | EXACT / ESTIMATE |
| `p3_holdout` (projected, not generated) | 6 x 16.25 MB (mean per scene of train and val, `os.walk`) = **about 97.5 MB** | ESTIMATE (same generator) |
| checkpoint (pilot model + AdamW state, trainer format) | **1,757,443 bytes** (model 570,580 + AdamW 1,137,852 + metadata) | MEASURED (scratch file); the smoke `last.pt` is 1,755,735 bytes (EXACT) |
| run output (2 checkpoints + 10 epochs of val rows + train log) | **about 7.3 MB** (checkpoints 3.5, eval rows 3.2, train log 0.24, aggregates 0.05) | ESTIMATE (linear from the smoke run: 3,120 bytes per frame row; 466 bytes per log line) |
| disk needed on the repo volume | 0.3 GB data + 0.1 GB holdout (later) + 7.3 MB output; preflight floor 2 GB | ESTIMATE |

Data-lock state: `sha256sum -c` passed on all 13,378 files now. **Data QA caveat (MEASURED by the data peer, recorded in
`docs/P3_DATASET_MANIFEST.md` section 6):** the P3 train and val sets FAIL the `p26_sim_audit` check `dimension_plausible`
(1,680 of 100 and 840 of 60 vehicle checks; vehicle widths up to 2.27 m against a 2.2 m window), while every other check passes.
This is a known deviation from P2.6 kept for comparability. It is a Lead decision (B-list D2).

### 3.6 Throughput and wall time (E5): CPU measured, GPU ESTIMATE from stated ranges

Per micro step (batch 1), the GPU compute uses the measured FLOPs (24.10 GFLOP train, 8.10 GFLOP forward) over an
**ASSUMPTION of effective throughput 0.5 to 2.0 TFLOP/s** (`configs/p3_pilot.yaml` `budget_inputs`; `budget.py`; NOT measured on
the GPU; the laptop peak was seen only in a search snippet, not verified), plus **ASSUMPTION** 20 to 80 ms of per-step overhead
(kernel launches and Python for a small model with many small ops). Cross-check: a CPU to GPU speed ratio of 3 to 10
(ASSUMPTION) applied to the measured CPU micro step.

| quantity | value | label |
|---|---|---|
| GPU micro step (fwd + loss + bwd) | **0.032 to 0.128 s** (ratio cross-check 0.053 to 0.176 s) | ESTIMATE |
| data per train sample, this host | 0.094 s (measured); remote host factor ASSUMPTION 0.5 to 2 | MEASURED / ASSUMPTION |
| per train item (data + GPU micro, sequential: one process, no DataLoader workers) | about 0.08 to 0.32 s (0.5x to 2x data, 0.032 to 0.128 s GPU) | ESTIMATE |
| per epoch (204 train items + 102 val frames) | **22 s to 86 s** | ESTIMATE |
| **whole pilot, 10 epochs** (full schedule) | **2.5 min (earliest early stop after epoch 7) to 14.3 min (all 10 epochs)**; plus process start and checks | ESTIMATE |
| bottleneck | data loading and GPU compute are about equal; they add up (no overlap in the trainer) | derived |

The wall-clock cap in the trainer is 60 min (config). The pilot's expected run (2.5 to 14 min) is well inside it. The
largest uncertainty is the GPU and remote data-loading time, which is unmeasured. **The first GPU run is the measurement.**

---

## 4. Budget, GPU hours and cost (E6)

### 4.1 Proposed caps

| cap | value | basis |
|---|---|---|
| `budget.max_wall_minutes` (config) | 60 min | P3 protocol; about 4 x the 14.3 min upper estimate |
| `max_gpu_hours` (approval file) | **0.5 h** (proposed) | about 2 x the 14.3 min upper estimate. Enforced by the trainer as cumulative train-loop time across resumes (`elapsed_s` persisted in each checkpoint, follow-up S2 fixed), see section 5 |
| `max_vram_gb` (config) | 3.5 GB on reserved memory + 0.6 GB context overhead (S3, implemented) | config; estimate central 1.0 GB at B = 1 |

### 4.2 Cost table (USD; ASSUMPTIONS, verify before use)

Local: electricity only. GPU W, extra system W and tariff are ASSUMPTIONS (`runs/p3g0/resource/pilot_derived_estimates.json`).
Remote: the price per GPU-hour is a generic range, **not a fetched quote**; verify on the provider's own page on the day.

| option | basis | cost at the 0.5 h cap | expected run (2.5 to 14.3 min) |
|---|---|---|---|
| local RTX 3050 4 GB (electricity) | (35 to 75 W GPU + 20 to 40 W rest of laptop) x 0.08 to 0.20 USD/kWh | **0.002 to 0.012 USD** | about 0.0002 to 0.006 USD |
| remote GPU, generic cheap class (T4/L4/A10G-like) | ASSUMPTION 0.2 to 1.5 USD per GPU-hour | **0.10 to 0.75 USD max spend** | about 0.01 to 0.35 USD (billing granularity and setup time not included) |

**Max spend = cap x price**: 0.5 h x 0.20 to 1.50 USD/h = 0.10 to 0.75 USD. Setup (venv, data copy, CUDA wheel download) adds
time that is billed on a remote host; a 45 min auto-stop guard is recommended (REMOTE_RUNBOOK section 0).

### 4.3 Local versus remote (the user prefers remote)

* Local 4 GB: works on the estimate (central 1.0 GB at B = 1) and the same code path; the laptop shares the GPU with the display,
  so the 3.5 GB cap is tighter than the card's 4.0 GB. The card is then in use for the whole run on the user's own machine.
* Remote: the speed is probably higher, but the provider, the host, the image and the driver are not chosen; the CUDA wheel
  and the driver must match (section 6). **Not chosen.**

---

## 5. Stop rules and early stopping (E7)

### 5.1 Pre-registered rule (`configs/p3_pilot.yaml`, `p3_trainer._select`)

* Monitored value: `drv_iou_frame_mean` on `p3_val` (per-frame mean observed-cell drivable IoU, after each epoch).
* Improvement: a value above the best by more than `min_delta` (0.0); equal values count as an improvement only if the
  validation loss is lower (`tie_breaker: val_loss`). A non-finite value never improves.
* Patience: 3 epochs without improvement, **counted only from epoch 5** (`min_epochs: 4`). The earliest possible early stop
  is therefore after **epoch 7** (1-based) if epochs 5, 6 and 7 do not improve on the best. Epochs 1-4 always run.
* Selection: the best checkpoint is the epoch with the highest value (`best.pt`); `last.pt` is the resume point.
* The config comment "cannot trigger before epoch 4" is consistent with this (it triggers at 7 at the earliest).

### 5.2 Hard stops (exit codes)

| condition | exit | record |
|---|---|---|
| non-finite loss term or gradient norm (checked before every optimizer step) | **7** | `FAILURE_RECORD.json` (step, term, last good checkpoint) |
| wall clock > `max_wall_minutes` 60, or elapsed > `max_gpu_hours`, both cumulative across resumes | **8** | `STOP_RECORD.json` |
| reserved VRAM (`torch.cuda.memory_reserved`) + `budget_inputs.context_overhead_gb` (0.6 GB) > `max_vram_gb` 3.5 GB, after each optimizer step (the log records allocated and reserved) | **8** | `STOP_RECORD.json` (reason `max_vram_gb`) |
| CUDA out of memory in any step | **6** | `OOM_RECORD.json` (no retry; see `OOM_RECOVERY.md`) |
| external monitor: memory.used above 3,584 MiB, a foreign compute process, or an unreadable nvidia-smi | SIGTERM (not a trainer exit) | `MONITOR_STOP.json` |
| gate refuses, token mismatch, config hash changed | **3** | stdout |
| CUDA not available with approval | **5** | stdout; never a silent CPU fallback |

### 5.3 Findings in the stop rules (for the Lead; S1-S3 FIXED per the Lead's verdicts; S4 noted, no change)

* **F-budget (FIXED, S2):** the wall and GPU-hours budgets are cumulative across resumes: `elapsed_s` is persisted in each checkpoint and restored (`P3Trainer._elapsed`). The approval's `max_gpu_hours` caps the total, not each process.
* **F-vram (FIXED, S3: reserved + context overhead vs cap):** the 3.5 GB cap counts allocated tensors only. The context (about 0.3 to 0.9 GB ASSUMPTION) and allocator
  reserve are not counted, so the physical card usage is higher than the cap. The external monitor uses nvidia-smi `memory.used`
  (includes the context) against 3,584 MiB, which is stricter. Lead decision on which number is the cap.
* **F-best (FIXED, S2):** `p3_trainer._restore` does not restore the best-checkpoint path, so after a resume `RUN_MANIFEST.json` can omit
  the best checkpoint unless the operator copies it (`OOM_RECOVERY.md` section 3).
* **F-monitor:** an unreadable nvidia-smi query is treated as a stop (conservative). A transient query failure stops a healthy run.

---

### 5.4 Checkpoint cadence, VRAM check timing, data verification, resume (follow-up F15)

* **Checkpoints at epoch ends only** (`runtime.checkpoint_every_steps: 0`): `last.pt` after every epoch, `best.pt` on a new best. A preemption, an OOM (exit 6) or a monitor SIGTERM loses up to **one epoch = 51 optimizer steps = 204 micro-batches**. Resume restarts from the last epoch end.
* **VRAM check after each step:** the reserved-plus-overhead check (section 5.2) runs after every optimizer step (51 per epoch). Memory peaks inside a forward or backward pass are not checked there; an allocation failure in those passes is caught as OOM (exit 6).
* **Data verified at run start:** the trainer verifies every byte it will read against `DATA_LOCK.sha256` before training (`dataset_hash(..., require_lock=True)`; a mismatch raises `DataIntegrityError`). Measured here for the same lock with `sha256sum -c` (13,378 files, about 320 MB): **8.7 s** (MEASURED). The trainer's own timing was not measured; the earlier rule of thumb (about 1 s per 200 MB) is an unmeasured estimate.
* **Resume requires the checkpoint sidecar:** `<checkpoint>.sha256.json` must exist and match the file's bytes; the bytes are then loaded with `torch.load(..., weights_only=True)`. A missing sidecar or a digest mismatch exits 3 and is never overridable.

---

## 6. Environment and version compatibility (E8)

### 6.1 Pinned versions (EXACT from the repo `.venv` via importlib.metadata, read-only; `runs/p3g0/gpu_bundle/requirements-gpu.lock.txt`)

| package | pin | note |
|---|---|---|
| Python | **3.10.12** | `.venv/bin/python` (GCC 11.4; the smoke run recorded the same) |
| torch | **2.14.1** base; the installed local build is `2.14.1+cpu` | CUDA build: **TO_VERIFY** (section 6.2) |
| numpy | 2.2.6 | EXACT |
| opencv-python-headless | 5.1.0.95 | EXACT (`cv2` is loaded by the data path) |
| pydantic / pydantic-core | 2.14.4 / 2.50.5 | EXACT |
| PyYAML | 6.0.4 | EXACT |
| pillow | 12.3.0 | EXACT |
| torch dependencies | filelock 4.1.0, fsspec 2026.9.0, Jinja2 3.1.6, MarkupSafe 3.0.4, mpmath 1.3.0, networkx 3.4.2, sympy 1.14.0, typing_extensions 4.16.0 | EXACT |
| (tests only, not needed for the run) | pytest 9.2.0 | EXACT |

Repo `.venv` package-list fingerprint (read-only `pip freeze | sha256sum`, 39 packages):
`f32b04707c79bd5fbd3cf2439b571e72500939e53abfd7fe4181d57fa5fce326` (`docs/logs/p3g0_gpu_venv_freeze_hash.log`).

### 6.2 CUDA build of torch (TO_VERIFY; approval item)

* The local torch is a CPU build: `torch.version.cuda` is None (read via attribute; no CUDA context). The wheel tag is
  `cp310-cp310-manylinux_2_28_x86_64`. The install source is not recorded (no `direct_url.json`): **UNVERIFIED**.
* Which CUDA builds exist for torch 2.14.1, and their wheel sizes: **UNVERIFIED** (no network use, by rule). The lock file
  has a placeholder `cuXXX` that pip will refuse until it is filled in: this is intended.
* Download size: **UNVERIFIED**; the CUDA wheel and its dependencies are large (order of GB; ASSUMPTION). Approval needed first.

### 6.3 NVIDIA driver and CUDA runtime (partly verified)

| item | value | source |
|---|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU, 4,096 MiB | **MEASURED** (`nvidia-smi --query-gpu=name,memory.total,driver_version`, read-only; `docs/logs/p3g0_gpu_nvidia_smi_query.log`) |
| driver | **595.99.02** | MEASURED (same query; `/proc/driver/nvidia/version`) |
| CUDA toolkit on the host | none found (`/usr/local/cuda*` absent) | MEASURED (read-only `ls`) |
| CUDA runtime that torch 2.14.1 ships against, and driver compatibility | **UNVERIFIED** (no local documentation for this combination; not fetched by rule) | TO_VERIFY |
| cuDNN and cuBLAS versions in the wheel | UNVERIFIED | TO_VERIFY |

The CUDA `driver` header from a plain `nvidia-smi` was deliberately not captured (only the one permitted query was run).

### 6.4 Requirements lock template

`runs/p3g0/gpu_bundle/requirements-gpu.lock.txt`: the pins above; the `torch` line carries `# TO_VERIFY`, and the index line is a
comment placeholder `cuXXX`. It is not installable until those are resolved, by design.

---

## 7. Pre-registration items: DECIDED by the Lead (P3-G0 follow-up)

| id | item | proposal | status |
|---|---|---|---|
| D1 | primary metric: per-frame mean vs pooled | **DECIDED: primary = per-frame mean observed-cell drivable IoU (pre-registered); pooled IoU reported as secondary** | decided by Lead |
| D2 | P3 sim audit `dimension_plausible` FAIL (section 3.5) | **DECIDED: accepted as the known P2.6 audit-window deviation** (vehicle scale up to 1.20 widens boxes above 2.2 m); recorded, not fixed | decided by Lead |
| D3 | early stopping: validation loss (approval 6.2) vs validation primary metric (protocol 8) | **DECIDED: patience 3 epochs after min_epochs 4; monitored value = per-frame mean drivable IoU; tie-breaker = validation loss** | decided by Lead |
| D4 | `pos_weight` 4.0 (config) vs about 140 (prior-matched) | **DECIDED: stays 4.0 for the pilot; the ~140 alternative is a labelled ablation only, chosen on `p3_val`, never on the holdout** | decided by Lead |
| D5 | eval cells: `observable` fallback vs the camera-geometry visibility mask | **DECIDED: observable (ground_fov) fallback for the pilot. NO BEATS verdict until the camera-geometry reference is run on P3 frames with the same cells** | decided by Lead |

---

## 8. GO / NO-GO table (E10)

**Overall: GO for the approval request. NO-GO for execution until items 1 to 4 are closed and the user accepts the G5 smoke
decision.** Lead verdicts (follow-up) closed S1, S2, S3; D1 to D5 decided; no BEATS verdict until the same-cells reference (item 9). The Lead finalises the wording and the decision; this peer does not decide it.

| # | blocking item | status | blocks | to close |
|---|---|---|---|---|
| 1 | approval file (user writes it; template given) | **NEEDS_APPROVAL** | every GPU run | user, after section 0 |
| 2 | CUDA torch wheel (index and local tag) and its size | **NEEDS_APPROVAL** + TO_VERIFY | the GPU venv | user approval; then verify the wheel |
| 3 | target host (local 4 GB or remote) | **OPEN (user)** | launch | user |
| 4 | CUDA runtime vs driver 595.99.02 compatibility | **UNVERIFIED** | the GPU venv | verify on the host (`torch.cuda.is_available` in preflight) |
| G5 | the CUDA trainer path has never run on a GPU (deterministic mode, `gather` warp, `fixed_conv` head, cuBLAS env) | **UNVERIFIED** | first run | recommend a separate approval for a **1-epoch smoke** (`--max-steps 4`, same config, own out dir) before the full pilot |
| 5 | GPU timing and VRAM not measured | **ESTIMATE** | the cap (0.5 h) | the smoke in item G5 gives the measurement |
| 6 | gate accepts a placeholder copied into the env var (S1) | **CLOSED by the training peer.** The gate rejects tokens containing `<`, `>` or whitespace, or starting with USER_FILLS/<USER. Regression test `test_regression_gate_rejects_a_placeholder_copied_into_the_env`. `launch.sh` keeps its own guard | none |
| 7 | budget per process, best path not restored on resume (S2) | **CLOSED by the training peer.** Cumulative wall and GPU budget persisted in the checkpoint; `best_path` restored on resume | none |
| 8 | VRAM cap counted allocated memory only (S3) | **CLOSED (Lead decision, implemented).** The stop uses `torch.cuda.memory_reserved()` + 0.6 GB context overhead against 3.5 GB; allocated and reserved are both logged | none |
| 9 | camera-geometry reference not run on P3 frames (G4) | OPEN (P25 owner) | the BEATS verdict only. **NO BEATS verdict** until it is run with the same cells (D5) | run P25 pipeline on P3 val frames (inference only); not blocking the pilot itself |
| 10 | eval cells fallback (D5) | DECIDED (observable fallback; no BEATS until the same-cells reference exists) | comparison fidelity | none for the pilot |
| 11 | sim audit `dimension_plausible` FAIL (D2) | DECIDED (accepted as the known P2.6 deviation) | a data-quality claim | none for the pilot |
| 12 | `oracle_loader` part loading not wired | not needed for the pilot (the trainer uses no part labels; grep of `datasets/oracle_loader.py` finds no `part`) | none for the pilot | none |
| 13 | depth head grid vs image grid (S4) | open; depth weight 0 in the pilot | secondary metric only | later ablation |
| 14 | holdout absent | **PASS** (checked) | — | — |
| 15 | data lock verifies (13,378 files) | **PASS** (checked now) | — | — |
| 16 | config pin equals the current file | **PASS** (checked now) | — | re-check at approval |
| 17 | CPU gate refusal and dry-run (exit 3 and exit 0) | **PASS** (checked now) | — | — |
| 18 | bundle dry run (`launch.sh --dry-run`) | see section 10 (run recorded) | — | — |

---

## 9. Approval file, hashes and the template

Template: `runs/p3g0/gpu_bundle/APPROVAL_TEMPLATE.json` (fails the gate as is: the env token is not set, and the placeholder
is rejected by `launch.sh`). The user copies it to `.local/gpu_approval.json` (untracked), fills in the token (at least 16
random characters, never written in any file), exports the same token as `ORV_GPU_APPROVAL_TOKEN`, and runs `launch.sh`.

| file | sha256 (final, 2026-11-23) |
|---|---|
| `configs/p3_pilot.yaml` (the pinned config) | `8f6e263e3954f34638826ff0b684571da773b3065723ba5fa9f81524da4e47ad` |
| `runs/p3g0/splits/P3_SPLIT_MANIFEST.json` | `d2d1c3a2661827b2362a409e241a1afbc8c93a94b522227d78b740cf42ec23da` |
| `runs/p3g0/scenes/DATA_LOCK.sha256` | `4d96c25c5ff86ab3c09bf7892cf00a2b2efef1b60e1c7d40937d0a2366796d14` |
| `runs/p3g0/splits/P3_DATA_LOCK_RECORD.json` | `3aee087207a8ba4a8b60540fba1a9556a9ce2f8fcbf6cdeb32a686349a2c65d9` |
| code tree `src/openrealityview` (61 files), re-pinned after the follow-up | `3238f5bd370f8d9346cad1b225779860d9c3d196dd061a9eb32dca9abaa53bb1` |
| `runs/p3g0/gpu_bundle/BUNDLE_MANIFEST.sha256` (bundle and pins, re-generated) | `b97d8753a2cfe4de93ea4b35410d7ac16ba9dd380602a5f97f36794dc8af31bb` |

---

## 10. Bundle, commands and the dry run (E9)

Directory: `runs/p3g0/gpu_bundle/`.

| file | role |
|---|---|
| `preflight.sh` | checks on the target: python and pins, the GPU alone (read-only `nvidia-smi` queries), `torch.cuda.is_available` (full mode), data lock, manifest, config, code tree, holdout absent, approval shape, disk. Starts nothing. `--no-gpu` for dry runs |
| `launch.sh` | **the one command**: gate, token rule, preflight, the trainer with the exact CLI, the monitor, tee'd logs into `runs/p3_pilot_<UTC>/`; `--dry-run`; `--resume <last.pt>` (new run dir) |
| `monitor_gpu.py`, `monitor_gpu.sh` | read-only nvidia-smi loop (memory, utilisation, temperature, power) to CSV; SIGTERM on memory above 3,584 MiB or a foreign compute process |
| `common.sh` | the pinned hashes and versions (one place) |
| `OOM_RECOVERY.md` | exit 6 meaning, resume with `--resume`, the no-retry rule |
| `ROLLBACK.md` | revoke, stop, remove only the pilot's own outputs, verify, discard the GPU venv |
| `REMOTE_RUNBOOK.md` | remote host steps; no credentials in any file |
| `APPROVAL_TEMPLATE.json` | template (section 9) |
| `requirements-gpu.lock.txt` | pinned lock with TO_VERIFY lines (section 6.4) |
| `history/` | verbatim copies of the P2.6 version of this document and of `RUN_APPROVAL.md` before P3-G0 |
| `BUNDLE_MANIFEST.sha256` | sha256 of all bundle files and of the pinned inputs |

**The launch command (for the user, after approval; never run by the peer):**

```bash
export ORV_GPU_APPROVAL_TOKEN="<the token from .local/gpu_approval.json>"    # typed by you
runs/p3g0/gpu_bundle/launch.sh
```

The command the launch runs (exact):

```bash
env CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=src \
  <gpu-venv>/bin/python -m openrealityview.training.train_bev --config configs/p3_pilot.yaml \
  --i-have-gpu-approval --device cuda --out runs/p3_pilot_<UTC>
```

**Dry run (recorded, no approval present, default path `.local/gpu_approval.json`):** `docs/logs/p3g0_gpu_dry_run.log`.
`runs/p3g0/gpu_bundle/launch.sh --dry-run` ran the no-GPU preflight (11 of 11 PASS, including the data lock, the holdout
absence, the code tree, the bundle manifest and the disk floor), then the gate, which **refused: exit 3** (`ORV_GPU_APPROVAL_TOKEN`
not set; approval file not found). No run directory was created and nothing was launched.

**Dry run with a scratch approval (gate APPROVED path):** `docs/logs/p3g0_gpu_dry_run_scratch_approval.log`. A temporary approval
file outside `.local/` with the pinned config hash and a dummy token: `DRY RUN RESULT: gate APPROVED and no-GPU preflight PASSED`,
**exit 0**, no run directory created, token not printed. The scratch file was deleted afterwards.

**Test evidence (P3-G0):** `tests/test_p3g0_gpu_bundle.py` 27 passed (`docs/logs/p3g0_gpu_pytest_full.log` has the full suite:
846 passed, exit 0, final run after the P3-G0 follow-up). Bundle manifest `runs/p3g0/gpu_bundle/BUNDLE_MANIFEST.sha256` (81 lines), its own sha256
`b97d8753a2cfe4de93ea4b35410d7ac16ba9dd380602a5f97f36794dc8af31bb` (regenerated after follow-up 2).

---

## 11. Checklist against `docs/RUN_APPROVAL.md` section 4

| item | status |
|---|---|
| 4.1 torch installation | **OPEN**: CPU build installed; CUDA build needs approval (section 6.2) |
| 4.2 local GPU use | **OPEN**: the user must choose local or remote (section 4.3) |
| 4.3 dataset export | **PASS** for P3 train and val (locked; holdout absent); sim audit caveat D2 |
| 4.4 downloads | none needed (no pretrained weights; `pretrained: false`) |
| 4.5 cloud GPU | not requested; prices are ASSUMPTIONS, not quotes |
| 4.6 approval file | **OPEN**: the user writes it after section 8 items 1-4 |
| 4.7 held-out evaluation | **OPEN** (B4): the holdout is one road radius and is only for the final step |
| 4.8 benchmarks | **DONE on CPU** with load recorded (section 3.1); GPU benchmark needs the smoke (G5) |
| 4.9 scope | pilot pushes nothing, installs nothing, touches no other project |

---

## 12. What this document does NOT approve

* Any GPU run, CUDA install, download, cloud job, or new config file.
* The use of P2.6 or P25 data (legacy generator, floating vehicles) or of `p26_test` for P3.
* Any change to the gate, `configs/train_bev.yaml`, `training/train_bev.py`, `training/p3_trainer.py` or the trainer's budget logic.
* Any claim of generalisation, real-world performance, or NEURAL_PREDICTED output.

## 13. Not verified (honest gaps)

* No GPU was used: GPU speed, GPU VRAM, the CUDA trainer path, cuDNN behaviour and deterministic-mode behaviour are not measured.
* fp16 on CUDA is not tested (section 3.2). CPU bf16 is tested only at the smoke size and for one sample.
* The data loader was timed with the OS page cache uncontrolled (no root); a cold read on a remote host can be slower.
* The remote host, its price, its CUDA and driver, and its data path are not chosen or measured.
* The torch CUDA wheel, its index and size, and the CUDA runtime compatibility are UNVERIFIED (no download by rule).
* The camera-geometry reference was not run on P3 frames; no BEATS verdict can be given.
* Nothing here is a model result. No checkpoint was trained or judged.
