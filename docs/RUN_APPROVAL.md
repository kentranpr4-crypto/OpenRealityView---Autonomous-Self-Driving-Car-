# RUN_APPROVAL.md: gated training, budgets, and the approval checklist

**Status (updated 2026-11-23, P3-G0, blocker B7): AWAITING_GPU_APPROVAL.** The current approval request for the P3
LSS-BEV pilot is **`docs/P3_GPU_APPROVAL.md` (P3-G0 version)**; read that first. No GPU has been used and no training has
been launched. **Superseded in this update:** the statements that "no torch package is installed" (section 2, section 4.1)
and that the analytic numbers are the only estimates (section 3). The torch CPU build IS installed in `.venv`
(`torch 2.14.1+cpu`, `torch.version.cuda` None), and the MEASURED CPU values are in `docs/P3_GPU_APPROVAL.md` section 3.1
(`runs/p3g0/resource/`). The pilot approval file must bind `configs/p3_pilot.yaml` (not `configs/train_bev.yaml`).
The text below is kept as history; superseded statements are marked **SUPERSEDED**.

The numbers below come from `training/budget.py` (analytic, no torch) and are labelled EXACT (parameter and MAC counts)
or ESTIMATE (memory, storage, time).

> History note: the P2.6 version of this file is preserved verbatim at
> `runs/p3g0/gpu_bundle/history/RUN_APPROVAL_pre_P3G0.md` (sha256 `0700df3fddfc0f919ebc35152d5a571fab00749139b160cfed404a58bf4fc6a2`).

---

## 1. What is gated, and how

Training entry points: `openrealityview.training.train_bev` and `openrealityview.training.train_renderer`.
Both pass through `training/gate.py`. Training is **refused** (exit code 3, status `AWAITING_GPU_APPROVAL`)
unless **all** of the following hold:

1. the CLI flag `--i-have-gpu-approval` is present;
2. the environment variable `ORV_GPU_APPROVAL_TOKEN` is set, is not a placeholder, and has at least 16 characters;
3. a local, untracked approval file exists (default `<repo>/.local/gpu_approval.json`; override with `ORV_GPU_APPROVAL_FILE`) with keys `token`, `scope`, `config_sha256`, `max_gpu_hours`;
4. the file's `token` equals the environment token (constant-time comparison);
5. the file's `scope` equals the command's scope (`train_bev` or `train_renderer`);
6. the file's `config_sha256` equals the SHA-256 of the config file that will be used, so an approval cannot be reused after the config changes.

Notes:
* `max_gpu_hours` is recorded and validated (must be > 0). **Enforcement is not implemented**, because the training loop itself is not implemented in this work package.
* Token values are never printed. Refusal reasons name the failing condition only.
* `.local/` must stay untracked. The project is not a git repository at present. If git is initialized, add `.local/` to `.gitignore` first.
* **Dry-run never needs approval** and never touches torch or a GPU.

### 1.1 Approval file template (the USER writes this; the assistant does not create it)

*P3-G0 note:* the template below uses the legacy placeholder config. For the P3 pilot use
`runs/p3g0/gpu_bundle/APPROVAL_TEMPLATE.json` (binds `configs/p3_pilot.yaml`, sha256 `8f6e263e...`), as described in
`docs/P3_GPU_APPROVAL.md` section 9. The gate rules are unchanged.

Create `.local/gpu_approval.json` in the project root:

```json
{
  "token": "<random string, at least 16 characters, e.g. from: python3 -c 'import secrets; print(secrets.token_urlsafe(24))'>",
  "scope": "train_bev",
  "config_sha256": "<output of: sha256sum configs/train_bev.yaml  (first field)>",
  "max_gpu_hours": 6
}
```

Then export the same token in the shell that runs the command:

```bash
export ORV_GPU_APPROVAL_TOKEN="<the same token>"
```

For renderer training use `"scope": "train_renderer"` and the SHA-256 of `configs/renderer.yaml`.

### 1.2 Exact commands

Equivalent `make` targets (`make train-bev`, `make train-renderer`) are **not** created in this work package
(the Makefile is owned by the lead). The commands below are the equivalents.

```bash
# dry run: resolved config, EXACT parameter counts, ESTIMATE budget; exit 0; no GPU, no torch
.venv/bin/python -m openrealityview.training.train_bev --config configs/train_bev.yaml --dry-run
.venv/bin/python -m openrealityview.training.train_renderer --config configs/renderer.yaml --dry-run

# without approval: refused, exit 3
.venv/bin/python -m openrealityview.training.train_bev --config configs/train_bev.yaml

# with approval (only after the checklist in section 4 is complete)
.venv/bin/python -m openrealityview.training.train_bev --config configs/train_bev.yaml --i-have-gpu-approval
.venv/bin/python -m openrealityview.training.train_renderer --config configs/renderer.yaml --i-have-gpu-approval
```

**SUPERSEDED (P3-G0):** the sentence below is true only for the legacy placeholder `configs/train_bev.yaml`, which
still exits 4 (`NOT_IMPLEMENTED`) with approval. The P3 pilot config (`configs/p3_pilot.yaml`, `mode: gpu_pilot`) runs the
implemented P3 trainer (`training/p3_trainer.py`; CPU smoke verified, GPU path not executed). Exit 5 means CUDA is not
available with approval (never a silent CPU fallback).

~~With full approval, the current package still **does not launch training**. It exits 5 if torch is not
installed, and exits 4 (`NOT_IMPLEMENTED`) if torch is installed, because the training loop depends on the
exported teacher dataset (P1 exporter, another owner's scope) and is not implemented here.~~

---

## 2. Environment facts (VERIFIED this session)

| Item | Value |
|---|---|
| Python | 3.10.12 (venv `.venv`) |
| numpy / OpenCV / pydantic | 2.2.6 / 5.1.0 (`cv2.__version__`, opencv-python-headless) / 2.14.4; PyYAML, Pillow and pytest installed |
| torch | **SUPERSEDED (P3-G0): `2.14.1+cpu` IS installed in `.venv` (CPU build, `torch.version.cuda` None; read-only check 2026-11-23).** The CUDA build is still an approval item (section 4.1). Original text: "NOT INSTALLED. Installing it is an approval item (see section 4.1)." |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB, idle at 14 MiB used at check time. **Not used by this work package.** |
| Host RAM | about 15.7 GB total; about 4.4 GB available at check time (other agents running) |
| CPUs | 16 logical |
| CARLA | not installed (adapter is optional; not in this work package) |

---

## 3. Budget (numbers from `training/budget.py`, run with `--dry-run`)

### 3.1 Models

| Model | Parameters (EXACT) | Forward MACs per sample (EXACT) | Notes |
|---|---|---|---|
| LSS-BEV small (`configs/train_bev.yaml`) | **142,219** | **4.13 GMAC** (T=4 frames x 6 cameras, 144x256 input, 240x160 BEV at 0.25 m, state 120x80 at 0.5 m) | backbone 67,968; BEV encoder 18,496; ConvGRU 55,392; heads 363 |
| Novel-view U-Net (`configs/renderer.yaml`) | **871,283** | **7.5 GMAC** per rendered view (288x512 output) | conditioning 38,208; encoder/decoder and recurrent bottleneck the remainder |
| NumPy random fallback (renderer, runs now) | **7,571** | not applicable | untrained, fixed seed, not a learned model |

### 3.2 VRAM ESTIMATE vs the 4 GB laptop GPU

**SUPERSEDED (P3-G0):** the analytic activation count below is 1.7 times the MEASURED CPU count for the pilot path
(`runs/p3g0/resource/cpu_pilot_b1.json`: 346.7 MB saved activations at batch 1, against 580 MB per sample analytic). The
current VRAM ESTIMATE, built from MEASURED tensors, is in `docs/P3_GPU_APPROVAL.md` section 3.3: batch 1 central 1.02 GB
(0.65 to 1.42 GB), batch 2 central 1.43 GB, batch 4 central 2.26 GB (model-level). The table below is the original text.

Formula: `VRAM ≈ 0.6 GB (context and cuDNN workspace, ESTIMATE) + 16 bytes x params (fp32 weights, grads, Adam m and v) + saved activation elements x batch x bytes per element`.
Saved-activation counts are an ESTIMATE of tensors kept for backward (about 3 per conv output plus its input). Real usage may differ by ±50 %. **Not measured.**

| Model | Precision | batch 1 | batch 2 | batch 4 | Fits 3.5 GB target? |
|---|---|---|---|---|---|
| LSS-BEV (T=4) | fp16 | 0.89 GB | 1.18 GB | 1.76 GB | batch up to 4 (ESTIMATE) |
| LSS-BEV (T=4) | fp32 | 1.18 GB | 1.76 GB | 2.92 GB | batch up to 4 (ESTIMATE) |
| Novel-view U-Net | fp16 | 0.78 GB | 0.95 GB | 1.29 GB | batch up to 4 (ESTIMATE) |
| Novel-view U-Net | fp32 | 0.95 GB | 1.29 GB | 1.96 GB | batch up to 4 (ESTIMATE) |

Interpretation: by these estimates, **both models fit the RTX 3050 4 GB for a small pilot** (batch 1 to 2 for
safety margin). In LSS the frustum lift dominates activations: about 85 M of the 145 M saved elements at T=4 (2 x 10.6 M per frame, times 4 frames). Doubling T to 8 roughly doubles that term, so T=8 should use per-frame gradient checkpointing (`batch.gradient_checkpointing_per_frame`), which is **not implemented yet**.

### 3.3 Dataset storage ESTIMATE

Assumptions (NOT measured): 640x360 RGB JPEG about 60 KB per camera; 512x288 teacher JPEG about 40 KB; 4 teacher views per frame; depth stored as float16 640x360 (460.8 KB per camera per frame) if kept at full resolution.

| Plan (planning assumption) | RGB only (6 cams) | + 4 teacher views | + depth fp16 (all cams) |
|---|---|---|---|
| pilot: 20 scenes x 100 frames | 0.72 GB | 1.04 GB | 6.57 GB |
| medium: 100 scenes x 200 frames | 7.2 GB | 10.4 GB | 65.7 GB |

Depth dominates storage. Consider storing depth at 1/4 resolution or only for training frames.

### 3.4 GPU-hours ESTIMATE

Formula: `hours = samples x epochs x train GFLOP per sample / (effective TFLOP/s x 1e3 x 3600)`, with train GFLOP per sample = 3 x forward GFLOP (2 FLOP per MAC).

* Basis: 20,000 samples (medium plan, 100 scenes x 200 frames), 20 epochs for LSS (train GFLOP per sample 24.8), 30 epochs for the U-Net (45.0 GFLOP per sample).
* Effective throughput assumed **0.5 to 2.0 TFLOP/s** (ESTIMATE, for small convolutions and scatter). The laptop GPU's datasheet peak was **not** verified this session. Replace this range with a measured benchmark after approval.
* **LSS-BEV: about 1.4 to 5.5 GPU-hours.** **U-Net: about 3.8 to 15 GPU-hours.** These are ranges, not measurements.
* Inference (forward only, GPU): LSS about 4 to 17 ms per sample; U-Net about 8 to 30 ms per rendered view. ESTIMATES only.
* Measured NumPy renderer (CPU, not a learned model): see `docs/EXPERIMENTS.md` section 0.

### 3.5 Why a ~1B-parameter model from scratch is out of scope

* Parameters alone: 1e9 x 16 bytes (fp32 weights, grads, Adam m and v) = **16 GB** before activations. The RTX 3050 has 4 GB.
* Even fp16 weights with 8-bit Adam (about 6 GB under the 2+2+2 bytes-per-parameter assumption) does not fit 4 GB.
* A 1B model needs a 24 GB or larger GPU for the states alone, plus a much larger teacher dataset than this project will collect, and hundreds of GPU-hours at the estimated throughput. None of that is justified without a working small baseline and held-out evaluation.
* Decision: the P4 path is the 0.87 M-parameter U-Net, then a clearly marked latent flow-matching option only if the baseline shows a gap. Any larger model needs a separate, explicit approval.

### 3.6 Recommendation: what fits where

| Work | RTX 3050 4 GB (local, after approval) | Cloud GPU |
|---|---|---|
| Dry-run, budget, config checks | yes (no GPU used) | no |
| Forward and backward smoke test (batch 1, T=4) | yes (about 0.9 GB estimated, fp16) | not needed |
| LSS-BEV pilot (20 scenes x 100 frames, 20 epochs) | yes, about 0.14 to 0.55 GPU-hours by the formula in 3.4 (2,000 samples x 20 epochs x 24.8 GFLOP) | optional |
| LSS-BEV full (100 scenes, 20 epochs) | possible but slow (up to about 5 hours at the assumed rate) | preferred for speed |
| Novel-view U-Net stage 2 (on frozen BEV features) | yes | preferred for the sweep of ablations |
| Ablation sweep (section EXPERIMENTS) | no (too many runs) | yes, if approved |
| Any model around 1B parameters | no | only with a separate, explicit approval; not recommended |

No cloud job has been priced or started. Cloud cost is **not estimated** in this document.

---

## 4. Approval checklist (tick before running with `--i-have-gpu-approval`)

Each item needs an explicit user decision. The assistant does not decide them.

- [ ] **4.1 torch installation.** **SUPERSEDED (P3-G0):** the CPU torch build (`2.14.1+cpu`) is installed in `.venv`. The
  CUDA build is still an approval item: the exact wheel and its index are TO_VERIFY, and its size is UNVERIFIED (no download
  by rule). See `docs/P3_GPU_APPROVAL.md` section 6 and `runs/p3g0/gpu_bundle/requirements-gpu.lock.txt`.
  Original text: "Installing a CPU or CUDA torch wheel is an approval item (size well above 50 MB; the CUDA build is far larger; sizes were not measured in this session). Specify the exact package and version and whether it is CPU or CUDA. Until approved, no torch is installed and the torch tests skip."
- [ ] **4.2 Local GPU use.** Approve the RTX 3050 4 GB for a pilot run, with the batch size and precision chosen from section 3.2. Confirm no other GPU jobs are running (`nvidia-smi`).
- [ ] **4.3 Dataset export.** The P1 exporter must produce a dataset that passes `scripts/check_dataset.py` with splits by scene (see EXPERIMENTS.md). Approve the storage in section 3.3.
- [ ] **4.4 Downloads.** No pretrained backbone, LPIPS weights, or nuScenes data is downloaded by default. Each one is a separate approval (size and license check first).
- [ ] **4.5 Cloud GPU.** If used, approve the provider, GPU type, budget, and the GPU-hours range in section 3.4. Not priced here.
- [ ] **4.6 Approval file.** `.local/gpu_approval.json` with the correct scope, config SHA-256, and `max_gpu_hours`, and `ORV_GPU_APPROVAL_TOKEN` exported. Do not commit the file.
- [ ] **4.7 Held-out evaluation.** The split file must contain held-out towns, weather, or time-of-day combinations before any generalization claim (`configs/train_bev.yaml` `splits.held_out`).
- [ ] **4.8 Benchmarks.** Before any timing run, check contention (`uptime`, `nvidia-smi`) and record conditions. A command that exits 0 is not proof of a valid benchmark.
  *P3-G0 status:* CPU timings of the pilot path are done with load recorded (`runs/p3g0/resource/`, `docs/logs/p3g0_gpu_cpu_measure.log`). No GPU benchmark has been run; the first GPU run (or a smoke under its own approval) is the measurement.
- [ ] **4.9 Scope.** Confirm the run does not push to any remote, touch other projects, or install system software.

Stop conditions: any hook prompt or denial, any download above about 50 MB, any out-of-scope install, or any production or hardware-control action. Stop and report `NEEDS_APPROVAL`.

---

## 5. Known limitations of this gate

* The gate checks an approval record. It cannot prove that the GPU is free or that the budget is respected at run time.
* **SUPERSEDED (P3-G0):** the P3 training loop is implemented (`training/p3_trainer.py`) and was verified on CPU (smoke run to
  exit 0). The legacy placeholder path still stops with exit 4. Its GPU path has NOT been executed.
  Original text: "The training loop itself is **not implemented** in this work package, so an approved run stops with exit 4 or 5 after the checks."
* Torch model code (`models/lss_bev.py`, `models/novel_view_unet.py`) was **not executed** here. Its parameter counts are pinned analytically and cross-checked by torch-gated tests that SKIP in this environment.
* Status remains **AWAITING_GPU_APPROVAL** until the checklist above is complete and a run is explicitly approved.
