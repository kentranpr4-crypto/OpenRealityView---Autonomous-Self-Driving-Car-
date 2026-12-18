# P3-G2 release report: portable RTX 4090 full-training release (Lead, 2026-11-24)

Status: **READY FOR A FIRST REMOTE RUN (GO, conditional; see section 9)**. Nothing in this release has run on a GPU.
Every GPU number (VRAM, speed, latency, GPU-hours used) is NOT_MEASURED until the first real run on the workstation.
Data provenance: `PROCEDURAL_SYNTHETIC_OPENREALITYVIEW` (procedural synthetic scenes from this repository; no CARLA,
nuScenes, Waymo or real-camera data).

## 1. The archive

| item | value |
|---|---|
| path | `dist/OpenRealityView_P3_FullTrain.tar.gz` (+ `.sha256`) |
| size | 258,022,435 bytes (258.0 MB); 13,494 entries; data 13,378 files verified against DATA_LOCK at build time |
| sha256 | `23d2deb4b837a404625188eb70c01d31257bd85b715e93e9713e6908b8eb43a3` |
| build | `make gpu-package` (`scripts/build_release.py`; streamed with tarfile, data not duplicated on disk; fixed mtime, uid/gid 0) |
| trust root | the external `.sha256` file; inside the archive `RELEASE_MANIFEST.sha256` is checked by `verify_bundle.sh` before any Python runs |
| config | `config/p3_full.yaml`, sha256 `f7d1563236c14f8fcd6b7efa0394f9b9da44bea658d5b68f7bc8de95224cb211` (NEW hash: a new approval is required) |

Workflow:
```
make gpu-package
scp dist/OpenRealityView_P3_FullTrain.tar.gz dist/OpenRealityView_P3_FullTrain.tar.gz.sha256 USER@HOST:~/
ssh -t USER@HOST            # TTY needed for the typed approval phrase (or use tmux)
sha256sum -c OpenRealityView_P3_FullTrain.tar.gz.sha256
tar -xzf OpenRealityView_P3_FullTrain.tar.gz
cd OpenRealityView_P3_FullTrain
bash train.sh --approve-gpu --mode full
# resume after an interruption:
bash train.sh --approve-gpu --mode full --resume
```

## 2. What the launcher does (`train.sh`)

0 `verify_bundle.sh` (coreutils `sha256sum -c`, first) -> A `verify_gpu.sh` (read-only nvidia-smi preflight: driver, GPU
name, VRAM from `memory.total`, compute capability, driver CUDA, busy-GPU refusal, RAM, disk, python) -> B `setup_env.sh`
(venv `.venv-release/` inside the release, torch 2.14.1+<cuXYZ> from download.pytorch.org chosen by the driver's CUDA,
`requirements.lock`, torch-check: CUDA available, capability, arch list, matmul) -> C `verify_data.sh` (9 checks) -> D
approval -> E smoke (4 optimizer steps, isolated `smoke/`) -> F train (up to 10 epochs) -> G evaluate (best.pt on p3_val)
-> R results archive (secret-scanned). GPU monitor alongside (own-process memory, `logs/gpu_usage.csv`).
`CUDA_DEVICE_ORDER=PCI_BUS_ID` is exported so the preflight-checked GPU is the trained GPU; torch's device name is
compared with the preflight name (mismatch -> exit 21).

## 3. Approval (feeds the existing gate; does not replace it)

`src/openrealityview/training/gate.py` is byte-identical to HEAD (sha256 `ef37b47a...`). Every GPU stage (smoke, train,
evaluate on CUDA) calls `check_gpu_approval` (flag + env token + approval file + config sha256 + scope `train_bev`).
`--approve-gpu` interactive path: shows config path + sha256, the 0.5 h cap, the GPU name and VRAM measured by the
preflight; the operator must type `APPROVE <first 12 hex of the config sha256> GPU 0.5h`; only then is
`approval/gpu_approval.json` created (O_EXCL, mode 0600, random token) and the token is given to the child process
environment only. Non-interactive: an operator-made `approval/gpu_approval.json` (from `approval/APPROVAL_TEMPLATE.json`)
plus `ORV_GPU_APPROVAL_TOKEN`, else exit 3. No approval is shipped; the template is rejected by the gate (tested).

## 4. Budget (0.5 GPU-hour cap kept; conflict analysis)

* Effective cap = min(approval `max_gpu_hours`, config `budget.max_gpu_hours_cap` = 0.5). `max_wall_minutes` 60 and
  `max_vram_gb` 3.5 kept from the pilot.
* Accounting (`p3_budget_ledger`): wall time of every GPU-holding process (smoke, each train segment, evaluate), persisted,
  resume-safe, and summed **across all runs under the same approval file** (keyed by the approval file's sha256 and mode).
  A fresh run does not get a fresh budget under the same approval. Expiry -> clean stop, checkpoint, partial report,
  status `BUDGET_EXHAUSTED`, exit 8. Renewal = new approval file; raising the cap = config edit (new config sha) + new
  approval + `--resume`.
* Conflict analysis (ESTIMATE from P3-G0 CPU measurements; `runs/p3g0/resource/pilot_derived_estimates.json`): 10 epochs =
  510 optimizer steps = 2,040 micro-batches + 102 validation frames per epoch. Host-side data loading measured at 0.093 s
  per sample on the laptop CPU is likely the bottleneck on a 4090. Estimated total including smoke: about 4 / 8 / 15 min
  (optimistic / central / pessimistic). The cap binds only if the workstation is more than about 2x slower than the
  pessimistic case. Not raised; the BUDGET_EXHAUSTED path exists and is tested.

## 5. Model and target audit (`docs/P3_G2_MODEL_AUDIT.md`)

No FOUNDATION_INVALID finding. Heads: drivable (trained), dynamic occupancy (trained, pos_weight 4.0; the prior-matched
value would be 127 on train / 146 on val), semantic rows (no target, not trained), uncertainty (weight 0, not trained).
**There is no independently supervised depth head** (the LSS depth distribution is internal; `depth_ce` weight 0).
Positive rates on p3_train inside the loss mask: drivable 0.4398, dynamic 0.0078. The drivable label includes vehicle
footprints (98.4 % of observable vehicle cells are drivable = 1); train and eval use identical definitions.
Minor: BEV encoder centre offset +0.125 m (noted, no change).

## 6. Geometric reference (P3-G0 open item 4, now computed)

Camera-only CAMERA_GEOMETRY pipeline (P25 default config, inference from RGB + calibration + ego pose only) on the
102 scored p3_val frames (6 scenes x frames 3..19), scored with `p3_eval.frame_metrics/aggregate`:
drivable IoU frame-mean **0.8511** (pooled 0.8442; precision 0.909, recall 0.922); per scene 4201 0.7613, 4202 0.9332,
4203 0.7592, 4204 0.9048, 4205 0.9106, 4206 0.8377; dynamic IoU frame-mean 0.0148. Masks: `eval_cells` = reference
visibility & ~unknown (mean 0.8253 of cells), `observable` = ground-FOV (mean 0.9786); both stored per frame in
`manifests/geometric_reference/masks.npz` (240 x 160 at 0.25 m, same grid as the model output).
Lead decision: training selection / early stopping stay on the pre-registered `observable` mask; the final comparison
with the reference uses the reference's `eval_cells` on the identical frames (paired cluster bootstrap, 2000 resamples,
seed 2026). The evaluation refuses to compare when frames or masks differ.

## 7. What was repaired / reused from the P3-G0 bundle

Reused: gate, trainer loop (checkpoint sidecar + `weights_only`, cumulative elapsed, NaN/OOM exits), preflight rules,
monitor (adapted to own-process memory), torch pin. Repaired: torch CUDA build was TO_VERIFY with no install path (now
chosen at install time by driver CUDA, with a post-install check); approval had to be hand-made in `.local/` (now a typed
phrase or an operator file in `approval/`); budget was not cumulative across fresh runs (now approval-wide); no smoke
isolation, no SIGTERM/SIGHUP checkpoint, no resume pointer, no results archive, no report (all added); stale cursor saved
on a budget stop (fixed). The P3-G0 bundle itself is unchanged and is SUPERSEDED: its pins (code tree `3238f5bd...`) no
longer match `src/`, so its own preflight now refuses to launch (3 tests in `tests/test_p3g0_gpu_bundle.py` fail for this
reason; not edited, decision for the user).

## 8. Test evidence (CPU only, `CUDA_VISIBLE_DEVICES=` everywhere)

See `docs/P3_G2_ACCEPTANCE.md` for the full table.

## 9. GO / NO-GO

GO for the first remote run, with these conditions: run on a single-GPU host or accept the PCI-order identity check; run
inside tmux (or `ssh -t`); expect a possible exit 21 on a busy desktop GPU (deliberate `--allow-busy-gpu "reason"`);
expect the first run to be the first real measurement of CUDA compatibility. Real-GPU risks: torch 2.14.1+cuXYZ wheel
availability (UNVERIFIED), workstation Python version vs pins (generated on 3.10.12), no internet on the workstation
(use `--wheelhouse`), CUDA determinism of `index_add_` (UNVERIFIED), the conservative 3.5 GB VRAM cap.

## 10. Not verified

Any CUDA execution, GPU speed/VRAM, torch CUDA wheel availability, the real pip install, the wheelhouse path, a real SSH
drop, multi-GPU hosts, the full 102-frame model evaluation on a trained model, any model-quality claim.
