# P3-G0 Report: GPU training preflight (Lead, 2026-11-23)

Labels: SYNTHETIC_BENCH (procedural data only), CPU_SMOKE_PLUMBING_ONLY (every training number below). **No GPU was used.
No model has been trained to a result. Nothing here is evidence of accuracy or generalization.**
Mode: SLP DEVELOPMENT + REVIEW. Peers: P3G0-DATA, P3G0-MODEL, P3G0-EVAL, P3G0-TRAIN, P3G0-GPU, P3G0-SLP, P3G0-REVIEW
(independent review). The Lead integrated and re-verified on the integrated tree (section 8).

Companion documents: `docs/P3_TRAINING_PROTOCOL.md` (protocol), `docs/P3_DATASET_MANIFEST.md` (data and splits),
`docs/P3_GPU_APPROVAL.md` (approval request, resources, GO/NO-GO), `docs/P3_LSS_AUDIT.md` (model audit),
`docs/P3G0_WHEEL_ROAD_AUDIT.md`, `docs/P3G0_SLP_RELIABILITY.md`, `docs/RUN_APPROVAL.md` (B7 update),
`runs/p3g0/manifest_reconciliation/RECONCILIATION.md`, `runs/p3g0/gpu_bundle/`.

## 0. Verdict

* **GO for the GPU approval request. NO-GO for GPU execution** until the user closes the approval items in section 7.
  The training entry point refuses without the approval (Lead-verified, exit 3, no output dir created).
* All CPU-checkable preflight items pass on the integrated tree: `make smoke` **859 passed, 0 failed, 0 skipped**, dataset
  PASS (`docs/logs/p3g0_lead_final_smoke2.log`; P2.6 baseline 545 at the start of this package,
  `docs/logs/p3g0_lead_pre_smoke.log`).

## 1. Section A: data integrity

| item | result | evidence |
|---|---|---|
| A1 `body_clearance_m` | Optional per-actor GT field, opt-in (`SyntheticConfig.export_part_geometry`, default False). Default generator output byte-identical (existing digest tests pass). All old data validates. | `datasets/oracle_schema.py`; `tests/test_p3g0_schema_compat.py`; check_dataset PASS on fixture, p25 tune/eval, p26 tune/val/test, p3 train/val (`docs/logs/p3g0_data_*.log`) |
| A2 body / wheel / whole-vehicle | Optional part geometry (body, cabin, wheel boxes in the actor frame) next to the whole-vehicle box; opt-in. `oracle_loader.py` does NOT yet load `targets/part/` (not needed by the trainer; open item). | `docs/DATASET_SCHEMA.md` section 11 (append-only; Lead verified the old bytes are an exact prefix) |
| A3 wheel vs road | **Both a perception error and a label-definition issue.** Tune-only (p26_tune, 80 frames). Wheel pixels: predicted ROAD 0.009, OTHER 0.453, OBSTACLE 0.419, UNKNOWN 0.118 (n = 109,425). Wheels at contact height (< 0.05 m): 0.603 labelled ground, but depth error small (median +0.02). Body pixels labelled ROAD at 0.3-1 m: signed RELATIVE depth error +0.99 ((d - z)/z). GT: wheel pixels are SEM_VEHICLE 100 %; the drivable teacher covers 99.1 % of non-ego wheel footprints (no tyre class; footprint drivable). The P2.6 "77 %" used a different selection (lowest contact pixel per column, n = 1,414); the direction agrees. | `docs/P3G0_WHEEL_ROAD_AUDIT.md`; `runs/p3g0/wheel_road_audit/WHEEL_ROAD_AUDIT.json` (Peer numbers; not re-run by the Lead) |
| A4 preservation | 25,731 pre-existing files hashed before any work (`runs/p3g0/PRESERVED_PRE_P3G0.sha256`). Lead re-check: every file under `runs/` and `examples/` unchanged. Changed docs are only the ones the user asked to update (STATUS, DECISIONS, P3_GPU_APPROVAL, RUN_APPROVAL with old versions kept in `runs/p3g0/gpu_bundle/history/`), SLP_HOOK_PROPOSAL (asked to refine) and DATASET_SCHEMA (append-only). | `docs/logs/p3g0_lead_verify.log`, section 8 |
| A5 seven manifest discrepancies | Reconciled WITHOUT editing old files. The 7 `runs/p25` summaries were rewritten 63-81 s after `runs/baseline_p2/MANIFEST.sha256` (06:29 vs 06:28 UTC); their raw inputs are unchanged; re-analysis of the raw files reproduces all 98 shared metrics exactly (using the CURRENT config `533ab95e…`, not the config recorded in the summaries `8e4e5c18…`; RECONCILIATION.md section 3); no reported number depends on them; the pre-rewrite bytes cannot be recovered. New addendum pins all 100 entries (verifier PASS). | `runs/p3g0/manifest_reconciliation/{RECONCILIATION.md,ADDENDUM.sha256,RECONCILIATION_EVIDENCE.json}` |
| A6 split lock + new holdout | New manifest `runs/p3g0/splits/P3_SPLIT_MANIFEST.json`, sha256 `d2d1c3a2…`, created 11:02:34Z, **before** the first scene file (11:03:17Z, Lead-checked). p3_train seeds 4101-4112 (12 scenes, 240 frames, 203,195,110 B by `du -sb`), p3_val 4201-4206 (6 scenes, 120 frames, 101,406,746 B; `docs/logs/p3g0_gpu_du.log`), **p3_holdout 4301-4306: new family = 100 m road radius (no earlier split used it), NOT generated, directory absent.** Generation of the holdout is NOT implemented yet (`scripts/p3g0_generate.py` refuses p3_holdout unconditionally); a future, guarded work package must add it for the single final evaluation.** p26_test labelled NOT_PRISTINE (evaluated once in P2.6); no purpose allowed. Data lock: `runs/p3g0/scenes/DATA_LOCK.sha256` (13,378 files; Lead `sha256sum -c` exit 0). Draft 1 of the manifest was rejected by its own verifier before any generation (kept in `splits/superseded/`). | `docs/P3_DATASET_MANIFEST.md`; `datasets/p3_splits.py` (holdout needs purpose `final_eval` + a token whose sha256 is in the manifest; token stored untracked in `.local/p3_holdout_token.txt`) |
| A7 leakage | Leak tests extended to the loader and training path: 27 tests (`tests/test_p3_train_leak.py`) on top of the unchanged P2.6 suites. Planted leaks in a scratch copy are caught, with one gap: a target planted into the inputs dict is caught only by the runtime test, not the static ones (Peer log `docs/logs/p3g0_train_planted_leak.log`). | section 8 |

Holdout limits (honest): single axis (curvature), left arcs only, day only, 6 scenes. It is a family shift, not a new world.

## 2. Section B: model

* Audit written down: `docs/P3_LSS_AUDIT.md` (shapes, frames, conventions, masks, BatchNorm, determinism).
* **Ego-warp direction is correct** (MEASURED with a synthetic point: forward 2 m error 0.000 m; yaw ±30° error 0.002 m).
* The P2.6 batch > 1 warp fix is verified, and a mutation test now detects the old bug.
* Default `LSSBEV.forward` is bit-identical to the P2.6 code, with the same 142,219 params (EXACT).
* New opt-in parts:
  * `forward_with_aux`: depth logits/prob (B,T,N,D,Hf,Wf) and `warp_valid`.
  * Depth-bin targets: `p3_heads.depth_targets_to_bins`.
  * Uncertainty: error-prediction BCE (recommended) or a bounded aleatoric loss; off by default.
  * CUDA-deterministic variants: `warp_impl="gather"`, `head_upsample="fixed_conv"`. They equal the defaults on CPU to about 1e-7.
* The model contains shared encoder, depth distribution, Lift-Splat, ego-warped ConvGRU fusion, drivable head and dynamic head. Depth supervision and uncertainty are optional and **off in the pilot**.
* Measured lift coverage: 58.4 % of BEV cells receive any splat contribution.

## 3. Section C: training infrastructure (CPU_SMOKE_PLUMBING_ONLY)

* Trainer: `training/p3_trainer.py` with `p3_losses`, `p3_checkpoint`, `p3_data`, `p3_repro`, `p3_criterion`. It has:
  * deterministic seeded sampling
  * masked losses (observable cells; depth CE ignores invalid pixels; an all-invalid batch gives no NaN)
  * gradient report
  * NaN/Inf stop (exit 7, FAILURE_RECORD)
  * OOM handling (exit 6)
  * budget stops (exit 8; cumulative across resumes)
  * per-scene val evaluation with `p3_eval`
  * early stopping (patience 3 after min_epochs 4, tie-breaker val loss)
  * RUN_MANIFEST with config, dataset, split-manifest, code-tree and environment hashes
* **Deterministic resume: bit-identical on CPU.** A run of 6 steps was compared with 3 steps + save + new trainer + resume to 6. `torch.equal` holds on all 40 model tensors and all 25 AdamW state entries (Peer test, in-process). The Lead also checked that two separate CLI processes give bit-identical loss curves and final weights (40/40 tensors). CLI-level split resume was not run.
* A resume with a changed config, dataset or code refuses unless `--force-resume`, and the forced resume is recorded.
* CPU smoke (`make train-bev-cpu-smoke`, Lead rerun exit 0):
  * 12 optimizer steps; loss 1.949 → 1.693
  * val drivable IoU 0.0 in every epoch, so nothing was learned yet
  * plumbing only
* Pre-registered single-sample criterion P3G0-CPU-LOSS-REDUCTION-v1, registered 13:12:24Z before its run: **PASS** (1.482 → 0.153, ratio 0.104 ≤ 0.5), re-run on the final code (`runs/p3g0/criteria/run_final_code_v2/`, code tree `3238f5bd…`; curve identical to the earlier runs). This is memorization of one sample, not generalization.
* Gradients at step 1 are finite and nonzero for all params. Expected zero-gradient rows: semantic head rows 2-9 (no teacher) and the uncertainty row when its weight is 0. These rows still change slightly through AdamW decoupled weight decay (reviewer F12).
* GPU gating:
  * `--cpu-smoke` works only on CPU (it refuses a visible CUDA).
  * The GPU path needs the flag + env token + `.local/gpu_approval.json` + the config sha256. Template tokens are rejected (fixed after the GPU peer's finding S1).
  * Without approval it exits 3 (Lead-verified).

## 4. Section D: evaluation protocol

`docs/P3_TRAINING_PROTOCOL.md` + `training/p3_eval.py` (38 tests).

* **Metrics:** depth AbsRel/RMSE, drivable and dynamic IoU, and dynamic detection precision/recall. Detection uses connected components with one-to-one matching at 4 m, overall and ≤ 16 m.
* **Breakdowns:** by scene, by distance bin (0-10/10-20/20-30/30-50 m) and by object size (the large bin is empty by construction).
* **Pairing:** paired cluster bootstrap with 2000 resamples, seed 2026.
* **Tracking:** MOTA is **NOT_APPLICABLE** because the model emits no track ids. `track_metrics` exists for a future named tracker.
* **Primary endpoint:** per-frame mean observed-cell drivable IoU on frames t ≥ T-1. Pooled IoU is reported as secondary.
* **Data use:**
  * Selection and early stopping use p3_val only.
  * The holdout is evaluated once, with a ledger.
  * p26_test cannot be used.
* The text states explicitly:
  * The P2.6 2-frame overfit is memorization, not generalization (protocol section 12).
  * CPU smoke results are plumbing only.
* **No BEATS/WORSE verdict is possible yet.** The camera-geometry reference has not been run on P3 frames with the same cells. The pilot's eval cells use the observable (ground_fov) fallback.
* **Depth endpoint:** exploratory. The learned depth lives on the feature grid; the reference lives on image pixels.

## 5. Section E: GPU planning (no launch)

Source: `docs/P3_GPU_APPROVAL.md`, `runs/p3g0/resource/`. MEASURED on CPU with 4 threads, load 2.6-4.3. Everything on the GPU is an ESTIMATE.

* **Parameters:** 142,219 (EXACT).
* **VRAM** (ESTIMATE from MEASURED saved-for-backward tensors + 0.6 GB context ASSUMPTION):

  | batch | low | central | high | note |
  |---|---|---|---|---|
  | 1 | 0.65 GB | 1.02 GB | 1.42 GB | |
  | 2 | 0.99 GB | 1.43 GB | 1.94 GB | model-level only; the loader supports batch 1 |
  | 4 | 1.69 GB | 2.26 GB | 2.98 GB | model-level only; the loader supports batch 1 |

  The pilot uses batch 1 with accumulation 4.
* **Mixed precision:**
  * CPU bf16 autocast was finite. Max output relative difference 2-4 %, decision agreement ≥ 99.94 %.
  * fp16 on CUDA is **UNTESTABLE here** (PARTIAL).
  * The pilot is fp32.
* **Storage:**
  * Train 203.2 MB and val 101.4 MB (`du -sb`, `docs/logs/p3g0_gpu_du.log`; 195.2 / 97.4 MB by file bytes, `runs/p3g0/resource/storage.json`); about 16 MB per scene.
  * Holdout about 98 MB (ESTIMATE).
  * One checkpoint is 1.76 MB.
* **Throughput:**
  * CPU, MEASURED: train step 0.53 s (batch 1, 144×256, T = 4); data 0.094 s per sample; eval 0.20 s per val frame.
  * GPU, ESTIMATE (assumed 0.5-2.0 TFLOP/s + 20-80 ms overhead): pilot 2.5-14.3 min.
* **Budget:**
  * Cap: `max_gpu_hours` 0.5 is proposed, with a wall cap of 60 min (cumulative).
  * Cost ASSUMPTIONS: about $0.002-0.012 of electricity on the local RTX 3050, or $0.10-0.75 on a remote GPU at an assumed $0.2-1.5/GPU-h. These are not quotes. **Remote is preferred** (user requirement).
* **Pins:**
  * Python 3.10.12, torch 2.14.1 (the CUDA build tag is **TO_VERIFY**), numpy 2.2.6, opencv-headless 5.1.0.95 and others (`runs/p3g0/gpu_bundle/requirements-gpu.lock.txt`, deliberately not installable yet).
  * Host driver 595.99.02 (read-only `nvidia-smi` query). No local CUDA toolkit.
  * CUDA runtime/driver compatibility is UNVERIFIED.
* **Bundle:** `runs/p3g0/gpu_bundle/`, with `BUNDLE_MANIFEST.sha256` sha `b97d8753…`; Lead `sha256sum -c` exit 0.
  * Scripts: `preflight.sh`, `launch.sh` (single command), `monitor_gpu.{py,sh}` (nvidia-smi CSV; SIGTERM if > 3,584 MiB or on a foreign process).
  * Docs: `OOM_RECOVERY.md`, `ROLLBACK.md`, `REMOTE_RUNBOOK.md`.
  * Approval file: `APPROVAL_TEMPLATE.json`, bound to the pilot config sha256 `8f6e263e…`. The gate rejects the template as-is.
  * Lead dry run: `launch.sh --dry-run` exits 3 (gate refused); the no-GPU preflight checks pass; no run directory is created.
* **Launch (after approval only):** `export ORV_GPU_APPROVAL_TOKEN=…; runs/p3g0/gpu_bundle/launch.sh`.
* **Rollback:** delete `.local/gpu_approval.json`, unset the token, and remove `runs/p3_pilot_*` (outputs go only there). Discard the separate GPU venv; `.venv` is never touched.

## 6. Section F: reliability (SLP and dashboard)

* **Five SLP rollback-test failures:**
  * Diagnosed separately in `docs/P3G0_SLP_RELIABILITY.md`.
  * All five were stale expectations in the TEST, not a broken rollback: an intentional 2026-10-19 policy change, and later legitimate edits to peer.md and skills.
  * The fix stays inside `~/.claude/slp/harness/tests/test_rollback.py`. The original is backed up in `~/.claude/slp/harness/state/p3g0_backup/`.
  * The test is now differential and adds no-collateral checks.
  * Before: 20 PASS / 5 FAIL. After: **ALL PASS + 5 WARN** (Lead re-run, `docs/logs/p3g0_lead_slp_rollback.log`).
  * A mutation run caught 6 of 6 injected rollback bugs (Peer).
* **Hook proposal:**
  * Refined and **NOT APPLIED**. The exact unified diff against the current settings is at `~/.claude/slp/harness/state/p3g0_proposal/settings.diff` (sha `fea8a248…`; Lead-checked).
  * Install and rollback were rehearsed in scratch only.
  * Hook prototype tests: 52 passed (Peer).
* **Dashboard (Peer):** 62 unit tests OK; browser suite 49/49. Loopback-only (127.0.0.1:8780); a foreign Host gets 403; non-GET methods get 405; the server opens files read-only (strace). The Lead stopped the dashboard server the Peer had left running.
* **Settings unchanged** (Lead-checked at the end, section 8). `~/.claude/settings.json` `f53b8a63…`, project `.claude/settings.local.json` `34abf7b2…`, global `settings.local.json` absent.

## 7. Decisions and approvals needed from the user

1. **GPU approval** (none is given; none is assumed):
   * Write `.local/gpu_approval.json` from the template, bound to config sha `8f6e263e…`, with `max_gpu_hours` (0.5 proposed).
   * Approve a CUDA torch wheel install into a separate venv on the target host (index, tag and size TO_VERIFY).
   * Choose the host. Remote is preferred.
2. Recommended first: a separate approval for a **GPU smoke** (`--max-steps 4`, same config, own out dir). The CUDA trainer path has never run on a GPU.
3. Approve or adjust the pre-registered pilot values: lr 3e-4, 10 epochs, pos_weight 4.0, fp32, early-stop rule. Any change alters the config hash.
4. A work package to run the camera-geometry reference on P3 val frames (inference only), with the same cells. It is required before any BEATS claim. It does not block the pilot.
5. **SLP findings (not fixed; outside the allowed scope):**
   * `~/.claude/slp/ROLLBACK.md` "Full rollback" step 1 would overwrite the live `~/.claude/CLAUDE.md` with an 8-byte backup ("@RTK.md"). That would delete the SLP-off policy. **Do not follow that step as written.**
   * `slp_rollback.py` restores `agents/lead.md` and `slp/PROTOCOL.md` from the 2026-10-12 backup, which overwrites later edits.
   * HARNESS.md says test_harness.py has 24 tests; it has 32.
   * `test_harness.py` writes to the real `hook-errors.log`.
   * During the dashboard browser run, the default Chrome profile was written. Cause unknown; check whether your own Chrome was open.
6. Hook proposal: install or not (unchanged request from P2.6; the diff is now exact).
7. Optional: wire `oracle_loader` to load `targets/part/` (about 6 lines; not needed by the trainer).

## 8. Lead verification on the integrated tree (commands; `CUDA_VISIBLE_DEVICES=''`)

| command | result |
|---|---|
| `make smoke` (final, after review fixes) | exit 0. imports OK, **859 passed, 0 failed, 0 skipped**, 2 warnings (FastAPI/httpx deprecation; a torch.load pickle-protocol UserWarning in a checkpoint test); check_dataset PASS (`docs/logs/p3g0_lead_final_smoke2.log`). Before the review fixes: 846 passed (`docs/logs/p3g0_lead_final_smoke.log`) |
| `make train-bev-cpu-smoke` | exit 0; RUN_MANIFEST COMPLETED, CPU_SMOKE_PLUMBING_ONLY, data bytes verified 2229/2229 against DATA_LOCK (final run in `runs/p3g0/cpu_smoke/`, log `docs/logs/p3g0_lead_verify_final.log`) |
| cross-process determinism (two smoke runs) | loss curves identical; last.pt 40/40 tensors bit-identical (`docs/logs/p3g0_lead_verify.log`) |
| split, schema, resume, security, input-invariance, leak, gate tests (9 files, final) | 184 passed, 0 failed |
| `sha256sum -c runs/p3g0/scenes/DATA_LOCK.sha256` | exit 0 (13,378 files) |
| manifest sidecar | `d2d1c3a2…` matches; created before the first scene file |
| holdout dir | absent |
| `train_bev --config configs/p3_pilot.yaml --i-have-gpu-approval --device cuda --out …` | exit 3, no dir created |
| `make train-bev` | exit 2 (module exit 3) |
| `train_bev --config configs/p3_pilot.yaml --dry-run` | exit 0 |
| `runs/p3g0/gpu_bundle/launch.sh --dry-run` | exit 3 (gate refused), no `runs/p3_pilot_*` created |
| `sha256sum -c runs/p3g0/gpu_bundle/BUNDLE_MANIFEST.sha256` (repo root) | exit 0 (manifest sha256 `b97d8753…`, code-tree pin `3238f5bd…`) |
| `TMPDIR=<scratch> python3 -I ~/.claude/slp/harness/tests/test_rollback.py` | exit 0, ALL PASS, 5 WARN |
| preserved-artifact check | see section 1 A4 and the independent review |
| settings sha256 | unchanged (start and end) |

## 9. Plan changes (Lead)

1. Data and model Peers were cut off by an API rate limit. The Lead stopped, checked the disk state, and resumed both with their context. Nothing was redone.
2. Early stopping was amended **before any run**: min_epochs 4 plus a val-loss tie-breaker. Trigger: the training Peer showed that an untrained model scores IoU 0, which would stop the run at epoch 3.
3. The GPU Peer found three trainer defects (S1, S2, S3). All three were accepted and fixed by the training Peer, with tests.
4. Eval decisions D1-D5 were made by the Lead. They are recorded in `docs/DECISIONS.md`.
5. The data Peer's request to edit `oracle_loader.py` was deferred. It is not in scope and not needed for training. The Peer's attempted edit was blocked by the classifier and nothing changed.

## 9a. Independent review (P3G0-REVIEW Peer) and how each finding was handled

The reviewer found no gate bypass. Every CLI combination refuses without approval, and the holdout and p26_test are refused for every purpose.

Four MAJOR findings, all **accepted and fixed** by the training Peer, with tests. The Lead re-ran them in the final focused set.

* **F1:** `--resume` deserialised a pickle with `weights_only=False` before any check. A crafted checkpoint ran code.
  * Fix: the sidecar sha256 is now required and checked before loading, and loading uses `weights_only=True`.
  * Tests: `tests/test_p3_train_security.py`.
* **F2:** the dataset hash trusted the lock without reading the bytes. The trainer now verifies the actual bytes against DATA_LOCK and refuses on a mismatch (exit 3).
* **F3:** input-path reads through `os.open`/BytesIO were not caught. Fix: an input-invariance test that rewrites the targets in a scratch scene.
* **F4:** a GT-derived loss/eval mask was not caught. Fix: the mask must be invariant to target content and equal a calibration-only recomputation.

Minor findings, fixed:

* **F5, F6, F7, F9, F12 (Lead, this report):** relative-error units; sourced disk sizes; holdout generation not yet implemented; reconciliation config caveat; AdamW decay on zero-gradient rows.
* **F8, F10, F15 (GPU Peer):** the template note now says the cap is cumulative; field names are in minutes; the epoch-end-checkpoint loss window is documented.
* **F11, F13 (training Peer):** masked NaN-safe losses; `--cpu-smoke` requires `CUDA_VISIBLE_DEVICES=''` exactly.

Notes:

* **F14:** bit-identical resume is shown on CPU only (stated in section 10).
* **F16:** the p26_test ledger has 1 line (Lead-checked).
* **F17:** the log is annotated.

## 10. Not verified

* Anything on a GPU: VRAM, speed, deterministic CUDA behaviour, fp16, OOM handling, the monitor, the cumulative budget on real hardware.
* The CUDA wheel, its index and size, and driver compatibility. No download was made.
* Any learned-model accuracy. There is no reference run on P3 frames.
* Holdout feasibility by rendering. This was deliberately not done.
* Wheel/road audit and reconciliation numbers were not re-computed by the Lead (Peer evidence; scripts and logs are in the repo).
* The cause of the Chrome default-profile writes.
* Real data, CARLA, night, and pose noise. These are unchanged from P2.6.
