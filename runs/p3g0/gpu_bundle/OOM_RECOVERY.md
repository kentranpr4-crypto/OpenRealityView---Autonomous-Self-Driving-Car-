# OOM and failure recovery for the P3 GPU pilot

Status: PROCEDURE, written by P3-G0. Nothing here has been executed on a GPU. Labels follow docs/P3_GPU_APPROVAL.md.

## 1. What each exit code means (trainer: `openrealityview.training.train_bev`, `p3_trainer.py` header)

| exit | meaning | record written in the run dir | what you do |
|---|---|---|---|
| 0 | completed (max epochs or max steps) or early stop | RUN_MANIFEST.json status COMPLETED | evaluate on the frozen protocol (P3_TRAINING_PROTOCOL section 8-9); no holdout until the final-eval step |
| 2 | usage or config error | none, or stdout only | fix the CLI call; the config hash must still match the approval |
| 3 | refused: gate, token, approval hash, or resume mismatch | stdout (reasons, values not shown) | fix the approval or the resume checkpoint; see docs/P3_GPU_APPROVAL.md section 6 |
| 5 | torch missing, or the GPU path was approved but CUDA is unavailable | stdout | the run was NOT moved to CPU; fix the CUDA install (approval item) |
| **6** | **CUDA out of memory** | `OOM_RECORD.json` (step_in_progress, epoch, cursor, error, last_good_checkpoint) and RUN_MANIFEST.json status FAILED_OOM | this file, sections 2-4 |
| 7 | non-finite loss or gradient | `FAILURE_RECORD.json` (step, term, last good checkpoint) | section 5 |
| 8 | budget stop: `max_wall_minutes` (60), the approval's `max_gpu_hours`, or `max_vram_gb` (3.5, allocated memory) | `STOP_RECORD.json` | section 6 |
| SIGTERM (143) | the GPU monitor stopped the trainer (`MONITOR_STOP.json` in the run dir) | `MONITOR_STOP.json` (not a trainer record) | section 6 |

## 2. Exit 6 (OOM): what it means

* The CUDA allocator could not satisfy an allocation in forward, loss, backward or the optimizer step. The trainer
  catches `torch.cuda.OutOfMemoryError`, writes `OOM_RECORD.json`, and exits 6. It does not retry.
* Expected memory for the pilot is ESTIMATE only (`runs/p3g0/resource/pilot_derived_estimates.json`, `vram_GB_table`):
  batch 1 about 1.0 GB central (0.65 to 1.4 GB), CUDA context ASSUMPTION 0.3 to 0.9 GB. An OOM at batch 1 therefore
  means one of: (a) the context or cuDNN workspace is much larger than assumed, (b) another process holds VRAM,
  (c) the estimate is wrong. Each one is a finding to report, not a reason to change settings silently.
* First checks: `gpu_monitor.csv` (memory.used and the peak before exit 6), `gpu_monitor_events.log`, the
  `trainer_stdout.log` traceback, `RUN_MANIFEST.json` `environment` block, and `nvidia-smi` for other processes.

## 3. Resume from the last good checkpoint

* The checkpoint is written at epoch ends only (`runtime.checkpoint_every_steps: 0`): `checkpoints/last.pt` (and
  `best.pt` when validation improved). A partial epoch is lost and recomputed.
* If `OOM_RECORD.json` has `last_good_checkpoint: null` (OOM in epoch 1, before any checkpoint), there is nothing to
  resume. Starting over is a NEW decision (section 4), not a retry.
* Resume command (a NEW run directory; the old one is kept as evidence):

  ```bash
  runs/p3g0/gpu_bundle/launch.sh --resume runs/p3_pilot_<OLD_UTC>/checkpoints/last.pt
  ```

  The trainer checks the config sha256, dataset hash and code-tree hash against the checkpoint and refuses (exit 3)
  on any mismatch. Do NOT pass `--force-resume` without a recorded decision: it overrides the checks.
* The trainer restores model, AdamW, scheduler, RNG, best value, bad-epoch counter and history. Two things are NOT
  carried over and must be handled by hand:
  1. **Best checkpoint path.** Restored by the trainer (follow-up S2): the best path is kept in the checkpoint. `best.pt` still lives in the old run directory; keep it as evidence and do not copy it unless you want it in the new run dir.
  2. **Budget.** `elapsed_s` is persisted in each checkpoint, so `max_wall_minutes` (60) and `max_gpu_hours` are cumulative across resumes (follow-up S2). Stop when the total reaches the approved hours; a resume cannot reset the budget.

### 3.1 Checkpoint cadence, VRAM timing, data check and sidecar (follow-up F15)

* Pilot checkpoints are written at **epoch ends only** (`checkpoint_every_steps: 0`). A preemption, an OOM, or a monitor SIGTERM loses **up to one epoch: 51 optimizer steps (204 micro-batches)**.
* The VRAM check (reserved + context overhead against `max_vram_gb`) runs **after each optimizer step**. Memory peaks inside a forward or backward pass are not checked there; an allocation failure in them is OOM (exit 6).
* The trainer verifies every data byte it reads against `DATA_LOCK.sha256` at start (measured: `sha256sum -c` of the same lock takes about 8.7 s for 320 MB on this host; the trainer's own time is not measured).
* Resume requires the checkpoint **sidecar** `<checkpoint>.sha256.json`. A missing sidecar or a digest mismatch exits 3 and cannot be overridden. The bytes are loaded with `weights_only=True`.

## 4. No automatic retry with changed settings

* An OOM at batch B and precision P will repeat with the same B and P. A retry with **any** change is a NEW
  configuration, not a continuation: batch (must stay 1 for the loader), precision or AMP, image size, temporal frames,
  learning rate, epochs, loss weights, `pos_weight`, `warmup_steps`, the VRAM cap, or any other key of
  `configs/p3_pilot.yaml`.
* Any such change gives a NEW config sha256. The approval hash then no longer matches, so the gate refuses. A new
  approval (and a new preflight, a new run directory and a new BUNDLE_MANIFEST) is required. The user decides.
* This rule also applies to exit 7 and exit 8. Nobody lowers the learning rate or raises a cap to get past a stop
  without a new approval.

## 5. Exit 7 (non-finite)

* `FAILURE_RECORD.json` gives the step, the loss term or `grad_norm`, and the last good checkpoint. The non-finite step
  was not applied to the weights (the trainer checks before `optimizer.step`).
* Inspect the first non-finite term in `train_log.jsonl` and `grad_report_step1.json`. Do not resume with changed
  settings (section 4). Do not resume at all until the cause is known; resuming a non-finite state repeats it.

## 6. Exit 8 and SIGTERM from the monitor

* Exit 8 with reason `max_vram_gb`: allocated VRAM (`torch.cuda.max_memory_allocated`) exceeded 3.5 GB at a step end.
  Note the cap counts allocated tensors, not the context, so physical use is higher. See the finding in
  `P3_GPU_APPROVAL.md` section 5.
* Exit 8 with reason `wall_or_gpu_hours`: the process exceeded 60 min wall or `max_gpu_hours` (0.5 proposed). Resume is
  possible only by a new decision on the total budget (section 3, item 2).
* `MONITOR_STOP.json` (SIGTERM): the monitor saw memory above `--mem-cap-mib` (3584 MiB, nvidia-smi `memory.used`,
  which includes the context), a compute process that is not the trainer, or an unreadable nvidia-smi. Check the
  events log first: a false positive (for example a PID namespace difference) is a monitor finding, not a trainer
  finding. Resume from `last.pt` as in section 3.
