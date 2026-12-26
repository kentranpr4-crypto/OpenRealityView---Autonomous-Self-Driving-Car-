# P3 pilot versus full configuration (P3-G2)

Status: PROPOSED for the user's approval. Nothing here has run on a GPU. Labels: MEASURED, EXACT (computed from the files),
ESTIMATE, UNVERIFIED (not measurable locally).

## 1. Hashes (EXACT, `sha256sum`)

| file | sha256 | status |
|---|---|---|
| `configs/p3_pilot.yaml` (unchanged, reviewed P3-G0 pilot) | `8f6e263e3954f34638826ff0b684571da773b3065723ba5fa9f81524da4e47ad` | pinned, unchanged by this package |
| `configs/p3_full.yaml` (new, P3-G2 full run) | `f7d1563236c14f8fcd6b7efa0394f9b9da44bea658d5b68f7bc8de95224cb211` | **new hash: a NEW approval is required** (`approval/gpu_approval.json` `config_sha256` must equal this value) |

The approval gate compares the approval's `config_sha256` with the sha256 of the config file actually used. A pilot
approval (`8f6e263e...`) does NOT approve the full run, and a full-run approval does not approve the pilot. Any later edit of
`config/p3_full.yaml` changes the hash and requires a new approval again.

The release copy `config/p3_full.yaml` must be byte-identical to `configs/p3_full.yaml` (the same sha256 above).

## 2. What is the same as the reviewed pilot (EXACT: no key differs)

Model (`lss_bev_small`, LSS multi-camera with temporal ConvGRU BEV, 142,219 parameters), grid, `data` (6 cameras, 144 x 256,
T = 4), `optimizer` (AdamW, lr 3e-4, weight decay 1e-4, grad clip 5.0), `schedule` (10 epochs, warm-up 20, cosine to 5 %,
selection metric `drv_iou_frame_mean`), `early_stopping` (patience 3, min_epochs 4, min_delta 0.0, tie-breaker val_loss),
`batch` (size 1, grad accumulation 4, fp32, amp false), `losses` (drivable BCE 1.0, dynamic BCE weight 1.0 with pos_weight 4.0,
depth CE 0, uncertainty 0, warp mask false, observable_mode ground_fov), `runtime` (4 threads, deterministic, seed 0),
`p3.train_split` / `p3.val_split` / `max_*` (all scenes and frames), `budget.max_wall_minutes` (60), `budget.max_vram_gb` (3.5).

## 3. The diff, key by key (EXACT; generated from both files)

| key | pilot value | full value | reason |
|---|---|---|---|
| `mode` | `gpu_pilot` | `gpu_full` | the full run has its own mode: the legacy `train_bev` CLI refuses `gpu_full` and only `p3_release_run` runs it. All pilot safety rules (gate, CUDA-visible check, no CPU fallback, holdout refusal, budget stops) apply to `gpu_full` through the same code |
| `label` | `GPU_PILOT` | `GPU_FULL` | every artefact of the full run is labelled as such |
| `run_name` | `p3_lss_bev_pilot_v1` | `p3_lss_bev_full_v1` | run identity in the checkpoint and manifests |
| `p3.manifest` | `runs/p3g0/splits/P3_SPLIT_MANIFEST.json` | `manifests/P3_SPLIT_MANIFEST.json` | release-relative path (the file is shipped byte-identical; `manifest_sha256` unchanged, `d2d1c3a2...23da`) |
| `p3.scenes_root` | (absent: `runs/p3g0/scenes`) | `data` | release layout: scene files live in `data/train`, `data/val` |
| `p3.data_lock` | (absent: `runs/p3g0/scenes/DATA_LOCK.sha256`) | `manifests/DATA_LOCK.sha256` | release copy of the lock (identical bytes; lines are relative to `data/`) |
| `p3.data_lock_record` | (absent: `runs/p3g0/splits/P3_DATA_LOCK_RECORD.json`) | `manifests/P3_DATA_LOCK_RECORD.json` | release copy of the lock record (identical bytes) |
| `p3.dataset_dir_map.runs/p3g0/scenes/train` | (absent) | `data/train` | the manifest stores `runs/p3g0/scenes/train`; the map translates it without editing the manifest |
| `p3.dataset_dir_map.runs/p3g0/scenes/val` | (absent) | `data/val` | as above for validation |
| `budget.max_gpu_hours_cap` | (absent) | `0.5` | the reviewed pilot GPU-hours budget (`docs/P3_GPU_APPROVAL.md` 4.1). Effective cap = min(approval `max_gpu_hours`, this value). Cumulative over smoke, train segments and evaluate |
| `budget_inputs.gpu_name` | `NVIDIA GeForce RTX 3050 Laptop GPU` | `NVIDIA GeForce RTX 4090` | target host. Informational only; the run reads the real device at runtime |
| `budget_inputs.gpu_total_mem_gb` | `4.0` | `24.0` | UNVERIFIED datasheet value for the RTX 4090. Not used for the cap (the cap uses `max_vram_gb` on `torch.cuda` counters) |
| `budget_inputs.efficiency_note` | (pilot text) | `ESTIMATE / UNVERIFIED on RTX 4090: ...` | labels the 4090 inputs as unmeasured |
| `approval.approval_file` | `.local/gpu_approval.json` | `approval/gpu_approval.json` | release-relative approval location (the launcher sets `ORV_GPU_APPROVAL_FILE` to it) |
| `approval.approval_file_env` | (absent) | `ORV_GPU_APPROVAL_FILE` | names the environment variable the gate reads (no token in any file) |

Values deliberately NOT changed (kept at the pilot value, with the reason):

| key | value | reason |
|---|---|---|
| `budget.max_wall_minutes` | 60 | kept. The GPU-hours cap binds first (see the budget analysis in the P3-G2 report); a larger wall cap would not change the stop |
| `budget.max_vram_gb` | 3.5 | kept. It is a reserved-memory cap on a 24 GB card: a conservative stop, not a limit the 4090 needs. Raising it would be a PROPOSED change needing approval |
| `budget_inputs.context_overhead_gb` | 0.6 | ESTIMATE, still unmeasured on any GPU |
| `budget_inputs.effective_tflops_range` | [0.5, 2.0] | ESTIMATE carried from the pilot; NOT a 4090 value (UNVERIFIED) |
| `status` | `AWAITING_GPU_APPROVAL` | unchanged: nothing is approved by this file |

## 4. Not in this package (deliberately)

* No performance profile file (`configs/p3_full_profile_*.yaml`) was added. Any such profile would be a separate file with its
  own hash, would never be selected by default, and would need its own approval.
* No change to the model, the losses, the optimizer or the early-stopping rule: a change there is a new pre-registration.
