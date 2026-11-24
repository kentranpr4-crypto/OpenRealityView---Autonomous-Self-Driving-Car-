# P26-C: training dataset, supervision-label audit, leak tests and loader design

Date: 2026-11-23. Owner: P26-C (Peer). Status: READY_FOR_REVIEW. Labels: SYNTHETIC_FIXTURE and SYNTHETIC_BENCH
(procedural generator). No real-world data exists in this project. Nothing here is a learned result.
Gate: unchanged. `make train-bev` still refuses (see section 9). No GPU, CUDA, download or install was used.

Companion files: `docs/P3_GPU_APPROVAL.md` (approval request, AWAITING_APPROVAL), `runs/p26/ml/audit_labels.json`
(per-scene audit), `runs/p26/ml/overfit_loss*.json|csv`, `runs/p26/ml/cpu_measure.json`, logs `docs/logs/p26_c_*.log`.

---

## 0. Summary

* **A training data loader did not exist.** It now exists: `src/openrealityview/training/data.py`. Each sample is three
  separate dictionaries: `inputs` (only the arguments of `LSSBEV.forward`), `targets` (oracle labels), `masks`
  (calibration-derived loss weights). Key sets are validated at construction.
* **Leak tests:** `tests/test_p26_ml_leak.py`, 31 tests, all pass. A planted leak in a scratch copy is caught
  (10 failing tests; section 7).
* **Model change (minimal, reported):** `models/lss_bev.py` `forward` now accepts per-sample ego warp grids
  `(B, T-1, R, C, 2)`. The old call with grids shared by the batch still works. The old code silently applied sample 0's
  ego motion to every sample in a batch of 2 or more. The config uses batch 1, so the bug was latent.
* **Correction to my own earlier claim.** I first reported that 73 % of BEV cells were unobservable. That came from
  the LSS lift's discrete sampling (aliasing), not from geometry. An independent ground-plane field-of-view projection
  covers **97.9 %** of cells. The loader default is now that projection (section 3.4; log `docs/logs/p26_c_lift_alias_check.log`).
* **Label issues found in the legacy data:** vehicle boxes float 0.30 m above the road in all 10 scenes (1,200 of 1,200
  vehicle boxes; the same defect the concurrent generator fix addresses). The semantic head (K = 8) has no matching
  teacher (the BEV teacher has 3 classes). The uncertainty head has no target. Dynamic cells are 0.7 % of cells, while
  `pos_weight` is 4.0 in the config.
* **Split risk:** tune and eval share all three (town, weather) families, so the eval split is not held out by road
  geometry. The config's `held_out` lists are empty. The fixture is a single scene and cannot be split.
* **CPU overfit (pre-registered):** v1 PASS and v2 PASS, both on the same fixed 2-sample batch. This shows gradient flow
  and fit capacity. It is not generalization evidence (section 8).

---

## 1. Sources and what was read

| Area | Files read |
|---|---|
| Rules | `AGENTS.md`, `docs/RUN_APPROVAL.md`, `docs/P25_REPORT.md` section 5, `docs/DATASET_SCHEMA.md` (sections 2-4, 7) |
| Config and gate | `configs/train_bev.yaml`, `training/gate.py`, `training/train_bev.py`, `training/train_renderer.py`, `training/budget.py` |
| Models | `models/lss_bev.py`, `models/novel_view_unet.py`, `training/shape_check.py` |
| Data contract | `datasets/schema.py`, `datasets/replay.py`, `datasets/oracle_schema.py`, `datasets/oracle_loader.py`, `datasets/synthetic.py` (baseline snapshot, for label semantics only) |
| Tests | `tests/test_no_oracle_leak.py`, `tests/test_torch_models.py`, `tests/test_training_gate.py` |

Hashes of protected files were recorded before any edit (`runs/p26/ml/PRE_EDIT_HASHES_p26_c.sha256`). After the work, the gate
and config files still match: `training/gate.py`, `train_bev.py`, `train_renderer.py`, `configs/train_bev.yaml`,
`tests/test_no_oracle_leak.py`, `tests/test_training_gate.py`, `tests/test_torch_models.py`, `models/novel_view_unet.py`
(unchanged). Only `models/lss_bev.py` changed (section 5.3).

---

## 2. Dataset inventory

Ten scenes, 20 frames each, 6 rig cameras (640x360 RGB), 240 x 160 BEV at 0.25 m (ego frame). All scenes contain
`targets/`. The P25 scenes are procedural benchmark scenes (`runs/p25/scenes`).

| scene | split (metadata) | seed | town | weather | labelled frames | median ego speed (m/s) |
|---|---|---|---|---|---|---|
| examples/fixture/scene_0000 | val | 1234 | synthetic_arc_r300 | clear | 20 | 10.35 |
| tune p25_tune_101 | tune | 101 | synthetic_arc_r300 | clear | 20 | 10.35 |
| tune p25_tune_102 | tune | 102 | synthetic_straight | clear | 20 | 8.35 |
| tune p25_tune_103 | tune | 103 | synthetic_arc_r150 | clear | 20 | 12.35 |
| eval p25_eval_201 | eval | 201 | synthetic_arc_r300 | clear | 20 | 10.35 |
| eval p25_eval_202 | eval | 202 | synthetic_arc_r600 | clear | 20 | 10.35 |
| eval p25_eval_203 | eval | 203 | synthetic_straight | clear | 20 | 12.35 |
| eval p25_eval_204 | eval | 204 | synthetic_arc_r150 | clear | 20 | 8.35 |
| eval p25_eval_205 | eval | 205 | synthetic_arc_r300 | **rain** | 20 | 11.35 |
| eval p25_eval_206 | eval | 206 | synthetic_straight | clear | 20 | 9.35 |

Total: 200 labelled frames. Usable training samples with a full T = 4 history: 17 per scene (frames 3-19), so 170 in total.
Frame interval 0.1 s, ego step about 0.8-1.3 m per frame.

---

## 3. Training dataset: inputs, targets, masks, label semantics

### 3.1 Inputs (inference path only)

Read through `datasets.replay.ReplayInferenceLoader` (`history(index, T)`), which refuses any `targets/` path.

| key | shape (per sample) | dtype | source |
|---|---|---|---|
| `images` | (T=4, N=6, 3, 144, 256) | float32 in [0, 1] | `frame.images`, RGB JPEG, INTER_AREA resize to 256 x 144 (exact 0.4 scale) |
| `scatter_index` | (6, 48, 18, 32) | int64 | `lift_scatter_index` from the scene calibration (`InferenceFrame.rig`), cached per scene |
| `warp_grids` | (3, 120, 80, 2) | float32 | `ego_warp_grid(relative_ego_transform(T_world_ego_t, T_world_ego_{t-1}))` |

Ego state enters only through `warp_grids`. Velocity and yaw rate are not used. The rig is taken from the scene's
`calibration.json`, not from the YAML. The loader does not compare it with `configs/cameras_6.yaml`; `training/shape_check.py` does that check.

### 3.2 Targets (oracle; loss and offline metrics only)

Read through `datasets.oracle_loader.OracleTargetLoader.load` inside `BevSceneSource._targets` only.

| key | shape | dtype | semantics |
|---|---|---|---|
| `drivable` | (240, 160) | float32 {0,1} | occupancy channel 1: drivable asphalt, abs(d) <= 9 m from the road centreline |
| `dynamic` | (240, 160) | float32 {0,1} | occupancy channel 0 == 2 (footprint of moving vehicles, dynamic) |
| `occupancy_class` | (240, 160) | int64 {0,1,2} | occupancy channel 0: 0 free, 1 static obstacle, 2 dynamic obstacle; footprint only, flat |

Label frame: the current ego frame, at the same timestamp as the last input frame. The extent is checked against
`configs/bev.yaml` (`occupancy.npz` `extent`). Ego vehicle prims are not in the occupancy base set
(`synthetic.py`, `_occupancy(st["base"], ...)`). Verified: 0 dynamic cells inside the ego box in all 10 scenes.

The teacher is a 2-D footprint, not a height-aware grid. There is no visibility channel and no uncertainty target.

### 3.3 Class balance (all 200 frames; `runs/p26/ml/audit_labels.json`)

| quantity | value (median of scenes) | range over scenes |
|---|---|---|
| free cells | 0.729 | 0.716 - 0.757 |
| static obstacle cells | 0.264 | 0.236 - 0.276 |
| **dynamic cells** | **0.0072** | 0.0061 - 0.0077 |
| drivable cells | 0.451 | 0.450 - 0.453 |

Consequences: the dynamic head is strongly imbalanced (positives about 0.7 %). The config's `pos_weight: 4.0` corresponds to
a prior of 20 % for the positive class. The ratio that matches the prior would be about (1 - p) / p = 140. The baseline loss
keeps the config's 4.0 (the config is not changed). The dynamic term needs a decision in the pilot (see the approval doc).

### 3.4 Observable mask: correction

The loss mask must say which BEV cells a camera could actually see. I first used the set of cells that the discrete LSS
lift reaches. That gave 26.9 % observable cells and I reported 73 % unobservable. This was wrong. Measured per camera
(front camera, `docs/logs/p26_c_lift_alias_check.log`): the lift touches 1,810 cells, while the ground FOV contains 9,488.
The feature grid is 18 x 32 (stride 8) with 48 depth bins 1.2 m apart. At 20 m range, adjacent feature columns are about
0.42 m apart on the ground, which is coarser than the 0.25 m cells. The lift is therefore sparse, not limited by the
geometry.

Independent check (`docs/logs/p26_c_fov_crosscheck.log`): project each cell centre at ego z = 0 into each camera, keep
cells with depth in [1, 60] m inside the image.

| mask | observable fraction | status |
|---|---|---|
| `ground_fov` (new loader default) | **0.979** | calibration only; flat ground; no occlusion |
| `lift_reachable` (diagnostic) | 0.269 | aliased; discrete lift sampling, not visibility |

Under `ground_fov`, the cells outside all images are about 2.1 % (about 830 cells), and about 98 % of those are drivable road.
Cells covered by the FOV but not by the lift: 71 % of the grid. The loss mask therefore removes very little. This is a real
design issue for the model, not for the mask: the lift samples only a small fraction of in-view cells, so the BEV features
at 0.25 m are sparse and must be filled by the encoder. That is challenge C2 in section 10.

### 3.5 Depth targets (in the teacher, not in the loader)

From the audit (all 10 scenes, all 6 cameras, 20 frames):

* NaN (sky or no surface, or beyond 120 m): **4.6 - 6.8 %** of pixels.
* Finite depth above the 60 m upper edge of the lift's depth bins: **0.8 - 2.5 %** of finite pixels.
* Maximum finite depth: 120.0 m (clipped at `max_depth_m`).
* Stored as float16 (quantisation 0.016 m at 16-32 m, 0.06 m at 64-120 m, per DATASET_SCHEMA).

The config weight of `teacher_depth_bce` is 0. The loader does not return depth. If depth supervision is enabled later,
the labels must be clipped to the bin range and vehicle depth must be excluded (section 4).

---

## 4. Legacy label issues (the fixture and the P25 scenes)

1. **Floating vehicles (verified, all scenes).** Vehicle box centre z = 1.1 m with extent 1.6 m, so the box bottom sits at
   **0.30 m** above the ground in all 1,200 vehicle boxes across the 10 scenes (`CAR_CENTRE_Z_M = 1.1`, "clearance 0.3 m",
   `runs/baseline_p2/code/src/openrealityview/datasets/synthetic.py:131`). Effect on this loader: none on the BEV footprint
   (2-D, z ignored), because the footprint is the same. Effect on any depth or RGB label: vehicle pixels are biased (P25
   measured a median signed relative depth error of about +0.42). **Do not supervise depth on vehicle pixels from these
   scenes.** The concurrent generator fix changes this data: the fixture and P25 scenes must be regenerated and their
   hashes re-pinned before any training result is cited.
2. **Semantic head mismatch.** `configs/train_bev.yaml` sets `semantic_occupancy_classes: 8` with CE ignore index 255. The
   teacher BEV has 3 classes (free, static, dynamic). The 8-class semantic labels (DATASET_SCHEMA) exist only per camera
   pixel, not in BEV. The semantic and uncertainty heads therefore receive no supervision in the baseline loss (verified:
   the head-row gradients for rows 2 onward are exactly zero; `tests/test_p26_ml_smoke.py::test_heads_row_gradients_match_supervision`).
3. **No visibility or unknown label.** The teacher gives every cell a label, including the 2 % outside all images. The
   metric in the config (`coverage_mask: visible_or_observed`) cannot be computed from the teacher alone. The P25 pipeline's
   own visibility is needed for the evaluation mask (`docs/P3_GPU_APPROVAL.md` section 5.2).
4. **Ego body.** The ego vehicle appears in actors but not in the BEV occupancy. Rig cameras exclude the ego body, so this is
   consistent.
5. **Single fixture scene.** `examples/fixture` is one scene (metadata split `val`). It cannot be split and is useful only
   for smoke and overfit checks.

---

## 5. Split and leakage risks

1. **Frame-level splits leak.** Consecutive frames are 0.1 s apart, with 0.8-1.3 m ego steps, and share 3 of 4 history
   frames. The config already sets `splits.unit: scene`. Keep it.
2. **Same road families in train and test.** Tune and eval share all three (town, weather) families: `synthetic_arc_r150`,
   `synthetic_arc_r300` and `synthetic_straight`, all clear. Eval adds `arc_r600` and one rain scene (205). A split by seed
   does not remove family overlap. A "generalization" claim across towns is not supported by these scenes.
3. **Empty held-out lists.** `configs/train_bev.yaml` `splits.held_out` (towns, weather, time of day, traffic density) is
   empty. Per RUN_APPROVAL 4.7, no generalization claim is allowed until it is filled.
4. **Seeds.** Ten distinct seeds (101-103, 201-206, 1234); no duplicates; scene ids unique (`split_checks` in the audit).
5. **P25 tuning.** The P25 tune scenes were used to tune the geometry pipeline thresholds. A learned model trained on them
   is not contaminated by those thresholds, but the scenes are not fresh data for any claim.

---

## 6. Loader design (`src/openrealityview/training/data.py`)

```
ReplayInferenceLoader (RGB, rig, ego) ---> BevSceneSource.sample_inputs ---> inputs  {images, scatter_index, warp_grids}
                                           BevSceneSource._scatter_index --^   (INPUT_KEYS; the only dict the model sees)
                                           BevSceneSource._observable -------> masks   {observable}          (loss only)
OracleTargetLoader (occupancy) ---------> BevSceneSource._targets ----------> targets {drivable, dynamic, occupancy_class} (loss only)
```

* `TrainSample.__post_init__` raises `ValueError` if any dict has keys outside its allow-list.
* The oracle reader is created lazily inside `_targets`. Input-path methods name no oracle object (checked by AST).
* `collate` stacks samples along a batch axis and requires that a batch comes from one scene (one rig, one scatter index).
* `tiny_config` changes only `image_hw` (72 x 128) and `temporal_frames` (2). The BEV grid and architecture are unchanged.
* Observable mask: `ground_fov` (default) or `lift_reachable` (diagnostic; used only by overfit v1).

### 6.1 Model input contract

`models/lss_bev.py` `forward(images, scatter_index, warp_grids)`. `MODEL_INPUT_KEYS` in `baseline.py`, `INPUT_KEYS` in
`data.py` and the forward signature must be equal. Tests check all three.

---

## 7. Leak test evidence

`tests/test_p26_ml_leak.py`: **31 tests, 31 passed** (`docs/logs/p26_c_pytest.log`; full set in section 7.2).

| group | what it checks | result |
|---|---|---|
| S1 (x3 model files) | models import nothing from datasets, perception, rendering, server or training; no oracle module | pass |
| S2 (x training files) | the simulator and oracle ablation are imported nowhere in training; the oracle loader is imported only by `data.py` (label path) and `p26_audit.py` (offline); the step modules do not import the audit | pass |
| S2 | input-path methods name no oracle object (AST scan of `__init__`, `sample_inputs`, `_scatter_index`, `_observable`, `_observable_ground_fov`) | pass |
| S2 | `OracleTargetLoader` is referenced only in `_targets` | pass |
| D1 | loader inputs equal the allow-list; building inputs opens no oracle file (oracle reader and target paths blocked) | pass |
| D2 | `LSSBEV.forward` parameters equal the input allow-list; no target-like parameter in forward, lift or splat | pass |
| D3 | forward pre-hook: model inputs share no memory with any target or mask array | pass |
| D4 | targets and masks are read only by the loss (recorder dicts); changing targets leaves outputs bit-identical and changes the loss; changing inputs changes outputs; extra keys rejected | pass |
| P1-P5 | self-tests: a planted oracle import, planted input-path reference, planted target parameter, planted target read, monkeypatched target in inputs (refused at construction), planted key | all detect |

### 7.1 Planted-violation run (scratch copy; nothing planted in `src`)

A copy of `src`, `tests`, `configs` and the fixture was made in the session scratchpad. Two leaks were planted in the copy:
(a) `models/lss_bev.py`: `from ..datasets.oracle_loader import OracleTargetLoader`;
(b) `training/data.py`: `"drivable": self._targets(...)["drivable"]` added to the returned inputs.
The test file was run against the copy: **10 failed, 21 passed** (`docs/logs/p26_c_planted_leak_run.log`). The failures
include `S1[lss_bev.py]`, `S2 input-path`, `D1` (two), `D3`, `D4` (four) and the recorder self-test.

**Process note (honest record):** the first planting attempt printed `command not found` for a stray token. That made the
shell skip the `models/lss_bev.py` plant. The first run therefore planted only (b), and failed 9 tests. The
second run planted both leaks and is the one recorded. The log file contains a note saying so.

### 7.2 Other tests in the required set

`tests/test_no_oracle_leak.py` (24), `tests/test_torch_models.py` (34), `tests/test_training_gate.py` (27) all pass
unchanged. Full required set: **122 passed, 0 failed, 0 skipped** (`docs/logs/p26_c_pytest.log`).

---

## 8. CPU checks (overfit, smoke, measurements)

**Smoke** (`tests/test_p26_ml_smoke.py`, 6 tests): tiny config (72 x 128, T = 2), batch 1 and 2, one forward, loss,
backward. Loss finite; every parameter has a finite gradient; all parameter tensors have non-zero gradient (empty
zero-gradient set); per-sample warp grids are batch-independent (new behaviour); shared grids still work; loss deterministic.
Runtime bound 60 s per step, measured about 0.3-0.7 s.

**Overfit** (`scripts/p26_overfit_cpu.py`, pre-registered; criteria in `runs/p26/ml/OVERFIT_CRITERION*.json`, registration
logs `docs/logs/p26_c_overfit_register.log` and `..._v2_register.log`). Fixed batch of frames 5 and 12 (tiny config), AdamW
lr 1e-3, 200 steps, seed 0, 4 threads, grad clip 5.0. Pass rule: all finite AND final/initial loss <= 0.30 AND observed
drivable IoU at the final step >= 0.80 AND wall <= 600 s.

| criterion | mask | initial loss | final loss | min loss (step) | final/initial | drivable IoU (final) | prior-only ref | result |
|---|---|---|---|---|---|---|---|---|
| v1 (registered first) | lift_reachable | 1.48059 | 0.03819 | 0.03819 (199) | 0.0258 | 1.0000 | 0.78152 | **PASS** |
| v1 re-run (same code, reproduction) | lift_reachable | 1.48059 | 0.03819 | 0.03819 (199) | 0.0258 | 1.0000 | 0.78152 | **PASS**, max step difference 0.0 |
| v2 (registered after the aliasing finding) | ground_fov | 1.47879 | 0.03933 | 0.03933 (199) | 0.0266 | 0.9991 | 0.81134 | **PASS** |

The prior-only reference is a constant predictor fitted to the same batch (weighted for dynamic). Both runs end far below it,
so the model is not just learning class frequency. This shows the model can fit a 2-sample batch. It shows nothing about
generalization, and a fixed batch of two frames is easy to memorize. Logs: `docs/logs/p26_c_overfit.log`,
`docs/logs/p26_c_overfit_v1_rerun.log`, `docs/logs/p26_c_overfit_v2.log`.

**CPU measurements** (configured 144 x 256, T = 4, 6 cameras, 4 threads, 3 timed iterations after one warm-up, load
about 5-7 on 16 cores; `runs/p26/ml/cpu_measure.json`, `docs/logs/p26_c_cpu_measure.log`):

| batch | params | train step median (s) | eval forward median (s) | saved-for-backward fp32 (MB) | peak RSS growth (MB) |
|---|---|---|---|---|---|
| 1 | 142,219 | 0.683 | 0.168 | 347.3 | 824 |
| 2 | 142,219 | 1.746 | 0.384 | 692.7 | 1,547 |
| 4 | 142,219 | 3.834 | 0.734 | 1,383.6 | 2,794 |

Measured CPU throughput: 26-36 GFLOP/s for training with the analytic FLOP count (24.8 GFLOP per sample).

---

## 9. Gate and reproducibility

* `make train-bev`: the recipe exits 2, the module exits 3 with `AWAITING_GPU_APPROVAL` and three refusal reasons
  (`docs/logs/p26_c_make_train_bev.log`, `docs/logs/p26_c_train_bev_direct.log`). This matches P25.
* `make train-bev-dry-run`: exit 0 (`docs/logs/p26_c_train_bev_dry_run.log`).
* Gate files unchanged (hash table `runs/p26/ml/PRE_EDIT_HASHES_p26_c.sha256`; `sha256sum -c` reports only `models/lss_bev.py`, the intended change).
* CUDA: `torch.cuda.is_available()` is False, and torch is `2.14.1+cpu` (`torch.version.cuda` None). All commands ran with
  `CUDA_VISIBLE_DEVICES=` (empty).

---

## 10. Challenges to the package and design (with evidence)

**C1. The lift-based observable mask was wrong, and so was my report.** Measured aliasing (section 3.4). Fixed in the loader
default. Overfit v1 was run with the old mask; it is kept, labelled, and reproduced exactly. Proposed action: the pilot's loss
and evaluation masks are the ground-FOV mask, and the evaluation mask must match P25 (`docs/P3_GPU_APPROVAL.md` sections 2.3 and 5.2).

**C2. The lift is too sparse for a 0.25 m BEV grid.** Per camera (front), 1,750 of 9,488 in-view cells are hit by the lift (18 %); at 20 m,
adjacent feature columns are about 0.42 m apart. Proposed actions for the design owner, in order of cost: finer depth bins
(e.g. 0.5 m, or 96 bins), or a BEV grid at 0.5 m to match the feature sampling (the 0.5 m state already exists), or
multi-sample splatting. This is a design decision and is not changed here (the config is gated and unchanged).

**C3. Dynamic class imbalance vs `pos_weight` 4.0.** Positives are 0.7 % of cells; the prior-matched weight is about 140. A
dynamic IoU metric will be dominated by the threshold choice. Proposed action: decide the weight and the threshold by
held-out data, not by the fixture.

**C4. The 8-class semantic head has no teacher.** Proposed action: either drop the semantic head from the baseline, or add a
BEV semantic teacher with the same classes as the head. Until then it stays unsupervised.

**C5. Split not held out.** Tune and eval share all three road families; `held_out` is empty (section 5). Proposed action:
do not claim generalization until a held-out family exists (RUN_APPROVAL 4.7). The generator owner should add a family
that is excluded from the pilot's training split.

**C6. Legacy floating vehicles.** 0.30 m in every vehicle box (section 4). Proposed action: regenerate the fixture and the
P25 scenes after the generator fix, re-run `runs/p26/ml/` audit and both overfit criteria, and re-pin hashes.

**C7. `docs/RUN_APPROVAL.md` is stale.** It says torch is not installed (torch 2.14.1+cpu is installed, per P25-E) and uses
the analytic saved-activation count (580 MB per sample at fp32), which the measurement (347 MB) contradicts. Not edited here
(outside my ownership). Proposed action: the owner updates section 2 and section 3.2 with the measured values in
`runs/p26/ml/cpu_measure.json`.

**C8. The gated training loop does not exist.** Even an approved run stops with exit 4 (`gate.py`, `run_gated_cli`). See
the approval document, blocker B1.

---

## 11. Not verified

* No GPU behaviour, no CUDA numbers and no fp16 AMP numbers (no GPU use is allowed). The VRAM figures in the approval
  document are estimates from CPU measurements.
* No check of the teacher labels against a second source (the labels come from the same generator that rendered the RGB).
* No decoding check of the JPEG-to-tensor pipeline against the P25 perception input path beyond the shared replay loader.
* Overfit results are on a fixed 2-frame batch. They say nothing about held-out performance.
* The generator fix in progress was not inspected; the legacy labels above describe the data on disk now.
* The web lookup of the RTX 3050 Laptop datasheet is third-party (see `docs/P3_GPU_APPROVAL.md`, section 5).
