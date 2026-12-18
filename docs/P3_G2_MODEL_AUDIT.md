# P3-G2 model and training-target audit, and the camera-geometry reference on p3_val

Work package P3G2-AUDIT (Peer 2 of 4; Lead = integrator). Labels: **PROCEDURAL_SYNTHETIC_OPENREALITYVIEW**
(synthetic generator, not CARLA, nuScenes or Waymo, not real cameras). Every number below is measured on the
local data with `CUDA_VISIBLE_DEVICES=` (CPU). **No learned model was trained or evaluated here. No GPU was used.
The holdout was not opened (p3_holdout and p26_test were never read).**

Splits opened: `p3_train` (purpose `train`, 12 scenes) and `p3_val` (purpose `val`, 6 scenes), always through
`training.p3_data.open_split` (which calls `datasets.p3_splits.assert_split_allowed`).

Reproduce (from the repo root):

```
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 .venv/bin/python scripts/p3g2_target_audit.py --out runs/p3g2/audit
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 .venv/bin/python scripts/p3g2_geometric_reference.py --out runs/p3g2/geometric_reference
.venv/bin/python -m pytest -q tests/release/test_rel_reference.py -p no:cacheprovider
```

Outputs: `runs/p3g2/audit/AUDIT_RESULTS.json` (all audit numbers, with the config sha256 and the script sha256),
`runs/p3g2/geometric_reference/` (REFERENCE_METRICS.json, per_frame.json, masks.npz, README.md; 0.5 MB).

---

## 0. Summary

* **No FOUNDATION_INVALID finding.** The drivable, dynamic and occupancy targets agree with the renderer geometry
  and with the calibration; the ego-warp direction and the lift geometry are correct on real frames; the depth
  convention is z-depth; the RGB channel order is RGB.
* **Train and evaluation use the same target definitions** (same function, same arrays, same 0.5 threshold).
* **ISSUES for the Lead (decisions, not data corruption):**
  1. The trainer's validation metric uses the `observable` mask (ground-FOV), while the protocol's scored cells
     (5.2) are the candidate's `eval_cells`. The two sets differ by 15.7 % of the observable cells. The protocol
     (section 8) asks the selection metric and the final metric to come from the same calls. Decision needed.
  2. Dynamic `pos_weight` is 4.0 (pre-registered). The prior-matched value is 127 (train) and 146 (val).
  3. The drivable label is geometric (|d| <= 9 m), so **vehicle footprints are labelled drivable** (98.4 % of
     observable vehicle cells). Measured effect on the reference: small (pooled IoU 0.8442 -> 0.8470 when vehicle
     cells are excluded, a diagnostic only).
  4. The stride-2 BEV encoder is offset by **+0.125 m** from the 0.5 m state grid (measured with the real kernel).
     It is learnable and not a bug that blocks the pilot.
  5. **No depth head is supervised** in the pilot (depth_ce weight 0). The depth distribution is learned only
     indirectly through the BEV losses.
* **Camera-geometry reference (P3-G0 open item 4) is computed** on the 102 scored p3_val frames:
  drivable frame-mean IoU **0.8511** (pooled 0.8442). Its dynamic-occupancy output is nearly useless
  (dynamic IoU frame-mean 0.0148). Masks and an API for wave 2 are in place (`src/openrealityview/release/reference.py`).

---

## 1. Findings table

Verdicts: OK (verified), ISSUE (a real finding, decision or fix needed), UNKNOWN (not verified here).
File:line refs are to the current tree. "audit" = the measured value in `runs/p3g2/audit/AUDIT_RESULTS.json`.

### 1.1 Inputs (RGB, calibration, ego pose)

| id | item | verdict | evidence |
|---|---|---|---|
| I1 | RGB normalisation | OK | `training/data.py:209-210` (`cv2.resize` INTER_AREA 640x360 -> 256x144, then `/255.0`, float32). No mean/std subtraction (the backbone BatchNorm absorbs the scale; design note). Audit `rgb`: range [0.0039, 0.9529]. |
| I2 | channel order | OK | `datasets/replay.py:181-184` (imdecode gives BGR, then `bgr[..., ::-1]`); writer `datasets/export.py:98-112` (RGB -> BGR before `imencode`). Audit `rgb`: decoded RGB == reversed file BGR (True). Class colours are plausible for RGB: sky mean RGB (114, 153, 219), terrain G largest (74.5), lane R >> B. |
| I3 | JPEG and resize path | OK | Training and inference both use `ReplayInferenceLoader` and `BevSceneSource.sample_inputs`; no PIL in the path (`training/data.py:209`). Synthetic JPEG q=90 is the same codec at train and test. |
| I4 | intrinsics and pixel centres | OK | `calibration.json` (cx=319.5 for width 640 = pixel-centre convention). `lss_bev.py:75-89` `scale_intrinsics` (u' = (u+0.5)s - 0.5); sx = sy = 0.4 for 640x360 -> 256x144. |
| I5 | extrinsic convention `T_ego_camera` | OK | Maps camera optical -> ego (`geometry/projection.py` docstring; `frames.py`). Numerical proof: camera z-axis = ego +x for the front camera (third column of T). |
| I6 | depth convention | OK | Audit `depth`: road pixels (semantic 1, 2; 432,000 samples over 18 scenes, frame 3, six cameras) lie at |ego z| median 0.00021 m (p95 0.00048 m) under the z-depth reading. The ray-length reading gives 0.179 m (p95 0.383 m). Depth is Z-depth along the optical axis, as `geometry/projection.py` states. |
| I7 | ego pose source | OK | `datasets/replay.py` timestamp `ego.T_world_ego`; occupancy is built from the same `T_we` (`datasets/synthetic.py:1325, 1402-1429`). Confirmed by the warp test (I9). |

### 1.2 Lift-Splat and temporal model

| id | item | verdict | evidence |
|---|---|---|---|
| M1 | frustum to ego, scatter index | OK | `models/lss_bev.py:99-133` (`lift_scatter_index`: unproject with K_net, `T_ego_cam`, `metric_to_index`; out-of-grid -> dummy index). Audit `lift`: road feature cells land on drivable BEV cells 0.9970 (n = 90,091; frames 3, 11, 19, all scenes). |
| M2 | feature-cell pixel convention | OK | `lss_bev.py:112-118` (receptive-field centre at network pixel 8c). Consistent with M1: the road test passes with it. |
| M3 | voxel-pool bounds and grid | OK | `geometry/warp.py:109-120` (`metric_to_index` inside mask: x in [-30, 30), y in [-20, 20), 0.25 m; 240 x 160). `lss_bev.py:364-378` (`index_add_` into n_bev + 1, dummy dropped). Lift coverage 58.4 % of cells (`docs/P3_LSS_AUDIT.md` section 2, measured in P3-G0). |
| M4 | bev_stride 2 and state grid | ISSUE (minor) | `lss_bev.py:291` (`bev_enc` 3x3, stride 2, pad 1). Audit `conv` (real kernel): the encoder's receptive centre for fine coordinate f is at state index f/2, while the 0.5 m state-cell centre for f is (f-0.5)/2. Offset **+0.25 state cells = +0.125 m** (mean over 20 impulses; min = max = 0.25). The warp (`warp.py`) and the heads' x2 upsample (`lss_bev.py:416`, metric-consistent) use the cell centres. A constant sub-cell translation of features can be absorbed by learned weights; it is not a label error. Proposed for an ablation only. |
| M5 | ego-warp direction (synthetic) | OK | `docs/P3_LSS_AUDIT.md` section 3 (P3-G0 MEASURED, +-0.002 m). |
| M6 | ego-warp direction (REAL GT) | OK | Audit `warp`: warp GT static obstacles (class 1) of frame t-1 into t with the model grid (`lss_bev.ego_warp_grid`, `grid_sample` nearest) and compare with GT at t. Static agreement, 18 scenes, frames 3..19: **correct 0.9676-0.9970 (mean 0.9816); inverse 0.6274-0.7828; no motion 0.7944-0.8832**. Yaw sign on the 14 scenes with non-zero yaw: **correct 0.9676-0.9868 (mean 0.9788) vs yaw-sign-flipped 0.7732-0.8832 (mean 0.8316)**. Real yaw steps are small (max 0.52 deg per 0.1 s), so the flip test is the discriminating one. Ego speed 8.4-13.3 m/s. |
| M7 | temporal ConvGRU | OK | `lss_bev.py:393-409`: h=0 at t=0; for t >= 1 the state is warped with `warp_grids[t-1]` (`_step_grid`, lines 380-386), then the ConvGRU update. `training/data.py:213-215` builds the grids with `relative_ego_transform(poses[t], poses[t-1])` (direction verified in M6). T = 4 (`configs/p3_pilot.yaml:36`). |
| M8 | BatchNorm in train mode | OK (known property) | `docs/P3_LSS_AUDIT.md` section 6 (bev_enc BN updates T times per step; train-mode batch coupling). Pilot uses batch 1 with accumulation 4. Evaluation uses `model.eval()` (`p3_trainer.py` `_evaluate`). |
| M9 | model output grid | OK | Heads at 120 x 80 are bilinearly upsampled x2 inside `forward` (`lss_bev.py:416`), so the output is 240 x 160 at 0.25 m, the same grid as the targets and as the reference. No resampling. |

### 1.3 Targets

| id | item | verdict | evidence |
|---|---|---|---|
| T1 | source of `targets/occupancy.npz` | OK | Procedural generator `datasets/synthetic.py:1402-1429` (`_occupancy`). Arrays `grid` (2, 240, 160) uint8 and `extent` (x_min, x_max, y_min, y_max, res). Loader `training/data.py:222-241` (extent check at 231-233). |
| T2 | occupancy classes | OK | Channel 0 values {0, 1, 2} only (`synthetic.py:1405`: 0 free, 1 static obstacle, 2 dynamic obstacle, footprint only). There is no semantic BEV target: `TARGET_KEYS = (drivable, dynamic, occupancy_class)` (`training/data.py:59`). |
| T3 | drivable definition | ISSUE (label definition) | Channel 1 = `|d| <= ROAD_HALF_M` (9.0 m, `synthetic.py:132, 1413`): road asphalt by lateral distance, **not** free space. Cells under vehicles are drivable = 1 (see T4). `_targets` line 238. |
| T4 | vehicle body vs road (the P3G0 open question) | ISSUE (quantified; label definition) | Audit `vehicle` (306 frames; train + val): **2.50 % of drivable cells lie under vehicle footprints** (132,717 of 5,306,822). **98.36 % of observable vehicle cells are labelled drivable = 1**. The same arrays feed train and eval, so the definition is consistent (see T14). The P3G0 wheel audit (`docs/P3G0_WHEEL_ROAD_AUDIT.md` section 4) reported the same drivable-under-footprint fact (99 %). |
| T5 | dynamic occupancy target | OK | `data.py:239` (class 2 = footprints of `is_dynamic` actors). Audit `vehicle`: the footprint built from `actors.json` (extent_m / 2, yaw from `T_world_actor`) equals teacher class 2 with **IoU 1.0 (min, median, max over 306 frames)**. Ego excluded (`ego_vehicle` is not in the teacher base; its footprint has **0 observable cells**). |
| T6 | rendered vehicle surface vs teacher box | OK | Audit `vehbox`: 1,870,402 rendered vehicle surface points (instance == actor id, semantic == vehicle, GT depth), in the actor frame: **0.0000 beyond the box by more than 0.125 m and 0.0000 beyond 0.2 m**. Strictly outside: 33 % (surface points lie on the box boundary; the occupancy rule marks a cell occupied when its centre is inside, so a boundary point can fall in a cell whose centre is just outside). This is a half-cell convention, not a labelling error. |
| T7 | lift vs vehicle occupancy (diagnostic) | OK (with convention) | Audit `lift`: vehicle feature cells on occupied BEV cells 0.6017 (n = 4,574, frames 3/11/19); within 1 cell (0.25 m) 0.8231; exact-depth cell 0.6965; body (>= 0.3 m) 0.6071; underbody (< 0.3 m) 0.56. Explained by T6 (boundary convention). |
| T8 | depth targets | OK | `data.py:286-296` (native z-depth, float16, NaN = no measurement); `models/p3_heads.py:53-96` (nearest bin, invalid = -1). Pilot depth loss OFF (`configs/p3_pilot.yaml:103`). |
| T9 | loss mask (observable, ground-FOV) | OK | `training/data.py:181-198` (cell centre at ego z = 0 inside a camera image at depth in (1, 60] m, calibration only). Mean 0.9786 of cells. `p3_losses.py:104-105`: loss averages over this mask. NaN target inside the mask raises (`p3_losses.py:114-115`). |
| T10 | loss mask includes cells the candidate cannot see | ISSUE (design) | `masks.npz`: 15.7 % of observable cells are not in the reference eval_cells (occluded or unknown to the candidate); eval_cells not in observable: 190 cells over 102 frames. The ground-FOV mask ignores occlusion by design (`data.py:181-198`). Not invalid targets (GT is exact), but the loss covers cells the verdict set excludes. |
| T11 | class imbalance | ISSUE (pre-registered choice) | See section 2. Dynamic positives 0.78 % (train), 0.68 % (val) of loss-mask cells. `pos_weight = 4.0` (`configs/p3_pilot.yaml:102`) vs prior-matched 127 / 146. |
| T12 | semantic head (8 channels) | OK (no target) | `models/lss_bev.py:283` (`head_channels = 11`); no target in `TARGET_KEYS`. Rows 2-9 get zero gradient (section 3). Documented as EXPECTED in `training/p3_trainer.py` `expected_zero_grad_rows`. |
| T13 | GT class thresholds, binarisation | OK | Targets are 0/1 float (`data.py:238-240`). `p3_eval.py:81` PROB_THRESHOLD = 0.5 for predictions. `p3_eval._binary` requires exactly 0/1 targets. |
| T14 | train vs eval semantics identical | OK | Training: `training/p3_trainer.py:689` (`src.sample(idx)`); evaluation: `p3_trainer.py:854` (`src.sample(idx)`); both produce `targets` via `data.py:245` -> `_targets` (`data.py:222-241`). `p3_eval.frame_metrics` (`p3_eval.py:491`) consumes the arrays unchanged; actors for detection come from `p3_targets(actors=True)` (`data.py:297-313`), class `vehicle` and `is_dynamic` only (`p3_eval.py:417`). |
| T15 | dynamic target vs detection GT | OK | Teacher class 2 = dynamic vehicles only (T5). Detection GT (`p3_eval._gt_actors`, `p3_eval.py:406-431`) = dynamic `vehicle` with the circumscribed-radius rule. The two agree on which actors count. |
| T16 | drivable prevalence | OK (informational) | 44.0 % of loss-mask cells (section 2). The all-drivable predictor scores frame-mean IoU 0.440 (train) and 0.440 (val): the trivial floor for the drivable endpoint. |
| T17 | frames scored | OK | `data.py:153` (`sample_indices` = frames 3..19: 17 per scene; 102 on p3_val, 204 on p3_train). `p3_eval.py:350-353` refuses frame_index < T-1. |
| T18 | split policy | OK | `open_split` for `train` and `val` only. No holdout directory is read (`runs/p3g0/scenes/holdout` absent). No token read. |

### 1.4 Evaluation protocol consistency

| id | item | verdict | evidence |
|---|---|---|---|
| E1 | trainer validation mask | ISSUE (protocol, decision) | `p3_trainer.py:866` `mk = {"observable": ...}` and `p3_trainer.py:875` label "candidate-pipeline visibility&~unknown NOT computed (protocol 5.2 open)". `configs/p3_pilot.yaml:106` (`observable_mode: ground_fov`). Protocol 5.2 says the scored cells are the candidate's `eval_cells`. Protocol 8 says the selection metric is computed "with the same frame_metrics/aggregate calls as the final evaluation". Those two statements conflict unless the final evaluation also uses observable. See section 7. |
| E2 | reference on P3 frames (P3-G0 open item 4) | OK (computed) | Section 5 and `runs/p3g2/geometric_reference/`. Integration into the trainer and the evaluate stage is still open (section 7). |
| E3 | reference causality | OK | Phase 1 runs the pipeline on all frames in order (`scripts/p3g2_geometric_reference.py`); `perception/*.py` imports only `geometry`, `schema` and `perception` modules (no oracle module; grep of `perception/` imports). |
| E4 | reference grid and cell set | OK | 240 x 160, 0.25 m, same as the model (M9). eval_cells = visibility & ~unknown (`pipeline.py` bev dict; `scripts/benchmark_p25.py:754`). |
| E5 | p3_eval definitions reused | OK | The reference uses `p3_eval.frame_metrics` and `aggregate` (same functions as the trainer). |

### 1.5 Gradients and heads (see section 3)

| id | item | verdict | evidence |
|---|---|---|---|
| H1 | which heads are trained | OK (truth table in section 3) | Audit `heads`: one real CPU backward with the pilot loss weights. |
| H2 | depth head supervision | ISSUE (honesty of the claim) | No depth head exists as a separate module; the depth distribution is the softmax over the 48 neck channels 64..111 (`lss_bev.py:289, 342`). `depth_ce` weight 0 (`configs/p3_pilot.yaml:103`; `p3_losses.py:126`). The depth rows get gradient only through the BEV losses (48/48 nonzero). Reporting must say "depth not supervised". |
| H3 | parameter count and zero-gradient parameters | OK | 142,219 parameters (EXACT, matches P3-G0). No parameter tensor has zero total gradient. Zero rows: semantic rows 2-9 and uncertainty row 10 (weight 0; expected by design). |

---

## 2. Class positive rates in the loss mask (observable, frames 3..19)

Measured by `scripts/p3g2_target_audit.py --section posrate` (`_targets` and `_observable` of
`training/data.py`, the trainer's own code path). Rates are fractions of observable cells.

| split | frames | observable cells | drivable = 1 | dynamic (occ class 2) | occ class 0 (free) | occ class 1 (static) | prior-matched dyn pos_weight (1-p)/p | all-drivable IoU (frame mean) |
|---|---|---|---|---|---|---|---|---|
| p3_train | 204 | 7,660,285 | 0.4398 | 0.00780 | 0.7286 | 0.2636 | 127.2 | 0.4398 |
| p3_val | 102 | 3,833,075 | 0.4401 | 0.00680 | 0.7271 | 0.2661 | 146.0 | 0.4401 |

Occupancy classes 0 + 1 + 2 sum to 1 (teacher has exactly these 3 classes). The 8-class semantic head has no BEV
target (T12), so no semantic-class rate exists. Per-pixel semantic class labels exist only in the image domain
(`targets/semantic`) and are not used by the loss.

Per-scene values are in `runs/p3g2/audit/AUDIT_RESULTS.json` (`posrate.p3_*.per_scene`).

---

## 3. Heads truth table

One CPU backward on one train sample (`p3_train_4101`, frame 3, random init, seed 0), with the pilot loss weights
(drivable 1.0, dynamic 1.0 with pos_weight 4.0, depth 0, uncertainty 0). `heads` section of the audit.

| head (row in the 11-channel 1x1 conv) | target | loss term | weight in pilot | grad row norm (one step) | status |
|---|---|---|---|---|---|
| drivable (row 0) | drivable teacher | `drivable_bce` (masked, observable) | 1.0 | 5.13e-2 | **TRAINED** |
| dynamic occupancy (row 1) | occupancy class 2 | `dynamic_bce` (pos_weight 4.0) | 1.0 | 2.82e-1 | **TRAINED** |
| semantic (rows 2-9, 8 classes) | none | none | 0 | 0.0 (all 8 rows) | **NOT TRAINED** (decays only with AdamW weight decay) |
| uncertainty (row 10) | none in the pilot (error-prediction option A is implemented, off) | `uncertainty_bce` | 0 | 0.0 | **NOT TRAINED** |
| depth distribution (neck channels 64..111, softmax over 48 bins) | none (no depth head) | `depth_ce` (off) | 0 | 48/48 depth rows nonzero; mean 1.36e-3 (context rows: 7.03e-3) | **TRAINED INDIRECTLY, NOT SUPERVISED** |
| ConvGRU, bev_enc, backbone, lift | (through the heads above) | (through the heads above) | - | nonzero for every parameter tensor | trained through drivable and dynamic only |

Loss values on that sample: drivable_bce 0.682, dynamic_bce 0.802 (random init, one sample; not a result).
Output keys of `forward_with_aux`: depth_logits, depth_prob, drivable, dynamic, semantic (B, 8, 240, 160),
uncertainty, warp_valid.

---

## 4. Vehicle body vs road (P3G0 open question)

| quantity | value | source |
|---|---|---|
| drivable cells under vehicle footprints (train + val, 306 frames) | 2.50 % of drivable cells | audit `vehicle` |
| observable vehicle cells labelled drivable = 1 | 98.36 % | audit `vehicle` |
| candidate drivable FN under vehicle footprints (p3_val) | 8.31 % of FN (10,733 of 129,147) | audit `refdecomp` |
| candidate drivable FP under vehicle footprints (p3_val) | 0.02 % of FP (25 of 152,971) | audit `refdecomp` |
| candidate drivable FP on static non-vehicle footprints (buildings/poles outside the road) | 110,180 of 152,971 (72 %) | audit `refdecomp` (fp_class1 minus the 25 vehicle cells) |
| candidate pooled drivable IoU, all eval cells | 0.8442 | audit `refdecomp` |
| same, excluding the vehicle footprints (diagnostic only; not a metric) | 0.8470 | audit `refdecomp` |

Conclusion: the vehicle-body label is **consistent** between train and eval (same arrays). Its size is small
(2.5 % of drivable cells). The candidate's drivable errors are mostly outside vehicles. The vehicle label needs
a note in any report, not a fix in this release.

---

## 5. Camera-geometry reference on p3_val (P3-G0 open item 4)

Artifacts: `runs/p3g2/geometric_reference/` (files: REFERENCE_METRICS.json, per_frame.json, masks.npz, README.md).
Reference = `CameraGeometryPipeline` (P25 candidate, default config, no override), run causally on all 20 frames
of each scene, scored on frames 3..19 with `p3_eval.frame_metrics` / `aggregate`. CPU: inference 22.8 s for
120 pipeline calls (mean 184.7 ms per frame; the host load was 6.2 at start, an earlier run on a quieter host gave
127 ms); scoring 4.8 s.

**Frames:** 6 scenes x 17 = 102 frames (frame_index 3..19, T = 4), identical to the trainer's `val_items`.
**Masks:** `eval_cells` = candidate `visibility & ~unknown` (mean fraction 0.8253 of the 38,400 cells; 29,284 to
34,802 per frame); `observable` = ground-FOV loss mask (mean 0.9786). Scoring uses eval_cells only (protocol 5.2).

| endpoint | value | note |
|---|---|---|
| **drv_iou_frame_mean (primary)** | **0.8511** | 102 frames, per-frame mean |
| drv_iou_pooled | 0.8442 | secondary |
| drv precision / recall (pooled) | 0.909 / 0.922 | |
| dyn_iou_frame_mean | 0.0148 | the candidate's dynamic layer is nearly useless here |
| dyn_iou_pooled | 0.0151 (recall 0.066, precision 0.019) | |
| det (all ranges) recall / precision | 0.254 / 0.030 | 193 GT objects, 1,630 detections |
| det16 recall / precision | 0.824 / 0.072 | 51 GT within 16 m, 585 detections; see caveat |
| depth | NOT_COMPUTED | reference predicts pixels, learned head predicts feature cells (protocol 4.2) |

Per scene (drivable frame mean): p3_val_4201 0.7613; 4202 0.9332; 4203 0.7592; 4204 0.9048; 4205 0.9106; 4206 0.8377.
Per distance bin (drivable pooled IoU): 0-10 m 0.966; 10-20 m 0.843; 20-30 m 0.794; 30-50 m 0.610.

Caveats on the reference numbers:
* det16 recall (0.82) and dyn IoU (0.015) disagree by design: a detection counts when its centroid lies within
  4 m of a GT centre, while the cell-level dynamic footprint is mostly wrong. Do not quote det16 recall alone.
* Per-scene dynamic pooled IoU is 0.0 in three scenes (4201, 4204, 4206) and below 0.05 in all six. The
  reference's dynamic output is a weak baseline.
* The reference is a 6-scene, one-family measurement (synthetic). Scene-to-scene spread is large (0.76 to 0.93).

---

## 6. API for wave 2: `src/openrealityview/release/reference.py`

NumPy only at import (no torch; `p3_eval` imports cv2, not torch; verified in a subprocess test).

```python
REFERENCE_SCHEMA = "p3_geometric_reference/1"
T_HISTORY = 4
class ReferenceError(ValueError)
class FrameSetMismatchError(ReferenceError)
class MaskMismatchError(ReferenceError)
class IntegrityError(ReferenceError)

def default_reference_dir() -> Path                    # <release root>/manifests/geometric_reference
def load_reference(directory=None) -> GeometricReference
    # verifies schema, sha256 of per_frame.json and masks.npz (REFERENCE_METRICS.json artifact_sha256),
    # recomputed mask digest of every frame, frame alignment and uniqueness
def mask_digest(eval_cells, observable) -> str
def gt_digest(drivable, dynamic, actors=None) -> str
def reference_rows(ref) -> list[dict]                  # the reference's own rows (with mask_digest)
def score_learned(ref, predictions, targets, *, name="learned") -> list[dict]
    # predictions[(scene_id, frame_index)] = {"drivable_prob": (240,160) in [0,1], "dynamic_prob": (240,160)}
    # targets[(scene_id, frame_index)]    = {"drivable": (240,160), "dynamic": (240,160), "actors": list|None}
    # refuses a different frame set; refuses targets whose gt_digest differs from the reference
def compare_paired(learned_rows, reference_rows, metric="drv_iou", *, statistic="frame_mean",
                   direction="higher", n_resamples=2000, seed=2026) -> dict   # p3_eval.paired_bootstrap
    # refuses different frame sets (FrameSetMismatchError) or different mask_digest (MaskMismatchError)
    # verdict: BEATS_BASELINE | WORSE_THAN_BASELINE | NO_SIGNIFICANT_DIFFERENCE | NOT_COMPUTABLE
def comparison_report(learned_rows, reference_rows) -> dict  # primary + exploratory secondaries + per-scene
def json_safe(value) -> Any ; def from_json_value(value, key="") -> Any
```

Tests: `tests/release/test_rel_reference.py`, 23 passed (identical masks enforced, mismatch refusal, tampered
artifacts refused, a perfect predictor scores IoU 1.0, the reference scored against itself gives zero difference
with verdict NO_SIGNIFICANT_DIFFERENCE, the four verdict branches, the protocol constants 2000 / 2026, no-torch
import, real artifacts load).

---

## 7. Open issues and requests to other owners

1. **Evaluation mask (Lead decision; trainer owner).** The trainer's `_evaluate` (`p3_trainer.py:866`) scores
   `observable`, not the reference `eval_cells`. Either (a) the final `evaluate` stage calls
   `reference.score_learned` (recommended; verdict on the protocol 5.2 cells), and selection stays on observable
   with the protocol 8 amendment recorded, or (b) selection also uses eval_cells. Option (b) exact diff for
   `training/p3_trainer.py` `_evaluate` (owner: training peer; not applied here):

   ```diff
   -                    mk = {"observable": masks["observable"][0]}
   +                    mk = {"observable": masks["observable"][0],
   +                          "eval_cells": ref_eval_cells_for(sample.meta["scene_id"], int(src.frame_id(idx)))}
   ```
   where `ref_eval_cells_for` looks up `load_reference().eval_cells` by (scene_id, frame_index). The mask
   differs by 15.7 % of observable cells, so this changes the monitored number.

2. **Dynamic pos_weight (Lead).** 4.0 vs prior-matched 127 (train) / 146 (val). Protocol section 7 allows the
   choice on p3_val only. Decide before the approved run (any change alters the config hash).

3. **Vehicle label (Lead, note only).** Keep the definition for this release. Report the 2.5 % drivable-under-
   vehicle fact and the 98 % vehicle-as-drivable rate in any write-up.

4. **BEV encoder offset (optional ablation only; LSS owner).** A 0.125 m offset exists between `bev_enc` sampling
   and the state grid (M4). Not a pilot blocker.

5. **Depth claim (Lead).** Reports must say "depth not supervised in the pilot" (H2).

6. **Release copy (launcher owner).** Copy `runs/p3g2/geometric_reference/` to
   `manifests/geometric_reference/` unchanged (the sha256 in REFERENCE_METRICS.json covers per_frame.json and
   masks.npz).

---

## 8. Commands and runtime

| command | result | runtime (CPU, 4 threads) |
|---|---|---|
| `scripts/p3g2_target_audit.py` (all 10 sections) | completed, AUDIT_RESULTS.json written | 95 s |
| `scripts/p3g2_geometric_reference.py` | completed, 102 frames, drv_iou_frame_mean 0.8511 | 20 s |
| `pytest tests/release/test_rel_reference.py` | 23 passed | 1.2 s |

---

## 9. Not verified

* No learned model, no training, no GPU, no CUDA numerics (the P3-G0 CUDA determinism statements are unchanged
  and remain DOC-based).
* The reference's depth is not computed (no common grid). The depth endpoint is NOT_COMPUTED.
* The yaw-sign test uses 14 real scenes with yaw steps up to 0.52 deg per frame. Larger yaw rates are not in the
  data, so the sign is verified for small rotations only (the synthetic test covers +-30 deg).
* The 2.5 % and 98 % vehicle numbers are for this generator's vehicle set (4.6 m base, scale 0.85-1.2). Other
  vehicle geometry is not tested.
* Pixel-level RGB checks used the renderer's colours as a plausibility test (class colours), not an external
  reference image set.
* The reference was computed on p3_val only. The holdout was not touched, so no holdout claim is made.
* The reference numbers are one run; their reproducibility was checked only by a re-run of the reference
  script (same headline, 0.8511).
* The P3-G0 leak tests and the full test suite were not re-run in this package (no shared code was modified).
  The new tests only cover the reference API.
