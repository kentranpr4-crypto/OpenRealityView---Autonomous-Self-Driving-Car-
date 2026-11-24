# P3 training and evaluation protocol (P3-G0 deliverable)

Status: **PROPOSED, pre-registration draft.** Author: P3G0-EVAL (Peer). Not yet approved by the Lead. Nothing in this
document has been run on a learned model. Labels: all data is **SYNTHETIC_BENCH** (procedural generator, not real-world
evidence). CPU runs in this package are **CPU_PLUMBING_ONLY**. No GPU was used, and no CUDA, download or training job
was started.

Companion files: `src/openrealityview/training/p3_eval.py` (metric code, the API the trainer calls),
`tests/test_p3_eval.py` (hand-computed checks), `src/openrealityview/datasets/p3_splits.py` (split guard, data peer),
`runs/p3g0/splits/P3_SPLIT_MANIFEST.json` (split manifest, data peer), `docs/P3_GPU_APPROVAL.md` section 5 (the earlier
comparison rule that this protocol carries over), `docs/P26_DATA_AUDIT.md`, `docs/P26_REPORT.md`.

---

## 0. Scope and what this protocol does not claim

* It defines how the **learned** LSS-BEV model (and its optional depth and uncertainty heads) is trained, selected,
  evaluated and compared with the camera-geometry pipeline (P25 candidate, "CAMERA_GEOMETRY").
* It does not claim any real-world performance, any Tesla-like performance, or any generalization beyond the synthetic
  families listed in section 2. P3 data is procedural: road families, weather (rain p = 0.2) and traffic come from one
  generator.
* A GPU run is not approved by this document. `docs/P3_GPU_APPROVAL.md` remains AWAITING_APPROVAL.

---

## 1. Requirements carried into this protocol

| id | requirement | where it is met |
|---|---|---|
| R1 | Depth AbsRel and RMSE | section 4.2; `frame_metrics` keys `dep_absrel`, `dep_rmse_m` (pooled: `aggregate().pooled`) |
| R2 | Drivable and dynamic occupancy IoU | section 4.1; `drv_iou`, `dyn_iou` (per frame), pooled counts |
| R3 | Dynamic detection precision and recall, overall and within 16 m | section 4.3; `det_*` (full BEV region), `det16_*` (within 16 m) |
| R4 | MOTA or equivalent when tracking is evaluated | section 6: NOT_APPLICABLE for the P3 model, with reason. `track_metrics` exists for a future named tracker |
| R5 | Breakdown by scene, distance and object size | `aggregate()["per_scene"]`, `["by_distance"]`, `["by_size"]`, `["by_depth_group"]` |
| R6 | Do not tune on the final held-out partition | section 7 and section 9 |
| R7 | State that the 2-frame overfit is not evidence of generalization | section 12 |
| R8 | No fabricated results | section 13 (placeholders for the Lead) |

---

## 2. Data roles

Source of truth: `runs/p3g0/splits/P3_SPLIT_MANIFEST.json` (schema `p3_split_manifest/1`, sidecar sha256
`d2d1c3a2661827b2362a409e241a1afbc8c93a94b522227d78b740cf42ec23da`, checked when the file is loaded). Access goes only
through `datasets/p3_splits.py` (`load_p3_manifest`, `assert_split_allowed`, `split_scene_dirs`). The trainer must call
`assert_split_allowed(manifest, split, purpose)` before it opens any split. This module (`p3_eval.py`) does not repeat
the check.

| split | role | scenes | purposes allowed | may be used for |
|---|---|---|---|---|
| `p3_train` | training data (new seeds, frozen P3 generator) | 12 (manifest: `generated_at_manifest_time: true`) | `generate`, `train`, `tune` | fitting weights; training-loss diagnostics |
| `p3_val` | model and checkpoint **selection**, early stopping, hyper-parameter choice | 6 (`p3_val_4201` ... `p3_val_4206`) | `generate`, `val`, `select` | everything in section 7; this is the only data where choices are made |
| `p3_holdout` | **unseen road-curvature family** (radius 100 m, tight left arc) | 6, **not generated** | `final_eval` only, with a token | the single final evaluation of one frozen candidate (section 9) |
| `p26_test` | previous group | — | none through this API | **Not usable for P3.** It was evaluated once with the camera-geometry benchmark (`runs/p26/TEST_RUN_LEDGER.jsonl`, 1 line). NOT_PRISTINE |
| `p26_tune`, `p26_val`, `p26_abl_*` | previous groups (P2.6) | — | `audit` (p26_tune only) | data audits; not P3 training or selection |
| `fixture`, `p25_tune`, `p25_eval` | legacy generator (floating vehicles) | — | none | not for P3 training or claims |

### 2.1 Facts about the holdout family (from the manifest)

* The holdout differs from train and val on one axis only: road curvature. Radius fixed to 100 m, which is below the
  smallest train/val radius (`{straight, 150, 300, 600} m`). Left arcs only; day only; rain is cosmetic (p = 0.2).
* The holdout is **not generated** yet. Its directory must not exist until its single final evaluation.
* Six scenes give very wide family-level intervals (section 10). An outcome on this holdout is one family and six scenes.
* Scene counts above are from the manifest. Whether `runs/p3g0/scenes/{train,val}` are complete and locked is a data-peer
  output to be confirmed by the Lead (placeholder, section 13).

### 2.2 Frames per scene

Scenes have 20 frames (`scene_generation.n_frames = 20`). The model needs T = 4 frames of history, so **frames 0, 1 and 2
are never scored or used as targets**. Scored frames are **3..19 (17 per scene)**. On `p3_val` that is 6 x 17 = 102 frames
and on `p3_holdout` 6 x 17 = 102 frames. Frame 3 uses history frames 0..2 (T-1 history).

---

## 3. Pre-registered endpoints and decision rule

### 3.1 Primary endpoint

**`drv_iou_frame_mean`**: observed-cell drivable IoU, computed per scored frame (`IoU = TP / (TP + FP + FN)` over the
scored cells, threshold `prob > 0.5`), then averaged over the scored frames. Higher is better. Frames whose union is 0
are excluded (NaN), as in P25 `bev_iou`. This is the rule of `docs/P3_GPU_APPROVAL.md` section 5.3, carried over unchanged.

### 3.2 Decision rule against the camera-geometry reference

* Reference B = the P25 CAMERA_GEOMETRY candidate, scored on **exactly the same frames and the same scored cells**. The
  learned model is A. Verdict uses the paired two-stage cluster bootstrap (`paired_bootstrap(rows_a, rows_b,
  "drv_iou", statistic="frame_mean", direction="higher")`, which delegates to
  `training.baseline.paired_cluster_bootstrap`): scenes resampled with replacement, then frames within each drawn scene,
  2000 resamples, seed 2026, 95 % percentile CI, the same indices for A and B.
* **BEATS_BASELINE** only if CI lower bound of (A - B) > 0.
* **WORSE_THAN_BASELINE** only if CI upper bound < 0.
* Otherwise **NO_SIGNIFICANT_DIFFERENCE**. A null result is the expected common outcome with six scenes and must be reported
  as such.
* A CI that is not finite gives NOT_COMPUTABLE, which is not a pass.

**Open issue for the Lead (disagreement, section 14):** the P25 harness reports `bev.drivable.iou_pooled` (ratio of
summed counts) as its primary drivable metric (`scripts/benchmark_p25.py` line 1137-1139), while the approval rule uses the
per-frame mean. This protocol uses the per-frame mean as primary and reports the pooled IoU as secondary, for the reason
in section 4.4.

### 3.3 Secondary endpoints (same rule, no multiplicity correction)

| id | metric | direction | source key |
|---|---|---|---|
| S1 | dynamic occupancy IoU, per-frame mean | higher | `dyn_iou_frame_mean` (`paired_bootstrap`, frame_mean) |
| S2 | dynamic detection recall within 16 m, one-to-one, 4 m | higher | `det16_recall` (pooled) |
| S3 | dynamic detection precision within 16 m, one-to-one, 4 m | higher | `det16_precision` (pooled) |
| S4 | depth AbsRel (ground group and vehicle group) | lower | `dep_absrel` by `by_depth_group` |

S4 is only evaluated if the depth head is enabled and the reference depth is on the same grid (section 4.2).
Secondary results are reported with their CI, and none of them is a basis for a claim by itself.

### 3.4 Exploratory (report only)

Per-scene, per-distance-bin and per-size-bin tables; depth RMSE; signed depth error; the pooled IoU; the any-match
detection counts. No verdict is drawn from these.

---

## 4. Metric definitions (code: `src/openrealityview/training/p3_eval.py`)

### 4.1 Occupancy (drivable and dynamic)

For each layer, on the scored cells `S = eval_cells` (or `observable` when `eval_cells` is absent):
`TP = |pred & gt & S|`, `FP = |pred & ~gt & S|`, `FN = |~pred & gt & S|`, with `pred = prob > 0.5`. Per frame,
`IoU = TP/(TP+FP+FN)`. Pooled: sums of counts first, then the ratio. Breakdown by cell-centre range from the ego origin in
the bins of section 5.3. Definition is the same as `benchmark_p25.bev_counts` (line 439) and `metrics.bev_iou`
(checked in `tests/test_p3_eval.py::test_bev_iou_agrees_with_metrics_module`).

### 4.2 Depth

Valid GT pixel: finite, `0 < z <= 50 m` (P25 `depth.range_limit_m`, `benchmark_p25.py` line 474), and `depth_valid` if given.
Predicted pixel: valid and finite prediction. NaN prediction is "no prediction" (counted in `n_gt`, not in `n_pred`,
coverage = `n_pred / n_gt`); `+-inf` is refused. AbsRel = `sum |d - z|/z / n_pred`; RMSE = `sqrt(sum (d - z)^2 / n_pred)`.
Bins `[0,10), [10,20), [20,30), [30,50]` (P25 `depth.bins_m`).

**Grid caveat (open, section 14):** the learned depth head predicts on the feature grid `(N, Hf, Wf)`, while the P25
pipeline scores image pixels (640 x 360). The two are not comparable until the GT is resampled to the same grid by one
fixed rule (for example the centre sample of each feature cell), and the reference is re-scored on that grid. Until
then depth is reported for the learned model only, as exploratory, and S4 is not evaluated against the camera reference.

### 4.3 Dynamic detection

* Detections: 8-connected components (`cv2.connectedComponents`) of `dynamic_prob > 0.5` restricted to the scored cells;
  components below 1.0 m^2 are dropped (`MIN_DETECTION_AREA_M2`, DESIGN_ASSUMPTION). Centroid in ego metres (cell centre
  convention of `configs/bev.yaml`).
* GT: actors with `is_dynamic` and `class_name == "vehicle"`, whose footprint may reach the BEV region (centre within the
  circumscribed radius `0.5 * hypot(l, w)` of the grid). **The ego and any other class are excluded explicitly**, because the
  fixture contains an `ego_vehicle` with `is_dynamic = True` that is not in the occupancy teacher (checked in section 13).
* Matching: one-to-one, gated Hungarian on 2-D centre distance, gate **4.0 m** (P25 `dynamic.match_radius_m`,
  `benchmark_p25.py` line 724). `det_tp` = matched pairs.
* `precision = det_tp / det_n`, `recall = det_tp / det_gt`. Within 16 m (P25 primary recall range): detections and GT with range
  `<= 16 m` are matched separately (`det16_*`).
* Any-match variant (P25 definition, `benchmark_p25.py` lines 782-801): precision = detections within 4 m of any GT;
  recall = GT with any detection within 4 m. Reported as `*_anymatch`.
* No detection and no GT give NaN, not 0. Detections with no GT give precision 0.

### 4.4 Pooling and mean-of-ratios

Pooled metrics are ratios of summed counts (`aggregate().pooled`). Per-frame means are named `*_frame_mean` and are
averages of per-frame ratios. They can differ: a frame with 10 TP and 0 FP/FN (IoU 1) and a frame with 0 TP and 90 FP,
10 FN (IoU 0) give a frame mean of 0.5 and a pooled IoU of 10/110 (`tests/test_p3_eval.py::test_pooled_ratio_differs_from_mean_of_ratios`).
The approval rule (section 3.1) is a per-frame statistic, so the frame mean is primary. The pooled value is secondary.

### 4.5 Differences from `scripts/benchmark_p25.py`

| # | item | P25 | P3 (this protocol) | why |
|---|---|---|---|---|
| D1 | primary drivable IoU | pooled (`iou_pooled`, line 1137-1139) | per-frame mean | approval rule (section 5.3) needs per-frame values for the paired bootstrap |
| D2 | dynamic precision/recall | dynamic **tracks** (pipeline output), many-to-one "within 4 m" | detections from the occupancy head, **one-to-one** (primary); many-to-one kept as `*_anymatch` | the model has no tracks; one-to-one stops one GT from earning several TPs |
| D3 | GT region for dynamic objects | centre inside BEV region (line 793-795) | footprint may reach the region (centre within circumscribed radius) | fixture frame 3: actor 2 has its centre at x = 30.19 m (outside the grid) and a matching detection at (28.96, 1.43); the centre rule would count that detection as a false positive (`docs/logs/p3g0_eval_fixture_edge_case.log`) |
| D4 | detections outside the eval cells | not restricted (tracks) | restricted to the scored cells | a detection on a cell that is not scored cannot be checked |
| D5 | signed depth error | histogram median (line 508-547) | mean of `(d - z)/z` (additive, exact pooling) | histogram medians are not additive across frames without the histogram; the mean is named as such |
| D6 | depth object groups | semantic classes per pixel | `target["depth_group"]` codes supplied by the caller | P3 target has no semantic channel in the trainer path |
| D7 | MOTA / IDF1 | pipeline tracks | NOT_APPLICABLE for the model (section 6) | no track ids |
| D8 | object-size bins | none | small < 4 m, medium 4-6 m, large > 6 m on `max(l, w)` | DESIGN_ASSUMPTION for this package; see section 5.3 |
| D9 | frames | all frames | frames 3..19 | history frames excluded (T = 4) |
| D10 | detection range | recall at 16 m and 25 m | 16 m and the full BEV region | 25 m is outside the grid for many actors and is not needed for the primary |

Copied, not imported: `hungarian`, `match_frame`, `idf1_from_cooc` and `TrackScorer` are copies of
`scripts/benchmark_p25.py` lines 316-436, because a script outside the package should not be imported by library code. The
test `tests/test_p3_eval.py::test_copied_helpers_match_benchmark_p25_exactly` checks them against the originals on random
inputs.

---

## 5. Masks, cells and binning

### 5.1 Loss mask (training only)

`observable`: the ground-FOV mask (cells inside the ground-plane field of view of at least one camera), as in
`docs/P26_DATA_AUDIT.md` section 3.4 (0.979 of cells). The loss averages over `observable` only (`baseline.bev_loss`).
The lift-reachable mask is aliased (27 % of cells) and is not used.

### 5.2 Scored cells (evaluation only)

`eval_cells` = the candidate pipeline's observed cells on the same frame, `visibility & ~unknown`, as in P25
(`benchmark_p25.py` line 754). The reference and the learned model must be scored on the same `eval_cells`. This needs a
camera-geometry run on the P3 scored frames (inference only; no oracle is used to make the mask). If `eval_cells` is absent,
`observable` is used. The two masks are not intersected: the reference was scored on its observed cells alone, and an
intersection would change the cell set for one side only.

### 5.3 Binning

* Range from the ego origin: `hypot(x, y)` of the cell centre, the object centre, or the detection centroid.
* Distance bins `[0,10) [10,20) [20,30) [30,50]`; the last bin is closed. Values beyond 50 m, and negative or NaN values, are
  outside all bins (`distance_bin_index`). Edge values: 0 -> bin 0, 10 -> bin 1, 50 -> bin 3, 50.0001 -> none.
* Object size on `max(l, w)` of the actor extent (no yaw is provided): **small** `< 4 m`, **medium** `4 m <= L <= 6 m`,
  **large** `> 6 m`. DESIGN_ASSUMPTION. Evidence against using large objects here: the synthetic vehicle scale range is
  `[0.85, 1.2]` on a 4.6 m base (`configs/p26_bench.yaml` `variation`; `runs/p3g0/splits/P3_SPLIT_MANIFEST.json`
  `variation_ranges`), so lengths are about 3.9-5.5 m. **The large bin is empty by construction in this data and is reported
  NOT_COMPUTABLE**, not 0.
* Size breakdown is for GT recall only. A detection has no size, so there is no size precision.

---

## 6. Tracking decision

The P3 model outputs per-frame occupancy and optional depth. It has no tracker and emits no track ids. A MOTA computed
through an evaluation-side tracker would measure that tracker, not the learned model. The P3 MOTA is therefore
**NOT_APPLICABLE**, with this reason, and no MOTA value is reported for the model.

`track_metrics(per_frame_detections, per_frame_gt, gate_m=4.0)` implements the P25 CLEAR-MOT and IDF1 definitions for one
sequence. It returns `status: NOT_APPLICABLE` when no detection has a `track_id`. It is available if a tracker is later
added as a separately named system with its own protocol. Pool across scenes by summing the counts, not by averaging MOTA.

---

## 7. What may be tuned on what

| choice | may be decided on | must not be decided on |
|---|---|---|
| model weights | `p3_train` (fit) | — |
| checkpoint selection, early stopping | `p3_val` primary metric (section 8) | `p3_holdout`, `p26_test` |
| learning rate, weight decay, warm-up, batch, epochs | `p3_val` (pre-register before the first run; record in the config hash) | `p3_holdout`, `p26_test` |
| dynamic `pos_weight` (4.0 in config; the prior-matched value is about 140, `docs/P26_DATA_AUDIT.md` section 3.3) | `p3_val` | `p3_holdout` |
| probability threshold (0.5 in `p3_eval.PROB_THRESHOLD`) | fixed for P3; any change is a new pre-registration made on `p3_val` before the holdout is opened | `p3_holdout` |
| detection min area, match radius, size bins | fixed here (section 4 and 5.3) | any split |
| geometry pipeline thresholds (camera reference) | not changed for P3 | any split |

Rule: **the holdout is never read by training, selection, tuning or debugging code**. A holdout directory that exists before
its final evaluation is a protocol violation and must be reported.

---

## 8. Early stopping and checkpoint selection (val only)

* Monitored value: `drv_iou_frame_mean` on `p3_val`, computed after every epoch with the same `frame_metrics` / `aggregate`
  calls as the final evaluation.
* Checkpoint: the epoch with the highest value. **Lead amendment (2026-11-23, pre-registered before any run; code
  `training/p3_trainer.py::_select`, tests `tests/test_p3_train_early_stop.py`):** on an exact tie of the monitored value,
  the epoch with the LOWER validation loss counts as the improvement (tie-breaker; it never overrides a higher IoU).
* Early stop: no improvement of the monitored value (gain > min_delta = 0.0, or a tie-break win) for **3 epochs**
  (patience), counted **only after min_epochs = 4**. Reason for the amendment: the training peer showed that an untrained
  model scores IoU 0.0 for several epochs (CPU smoke), so the unamended rule could stop at epoch 3 before learning anything.
  This replaces the validation-loss criterion of the P2.6 approval doc section 6.2.
* Maximum epochs and the budget limits: section 13 (10 epochs; caps cumulative across resumes).

---

## 9. Final holdout evaluation (once)

1. Freeze exactly one candidate: checkpoint file sha256, training config sha256, code tree sha256 (`p3_eval.py`,
   `baseline.py`, `lss_bev.py`, `data.py`), and the camera reference run id. Record them before the holdout is opened.
2. Call `assert_split_allowed(manifest, "p3_holdout", "final_eval", token=<token>)`. The token is held outside the repository;
   only its sha256 is in the manifest. This is a procedural guard, not authentication.
3. Generate the holdout directory (`runs/p3g0/scenes/holdout`) only at this step, with the frozen generator, and score it.
4. Append one line to `runs/p3g0/HOLDOUT_LEDGER.jsonl` (to be created at the first final evaluation; **not created here**)
   with: UTC time, split, purpose, candidate hash, checkpoint sha256, eval code hash, camera reference run id, the
   primary result with CI, and the outcome (BEATS / WORSE / NSD / NOT_COMPUTABLE). Failed or aborted attempts also get a line.
5. The result is reported as it is. A second holdout run, a changed threshold, or a changed candidate after the result is
   a new holdout and must be recorded as such. This is the same discipline as `runs/p26/TEST_RUN_LEDGER.jsonl`.

---

## 10. Multiple comparisons and statistical power

* One primary endpoint is the only confirmatory test. Secondary endpoints (section 3.3) are reported with their own CI and
  are **not corrected** for multiplicity. Report them as "exploratory unless the primary is BEATS".
* Breakdowns (scene, distance, size) and the choice of the 0.5 threshold are descriptive.
* **Power is low.** The bootstrap clusters are six scenes on the holdout (and six on val). A CI over six clusters is wide. P26
  measured scene-to-scene spread on the same kind of data: dynamic recall within 16 m was 0.000 on val and 0.487 on test
  (`docs/P26_REPORT.md` section 2). Neither number should be quoted alone.
* Scene variation (road radius, speed, rain) is part of the cluster bootstrap. Rain p = 0.2 gives about one rain scene in
  five, so weather is effectively untested.
* A BEATS verdict is an in-family or one-axis-OOD result. It is not evidence for other road families, towns, weather or
  real sensors.

---

## 11. What would count as evidence

Counts as evidence of a learned-model benefit, for the holdout family only:

1. the primary CI lower bound > 0 against the camera reference on the same frames and cells, with the frozen candidate;
2. the checkpoint chosen on `p3_val` only, with the selection rule of section 8;
3. the holdout guard and a ledger line; no earlier holdout look;
4. the same code and config hashes recorded in the result file;
5. the per-scene paired differences reported, so a single scene that drives the CI can be seen.

Does **not** count: validation results used for choosing the candidate; train loss; the overfit checks (section 12); CPU
plumbing runs (section 13); any holdout result after a change to the candidate or the threshold; results on `p26_test`.

---

## 12. The 2-frame overfit is memorization, not generalization

`runs/p26/ml/overfit_loss_v2.json` (criterion `P26-OVERFIT-CPU-v2`, verdict PASS) trains on **two fixed fixture frames
(5 and 12)** for 200 steps: loss 1.479 -> 0.0393 (ratio 0.027), drivable IoU 0.999 on those same two frames. A model
that memorizes two frames passes this check, and it says nothing about held-out frames, scenes, families or sensors. It
shows that gradients flow and that the model can fit a tiny batch. It is an implementation sanity check only
(`docs/P26_REPORT.md` section 3; `docs/P26_DATA_AUDIT.md` section 8). It is not evidence of generalization, and it must not be
cited as one.

---

## 13. Run bindings (filled by the Lead, 2026-11-23, P3-G0 integration)

| item | placeholder | source |
|---|---|---|
| training config sha256 (pilot) | `configs/p3_pilot.yaml` sha256 `8f6e263e3954f34638826ff0b684571da773b3065723ba5fa9f81524da4e47ad` (Lead-verified 2026-11-23; any edit = new approval hash). CPU smoke config `configs/p3_cpu_smoke.yaml` sha256 `5463df35…` | Lead (config is not created by this package) |
| split manifest status | Lead-verified: manifest sha256 `d2d1c3a2…` (created 11:02:34Z) predates the first scene file (11:03:17Z); p3_train 12 scenes and p3_val 6 scenes generated; `runs/p3g0/scenes/DATA_LOCK.sha256` (13,378 files) verifies, exit 0; holdout (seeds 4301-4306, R = 100 m) NOT generated, and its directory is absent. | data peer output |
| CPU smoke results (training loop) | CPU_SMOKE_PLUMBING_ONLY: `make train-bev-cpu-smoke` exit 0, 12 optimizer steps, loss 1.949 → 1.693, val drv IoU 0.0 in every epoch (no learning claim); run `runs/p3g0/cpu_smoke/run_20261123T135911Z`, log `docs/logs/p3g0_train_cpu_smoke_make_final.log`. Registered single-sample criterion P3G0-CPU-LOSS-REDUCTION-v1 PASS (1.482 → 0.153, ratio 0.104; memorization check only), `runs/p3g0/criteria/run_final_code_v2/` (final code tree `3238f5bd…`). | training-infra peer |
| trainer CLI | `python -m openrealityview.training.train_bev --config configs/p3_pilot.yaml --i-have-gpu-approval --device cuda --out <dir> [--resume <ckpt>]` (gated; GPU launch via `runs/p3g0/gpu_bundle/launch.sh`). CPU: `--cpu-smoke --out <dir>`. Exit codes 0 ok, 2 usage, 3 refused, 5 no CUDA, 6 OOM, 7 non-finite, 8 budget cap. | training-infra peer |
| max epochs, batch, budget caps | Pre-registered (Lead, before any run): 10 epochs max, batch 1 with accumulation 4 (510 optimizer steps), lr 3e-4, warmup 20, cosine to 5 %; early stopping: patience 3 counted only after min_epochs 4, min_delta 0, tie-breaker = lower val loss; caps: wall 60 min cumulative across resumes, max_gpu_hours from the approval file (proposed 0.5), VRAM reserved + 0.6 GB context ≤ 3.5 GB; fp32, AMP off; dynamic pos_weight 4.0. | Lead |
| camera-geometry reference run on P3 frames | **NOT RUN.** The camera-geometry reference has not been run on P3 frames. Until it is run with the same scored cells, no BEATS / WORSE verdict is possible, and pilot numbers are reported against no reference. The pilot uses eval cells = observable (ground_fov) as a fallback (Lead decision D5). | P25 pipeline owner |

### 13.1 Plumbing checks run by this package (CPU_PLUMBING_ONLY; not model results)

These check the evaluation code and the data conventions. They do not measure a learned model.

* Unit tests: `tests/test_p3_eval.py`, 38 tests, all pass (`docs/logs/p3g0_eval_pytest_p3_eval.log`).
* Mutation check: four injected bugs (bin lower edge, size edge, one-to-one vs any-match, NaN depth as valid) each make at least
  one test fail; the restored module passes (`docs/logs/p3g0_eval_mutation.log`).
* BEV convention: on the fixture, 8 of 8 non-ego dynamic actor centres fall in cells with occupancy class 2 under the
  `row = floor((x_max - x)/res)`, `col = floor((y_max - y)/res)` convention; the transposed convention gives other classes
  (`docs/logs/p3g0_eval_convention_check.log`).
* Teacher-as-prediction on the fixture (17 frames, 3..19): drivable and dynamic IoU 1.0; detection precision 1.0 and recall
  1.0 with 34 GT and 34 detections; the `ego_vehicle` is excluded (`docs/logs/p3g0_eval_fixture_plumbing.log`). This shows the
  eval path is consistent with the teacher. It is not a model result and it does not test generalization.

---

## 14. Open items, challenges and disagreements

1. **D1 (primary definition).** The P25 harness uses the pooled drivable IoU as primary; the approval rule uses the per-frame
   mean. This protocol follows the approval rule. The Lead should confirm, because the choice changes the headline number.
2. **Early stopping criterion.** The approval (section 6.2) stops on validation loss; this protocol proposes the validation
   primary metric (section 8). A change to a pre-registered rule needs the Lead's decision before any run.
3. **Depth grid.** Learned depth is on the feature grid; the camera reference is on image pixels. Depth comparison is blocked
   until both are on one grid (section 4.2).
4. **Reference on P3 frames.** The camera-geometry reference has not been run on P3 frames. The P25 raw-JSON reference
   (`runs/p25/compare_eval_postfix/eval.json`) is on P25 eval scenes and cannot be used for P3. The reference run on the
   holdout must go through the same guard, and the harness does not support the P3 guard yet.
5. **Fixture actor class.** The fixture's `ego_vehicle` has `is_dynamic = True`. Any adapter that builds `actors` from
   `OracleTargets` must set `class_name` and must not count the ego. `frame_metrics` refuses actors without `class_name`.
6. **Large-object bin is empty** in this synthetic family (section 5.3).
7. **Holdout is one axis and six scenes.** Its results are not a general claim.

---

## 15. Not verified

* No learned model, training loop or GPU was used. None of the numbers in section 13.1 is a model result.
* The holdout generation, the reference run on P3 frames, and the trainer's use of this API are not implemented or tested
  here.
* `p3_eval` is not checked on real sensor data or on the real P3 scenes (the data peer's scenes were not read for this
  protocol, to keep the holdout unseen).
* Statistical power is not quantified by simulation for this design (six clusters); the statement in section 10 is qualitative.
