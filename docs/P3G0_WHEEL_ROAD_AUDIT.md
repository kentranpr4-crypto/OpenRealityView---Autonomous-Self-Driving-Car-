# P3-G0 wheel / road audit (A3)

Label: **SYNTHETIC_BENCH**. Procedural data. Scoring only: the oracle is read by a script (`scripts/p3g0_wheel_road_audit.py`), never by `src/`. No perception code was changed.

**Question.** P2.6 found that the camera-only pipeline labels tyre pixels as ground 77 % of the time (`docs/logs/p26_b2_veh_label_by_height.log`). Is this a perception error, a label error, or both?

## 1. Data and policy

* **Split:** `p26_tune` only (seeds 3101-3104, 4 scenes, 80 frames). The use is enforced by the P3 split API: `p3_splits.assert_split_allowed(manifest, "p26_tune", "audit")`. Train, select and tune purposes are refused (tested). `p26_val`, `p26_test` and the holdout were not read.
* **Why re-render:** the P2.6 files predate the part maps, so the ground-truth wheel, body and cabin boxes do not exist on disk. Each scene was re-rendered in memory with the frozen P3 generator (`runs/p3g0/frozen/p3_gen/src`, `export_part_geometry=True`, same parameters as `make_bench_scenes`).
* **Identity check (80 of 80 frames, all rig cameras):** the re-render reproduces the on-disk data exactly, for every frame: JPEG RGB bytes, semantic, instance, depth (float16) and the occupancy grid. The part-map flag therefore changes no pixel and the P2.6 files were not regenerated.
* **Predicted class:** the labels the P2.6 pipeline itself produces (`CameraGeometryPipeline.process`, captured through a subclass of the depth estimator, as in `scripts/p26_b2_diag.py`), at working resolution, upsampled by the work scale (nearest).

## 2. Definitions

* GT group per full-resolution pixel: `wheel`, `body`, `cabin` (vehicle pixels, by part code), `road_surface` (sem 1, 2), `other_ground` (3, 7, 8), `building_pole` (4, 5), `sky_unlabelled` (0).
* Distance bins (GT depth): 0-10, 10-20, 20-30, 30-50, 50-120 m. Pixels with GT depth in (0, 120] m.
* Height bins (ego-frame z of the GT surface point, vehicle groups): < 0.05, 0.05-0.15, 0.15-0.30, 0.30-1.0, > 1.0 m.
* Predicted: ROAD, OTHER_GROUND, OBSTACLE, SKY, UNKNOWN.

Counts and rates come from `runs/p3g0/wheel_road_audit/WHEEL_ROAD_AUDIT.json` (aggregate) and `scene_p26_tune_31xx.json` (per scene). Log: `docs/logs/p3g0_data_wheel_audit_aggregate.log`. Command: `scripts/p3g0_wheel_road_audit.py scene --scene-id p26_tune_31xx` (x4), then `aggregate`.

## 3. Key numbers (all 0-50 m pixels with GT depth, pooled over 4 scenes)

Predicted class distribution per GT group (rows sum to 1):

| GT group | n px | ROAD | OTHER_GROUND | OBSTACLE | SKY | UNKNOWN |
|---|---|---|---|---|---|---|
| wheel | 109,425 | 0.009 | 0.453 | 0.419 | 0.000 | 0.118 |
| body | 1,662,709 | 0.223 | 0.131 | 0.568 | 0.000 | 0.077 |
| cabin | 677,830 | 0.000 | 0.027 | 0.734 | 0.000 | 0.239 |
| road_surface | 56,301,375 | 0.979 | 0.014 | 0.004 | 0.000 | 0.003 |

Wheel pixels by GT height (tyre contact vs above it):

| wheel height | n px | ROAD | OTHER | OBSTACLE | UNKNOWN |
|---|---|---|---|---|---|
| < 0.05 m (contact) | 30,409 | 0.016 | 0.587 | 0.300 | 0.097 |
| 0.05-0.15 m | 57,319 | 0.003 | 0.393 | 0.456 | 0.148 |
| 0.15-0.30 m | 21,697 | 0.016 | 0.426 | 0.487 | 0.072 |

Body pixels by height: 0.15-0.30 m (sill region) OTHER 0.459, ROAD 0.097, OBSTACLE 0.413; 0.30-1.0 m ROAD 0.231, OBSTACLE 0.633.

Wheel pixels by distance (ground share = ROAD + OTHER): 0-10 m 0.442 (n 95,499); 10-20 m 0.603 (12,037); 20-30 m 0.888 (980); 30-50 m 0.776 (347). Body by distance, ROAD share: 0-10 m 0.238, 10-20 m 0.139, 20-30 m 0.008.

**Depth consequence (median of per-scene medians of the signed relative depth error (d_pipeline - z_GT)/z_GT, sampled):**

| group, height, predicted | median rel. err |
|---|---|
| wheel, < 0.05 m, OTHER_GROUND (n 17,859) | +0.020 |
| wheel, 0.05-0.15 m, OTHER_GROUND (n 22,521) | +0.078 |
| wheel, 0.15-0.30 m, OTHER_GROUND (n 9,235) | +0.152 |
| wheel, 0.05-0.15 m, OBSTACLE (n 25,979) | +0.007 |
| body, 0.30-1.0 m, ROAD (n 57,907) | +0.993 |
| body, > 1.0 m, ROAD (n 20,122) | +3.359 |

## 4. GT side (label checks)

* Wheel pixels are `semantic == SEM_VEHICLE` and carry a non-zero instance id: **100 %** (all wheel pixels, 80 frames). There is no separate tyre class in the taxonomy.
* Teacher occupancy and drivable mask under each wheel footprint (non-ego vehicles, cells on the 0.25 m BEV grid):
  * drivable mask = 1 on **99.1 %** of wheel-footprint cells (body footprint 99.4 %);
  * occupancy class 2 (dynamic) 66 %, class 1 (static) 34 %, class 0 (free) **0 %**.
  * The drivable mask is purely geometric (|d| <= 9 m). It is therefore a road-surface mask under the vehicle, not a free-space mask. The occupancy channel excludes these cells from free space.
* Ego footprints are class 0 (free) by design: `synthetic._occupancy` builds the rig occupancy from the other actors only (the ego body is added only to the teacher primitives). This is a choice, recorded here. Ego wheels are drivable on 100 % of cells.

## 5. Verdict

**Both, and they should not be scored as one number.**

1. **Perception error (the depth-relevant part).** Tyre pixels above the contact line, and body pixels that the pipeline calls road, are labelled ground while their GT height is 0.05-1 m. Their ground-plane depth is far off (wheel above contact +0.08 to +0.15; body labelled road +0.99 at 0.3-1 m, +3.4 above 1 m). These are errors in the camera-only label, which the depth estimate then inherits.
2. **Label definition (the semantic part).** The GT says a tyre pixel is a vehicle, so the pipeline's ground label on a tyre is wrong against the semantic class. But tyre pixels at contact height (< 0.05 m) sit on the road plane, so their ground-plane depth is nearly correct (median +0.02). The GT also marks the footprint under a car as drivable road (99 %). A ground label on the contact tyre is therefore geometrically defensible, and the evaluation should not score it as a plain obstacle error. The taxonomy lacks a "tyre contact / road under vehicle" class, so the metric is ambiguous.

**Relation to the 77 % of P2.6.** Direction is reproduced (most tyre contact pixels are predicted ground: 0.587 + 0.016 = 0.603 of contact pixels). The figure itself is not reproduced: B2 counted only the lowest contact pixel per column (n = 1,414), whereas this audit counts every tyre pixel at < 0.05 m (n = 30,409), and the two selections are not comparable. The 77 % should be quoted with its selection rule.

## 6. What this does and does not change

* It does not change any P2.6 number or any generator behaviour.
* For P3 training: the BEV targets (occupancy class 2 under wheels, drivable under wheels) are consistent with the generator. A model trained on them is taught that tyres are road and vehicle at once. The P3 evaluation should use a pixel-level scoring rule that handles tyre contact explicitly (for example a `tyre_contact` group, excluded or scored separately from `vehicle` obstacle), and it should report the wheel group separately. This is a recommendation, not implemented here.
* Limits: four tune scenes; day only; box wheels and no tread; a single perception pipeline (the P2.6 pipeline). None of the rates is a population estimate.

## 7. Not verified

* Night, rain and other sensors were not audited. The holdout and the P3 train/val data were not used for this audit (by policy).
* The depth-error medians are medians of per-scene medians over sampled values (at most 20,000 per key and scene); they are descriptive, not CIs.
