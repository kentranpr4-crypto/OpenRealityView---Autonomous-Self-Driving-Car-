# P26-A: Synthetic simulation fidelity repair

Status: P26-A2 applied (section 12). The open decision of section 8 is taken by the Lead: the physics is kept (the sill
gap stays), and the body clearance is a recorded, seeded, per-vehicle variation (`vehicle_clearance_range_m`). Options 2
and 3 of section 8 are NOT implemented and remain open. The test_dataset fix of section 9 is applied. Label:
SYNTHETIC_FIXTURE. Nothing here is real perception evidence.

Scope of edits: `src/openrealityview/datasets/synthetic.py` (generator), `tests/test_sim_invariants.py` (new),
`scripts/p26_sim_audit.py` (new), `docs/P26_SIM_FIDELITY.md` (this file), the "Vehicle geometry" and "Known limitations"
parts of `docs/DATASET_SCHEMA.md` section 7, `runs/p26/sim_audit/`, `docs/logs/p26_a_*`. Not touched: `examples/fixture`
(legacy, not regenerated), `runs/baseline_p2`, `runs/p25`, `docs/P25_*`, perception code, `scripts/make_bench_scenes.py`,
`scripts/benchmark_p25.py`, `configs/p25_bench.yaml`, `tests/test_no_oracle_leak.py`.

## 1. Root cause

Source: frozen baseline `runs/baseline_p2/code/src/openrealityview/datasets/synthetic.py` (identical to the pre-P26 live file).

| Baseline line | Content | Effect |
|---|---|---|
| 129-131 | `VEHICLE_EXTENT_M = (4.6, 1.9, 1.6)`, `CAR_CENTRE_Z_M = 1.1  # ... (clearance 0.3 m)` | Oracle box centre at 1.1 m, full height 1.6 m, so the oracle bottom is 1.1 - 0.8 = **0.3 m**. |
| 132-133 | `_BODY_C = (0, 0, -0.3)`, `_BODY_H = (2.3, 0.95, 0.5)` | Body spans road z 0.3 to 1.3. |
| 134-135 | `_CABIN_C`, `_CABIN_H` | Cabin spans road z 1.3 to 1.9. |
| 696-717 | `_vehicle_items` | Only two boxes (body, cabin). **No wheels**, so nothing touches the road. |
| 137 | `EGO_BOX_IN_EGO = (1.4, 0, CAR_CENTRE_Z_M)` | Same floating box for the ego vehicle. |
| 236 (docs) | "no wheels" | Known and documented, but the consequences were not handled. |

What the 0.3 m really was: the body clearance (sill height above the road). A real car rests on its wheels, so the
wheels must bridge that gap. The model had the clearance but no wheels, and the oracle box was defined from the floating
body (its height is body-plus-cabin, 1.6 m, measured from the sill) instead of from road contact.

Why the existing tests did not catch it: the renderer and the oracle both used the same floating geometry, so the
consistency checks (`test_renderer_geometry_reverse_check`, `test_renderer_geometry_forward_check`) agreed with each
other. A shared geometry error is invisible to a GT-versus-render test. The new invariants therefore include absolute
checks against the road plane (`z = 0`), which do not depend on the renderer.

Evidence:
* Oracle record of the legacy fixture (`examples/fixture/.../targets/actors.json`): every vehicle and the ego have
  `T_world_actor.z = 1.1`, `extent_m = [4.6, 1.9, 1.6]`, so the bottom is 0.3 m.
* Baseline probe (`docs/logs/p26_a_probe_baseline_geometry.log`): oracle bottom `0.300` for all 7 actors; the lowest
  vehicle pixel of actor 2 in the front camera is at world z median 0.386 m, and the pixel directly below is road in
  15 of 15 columns.
* Mask-bottom depth bias (`docs/logs/p26_a_mask_bottom_depth_bias.log`): median signed error +0.335 on the legacy
  fixture (11 357 of 11 462 lowest-pixel columns sit on the sill). This reproduces the P25 far bias.

Verdict on the package hypothesis: the 0.3 m was the body clearance; wheels were omitted; the oracle box violated the
"bottom = road" convention. CONFIRMED on source and data. The further claim that wheels alone remove the P2.5 bias is
PARTLY REFUTED (section 8).

## 2. Fix (generator only)

Constants (all in `synthetic.py`):

| Name | Value | Meaning |
|---|---|---|
| `VEHICLE_EXTENT_M` | (4.6, 1.9, 1.6) | unchanged full box size |
| `CAR_CENTRE_Z_M` | `VEHICLE_EXTENT_M[2] / 2` = 0.8 | box centre is half the height above the road, so the oracle bottom is exactly z = 0 (was 1.1) |
| `WHEEL_RADIUS_M` / `WHEEL_HALF_WIDTH_M` | 0.33 / 0.11 | wheels are boxes (half size (0.33, 0.11, 0.33)) centred on the axle; bottom at z = 0 |
| `WHEELBASE_M` / `TRACK_M` | 2.7 / 1.6 | axles at x = +-1.35, wheels at y = +-0.8 relative to the box centre |
| `BODY_CLEARANCE_M` | 0.3 | sill height above the road (body bottom); now drives `_BODY_C/_BODY_H` |
| `_BODY_C/_BODY_H` | derived | body road z [0.3, 1.0] (default clearance; `_body_box_rel` gives other clearances) |
| `CLEARANCE_BOUNDS_M` | (0.10, 0.40) | allowed range of the per-vehicle clearance (P26-A2) |
| `_CABIN_C/_CABIN_H` | unchanged values | cabin road z [1.0, 1.6], roof at the bbox top |
| `EGO_BOX_IN_EGO` | (1.35, 0, 0.8) | ego origin = ground below the rear axle, so rear wheels are at ego x = 0 and front at x = 2.7 |
| `_TYRE` | (0.05, 0.05, 0.05) | wheel colour |

Every vehicle (5 movers, 1 parked, and the ego) gets body (style 2), cabin (style 3) and four wheels (style 0). All are
`SEM_VEHICLE` with the vehicle's actor id. Scaled vehicles scale all boxes about the box centre, and the actor
frame origin moves to `0.8 * scale_z`.

Choice made: the bbox stays 1.6 m tall (the documented value), so the cabin top moved from 1.9 m to 1.6 m. The
alternative (keep the cabin at 1.9 m and make the extent 1.9 m) was not taken. Both give a bottom of z = 0.

Regression check on the default scene (`docs/logs/p26_a_default_vs_baseline_pixels.log`): for 3 frames x 6 cameras, the
number of non-vehicle pixels whose semantic, depth or RGB differs from the baseline is **0** in all 18 pairs. Only vehicle
pixels changed, and the actor centres moved from z = 1.1 to 0.8. The generator diff is 267 lines
(`docs/logs/p26_a_synthetic_diff_vs_baseline.log`). Default output is unchanged for the random streams: the new draws
use their own seeded streams.

## 3. Conventions

| Quantity | Convention | Checked by |
|---|---|---|
| World / ego frame | X forward, Y left, Z up; road plane z = 0; road `d` positive to the left | `test_six_camera_extrinsics` (ego), audit `ego_left_is_road_plus` |
| Ego origin | ground point below the rear axle (rear wheels at x = 0) | `test_ego_rear_axle_is_ego_origin` |
| Camera optical frame | OpenCV: x right, y down, z forward; `T_ego_camera = T_ego_body(mount) @ T_BODY_OPTICAL` | `test_six_camera_extrinsics` (det +1, orthonormal, `x_r x y_d = z_f`, axis elevation `-sin(pitch)`, image-right `(sin yaw, -cos yaw)`) |
| Mount | `xyz`, yaw/pitch/roll (degrees) from `configs/cameras_6.yaml`; positive pitch points down | `test_six_camera_extrinsics`, audit `extrinsics_match_rig_yaml` |
| Actor frame (oracle) | origin = BOX CENTRE; `extent_m` = FULL size; upright (rotation about z only) | `test_oracle_bbox_bottom_is_road`, audit `oracle_bbox_bottom_on_road` |
| Road contact | bbox bottom = z = 0; wheel bottoms = z = 0; body sill = the vehicle's clearance (`BODY_CLEARANCE_M` by default, drawn per vehicle with `vehicle_clearance_range_m`, P26-A2) | `test_each_vehicle_has_four_road_contact_wheels`, `test_rendered_primitives_touch_road_and_match_oracle_extent`, `test_clearance_contact_bbox_bottom_and_sill` |
| Depth | z-depth (OpenCV), float32 in memory, float16 on disk; NaN for sky and beyond `max_depth_m` | `test_ground_depth_reprojects_to_road_plane`, audit `ground_depth_matches_ray_plane` |
| Semantics / instances | body, cabin and wheels are `SEM_VEHICLE`, instance = actor id; 0 = stuff | `test_segmentation_matches_projection`, audit `vehicle_semantics_match_ids` |
| Calibration stored in the dataset | the rig the images were rendered with (rig jitter is applied before serialisation) | `test_stored_calibration_equals_rendering_rig` |
| Oracle vs inference | unchanged: `InferenceFrame` never reads the oracle; `test_no_oracle_leak` passes | `tests/test_no_oracle_leak.py` |

## 4. Variation parameters (SyntheticConfig, for the next slice)

All default to the unvaried scene. Each group draws from its own seeded stream, so enabling one group does not change
another. Values are used with `dataclasses.replace(cfg, ...)` or from a YAML `variation:` section
(`SyntheticConfig.from_dict/from_yaml`; `configs/synthetic.yaml` needs no change). The resolved values come from
`SyntheticSimulator.variation_record()` (JSON-serialisable), so a caller can store them, for example in a
`SCENE_PARAMS.json` as `make_bench_scenes.py` does.

| Field | Default | Allowed range | Stream | Effect |
|---|---|---|---|---|
| `vehicle_scale_range` | (1.0, 1.0) | [0.8, 1.25] (lo <= hi) | `[seed, 3]` | per vehicle and per axis (L, W, H) uniform scale about the box centre. The oracle extent and the rendered boxes follow. The bottom stays at z = 0. |
| `vehicle_s_jitter_m` | 0.0 | [0, 10] | `[seed, 3]` | uniform +- added to each vehicle's initial arc length s0 |
| `vehicle_lateral_jitter_m` | 0.0 | [0, 0.8] | `[seed, 3]` | uniform +- added to lateral offset d. Clamped to 0.8 m for moving vehicles (stays in the lane) and 0.25 m for the parked car (stays inside the kerb). |
| `sun_azimuth_jitter_deg` | 0.0 | [0, 30] | `[seed, 5]` | uniform +- rotation of the sun direction about the vertical (day only) |
| `ambient_scale_range` | (1.0, 1.0) | [0.5, 1.5] | `[seed, 5]` | scalar on the day ambient term (0.40) |
| `diffuse_scale_range` | (1.0, 1.0) | [0.5, 1.5] | `[seed, 5]` | scalar on the day Lambert term (0.55) |
| `rig_rotation_jitter_deg` | 0.0 | [0, 3] | `[seed, 4]` | per camera uniform +- yaw/pitch/roll, composed on the camera BODY frame (mount convention) |
| `rig_translation_jitter_m` | 0.0 | [0, 0.1] | `[seed, 4]` | per camera uniform +- x/y/z of the mount in the ego frame |
| `vehicle_clearance_range_m` | (0.3, 0.3) | [0.10, 0.40] (lo <= hi) | `[seed, 6]` | per moving and parked vehicle, one uniform draw (m) = the body SILL height above the road. The wheels stay on the road (bottom z = 0), the roof stays at the bbox top (1.6 m x scale), and the oracle box is unchanged in size. Recorded per vehicle as `clearance_m` in `variation_record()`. The ego keeps `BODY_CLEARANCE_M` (see below). |

Rig jitter is applied in `SyntheticSimulator.__init__` before `rig_calibration_from_params`, so `calibration.json` holds the
perturbed rig that was rendered. Ego and teacher-pose randomness is unchanged. Night lighting is unchanged.
`RenderSettings` gained defaulted fields (`sun_dir`, `ambient_scale`, `diffuse_scale`). The default day path gives the same
floats as before.

Validation: out-of-range or inverted bounds raise `ValueError` (tested). The variation test scene used in
`tests/test_sim_invariants.py` is: scale (0.9, 1.1), s jitter 3 m, lateral 0.5 m, sun 10 deg, ambient and diffuse (0.8, 1.2),
rig rotation 2 deg, rig translation 0.05 m.

## 5. Invariants (what is checked, where)

Tests: `tests/test_sim_invariants.py`, 3 seeds x 3 frames at 320 x 180 (rig scaled 0.5; teacher 128 x 72), live
simulation, about 7-10 s. Samples exercised (`docs/logs/p26_a_invariant_sample_counts_new.log`): about 1.7 M ground pixels;
89 visible wheel-contact samples (64 on the vehicle, 25 on the road).

* Grounding and extent: `test_oracle_bbox_bottom_is_road` (bottom z = 0, upright, 1e-6), `test_static_actors_sit_on_road`,
  `test_rendered_primitives_touch_road_and_match_oracle_extent` (lowest rendered point = 0; union of primitives =
  oracle box, 1e-6), `test_each_vehicle_has_four_road_contact_wheels` (4 wheels, bottoms at 0, body sill =
  `BODY_CLEARANCE_M`), `test_ego_rear_axle_is_ego_origin`.
* Dimensions: `test_vehicle_dimensions_plausible` (length 3.8-5.6, width 1.6-2.2, height 1.3-2.0 m),
  `test_default_extent_constant_is_the_documented_bbox`.
* GT depth vs geometry: `test_ground_depth_reprojects_to_road_plane` (ground pixels back-project to |z| < 1e-3 m; GT depth
  equals the analytic ray/plane depth within 2e-3 relative; sky has no depth; NaN ground only beyond max depth),
  `test_vehicle_pixels_back_project_inside_oracle_box` (within 0.02 m).
* Segmentation vs projection: `test_segmentation_matches_projection` (instance pixels inside the projected oracle box, +2 px;
  vehicle semantics iff vehicle instance), `test_wheel_contact_is_visible_road_when_resolvable` (each visible wheel contact is
  labelled road or vehicle, and the surface there is within one pixel footprint of z = 0).
* Six cameras: `test_six_camera_extrinsics` (all 6 cameras: orthonormal, det +1, right-handed optical frame, mount
  xyz and axis agree with `configs/cameras_6.yaml`; ego left = road +d and the ego is in lane d = -1.75).
* Variation: `test_defaults_are_unvaried_and_calibration_is_yaml_rig`, `test_config_from_yaml_and_dict_defaults`,
  `test_variation_bounds_are_enforced` (6 cases), `test_variation_is_deterministic_for_a_seed`,
  `test_variation_ranges_respected_and_recorded` (ranges, extents follow scale, grounding under scale),
  `test_stored_calibration_equals_rendering_rig`, `test_invariants_hold_on_a_varied_scene`.
* Clearance (P26-A2, range [0.12, 0.30] with and without the other variations): `test_clearance_contact_bbox_bottom_and_sill`
  (wheel bottoms 0, bbox bottom 0, sill = drawn clearance), `test_clearance_extent_is_union_of_primitives`,
  `test_clearance_wheels_reach_above_sill` (wheel top >= sill, no primitive above the bbox top),
  `test_clearance_values_in_range_and_recorded`, `test_clearance_is_deterministic_for_a_seed`,
  `test_clearance_does_not_change_other_streams` (lighting, rig, poses, box centres, and the record fields other than
  the clearance are unchanged), `test_vehicle_stream_is_reproduced_without_clearance_draws` (stream `[seed, 3]`
  re-derived from the config, so a draw taken from it is caught), `test_clearance_alone_leaves_default_geometry_positions_unchanged`,
  `test_clearance_bounds_are_enforced` (4 cases), `test_clearance_config_parsing_and_default`,
  `test_default_output_is_byte_identical_to_pre_change_generator` (8 hashes of the default render and oracle, against
  the pre-change log; also with the explicit default `(0.3, 0.3)`).

On disk: `scripts/p26_sim_audit.py` runs the same families over every scene and frame of a dataset root, with all six
cameras, using only the dataset files. Its checks are `oracle_bbox_bottom_on_road`, `dimension_plausible`,
`ground_depth_on_road_plane`, `ground_depth_matches_ray_plane`, `sky_no_depth`, `vehicle_px_inside_oracle_box`,
`segmentation_inside_projection`, `vehicle_semantics_match_ids`, `tyre_contact_pixels_present` (a scene must show vehicle
pixels below 0.15 m in some frame), `extrinsics_orthonormal_rh`, `extrinsics_match_rig_yaml`, `ego_left_is_road_plus`.
Tolerances: ground z 0.01 m, depth 0.01 m + 0.2 %, box 0.02 m + 0.2 % of depth (float16 storage). Exit 0 = pass, 1 =
violation, 2 = load error.

## 6. Regression demonstration (test fails on old geometry)

Command (the pytest `pythonpath = ["src"]` setting overrides `PYTHONPATH`, so the baseline is selected with `-o`):

    PYTHONPATH=runs/baseline_p2/code/src .venv/bin/python -m pytest -q -s -o pythonpath=runs/baseline_p2/code/src tests/test_sim_invariants.py

Result: **26 failed, 16 passed** on the frozen generator (`docs/logs/p26_a_invariants_BASELINE_regression.log`). The
failures are the grounding and wheel tests, the extent-constant test, and the variation tests. The variation tests fail
there because the parameters do not exist. Example failure: `assert abs(bottom) <= 1e-6 ... bbox bottom z=0.300000`.
On the fixed generator: **42 passed** (`docs/logs/p26_a_invariants_new_generator.log`).

Audit on a freshly exported baseline dataset (`runs/p26/sim_audit/baseline_regen`, 1 scene x 5 frames): **FAIL, exit 1**,
35 oracle-bottom violations (7 actors x 5 frames) at 0.3000 m, and no vehicle pixel below 0.15 m
(`docs/logs/p26_a_audit_baseline_regen_expect_fail.log`).

## 7. Audit results (`scripts/p26_sim_audit.py`)

| Dataset | Command | Result | Exit | Log |
|---|---|---|---|---|
| fixed generator, 1 scene x 5 frames, default | `--generate-to runs/p26/sim_audit/new --scenes 1 --frames 5 --seed 1234` | PASS. 740 actor records checked (vehicles and statics), 3.8 M ground pixels, 107 k vehicle pixels, 4.46 % of vehicle pixels below 0.15 m | 0 | `docs/logs/p26_a_audit_new_generated.log`, `docs/logs/p26_a_audit_new_final.log` |
| fixed generator, varied (`--variation`), 1 scene x 5 frames | `--generate-to runs/p26/sim_audit/varied --variation --seed 7 --rig-tol-m 0.1 --rig-tol-deg 3` | PASS (rig tolerance widened to the jitter bounds) | 0 | `docs/logs/p26_a_audit_varied_generated.log` |
| frozen baseline, 1 scene x 5 frames | `PYTHONPATH=runs/baseline_p2/code/src ... --generate-to runs/p26/sim_audit/baseline_regen` | FAIL: 35 bottom violations, no tyre pixels | 1 | `docs/logs/p26_a_audit_baseline_regen_expect_fail.log` |
| legacy fixture (not regenerated) | `--root examples/fixture` | FAIL: 140 bottom violations (7 actors x 20 frames, all at 0.3000 m), no tyre pixels in 20 frames | 1 | `docs/logs/p26_a_audit_legacy_fixture.log` |
| fixed generator, varied with clearance [0.12, 0.30] (P26-A2), 1 scene x 5 frames | `--generate-to runs/p26/sim_audit/varied_clearance --scenes 1 --frames 5 --variation --clearance-range 0.12 0.30 --rig-tol-m 0.1 --rig-tol-deg 3` | PASS. 740 oracle checks, 125 532 vehicle pixels, 3.13 % of vehicle pixels below 0.15 m (this now includes sill pixels, see section 12) | 0 | `docs/logs/p26_a2_audit_varied_clearance.log` |

## 8. The sill still shows where tyres are hidden (decision: keep the physics, add clearance variation)

Lead decision (P26-A2): the physics is kept. The default body clearance stays 0.3 m, and per-vehicle clearance becomes a
recorded, seeded variation (`vehicle_clearance_range_m`, section 4, measurements in section 12). Option 1 below is not
taken. Options 2 and 3 are not implemented and remain open.

Fixing the wheels makes the oracle and the rendered geometry correct, and removes the bias where a tyre is visible.
It does not remove the bias for every column. The mask bottom at the sill is still road-visible below the 0.3 m body:

| Dataset (ground-plane depth from the lowest vehicle pixel) | columns | median signed rel. error |
|---|---|---|
| legacy fixture (all lowest pixels on the sill) | 11 462 | +0.335 |
| fixed generator, lowest pixel is a tyre contact (z < 0.15) | 924 of 2 460 | +0.010 |
| fixed generator, lowest pixel is the sill (0.15 <= z < 0.6) | 1 523 of 2 460 | +0.329 |

Source: `docs/logs/p26_a_mask_bottom_depth_bias.log` (the 5-frame fixed dataset in `runs/p26/sim_audit/new`).

**Lead amendment (P26 integration):** the table uses the ORACLE vehicle mask. The camera-only pipeline does not see the
tyre as the contact. Peer P26-B2 measured on `p26_tune` (80 frames; `docs/logs/p26_b2_veh_label_by_height.log`,
`docs/logs/p26_b2_diag_tune_p25cand.log`): vehicle pixels with GT height < 0.05 m are segmented OTHER_GROUND 77 % of the
time (OBSTACLE 20 %). The pipeline's vehicle contact pixel has GT height median 0.31 m (p10 0.19, p90 0.47). So the
"+0.010 at tyre columns" is an upper bound on what an oracle-mask contact could reach. It is NOT what the pipeline achieves.
The pipeline-level effect of the generator fix is in `runs/p26/bench/ablation/ablation_table.md`. The vehicle signed-bias
median goes from 0.407 to 0.338, diff -0.069 [-0.097, -0.033] (seed-paired, 4 scenes).

This follows from the physics: the road is visible through a 0.3 m gap at grazing angles. The estimate is roughly
c / (H_cam - c) for clearance c and camera height H_cam (c = 0.3 m with H = 1.2-1.4 m gives 0.27-0.33, matching the
measured 0.33). Options as written before the decision (option 1 NOT taken; options 2 and 3 open):

1. Lower `BODY_CLEARANCE_M` to a passenger-car value. It is one constant (the body follows it). My general knowledge is
   that sedans are roughly 0.15-0.2 m, but I did not verify this against a spec sheet. The bias estimate drops to about
   0.12-0.20 (c / (H - c) with c = 0.15-0.2 m and rig camera heights H = 1.2-1.4 m). It does not vanish.
2. Add a dark underbody proxy (a vehicle-labelled slab from road to sill). This matches the shadowed underside that real
   annotations include, and it makes the mask bottom the road contact. It changes the labels (underside becomes
   vehicle), so it is a convention choice.
3. Keep the physical labelling and provide tyre contact points in `OracleTargets` for evaluation. This is a schema change
   outside my scope.

The defect at source (floating body, no wheels, oracle bottom 0.3 m) is fixed. Options 2 and 3 are still open.

## 9. Existing test broken by the generator change (APPLIED in P26-A2)

`tests/test_dataset.py::test_renderer_geometry_reverse_check` fails: `frame 0 actor 2 front: 0.917 of pixels outside box`
(`assert frac > 0.99`; `docs/logs/p26_a_targeted_tests_final.log`). The test requires every vehicle pixel to lie inside
the body or cabin box, and wheel pixels lie outside it.

Applied in P26-A2 (`tests/test_dataset.py::test_renderer_geometry_reverse_check` only; margin 0.1 and the 0.99 threshold
unchanged; the forward-face test is unchanged). It passes now. The wheel centres come from the generator constants
(`WHEELBASE_M`, `TRACK_M`, `_WHEEL_C_Z`, `_WHEEL_H`). Wheel geometry does not depend on the clearance, so the module
constants are valid for the unvaried base dataset. The original proposal: add a wheel membership term to `frac`, with the four wheel
centres `(sx * S.WHEELBASE_M / 2, sy * S.TRACK_M / 2, S._WHEEL_C_Z)` (sx, sy = +-1) and half `S._WHEEL_H`, margin 0.1.
Verified in scratch (`docs/logs/p26_a_test_dataset_proposed_fix_check.log`, 3 frames of a scene from this generator):
the fraction inside body|cabin goes from 0.9463 to 1.0000 when the wheels are included. The forward-face test
(`test_renderer_geometry_forward_check`) still passes.

## 10. Test and audit results

| Command | Result | Log |
|---|---|---|
| P26-A2 targeted: `test_sim_invariants test_dataset test_coordinates test_projection test_calibration test_sync test_temporal test_no_oracle_leak test_schema` | 246 passed, 0 failed, 33 s, EXIT 0 | `docs/logs/p26_a2_targeted.log` |
| P26-A2 `test_sim_invariants.py` alone | 80 passed (42 existing + 38 clearance and stream tests) | `docs/logs/p26_a2_targeted.log` |
| `pytest tests/test_sim_invariants.py` (new generator) | 42 passed, about 7 s | `docs/logs/p26_a_invariants_new_generator.log` |
| same, frozen baseline (`-o pythonpath=runs/baseline_p2/code/src`) | 26 failed, 16 passed (expected) | `docs/logs/p26_a_invariants_BASELINE_regression.log` |
| targeted: `test_sim_invariants test_dataset test_coordinates test_projection test_calibration test_sync test_temporal test_no_oracle_leak test_schema` | 207 passed, 1 failed (`test_dataset::test_renderer_geometry_reverse_check`, section 9) | `docs/logs/p26_a_targeted_tests_final.log` |
| targeted before any change (6 files: dataset, coordinates, projection, calibration, sync, schema) | 133 passed | `docs/logs/p26_a_pre_baseline_tests.log` |

Synthetic-importing test files not run in the targeted set: `tests/test_server.py` and `tests/test_torch_models.py` (owned by
other Peers) and `tests/test_p26_ml_leak.py` (not in my list). `make smoke` was not run.

## 11. What remains unrealistic

* Sill visibility and the labelling convention (section 8).
* Wheels are boxes: square profile, no tyre tread or rim, no suspension, no steering.
* No shadows or ambient occlusion. The gap under a car shows bright road, not a dark shadow.
* Vehicles are two boxes (body and cabin) with no hood, trunk or taper. Sizes vary only by per-axis scale, and there are no
  vehicle classes (van, truck, motorbike).
* Ego body is not varied (fixed size, position and 0.3 m clearance). Rig jitter is independent per camera, not a single
  rigid offset.
* The per-vehicle clearance is not stored in the dataset. `export.py` writes no variation values and `ActorRecord` has
  no clearance field, so a consumer sees the clearance only through `variation_record()`, `SCENE_PARAMS.json`
  (`make_bench_scenes.py`) or `P26_GENERATION.json` (audit export). See section 12.
* Lighting variation is sun azimuth plus day ambient and diffuse scalars. There is no sun elevation or colour change and no
  night variation.
* Static world (buildings, poles, road) is shared by all cameras and is the same for every seed. Buildings are straight boxes.
* Depth on disk is float16 (about 3 mm at 5 m, about 30 mm at 120 m). The audit tolerances allow for this.
* The box convention (origin at the centre, full extent, bottom on the road) is internal and documented in the schema. I did
  not verify it against any CARLA version. A web search for the CARLA bounding-box convention was inconclusive, and CARLA's
  `extent` is documented as a half-size, so the conventions are not directly comparable.
* The fixture `examples/fixture` (and any data generated before this change) keeps the floating-box geometry. It is flagged
  by the audit. Do not use it as evidence for P26-type claims.

## 12. P26-A2: per-vehicle body clearance (applied)

Status: applied; the Lead's decision of section 8 (keep the physics, record the clearance as a variation).

### 12.1 Change

* `SyntheticConfig.vehicle_clearance_range_m`: default `(0.3, 0.3)` (= `BODY_CLEARANCE_M`), range `[0.10, 0.40]`
  (`CLEARANCE_BOUNDS_M`, validated in `__post_init__`, parsed from `variation:` by `from_dict/from_yaml`). Stream
  `[seed, 6]`, its own generator object. One uniform draw per moving and parked vehicle, always made (also for the
  default range), so the stream position does not depend on the range.
* `_VehicleSpec.clearance_m`; `_body_box_rel(clearance, sz)`; `_vehicle_template(scale, clearance)`; `_vehicle_items(...,
  clearance)`. `variation_record()` adds `config.vehicle_clearance_range_m` and a per-vehicle `clearance_m`.
* The clearance is the final sill height in metres after scaling. The unscaled sill is `clearance / sz`, so the rendered
  sill equals the drawn value (checked to 1e-6). The body top stays at road z = 1.0. The bbox stays
  `VEHICLE_EXTENT_M * scale` and its bottom stays at z = 0 (the box centre is at `CAR_CENTRE_Z_M * sz`, unchanged).

### 12.2 Design decisions

* Wheels are not changed. Wheel top = `2 * WHEEL_RADIUS_M * sz = 0.66 * sz` m, which is at least 0.528 m for the allowed
  scale (0.8) and above the largest clearance (0.40 m). The wheels therefore always overlap the sill, and no wheel radius
  scaling is needed.
* The ego keeps `BODY_CLEARANCE_M` (not drawn). Reasons: no existing variation group changes the ego (its scale and
  position are fixed); the rig cameras never render the ego body (section 11), so the mask-bottom diagnostic is unaffected;
  adding a draw for the ego would change the draw count of stream `[seed, 6]`. This can be revisited.
* `BODY_CLEARANCE_M` stays 0.3 m (option 1 of section 8 is not taken).

### 12.3 Byte identity of the default output

Hashes (`sha256` of bytes, dtype and shape) of every rendered array, before and after the change:
`docs/logs/p26_a2_default_digest_before.log` (pre-change generator) and `docs/logs/p26_a2_default_digest_after.log`.
They cover the test-size config (seeds 1234 and 7, 2 frames, 6 cameras, 2 teacher views, occupancy, all actor poses)
and one full-size default frame (rig 640 x 360, teacher 512 x 288, seed 1234). The 413 hashed lines are identical. The
pre-change hashes of 8 entries are also pinned in `test_default_output_is_byte_identical_to_pre_change_generator`.

### 12.4 Test evidence

| Command | Result | Log |
|---|---|---|
| `pytest tests/test_dataset.py::test_renderer_geometry_reverse_check` (after section 9 fix) | 1 passed | (in the targeted log) |
| Targeted set (9 files, the command of task 4) | 246 passed, 0 failed, EXIT 0 | `docs/logs/p26_a2_targeted.log` |

Before the change the same set gave 207 passed and 1 failed (the test now fixed). The 38 new tests are the clearance and
stream tests of `tests/test_sim_invariants.py` (section 5, Clearance).

### 12.5 Mutation checks (in a scratch copy of the repo, not in the repo)

* A: the sill ignores the drawn clearance (`spec.clearance_m` replaced by the default). 6 failures, all in
  `test_clearance_contact_bbox_bottom_and_sill`.
* B: the clearance is drawn from the vehicle stream `[seed, 3]` instead of `[seed, 6]`. The first version of the test
  set did NOT catch this (0 failures): it compared runs that both consume one draw, so the interleaving is invisible.
  `test_vehicle_stream_is_reproduced_without_clearance_draws` (which re-derives stream `[seed, 3]`) fails it in 3 of 3
  seeds. The unmutated copy passes (38 of 38 selected).

### 12.6 Audit (`scripts/p26_sim_audit.py`)

New flag `--clearance-range LO HI` (with `--generate-to`). Export and audit:
`--generate-to runs/p26/sim_audit/varied_clearance --scenes 1 --frames 5 --variation --clearance-range 0.12 0.30
--rig-tol-m 0.1 --rig-tol-deg 3` gives VERDICT PASS, EXIT 0, 0 violations in every check (log
`docs/logs/p26_a2_audit_varied_clearance.log`, JSON `runs/p26/sim_audit/varied_clearance_audit.json`). The drawn clearances
in `runs/p26/sim_audit/varied_clearance/P26_GENERATION.json` are 0.1804, 0.1412, 0.1566, 0.1381, 0.2480, 0.1456 m.

### 12.7 Mask-bottom depth bias by clearance

Diagnostic: `runs/p26/sim_audit/mask_bottom_bias.py` (a reconstruction; the original script is not in the repo). Its
definitions: for each camera and each column with vehicle pixels, use the lowest vehicle pixel, its GT depth, and the
ray's intersection with z = 0. The signed relative error is `(t_plane - d_gt) / d_gt`. Calibration: on
`runs/p26/sim_audit/new` it reproduces the logged medians (+0.291, p10 +0.006, p90 +0.349, tyre 924 / +0.010, above
sill 13 / +1.446). It gives 2458 columns against 2460 logged (the sill bucket is 1521 against 1523). The cause was not found.

| Clearance | Columns | Median (p10, p90) | z < 0.15 bucket (n, median) | 0.15 <= z < 0.6 bucket (n, median) | Source |
|---|---|---|---|---|---|
| 0.12 m | 2464 | +0.110 (+0.007, +0.133) | 2215, +0.108 (contains the sill, see below) | 239, +0.142 | `--by-clearance` log |
| 0.20 m | 2462 | +0.186 (+0.006, +0.219) | 831, +0.010 | 1621, +0.201 | `--by-clearance` log |
| 0.30 m (default) | 2458 | +0.291 (+0.006, +0.349) | 924, +0.010 | 1521, +0.329 | `--by-clearance` log; equals the stored `runs/p26/sim_audit/new` |
| 0.40 m | 2449 | +0.402 (+0.004, +0.513) | 1159, +0.011 | 1277, +0.484 | `--by-clearance` log |
| drawn in [0.12, 0.30] (varied export) | 2641 | +0.135 (+0.007, +0.169) | 1138, +0.016 | 1486, +0.148 | `docs/logs/p26_a2_mask_bottom_bias_varied_clearance.log` |

Logs: `docs/logs/p26_a2_mask_bottom_bias_by_clearance.log` (in-memory, full rig, 5 frames, seed 1234, depth cast to
float16 as on disk; the 0.30 row matches the stored dataset). Above-sill buckets (10 to 17 columns) are omitted.

Reading the table:

* The overall median grows with the clearance from +0.11 to +0.40. It fits `c / (H - c)` with the rig camera heights
  H = 1.2 to 1.4 m (section 8): predicted 0.11 to 0.14, 0.17 to 0.20, 0.27 to 0.33, 0.40 to 0.50 for c = 0.12, 0.20, 0.30,
  0.40 m. The measured medians lie in these bands.
* The clearance variation does NOT remove the bias. It makes the bias a per-vehicle function of a recorded parameter.
  At the smallest clearance the bias is about 0.11, which is still well above the 0.01 of tyre contacts.
* At c = 0.12 m the sill lies below the 0.15 m tyre threshold, so the z < 0.15 bucket is not tyre-only. The medians of the
  two buckets are therefore not comparable across clearances.

### 12.8 Audit caveat

`tyre_contact_pixels_present` (threshold `TYRE_Z_M` = 0.15 m) is weaker with the variation. In the varied export 3.13 % of
vehicle pixels are below 0.15 m (against 4.46 % for the default scene in section 7), and some of these are sill pixels of
the lower clearances. The check still passes, but it no longer isolates tyre contact. A per-vehicle threshold would fix it.
I did not change the check (it is not in the package).

### 12.9 Not verified

* The lower bound 0.10 m is validated but not rendered in any test or audit (the tests use 0.12 to 0.30 m).
* The ego clearance is not varied (decision 12.2). Night lighting is unchanged.
* The per-vehicle clearance is not in the dataset on disk (section 11). The bias table uses the in-memory simulator and the
  audit export, not a dataset written with per-actor clearance.
* No `make smoke` and no full test suite run; only the targeted set of the package.
* The digest hashes depend on this machine's numpy (2.2.6) and float evaluation order. They are checked on this machine only.
