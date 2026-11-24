# Dataset and inference schema (version 0.1.0)

Status: implemented for the SYNTHETIC path (Work Package B, P1). Code:

* `src/openrealityview/datasets/schema.py` (inference contract, unchanged from P0)
* `src/openrealityview/datasets/oracle_schema.py` (oracle/teacher targets, unchanged from P0)
* `src/openrealityview/datasets/synthetic.py` (simulator: procedural world, ray-cast renderer)
* `src/openrealityview/datasets/export.py` (writer, deterministic manifest)
* `src/openrealityview/datasets/replay.py` (INFERENCE loader, camera-only)
* `src/openrealityview/datasets/oracle_loader.py` (ORACLE loader, separate module)
* `src/openrealityview/datasets/validate.py` (validators)
* `src/openrealityview/datasets/carla_adapter.py` (optional CARLA adapter, UNVERIFIED against a server)

> **The fixture is a SYNTHETIC ILLUSTRATION.** `examples/fixture/` is rendered from a procedural
> world by our own renderer. It is not real perception evidence, not a CARLA recording and not a
> camera-only result. Every fixture file set has `metadata.is_synthetic_fixture = true`, and the
> validator prints a `SYNTHETIC` info line for it.

## 1. Two strictly separate families

| Family | Models | Who may read it |
|---|---|---|
| INFERENCE (camera-only) | `Pose`, `CameraIntrinsics`, `CameraCalibration`, `RigCalibration`, `EgoState`, `CameraStamp`, `FrameTimestamp`, `SceneMetadata`, `InferenceFrame` | perception, geometry reconstruction, rendering (via `replay.py` only) |
| ORACLE / TEACHER / EVAL | `ActorRecord`, `OracleTargets` (+ `VirtualCameraPose` as a teacher pose) | ORACLE_DEBUG views, training supervision, offline evaluation (via `oracle_loader.py` only) |

Rules, all enforced by code and tests:

1. `replay.py` reads only `metadata.json`, `calibration.json`, `frames/<id>/timestamp.json` and
   `frames/<id>/rgb/*.jpg`. Every read goes through `guarded_read_bytes`, which raises
   `ForbiddenInferencePathError` for any path that `schema.is_forbidden_inference_path()` flags
   (tokens such as `targets/`, `virtual_rgb`, `actors`, `depth_gt`, `teacher`, `lidar`). The check is applied
   to the path relative to the scene directory, so an absolute path that happens to contain a token does not
   block a dataset.
2. `replay.py` does not import `oracle_loader`, `oracle_schema`, `export` or `synthetic`. A test parses the
   module's AST and fails if it references them.
3. `InferenceFrame` has fields `frame_id, timestamp, rig, images` only. Target virtual poses are not in
   `FrameTimestamp` (it rejects unknown keys). The loader drops oracle keys from `timestamp.json` if an older
   layout puts them there (recorded in `loader.dropped_oracle_keys`), and the validator reports them as an error
   (`ORACLE_KEY_IN_TIMESTAMP`).
4. The simulator returns `(InferenceFrame, OracleTargets)` as two objects that share no arrays (tested with
   `np.shares_memory`). The inference object has no reference to the oracle object.

## 2. Conventions

* Frames: ego and world are REP-103-like (X forward, Y left, Z up), meters, radians.
  Camera optical frame is OpenCV (X right, Y down, Z forward). The virtual camera uses the optical convention.
* Transform naming: `T_a_b` maps points expressed in frame `b` into frame `a` (`p_a = T_a_b @ p_b`).
  `Pose.name` documents the direction, e.g. `T_world_ego`, `T_ego_camera`, `T_world_actor`, `T_world_virtual`.
* Rotations: `R = Rz(yaw) @ Ry(pitch) @ Rx(roll)`. Yaw > 0 turns left, pitch > 0 nose down,
  roll > 0 right side down.
* Pixels `(u, v)` = (column, row), pixel centres at integers, principal point `((W-1)/2, (H-1)/2)`
  for FOV-derived intrinsics.
* `depth` = z-depth along the optical axis (not ray length). `NaN` = no valid surface (sky, or beyond
  `max_depth_m`).
* Frame directories are six-digit zero-padded (`000007`). `frame_id` equals the directory number.

## 3. Models (unchanged from P0 unless noted)

### 3.1 Calibration (`calibration.json`, `RigCalibration`)

```json
{
  "schema_version": "0.1.0",
  "axis_convention": "ego: x_forward,y_left,z_up; camera: opencv x_right,y_down,z_forward",
  "cameras": {
    "front": {"name": "front", "valid": true,
              "intrinsics": {"width": 640, "height": 360, "fx": 381.4, "fy": 381.4, "cx": 319.5, "cy": 179.5,
                             "distortion": {"k1": 0, "k2": 0, "p1": 0, "p2": 0, "k3": 0}},
              "T_ego_camera": {"name": "T_ego_camera", "T": [[...4x4...]]}}
  }
}
```

* Six required cameras `front, front_left, front_right, rear, rear_left, rear_right`; optional `side_left`,
  `side_right`. Other names are rejected.
* Written from `configs/cameras_6.yaml` (research-default geometry, NOT a measured vehicle).
* Sanity-checked on load with `geometry.calibration.check_rig` (validator code `CALIB_SANITY`).

### 3.2 Timing and ego (`frames/<id>/timestamp.json`, `FrameTimestamp`)

```json
{
  "schema_version": "0.1.0",
  "frame_id": 7,
  "sim_time_s": 0.7,
  "ego": {"T_world_ego": {"name": "T_world_ego", "T": [[...]]},
          "velocity_ego_mps": [9.8, 0.0, 0.0], "yaw_rate_rps": 0.033},
  "cameras": {"front": {"frame_id": 7, "capture_time_s": 0.7}, "...": "..."}
}
```

* Synchronized frame: every camera stamp has the frame's `frame_id` (`is_synchronized()`), and the capture-time
  spread is within tolerance (default 5 ms; `max_capture_skew_s()`). The synthetic simulator uses identical
  capture times for all six cameras.
* Target virtual poses are NOT in this file. They live in `targets/virtual_poses.json` (oracle side).
  This differs from the original layout sketch in the master spec, which put them in `timestamp.json`.

### 3.3 Scene metadata (`metadata.json`, `SceneMetadata`)

Fields: `schema_version, dataset_version, scene_id, split, weather, town, seed, generator, is_synthetic_fixture`.

* Synthetic writes `weather` = `clear` or `rain`; `town` = e.g. `synthetic_arc_r300`.
* **Lighting is not a `SceneMetadata` field** (the model forbids extra keys and this package does not own it).
  It is recorded inside `generator`, e.g. `openrealityview.datasets.synthetic/0.1.0 lighting=day`.
  Proposed follow-up: add `lighting: str` to `SceneMetadata` with a default (`SCHEMA CHANGE`, needs the
  foundation owner).

### 3.4 Virtual camera (`VirtualCameraPose`)

`pose_id, yaw_deg, pitch_deg, height_m, follow_distance_m, fov_h_deg, width, height, T_world_virtual`.
Used as a render REQUEST (UI) or as an ORACLE teacher pose. Teacher poses come from
`geometry.chase_camera_pose` and are jittered per frame within the limits
`height 5-9 m, pitch 10-80 deg, follow 6-25 m`.

### 3.5 Inference frame (`InferenceFrame`, in memory)

| Field | Type | Notes |
|---|---|---|
| `frame_id` | int | must equal `timestamp.frame_id` |
| `timestamp` | `FrameTimestamp` | sim time, per-camera stamps, ego state (`frame.ego`) |
| `rig` | `RigCalibration` | interprets the images |
| `images` | `dict[str, np.ndarray]` | `HxWx3 uint8` RGB per camera, sized per `rig` |

Disk replay returns JPEG-decoded images. The in-memory simulator returns the rendered arrays. Use
`export.jpeg_roundtrip(img, quality)` to compare the two (the sync tests check exact equality after round trip).

### 3.6 Oracle targets (`OracleTargets`, in memory, ORACLE_DEBUG only)

| Field | Meaning |
|---|---|
| `frame_id` | frame this belongs to |
| `actors` | `ActorRecord` list: ego, moving and parked vehicles, buildings, poles |
| `virtual_poses` | teacher `VirtualCameraPose` list (`tv00`, `tv01`, ...) |
| `virtual_rgb` | `pose_id -> HxWx3 uint8` teacher image (keys must match a pose) |
| `depth` | camera -> `(H,W) float32` z-depth, NaN = invalid (teacher depth for the six rig cameras only) |
| `semantic` | camera -> `(H,W) uint8` class ids (see table below) |
| `instance` | camera -> `(H,W) int32` instance ids: 0 = none/stuff, else `actor_id` |
| `occupancy` | `(2, rows, cols) uint8` BEV teacher grid, see below (channel-first) |
| `mode` | always `ORACLE_DEBUG` |

Semantic classes (`synthetic.SEMANTIC_CLASSES`): 0 unlabeled/sky, 1 road, 2 lane marking, 3 sidewalk,
4 building, 5 pole, 6 vehicle, 7 terrain, 8 curb.

Actor ids: ego = 1, vehicles 2..7 (moving 2..6, parked 7), buildings 1000+, poles 2000+.

### 3.7 View modes (`ViewMode`)

`SYNTHETIC_FIXTURE, ORACLE_DEBUG, CAMERA_GEOMETRY, NEURAL_UNTRAINED, NEURAL_PREDICTED`. Every visualization and
result must carry its label.

## 4. On-disk layout (as written by `export.py`)

```
examples/fixture/                       (dataset dir; name "fixture")
  manifest.json                         sha256 + byte size of every file, sorted, deterministic
  scenes/scene_0000/
    metadata.json                       SceneMetadata                                    [inference-safe]
    calibration.json                    RigCalibration                                   [inference-safe]
    .openrealityview_generated          marker: the writer may replace this directory only if present
    frames/000000/
      timestamp.json                    FrameTimestamp                                   [inference]
      rgb/<camera>.jpg                  six rig cameras, JPEG q=90, 640x360              [inference]
      targets/virtual_poses.json        VirtualCameraPose list                           [ORACLE]
      targets/virtual_rgb/<pose_id>.jpg teacher views, 512x288, JPEG q=90                [ORACLE]
      targets/depth/<camera>.npz        key "depth": float16 (H,W), NaN invalid, deflate  [ORACLE]
      targets/semantic/<camera>.png     uint8 class ids (lossless PNG)                   [ORACLE]
      targets/instance/<camera>.png     uint16 instance ids (lossless PNG)               [ORACLE]
      targets/actors.json               ActorRecord list                                 [ORACLE]
      targets/occupancy.npz             keys "grid" uint8 (2,rows,cols), "extent" [x_min,x_max,y_min,y_max,res]  [ORACLE]
    frames/000001/ ... frames/000019/
```

Notes on the choices (all deliberate, all documented here):

* **Depth precision.** `float16` (spec-allowed). Quantization is 0.0156 m for 16-32 m, 0.031 m for 32-64 m and
  0.0625 m for 64-120 m. Tests use a 0.1 m tolerance. Depth is stored only for the six rig cameras, not for
  teacher views.
* **Determinism.** JSON uses sorted keys. `.npz` is written with a fixed zip timestamp (1980-01-01), because
  `np.savez` stamps the current time and would change hashes between runs. Re-running the generator with the same
  arguments gives byte-identical files (verified: manifest hash unchanged).
* **Occupancy channels.** Channel 0 is the occupancy class (0 free, 1 static obstacle, 2 dynamic obstacle; footprint
  only, flat). Channel 1 is the drivable mask (|d| <= 9 m road). Default BEV = `configs/bev.yaml`
  (60 m x 40 m at 0.25 m, 240 x 160, ego frame).
* **Size.** The 20-frame fixture is about 15 MB (see section 8), under the 30 MB target.

## 5. Manifest (`manifest.json`)

```json
{"schema_version": "0.1.0", "dataset_name": "fixture", "dataset_version": "0.1.0",
 "hash_algorithm": "sha256", "file_count": 623, "total_bytes": 15000000,
 "files": {"scenes/scene_0000/metadata.json": {"sha256": "...", "bytes": 512}, "...": {}}}
```

The manifest covers every file under the dataset directory except itself. `validate.verify_manifest` checks
existence, size and sha256 of each entry, and reports any file on disk that is not listed (`UNLISTED_FILE`).

## 6. Validation (`scripts/check_dataset.py`)

```
.venv/bin/python scripts/check_dataset.py examples/fixture          # exit 0 = PASS, 1 = FAIL, 2 = usage
.venv/bin/python scripts/check_dataset.py DATA=examples/fixture --json
```

Checks (error codes in parentheses):

* layout and names: six-digit frame directories; metadata and calibration parse (`SCHEMA`, `BAD_JSON`,
  `LAYOUT`, `NO_SCENES`)
* completeness: each rig camera has a decodable RGB JPEG at the calibrated size (`MISSING_FILE`,
  `UNDECODABLE`, `IMAGE_SIZE_MISMATCH`), required cameras present in calibration (`MISSING_CAMERA`)
* synchronization: `frame_id` of directory == `timestamp.frame_id` == every camera stamp
  (`FRAME_ID_DIR_MISMATCH`, `FRAME_ID_MISMATCH`, `MISSING_STAMP`); capture skew <= tolerance (`CAPTURE_SKEW`);
  sim time and frame id strictly increase (`NON_MONOTONIC_TIME`, `NON_MONOTONIC_ID`)
* oracle leakage: no target keys in `timestamp.json` (`ORACLE_KEY_IN_TIMESTAMP`)
* targets (default on; `--no-targets` for inference-only data): teacher views, depth, semantic, instance, actors,
  occupancy present and decodable (`MISSING_FILE`, `UNDECODABLE`, `SCHEMA`)
* calibration sanity: `geometry.calibration.check_rig` (`CALIB_SANITY`)
* manifest: existence, size, sha256 (`HASH_MISMATCH`, `MANIFEST_MISSING`, `UNLISTED_FILE`)
* split leakage: the same `scene_id` or the same `seed` in two splits (`SPLIT_LEAKAGE`)

## 7. Synthetic generator (`synthetic.py`)

* World: a gently curved road (arc radius 300 m, left curve; `radius_m: null` gives a straight road), two lanes per
  direction (3.5 m), dashed centre and lane markings, solid edges, a curb strip, sidewalks with joints, terrain
  beyond, buildings on both sides, poles every 30 m.
* Actors: ego at 8.5-11.5 m/s (sinusoidal around 10 m/s), 5 moving vehicles (3 same-direction at 6, 8, 12.5 m/s,
  2 oncoming at 9 and 11 m/s), 1 parked car on the right shoulder. Distinct colours from a seeded palette.
* Rendering: vectorized per-pixel ray casting. Analytic ground plane z = 0. Oriented boxes via the slab test,
  with a per-primitive pixel bounding box for culling. The nearest hit wins. Lambert shading with a fixed sun
  direction (day) or dim ambient plus a headlight glow in front of the ego (night). Gaussian noise (std 2/255).
  Rain is a label plus slight desaturation and distance fog.
* Determinism: frame `k` depends only on `(seed, k)`. Random access and playback give the same result.
* Teacher views: `n_views` (2-4, default 3) per frame, rendered with the same world, including the ego body.

Vehicle geometry and oracle convention (P26; `docs/P26_SIM_FIDELITY.md`):

* Each vehicle and the ego vehicle are a body box, a cabin box and four wheel boxes (SEM_VEHICLE, the vehicle's
  instance id). The wheels touch the road (bottom z = 0). The body sill is 0.3 m above the road by default
  (`BODY_CLEARANCE_M`). Moving and parked vehicles draw their own sill clearance when `vehicle_clearance_range_m` is set
  (P26-A2); the ego keeps 0.3 m. The wheel tops (0.66 m x scale) are always above the sill.
* Oracle `ActorRecord`: origin at the BOX CENTRE, `extent_m` is the full size, centre height = extent_z / 2. For
  vehicles the box is 4.6 x 1.9 x 1.6 m, so its bottom is the road (z = 0): the box runs from the road to the roof,
  wheels included. Before P26 the centre was at 1.1 m (bottom at 0.3 m, floating); legacy data in `examples/fixture`
  keeps that.
* Ego frame: origin = ground point below the rear axle; rear wheel centres at ego x = 0, front at x = 2.7 m.
* Optional per-scene variation (`SyntheticConfig`, defaults reproduce the unvaried scene): `vehicle_scale_range`,
  `vehicle_s_jitter_m`, `vehicle_lateral_jitter_m`, `sun_azimuth_jitter_deg`, `ambient_scale_range`,
  `diffuse_scale_range`, `rig_rotation_jitter_deg`, `rig_translation_jitter_m`, `vehicle_clearance_range_m` (default
  `(0.3, 0.3)`, allowed `[0.10, 0.40]`, seeded stream `[seed, 6]`). The rig jitter is applied before
  `calibration.json` is written, so the stored calibration is the rig the images were rendered with. The variation values
  are NOT written to the dataset; they are in `variation_record()` and in the caller's own scene-parameter file.

Known limitations of the renderer (apply to every fixture claim):

* No shadows, no ambient occlusion, flat ground only. Wheels are boxes, not cylinders, and there is no tyre tread.
* The body's 0.3 m sill is above the road. Where the tyres are hidden (typically far vehicles seen at grazing angles),
  the lowest vehicle pixel sits at the sill and the road shows through the gap. Only a fraction of vehicle pixels are
  tyre contacts (about 4 % below 0.15 m in `runs/p26/sim_audit/new`). A mask bottom is therefore NOT the contact
  point, and ground-plane depth from the mask bottom is biased far for those columns. The median signed relative error
  of that depth grows with the sill height: about +0.11 at 0.12 m, +0.29 at 0.30 m (default), +0.40 at 0.40 m
  (`docs/P26_SIM_FIDELITY.md` section 12.7). Clearance variation makes this a per-vehicle parameter; it does not remove it.
* Rig cameras do not render the ego body (it is excluded from its own cameras, so it does not block them).
* Buildings are straight boxes placed in road coordinates; on the arc they deviate by at most about 0.15 m.
* Rain and night are cosmetic approximations, not physical models.
* Occupancy is a 2D footprint, not a voxel or height-aware grid.

## 8. Measured fixture numbers (this machine: 16 threads, 15 GB RAM, RTX 3050 present but not used)

Commands and results are recorded in `docs/STATUS.md` when that file exists; the values below come from
`scripts/generate_fixture.py` and `du`.

* `generate_fixture.py` wall clock: 40.0 s for 20 frames (about 2.0 s per frame, all six cameras plus three teacher
  views plus targets). Target was under 60 s.
* Size: `du -sh examples/fixture` gives about 15 MB (JPEG about 7.3 MB, depth npz about 4.2 MB, semantic and
  instance PNG about 1.7 MB, JSON and manifest the rest). Target was under 30 MB.
* The run is multi-threaded (`user` time about 3.4 min for 40 s wall clock), so single-core time is higher.

## 9. CARLA adapter status (`carla_adapter.py`, `configs/carla.yaml`, `scripts/collect_carla.py`)

**UNVERIFIED.** No `carla` Python module and no CARLA server are installed or running here. Nothing was installed.
What is implemented and tested with a fake `carla` module (`tests/test_carla_adapter.py`):

* `import_carla()` imports lazily and raises `CarlaUnavailableError` when the module is missing.
* `check_versions(module, client, pin)`: the module, the client and the server must match the pin (prefix match
  at patch level only), and the server must equal the client. `SUPPORTED_CARLA_VERSIONS = ("1.0", "0.9.16")` is
  taken from the spec and was NOT verified against any release. The CARLA documentation was checked for the
  `Rotation` class and gives UE Z-up left-handed axes and degree units, but no sign formulas for roll.
* `synchronous_mode(world, dt, traffic_manager=...)`: captures the original settings before changing anything,
  applies synchronous mode with the fixed step, and restores the original settings in `finally`, including when the
  body raises or applying the new settings fails.
* `BoundedSensorQueue` with timeouts, counted overflows, and frame gating. `collect_synchronized_tick` rejects the
  tick if any sensor's frame id differs. Stale frames are discarded.
* Coordinate conversion: UE `(x, y, z)` (x fwd, y right, z up, left-handed, degrees; yaw positive turns right,
  pitch positive nose-up) to internal `(x, -y, z)`. Rotations are built as `[M f, -M r, M u]` with
  `M = diag(1,-1,1)`, which is proper and right-handed. Tests check handedness, the yaw and pitch signs, round trips,
  and `BGRA -> RGB`.
* **Roll sign is an assumption** (`UE roll > 0 lowers the right side`, from UE's `FRotationMatrix` form). It must
  be checked against a live server before any real-data use.

`scripts/collect_carla.py` exit codes: `3` module missing; `4` server unreachable or version pin mismatch;
`5` server and versions verified but the scenario/collection loop is NOT implemented in this revision (nothing is
collected). `0` is not reachable yet.

## 10. Known gaps

* No CARLA collection loop (see section 9). Real-data claims are impossible until one exists and is verified.
* `SceneMetadata` has no `lighting` field (recorded in `generator` for now).
* Teacher views carry RGB only; no teacher depth, semantic or instance for them.
* Validator does not check the BEV grid against `configs/bev.yaml` (it checks only that `grid` is 3-D with two
  channels); the extent is stored in each occupancy file.
* Layout is not versioned beyond `schema_version` and `dataset_version` in the manifest.

---

## 11. P3-G0 additions (optional, backward compatible; SYNTHETIC_BENCH)

Appended by P3-G0. Sections 1-10 are unchanged. Every addition is optional. Datasets written before P3-G0 (fixture, p25, p26) contain none of them and still validate unchanged (`tests/test_p3g0_schema_compat.py`, `check_dataset`).

**Actor fields (`ActorRecord`, `targets/actors.json`).**

* `body_clearance_m` (float, [0, 1] m, optional): sill height of the vehicle body above the road, vehicles only.
* `parts` (list of `ActorPart`, optional): sub-boxes in the ACTOR frame (origin = whole-box centre): one `body`, one `cabin` and four `wheel` entries. Each has `centre_actor_m` and `extent_m` (full size). The writer omits both keys when they are unset, so old JSON bytes are unchanged.
* `extent_m` keeps its meaning: the WHOLE-VEHICLE box, road to roof, wheels included. Wheels touch the road (bottom at z = -extent_z/2 in the actor frame). The body box is not the whole-vehicle box, since its bottom is the sill.

This separates the three geometries the P2.6 report conflated:

| geometry | where | meaning |
|---|---|---|
| whole-vehicle bounding box | `extent_m`, `T_world_actor` | road to roof (bottom = road) |
| body | `parts[part=body]` | sill to body top |
| cabin | `parts[part=cabin]` | glass house |
| wheels | `parts[part=wheel]` x4 | tyres, bottom = road |

**Per-pixel part map (`OracleTargets.part`).** `targets/part/<camera>.png` (uint8, same shape as `semantic`), codes in `oracle_schema.PART_*`: 0 not a vehicle part, 1 body, 2 cabin, 3 wheel. It is written only when the generator flag `SyntheticConfig.export_part_geometry` is true (`export: {part_geometry: true}` in a YAML config). Every vehicle-labelled pixel has a part code and no other pixel does (`test_part_flag_leaves_every_pixel_unchanged_and_codes_match_semantics`). The flag changes NO RGB, depth, semantic or instance values (checked on the same frames, with the flag on and off).

**Validator (`validate.py`).** New optional checks, active only when the fields or the directory exist: `PART_COUNT`, `PART_OUTSIDE_BBOX`, `WHEEL_NOT_ON_ROAD` and `CLEARANCE_MISMATCH` (tolerance 1e-4 m) for actors, and `MISSING_FILE`, `UNDECODABLE`, `SCHEMA` for part maps (decodable, same shape as semantic, codes <= 3).

**Loader.** `oracle_loader.py` does NOT yet read `targets/part/` (it is outside the P3-G0 owned file list; SCOPE_CHANGE_REQUEST in the P3-G0 report). The wheel audit reads the part PNGs directly.

**Frozen generator for P3.** `runs/p3g0/frozen/p3_gen/src` (tree `c90536c6...`). It includes the part export. Its `models/lss_bev.py` predates a later model-peer edit to the working tree; the generator does not import `models/`.

**Split access.** `src/openrealityview/datasets/p3_splits.py` reads manifests only. Its API is in its docstring. Holdout and NOT_PRISTINE data are refused for every purpose except the token-guarded `final_eval` for the holdout.

**Known data conditions.** Ego footprints are class 0 in the rig occupancy, because the rig occupancy excludes the ego body by design. Other vehicles are occupied (class 1 or 2). The drivable mask is purely geometric (|d| <= 9 m), so it also covers vehicle footprints. Both facts are measured in `docs/P3G0_WHEEL_ROAD_AUDIT.md`.
