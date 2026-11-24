# OpenRealityView architecture

## Coordinate conventions

These conventions apply to every package. The geometry foundation implements them in
`src/openrealityview/geometry/frames.py`, and they are verified by `tests/test_coordinates.py`.

**Frames**

| Frame | Axes | Notes |
|---|---|---|
| `world` | REP-103-like: X forward, Y left, Z up | right-handed, meters, radians |
| `ego` | REP-103-like: X forward, Y left, Z up | origin on the ground below the rear-axle centre (research default) |
| `camera optical` | OpenCV: X right, Y down, Z forward | Z is the optical axis; depth = Z (not ray length) |
| `virtual optical` | OpenCV, same as camera optical | the virtual viewpoint used for rendering |
| `camera body` | REP-103-like, +X = viewing direction | intermediate frame used only when defining mounts |

Right-handedness checks: `X x Y = Z` (ego), `x_right x y_down = z_forward` (optical).
`T_BODY_OPTICAL` (optical to body) has det +1 and maps optical Z to body +X, optical X to body -Y, and
optical Y to body -Z.

**Transforms**

* `T_a_b` is a 4x4 homogeneous matrix with `p_a = T_a_b @ p_b`. Example: `T_world_ego(t)` maps ego points to world,
  and `T_ego_cam[i]` (`= T_ego_body(mount) @ T_BODY_OPTICAL`) maps camera optical points to ego.
* `compose(T_a_b, T_b_c) = T_a_c`. `invert` is closed form (`[R^T, -R^T t]`), not a general matrix inverse.
* Rotations: `R = Rz(yaw) @ Ry(pitch) @ Rx(roll)` (ZYX intrinsic). Positive yaw turns left, positive pitch nose down,
  positive roll right side down. Angles are radians in code and degrees in YAML.
* Rotations are validated as orthonormal with det +1 (`check_se3`, `calibration.check_rig`).

**Projection**

* Pixels `(u, v)` = (column, row) with pixel centers at integer coordinates. Image area
  `u in [-0.5, W-0.5)`, `v in [-0.5, H-0.5)`. Default principal point `((W-1)/2, (H-1)/2)`.
* Pinhole: `q_c = z * inv(K) @ [u, v, 1]` and `p = K @ (q_c / z)`. Positive depth (`z > eps`) is required for
  validity. Distortion (OpenCV `k1, k2, p1, p2, k3`) is applied only on the real-data path.
* Virtual chase camera: `chase_camera_pose(T_world_ego, yaw_deg, pitch_deg, height_m, follow_distance_m)`.
  yaw 0 places the camera behind the ego, +90 on the left. pitch is the downward tilt. Returns `T_world_virtual`.

**Chain** (`geometry/projection.py::chain_pixels_to_virtual`)

```
q_c = z * inv(K_i) @ [u, v, 1]            camera pixel + z-depth -> optical point
q_e = T_ego_cam[i] @ q_c                  optical -> ego
q_w = T_world_ego(t) @ q_e                ego -> world
q_v = inv(T_world_virtual(t)) @ q_w       world -> virtual optical
p_v = project(K_virtual, q_v)             pinhole + positive-depth + bounds check
```

**Other rules**

* Camera mounts are data, not code. Every pose comes from `configs/cameras_6.yaml`.
* The BEV grid is in the ego frame, with row 0 at the front (+X) edge and col 0 on the left (+Y) edge
  (`geometry/warp.py::BevGridSpec`).
* Ego-motion compensation: `T_egot_egoprev = inv(T_world_ego_t) @ T_world_ego_prev` maps previous-ego points into the
  current ego frame. BEV warps use backward mapping with unknown cells marked explicitly.

## Pipeline

```
SyntheticSimulator.render(i) --(InferenceFrame)--------------------+       (OracleTargets) --> server/oracle_routes.py
ReplayInferenceLoader (rgb/, calibration, timestamp; refuses targets/) |                          (ORACLE_DEBUG only)
                                                                    v
perception/pipeline.py  CameraGeometryPipeline.process(frame)      (strictly causal; keeps previous frame only)
  segmentation.py  online road appearance (Lab Gaussian from ego-lane seed) + lane marks + planar photometric
                   consistency vs t-1 (ego-motion plane warp) + sky-above-horizon  -> road/ground/obstacle/sky/unknown
  depth.py         GroundContactDepthEstimator: ground -> IPM depth (FLAT_ROAD_ASSUMPTION); obstacles -> stixel
                   (bottom contact depth up the column) + photometric plane-sweep refinement. NaN = unknown
  multiview.py     lift to colored ego points; BEV drivable/obstacle evidence; occlusion-aware visibility
  tracks.py        BEV blobs; ego-compensated cell-shift velocity; tentative / static / dynamic
  temporal.py      warp_bev(relative_ego_transform) of log-odds state; only confirmed-static cells accumulate;
                   dynamic_occupancy is current-frame only; age_ms / unknown / source_cameras bitmask
  -> PerceptionOutput (perception/contracts.py)
rendering/geometry_view.py  z-buffered splat of camera-derived points into VirtualCameraParams (holes hatched)
rendering/neural_renderer.py NEURAL_UNTRAINED (random weights; BEV layers as input; no teacher input)
server/  FastAPI REST + WS (/api/v1) -> frontend/ (Three.js point cloud + BEV ground + tracks; server views)
```
Oracle data only enters through `perception/oracle_ablation.py` (injected and labeled ORACLE_DEBUG),
`scripts/evaluate.py` (metrics), and `server/oracle_routes.py` (red tab). P3/P4 learned models live in
`models/` and `training/`. They are gated and unexecuted (see RUN_APPROVAL.md).
