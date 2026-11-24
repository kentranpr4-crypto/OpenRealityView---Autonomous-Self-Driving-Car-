# CLAUDE CODE MASTER PROMPT — OPENREALITYVIEW

Copy this entire prompt into Claude Code in a NEW project directory.

## Role and goal
You are the Principal Engineer and Research Lead for an independent, reproducible autonomous-driving perception and neural-rendering research project named **OpenRealityView**. IMPLEMENT a working project, not a slide deck, speculative README or UI-only mockup.

**Goal:** From 6 surround-view RGB cameras mounted on an ego vehicle, synchronized timestamps, intrinsic/extrinsic calibration, and ego poses (localization), infer a temporally consistent world representation and synthesize a view from a virtual elevated camera looking at traffic. Show the predicted world and synthesized view in a browser. This is an independent academic analogue inspired by the public Tesla Reality View capability, NOT the Tesla model, code or training process.

The motivating image is a Tesla FSD v15 Reality View dashboard with a realistic virtual overhead perspective. Tesla's Nov 21–22, 2026 public statements describe a generative visualization, a shared Universal Vision Encoder (UVE), and a separate roughly 1B-parameter diffusion/conditional-mean-flow rendering pathway conditioned on recent UVE features and previously generated imagery. The exact graph, training data, losses and model weights are not public; DO NOT invent them or claim exact replication. On our resources we will build an experimentally verifiable SMALL approximation.

**Critical distinction:** A 3D object visualizer assembled from CARLA ground-truth actors is NOT a camera-only reconstruction. A Three.js/Unreal render is NOT an end-to-end generative renderer. We will ship clearly labeled, separate modes: ORACLE_DEBUG (ground truth for debugging, NOT eligible for camera-only claims); CAMERA_GEOMETRY (RGB + estimated depth/segmentation + calibration + temporal fusion); and NEURAL_VIEW (a learned novel-view generator). Never silently combine these modes or leak oracle information into inference.

## Sources to inspect and cite in docs/RESEARCH.md
1. Tesla FSD v15 release note: https://www.notateslaapp.com/software-updates/version/2026.38.6.11/release-notes
2. Contemporary technical report of Musk's Nov 22 details: https://eletric-vehicles.com/tesla/tesla-cars-to-stay-on-ai4-chip-as-ai5-goes-to-optimus-musk-says/
3. Tesla virtual-camera patent US20230057509A1 (historical foundation, NOT proof of v15 architecture): https://patents.google.com/patent/US20230057509A1/en
4. CARLA 1.0 release (Nov 17 2026): https://carla.org/2026/11/17/release-1.0/
5. CARLA APIs/sensors: https://carla.readthedocs.io/en/latest/ref_sensors/
6. NVIDIA Lift-Splat-Shoot: https://github.com/nv-tlabs/lift-splat-shoot
7. BEVFormer: https://github.com/fundamentalvision/BEVFormer
8. GaussianFormer semantic 3D occupancy: https://github.com/huang-yh/GaussianFormer
9. Street Gaussians (dynamic urban novel-view synthesis): https://github.com/zju3dv/street_gaussians
10. SplatAD CVPR 2025 (neural renderer, camera+LiDAR research reference, not a camera-only solution out of the box): https://github.com/carlinds/splatad
11. nuScenes (six real cameras, LiDAR may be used for SUPERVISION ONLY): https://www.nuscenes.org/
Do not blindly copy existing repositories or their model dependency stacks. Check licenses before reuse. Maintain the provenance of each factual statement and architectural choice.

## Available compute and practical constraints
- Development workstation may be Ubuntu 22.04 with GeForce RTX 3050 Laptop 4 GB; DO NOT assume an 8+ GB GPU or a working CARLA installation.
- CARLA 1.0 is the newest verified release as of Nov 23, 2026, using UE5.8, and is very demanding. Use an OPTIONAL simulator adapter for CARLA 1.0; support CARLA 0.9.16 or another installed compatible release only after verifying its Python API and server match. Pin server/client versions; NEVER install unpinned latest `carla` against an older server.
- Default `synthetic` and `replay` modes MUST run locally without CARLA, GPU, external model downloads or internet.
- No major model training, GPU reservation/usage, large dataset download, host software install, or costly operation without explicit user authorization. Stop at `AWAITING_GPU_APPROVAL` and prepare exact training commands/config/budget first.
- Do not push to GitHub or alter external repos unless explicitly approved.
- Python 3.10+, PyTorch optional, NumPy, OpenCV, Pydantic, FastAPI, pytest; lightweight React+TypeScript+Three.js/Vite frontend if Node is available. No mandatory CUDA extension in core tests.
- Keep all external downloads optional and documented. Do not pretend a pretrained checkpoint exists.

## Architecture and sensor contract
We require these 6 ego-vehicle cameras: `front`, `front_left`, `front_right`, `rear`, `rear_left`, `rear_right`; allow optional `side_left` and `side_right`. Define their poses and fields of view explicitly in a YAML calibration file rather than hardcoding them in geometry modules. Initial sample camera size: 640x360 RGB, 10 Hz capture; target synthesized view: 512x288, camera height ~5–9 m above/behind ego (CONFIGURABLE). Configuration values are proposed research defaults, not Tesla facts.

Set the INTERNAL coordinate convention to ego REP-103-like coordinates: X forward, Y left, Z up; meters, right-handed, radians internally. Explicitly convert CARLA's coordinate conventions at the boundary. Define `T_world_ego(t)`, `T_ego_camera[i]`, `K[i]`, and `T_world_virtual(t)`. Add frame / time IDs, image dimensions, distortion coefficients, poses, and validity flags. A transform name MUST specify direction (point in source frame -> target frame).

Mathematical core to implement and unit-test:
```
q_c = z * inv(K_i) @ [u, v, 1]
q_e = R_ego_cam[i] @ q_c + t_ego_cam[i]
q_w = R_world_ego(t) @ q_e + t_world_ego(t)
q_v = R_virtual_world(t) @ (q_w - t_world_virtual(t))
p_v = project(K_virtual @ q_v)
```
Adapt signs according to validated frame conventions; positive depths and occlusions are mandatory. Project/reproject synthetic landmarks and generate diagnostic plots. For BEV from camera rays, use a depth distribution or predicted per-pixel depth, NOT a bare homography for all 3D geometry. Ground-plane IPM is a fast baseline and MUST be labeled as limited to flat-road assumptions.

Pipeline:
```
Six RGB streams + K/T + ego pose
       | --> calibrated, synchronized image features
       | --> estimated depth / semantic evidence
       v
multi-view lifting + common 3D / BEV coordinates
       v
spatial + ego-motion-compensated temporal fusion (T=4–8)
       + --> drivable-area/road/lanes + dynamic tracks + occupancy/visibility/confidence
       + --> CAMERA_GEOMETRY view: z-buffered multi-view textured geometry
       + --> NEURAL_VIEW: predicted scene/BEV features, virtual camera pose,
             previous generated image/state -> lightweight learned video/image renderer
       v
streaming browser UI with virtual camera and inspectable evidence
```
- Static and dynamic scene components must be separately maintained; don't smear moving cars through temporal fusion.
- For unobserved, occluded, and extrapolated surfaces record `visibility`, `confidence`, `age_ms`, and `source_camera_ids`; an aesthetically plausible image cannot be treated as evidence of a true observed surface.
- At inference, ego pose/velocity from localization is allowed; oracle actor boxes, segmentation, overhead RGB, depth, LiDAR, collision shapes, road semantic map and their derivatives are FORBIDDEN unless explicitly in a labeled `oracle_debug` mode.
- The virtual viewpoint must change continuously as user changes height, yaw, pitch and follow distance. Test at multiple viewpoints; never pre-render a fixed camera view and falsely claim arbitrary novel-view synthesis.

## Data contract
Create `data/schema.py`, `docs/DATASET_SCHEMA.md` and dataset validators. Suggested structure:
```
datasets/<name>/scenes/<scene_id>/
  metadata.json                  # dataset version, split, weather, town, seed
  calibration.json               # camera intrinsics/extrinsics/distortion; axis convention
  frames/<frame_id>/
    timestamp.json               # sim time, frame id, ego pose, velocity, target virtual poses
    rgb/<camera_name>.jpg        # six cameras
    targets/virtual_rgb/<pose_id>.jpg  # MULTIPLE target virtual poses, training/evaluation ONLY
    targets/depth/*.npy          # supervised teacher ONLY
    targets/semantic/*.png       # supervised teacher ONLY
    targets/instance/*.png       # supervised teacher ONLY
    targets/actors.json          # oracle/debug/evaluation ONLY
    targets/occupancy.npz        # teacher ONLY
```
Data collection via CARLA (optional): synchronous simulation with fixed delta time, all images from EXACT same `frame` id, bounded queues and timeouts, deterministic seed, vehicle with dynamic traffic, night and daytime, clear and rain. Capture a virtual teacher camera at configurable pose. Save 6 RGB camera images, calibration, ego motion, and multiple target virtual RGB viewpoints per selected time (e.g., 2–4 sampled heights, pitches and azimuths, with precise camera-pose metadata); depth/semantic/instance/actor signals for training targets and validation only. This view diversity is essential for training a view-conditioned network instead of a fixed overhead screenshot generator. Record geometry/visibility masks. Do not read the teacher view or oracle actors in the production inference data loader. Implement `scripts/check_dataset.py` with frame completeness, timestamp skew, calibration sanity, missing cameras, no split leakage, hashes/manifest.

Make a small procedural fixture dataset so tests and a 20-frame animated demo can run WITHOUT a CARLA server or external assets. Clearly state fixture is synthetic illustration, not real perception evidence.

## Implementation phases and strict gates
PHASE P0 — audit and bootstrap:
- Inspect working directory, software versions, GPU memory, CARLA process and installed assets without modifying global software.
- Create repo, README, pyproject, optional frontend, `.env.example`, Makefile, CI smoke tests, configs, AGENTS.md, `docs/DECISIONS.md`, `docs/RESEARCH.md` with source URLs and known limits.
- Build pure-function geometry library + numerical tests. Provide one command `make smoke` and `make demo-synthetic`.
- Do not advance unless P0 tests pass. Provide status `P0_PASS` with exact commands/results.

PHASE P1 — synchronized datasets:
- Implement file schema, synthetic scene generator with moving cars, six camera projections and independent teacher virtual viewpoint, exporters, viewer and validators.
- Implement optional CARLA adapter with `--carla-version` and safe version check; avoid hard dependency and huge automatic downloads. Add `make collect` only for a verified server.
- Unit tests prove exact frame agreement across all 6 feeds and robust cleanup/restoration of CARLA synchronous-mode settings even upon exceptions.
- Minimum demo: 20 consecutive frames plus all 6 camera tiles and one teacher frame in clearly labeled debug tab.

PHASE P2 — camera-only geometric baseline:
- Implement ground-plane inverse perspective mapping for drivable surface + explicit coverage mask.
- Implement a separate depth-based unprojection and z-buffer projection pipeline; plug in predicted depth interface (start with deterministic geometric fixture and/or approved lightweight checkpoint). Oracle depth only in a labeled ablation/debug path.
- Build temporally fused BEV grid (resolution/range configurable, e.g. 0.25 m cells over 60 m X by 40 m Y) with timestamps, dynamic-vs-static updates, occupancy confidence and unknown/visible masks.
- Implement projected RGB 3D points/mesh with hole masks and a moving 3D virtual camera in Three.js. Require evidence from input cameras, not oracle boxes. Wire end-to-end replay mode to UI.
- Add numeric tests: known 3D landmark reprojection error < 1 pixel on controlled fixture, correct camera handedness, correct sync frame ids, correct ego-motion warp, no past/future input leakage, correct z-buffer occlusion, and meaningful unknown-region masks.

PHASE P3 — learned BEV/temporal evidence (ONLY AFTER USER APPROVAL FOR GPU TRAINING):
- Implement efficient multi-camera lift-splat features inspired by LSS, with a small image backbone, depth-bin probabilities and BEV decoder; use 4–8 frames with ego-warp and a small ConvGRU/temporal attention block.
- Auxiliary outputs: drivable occupancy, dynamic object occupancy, semantic occupancy and uncertainty. CARLA depth/semantic can supervise training only.
- Do not claim pre-trained performance until a reproducible checkpoint and held-out evaluation exist. Provide a minimal CPU forward pass with random weights and clear label `untrained`.

PHASE P4 — closer to Tesla-style generative view (ONLY AFTER USER APPROVAL FOR GPU TRAINING):
- First implement a lightweight *conditional recurrent novel-view U-Net* that takes predicted BEV features, 6-view encoded features, virtual-camera pose, visibility mask, and the prior synthesized view to predict current virtual-view RGB. Use teacher images at varied virtual viewpoints to supervise. Do not copy pixels from teacher at inference.
- Optional advanced experiment: latent conditional flow matching / mean-flow-style generator with an image VAE and small temporal transformer. Condition on same camera features plus previous generated image after corruption/noising. Use robust classifier-free guidance only if justified. This is a research approximation, NOT the proprietary Tesla architecture.
- Avoid training a 1B-parameter model from scratch on 4GB VRAM. Estimate parameters, storage, VRAM, throughput, GPU hours and inference latency before requesting GPU approval.
- Train with image reconstruction, optional structural SSIM/perceptual, temporal consistency, view reprojection/epipolar or geometry-aware losses, and visibility-aware masks. Ablate: single-camera vs six-camera; no-time vs temporal; camera-only vs oracle; feed-forward vs autoregressive; static vs moving traffic; different virtual viewpoints.

PHASE P5 — evaluation and polished demo:
- Splits by scene/route/seed, not random correlated frames. Prefer held-out town/time-of-day/weather/traffic combinations for generalization claims.
- Evaluate BEV occupancy IoU/mIoU, 3D center errors if 3D boxes predicted, calibration reprojection pixels, novel-view PSNR/SSIM and optionally LPIPS, temporal flicker/warping consistency, latency p50/p95, peak VRAM, FPS, coverage/unknown ratio.
- Plots and qualitative videos must place `6 RGB cameras | Oracle virtual target | Geometry estimate | Neural predicted view | Error/coverage` side by side with labels.
- Provide explicit FAIL or UNVERIFIED status if a metric, checkpoint, or dataset is missing; never fill in fake scores.

## Browser demo UI contract
- Main panel: elevated virtual camera (track ego by default) with adjustable yaw, pitch, zoom/height, orbit, follow mode, playback pause/speed; annotate vehicles/lanes and route only when predicted/legitimate input is available.
- Camera mosaic: six named cameras with frame time and calibration status.
- Secondary panels: 2D occupancy/semantic BEV, depth/visibility/confidence, predicted tracks, source camera contributions, FPS/latency, dataset/scene/weather metadata, observed-vs-inferred legend.
- Tab/toggle MUST show `SYNTHETIC_FIXTURE`, `ORACLE_DEBUG`, `CAMERA_GEOMETRY`, `NEURAL_UNTRAINED` or `NEURAL_PREDICTED` prominently as appropriate. No mislabeling.
- Performance: UI responsiveness target >= 20 interactive FPS for cached geometry on supported development hardware (measure actual and report), model inference measured separately. No fabricated real-time promise.
- Minimal attractive dark dashboard inspired by general ADAS research displays; do NOT copy Tesla logos or proprietary branded screens.
- API versioned events with Pydantic schemas; REST status and scene metadata plus WebSocket binary/compressed frames with bounded buffering/backpressure. Avoid embedding enormous raw images in JSON.

## Suggested folder structure (adapt if necessary)
```
openrealityview/
  README.md  AGENTS.md  Makefile  pyproject.toml
  configs/{demo.yaml,cameras_6.yaml,carla.yaml,bev.yaml,renderer.yaml}
  src/openrealityview/
    geometry/{frames.py,projection.py,calibration.py,ipm.py,warp.py,zbuffer.py}
    datasets/{schema.py,validate.py,synthetic.py,replay.py,carla_adapter.py}
    perception/{depth.py,segmentation.py,bev_grid.py,multiview.py,temporal.py,tracks.py}
    rendering/{geometry_view.py,virtual_camera.py,neural_renderer.py}
    training/{train_bev.py,train_renderer.py,losses.py,metrics.py}
    server/{app.py,schemas.py,stream.py}
  frontend/src/{components,scene,views,api}
  scripts/{diagnose.py,generate_fixture.py,collect_carla.py,check_dataset.py,evaluate.py}
  tests/{test_coordinates.py,test_calibration.py,test_sync.py,test_projection.py,test_no_oracle_leak.py,test_temporal.py,test_render.py,test_schema.py}
  docs/{RESEARCH.md,ARCHITECTURE.md,DATASET_SCHEMA.md,EXPERIMENTS.md,RUN_APPROVAL.md,DECISIONS.md,STATUS.md}
  examples/fixture/     # only small, generated samples tracked; large data ignored
```

## Commands and reproducibility
Makefile targets (substitute equivalent documented commands if needed):
```
make setup              # lightweight local venv only
make smoke              # unit + import + API smoke in CPU mode
make demo-synthetic     # fully runnable WITHOUT CARLA/GPU/network
make demo-replay DATA=examples/fixture
make check-data DATA=...
make collect            # fails helpfully if CARLA server is unavailable
make eval DATA=...      # differentiates untrained/unverified
make train-bev          # gated; no implicit GPU train
make train-renderer     # gated; no implicit GPU train
```
No command should silently download multi-GB datasets or models. Log exact environment, commit hash, config hash, dataset hash, random seeds and measured timing.

## Acceptance criteria / stop conditions
- AC01 `make smoke` PASS on CPU-only machine.
- AC02 `make demo-synthetic` launches a playable 20-frame six-camera + movable virtual camera visualization, documented as synthetic.
- AC03 all 6 cameras share the same simulator frame ID in synchronized collector/replay and consistent calibration.
- AC04 unit-test round-trip 3D projection <1px fixture error, plus edge/camera-handness/z-buffer occlusion tests.
- AC05 CAMERA_GEOMETRY uses ONLY permitted camera inputs, estimated geometry and ego localization; tests automatically fail if imported `target_rgb`, oracle actor transform or simulator semantic/ground-truth depth during inference.
- AC06 temporal moving-car test shows correct world/ego compensation without stationary ghosts.
- AC07 view can be moved to >=3 distinct camera poses and produces appropriately changed projections, not one static screenshot.
- AC08 `docs/STATUS.md` contains truthfully measured FPS, coverage, tests, and clearly labeled pending functionality.
- AC09 proposed GPU training configs/budgets prepared, but **NO training executed** until explicit approval.
- AC10 no Git push or changes to unrelated projects.

## How to work now
1. Inspect environment and current folder first. Briefly summarize facts, compatibility risks, and the intended first milestone.
2. Implement P0/P1/P2 as far as resources permit IN THIS WORK SESSION. Prioritize a runnable CPU synthetic/replay demo and real geometry over an impressive but fake picture. Run and fix actual tests.
3. Keep P3/P4 designs and training-ready scripts gated; do not install CARLA or launch GPU training if not already available or authorized.
4. At end, report exact files created, commands executed, PASS/FAIL/SKIP tests, working demo command, precise missing dependencies, technical limitations, and readiness/approval gates. No claiming completed components that are stubs.
5. Create concise research notes comparing geometry (LSS/BEV), occupancy (GaussianFormer), novel-view rendering (Street Gaussians/SplatAD), and learned video generation (conditional diffusion/flow). Cite URLs and note all caveats.

START IMPLEMENTING NOW. Ask for approval only for actions that incur major external resource use / training; otherwise make pragmatic choices and execute the reproducible CPU milestone.
