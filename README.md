# OpenRealityView

Tesla Reality View-inspired camera-only 3D scene reconstruction and neural novel-view synthesis research

> **Status: research prototype.** Simulator and synthetic data only. P6 trained world models and driving policies on a rented
> GPU and a laptop GPU (MetaDrive data, section below); the reconstruction and novel-view track (P3/P4) is still untrained.
> This is an independent research implementation. It is **not** Tesla's system, code, or training process, and it is not affiliated with Tesla.

| Label | Meaning in this repository |
|---|---|
| `SYNTHETIC_FIXTURE` | Procedural data from our own generator. Not real sensors. |
| `SYNTHETIC_BENCH` | Procedural benchmark scenes (tune, validation, held-out). Not real-world evidence. |
| `CAMERA_GEOMETRY` | Output of the camera-only geometric pipeline. No learned weights. |
| `ORACLE_DEBUG` | Simulator ground truth for debugging and ablation. Never camera-only. |
| `NEURAL_UNTRAINED` | Renderer with random weights. Its output is meaningless by design. |
| `CPU_SMOKE_PLUMBING_ONLY` | A CPU run that checks the training code executes. Says nothing about model quality. |

---

## P6: a camera-only JEPA world model for driving (December 2026)

**Result: the world-model planner does not beat imitation.** Four versions, each stopped by a rule fixed beforehand, each failure traced with a measurement.
Start here: [`docs/P6_FINAL_REPORT.md`](docs/P6_FINAL_REPORT.md).

| Version | Stopped at | Key number | Cause found |
|---|---|---|---|
| v1 | test, 10 held-out maps | stands still: median route completion 0.008, imitation 0.471 | training leaked the future speed |
| v2 | driving, 30 validation maps | incidents on 40% of the maps, imitation 17% | expects a crash from hard braking, which really avoided 11 of 11 incidents |
| v3 | offline gate | AUROC 0.649, 0.80 needed | right on known maps, chance in the states a planner drives into |
| v4 | offline gate | AUROC 0.755, 0.80 needed | sees its own dangers, still calls safe braking an incident |

v3 and v4 were tested on different states, so their numbers are not comparable. Neither had a driving test. The rest of this section describes v1.

Six surround cameras → frozen DINOv2-S tokens → an action-conditioned JEPA world model with learned collision,
off-road and progress costs → a CEM planner, against behaviour cloning on the same tokens. MetaDrive simulator,
1,070 recorded scenes, a 25-stage gated plan (19 training runs) on a rented RTX 4090 (8.6 of 20 approved GPU-h).

| Closed loop, 100 held-out maps | Route completion | Collision |
|---|---|---|
| Behaviour cloning, three training seeds pooled | 0.554 [0.514, 0.593] | 50% (38-68% by seed) |
| Privileged expert (reference) | 0.577 [0.533, 0.623] | 31% |
| BC trained on 100 maps instead of 1,000 | 0.483 [0.435, 0.531] | 80% |
| World-model planner, pre-registered (10 maps) | median 0.008 | stands still |

* **The world-model planner failed, and the report explains why.** Training leaked the future ego speed into the
  predictor through the nav input, which inverted the throttle-progress relation, so the planner braked. Without the
  leak, it floors the throttle: the collision head is near-blind (0.2% of its training labels were positive) and the
  planner picks actions the data barely covers. Full write-up of v1: [`docs/P6_REPORT.md`](docs/P6_REPORT.md).
* **JEPA Drive showcase** (`frontend/showcase.html`): an in-car style replay of what each world model plans, frame by
  frame, over the six camera inputs, with the closed-loop tables and the diagnosis charts. Build:
  `.venv/bin/python scripts/p6_export_showcase.py && (cd frontend && npm run build)`.
* Labels stay explicit: the replay is `OPEN_LOOP_REPLAY` (the planner's actions are not executed), trajectories are
  `KINEMATIC_APPROX`, simulator ground truth is never shown as model output.

---

## Status at a glance

Phase states for the reconstruction track (P0-P5) as recorded in `docs/STATUS.md` (2026-11-23) and the gate reports. P6 is summarised above.

| Area | State | Source |
|---|---|---|
| P0 geometry foundation and bootstrap | `P0_PASS` | `docs/STATUS.md` |
| P1 synchronized synthetic datasets | `P1_PASS` on synthetic data. CARLA path **UNVERIFIED** | `docs/STATUS.md` |
| P2 camera-only geometric baseline | `P2_PASS` (baseline with documented limits) | `docs/STATUS.md` |
| P2.5 benchmark and fixes | `PASS_WITH_LIMITATIONS`. No accuracy improvement | `docs/P25_GATE.md` |
| P2.6 generator fidelity and generalization test | `PASS_WITH_LIMITATIONS`. Improvement **UNSUPPORTED** | `docs/P26_GATE.md` |
| P3-G0 GPU training preflight | CPU preflight done. GO for the approval request, **NO-GO for GPU execution** | `docs/P3_G0_REPORT.md` section 0 |
| P3 / P4 GPU training | `AWAITING_GPU_APPROVAL`. Not started | `docs/RUN_APPROVAL.md`, `docs/P3_GPU_APPROVAL.md` |
| P5 evaluation (PSNR, SSIM, LPIPS, latency, VRAM) | `NOT_RUN` | `docs/EXPERIMENTS.md` |

Explicit statements for this revision:

* **P3-G0 CPU infrastructure is implemented.** It includes a trainer with deterministic resume, verified checkpoints, per-scene evaluation, budget stops, and a training gate that refuses to run without approval. It is verified only on CPU (`docs/P3_G0_REPORT.md`).
* Smoke (`make smoke`): 859 passed, 0 failed, 0 skipped — reported by the P3-G0 Lead, and re-run at publication (2026-11-23) on the development workstation with the full local artifacts and `torch 2.14.1+cpu`, CUDA hidden: 859 passed, 0 failed, 0 skipped; dataset validator PASS.
  On a clean checkout of this repository, the same test run with torch gives 807 passed, 28 failed, 14 errors, 6 skipped, because those tests need local-only data (P3 scene files, `docs/logs/`, `runs/p3g0/gpu_bundle/ROLLBACK.md`). See [Reproducibility caveat](#reproducibility-caveat).
* **GPU training was NOT executed.** The CUDA path has never run on a GPU. Its VRAM and speed figures are estimates (`docs/P3_GPU_APPROVAL.md`).
* **CARLA is NOT installed or evaluated.** The adapter is tested only against a mocked `carla` module. There is no collection loop (`docs/STATUS.md`).
* **Validation IoU is currently zero.** The CPU smoke run (12 optimizer steps) ended with validation drivable IoU 0.0. Loss went from 1.949 to 1.693. This shows the code runs, not that the model learned. Label: `CPU_SMOKE_PLUMBING_ONLY` (`docs/P3_G0_REPORT.md` section 3).
* **A new untouched scene-family holdout is specified but NOT generated.** Its directory is absent. Generating it needs a separate, guarded work package (`docs/P3_DATASET_MANIFEST.md` section 3).
* **Neural rendering is NOT trained** (`NEURAL_UNTRAINED`). The renderer runs with random weights.

---

## Research motivation and scope

Surround-view driving stacks increasingly show a virtual, elevated view of the traffic around the vehicle. Tesla has publicly described a "Reality View" visualization. The public sources this project consulted do not describe its architecture, model size, or training data, so every claim about Tesla internals here is **unverified** (`docs/RESEARCH.md`).

OpenRealityView asks a narrower question:

* Can a **camera-only** pipeline (six surround RGB cameras, calibration, and ego poses) build a temporally fused bird's-eye-view (BEV) world model?
* Can a **movable virtual camera** render that model in a browser, with mode labels that keep oracle data out of camera-only results?
* Can a **learned** view synthesizer be trained and evaluated fairly?

In scope: pure-function geometry, a synthetic data generator and dataset format that separate inference inputs from supervision, a CPU-first perception baseline with temporal BEV fusion, a FastAPI server and Three.js view, and gated PyTorch designs for a BEV model and a novel-view U-Net.

Out of scope for now: real-world data and accuracy claims, CARLA data collection, and any parity claim with a production system.

Oracle separation is enforced in code. Inference receives only `InferenceFrame` through `ReplayInferenceLoader`, which refuses `targets/` paths. `tests/test_no_oracle_leak.py` runs a static import scan, a runtime file-open guard, and a check that output is identical with `targets/` removed. `AGENTS.md` states this as a hard invariant.

---

## Multi-camera architecture

Six RGB cameras overlap to cover the full 360° horizontal ring. Their mounts live in `configs/cameras_6.yaml` (research defaults for the synthetic rig, not measurements of a vehicle).

```
SyntheticSimulator.render(i) ──► InferenceFrame ─┐               OracleTargets ──► oracle routes (ORACLE_DEBUG only)
ReplayInferenceLoader (rgb/, calibration, timestamp; refuses targets/) ─┘
                                                 ▼
perception/pipeline.py   CameraGeometryPipeline.process(frame)   (causal: keeps the previous frame only)
  segmentation.py        online road appearance, lane marks, photometric consistency, sky
  depth.py               ground: IPM depth (flat-road assumption); obstacles: ground-contact (stixel) depth
  multiview.py           lift to colored ego points; BEV drivable/obstacle evidence; occlusion-aware visibility
  tracks.py              BEV blobs; ego-compensated velocity; tentative / static / dynamic
  temporal.py            warp the log-odds BEV state by ego motion; only confirmed-static cells accumulate
                                                 ▼
rendering/geometry_view.py    z-buffered splat into a VirtualCameraParams view (holes are hatched)
rendering/neural_renderer.py  NEURAL_UNTRAINED (random weights; no teacher input)
server/ (FastAPI, REST + WebSocket /api/v1)  →  frontend/ (Three.js point cloud, BEV ground plane, tracks)
```

Conventions (`docs/ARCHITECTURE.md`): ego and world frames are X forward, Y left, Z up (meters, radians). Camera frames are OpenCV optical (X right, Y down, Z forward). `T_a_b` maps points in frame b into frame a. Calibration comes only from YAML.

Known assumption: **odometry is not estimated from images.** Ego pose and velocity come from the dataset's localization state (`docs/STATUS.md`, "Perception assumptions"). "Camera-only" here covers depth, BEV, and tracking.

---

## Progress by phase

Phase names follow `docs/STATUS.md`. All numbers are synthetic.

| Phase | What was built | Result |
|---|---|---|
| **P0** | Geometry library (frames, projection, calibration, IPM, warp, z-buffer), tests, Makefile, configs | `P0_PASS`. Reprojection round trip about 1e-13 px in tests |
| **P1** | Synthetic simulator, dataset writer, replay loader, validator, optional CARLA adapter (mocked tests only) | `P1_PASS` on synthetic data. CARLA **UNVERIFIED**; not installed |
| **P2** | Camera-only baseline: road segmentation, ground-contact depth, temporal BEV, browser demo | `P2_PASS` with documented limits. WebSocket events at 10.0/s, 0 drops (P2 record) |
| **P2.5** | Held-out benchmark with paired bootstrap, depth-provenance fix, exclusive BEV masks | `PASS_WITH_LIMITATIONS`. No accuracy gain over the P2 baseline (`docs/P25_GATE.md`) |
| **P2.6** | Generator fix (vehicles get wheels; boxes sit on the road), tune/val/test split, one-time test | `PASS_WITH_LIMITATIONS`. Improvement **UNSUPPORTED** (`docs/P26_GATE.md`) |
| **P3-G0** | LSS-style BEV model, gated trainer, deterministic resume, evaluation protocol, split manifest, GPU approval bundle | CPU preflight done. GO for approval request; NO-GO for GPU execution (`docs/P3_G0_REPORT.md`) |
| **P3 / P4** | GPU training of the BEV model (P3) and novel-view U-Net (P4) | `AWAITING_GPU_APPROVAL`. Not started |
| **P5** | Held-out neural-view evaluation (PSNR, SSIM, LPIPS), GPU latency and VRAM | `NOT_RUN` |

What P2.5 and P2.6 found (`docs/STATUS.md`): the P2.6 generator fix changed the data, so the committed fixture and the P2.5 scenes are labelled **LEGACY / HISTORICAL**. Dynamic detection is scene-dependent. Vehicle depth is biased far, partly by a perception limitation (tyres labelled as ground).

---

## Environment requirements

| Item | Requirement | Source |
|---|---|---|
| OS | Linux. Development used Ubuntu. CI config targets `ubuntu-22.04` | `docs/STATUS.md`; `.github/workflows/ci.yml` |
| Python | `>= 3.10` (3.10.12 used) | `pyproject.toml` (`requires-python`) |
| Node.js | `>= 20.19`, optional, for the frontend build | `Makefile` line 27 |
| GPU | None required. CPU commands run with `CUDA_VISIBLE_DEVICES=` | `Makefile` line 98; `docs/STATUS.md` |
| Disk | Fixture about 15 MB; `frontend/node_modules` about 80 MB | `docs/DATASET_SCHEMA.md` section 4; `Makefile` line 27 |
| Network | Only `make setup` and `make setup-frontend` download packages. No dataset or model download | `Makefile` |
| CARLA | Optional. Not installed | `docs/STATUS.md` |

Python dependencies (`pyproject.toml`): core `numpy`, `opencv-python-headless`, `pydantic`, `pyyaml`, `pillow`; extras `server` (`fastapi`, `uvicorn`, `websockets`, `httpx`), `dev` (`pytest`), and `torch` (`torch>=2.2`, optional).

---

## Installation and CPU-only setup

Run all commands from the repository root.

```bash
make setup                     # creates .venv (python3 -m venv) and installs ".[server,dev]". No torch.
make setup-frontend frontend   # optional: npm install and build of the Vite + TypeScript + Three.js UI
make smoke                     # imports, full pytest run, dataset validator
```

* `make setup` is `Makefile` lines 22-25. `make setup-frontend` and `make frontend` are lines 28-32.
* The browser UI is served only when `frontend/dist/` exists. Without it, the API still runs, and the demo targets print a message (`Makefile` lines 59-60).

### Torch (optional, CPU)

Torch is **not** installed by `make setup`. `pyproject.toml` lists it as an extra that is "NOT installed by default; GPU use requires explicit approval." The project's own `.venv` has `torch 2.14.1+cpu` (`docs/STATUS.md`). The docs do not record the exact index command. Install a CPU-only PyTorch build first, following the instructions at pytorch.org, so that a CUDA wheel is not pulled in. Then:

```bash
.venv/bin/pip install -e ".[torch]"
make smoke
```

The torch-gated tests use `pytest.importorskip("torch")` (for example `tests/test_torch_models.py` line 26). Without torch they are skipped, and the counts differ. The torch tests run models on CPU. **The test suite does not train anything.**

### What `make smoke` runs

`make smoke` (`Makefile` lines 41-44):

1. Imports the main packages, including `openrealityview.training.gate`.
2. Runs `pytest -q tests`.
3. Runs `scripts/check_dataset.py examples/fixture`.

### Reproducibility caveat

Several tests read local run artifacts under `runs/` and `docs/logs/`. Those are not published (see [Local-only artifacts](#local-only-artifacts)). On a checkout without them, `tests/conftest.py` deselects those tests and lists each one with its reason at the end of the run, and tests that need MetaDrive are skipped.

The CI workflow (`.github/workflows/ci.yml`) runs `make smoke` on such a checkout with the CPU build of torch. It leaves out one test on purpose: `test_code_tree_pin_matches_src` compares the source tree with the one the P3 GPU bundle was approved for. The source has changed since, so the check fails until that bundle is pinned and approved again. It still fails in a local run, together with two other checks of the same bundle that need local files.

---

## Demo instructions (synthetic and replay)

Both demos serve the browser UI and the REST and WebSocket API on `127.0.0.1:8765` by default. A non-loopback host is refused unless `--allow-nonlocal-host` is given (`scripts/run_demo.py` docstring; argparse lines 47-51).

```bash
make demo-replay       # replay of examples/fixture (SYNTHETIC_FIXTURE), http://127.0.0.1:8765/
make demo-synthetic    # live in-memory simulator, same UI. Precompute about 35 s for 20 frames
```

Both targets try to open a browser. To run without one:

```bash
.venv/bin/python scripts/run_demo.py --source replay --data examples/fixture/scenes/scene_0000 --no-browser
```

What to check in the UI:

* Each panel shows its mode label. `ORACLE_DEBUG` data appears only in the red tab.
* The virtual camera moves, and views from different poses differ. The geometry view has large hatched holes where no camera evidence exists.

Headless timing: `make bench` runs a 5-second WebSocket measurement on the replay source. Timings depend on load. Record the load and treat a single run as advisory.

---

## Command reference

Every command in this README is a Makefile target or a script in the repository. Flags were checked against each script's argument parser.

| Command | What it runs | Verified in |
|---|---|---|
| `make help` | Prints the target list | `Makefile` lines 16-19 |
| `make setup` | Creates `.venv`, installs `.[server,dev]` | `Makefile` lines 22-25 |
| `make setup-frontend` | `npm install` in `frontend/` | `Makefile` lines 28-29 |
| `make frontend` | `npm run build` in `frontend/` | `Makefile` lines 31-32 |
| `make fixture` | Regenerates `examples/fixture` (see warning below) | `Makefile` lines 37-38; `scripts/generate_fixture.py` `--out` (line 40) |
| `make smoke` | Imports, `pytest -q tests`, `check_dataset.py` | `Makefile` lines 41-44 |
| `make test` | `pytest -q tests` | `Makefile` lines 46-47 |
| `make check-data` | `check_dataset.py $(DATA)` (default `examples/fixture`) | `Makefile` lines 49-50; `scripts/check_dataset.py` positional `data`, `--json` |
| `make diagnose` | Read-only environment report (JSON) | `Makefile` lines 34-35; `scripts/diagnose.py` docstring |
| `make demo-synthetic` | `run_demo.py --source synthetic` | `Makefile` lines 53-54; `scripts/run_demo.py` `--source`, `--host`, `--port` |
| `make demo-replay` | `run_demo.py --source replay --data $(SCENE)` | `Makefile` lines 56-57; `scripts/run_demo.py` `--data` |
| `make bench` | `run_demo.py --bench --source replay ... --bench-seconds 5` | `Makefile` lines 62-63; `scripts/run_demo.py` `--bench`, `--bench-seconds` |
| `make eval` | `evaluate.py $(SCENE)`: metrics against oracle targets (evaluation only) | `Makefile` lines 66-67; `scripts/evaluate.py` positional `data` |
| `make eval-oracle-ablation` | `evaluate.py $(SCENE) --oracle-depth` (labelled ablation) | `Makefile` lines 69-70; `scripts/evaluate.py` `--oracle-depth` (line 71) |
| `make collect` | `collect_carla.py --config configs/carla.yaml`. Exits 3 without the `carla` module | `Makefile` lines 73-74; `scripts/collect_carla.py` `--config`; `docs/STATUS.md` |
| `make train-bev` | **Gated.** `train_bev --config configs/train_bev.yaml`. Refused without approval | `Makefile` lines 77-78; `src/openrealityview/training/train_bev.py` |
| `make train-renderer` | **Gated.** `train_renderer --config configs/renderer.yaml` | `Makefile` lines 80-81; `src/openrealityview/training/train_renderer.py` |
| `make train-bev-dry-run` | `train_bev --config configs/train_bev.yaml --dry-run` (budget, parameter counts) | `Makefile` lines 83-84; `train_bev.py` `--dry-run` (line 39) |
| `make train-renderer-dry-run` | `train_renderer --config configs/renderer.yaml --dry-run` | `Makefile` lines 86-87; `train_renderer.py` `--dry-run` |
| `make train-bev-cpu-smoke` | CPU plumbing run with CUDA hidden; writes a new timestamped dir under `runs/`. Needs local P3 data | `Makefile` lines 93-98; `train_bev.py` `--cpu-smoke`, `--out` (lines 40-41), `--config` |
| `make clean` | Removes caches and `runs/evaluate` | `Makefile` lines 89-91 |
| `.venv/bin/pip install -e ".[torch]"` | Optional torch extra (not a make target) | `pyproject.toml` lines 31-34 |
| `.venv/bin/python -m openrealityview.training.train_bev --config configs/p3_pilot.yaml --dry-run` | Pilot dry run. No GPU | `train_bev.py` `--dry-run`; header of `configs/p3_pilot.yaml` |
| `.venv/bin/python scripts/run_demo.py --source replay --data examples/fixture/scenes/scene_0000 --no-browser` | Replay demo without opening a browser | `scripts/run_demo.py` docstring; `--no-browser` (line 49) |
| `.venv/bin/python scripts/check_dataset.py examples/fixture` | Validates the committed dataset | `scripts/check_dataset.py` positional `data`; `docs/DATASET_SCHEMA.md` section 6 |

Notes:

* **`make train-bev` and `make train-renderer` are gated.** Without approval the module exits 3 (`AWAITING_GPU_APPROVAL`). `make` wraps it, so the shell sees exit code 2 and the output shows `Error 3` (`docs/STATUS.md`; `docs/P3_G0_REPORT.md` section 8). These targets use the legacy placeholder configs. The P3 pilot is `configs/p3_pilot.yaml`, run with the module command above.
* **`make train-bev-cpu-smoke` needs local data.** It reads the P3 scenes and split manifest under `runs/p3g0/`, which are not published.
* **`make fixture` replaces the committed fixture.** `generate_fixture.py` writes to `examples/fixture` by default, and `DatasetWriter` removes an existing generated scene directory before writing (`src/openrealityview/datasets/export.py` lines 235-237). The committed fixture is **LEGACY** (made by the pre-P2.6 generator; `docs/STATUS.md` line 41). Running `make fixture` replaces it with output from the current generator. Do not run it if you need the committed bytes.

---

## Dataset format and calibration

The full format and validation rules are in **[docs/DATASET_SCHEMA.md](docs/DATASET_SCHEMA.md)**.

* **Two strictly separate families.** Inference-safe files (`metadata.json`, `calibration.json`, `frames/<id>/timestamp.json`, `frames/<id>/rgb/*.jpg`) may be read by perception and rendering. Files under `frames/<id>/targets/` (depth, semantic and instance masks, actor records, teacher views, occupancy) are for evaluation and supervision only.
* **Layout** (`docs/DATASET_SCHEMA.md` section 4): `manifest.json` (sha256 and size of every file), then `scenes/<scene_id>/` with `metadata.json`, `calibration.json`, and `frames/<NNNNNN>/` containing `timestamp.json`, `rgb/<camera>.jpg` (six cameras, 640x360), and `targets/`.
* **Calibration** is `configs/cameras_6.yaml`: six cameras (`front`, `front_left`, `front_right`, `rear`, `rear_left`, `rear_right`), each with a mount pose (`xyz` in meters, yaw, pitch, roll in degrees) and a horizontal field of view. The file states that these are research defaults for the synthetic rig, not measurements.
* **Validation:** `scripts/check_dataset.py` exits 0 on PASS, 1 on FAIL, 2 on a usage error (`docs/DATASET_SCHEMA.md` section 6).
* **Fixture:** `examples/fixture` is one synthetic scene of 20 frames, labelled `SYNTHETIC_FIXTURE` and **LEGACY**. It was used during development, so its dynamic-tracking numbers are dev-only.
* **Determinism:** sorted JSON keys and fixed `.npz` timestamps, so the same generator with the same arguments writes byte-identical files (`docs/DATASET_SCHEMA.md` section 4).

The P3 training and validation data is generated by the frozen P3-G0 generator with its own seeds. It is described in `docs/P3_DATASET_MANIFEST.md` and is local-only.

---

## Geometry, BEV and temporal pipeline

Conventions and the projection chain are in `docs/ARCHITECTURE.md`.

1. **Projection.** A pixel with depth `z` maps to a camera point, `q_c = z · K⁻¹ [u, v, 1]`, then through `T_ego_cam`, `T_world_ego(t)`, and `T_world_virtual(t)` to virtual-camera coordinates. Reprojection error is below 1 px on the controlled cases (`docs/STATUS.md` AC04).
2. **Segmentation.** An online Lab Gaussian road model, seeded from the ego lane, combined with lane marks, planar photometric consistency against the previous frame, and sky above the horizon. Classes: road, ground, obstacle, sky, unknown.
3. **Depth.** Ground gets IPM depth under a **flat-road assumption**. Obstacle columns get ground-contact (stixel) depth refined by photometric plane sweep. Unknown depth is NaN. A depth-provenance bug (NaN pixels marked as inferred) was found and fixed in P2.5.
4. **Lifting and visibility.** Colored ego-frame points, with occlusion-aware visibility per camera.
5. **Tracks.** BEV blobs are classed as tentative, static, or dynamic. Velocity comes from a cell-level, ego-compensated shift search.
6. **Temporal BEV.** The previous log-odds state is warped by the relative ego transform (`geometry/warp.py`). Only confirmed-static cells accumulate. Dynamic occupancy is current-frame only.
7. **Masks.** Each BEV cell is exactly one of observed, occluded, generated, or unknown. Mask self-checks are zero (`docs/STATUS.md`).

The BEV grid is ego-frame, 60 m × 40 m at 0.25 m (240 × 160 cells), set in `configs/bev.yaml` (`docs/DATASET_SCHEMA.md` section 4). The camera-geometry view is a z-buffered point splat with no mesh. The browser draws the BEV ground plane.

---

## Learned components and training architecture

Everything in this section is **designed and CPU-tested, not trained.**

### LSS-style BEV model (P3)

`src/openrealityview/models/lss_bev.py` (`docs/P3_LSS_AUDIT.md`; `docs/P3_G0_REPORT.md` section 2):

* A shared image encoder over the six cameras.
* A per-pixel depth distribution over discrete bins (lift), splatted to the BEV grid.
* An ego-warped ConvGRU that fuses BEV features over 4 frames in the pilot configuration.
* Drivable and dynamic-occupancy heads.
* Optional depth auxiliary output, uncertainty, and CUDA-deterministic variants. All off in the pilot.

The default model has **142,219 parameters** (exact; `docs/P3_G0_REPORT.md` section 5). The ego-warp direction was checked with a synthetic point (error at most 0.002 m).

### Novel-view renderer designs (P4)

| Design | Status | Source |
|---|---|---|
| `NeuralRenderer` (NumPy, random weights) | `NEURAL_UNTRAINED`. Used to measure interface latency | `docs/EXPERIMENTS.md` section 0 |
| `NovelViewUNet`: conditional recurrent U-Net taking BEV features, six-camera features, virtual pose, visibility mask, and the previous view | Implemented in torch; CPU shape-tested. **871,283 parameters** (asserted in tests). Not trained | `docs/RUN_APPROVAL.md` section 3.1; `tests/test_torch_models.py` |
| Planned losses | L1, SSIM, visibility-masked temporal consistency, with teacher views at varied viewpoints as targets | `docs/RESEARCH.md` section 3.4 |
| Latent flow-matching / mean-flow renderer | **Design only.** Constructing it raises `NotImplementedError` | `docs/RESEARCH.md` section 5; `models/novel_view_unet.py` |

Inference does not copy pixels from the teacher (`CLAUDE_CODE_REALITY_VIEW_PROMPT.md`, P4).

### Training gate and approval

`train_bev` and `train_renderer` refuse to run unless all of these hold (`docs/RUN_APPROVAL.md` section 1):

1. The CLI flag `--i-have-gpu-approval` is present.
2. The environment variable `ORV_GPU_APPROVAL_TOKEN` is set, is not a placeholder, and has at least 16 characters.
3. An untracked approval file exists under `.local/`, and its token matches the environment token.
4. Its scope matches the command, and its `config_sha256` matches the config file. An approval cannot be reused after the config changes.

A refusal exits 3 with status `AWAITING_GPU_APPROVAL`. Dry runs never need approval and never touch torch or a GPU. The approval checklist is `docs/RUN_APPROVAL.md` section 4 and `docs/P3_GPU_APPROVAL.md`. Approval is a user decision.

### Trainer properties verified on CPU

* Seeded, deterministic sampling; losses masked to observable cells; NaN or Inf stops the run with a failure record.
* Checkpoints load only with a verified SHA-256 sidecar and `weights_only=True`. Training data bytes are checked against a data lock.
* Resume is bit-identical on CPU, and two separate processes gave identical loss curves and weights.
* A single-sample memorization check passed (loss ratio 0.104). That shows the optimizer can fit one example. It says nothing about generalization (`docs/P3_G0_REPORT.md` section 3).

---

## Benchmark methodology

| Rule | How it is applied | Source |
|---|---|---|
| Split by scene, never by frame | A scene and all its seeds stay in one split. Adjacent frames are correlated | `docs/EXPERIMENTS.md` section 1 |
| Tune, validation, and test are separate | P2.5: tune seeds 101-103, held-out 201-206. P2.6: tune 3101-3104, val 3201-3206, test 3301-3310 (manifest hashed before generation). P3-G0: train 4101-4112, val 4201-4206, holdout 4301-4306 (not generated) | `docs/DECISIONS.md`; `docs/P3_DATASET_MANIFEST.md` |
| Test sets are used once | Evaluated once, with a ledger. The P2.6 test set is NOT_PRISTINE for P3 | `docs/P26_GATE.md`; `docs/P3_TRAINING_PROTOCOL.md` section 9 |
| Paired comparison with bootstrap | Two-stage paired bootstrap, 2000 resamples, seed 2026 | `docs/STATUS.md` |
| Endpoint fixed before running | P3 primary: mean observed-cell drivable IoU on frames t ≥ T−1. Early stopping on validation only (patience 3, after 4 epochs) | `docs/P3_TRAINING_PROTOCOL.md` section 3; `docs/DECISIONS.md` D1, D3 |
| Oracle results are labelled | `ORACLE_DEBUG` results are never reported as camera-only | `docs/EXPERIMENTS.md` section 2 |
| Latency has conditions | Pinned cores, warm-up, ABAB order, load recorded. Advisory on a shared host | `docs/STATUS.md` |
| Estimates are not measurements | VRAM, GPU-hours, and storage are labelled ESTIMATE | `docs/P3_GPU_APPROVAL.md` section 0 |

The camera-geometry reference has **not yet** been run on P3 validation frames with the same evaluation cells. Until it is, no "beats the reference" verdict is possible (`docs/P3_G0_REPORT.md` section 4).

---

## Reported numbers (synthetic only)

Only numbers that appear in the repository's docs are listed. Raw result files are local-only.

**Held-out evaluation, P2.5 (6 synthetic scenes, 120 frames, `CAMERA_GEOMETRY`).** Brackets are bootstrap intervals. Source: `docs/STATUS.md`, "Measured numbers: held-out eval".

| Metric | Value |
|---|---|
| Drivable BEV IoU (observed cells) | 0.851 [0.824, 0.881] |
| Dynamic-track precision | 0.125 [0.000, 0.438] |
| Dynamic-track recall at 16 m | 0.044 [0.000, 0.131] |
| Vehicle depth, pooled AbsRel | 0.436 (biased far) |

**Untouched test set, P2.6 (10 synthetic scenes, evaluated once).** Source: `docs/STATUS.md`, "P2.6 update". Drivable IoU 0.852. Dynamic recall at 16 m 0.487 [0.233, 0.652], against 0.000 on validation. Verdict: **no perception improvement (UNSUPPORTED)**.

**P3-G0 data and CPU smoke** (`docs/P3_G0_REPORT.md`; `docs/P3_DATASET_MANIFEST.md`):

| Item | Value | Label |
|---|---|---|
| `p3_train` | 12 scenes, 240 frames | `SYNTHETIC_BENCH` |
| `p3_val` | 6 scenes, 120 frames | `SYNTHETIC_BENCH` |
| `p3_holdout` | Specified (6 scenes planned). **Not generated** | none |
| CPU smoke, 12 optimizer steps | loss 1.949 → 1.693; validation drivable IoU **0.0** | `CPU_SMOKE_PLUMBING_ONLY` |
| LSS-BEV parameters | 142,219 | exact count |

**Latency** is for the NumPy renderer only: p50 about 21 to 24 ms on CPU under shared-host load (`docs/EXPERIMENTS.md` section 0). It does not describe a learned model. No GPU latency, VRAM, or throughput has been measured.

---

## Known limitations

**Data and scope**

* All data is procedural. Real data, real calibration, night lighting, and pose noise are untested (**NOT_RUN**). Rain was tested in one cosmetic scene only.
* CARLA is not installed. The adapter has mocked tests only, and its version pins have not been checked against real releases (`docs/STATUS.md`).

**Perception**

* **Flat-road assumption.** Hills, banks, and curbs are not modelled.
* **Vertical-obstacle assumption.** Obstacles are modelled as vertical surfaces standing on the ground (stixel model; `docs/STATUS.md`).
* **Perfect odometry.** Ego pose and velocity come from the dataset's localization state. Pose-noise robustness is NOT_RUN.
* **Vehicle depth is biased far** (residual median +0.24 on P2.6 data). Part of this is a perception limitation (tyres labelled as ground).
* **Dynamic detection is low and scene-dependent.** Precision 0.125 on held-out P2.5 scenes; recall 0.000 on P2.6 validation. Nothing beyond 16 m is confirmed static.
* **Warp drift** from nearest-neighbour carried state is measured (centroid error 2.08-3.37 m at k=39 on synthetic cases) and **not fixed**.
* The geometry view is a point splat with large holes (coverage about 0.27-0.50 across test poses).

**Learned models**

* **No model has been trained to a result.** Validation IoU is zero in the only executed training run.
* **The CUDA path has never run.** VRAM, speed, deterministic CUDA behaviour, fp16 (untestable on the development hardware), OOM handling, and the CUDA torch build and driver compatibility are unverified.
* **The P3 holdout is not generated.** When it is, its single curvature axis (left arcs only, day only, six scenes) makes it a family shift, not a new world.
* **Neural rendering is untrained** (`NEURAL_UNTRAINED`). P5 metrics (PSNR, SSIM, LPIPS, flicker) are NOT_RUN.
* **Browser frame rate is unverified on target hardware.** The only measurement was in headless Chrome with software WebGL.

**Reproducibility**

* Several tests read local run artifacts, so a clean checkout does not reproduce the full test result (see [Reproducibility caveat](#reproducibility-caveat)).
* `make fixture` replaces the committed fixture (see [Command reference](#command-reference)).
* Some numbers cite runs whose raw outputs are local-only. They are cited with their source paths and cannot be re-derived from this repository alone.

---

## Roadmap

Ordered by what unblocks the next evidence. These are proposals. Nothing here is approved.

1. **GPU approval (user decision).** Write the approval file from the template, bound to the pilot config hash. Approve the CUDA torch install in a separate environment, choose the host (remote is preferred), and verify the driver (`docs/P3_GPU_APPROVAL.md` section 7).
2. **4-step GPU smoke** under its own approval, to run the CUDA trainer path for the first time (`docs/P3_G0_REPORT.md` section 7).
3. **Pilot training** with `configs/p3_pilot.yaml` if approved. Proposed budget 0.5 GPU-hours.
4. **Camera-geometry reference on P3 validation frames** (inference only, same cells). Required before any "beats the reference" claim.
5. **Holdout generation** under a separate guarded work package, for one final evaluation of one frozen candidate.
6. **CARLA verification** against a pinned server version, then a real collection loop.
7. **Measured calibration and real data**, after a licence and terms check, before any real-world claim.
8. **Robustness checks:** pose noise, night lighting, heavier rain.
9. **P4-P5 evaluation:** PSNR, SSIM, and LPIPS on held-out views, with the flicker and latency metrics in `docs/EXPERIMENTS.md`.

---

## Local-only artifacts

The repository does not publish the following. Some documents cite them by path, and those citations point to local records that are not in this repository.

| Path | Why it is not published |
|---|---|
| `runs/` (bulk) | Large run outputs and scene data (about 1.2 GB). Only a curated set of small files is published: the GPU execution bundle `runs/p3g0/gpu_bundle/` (except `ROLLBACK.md`), split manifests, data-lock and criteria records, frozen generator source snapshots, and small summaries. The exact list is in `.gitignore` |
| `runs/p3g0/gpu_bundle/ROLLBACK.md` | Contains a local absolute path. A sanitized copy is at `docs/release/gpu_bundle_ROLLBACK.sanitized.md`. The original stays local because `BUNDLE_MANIFEST.sha256` pins its bytes |
| `docs/P26_METRICS.json` | Contains local absolute paths. A sanitized copy is at `docs/release/P26_METRICS.sanitized.json` |
| `docs/logs/` | Historical command logs (many contain local absolute paths). Names, sizes and SHA-256 are listed in the manifest below |
| `docs/SLP_HOOK_PROPOSAL.md`, `docs/P3G0_SLP_RELIABILITY.md` | Notes on the private development tooling, not on the research. Some docs still link to them |
| `frontend/dist/`, `frontend/node_modules/` | Build output and installed packages (`make setup-frontend frontend`) |
| `.venv/` | Local virtual environment (`make setup`) |
| `.local/` | Approval files and holdout tokens. Never commit these |

A manifest of excluded evidence (paths, sizes, SHA-256) is in `docs/release/EXCLUDED_ARTIFACTS.md`. The GPU execution bundle at `runs/p3g0/gpu_bundle/` is published. Its protocol is in `docs/P3_GPU_APPROVAL.md` and `docs/RUN_APPROVAL.md`.

---

## References

From `docs/RESEARCH.md`. Papers are cited by title, venue, and repository. Reference code was not copied, and its licence was not checked. Nothing from it is reused.

* *Lift, Splat, Shoot: Encoding Images From Arbitrary Camera Rigs by Implicitly Unprojecting to 3D.* ECCV 2020 (poster). Code: https://github.com/nv-tlabs/lift-splat-shoot (licence not read).
* *BEVFormer: Learning Bird's-Eye-View Representation from Multi-Camera Images via Spatiotemporal Transformers.* ECCV 2022. Code: https://github.com/fundamentalvision/BEVFormer
* *Scene as Gaussians for Vision-Based 3D Semantic Occupancy Prediction* (GaussianFormer). ECCV 2024. Code: https://github.com/huang-yh/GaussianFormer
* *Street Gaussians: Modeling Dynamic Urban Scenes with Gaussian Splatting.* ECCV 2024. Code: https://github.com/zju3dv/street_gaussians
* *SplatAD: Real-Time Lidar and Camera Rendering with 3D Gaussian Splatting for Autonomous Driving.* CVPR 2025. Code: https://github.com/carlinds/splatad
* CARLA simulator. Release 1.0 notes: https://carla.org/2026/11/17/release-1.0/ . Sensor reference: https://carla.readthedocs.io/en/latest/ref_sensors/
* Patent application US20230057509A1, *Vision-based machine learning model for autonomous driving with adjustable virtual camera*: https://patents.google.com/patent/US20230057509A1/en . A claimed method, not a description of a shipped system.
* nuScenes: https://nuscenes.org . **Not used.** Its terms were not verified.

The Gaussian-splatting methods need CUDA rasterizers, and SplatAD uses LiDAR, so none of them is a camera-only solution. They are design references only.

---

## License

No license has been chosen yet; all rights reserved by default. A license will be added before accepting external contributions.
