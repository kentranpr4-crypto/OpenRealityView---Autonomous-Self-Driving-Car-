# RESEARCH.md: sources, verification status, and design comparison

Status: research notes for OpenRealityView (WP-D). Access date for every fetch below: **2026-11-23**.
Method: WebFetch on each URL in the master spec (CLAUDE_CODE_REALITY_VIEW_PROMPT.md, "Sources to inspect").
Fetch results are summaries produced by a small model over the fetched page, so quoted strings are
the fetch tool's extractions and should be re-checked before any citation in a publication.

Labels used below:
* **FETCHED OK**: page loaded and the facts listed were read in this session.
* **FETCH FAILED**: no page content was obtained. Nothing from that source is used as evidence.
* **NOT VERIFIED THIS SESSION**: background knowledge or a name only. Treat as a hypothesis.

---

## 1. Source table (spec order)

| # | Source (spec URL) | Status | Date accessed | Key facts actually seen on the page | License / terms | Caveats |
|---|---|---|---|---|---|---|
| 1 | FSD v15 release note, notateslaapp.com (`/software-updates/version/2026.38.6.11/release-notes`) | **FETCHED OK** | 2026-11-23 | (a) Update 2026.38.6.11 "FSD 15" dated November 21, 2026. (b) Reality View is listed as "New real-time generative driving visualization that continuously streams a view from an arbitrary virtual camera". (c) FSD v15.0.1 text says Reality View replaces "all of the explicit model signals into a single end-to-end visualization" and uses "less total compute". | Not stated | **Third-party site.** The fetched text attributes the page to a non-Tesla site despite the "Official Tesla Release Notes" heading. Architecture, model size, and training details are **not** on the page. "Less total compute" is an unquantified claim. |
| 2 | Nov 22 technical report, eletric-vehicles.com (`/tesla/tesla-cars-to-stay-on-ai4-chip-as-ai5-goes-to-optimus-musk-says/`) | **FETCH FAILED** (HTTP 403) | 2026-11-23 | Nothing obtained. A search for the title returned unrelated AI5/Optimus coverage from other outlets that did **not** mention Universal Vision Encoder (UVE), a ~1B-parameter diffusion model, or conditional mean flow. | n/a | The spec's claims about UVE, a shared encoder, and a ~1B-parameter diffusion / conditional mean-flow renderer are **NOT VERIFIED**. Source 1 mentions Reality View but not those details. |
| 3 | Tesla virtual-camera patent, US20230057509A1 (`patents.google.com/patent/US20230057509A1/en`) | **FETCHED OK** (first ~100k of ~295k characters) | 2026-11-23 | (a) Title: "Vision-based machine learning model for autonomous driving with adjustable virtual camera"; assignee Tesla Inc. (b) Priority 2021-08-19; filed 2022-08-18; published 2023-02-23. (c) Abstract: image-derived features are "projected into a vector space associated with a virtual camera at a particular height", then aggregated with features from prior images. (d) Page lists the application as granted as US12462575B2 on 2025-11-04. | Patent (no open license) | A patent describes a claimed method. It is **not** evidence of the v15 or production architecture. The spec's "historical foundation" framing is consistent with the text. |
| 4 | CARLA 1.0 release (`carla.org/2026/11/17/release-1.0/`) | **FETCHED OK** | 2026-11-23 | (a) Posted November 17, 2026. (b) Moves to Unreal Engine 5.8 on CARLA's own fork. (c) Python 3.10 to 3.15 wheels, NumPy 2 compatibility, Ubuntu 24.04 and 22.04 mentioned. (d) Mentions NVIDIA RTX 50-series GPUs; no minimum hardware spec on the page. (e) Deterministic collisions in synchronous mode. | Not stated in fetched text | Consistent with the spec. The page gives no minimum hardware. Our machine is an RTX 3050 Laptop 4 GB and CARLA is **not installed**. CARLA is an optional adapter only (spec P1). |
| 5 | CARLA sensors reference (`carla.readthedocs.io/en/latest/ref_sensors/`) | **FETCHED OK** | 2026-11-23 | (a) RGB camera attributes: `image_size_x` default 800, `image_size_y` default 600, `fov` default 90.0 degrees. (b) Sensor output tables include a `frame` attribute: "Frame number when the measurement took place". (c) Lists the sensor types, including depth, semantic and instance segmentation cameras, and LiDAR. | Not stated | The page does **not** describe callback delivery or synchronous-tick semantics, and it states no docs version. The spec's 640x360 is our configuration choice, not a CARLA default. |
| 6 | NVIDIA Lift-Splat-Shoot (`github.com/nv-tlabs/lift-splat-shoot`) | **FETCHED OK** | 2026-11-23 | (a) Paper "Lift, Splat, Shoot: Encoding Images From Arbitrary Camera Rigs by Implicitly Unprojecting to 3D", ECCV 2020 (poster). (b) Dataset: nuScenes (download via nuscenes.org). (c) Pinned dependency `efficientnet_pytorch==0.7.0` with nuscenes-devkit and tensorboardX. | **Not verified.** The fetched content had no license text; the LICENSE file was not read. | No depth-bin count or Python/PyTorch version on the page. Read the LICENSE file before any code reuse. We implement our own small version and reuse no code. |
| 7 | BEVFormer (`github.com/fundamentalvision/BEVFormer`) | **FETCHED OK** | 2026-11-23 | (a) Paper "BEVFormer: Learning Bird's-Eye-View Representation from Multi-Camera Images via Spatiotemporal Transformers", ECCV 2022. (b) Grid-shaped BEV queries; spatial cross-attention pulls camera-view features; temporal self-attention fuses historical BEV. (c) Acknowledges mmdet3d, dd3d, detr3d. | **Apache-2.0** (listed in the page's Resources section) | Dependency pins (mmcv/mmdet3d versions) are in `docs/install.md`, which was not fetched. Transformer BEV is heavier than our small LSS design. |
| 8 | GaussianFormer (`github.com/huang-yh/GaussianFormer`) | **FETCHED OK** | 2026-11-23 | (a) "Scene as Gaussians for Vision-Based 3D Semantic Occupancy Prediction", ECCV 2024; GaussianFormer-2 listed as CVPR 2025. (b) Object-centric 3D semantic Gaussians, with a Gaussian-to-voxel splatting module that converts them to dense occupancy. (c) Checkpoints trained on SurroundOcc-derived nuScenes occupancy labels; built on Sparse4D and SelfOcc; needs a pretrained image backbone. | **Not stated** in the fetched content (LICENSE linked, not read) | Dependency stack is heavy and CUDA-oriented. Labels are nuScenes-derived, so supervision would need its own license check. Not reused. |
| 9 | Street Gaussians (`github.com/zju3dv/street_gaussians`) | **FETCHED OK** | 2026-11-23 | (a) "Street Gaussians: Modeling Dynamic Urban Scenes with Gaussian Splatting", ECCV 2024. (b) Datasets: Waymo Open Dataset v1.4.1 with EmerNeRF-style splits; sky masks via GroundingDINO and SAM. (c) Dependencies: Python 3.8, PyTorch 1.13.1 with CUDA 11.6, submodules diff-gaussian-rasterization and simple-knn. | **Not stated** in the fetched content | CUDA rasterizer dependency and an old Python/PyTorch pin. Not runnable on the target stack; not CARLA 1.0 compatible. Used as a design reference only. |
| 10 | SplatAD (`github.com/carlinds/splatad`) | **FETCHED OK** | 2026-11-23 | (a) Official code for "SplatAD: Real-Time Lidar and Camera Rendering with 3D Gaussian Splatting for Autonomous Driving", CVPR 2025. (b) Renders both LiDAR and camera; rolling-shutter compensation. (c) Built on gsplat; README states no additional dependencies beyond gsplat. No dataset named. | **Apache-2.0** (listed in Resources) | LiDAR is part of the rendering, so it is **not** camera-only. CUDA dependency. Reference for the view-rendering literature only (spec: "research reference, not a camera-only solution out of the box"). |
| 11 | nuScenes (`nuscenes.org`) | **FETCH FAILED** (empty content on 2 attempts: `/` and `/nuscenes`) | 2026-11-23 | Nothing obtained this session. | Not verified | From background knowledge (**NOT VERIFIED THIS SESSION**): nuScenes has six cameras, one LiDAR and five radars, and a non-commercial license. Check the official terms before any data download. The spec's LiDAR-supervision-only rule applies. |

### Spec claims checked against the pages

* **Conflict / unverified, Source 2:** the spec's Nov 22 statements (UVE, ~1B-parameter diffusion or conditional mean-flow renderer) could not be read. Nothing in this project depends on them.
* **Unsupported by Source 1:** the page describes Reality View as generative and end-to-end, but says nothing about its architecture, parameter count, or training data. Treat all Tesla internals as **UNVERIFIED**.
* **Patent status:** the spec calls US20230057509A1 a historical foundation. The fetched page lists the application as granted (US12462575B2, 2025-11-04). This does not conflict with the spec, but it is a patent claim, not a description of a shipped system.
* **CARLA 1.0 date and UE version:** consistent with the spec (Nov 17 2026; UE 5.8).
* **GPU claims:** the spec says CARLA 1.0 is demanding. The page names RTX 50-series hardware and gives no minimum. We have no CARLA runtime here.
* **Lift-Splat dataset/venue:** consistent with the spec (nuScenes-based, ECCV 2020).

---

## 2. What this project takes from each source (design only, no code reuse)

* **LSS (6):** the per-camera depth-bin distribution, lift to a frustum, and splat to a BEV grid. We implement this with our own geometry: frustum points come from `geometry.projection.unproject` and `geometry.frames.transform_points` on the calibrated rig, and BEV indices from `geometry.warp.BevGridSpec`. The model is smaller than the reference and is untrained.
* **BEVFormer (7):** the BEV temporal idea (fuse past BEV state with ego-motion). We use a ConvGRU with an ego-warp (`geometry.warp` grids) rather than transformer attention, for memory reasons on a 4 GB card.
* **GaussianFormer (8):** an object-centric, sparse scene representation for occupancy. Relevant to a later P5 option; not planned for P3 or P4.
* **Street Gaussians (9) and SplatAD (10):** explicit static/dynamic separation and view synthesis from a learned scene representation. These are reference points for the NEURAL_VIEW comparison, not dependencies. Both require CUDA rasterizers, and SplatAD also depends on LiDAR.
* **CARLA (4, 5):** the adapter must pin the server and client versions. The sensor attributes (`frame`, image size, FOV) inform the collector's contract. No CARLA is installed.
* **nuScenes (11):** the spec allows LiDAR for supervision only. Not verified, so no dataset is downloaded.

---

## 3. Comparison notes (geometry, occupancy, novel view, learned generation)

Sources for the comparisons are the fetched pages above. Items marked **NOT VERIFIED THIS SESSION** come from background knowledge and were not fetched.

### 3.1 Geometry: LSS (6) vs BEVFormer (7)
* **LSS**: explicit per-pixel depth distribution, then lift and splat. Geometry is inspectable (we can unit-test a known ego point), and the cost is dominated by the frustum tensor (see `docs/EXPERIMENTS.md`, budget section).
* **BEVFormer**: learned BEV queries with attention. Less explicit geometry, heavier compute, and it depends on an mmcv/mmdet3d stack that we do not pin here.
* **Mapping to phases**: P2 uses the explicit geometric path (IPM and z-buffer, no learning). P3 uses LSS-style lift because it keeps depth explicit and stays small. BEVFormer-style attention is a possible later ablation, not a planned dependency.
* **Caveat**: neither source is evidence of our accuracy. No metric is computed for either.

### 3.2 Occupancy: GaussianFormer (8)
* Object-centric Gaussians with splatting to dense occupancy. It targets semantic 3D occupancy with SurroundOcc-derived labels.
* **Mapping**: an optional P5 representation for the dynamic/static split. P3 uses the voxel-style BEV occupancy from the LSS heads.
* **Caveat**: our supervision would come from CARLA or the synthetic teacher, not from nuScenes labels, so GaussianFormer's pretrained weights are not transferable here.

### 3.3 Novel-view rendering: Street Gaussians (9) vs SplatAD (10)
* Both render dynamic urban scenes from a learned 3D representation and need CUDA rasterizers. SplatAD renders LiDAR as well as cameras.
* **Mapping**: P4 uses a learned image-space view generator (`NovelViewUNet`) conditioned on BEV features and the previous view, not a 3D Gaussian renderer. The Gaussian methods are a baseline for what geometry-based novel view synthesis can do, and they are not in the default path.
* **Caveat**: any Gaussian-based comparison would need its own CUDA build and would break the "no mandatory CUDA extension in core tests" rule. It stays out of scope for this work package.

### 3.4 Learned video or view generation: diffusion, flow matching, mean flow
* **NOT VERIFIED THIS SESSION**: none of these method papers were fetched. Names only: conditional diffusion, flow matching, and mean-flow style one-step or few-step generators.
* **Mapping**: P4 stage 1 is a deterministic conditional recurrent U-Net (`models/novel_view_unet.py`), trained with L1, SSIM, and visibility-masked temporal consistency. A latent flow-matching or mean-flow generator is a **design-only** option (section 5) and is not implemented.
* **Caveats**: a generative model can produce plausible but unobserved content. Every output must keep the NEURAL_UNTRAINED or NEURAL_PREDICTED label, and the UI must mark unobserved regions (spec, "observed-vs-inferred" rule). Diffusion and flow samplers need more inference steps, which affects latency on the target hardware.

---

## 4. Summary of research gaps (explicit)
1. Source 2 (Nov 22 technical details) could not be read. Tesla UVE and the ~1B-parameter renderer remain **UNVERIFIED**.
2. Source 11 (nuScenes) returned no content. Dataset terms are **UNVERIFIED** and no nuScenes data is used.
3. License text for Lift-Splat (6), GaussianFormer (8), and Street Gaussians (9) was not read. Check before any code reuse. This project reuses no third-party code.
4. No benchmark numbers from any published method are quoted in this project.

---

## 5. Design-only option: latent conditional flow matching / mean flow (NOT IMPLEMENTED)

Purpose: a possible later P4 extension, only after the U-Net baseline has a held-out evaluation.

* Image VAE (encoder and decoder) maps RGB views to a latent. A small temporal transformer predicts the flow velocity, conditioned on the same BEV and six-view features and on the previous generated latent after noise corruption.
* Sampling would integrate the learned velocity field in a few steps. Mean-flow style variants aim to reduce steps.
* Classifier-free guidance is an option, and it should be used only if justified by held-out results.
* **Gate**: needs approved GPU training, a VAE, and a checkpoint with held-out evaluation. None of these exist. `models/novel_view_unet.py::LatentFlowMatchingRenderer` raises `NotImplementedError` by design.
