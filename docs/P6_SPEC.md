# P6 SPEC: "Reality View looks into the world model's mind"

Status (2026-12-18): **P6 slice 1 CPU_READY. Not GPU-run.** Code, tests, a tiny MetaDrive dataset and CPU smokes exist.
No model has been trained to a result. No GPU, cloud, or paid resource has been used. Every number below is labelled:
MEASURED (on this workstation, with its log path), ESTIMATE, or DESIGN_ASSUMPTION.

Data label for everything in P6: **SIMULATOR_METADRIVE** (MetaDrive 0.4.3 procedural maps). It is not real driving data, not
CARLA, not a VinFast or Tesla model. A smoke result is **CPU_SMOKE_PLUMBING_ONLY**. The privileged expert is
**EXPERT_PRIVILEGED_REFERENCE** and is never presented as camera-only.

## 1. Goal and claim

A small, falsifiable driving world-model study inside ORV:

* Six surround cameras (ORV rig `configs/cameras_6.yaml`, scaled to 256x144) in MetaDrive closed loop.
* A **frozen pretrained image encoder** (DINOv2-small by default, V-JEPA 2 ViT-L as an ablation) gives per-camera tokens.
* An **action-conditioned JEPA predictor** predicts the next latent state (no pixel reconstruction). Anti-collapse uses
  **SIGReg** (LeJEPA). EMA target and "no anti-collapse" are ablations.
* **Cost heads** (collision, off-road, progress) and a **BEV-occupancy probe** (supervised by simulator occupancy at train
  time only; used for visualization, detached from the latent).
* A **CEM planner in latent space** (MPC, 2 s lookahead) is compared with **behavior cloning (BC)** on the same encoder
  features and the same data.
* Later slice: Reality View shows what the cameras see **plus** what the model imagines for the next 1-3 s (probe-decoded
  occupancy) and the candidate trajectories colored by cost.

## 2. Hypotheses (pre-registered; evaluated once on the held-out split)

| id | hypothesis | test | supported if | falsified / not supported if |
|---|---|---|---|---|
| H1 (main) | The latent CEM planner collides less than BC on unseen maps without losing route completion | paired over the same 100 held-out seeds, 3 training seeds per method | paired bootstrap 95% CI of collision_rate(WM) − collision_rate(BC) is entirely below 0, **and** the CI of route_completion(WM) − route_completion(BC) has its lower bound above −0.05 (non-inferiority margin) | the collision CI contains 0 or is above 0, or route completion is worse than the margin |
| H2 | The safety cost term is what lowers collisions | same WM checkpoint, planner with vs without collision/off-road terms | collision CI of (no-safety − full) entirely above 0 | CI contains 0 |
| H3 | SIGReg prevents latent collapse where "none" collapses, at similar prediction error | training diagnostics on val | SIGReg: per-dim latent std (z_mean_std) ≥ 0.5 after warm-up and effective rank not below 25% of its initial value; "none": z_mean_std < 0.1 | SIGReg collapses, or "none" does not |
| H4 | The probe reads occupancy from the latent better than a prior | val BEV IoU (dynamic, drivable) of the probe vs a per-cell training-frequency prior | IoU CI above the prior's | otherwise (then the visualization is labelled "not informative") |

Rules: thresholds and margins are fixed now. Test seeds 2000-2099 are not looked at during development (val only). Every
result is reported, including negative ones. A passing overfit test is plumbing, not evidence.

## 3. Data and splits

| split | MetaDrive map seeds | traffic density | use |
|---|---|---|---|
| train | 0-999: p6v2 seeds 0-199 (sigma 0.05, line termination on), p6v3 seeds 200-999 (sigma 0.2/0.05/0.1/0.3 per 200-seed block, line termination off) | 0.1 | training; subsets of 100/300/1000 maps for the data-scaling curve |
| val | 1000-1049 | 0.1 | model selection, λ tuning, early stop |
| test_heldout | 2000-2099 | 0.2 (denser, OOD in traffic) | closed-loop evaluation, once |

* Episode termination (2026-12-19): `on_continuous_line_done` is false from p6v3 on, for data and for every closed-loop eval. With MetaDrive's default (true) the PPO expert without noise left the road in 0.367 [0.200, 0.533] of 30 val episodes, mostly by touching a solid line; with false, 0.100 [0.000, 0.200] (physics-only probe, `configs/p6_metadrive.yaml`). p6v2 frames stay valid training data; their episodes simply end earlier.
* Map seeds are disjoint by construction and checked by `scripts/check_p6_dataset.py` (split leakage on seed and scene id).
  Held-out maps are unseen map layouts from the same generator (3 blocks); this is in-distribution in map type.
* Collector: `scripts/p6_collect_metadrive.py`. Expert = MetaDrive's built-in PPO expert (privileged state input). Executed
  action = expert + Gaussian noise (σ and burst options), both recorded; the expert action is the BC label.
* On-disk format = ORV schema (`docs/DATASET_SCHEMA.md`) + `nav.json` (inference-safe route waypoints) + `targets/p6_step.json`
  and `targets/occupancy.npz` (oracle). The inference loader `datasets/p6_replay.py` cannot read `targets/`.
* Control dt 0.2 s (DESIGN_ASSUMPTION). Episode cap 200 steps (40 s).
* Planned size: 200 train episodes × ~150 steps ≈ 30k frames ≈ 1.3 GB (MEASURED 43 KiB per frame, runs/p6/data/tiny).

Known data limits (MEASURED in slice 1):
* Expert is imperfect: noise-free 2 of 3 seeds reached the goal (one crash); with σ 0.1, 2 of 4. BC can at most imitate this.
* The static-obstacle channel is empty on map 3 (no static objects in this config). Road edges are not obstacles in ch0.
* Frame 0 after spawn is not reproducible across identical runs on llvmpipe (hash differs in 1 of 4 runs). Plan: drop
  frame 0 of each episode from training windows.
* nav speed uses the 3D speed norm (≈0.2 m/s reading at rest from chassis bounce). Planar speed is the planned fix
  before the real collection.

## 4. Models (configs/p6_worldmodel.yaml)

| part | default | trainable params (MEASURED count) |
|---|---|---|
| encoder | DINOv2-small, frozen, tokens pooled to 2x4 per camera (K=8, 48 tokens, 384-d), cached as float16 | 0 (≈22M frozen, not counted) |
| world model | projector + 4-layer transformer predictor (d=128, history 2, action and nav tokens), rollout H_train=3 | 873,600 |
| cost heads | attention pooling + MLP: collision, off-road, progress | 126,851 |
| occupancy probe | learned queries → 60x40 BEV (1 m), 3 classes + drivable, input detached | 87,844 |
| BC | own projector + pooling + MLP + nav → tanh action | 311,682 |
| planner | CEM, horizon 10 (2 s), population 256, 32 elites, 6 iterations, first action executed | n/a |

Target modes: `sigreg` (main; λ = 0.01 from the CPU stub protocol, **UNTUNED**, must be retuned on real features on val
using z_mean_std and effective rank, not prediction loss), `ema` (momentum 0.996), `frozen` (latent = fixed projection of
frozen features; no collapse possible; DINO-WM-style control), `none` (negative control). ENGINEERING_DECISION: with a
frozen encoder and a frozen-feature target, collapse is impossible, so SIGReg vs EMA is only meaningful with a trainable
projector; hence the four modes.

SIGReg implementation: Epps-Pulley statistic on 256 random 1-D projections, weight exp(−t²/2), 17 trapezoid knots on
[−5, 5], computed on a random subsample of ≤ 512 rows so the scale does not grow with batch size (deviation from the
reference ×N factor; recorded in `worldmodel/losses.py`).

## 5. Baselines and ablations

| run | what changes | trains | eval episodes |
|---|---|---|---|
| BC (main baseline) | same features, same data, expert labels | 3 seeds | 100 held-out × 3 |
| WM-SIGReg + CEM (main) | | 3 seeds | 100 × 3 |
| WM no-safety | planner without collision/off-road terms (same checkpoint as main seed 0) | 0 | 100 |
| WM-EMA | target_mode ema | 1 seed | 100 |
| WM-frozen | target_mode frozen | 1 seed | 100 |
| WM-none | target_mode none (diagnostic; collapse expected) | 1 seed | 0 (val diagnostics only) |
| V-JEPA 2 encoder | encoder ablation, WM main recipe | 1 seed | 100 |
| scratch CNN encoder | trainable encoder (not cacheable; most expensive) | **optional**, only if budget remains | 100 |
| expert / random / constant | references, no learning, physics-only possible | 0 | 100 each |

Metrics per episode (JSON, `src/openrealityview/closed_loop/`): success (arrive_dest), route completion, collision (any
vehicle/object crash), off-road, distance, steering smoothness, policy latency p50/p95, termination reason, renderer.
Aggregates: mean with percentile bootstrap 95% CI over episodes (2000 resamples, seed 0) and paired differences on shared
seeds. Episodes ending in `error` or `wall_timeout` are excluded and counted separately (never scored as success).

## 6. Rendering: the decision that sets the budget

MEASURED in slice 1 (`runs/p6/a2/stall/summary.json`, `runs/p6/a2/eval_*`):
* Software GL (Mesa llvmpipe), six cameras 256x144: steady **2.6-3.1 s per control step**; the first step after spawn takes
  **182-202 s**; resets ≈ 50 s; mid-episode spikes up to 117 s. No lever (LP_NUM_THREADS, traffic, shadows) helped.
  Peak RSS ≈ 5.3 GB per process. Physics only: 10-36 ms per step.
* Intel iGPU hardware GL (one diagnostic run, P6-A): ≈ 0.03 s per six-camera frame; images differ in brightness from
  llvmpipe. Not adopted (user decision).
* NVIDIA EGL on a rented GPU: **UNMEASURED.** The bundle measures it first (`render_bench`) and refuses rendered stages
  whose planned work would not fit their caps.

Rule (enforced by provenance fields and the collector refusal): training data and closed-loop evaluation must come from
**one** renderer. `SceneMetadata.generator` and every episode JSON record the backend and the GL renderer string.

Options (decision D1 for the user):
* **A. Rent-all (default in this spec):** collect, cache, train and evaluate on the rented GPU with NVIDIA EGL. One
  renderer, simplest provenance. Risk: MetaDrive EGL in a vast.ai container (`egl_selftest` fails fast, exit 23/24).
* **B. Local iGPU render + rented GPU for compute:** collection and closed-loop eval locally on the Intel iGPU (free,
  ≈ 0.03 s per frame measured once), GPU only for V-JEPA 2 caching and training. Needs the user's OK to use the iGPU for
  OpenGL (not CUDA). V-JEPA 2 closed-loop eval would then encode on CPU (ESTIMATE 1-3 s per step).
* **C. CPU only (llvmpipe):** no GPU for rendering. ESTIMATE ≈ 30k frames × 3 s + 200 × ~250 s overhead ≈ 40 h wall per
  process (two processes ≈ 20 h); eval ≈ 6 h per policy at 50 × 150 steps. Feasible for a reduced study only.

## 7. GPU budget (Option A; ≤ 20 GPU-h planned, user cap 24 GPU-h)

All values are ESTIMATES for one RTX 4090-class instance unless marked. Billing counts instance time, so the table
includes boot and transfer overhead. The bundle refuses any stage that would exceed the remaining budget.

| # | step | where | GPU-h (ESTIMATE) | basis |
|---|---|---|---|---|
| 0 | code, unit tests, tiny dataset, CPU smokes | local CPU | 0 | done in slice 1 (MEASURED) |
| 1 | λ sanity on stub features, configs, bundle build | local CPU | 0 | done / CPU |
| 2 | setup: verify bundle, preflight, env + MetaDrive install, EGL self-test, render bench | GPU box | 1.0 | bundle caps sum to 58 min |
| 3 | collection: 200 train + 20 val episodes × ≤ 200 steps (≈ 33k frames), parallel processes | GPU box | 3.0 | needs ≥ 3 steps/s aggregate; gated by render_bench |
| 4 | feature cache: DINOv2-S + V-JEPA 2 ViT-L, ≈ 200k images each | GPU box | 1.5 | JPEG decode bound; ViT-L ≈ 0.5-1 h |
| 5 | training: WM main × 3, BC × 3, EMA, frozen, none, V-JEPA 2 WM (≈ 1M-param models on cached tokens, 20k steps) | GPU box | 4.0 | 10 runs, ≤ 25 min each after λ retune on val |
| 6 | closed-loop eval: 9 rendered runs × 100 held-out episodes × ≤ 200 steps | GPU box | 6.5 | ≈ 0.7 h per run at ≥ 8 steps/s incl. CEM |
| 7 | references (expert/random/constant), physics-only | GPU box CPU | 0.3 | MEASURED 26-36 ms per step locally |
| 8 | overhead: boot, uploads/downloads, idle between stages | GPU box | 2.0 | not in stage caps |
| | **total planned** | | **18.3** | margin 1.7 to the 20 h plan, 5.7 to the 24 h cap |
| opt | scratch-CNN encoder ablation | GPU box | (+3) | only if steps 2-7 came in under budget |

Stop rules: (1) if `render_bench` shows < 3 six-camera steps/s, stop after step 2 and re-plan (Option B or a reduced study).
(2) If the main WM does not pass H3's collapse gate on val after the λ retune, do not run step 6 for it; report. (3) The
ledger hard-stops at the approved cap.

Reconciliation note: `release/p6/run_plan.yaml` (the bundle's draft, 17 enabled stages, 635 min = 10.58 GPU-h by its own
dry-run) covers setup, DINOv2 caching, 4 training runs, references and 2 rendered eval runs; it has collection disabled and
no V-JEPA 2, multi-seed or no-safety stages. It must be extended to this table before the approval request. Its
rendered-stage minute caps are ESTIMATES until `render_bench` runs.

## 8. Acceptance criteria for P6 (whole phase)

1. Dataset: train/val/test_heldout pass `check_dataset.py --no-targets` and `check_p6_dataset.py`; one renderer for all data.
2. Training: every run has run_manifest.json (config sha, cache manifest sha, git state, label) and metrics.jsonl; collapse
   gates recorded.
3. Closed-loop: per-episode JSON for every run; summary with bootstrap CIs; H1-H4 verdicts written as SUPPORTED /
   NOT_SUPPORTED / NOT_RUN.
4. Oracle separation: `tests/test_no_oracle_leak.py` and the P6 leak tests stay green; policies receive only images + nav.
5. GPU usage ≤ approved cap, from the ledger.
6. Reality View slice (later): probe occupancy and candidate trajectories labelled NEURAL_PREDICTED only for trained
   checkpoints, NEURAL_UNTRAINED otherwise.

## 9. What exists after slice 1 (code map)

* Simulator + data: `src/openrealityview/sim/` (env, rig, GL backend, occupancy, expert, writer),
  `src/openrealityview/datasets/p6_{schema,replay,oracle_loader,validate}.py`, `scripts/p6_collect_metadrive.py`,
  `scripts/check_p6_dataset.py`, `configs/p6_metadrive.yaml`.
* World model: `src/openrealityview/worldmodel/` (encoders, model, losses, heads, planner, bc, trainer, data, checkpoint),
  `scripts/p6_cache_features.py`, `scripts/p6_train.py` (GPU path refuses without ORV approval, scope `p6_train`),
  `configs/p6_worldmodel.yaml`.
* Closed loop: `src/openrealityview/closed_loop/`, `scripts/p6_closed_loop_eval.py`, `configs/p6_eval.yaml`.
* GPU bundle (not launched): `release/p6/`, `scripts/build_p6_bundle.py`, `docs/P6_REMOTE_GPU_RUNBOOK.md`.

## 10. Open risks

* MetaDrive EGL inside a vast.ai container is unverified (first stage that runs; fails fast).
* NVIDIA render rate, reset cost and the first-frame stall on hardware GL are unknown.
* λ for SIGReg is tuned on stub features only; DINOv2 features may need a different value.
* 2x4 pooled tokens per camera are coarse for a 1 m BEV probe; the visualization may be blurry (H4 decides).
* The expert's own failure rate bounds BC and the data quality.
* Simulator-to-real gap: nothing here transfers to real vehicles without real data.
