# Every architecture tried, with all parameters

This file lists each model of the project: its layers, sizes, training settings, data, planner settings and result.
Parameter counts were read from the saved checkpoints or counted from the code (December 2026), not estimated. Results come from
[`P6_FINAL_REPORT.md`](P6_FINAL_REPORT.md) and [`P6_REPORT.md`](P6_REPORT.md), settings from [`configs/p6_worldmodel.yaml`](../configs/p6_worldmodel.yaml).

## 1. Overview

| # | Architecture | Trained parameters | Trained? | Drives by | Result |
|---|---|---|---|---|---|
| 1 | **World model v1** (JEPA + SIGReg) | 1,088,295 | yes | planning | stood still: median route completion 0.008, imitation 0.471 (10 test maps) |
| 2 | v1 nav-fix, and nav-fix with a 10-step horizon | 1,088,295 | yes | planning | drives, but an incident on 10 of 10 validation maps |
| 3 | v1 ablations: fixed projector, no SIGReg, λ = 0.1 | see 4.4 | yes | not used | without SIGReg the latent nearly collapses (std 0.10 against 0.98) |
| 4 | **World model v2** (5 cost heads + behaviour prior) | 1,858,101 | yes, 3 seeds | planning | incidents on 40% of 30 maps, imitation 17% |
| 5 | v2 ablations: no absorbed incidents; no dense-traffic data | 1,858,101 | yes | not used | without absorbed incidents the collision head fails offline |
| 6 | **World model v3** (v2 + 2,017 what-if branches) | 1,858,101 | yes | planning, data collection only | offline check failed: AUROC 0.649, 0.80 needed |
| 7 | **World model v4** (v3 + 899 branches of its own incidents) | 1,858,101 | yes | not driven | offline check failed: AUROC 0.755, 0.80 needed |
| 8 | **Behaviour cloning (BC)** | 311,682 | yes, 3 seeds | directly | best learned driver: route completion 0.554, collisions 50% (100 maps) |
| 9 | LAW-style (BC + latent prediction loss) | 311,682 + 419,584 in training only | yes | directly | 0.509, collisions 73%: the extra loss does not help |
| 10 | TD-MPC2-style (value head, no SIGReg) | 1,214,888 | yes | planning | same inverted throttle preference as v1 |
| 11 | Optical flow and longer history (probes) | small probes | yes, CPU | no | +0.001 and −0.001 AUROC, +0.03 needed |
| 12 | LSS-style BEV model | 142,219 | **no** (12 CPU steps only) | no | no result |
| 13 | Novel-view U-Net renderer | 871,283 | **no** | no | no result |
| 14 | Camera geometry without learning | 0 | nothing to train | no | drivable-area IoU 0.852 on synthetic test scenes |
| 15 | Flow-matching renderer; V-JEPA 2 encoder | design; code without a run | **no** | no | no result |

Numbers 1 to 11 share the same frozen image encoder and are in the driving track (P6). Numbers 12 to 15 belong to the reconstruction track (P0 to P5).

## 2. What every driving model shares

### 2.1 Input

| Item | Value |
|---|---|
| Cameras | 6: front, front left, front right, rear, rear left, rear right |
| Image | 256 × 144 pixels, RGB, 5 per second |
| Horizontal field of view | front 80°, sides and rear corners 90°, rear 100° ([`configs/cameras_6.yaml`](../configs/cameras_6.yaml)) |
| Route and speed ("nav") | 11 numbers: 5 route points (x, y) seen from the car, and the car's own speed |
| Action | 2 numbers in [−1, 1]: steering, throttle or brake |
| Control step | 0.2 s |
| Not used | lidar, radar, a map image, positions of other vehicles |

### 2.2 Image encoder: DINOv2-S, frozen

| Item | Value |
|---|---|
| Model | `facebook/dinov2-small`, revision `ed25f3a3…`, weights checked by SHA-256 |
| Parameters | 22,056,576, none of them trained here |
| Layers, heads, width, MLP ratio | 12, 6, 384, 4 |
| Patch size | 14 |
| Input after resizing | 224 × 392, which gives 16 × 28 patches |
| Pooling | average to 2 × 4 per camera |
| Output | 6 cameras × 8 tokens = **48 tokens of 384 numbers** per moment |

### 2.3 Data flow

```
6 images 256×144 ─► DINOv2-S (frozen) ─► 48 × 384 ─► projector ─► latent z: 48 × 128
                                                                      │
              z(t−1), z(t), action, nav ─► predictor ─► z(t+1) ─► … ─► z(t+10)      2 s of imagination
                                                                      │
                                    cost heads ─► collision, leaving the road, progress
                                                                      │
                                    CEM planner ─► best of the candidate plans ─► first action is driven
```

## 3. Building blocks

Formulas use S = 48 tokens, d = 128, nav = 11, Q = 4 queries.

### 3.1 World model core (873,600 parameters)

| Part | Layers | Parameters |
|---|---|---|
| Projector | Linear 384 → 128, for each token | 49,280 |
| Action embedding | Linear 2 → 128 | 384 |
| Nav embedding | Linear 11 → 128 | 1,536 |
| Learned positions | 98 × 128 (2 frames × 48 tokens + action + nav) | 12,544 |
| Predictor | Transformer encoder: 4 layers, 4 heads, MLP 512, GELU, norm first, dropout 0 | 793,088 |
| Output | LayerNorm + Linear 128 → 128, added to the last frame (residual) | 16,768 |

It predicts one step ahead: `z(t+1) = z(t) + head(predictor([z(t−1), z(t), action, nav]))`, and is applied again on its own output for longer horizons.

### 3.2 Attention pooling (23,424 parameters)

Four learned queries read the 48 tokens (LayerNorm, key Linear 128 → 128, learned positions). The output joins the four results and the mean token: 5 × 128 = 640 numbers.

### 3.3 Cost head (126,851 parameters each)

Attention pooling (640) + nav through Linear 11 → 32 and GELU → Linear 672 → 128, GELU, Linear 128 → 128, GELU → Linear 128 → 3: collision logit, off-road logit, progress in metres per step.

### 3.4 Behaviour prior (262,402 parameters, from v2)

Attention pooling + nav (32) → Linear 672 → 256, GELU, Linear 256 → 256, GELU, Linear 256 → 2, tanh. Learns the expert's action from the latent. Its gradient does not reach the latent.

### 3.5 Occupancy probe (87,844 parameters)

A window into the latent, not used for driving. One learned query for each of the 60 × 40 cells (1 m) reads the tokens (width 32) and gives three classes and drivable area. Its gradient does not reach the latent.

### 3.6 Value head (126,593 parameters, only TD-MPC2-style)

Same shape as a cost head with one output.

## 4. World model v1 (`gpu_main`) and its variants

### 4.1 Architecture

World model core 873,600 + one cost head 126,851 + occupancy probe 87,844 = **1,088,295**.

### 4.2 Training

| Setting | Value |
|---|---|
| Loss | one-step prediction + rollout prediction + cost heads + probe, weight 1 each, + λ · SIGReg |
| SIGReg (keeps the latent from collapsing) | λ = 0.01, 256 random directions, at most 512 samples |
| Target | the projector's own output, with gradient |
| Training horizon | 3 steps (0.6 s), history 2 |
| Nav in the rollout | **the recorded future nav: this was the leak** |
| Collision and off-road label | incident within the next 5 steps |
| Class weight of incidents | automatic, at most 50 |
| Optimiser | AdamW, learning rate 3e-4, weight decay 0.01, gradient clip 1.0 |
| Batch, steps | 16, 20,000 (best checkpoint: 18,000) |
| Data | 1,000 maps, 171,068 windows |
| Time | 28 min on an RTX 4090 |

### 4.3 Planner (CEM)

| Setting | v1 | v2 | drives that collected v4's data |
|---|---|---|---|
| Horizon | 10 steps = 2 s | same | same |
| Candidate plans per round | 256 | 128 | 128 |
| Best plans kept | 32 | 16 | 16 |
| Rounds | 6 | 6 | 6 |
| Start spread, smallest spread | 0.5, 0.05 | same | same |
| Discount γ | 0.95 | 0.95 | 0.95 |
| Weights: collision, off-road, progress | 1, 1, 0.5 | same | same |
| Weight of the behaviour prior | none | 10 (chosen on 20 validation maps) | 3 on three of four maps, 10 on the fourth |
| Weight of disagreement between heads | none | 0 (chosen) | 0 |
| An imagined incident lasts to the end of the plan | no | yes | yes |
| Time per step on the RTX 3050 | not recorded here | about 1.0 s | 1.01 s (median) |

`cost = Σ γᵏ (collision + off-road − 0.5 · progress) + w_prior · mean ‖action − prior‖² + w_uncertainty · disagreement`

### 4.4 Variants of v1

| Variant | Change | Finding |
|---|---|---|
| λ sweep | λ = 0.003, 0.01, 0.03, 0.1; 3,000 steps each | effective rank 27, 38, 51, 61; relative prediction error 0.07, 0.12, 0.22, 0.40 |
| Fixed projector (`abl_frozen`) | random fixed projection of the DINOv2 tokens, no SIGReg | ablation of the learned latent |
| No SIGReg (`abl_none`) | nothing prevents collapse | latent std 0.103 against 0.983 |
| Nav-fix | the present nav is held, as in planning | throttle has the right sign; floors it; 10 of 10 maps end in an incident |
| Nav-fix, 10-step horizon | training horizon 10 (164,073 windows, 46 min) | 10 of 10 incidents |
| Nav-fix + imitation prior in the planner | weight 0.3 or 1.0 | 10 of 10 incidents, slightly farther |

## 5. World model v2 (`gpu_v2`)

### 5.1 What changed in the network

One cost head became **five** (634,255 parameters). Each is trained without one fifth of the scenes, and their mean is used. The behaviour prior was added (262,402).
Core 873,600 + heads 634,255 + prior 262,402 + probe 87,844 = **1,858,101**.

### 5.2 What changed in training

| Setting | v1 | v2, v3 and v4 |
|---|---|---|
| Training horizon | 3 | 10, as in planning |
| Nav in the rollout | recorded future | present value, held |
| Windows | stop at the incident | run past it, the incident state is repeated ("absorbed") |
| Incident label | within 5 steps | this step |
| Share of windows with an incident | as in the data | 25% |
| Largest class weight | 50 | 10 |
| Validation windows | the first 256 | 1,024, evenly spread, every 500 steps |
| λ, optimiser, batch, steps | | unchanged |

### 5.3 Data and time for each version (training seed 0)

| | v2 | v3 | v4 |
|---|---|---|---|
| Training scenes | 1,400 | 3,251 | 4,150 |
| Training windows | 213,427 | 231,674 | 242,397 |
| Windows with an incident | 5,285 | 8,006 | 9,995 |
| New data | 440 dense-traffic episodes | 2,017 what-if branches | 899 branches from v3's own incidents |
| Best checkpoint (step) | 19,500 | 18,000 | 18,000 |
| Training time on the RTX 3050 | 115 min | resumed at step 6,559; the rest took 76 min | 104 min |
| GPU hours of the whole version | 24.7 | 2.6 | 8.6 |

A *branch* replays a recorded drive exactly, up to 1, 2 or 3 seconds before its incident. The car then really does something else: brakes hard, brakes gently, brakes and steers, or lets the expert drive.

**v3 and v4 have exactly the network, the losses and the 20,000 steps of v2.** Only the data differs, so the effect of the data can be read directly.

### 5.4 Results of the offline check

"Does the model rank the recorded course, hard braking and gentle braking in the right order?" 0.5 is guessing, 1 is perfect.

| States | v3 | v4 | Needed |
|---|---|---|---|
| Rule for v3: 40 drives of two earlier sources | **0.649** | | 0.80 |
| Rule for v4: 40 incident drives of v3 on unseen maps | 0.597 | **0.755** [0.68, 0.82] | 0.80 |

The second row favours v4, because those drives are v3's own failures.

### 5.5 Ablations of v2

| Variant | Change | Finding |
|---|---|---|
| `gpu_v2_noabsorb` | windows stop at the incident, 5-step label | predicted collision before real collisions 0.0002, the check fails |
| without the dense-traffic data | 166,508 windows | predicted collision before real collisions 0.21, 0.30 needed: the check fails |

## 6. Baselines

### 6.1 Behaviour cloning (311,682 parameters)

| Part | Layers | Parameters |
|---|---|---|
| Projector | Linear 384 → 128 | 49,280 |
| Attention pooling | 4 queries + mean token | 23,424 |
| Nav | Linear 11 → 32, GELU | 384 |
| Policy | Linear 672 → 256, GELU, Linear 256 → 256, GELU, Linear 256 → 2, tanh | 238,594 |

It sees one moment only, no history. Learning rate 1e-3, 20,000 steps, batch 16, 5 minutes on the RTX 4090 and 12 on the RTX 3050. It was trained with 100, 300 and 1,000 maps: collisions fell from 80% to 64% to 38% (seed 0).

### 6.2 LAW-style

The BC network plus a small predictor used in training only: Transformer with 2 layers, 4 heads, MLP 512 (419,584 parameters). It predicts the next latent; loss weight 1.0. At driving time it equals BC in size and speed.

### 6.3 TD-MPC2-style (`abl_tdmpc`, 1,214,888 parameters)

World model v1 with three changes: the target carries no gradient, λ = 0, and a value head learns the cost beyond the 2-second horizon by TD(0). The planner adds `γᴴ · V(z_H)`. It is an approximation: no Q-ensemble, no policy prior, CEM instead of MPPI.

### 6.4 References without learning

The privileged expert of MetaDrive (reads the simulator state), constant throttle and random actions.

### 6.5 Closed loop, 100 held-out maps, v1 data

| Driver | Route completion | Collisions |
|---|---|---|
| Expert (sees the simulator state) | 0.577 [0.533, 0.623] | 31% |
| BC, 3 seeds pooled | 0.554 [0.514, 0.593] | 50% |
| LAW-style | 0.509 [0.464, 0.556] | 73% |
| BC, 100 maps only | 0.483 [0.435, 0.531] | 80% |
| Constant throttle | 0.318 [0.284, 0.352] | 28% (72% leave the road) |

## 7. Probes: is information missing in the input?

Small networks on the same frozen tokens, trained on CPU. They answer a question before GPU time is spent.

| Setting | Value |
|---|---|
| Network | LayerNorm + Linear (384 × frames) → 64, optional flow Linear → 64, attention pooling with 4 queries, Linear → 128, GELU, dropout 0.2, Linear → 1 |
| Optical flow | OpenCV DIS between two frames, pooled to the token grid: mean u and v, magnitude, spread, expansion |
| Training | AdamW, one-cycle up to 2e-3, weight decay 0.05, 384 steps, batch 256, 5 folds by map, 3 seeds |
| Data | 1,942 braking branches on 300 maps |

| Input | AUROC "will braking avoid it?" | Gain |
|---|---|---|
| 2 frames, as the model has | 0.841 | |
| 2 frames + optical flow | 0.842 | +0.001 [−0.018, 0.019] |
| 5 frames | 0.840 | −0.001 [−0.019, 0.024] |

An earlier probe asked a different question, "is a collision coming within 2 s?". There flow gave +0.038 average precision [0.015, 0.059].

## 8. Reconstruction track

### 8.1 Camera geometry (no learned weights)

Road from colour and lane marks → ground depth from a flat road, obstacle depth from the point where it touches the ground plus a plane sweep → coloured 3D points → bird's-eye grid 60 × 40 m at 0.25 m (240 × 160 cells), carried over time by the car's own motion → tracks. Details: [`ARCHITECTURE.md`](ARCHITECTURE.md).

### 8.2 LSS-style BEV model (142,219 parameters, untrained)

| Part | Layers | Parameters |
|---|---|---|
| Image backbone | 4 convolutions 3×3 with batch norm: 3 → 16 → 32 → 64 → 64, stride 8 in total | 60,688 |
| Neck | 1×1 convolution to 64 context channels + 48 depth bins (1 to 60 m) | 7,280 |
| Lift and splat | each pixel spread over its depth bins into the 240 × 160 grid | 0 |
| BEV encoder | 3×3 convolution 64 → 32, stride 2 | 18,496 |
| Time | convolutional GRU, 32 channels, 4 frames, moved with the car | 55,392 |
| Heads | drivable, moving objects, 8 classes, uncertainty | 363 |

Prepared settings: AdamW 3e-4, weight decay 1e-4, cosine with 20 warm-up steps, 10 epochs of 51 steps. The only run was 12 steps on CPU to test the code (validation IoU 0.0).

### 8.3 Novel-view U-Net (871,283 parameters, untrained)

| Part | Parameters |
|---|---|
| Encoder: 4 double convolutions, 36 → 16 → 32 → 64 → 128 channels | 298,752 |
| Camera pose (16 numbers) and six-camera features → 64 → 128 | 38,208 |
| Convolutional GRU at the bottleneck, 64 channels, and its 1×1 fusion | 340,288 |
| Decoder: 3 double convolutions with skip connections | 193,984 |
| Output 1×1 → RGB, sigmoid | 51 |

Input: BEV features in the virtual view (32), previous picture (3), visibility (1). Output 288 × 512.

### 8.4 Written down, never run

* **Flow-matching renderer:** a design. Creating it raises `NotImplementedError`.
* **V-JEPA 2 encoder** (`facebook/vjepa2-vitl-fpc64-256`): the adapter exists, no run used it.
* **Encoder trained from scratch:** small CNN with 4 strided convolutions, for tests and as a planned ablation.

## 9. What comparing them taught

1. **Data and training rules mattered more than size.** v2, v3 and v4 are the same network. New data alone moved the offline score from 0.597 to 0.755 on the same drives.
2. **Every input must exist at planning time.** One leaked number, the future speed, decided v1.
3. **A larger input did not help** on the open question: flow and five frames changed the score by 0.001.
4. **The small imitation model is still the best driver.** It has a sixth of the trained parameters of v4 and needs no search at driving time.

## 10. Where the code is

| Part | File |
|---|---|
| World model, projector, attention pooling | [`worldmodel/model.py`](../src/openrealityview/worldmodel/model.py) |
| Cost heads, prior, occupancy probe | [`worldmodel/heads.py`](../src/openrealityview/worldmodel/heads.py) |
| Planner and its cost | [`worldmodel/planner.py`](../src/openrealityview/worldmodel/planner.py) |
| Losses, SIGReg | [`worldmodel/losses.py`](../src/openrealityview/worldmodel/losses.py) |
| Encoders | [`worldmodel/encoders.py`](../src/openrealityview/worldmodel/encoders.py) |
| BC, LAW-style, TD-MPC2-style | [`worldmodel/bc.py`](../src/openrealityview/worldmodel/bc.py), [`methods/`](../src/openrealityview/methods) |
| Probe | [`scripts/p6_brake_probe.py`](../scripts/p6_brake_probe.py) |
| BEV model, U-Net | [`models/lss_bev.py`](../src/openrealityview/models/lss_bev.py), [`models/novel_view_unet.py`](../src/openrealityview/models/novel_view_unet.py) |
| All settings | [`configs/p6_worldmodel.yaml`](../configs/p6_worldmodel.yaml), [`configs/p3_pilot.yaml`](../configs/p3_pilot.yaml) |
