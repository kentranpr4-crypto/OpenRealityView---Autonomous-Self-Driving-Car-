# P3-G0 LSS-BEV model audit (WP P3G0-MODEL)

Scope: `src/openrealityview/models/lss_bev.py`, new `models/p3_heads.py`, tests `tests/test_p3_model.py`, `tests/test_p3_model_audit.py`.
Status: DESIGN + CODE, UNTRAINED. Everything here is CPU-measured or derived from code and documentation. No performance claim.
No GPU, no download, no training, no checkpoint. Labels: **MEASURED** (run here, log in `docs/logs/p3g0_model_*.log`),
**EXACT** (derived by hand or by an identity, shown by a test), **DESIGN_ASSUMPTION** (a choice that could be wrong),
**DOC** (taken from the installed torch 2.14.1+cpu documentation; not executed on CUDA).

---

## 0. Summary of findings

| # | Finding | Label | Status |
|---|---|---|---|
| F1 | Ego-warp direction is CORRECT (forward, left yaw, right yaw, combined) with numbers in section 3. | MEASURED + EXACT | no change needed |
| F2 | Batch > 1 per-sample warp fix (P26) is correct and is now detected by a mutation test (old behaviour gives a 7.5e-4 batch-row difference vs 1e-5 tolerance). | MEASURED | verified |
| F3 | Under `torch.use_deterministic_algorithms(True)` on CUDA, the model backward RAISES in `grid_sample` backward and in `F.interpolate(bilinear)` backward. `index_add_` (splat) is deterministic-listed. | DOC | fixed as opt-in options `warp_impl="gather"`, `head_upsample="fixed_conv"`; CPU-equal (MEASURED). CUDA not run. |
| F4 | `F.cross_entropy` (NLLLoss) on CUDA is listed as raising under deterministic mode. | DOC | `depth_ce_loss` uses log_softmax + gather; value and gradient equal `F.cross_entropy` (test U10). |
| F5 | Zero padding in `grid_sample` makes out-of-grid warped cells indistinguishable from real zeros; boundary cells are partially blended with zeros. | MEASURED | new `warp_valid` output (aux only). Default forward unchanged. |
| F6 | BatchNorm in train mode couples samples in a batch; `bev_enc` BN is called once per frame, so its running stats update T times per forward. | MEASURED | documented; trainer must use `eval()` for evaluation. Alternative proposed (GroupNorm, same parameter count). |
| F7 | An unbounded loss-attenuation term for an aleatoric log-variance has no floor (minimum at s = log BCE, value 1 + log BCE, which tends to -inf). | EXACT | `bounded_log_variance` (tanh bound, floor = -s_max). |
| F8 | The config `losses.uncertainty_bce` already declares "BCE on drivable prediction error". This is an error-prediction head, not an aleatoric one. | EXACT (from config text) | recommend option A (error prediction) as the primary semantics. |
| F9 | fp16 scatter-add accumulation error on the CPU emulation is small for this data (max relative 9e-4). | MEASURED (CPU, not CUDA) | no change; re-measure on GPU is an approval item. |
| F10 | Default parameter count is 142,219 and is unchanged. Default forward is bit-identical to the P26 code. | MEASURED | verified (log `p3g0_model_bitcheck_vs_p26.log`). |

No correctness bug was found in the default forward path beyond the P26 batch fix, which is verified.

---

## 1. Frames and conventions

| item | convention | source | label |
|---|---|---|---|
| ego / world | X forward, Y left, Z up (REP-103-like), metres | `geometry/frames.py` | EXACT (code) |
| camera | OpenCV optical: X right, Y down, Z forward | `geometry/frames.py` | EXACT (code) |
| transform naming | `T_a_b` maps frame b coordinates into frame a | `geometry/frames.py` | EXACT (code) |
| yaw | `Rz(yaw)`; yaw > 0 turns LEFT (CCW seen from above) | `frames.rot_z`, `rotation_from_ypr` | EXACT (code) |
| BEV grid (0.25 m) | `row = floor((x_max - x)/res)`, `col = floor((y_max - y)/res)`; row 0 = FRONT, col 0 = LEFT (+Y). X in [-30,30), Y in [-20,20) -> 240 x 160 | `geometry/warp.py` `BevGridSpec` | EXACT (code); test_torch_models checks left -> smaller column |
| state grid (0.5 m) | same convention, `bev_stride=2` -> 120 x 80 | `configs/train_bev.yaml`, `BevGridSpec(res*2)` | EXACT |
| cell centres | `x = x_max - (row+0.5) res`, `y = y_max - (col+0.5) res` | `warp.py` | EXACT |
| heads upsample | bilinear x2, `align_corners=False`: state cell r is centred on output rows 2r and 2r+1 | `lss_bev.py` | EXACT (identity of the align_corners=False mapping) |
| image pixel | pixel CENTRES at integers (OpenCV). `scale_intrinsics` maps `u' = (u+0.5)*s - 0.5` | `lss_bev.scale_intrinsics`, `projection.py` docstring | EXACT (derivation); area resize in data pipeline is the same convention |
| feature cell (r,c) | receptive-field centre at network pixel `(8r, 8c)` = `c*stride` (not `(c+0.5)*stride - 0.5`) | `lift_scatter_index`; measured centroid in `test_feature_cell_receptive_field_is_at_stride_times_index` | MEASURED (existing test) |
| depth | Z-DEPTH along the optical axis (not ray length). `unproject(uv, d, K)` gives optical z = d | `projection.py`, `docs/DATASET_SCHEMA.md` line 53 | EXACT (code and schema) |
| depth bins | `linspace(min_m=1, max_m=60, D=48)` bin CENTRES. Spacing 59/47 = 1.2553 m. Nearest-centre quantisation error is at most 0.628 m | `depth_bin_values` | EXACT (arithmetic) |
| intrinsics | `K_net = scale_intrinsics(K, (W_src,H_src), (256,144))`, sx = 256/W_src, sy = 144/H_src | `lift_scatter_index` | EXACT (code) |
| ego motion | `T_egot_egoprev = inv(T_world_ego_t) @ T_world_ego_prev` maps previous-ego points into current ego (`relative_ego_transform`) | `geometry/warp.py` | EXACT (code) |

Data pipeline (P26 audit section 3.1) builds `warp_grids` with exactly `ego_warp_grid(relative_ego_transform(T_world_ego_t, T_world_ego_{t-1}))`. This matches the direction verified in section 3.

---

## 2. Tensor shapes at every stage (default config, `configs/train_bev.yaml`)

Input: `images` (B, T, N, 3, 144, 256) float32 in [0, 1]; `scatter_index` (N, D, Hf, Wf) int64 = (6, 48, 18, 32);
`warp_grids` (B, T-1, 120, 80, 2) float32 or shared (T-1, 120, 80, 2). Table values MEASURED (B=1, T=2 run, `p3g0_model_audit_measure.log`).

| stage | tensor | shape (MEASURED) | notes |
|---|---|---|---|
| stem (s2) | `ConvBNReLU(3->16)` | (1·T·N=12, 16, 72, 128) | stride 2 |
| block1 (s2) | `ConvBNReLU(16->32)` | (12, 32, 36, 64) | |
| block2 (s2) | `ConvBNReLU(32->64)` | (12, 64, 18, 32) | total stride 8 |
| block3 (s1) | `ConvBNReLU(64->64)` | (12, 64, 18, 32) | |
| neck (1x1) | `Conv2d(64 -> C+D = 112)` | (B·T·N, 112, 18, 32) | channels 0..63 context, 64..111 depth logits |
| depth prob | softmax over D | `depth_prob` (B, T, N, 48, 18, 32) | new view in `forward_with_aux`; sums to 1 over dim 3 (test A1) |
| frustum | `prob[d] * ctx[c]` | (B, T, N, 64, 48, 18, 32) | |
| splat input (one frame) | `frustum[:, t]` | (B, N, 64, 48, 18, 32) -> (B, 64, N·D·Hf·Wf = 165,888) | permute+reshape, order matches index |
| splat output | `index_add_` into (B, 64, 240·160 + 1 dummy) | (B, 64, 240, 160) | dummy column 38,400 dropped |
| bev_enc | 3x3 s2 conv + BN + ReLU, 64 -> 32 | (B, 32, 120, 80) | 0.5 m state |
| hidden state h | ConvGRU, hidden 32 | (B, 32, 120, 80) | warp via `grid_sample`/gather before each update t>=1 |
| warp grid per step | `ego_warp_grid` | (B, 120, 80, 2) | `grid[...,0]` = column (x), `[...,1]` = row (y), align_corners=False |
| heads (1x1) | `Conv2d(32 -> 11)` | (B, 11, 120, 80) | 11 = drivable 1 + dynamic 1 + semantic 8 + uncertainty 1 (MEASURED `heads.out_channels`) |
| upsample x2 | bilinear | (B, 11, 240, 160) | |
| output `drivable` | slice 0 | (B, 1, 240, 160) | logit |
| output `dynamic` | slice 1 | (B, 1, 240, 160) | logit |
| output `semantic` | slice 2..9 | (B, 8, 240, 160) | logits |
| output `uncertainty` | slice 10 | (B, 1, 240, 160) | logit, no target in the baseline |
| aux `depth_logits` | neck channels 64..111 reshaped | (B, T, N, 48, 18, 32) | new, `forward_with_aux` only |
| aux `depth_prob` | softmax | (B, T, N, 48, 18, 32) | new |
| aux `warp_valid` | validity per warp step | (B, T-1, 1, 120, 80) bool | new; (B, 0, 1, 120, 80) when T = 1 |

Parameters (MEASURED): total 142,219. Groups: backbone 67,968; lift/splat 0; bev_encoder 18,496; temporal (ConvGRU) 55,392; heads 363.
The ConvGRU count matches the budget formula 3·((32+32)·32·9 + 32) = 55,392.

Lift/splat sparsity (MEASURED, six cameras, 144x256, D=48): of 165,888 scatter entries, 63,653 (38.4 %) land in the BEV grid and
102,235 (61.6 %) go to the dummy index. 22,432 of 38,400 BEV cells (58.4 %) receive at least one contribution. Per camera the touched
cells are 3,740 / 4,074 / 4,097 / 5,933 / 4,355 / 4,306. Contributions per touched cell: min 1, median 2, p99 13, max 90 (MEASURED,
`docs/logs/p3g0_model_audit_measure.log`, test `test_audit_scatter_coverage_measured`).

---

## 3. Ego-warp direction: derivation and numerical verdict

**Derivation (EXACT).** `ego_warp_grid(spec, T)` maps each CURRENT cell centre `p_t` to `pts_prev = inv(T) @ p_t` and samples the
PREVIOUS hidden state there. So `T` must map previous-ego points into the current ego frame: `p_t = T @ p_prev`.
With `T = relative_ego_transform(T_wt, T_wp) = inv(T_wt) @ T_wp`, a static world point `w` has `p_prev = inv(T_wp) w` and
`p_t = inv(T_wt) w`, so `p_t = T @ p_prev`. The code is consistent with this.

**Physical expectation used as ground truth.** A static world point `w` seen from the current ego pose `T_wt` sits at
`inv(T_wt) @ w`. This expectation does not use the warp code. Test: a Gaussian blob (sigma 0.6 m) is placed in the previous
state at the point's previous position; the warped map's weighted centroid must equal `inv(T_wt) @ w`.

| case (prev pose = I, world point w = (10, 0) unless stated) | warped centroid (x, y) | physical (x, y) | error | sign check |
|---|---|---|---|---|
| forward +2 m (`T_wt = translate(2,0,0)`) | (8.000, -0.000) | (8.000, 0.000) | 0.000 m | content moves REARWARD (x 10 -> 8); row index +4 (test_ego_warp_forward_motion_shifts_static_content_toward_rear, existing) |
| yaw LEFT +30 deg (`T_wt = Rz(+30)`) | (8.658, -4.999) | (8.660, -5.000) | 0.002 m | point goes to the RIGHT (y < 0); column index increases |
| yaw RIGHT -30 deg | (8.658, 4.999) | (8.660, 5.000) | 0.002 m | point goes to the LEFT (y > 0) |
| forward 2 m + yaw left 30 deg, w = (10, 3) | (8.427, -1.400) | (8.428, -1.402) | 0.002 m | combined |

Source: `docs/logs/p3g0_model_warp_probe.log` (scratch script) and `docs/logs/p3g0_model_audit_measure.log` (tests). Tests
W1..W4 in `tests/test_p3_model.py` assert these with tolerance 0.02 m.

**Verdict: CORRECT.** The sign of forward motion (rearward shift) and of yaw (left yaw moves content right) are both physically right.
The 0.002 m residual comes from Gaussian sampling on the 0.5 m grid, not from a convention error. The data pipeline builds the grids
with the same `relative_ego_transform` (P26 audit section 3.1).

**Identity check (MEASURED):** `ego_warp_grid(spec, I)` reproduces the cell-centre normalisation to 2.4e-8, and `grid_sample` with
identity returns the input (existing test).

---

## 4. Batch > 1: per-sample warp fix (P26) verified

The P26 bug: `forward` used `warp_grids[t-1]` of sample 0 for the whole batch when grids were shared, so for batch > 1 every sample
received sample 0's ego motion. The fix accepts `(B, T-1, R, C, 2)` per-sample grids; `(T-1, R, C, 2)` shared grids still work.

Verification:
* B1 (`test_B1_batch_rows_equal_single_sample_runs_with_different_motions`): batch of 2 with different motions equals the two single-sample runs, atol 1e-5, all four outputs. PASS.
* B2 (`test_B2_mutation_the_old_shared_grid_bug_is_detected`): emulates the old behaviour (sample 0's grid for all). Batch row 1 then differs from its own single run by 7.5e-4 (MEASURED). That is 75 times the B1 tolerance, so B1 would catch the bug. PASS.
* B3: shared grids equal the same grids repeated per sample.
* The existing smoke test `test_per_sample_warp_grids_are_batch_independent` uses real fixture data.

Caveat (EXACT): in train mode the batch is not independent (see F6). The B1 check is in eval mode.

---

## 5. Valid masks

**5.1 Lift (scatter).** Out-of-grid entries hold the dummy index `rows*cols = 38,400`; `splat` allocates `n_bev + 1` columns and drops the
last one. EXACT (code) and `test_lss_splat_is_exact_scatter_sum` (NumPy reference, mass conservation). The lift is sparse: 58.4 % of cells
are touched (section 2). The unmapped 41.6 % are handled by the encoder/GRU, not by a mask (P26 challenge C2 still applies).

**5.2 Temporal warp.** `grid_sample(..., padding_mode="zeros")` returns 0 for out-of-grid neighbours. Two problems:
1. A cell whose source is fully outside is set to 0. A genuine hidden activation can also be 0, so the GRU cannot tell them apart.
2. A cell whose bilinear neighbours are partly outside is blended with zeros (partial value), and nothing marks it.

Measured (test V1, V2): with 2.0 m forward motion, exactly the front 4 rows (x in (28, 30)) are invalid at 0.5 m. With 2.25 m, one row
straddles the edge and gets fractional values (`w` strictly between 0 and 1) that `warp_validity` flags as invalid. Test V3: identity motion
is fully valid.

**Implemented (opt-in):** `LSSBEV.warp_validity(grid) -> bool (B, 1, R_s, C_s)` (sample a ones-map with the same grid; valid iff the weight
is above 1 - 1e-5). `forward_with_aux` returns `warp_valid (B, T-1, 1, R_s, C_s)`. The default `forward` does NOT use it.

**Proposal (DESIGN_ASSUMPTION), for the trainer owner:**
* Do not feed validity into the GRU by default. Adding a channel changes the GRU input width and the parameter count (not allowed by the contract). The GRU can learn from zeros.
* Report the fraction of valid warped cells per step as a diagnostic (for example on the held-out split).
* Optional: mask a temporal-consistency or auxiliary loss to cells where `warp_valid` is True for all warp steps. The loss is not masked by default.

---

## 6. BatchNorm

| module | count | train mode statistics | eval mode |
|---|---|---|---|
| `stem.bn`, `block1.bn`, `block2.bn`, `block3.bn` | 4 | over the B·T·N images in one call (e.g. 1·4·6 = 24 images, many spatial positions) | running stats |
| `bev_enc.bn` | 1 | over B x 120 x 80 per call; the call happens once PER FRAME | running stats |

MEASURED (test N1): one train-mode forward with T = 3 increments `bev_enc.bn.num_batches_tracked` by 3 and `stem.bn` by 1. So the running
averages of `bev_enc` are updated T times per step (effective momentum about T times larger than configured, time constant about
1/(momentum * T) steps). This is not a correctness bug. Report it as a known property. Alternatives (DESIGN_ASSUMPTION): GroupNorm (same
number of affine parameters, 2C, so the parameter count stays 142,219; no running stats) for `bev_enc`.

Batch size 1 (config `batch.size: 1`): the backbone BN has 24 images per call, which is enough. The `bev_enc` BN is computed over 9,600
spatial positions per channel, but 41.6 % of the BEV cells receive no splat contribution (MEASURED, section 2), so the statistics
include many structural zeros. Not a bug; a design note (C2 in P26 audit).

MEASURED (test N2): in train mode, sample 0's output changes when sample 1 changes (max change > 1e-4). In eval mode it does not
(change <= 1e-6). Consequence: train-mode batch outputs are not per-sample functions. Evaluation must use `eval()`.

---

## 7. Determinism on CUDA

Sources: torch 2.14.1+cpu `torch.use_deterministic_algorithms.__doc__` (DOC; installed version, not run on a GPU). Tests G1..G4
exercise the CPU equivalents only.

| op in the model or the loss | in the model/loss? | torch 2.14 doc status | effect | what this WP does |
|---|---|---|---|---|
| `index_add_` (splat) | yes | "will act deterministically" when mode=True | without the mode flag, CUDA float atomics give run-to-run differences | CPU is bitwise repeatable (G4, MEASURED). Nothing else needed. |
| `grid_sample` backward (warp) | yes, when the hidden state requires grad | "will throw a RuntimeError" when mode=True | model backward RAISES on CUDA in deterministic mode | `warp_impl="gather"` (gather/scatter_add, deterministic-listed). CPU equal to grid_sample: max abs diff 4.5e-8 (G1, G2, MEASURED). |
| `F.interpolate` bilinear backward (head x2) | yes | "will throw" for bilinear, when differentiating CUDA | model backward RAISES on CUDA in deterministic mode | `head_upsample="fixed_conv"` (replication pad + fixed depthwise conv_transpose2d, no parameters). CPU equal to interpolate, max abs diff 1.2e-7 for the upsample (H1, MEASURED); model outputs equal within 1e-5 (H2). |
| `Conv2d`, `ConvTranspose2d`, `ReplicationPad2d` | yes | "will act deterministically" | none | none |
| `BatchNorm2d` | yes | not in either list | unknown (not verified) | none; NOT_VERIFIED |
| `NLLLoss` / `F.cross_entropy` | trainer's depth CE, optional | "will throw" on CUDA | would raise | `depth_ce_loss` uses log_softmax + gather; equals `F.cross_entropy` in value and gradient (U10, MEASURED). |
| `binary_cross_entropy_with_logits` | losses | not in either list | element-wise, unknown reduction order | none; NOT_VERIFIED on CUDA |
| `torch.gather` (warp gather path) | yes | "will act deterministically" (CUDA, when grad) | none | used by the gather warp |

Notes:
* `use_deterministic_algorithms(True)` does not fix seeds, data order or dataloader workers. Those belong to the training peer.
* The CUDA claims above are DOC-based. They must be re-checked with a GPU run after approval (`docs/RUN_APPROVAL.md`). Nothing in this WP runs CUDA.
* Recommended trainer setting (DESIGN_ASSUMPTION): `LSSBEV(warp_impl="gather", head_upsample="fixed_conv")` together with `torch.use_deterministic_algorithms(True)` on CUDA. The defaults stay as they are for CPU and for the P26 tests.

---

## 8. Precision note (fp16, config `batch.precision: fp16`)

`index_add_` accumulates in the tensor's dtype. Under fp16 autocast the frustum is fp16, so the BEV sums are fp16. Measured on CPU with
the real scatter index and random values in [0, 2) (fp16 tensors vs fp64 reference): max absolute error 0.035, max relative error 9.3e-4 (cells
with reference > 1e-3), median relative error 1.8e-4. The largest multiplicity is 90 (section 2). Not measured on the GPU.
Proposal (DESIGN_ASSUMPTION): cast the frustum to float32 inside `splat` if fp16 training shows drift. This costs memory.

---

## 9. Bugs and hazards found

1. **Batch > 1 shared-grid bug (P26)**: already fixed in P26; verified here (section 4). Status: FIXED, now covered by a mutation test.
2. **CUDA deterministic mode raises in the model backward** (`grid_sample`, bilinear `interpolate`) (section 7). Status: opt-in fix, CPU-verified; CUDA not run.
3. **Deterministic-mode CE on CUDA** (`NLLLoss`). Status: avoided in `depth_ce_loss`.
4. **Zero padding in the temporal warp is not marked** (section 5.2). Status: aux `warp_valid`; default unchanged.
5. **Train-mode BatchNorm coupling and T-fold running-stat updates** (section 6). Status: documented; eval mode must be used for metrics.
6. **Config/contract mismatch on the uncertainty head.** `configs/train_bev.yaml` says `uncertainty_bce: BCE on drivable prediction error`, but the P26 baseline says no uncertainty target and the P3 contract asked for an aleatoric or evidential form. Status: see section 10.
7. **Config naming**: `losses.teacher_depth_bce` says "BCE", but a depth distribution over bins is a categorical target, so the correct loss is cross-entropy (`depth_ce_loss`). Status: proposed rename, not edited (config not owned here).
8. Minor (not changed): `ego_warp_grid` does not call `check_se3` on its input; `relative_ego_transform` does. A malformed transform would not be caught at the grid stage.

No new correctness bug was found in the default forward (bit-identical to P26, section 11).

---

## 10. Uncertainty and depth supervision (DESIGN_ASSUMPTION, optional, OFF by default)

Module: `src/openrealityview/models/p3_heads.py`. `DEFAULT_UNCERTAINTY_WEIGHT = 0.0`.

**Option A (recommended): error prediction.** Target `e = 1[(drivable logit > 0) != (drivable target > 0.5)]`, detached, per cell.
Loss: masked mean of `BCE(uncertainty_logit, e)` via `error_prediction_bce`. This is what `configs/train_bev.yaml`
`losses.uncertainty_bce` already declares. It is well posed and has no sign problem. Calibration is only meaningful on HELD-OUT scenes,
because on the training scenes the drivable head has fitted the labels and `e` is rare. Test U5 (hand case, only the uncertainty head gets a
gradient), U6 (mask).

**Option B (alternative): per-cell aleatoric log-variance (loss attenuation).** `s = s_max * tanh(raw / s_max)` (bounded, `|s| <= s_max`),
`L = mean_masked(exp(-s) * BCE + s)`. Reduces exactly to the masked BCE at `raw = 0` (test U1, MEASURED to 1e-7). Finite gradients
for extreme raw values (test U2). The bound is required: with a free `s`, the minimum over `s` is at `s = log(BCE)` with value
`1 + log(BCE)`, which tends to -inf as BCE tends to 0 (test U4; EXACT). The tanh bound gives `L >= -s_max` (test U3). Note: this
form is a heuristic (Kendall & Gal style) for a binary head, not a proper likelihood. Its calibration also needs held-out evaluation.

**Depth supervision.** `depth_targets_to_bins(depth_m, depth_values, feat_hw, valid_mask=None) -> (bin_index int64, valid bool)`.
* Sampling: feature cell `(r, c)` reads pixel `(round(r*H/Hf), round(c*W/Wf))` = `(8r, 8c)` for 144x256 -> 18x32. This matches the lift
  geometry (section 1). Nearest sampling is chosen over a min/median window because the lift puts each cell on one ray, and a window statistic
  mixes depths at object boundaries. A min/median window would be the choice only for sparse GT. (DESIGN_ASSUMPTION)
* Bin: nearest bin CENTRE (ties at a midpoint go to the lower bin).
* Invalid (`bin_index = -1`, `valid = False`): non-finite depth, depth outside `[min_m, max_m]` (inclusive), or `valid_mask` False.
  -1 is used as the ignore value so that an unmasked `NLLLoss` fails loudly instead of training bin 0 silently.
* Hand case (test D1, EXACT): centres [1, 2, 3, 4], depths 1.4, 2.6, NaN, 0.5 -> bins [[0, 2], [-1, -1]]. Ties (D2), leading dims and masks (D4, D5), pixel mapping on the real 144x256 grid (D3).
* Returns NumPy arrays (the trainer converts with `torch.as_tensor`).
* Supervision loss: `depth_ce_loss(depth_logits (..., D, Hf, Wf), bin_index)`, mean over valid cells. Quantisation floor: a GT depth
  rounded to the nearest centre has error at most 0.63 m (EXACT). Whether that floor is acceptable is a design decision (see the bin-count
  ablation B4 in `configs/train_bev.yaml`).

---

## 11. API (exact signatures)

Unchanged (P26 contract): `LSSBEV.forward(self, images, scatter_index, warp_grids) -> dict` with keys `drivable`, `dynamic`,
`semantic`, `uncertainty` at (B,·,240,160). Shapes in section 2. `LSSBEV.lift(self, images)` and `LSSBEV.splat(self, frustum_t, scatter_index)`
unchanged.

New (`models/lss_bev.py`):
* `LSSBEV.forward_with_aux(self, images, scatter_index, warp_grids) -> dict`: the four P26 keys (identical values to `forward`, test A2) plus
  `depth_logits` (B, T, N, D, Hf, Wf) float, `depth_prob` (B, T, N, D, Hf, Wf) float, `warp_valid` (B, T-1, 1, R_s, C_s) bool.
* `LSSBEV.__init__(..., warp_impl: str = "grid_sample", head_upsample: str = "interpolate")`. Options: `warp_impl` in {"grid_sample", "gather"};
  `head_upsample` in {"interpolate", "fixed_conv"}. Other values raise ValueError. Neither option adds parameters (H2, P2).
* `LSSBEV.warp_validity(grid: (B, R, Q, 2)) -> bool (B, 1, R, Q)` (static method).
* `bilinear_warp_gather(h: (B, C, H, W), grid: (B, R, Q, 2)) -> (B, C, R, Q)`.
* `bilinear_upsample2x_fixed(x: (B, C, H, W)) -> (B, C, 2H, 2W)`.

New (`models/p3_heads.py`):
* `depth_targets_to_bins(depth_m: (..., H, W), depth_values: (D,), feat_hw: (Hf, Wf), valid_mask: (..., H, W) bool | None = None) -> (bin_index (..., Hf, Wf) int64, valid (..., Hf, Wf) bool)` (NumPy).
* `bounded_log_variance(raw: Tensor, s_max: float = 4.0) -> Tensor` (same shape).
* `attenuated_bce_with_logits(logits, raw_log_var, target, mask=None, pos_weight=None, s_max=4.0) -> scalar` (all tensors same shape, e.g. (B,1,R,C)).
* `error_prediction_bce(uncertainty_logit, drivable_logit, drivable_target, mask=None) -> scalar`.
* `depth_ce_loss(depth_logits: (..., D, Hf, Wf), bin_index: (..., Hf, Wf) int64) -> scalar` (ignores -1).
* `DEFAULT_UNCERTAINTY_WEIGHT = 0.0`, `DEPTH_IGNORE_INDEX = -1`.

---

## 12. Disagreements with the contract (for the Lead)

1. **`return_aux` keyword was NOT used. `forward_with_aux` is a separate method.** Reason (EXACT, from the tests): `tests/test_p26_ml_leak.py::test_D2_model_forward_signatures_take_inputs_only` compares `inspect.signature(LSSBEV.forward).parameters` with `INPUT_KEYS` exactly, and `tests/test_torch_models.py::test_model_inference_signatures_take_camera_only_inputs` compares the parameter list exactly. Any extra keyword-only parameter breaks both.
2. **`warp_valid` shape is (B, T-1, 1, R_s, C_s), not (B, 1, R_s, C_s).** There are T-1 warps, one per step. For T = 2 the contract shape is `warp_valid[:, 0]`.
3. **Invalid depth bins are -1, not 0.** Chosen so an unmasked loss fails loudly. The contract did not specify this.
4. **Uncertainty semantics: option A recommended (not option B).** The contract asked for one choice. Option A matches the already-declared semantics in the config (F8) and has no unbounded direction. Option B is implemented and tested but is an alternative.
5. **Depth loss is cross-entropy over bins**, which is the correct loss for a categorical depth distribution. The config name `teacher_depth_bce` should be renamed (proposal to the Lead; config is not owned by this WP).
6. **No new required inputs** and **no changes to `forward`**. The default parameter count is 142,219 (test P1).

---

## 13. Commands and results

All with `CUDA_VISIBLE_DEVICES=''`, `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, `.venv/bin/python -m pytest -q ... -p no:cacheprovider`.
Results are filled in the final report (the counts there are the authoritative ones). Logs:

* `docs/logs/p3g0_model_acceptance.log`: `tests/test_torch_models.py tests/test_p26_ml_smoke.py tests/test_p26_ml_leak.py tests/test_p3_model.py`.
* `docs/logs/p3g0_model_full_suite.log`: `pytest -q tests`.
* `docs/logs/p3g0_model_audit_measure.log`: `tests/test_p3_model_audit.py -s` (MEASURED lines: scatter, shapes, warp numbers, parameter count, determinism doc check).
* `docs/logs/p3g0_model_warp_probe.log`: warp direction numbers (section 3).
* `docs/logs/p3g0_model_bitcheck_vs_p26.log`: default forward compared with a snapshot of the pre-WP `lss_bev.py` (bit-identical, max diff 0; F10). The snapshot itself lives outside the repo (scratch), so this log is a record, not a re-runnable test. The repo test P6 re-implements the P26 forward inline for the same purpose.
* `docs/logs/p3g0_model_warp_probe.log`: the scratch warp probe (same numbers as section 3).

---

## 14. Not verified

* Nothing was run on CUDA. All CUDA determinism statements in section 7 come from the torch 2.14 documentation text.
* fp16/autocast behaviour (section 8) is measured on CPU with an fp16 tensor, not on the GPU.
* BatchNorm CUDA numerics and the `binary_cross_entropy_with_logits` reduction order are not verified.
* No accuracy, IoU, latency or memory number is claimed: the model is untrained.
* Gaussian-centroid warp checks use a 0.5 m grid; sub-cell accuracy below about 0.02 m is not claimed.
* The depth-bin and uncertainty heads have no held-out evaluation. Option A calibration is untested by design (needs held-out scenes).
* The gather warp and the fixed-conv upsample are verified on CPU only; their CUDA speed is not known.
* `warp_valid` is not used by any loss. Its usefulness is a hypothesis.
