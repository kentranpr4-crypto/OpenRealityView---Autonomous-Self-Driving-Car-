"""P3-G0 model preflight tests: LSS-BEV audit facts, warp direction, batch>1 warp fix, aux outputs, optional heads.

CPU only (CUDA_VISIBLE_DEVICES forced to empty, <= 4 torch threads). No training, no optimizer step, no checkpoint,
no network. Labels: SYNTHETIC / NEURAL_UNTRAINED. Numbers asserted here are geometry and wiring facts, not performance.

Groups
  P  parameter count and API surface (default must stay 142,219; forward signature frozen)
  W  ego-warp direction, physically derived expected positions (translation, left yaw, right yaw, combined)
  V  warp validity mask and the zero-padding blend (what the mask does and does not catch)
  B  batch > 1 per-sample warp (fix verified, and the test is shown to detect the old shared-grid behaviour)
  G  gather-based warp (deterministic-on-CUDA option) equals grid_sample; deterministic mode on CPU
  N  BatchNorm behaviour (train vs eval, batch 1, update count per forward)
  A  aux outputs (depth logits/prob layout, warp_valid layout) and their gradients
  D  depth-bin helper (hand-computed case, pixel mapping, invalid rules)
  U  uncertainty losses (reduction to BCE at zero, boundedness, error-prediction target)
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]
TRAIN_CFG = REPO / "configs" / "train_bev.yaml"
RIG_CFG = REPO / "configs" / "cameras_6.yaml"
P3_HEADS = REPO / "src" / "openrealityview" / "models" / "p3_heads.py"

from openrealityview.geometry import load_rig  # noqa: E402
from openrealityview.geometry.frames import invert, make_T, rot_z, transform_points  # noqa: E402
from openrealityview.geometry.warp import BevGridSpec, relative_ego_transform  # noqa: E402
from openrealityview.models import p3_heads as ph  # noqa: E402
from openrealityview.models.lss_bev import (  # noqa: E402
    LSSBEV,
    bilinear_warp_gather,
    depth_bin_values,
    ego_warp_grid,
    lift_scatter_index,
)

torch.set_num_threads(4)


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


@pytest.fixture(scope="module")
def tb():
    return yaml.safe_load(TRAIN_CFG.read_text())


@pytest.fixture(scope="module")
def state_spec(tb):
    g = tb["grid"]
    return BevGridSpec(g["x_min"], g["x_max"], g["y_min"], g["y_max"], g["resolution"] * tb["model"]["bev_stride"])


def _tiny_model(tb, **kw) -> LSSBEV:
    """Same architecture family, smaller input (72x128 -> feat 9x16). Used for forward passes only."""
    m = tb["model"]
    cfg = dict(num_cams=6, bev_rows=240, bev_cols=160, feat_hw=(9, 16), backbone_channels=m["backbone"]["channels"],
               depth_bins=m["depth"]["num_bins"], context_channels=m["context_channels"],
               bev_channels=m["bev_channels"], bev_stride=m["bev_stride"], gru_hidden=m["gru_hidden"],
               semantic_classes=m["heads"]["semantic_occupancy_classes"])
    cfg.update(kw)
    return LSSBEV(**cfg)


@pytest.fixture(scope="module")
def tiny_scatter(tb):
    rig = load_rig(RIG_CFG)
    cams = list(tb["data"]["camera_names"])
    sp = BevGridSpec.from_dict(tb["grid"])
    m = tb["model"]["depth"]
    dv = depth_bin_values(float(m["min_m"]), float(m["max_m"]), int(m["num_bins"]))
    return torch.from_numpy(lift_scatter_index(rig, cams, sp, (9, 16), (72, 128), dv))


def _tiny_inputs(B: int, T: int, state_spec, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    images = torch.rand(B, T, 6, 3, 72, 128, generator=g)
    grids = []
    for b in range(B):
        steps = []
        for t in range(T - 1):
            # distinct, clearly different ego motions per sample (yaw and translation)
            T_rel = make_T(rot_z(np.deg2rad(4.0 * (b + 1) * (t + 1))), [1.5 * (b + 1), 0.4 * t, 0.0])
            steps.append(ego_warp_grid(state_spec, T_rel))
        grids.append(np.stack(steps))
    return images, torch.from_numpy(np.stack(grids).astype(np.float32))


# ======================================================================================= P: parameters and API

def test_P1_default_param_count_is_unchanged(tb):
    m = LSSBEV.from_config(tb)
    assert sum(p.numel() for p in m.parameters()) == 142_219
    assert sum(p.numel() for p in LSSBEV.from_config(tb).parameters()) == 142_219


def test_P2_gather_warp_option_has_same_parameter_count(tb):
    """The warp implementation is not a parameter: both options have the same parameter count and names."""
    a = _tiny_model(tb)
    b = _tiny_model(tb, warp_impl="gather")
    assert [n for n, _ in a.named_parameters()] == [n for n, _ in b.named_parameters()]
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in b.parameters())
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in LSSBEV.from_config(tb).parameters())


def test_P3_forward_signature_is_frozen_and_aux_has_same_inputs(tb):
    """forward keeps exactly the three P26 inputs (leak test D2). forward_with_aux adds outputs, not inputs."""
    assert tuple(inspect.signature(LSSBEV.forward).parameters) == ("self", "images", "scatter_index", "warp_grids")
    assert tuple(inspect.signature(LSSBEV.forward_with_aux).parameters) == \
        ("self", "images", "scatter_index", "warp_grids")


def test_P4_invalid_warp_impl_is_rejected(tb):
    with pytest.raises(ValueError):
        _tiny_model(tb, warp_impl="magic")


def test_P5_default_output_keys_and_shapes_unchanged(tb, tiny_scatter, state_spec):
    torch.manual_seed(0)
    m = _tiny_model(tb).eval()
    x, g = _tiny_inputs(1, 3, state_spec)
    with torch.no_grad():
        out = m(x, tiny_scatter, g)
    assert set(out) == {"drivable", "dynamic", "semantic", "uncertainty"}
    assert tuple(out["drivable"].shape) == (1, 1, 240, 160)
    assert tuple(out["semantic"].shape) == (1, 8, 240, 160)


def test_P6_default_forward_matches_independent_reimplementation_of_p26(tb, tiny_scatter, state_spec):
    """Re-implements the P26 forward (lift -> splat -> grid_sample loop -> heads) inline and requires bit equality."""
    torch.manual_seed(1)
    m = _tiny_model(tb).eval()
    x, g = _tiny_inputs(2, 3, state_spec, seed=3)
    with torch.no_grad():
        out = m(x, tiny_scatter, g)
        B, T = x.shape[:2]
        C, D = tb["model"]["context_channels"], tb["model"]["depth"]["num_bins"]
        lift = m.lift(x)
        h = None
        for t in range(T):
            bev = m.splat(lift["frustum"][:, t], tiny_scatter)
            xt = m.bev_enc(bev)
            if h is None:
                h = xt.new_zeros(B, m.gru_hidden, xt.shape[2], xt.shape[3])
            else:
                grid = g[:, t - 1]
                h = torch.nn.functional.grid_sample(h, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            h = m.gru(xt, h)
        heads = torch.nn.functional.interpolate(m.heads(h), size=(240, 160), mode="bilinear", align_corners=False)
    assert torch.equal(out["drivable"], heads[:, 0:1])
    assert torch.equal(out["semantic"], heads[:, 2:10])
    assert torch.equal(out["uncertainty"], heads[:, 10:11])
    assert C == 64 and D == 48


# ======================================================================================= W: warp direction

def _gaussian_centroid_after_warp(state_spec, T_wt, T_wp, w_point, sigma=0.6):
    """Warp a Gaussian hidden-state blob of a static WORLD point; return (warped centroid, physical expectation)."""
    C = state_spec.centers()
    p_prev = transform_points(invert(T_wp), np.array([[w_point[0], w_point[1], 0.0]]))[0, :2]
    prev = np.exp(-((C - p_prev) ** 2).sum(-1) / (2 * sigma ** 2)).astype(np.float32)
    # the trainer's path: relative_ego_transform(T_world_ego_t, T_world_ego_prev) -> ego_warp_grid
    grid = torch.from_numpy(ego_warp_grid(state_spec, relative_ego_transform(T_wt, T_wp))[None])
    h = torch.from_numpy(prev)[None, None]
    out = torch.nn.functional.grid_sample(h, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]
    w = out.clamp(min=0).numpy().astype(np.float64)
    centroid = (w[..., None] * C).sum((0, 1)) / w.sum()
    # PHYSICAL expectation, independent of the warp code: a static world point w, seen from the current ego pose
    # T_wt, sits at inv(T_wt) @ w (ego frame, x forward, y left).
    expected = transform_points(invert(T_wt), np.array([[w_point[0], w_point[1], 0.0]]))[0, :2]
    return centroid, expected


def test_W1_forward_translation_moves_static_content_rearward(state_spec):
    """Ego moved 2 m forward. A static point 10 m ahead is now 8 m ahead: centroid (8.00, 0.00), NOT (12, 0)."""
    c, e = _gaussian_centroid_after_warp(state_spec, make_T(np.eye(3), [2.0, 0.0, 0.0]), np.eye(4), (10.0, 0.0))
    assert np.allclose(e, [8.0, 0.0])
    assert np.allclose(c, e, atol=0.02), (c, e)


def test_W2_yaw_left_moves_static_content_to_the_right(state_spec):
    """Ego turns LEFT by 30 deg. A static point 10 m ahead now lies on the ego RIGHT: y = -5 m (x = 8.66)."""
    c, e = _gaussian_centroid_after_warp(state_spec, make_T(rot_z(np.deg2rad(30.0)), [0, 0, 0]), np.eye(4), (10.0, 0.0))
    assert np.allclose(e, [8.660, -5.0], atol=1e-3)
    assert c[1] < 0 and np.allclose(c, e, atol=0.02), (c, e)


def test_W3_yaw_right_moves_static_content_to_the_left(state_spec):
    c, e = _gaussian_centroid_after_warp(state_spec, make_T(rot_z(np.deg2rad(-30.0)), [0, 0, 0]), np.eye(4), (10.0, 0.0))
    assert np.allclose(e, [8.660, 5.0], atol=1e-3)
    assert c[1] > 0 and np.allclose(c, e, atol=0.02), (c, e)


def test_W4_combined_forward_and_yaw_matches_physics(state_spec):
    c, e = _gaussian_centroid_after_warp(state_spec, make_T(rot_z(np.deg2rad(30.0)), [2.0, 0.0, 0.0]), np.eye(4),
                                         (10.0, 3.0))
    assert np.allclose(c, e, atol=0.02), (c, e)



# ======================================================================================= V: validity mask

def test_V1_forward_motion_marks_exactly_the_front_rows_invalid(state_spec):
    """2 m forward at 0.5 m cells: the front 4 rows (x in (28, 30)) have no previous source. Exactly those."""
    g = ego_warp_grid(state_spec, relative_ego_transform(make_T(np.eye(3), [2.0, 0, 0]), np.eye(4)))
    valid = LSSBEV.warp_validity(torch.from_numpy(g[None]))[0, 0].numpy()
    bad_rows = np.where(~valid.all(axis=1))[0]
    assert bad_rows.tolist() == [0, 1, 2, 3]
    assert valid[4:].all()


def test_V2_zero_padding_blends_a_partial_boundary_cell_that_validity_flags(state_spec):
    """Translation 2.25 m (not a multiple of the 0.5 m cell): one row straddles the edge. With a ones-map input,
    grid_sample gives a fractional value there (zero padding blends in zeros) and warp_validity is False.
    Without the mask a fractional value is indistinguishable from a real partially-known cell."""
    g = ego_warp_grid(state_spec, relative_ego_transform(make_T(np.eye(3), [2.25, 0, 0]), np.eye(4)))
    ones = torch.ones(1, 1, *state_spec.shape)
    w = torch.nn.functional.grid_sample(ones, torch.from_numpy(g[None]), align_corners=False)[0, 0].numpy()
    partial = (w > 1e-4) & (w < 1 - 1e-4)
    assert partial.any(), "expected a fractional boundary row"
    valid = LSSBEV.warp_validity(torch.from_numpy(g[None]))[0, 0].numpy()
    assert not valid[partial].any(), "partially blended cells must be flagged invalid"
    assert valid[w > 1 - 1e-6].all()


def test_V3_identity_motion_is_fully_valid(state_spec):
    g = ego_warp_grid(state_spec, np.eye(4))
    assert bool(LSSBEV.warp_validity(torch.from_numpy(g[None])).all())


# ======================================================================================= B: batch > 1

def test_B1_batch_rows_equal_single_sample_runs_with_different_motions(tb, tiny_scatter, state_spec):
    torch.manual_seed(2)
    m = _tiny_model(tb).eval()
    x, g = _tiny_inputs(2, 3, state_spec, seed=5)
    assert not torch.allclose(g[0], g[1]), "the two samples must have different ego motion"
    with torch.no_grad():
        batch = m(x, tiny_scatter, g)
        for i in range(2):
            single = m(x[i:i + 1], tiny_scatter, g[i:i + 1])
            for k in batch:
                assert torch.allclose(batch[k][i:i + 1], single[k], atol=1e-5), (k, i)


def test_B2_mutation_the_old_shared_grid_bug_is_detected(tb, tiny_scatter, state_spec):
    """Emulates the pre-P26 bug (sample 0's grid applied to every sample). The batch row 1 must then DIFFER from its
    own single-sample run; if it did not, B1 would not detect the bug."""
    torch.manual_seed(2)
    m = _tiny_model(tb).eval()
    x, g = _tiny_inputs(2, 3, state_spec, seed=5)
    with torch.no_grad():
        single1 = m(x[1:2], tiny_scatter, g[1:2])
        buggy = m(x, tiny_scatter, g[0])          # shared grids taken from sample 0
    diff = float((buggy["drivable"][1:2] - single1["drivable"]).abs().max())
    # B1 uses atol=1e-5. The mutation must be visible at a tolerance 10x above that (measured signal ~7.5e-4).
    assert diff > 1e-4, diff


def test_B3_shared_grid_path_equals_repeated_per_sample_grid(tb, tiny_scatter, state_spec):
    torch.manual_seed(2)
    m = _tiny_model(tb).eval()
    x, g = _tiny_inputs(1, 3, state_spec, seed=7)
    with torch.no_grad():
        shared = m(torch.cat([x, x]), tiny_scatter, g[0])
        per = m(torch.cat([x, x]), tiny_scatter, torch.stack([g[0], g[0]]))
    for k in shared:
        assert torch.allclose(shared[k], per[k], atol=1e-6), k


# ======================================================================================= G: gather warp / determinism

def test_G1_gather_warp_matches_grid_sample_forward_and_backward():
    g = torch.Generator().manual_seed(0)
    h = torch.rand(2, 5, 12, 9, generator=g, requires_grad=True)
    grid = (torch.rand(2, 7, 6, 2, generator=g) * 2.6 - 1.3)   # includes out-of-range samples
    ref_in = h.detach().clone().requires_grad_(True)
    ref = torch.nn.functional.grid_sample(ref_in, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    got = bilinear_warp_gather(h, grid)
    assert torch.allclose(got, ref, atol=1e-6)
    gy = torch.rand(ref.shape, generator=g)
    (ref * gy).sum().backward()
    (got * gy).sum().backward()
    assert torch.allclose(h.grad, ref_in.grad, atol=1e-5)


def test_G2_gather_model_matches_grid_sample_model(tb, tiny_scatter, state_spec):
    torch.manual_seed(4)
    a = _tiny_model(tb).eval()
    b = _tiny_model(tb, warp_impl="gather").eval()
    b.load_state_dict(a.state_dict())
    x, g = _tiny_inputs(1, 3, state_spec, seed=9)
    with torch.no_grad():
        oa, ob = a(x, tiny_scatter, g), b(x, tiny_scatter, g)
    for k in oa:
        assert torch.allclose(oa[k], ob[k], atol=1e-5), k


def test_G3_model_runs_under_deterministic_algorithms_on_cpu(tb, tiny_scatter, state_spec):
    """Only the CPU path can be executed here. The CUDA claims in docs/P3_LSS_AUDIT.md come from the torch 2.14 docs."""
    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        torch.manual_seed(5)
        m = _tiny_model(tb, warp_impl="gather").train()
        x, g = _tiny_inputs(1, 3, state_spec, seed=1)
        out = m(x, tiny_scatter, g)
        sum(v.float().mean() for v in out.values()).backward()
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    finally:
        torch.use_deterministic_algorithms(prev)


def test_G4_splat_is_bitwise_repeatable_on_cpu(tb, tiny_scatter):
    m = _tiny_model(tb).eval()
    f = torch.rand(1, 6, 64, 48, 9, 16, generator=torch.Generator().manual_seed(0))
    a = m.splat(f, tiny_scatter)
    b = m.splat(f, tiny_scatter)
    assert torch.equal(a, b)


# ======================================================================================= H: head upsampling option

def test_H1_fixed_conv_upsample_equals_bilinear_interpolate_values_and_gradients():
    from openrealityview.models.lss_bev import bilinear_upsample2x_fixed

    g = torch.Generator().manual_seed(0)
    x = torch.rand(2, 3, 7, 9, generator=g, dtype=torch.float64, requires_grad=True)
    ref = torch.nn.functional.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
    got = bilinear_upsample2x_fixed(x)
    assert got.shape == ref.shape == (2, 3, 14, 18)
    assert torch.allclose(got, ref, atol=1e-12)
    gy = torch.rand(ref.shape, generator=g, dtype=torch.float64)
    ga, = torch.autograd.grad((ref * gy).sum(), x, retain_graph=True)
    gb, = torch.autograd.grad((got * gy).sum(), x)
    assert torch.allclose(ga, gb, atol=1e-10)


def test_H2_model_with_fixed_conv_upsample_matches_default(tb, tiny_scatter, state_spec):
    torch.manual_seed(14)
    a = _tiny_model(tb).eval()
    b = _tiny_model(tb, head_upsample="fixed_conv", warp_impl="gather").eval()
    b.load_state_dict(a.state_dict())
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in b.parameters())
    x, g = _tiny_inputs(1, 3, state_spec, seed=14)
    with torch.no_grad():
        oa, ob = a(x, tiny_scatter, g), b(x, tiny_scatter, g)
    for k in oa:
        assert torch.allclose(oa[k], ob[k], atol=1e-5), k


def test_H3_invalid_head_upsample_is_rejected(tb):
    with pytest.raises(ValueError):
        _tiny_model(tb, head_upsample="nearest")


# ======================================================================================= N: BatchNorm

def test_N1_bev_encoder_bn_updates_T_times_per_forward_in_train_mode(tb, tiny_scatter, state_spec):
    """MEASURED fact: bev_enc is applied once per frame, so its BatchNorm running stats update T times per forward."""
    torch.manual_seed(6)
    m = _tiny_model(tb).train()
    T = 3
    x, g = _tiny_inputs(1, T, state_spec, seed=2)
    before_bev = int(m.bev_enc.bn.num_batches_tracked)
    before_stem = int(m.stem.bn.num_batches_tracked)
    m(x, tiny_scatter, g)
    assert int(m.bev_enc.bn.num_batches_tracked) - before_bev == T
    assert int(m.stem.bn.num_batches_tracked) - before_stem == 1


def test_N2_train_mode_couples_samples_eval_mode_does_not(tb, tiny_scatter, state_spec):
    """MEASURED fact: BatchNorm in train mode uses batch statistics, so sample 0's output depends on sample 1.
    In eval mode (running stats) it does not. Consequence: train-mode batch outputs are not per-sample functions."""
    x, g = _tiny_inputs(2, 2, state_spec, seed=8)
    torch.manual_seed(7)
    m = _tiny_model(tb)
    m.train()
    with torch.no_grad():
        pair = m(x, tiny_scatter, g)["drivable"][0]
        x_alt = x.clone()
        x_alt[1] = torch.rand_like(x_alt[1])
        pair_alt = m(x_alt, tiny_scatter, g)["drivable"][0]
    train_diff = float((pair - pair_alt).abs().max())
    assert train_diff > 1e-4, train_diff
    m.eval()
    with torch.no_grad():
        e1 = m(x, tiny_scatter, g)["drivable"][0]
        e2 = m(x_alt, tiny_scatter, g)["drivable"][0]
    assert torch.allclose(e1, e2, atol=1e-6)


def test_N3_batch_one_train_mode_is_finite(tb, tiny_scatter, state_spec):
    torch.manual_seed(9)
    m = _tiny_model(tb).train()
    x, g = _tiny_inputs(1, 2, state_spec, seed=4)
    out = m(x, tiny_scatter, g)
    assert all(torch.isfinite(v).all() for v in out.values())


# ======================================================================================= A: aux outputs

def test_A1_aux_shapes_and_depth_layout(tb, tiny_scatter, state_spec):
    torch.manual_seed(10)
    m = _tiny_model(tb).eval()
    B, T, N, D, Hf, Wf = 2, 3, 6, tb["model"]["depth"]["num_bins"], 9, 16
    x, g = _tiny_inputs(B, T, state_spec, seed=11)
    with torch.no_grad():
        out = m.forward_with_aux(x, tiny_scatter, g)
    assert tuple(out["depth_logits"].shape) == (B, T, N, D, Hf, Wf)
    assert tuple(out["depth_prob"].shape) == (B, T, N, D, Hf, Wf)
    assert tuple(out["warp_valid"].shape) == (B, T - 1, 1, 120, 80)
    assert out["warp_valid"].dtype == torch.bool
    assert torch.allclose(out["depth_prob"].sum(dim=3), torch.ones(B, T, N, Hf, Wf), atol=1e-5)
    assert torch.allclose(out["depth_prob"], out["depth_logits"].softmax(dim=3), atol=1e-6)


def test_A2_aux_main_outputs_equal_forward(tb, tiny_scatter, state_spec):
    torch.manual_seed(12)
    m = _tiny_model(tb).eval()
    x, g = _tiny_inputs(1, 3, state_spec, seed=12)
    with torch.no_grad():
        o, a = m(x, tiny_scatter, g), m.forward_with_aux(x, tiny_scatter, g)
    for k in o:
        assert torch.equal(o[k], a[k]), k


def test_A3_single_frame_aux_has_empty_warp_validity(tb, tiny_scatter):
    m = _tiny_model(tb).eval()
    x = torch.rand(1, 1, 6, 3, 72, 128)
    g = torch.zeros(0, 120, 80, 2)
    with torch.no_grad():
        out = m.forward_with_aux(x, tiny_scatter, g)
    assert tuple(out["warp_valid"].shape) == (1, 0, 1, 120, 80)


def test_A4_depth_ce_gradient_reaches_the_depth_branch_only_through_the_aux_path(tb, tiny_scatter, state_spec):
    torch.manual_seed(13)
    m = _tiny_model(tb).train()
    x, g = _tiny_inputs(1, 2, state_spec, seed=13)
    out = m.forward_with_aux(x, tiny_scatter, g)
    bins = torch.randint(0, 48, (1, 2, 6, 9, 16))
    loss = ph.depth_ce_loss(out["depth_logits"], bins)
    loss.backward()
    grads = [p.grad for p in m.neck.parameters()]
    assert all(gr is not None and torch.isfinite(gr).all() for gr in grads)
    assert any(float(gr.abs().sum()) > 0 for gr in grads)


# ======================================================================================= D: depth bins

def test_D1_hand_computed_case():
    """D = 4 centres [1,2,3,4] (midpoints 1.5, 2.5, 3.5). 4x4 depth -> 2x2 cells, sampled at pixels (0,0),(0,2),(2,0),(2,2)."""
    v = np.array([1.0, 2.0, 3.0, 4.0])
    d = np.full((4, 4), np.nan)
    d[0, 0] = 1.4      # nearest centre 1 -> bin 0
    d[0, 2] = 2.6      # nearest centre 3 (|2.6-3|=0.4 < |2.6-2|=0.6) -> bin 2
    d[2, 0] = np.nan   # invalid
    d[2, 2] = 0.5      # below min 1.0 -> invalid
    b, ok = ph.depth_targets_to_bins(d, v, (2, 2))
    assert b.tolist() == [[0, 2], [-1, -1]]
    assert ok.tolist() == [[True, True], [False, False]]
    assert b.dtype == np.int64


def test_D2_ties_at_midpoint_go_to_lower_bin_and_bounds_are_inclusive():
    v = np.array([1.0, 2.0, 3.0])
    d = np.array([[1.0, 1.5], [3.0, 2.5]])
    b, ok = ph.depth_targets_to_bins(d, v, (2, 2))
    assert ok.all()
    assert b.tolist() == [[0, 0], [2, 1]]


def test_D3_sampling_uses_the_lift_pixel_grid_for_144x256_to_18x32():
    """Cell (r, c) reads pixel (8r, 8c). A 10 m spike at (8r, 8c) must appear in cell (r, c) and nowhere else."""
    v = depth_bin_values(1.0, 60.0, 48)
    H, W, Hf, Wf = 144, 256, 18, 32
    d = np.full((H, W), 30.0)
    r, c = 5, 7
    d[8 * r, 8 * c] = 10.0
    b, ok = ph.depth_targets_to_bins(d, v, (Hf, Wf))
    spike_bin = int(np.argmin(np.abs(v - 10.0)))
    far_bin = int(np.argmin(np.abs(v - 30.0)))
    assert b[r, c] == spike_bin
    assert ok.all()
    mask = np.ones_like(b, dtype=bool)
    mask[r, c] = False
    assert np.all(b[mask] == far_bin)


def test_D4_leading_dims_and_valid_mask():
    v = depth_bin_values(1.0, 60.0, 48)
    d = np.full((2, 3, 8, 16), 12.0)
    vm = np.ones_like(d, dtype=bool)
    vm[1, 2] = False                              # one (b, t) slice fully masked out
    b, ok = ph.depth_targets_to_bins(d, v, (4, 4), valid_mask=vm)
    assert b.shape == (2, 3, 4, 4) and ok.shape == (2, 3, 4, 4)
    assert ok[0].all() and ok[1, 0].all() and not ok[1, 2].any()
    assert np.all(b[1, 2] == -1)


def test_D5_invalid_rules_nan_inf_range_and_mask():
    v = np.array([1.0, 2.0, 3.0])
    d = np.array([[np.inf, -np.inf], [0.999, 3.001]])
    b, ok = ph.depth_targets_to_bins(d, v, (2, 2))
    assert not ok.any() and np.all(b == -1)
    d2 = np.array([[1.0, 3.0], [2.0, 2.0]])
    b2, ok2 = ph.depth_targets_to_bins(d2, v, (2, 2), valid_mask=np.array([[True, False], [True, True]]))
    assert ok2.tolist() == [[True, False], [True, True]]
    assert b2.tolist() == [[0, -1], [1, 1]]


def test_D6_rejects_bad_inputs():
    with pytest.raises(ValueError):
        ph.depth_targets_to_bins(np.ones((4, 4)), np.array([2.0, 1.0]), (2, 2))
    with pytest.raises(ValueError):
        ph.depth_targets_to_bins(np.ones((4,)), np.array([1.0, 2.0]), (2, 2))
    with pytest.raises(ValueError):
        ph.depth_targets_to_bins(np.ones((4, 4)), np.array([1.0, 2.0]), (2, 2), valid_mask=np.ones((2, 2), bool))


def test_D7_empty_depth_frame_is_all_invalid():
    v = depth_bin_values(1.0, 60.0, 48)
    b, ok = ph.depth_targets_to_bins(np.full((144, 256), np.nan), v, (18, 32))
    assert not ok.any() and np.all(b == -1)


# ======================================================================================= U: uncertainty and depth CE

def test_U1_attenuated_bce_reduces_to_plain_bce_at_zero_log_variance():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(2, 1, 6, 5, generator=g)
    target = (torch.rand(2, 1, 6, 5, generator=g) > 0.5).float()
    mask = torch.rand(2, 1, 6, 5, generator=g) > 0.3
    raw = torch.zeros_like(logits)
    got = ph.attenuated_bce_with_logits(logits, raw, target, mask=mask, pos_weight=4.0)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, pos_weight=torch.tensor(4.0),
                                                               reduction="none")
    m = mask.float()
    want = (bce * m).sum() / (m.sum() + 1e-6)
    assert torch.allclose(got, want, atol=1e-7)
    # and the unmasked case equals the plain mean
    assert torch.allclose(ph.attenuated_bce_with_logits(logits, raw, target),
                          torch.nn.functional.binary_cross_entropy_with_logits(logits, target), atol=1e-7)


def test_U2_attenuated_bce_gradients_are_finite_for_extreme_log_variance():
    logits = torch.randn(1, 1, 4, 4, requires_grad=True)
    raw = torch.tensor([[[[1e3, -1e3, 0.0, 2.0]] * 4]], requires_grad=True)
    target = torch.ones(1, 1, 4, 4)
    loss = ph.attenuated_bce_with_logits(logits, raw, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all() and torch.isfinite(raw.grad).all()


def test_U3_bounded_log_variance_range_and_zero():
    raw = torch.linspace(-1e4, 1e4, 101)
    s = ph.bounded_log_variance(raw, s_max=4.0)
    assert float(s.abs().max()) <= 4.0 + 1e-6
    assert float(ph.bounded_log_variance(torch.zeros(3), 4.0).abs().sum()) == 0.0


def test_U4_unbounded_loss_attenuation_has_no_floor_and_the_bound_restores_one():
    """Why the bound is needed. For a fixed cell BCE = l, L(s) = exp(-s) * l + s has its minimum at s = log(l)
    with value 1 + log(l). So the joint loss over (logits, s) is unbounded below as l -> 0 (the logits can grow
    without limit). With s = s_max * tanh(raw / s_max) the loss is >= -s_max for every input."""
    l = 1e-6
    s_grid = torch.linspace(-30.0, 30.0, 6001)
    free = torch.exp(-s_grid) * l + s_grid
    s_star = float(s_grid[int(torch.argmin(free))])
    assert abs(s_star - np.log(l)) < 0.02
    assert float(free.min()) == pytest.approx(1.0 + np.log(l), abs=1e-2)
    assert float(free.min()) < -4.0                      # below the floor that the bounded form guarantees
    raw = torch.linspace(-1e4, 1e4, 20001)
    s_b = ph.bounded_log_variance(raw, s_max=4.0)
    bounded = torch.exp(-s_b) * l + s_b
    assert float(bounded.min()) >= -4.0 - 1e-6


def test_U5_error_prediction_hand_case_and_only_uncertainty_gets_gradient():
    drv = torch.tensor([[[[2.0, -2.0, 2.0, -2.0]]]], requires_grad=True)
    tgt = torch.tensor([[[[1.0, 1.0, 0.0, 0.0]]]])          # errors: [0, 1, 1, 0]
    unc = torch.zeros(1, 1, 1, 4, requires_grad=True)
    loss = ph.error_prediction_bce(unc, drv, tgt)
    assert float(loss.detach()) == pytest.approx(float(np.log(2.0)), rel=1e-6)
    loss.backward()
    assert unc.grad is not None and torch.isfinite(unc.grad).all()
    assert drv.grad is None


def test_U6_error_prediction_mask_excludes_cells():
    drv = torch.tensor([[[[2.0, -2.0]]]])
    tgt = torch.tensor([[[[1.0, 1.0]]]])                    # second cell is an error
    unc = torch.tensor([[[[-10.0, -10.0]]]])                # predicts "no error" for both: cell1 is wrong
    mask = torch.tensor([[[[True, True]]]])
    full = float(ph.error_prediction_bce(unc, drv, tgt, mask=mask))
    only0 = float(ph.error_prediction_bce(unc, drv, tgt, mask=torch.tensor([[[[True, False]]]])))
    assert only0 < full and only0 < 1e-3  # cell 0 is predicted correctly: tiny loss


def test_U7_default_uncertainty_weight_is_off():
    assert ph.DEFAULT_UNCERTAINTY_WEIGHT == 0.0


def test_U8_depth_ce_matches_manual_and_ignores_invalid_cells():
    logits = torch.zeros(1, 4, 1, 2)                         # uniform over 4 bins -> CE = log 4 per valid cell
    bins = torch.tensor([[[0, -1]]])
    loss = ph.depth_ce_loss(logits, bins)
    assert float(loss) == pytest.approx(float(np.log(4.0)), rel=1e-6)
    none = ph.depth_ce_loss(logits, torch.full((1, 1, 2), -1))
    assert float(none) == 0.0


def test_U10_depth_ce_equals_cross_entropy_value_and_gradient():
    """depth_ce_loss avoids F.cross_entropy (NLLLoss raises on CUDA under deterministic mode) but must equal it."""
    g = torch.Generator().manual_seed(3)
    logits = torch.randn(2, 5, 3, 4, generator=g, requires_grad=True)
    bins = torch.randint(0, 5, (2, 3, 4), generator=g)
    bins[0, 1, 2] = -1
    bins[1, 0, 0] = -1
    ours = ph.depth_ce_loss(logits, bins)
    ours.backward()
    g_ours = logits.grad.clone()
    logits.grad = None
    flat = logits.movedim(1, -1).reshape(-1, 5)
    tgt = bins.reshape(-1)
    keep = tgt >= 0
    ref = torch.nn.functional.cross_entropy(flat[keep], tgt[keep])
    ref.backward()
    assert float(ours.detach()) == pytest.approx(float(ref.detach()), rel=1e-6)
    assert torch.allclose(g_ours, logits.grad, atol=1e-6)


def test_U9_depth_ce_on_model_layout(tb):
    logits = torch.randn(2, 3, 6, 48, 9, 16)
    bins = torch.randint(0, 48, (2, 3, 6, 9, 16))
    loss = ph.depth_ce_loss(logits, bins)
    assert loss.ndim == 0 and torch.isfinite(loss)


# ======================================================================================= leak hygiene for the new module

def test_P3_heads_module_imports_only_numpy_typing_and_lazy_torch():
    tree = ast.parse(P3_HEADS.read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mods.add((node.module or "").split(".")[0] if node.level == 0 else "<relative:%d>" % node.level)
    assert mods <= {"__future__", "typing", "numpy", "torch", "<relative:0>", ""}, mods
    assert "<relative:2>" not in mods and "<relative:1>" not in mods
