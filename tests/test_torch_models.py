"""Torch models on CPU: LSS-BEV and the novel-view U-Net, built from the real configs.

Skips cleanly when torch is not installed. Every test forces CUDA off (CUDA_VISIBLE_DEVICES='') and asserts that
parameters and outputs live on the CPU. No test trains anything: forward passes, one backward of a synthetic scalar
(not a loss), state_dict round trips and timing only. No checkpoint or pretrained weight is read or written.

Geometry under test
    * feature cell (r, c) of the 18 x 32 map has its receptive-field centre at network pixel (8c, 8r);
    * lifted points round-trip through geometry/projection.py (unproject -> transform -> frame_points_to_pixels);
    * the front camera's left (+Y) lands at smaller BEV columns (configs/bev.yaml convention);
    * a forward ego motion moves static content toward the rear of the BEV grid (grid_sample warp direction).
"""

from __future__ import annotations

import ast
import inspect
import io
import os
import time
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import yaml  # noqa: E402

from openrealityview.datasets.schema import ViewMode  # noqa: E402
from openrealityview.geometry import load_rig  # noqa: E402
from openrealityview.geometry.frames import make_T, transform_points  # noqa: E402
from openrealityview.geometry.projection import K_from_fov, chase_camera_pose, frame_points_to_pixels, unproject  # noqa: E402
from openrealityview.geometry.warp import BevGridSpec  # noqa: E402
from openrealityview.models import lss_bev as lss_mod  # noqa: E402
from openrealityview.models import novel_view_unet as unet_mod  # noqa: E402
from openrealityview.models.lss_bev import (  # noqa: E402
    LSSBEV,
    depth_bin_values,
    ego_warp_grid,
    lift_scatter_index,
    scale_intrinsics,
)
from openrealityview.models.novel_view_unet import NovelViewUNet  # noqa: E402
from openrealityview.rendering.neural_renderer import NeuralRenderer, VirtualViewRequest  # noqa: E402
from openrealityview.training.budget import lss_bev_budget, novel_view_unet_budget  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
TRAIN_CFG = REPO / "configs" / "train_bev.yaml"
RENDER_CFG = REPO / "configs" / "renderer.yaml"
RIG_CFG = REPO / "configs" / "cameras_6.yaml"
NET_HW = (144, 256)
FEAT_HW = (18, 32)


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


@pytest.fixture(scope="module")
def tb():
    return yaml.safe_load(TRAIN_CFG.read_text())


@pytest.fixture(scope="module")
def rd():
    return yaml.safe_load(RENDER_CFG.read_text())


@pytest.fixture(scope="module")
def rig():
    return load_rig(RIG_CFG)


@pytest.fixture(scope="module")
def spec(tb):
    return BevGridSpec.from_dict(tb["grid"])


@pytest.fixture(scope="module")
def state_spec(spec, tb):
    return BevGridSpec(spec.x_min, spec.x_max, spec.y_min, spec.y_max,
                       spec.resolution * tb["model"]["bev_stride"])


@pytest.fixture(scope="module")
def depths(tb):
    m = tb["model"]["depth"]
    return depth_bin_values(float(m["min_m"]), float(m["max_m"]), int(m["num_bins"]))


@pytest.fixture(scope="module")
def cams(tb):
    return list(tb["data"]["camera_names"])


@pytest.fixture(scope="module")
def scatter(rig, cams, spec, depths):
    return lift_scatter_index(rig, cams, spec, FEAT_HW, NET_HW, depths)


def _lss(tb) -> LSSBEV:
    return LSSBEV.from_config(tb)


def _images(B: int, T: int, N: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.rand(B, T, N, 3, NET_HW[0], NET_HW[1], generator=g)


def _warp_grids(state_spec, T: int, seed: int = 0) -> torch.Tensor:
    """Small random ego motions between consecutive frames (planar, a few metres)."""
    rng = np.random.default_rng(seed)
    grids = []
    for _ in range(T - 1):
        T_rel = make_T(np.eye(3), [rng.uniform(-1.0, 1.0), rng.uniform(-0.5, 0.5), 0.0])
        grids.append(ego_warp_grid(state_spec, T_rel))
    return torch.from_numpy(np.stack(grids).astype(np.float32))


def _unet_inputs(B: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return dict(
        bev_virtual=torch.rand(B, 32, 288, 512, generator=g),
        prev_image=torch.rand(B, 3, 288, 512, generator=g),
        visibility=torch.rand(B, 1, 288, 512, generator=g),
        pose_code=torch.randn(B, 16, generator=g),
        six_view=torch.rand(B, 6, 64, generator=g),
        state=None,
    )


def _unet(rd, init="he_normal") -> NovelViewUNet:
    u = rd["novel_view_unet"]
    return NovelViewUNet(**{k: u[k] for k in (
        "in_bev_channels", "in_prev_image_channels", "in_visibility_channels", "pose_dim", "six_view_dim",
        "view_code_dim", "base_width", "gru_hidden", "out_channels")}, init=init)


def _assert_cpu(module) -> None:
    devs = {p.device.type for p in module.parameters()}
    assert devs == {"cpu"}, f"parameters on {devs}"


# ------------------------------------------------------------------------------------ construction and counts

def test_lss_builds_from_config_on_cpu_and_matches_budget(tb):
    model = _lss(tb)
    _assert_cpu(model)
    n = sum(p.numel() for p in model.parameters())
    budget = lss_bev_budget(tb)
    assert n == budget.params == 142_219
    # per-group counts (torch module groups mapped to the budget's group names)
    groups = {"backbone": 0, "bev_encoder": 0, "temporal": 0, "heads": 0}
    for name, p in model.named_parameters():
        if name.startswith(("stem", "block", "neck")):
            groups["backbone"] += p.numel()
        elif name.startswith("bev_enc"):
            groups["bev_encoder"] += p.numel()
        elif name.startswith("gru"):
            groups["temporal"] += p.numel()
        elif name.startswith("heads"):
            groups["heads"] += p.numel()
        else:
            raise AssertionError(f"unmapped parameter {name}")
    assert groups == {k: v for k, v in budget.grouped_params().items() if v}


def test_unet_builds_from_config_on_cpu_and_matches_budget(rd):
    model = _unet(rd)
    _assert_cpu(model)
    n = sum(p.numel() for p in model.parameters())
    assert n == novel_view_unet_budget(rd).params == 871_283


# ------------------------------------------------------------------------------------ LSS stage shapes

def test_lss_stage_shapes_batch1(tb, scatter, state_spec):
    model = _lss(tb).train()
    B, T, N = 1, tb["data"]["temporal_frames"], len(tb["data"]["camera_names"])
    C, D = tb["model"]["context_channels"], tb["model"]["depth"]["num_bins"]
    lift = model.lift(_images(B, T, N))
    assert tuple(lift["features"].shape) == (B * T * N, C + D, *FEAT_HW)
    assert tuple(lift["depth_prob"].shape) == (B * T * N, D, *FEAT_HW)
    assert torch.allclose(lift["depth_prob"].sum(dim=1), torch.ones(B * T * N, *FEAT_HW), atol=1e-5)
    assert tuple(lift["frustum"].shape) == (B, T, N, C, D, *FEAT_HW)
    bev = model.splat(lift["frustum"][:, 0], torch.from_numpy(scatter))
    assert tuple(bev.shape) == (B, C, 240, 160)          # configs/bev.yaml grid at 0.25 m
    x_t = model.bev_enc(bev)
    assert tuple(x_t.shape) == (B, tb["model"]["bev_channels"], 120, 80)   # 0.5 m state
    assert tuple(state_spec.shape) == (120, 80)


def test_lss_splat_is_exact_scatter_sum(tb, scatter):
    """Splat equals an explicit NumPy scatter-add into the BEV grid. Out-of-grid mass is dropped, nothing else is."""
    model = _lss(tb)
    N, D = scatter.shape[0], scatter.shape[1]
    C = tb["model"]["context_channels"]
    n_bev = 240 * 160
    rng = np.random.default_rng(3)
    frustum_np = rng.random((1, N, C, D, *FEAT_HW)).astype(np.float32)
    bev = model.splat(torch.from_numpy(frustum_np), torch.from_numpy(scatter)).detach().numpy()[0].reshape(C, -1)
    src = frustum_np[0].transpose(1, 0, 2, 3, 4).reshape(C, -1)        # (C, N*D*Hf*Wf), same order as the index
    flat = scatter.reshape(-1)
    keep = flat < n_bev
    ref = np.zeros((C, n_bev))
    for c in range(C):
        np.add.at(ref[c], flat[keep], src[c, keep])
    assert np.allclose(bev, ref, atol=1e-4)
    assert np.isclose(bev.sum(), src[:, keep].sum(), rtol=1e-5)       # mass conservation
    assert 0 < int((~keep).sum()) < flat.size                          # the test exercises out-of-grid entries


@pytest.mark.parametrize("B", [1, 2])
def test_lss_forward_shapes_finite_batch(tb, scatter, state_spec, B):
    torch.manual_seed(0)
    model = _lss(tb).eval()
    T, N = tb["data"]["temporal_frames"], len(tb["data"]["camera_names"])
    grids = _warp_grids(state_spec, T)
    with torch.no_grad():
        out = model(_images(B, T, N), torch.from_numpy(scatter), grids)
    assert tuple(out["drivable"].shape) == (B, 1, 240, 160)
    assert tuple(out["dynamic"].shape) == (B, 1, 240, 160)
    assert tuple(out["semantic"].shape) == (B, tb["model"]["heads"]["semantic_occupancy_classes"], 240, 160)
    assert tuple(out["uncertainty"].shape) == (B, 1, 240, 160)
    for k, v in out.items():
        assert torch.isfinite(v).all(), k
        assert v.device.type == "cpu"


def test_lss_batch_samples_are_independent(tb, scatter, state_spec):
    """Eval-mode batch 2 row 0 must equal batch 1 on the same sample (no cross-sample leakage)."""
    torch.manual_seed(1)
    model = _lss(tb).eval()
    T, N = tb["data"]["temporal_frames"], len(tb["data"]["camera_names"])
    grids = _warp_grids(state_spec, T)
    x = _images(2, T, N, seed=5)
    idx = torch.from_numpy(scatter)
    with torch.no_grad():
        o2 = model(x, idx, grids)
        o1 = model(x[:1], idx, grids)
    for k in o1:
        assert torch.allclose(o2[k][:1], o1[k], atol=1e-4), k


def test_lss_backward_gives_finite_grads_no_optimizer(tb, scatter, state_spec):
    """One backward of a synthetic scalar (NOT a loss, no targets, no optimizer step)."""
    torch.manual_seed(2)
    model = _lss(tb).train()
    T, N = tb["data"]["temporal_frames"], len(tb["data"]["camera_names"])
    out = model(_images(1, T, N), torch.from_numpy(scatter), _warp_grids(state_spec, T))
    sum(v.mean() for v in out.values()).backward()
    params = list(model.parameters())
    assert all(p.grad is not None for p in params), "some parameters received no gradient"
    assert all(torch.isfinite(p.grad).all() for p in params)
    assert any(float(p.grad.abs().sum()) > 0 for p in params)


def test_lss_state_dict_round_trip_identical_outputs(tb, scatter, state_spec):
    torch.manual_seed(3)
    model = _lss(tb).eval()
    T, N = tb["data"]["temporal_frames"], len(tb["data"]["camera_names"])
    x, grids, idx = _images(1, T, N, seed=9), _warp_grids(state_spec, T), torch.from_numpy(scatter)
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    buf.seek(0)
    other = _lss(tb).eval()
    other.load_state_dict(torch.load(buf, map_location="cpu"))
    with torch.no_grad():
        a = model(x, idx, grids)
        b = other(x, idx, grids)
    for k in a:
        assert torch.equal(a[k], b[k]), k


def test_lss_eval_mode_is_deterministic(tb, scatter, state_spec):
    torch.manual_seed(4)
    model = _lss(tb).eval()
    T, N = tb["data"]["temporal_frames"], len(tb["data"]["camera_names"])
    x, grids, idx = _images(1, T, N, seed=2), _warp_grids(state_spec, T), torch.from_numpy(scatter)
    with torch.no_grad():
        a = model(x, idx, grids)["drivable"]
        b = model(x, idx, grids)["drivable"]
    assert torch.equal(a, b)


# ------------------------------------------------------------------------------------ LSS geometry

def _receptive_field_centroid(model: LSSBEV, fy: int, fx: int, seeds=range(4)) -> tuple:
    H, W = NET_HW
    ys, xs = np.mgrid[0:H, 0:W]
    acc = np.zeros((H, W))
    for s in seeds:
        torch.manual_seed(100 + s)
        x = torch.rand(1, 3, H, W).requires_grad_(True)
        f = model.block3(model.block2(model.block1(model.stem(x))))
        f[0, :, fy, fx].sum().backward()
        acc += x.grad[0].abs().sum(0).numpy()
    return float((acc * xs).sum() / acc.sum()), float((acc * ys).sum() / acc.sum())


def test_feature_cell_receptive_field_is_at_stride_times_index(tb):
    """Pins the lift convention: cell (r, c) is centred at network pixel (8c, 8r), NOT (c + 0.5) * 8 - 0.5.

    Measured centroid of the input-gradient map of the backbone (pixel-index convention).
    The earlier convention placed every cell 3.5 px away (about 0.23 m at 10 m for the front camera).
    """
    model = _lss(tb).eval()
    for (fy, fx) in [(9, 16), (4, 6), (13, 25)]:
        cx, cy = _receptive_field_centroid(model, fy, fx)
        assert abs(cx - 8 * fx) < 1.0, (fy, fx, cx)
        assert abs(cy - 8 * fy) < 1.0, (fy, fx, cy)
        assert abs(cx - (8 * fx + 3.5)) > 2.0   # the old convention is excluded


def test_lift_cells_round_trip_through_projection_py(rig, cams, spec, depths, scatter):
    """Every sampled feature cell and depth bin: unproject -> ego -> projection.py project gives back (8c, 8r),
    and the lift index equals the BEV cell of that same ego point. All six cameras."""
    for i, name in enumerate(cams):
        cam = rig[name]
        K_net = scale_intrinsics(cam.K, (cam.width, cam.height), (NET_HW[1], NET_HW[0]))
        for r in range(0, FEAT_HW[0], 3):
            for c in range(0, FEAT_HW[1], 4):
                for d_idx in range(0, len(depths), 7):
                    uv = np.array([[8.0 * c, 8.0 * r]])
                    pc = unproject(uv, float(depths[d_idx]), K_net)
                    pe = transform_points(cam.T_ego_cam, pc)
                    back = frame_points_to_pixels(pe, cam.T_ego_cam, K_net)
                    assert np.allclose(back.uv[0], uv[0], atol=1e-6), (name, r, c, d_idx)
                    row, col, inside = spec.metric_to_index(pe[:, 0], pe[:, 1])
                    expected = int(row[0] * spec.cols + col[0]) if inside[0] else spec.rows * spec.cols
                    assert int(scatter[i, d_idx, r, c]) == expected, (name, r, c, d_idx)


def test_front_camera_left_is_smaller_column_and_image_left(rig, cams, spec, depths, scatter):
    """Handedness: ego +Y (left) is image-left (u < cx) and BEV column < 80 (configs/bev.yaml)."""
    cam = rig["front"]
    K_net = scale_intrinsics(cam.K, (cam.width, cam.height), (NET_HW[1], NET_HW[0]))
    i = cams.index("front")
    for y_ego, sign in [(2.0, -1), (-2.0, +1)]:
        P = np.array([[10.0, y_ego, 0.0]])
        pr = frame_points_to_pixels(P, cam.T_ego_cam, K_net, image_size=(NET_HW[1], NET_HW[0]))
        assert bool(pr.valid[0])
        u, v = float(pr.uv[0, 0]), float(pr.uv[0, 1])
        assert (u - K_net[0, 2]) * sign > 0, (y_ego, u, K_net[0, 2])
        r_cell, c_cell = int(round(v / 8.0)), int(round(u / 8.0))
        d_idx = int(np.argmin(np.abs(depths - float(pr.depth[0]))))
        flat = int(scatter[i, d_idx, r_cell, c_cell])
        assert flat < spec.rows * spec.cols
        row, col = flat // spec.cols, flat % spec.cols
        expect_row, expect_col, _ = spec.metric_to_index(np.array([10.0]), np.array([y_ego]))
        assert abs(row - int(expect_row[0])) <= 4 and abs(col - int(expect_col[0])) <= 4, (row, col, expect_row, expect_col)
    assert int(spec.metric_to_index(np.array([10.0]), np.array([2.0]))[1][0]) < spec.cols // 2


def test_ego_warp_identity_is_exact_under_grid_sample(tb, state_spec):
    grid = torch.from_numpy(ego_warp_grid(state_spec, np.eye(4))[None])
    h = torch.rand(1, 32, *state_spec.shape)
    out = torch.nn.functional.grid_sample(h, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    assert torch.allclose(out, h, atol=1e-5)


def test_ego_warp_forward_motion_shifts_static_content_toward_rear(state_spec):
    """Ego moved +2 m forward. A static point seen at previous state cell (r0, c0) must appear in the current frame
    4 rows lower (2 m at 0.5 m; row = floor((x_max - x) / res) grows toward the rear), at the same column.
    Derivation: T_egot_egoprev = inv(T_t) maps a current point x to the previous frame as x + 2, so a current cell
    at x0 - 2 reads the previous content that sat at x0."""
    T_t = make_T(np.eye(3), [2.0, 0.0, 0.0])
    grid = torch.from_numpy(ego_warp_grid(state_spec, np.linalg.inv(T_t))[None])
    prev = torch.zeros(1, 1, *state_spec.shape)
    r0, c0 = 40, 30
    prev[0, 0, r0, c0] = 1.0
    cur = torch.nn.functional.grid_sample(prev, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    peak = tuple(int(v) for v in np.unravel_index(int(torch.argmax(cur)), cur.shape[-2:]))
    assert peak == (r0 + 4, c0), peak


# ------------------------------------------------------------------------------------ novel-view U-Net

def test_unet_shapes_range_and_state_batch1_and_2(rd):
    torch.manual_seed(0)
    model = _unet(rd).eval()
    for B in (1, 2):
        with torch.no_grad():
            rgb, state = model(**_unet_inputs(B))
        assert tuple(rgb.shape) == (B, 3, 288, 512)
        assert tuple(state.shape) == (B, rd["novel_view_unet"]["gru_hidden"], 36, 64)
        assert torch.isfinite(rgb).all() and torch.isfinite(state).all()
        assert float(rgb.min()) >= 0.0 and float(rgb.max()) <= 1.0
        assert rgb.device.type == "cpu"


def test_unet_backward_finite_no_optimizer(rd):
    torch.manual_seed(1)
    model = _unet(rd).train()
    rgb, _ = model(**_unet_inputs(1, seed=1))
    rgb.mean().backward()
    params = list(model.parameters())
    assert all(p.grad is not None for p in params)
    assert all(torch.isfinite(p.grad).all() for p in params)


def test_unet_every_input_is_wired(rd):
    """A dead input would leave the output unchanged; each must change the output."""
    torch.manual_seed(2)
    model = _unet(rd).eval()
    base_in = _unet_inputs(1, seed=7)
    with torch.no_grad():
        base, _ = model(**base_in)
        perturb = {
            "bev_virtual": base_in["bev_virtual"] + 0.5,
            "prev_image": base_in["prev_image"] + 0.5,
            "visibility": 1.0 - base_in["visibility"],
            "pose_code": base_in["pose_code"] + 1.0,
            "six_view": base_in["six_view"] + 1.0,
        }
        for k, v in perturb.items():
            out, _ = model(**{**base_in, k: v})
            diff = float((out - base).abs().mean()) * 255.0
            assert diff > 0.05, f"input {k} does not reach the output (mean abs change {diff:.4f} levels)"
        st = torch.randn(1, rd["novel_view_unet"]["gru_hidden"], 36, 64)
        out_state, _ = model(**{**base_in, "state": st})
        assert float((out_state - base).abs().mean()) * 255.0 > 0.05, "recurrent state does not reach the output"


def test_unet_state_dict_round_trip_and_determinism(rd):
    torch.manual_seed(3)
    model = _unet(rd).eval()
    inp = _unet_inputs(1, seed=4)
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    buf.seek(0)
    other = _unet(rd).eval()
    other.load_state_dict(torch.load(buf, map_location="cpu"))
    with torch.no_grad():
        a, _ = model(**inp)
        b, _ = other(**inp)
        c, _ = model(**inp)
    assert torch.equal(a, b)
    assert torch.equal(a, c)


def test_unet_he_init_is_not_degenerate_and_default_init_is_documented(rd):
    """Regression for the default-init collapse: with PyTorch's default init the untrained output barely depends on
    its input (measured 0.001 levels); He init gives a real signal path (measured about 16 levels)."""
    def sensitivity(init):
        torch.manual_seed(0)
        m = _unet(rd, init=init).eval()
        outs = []
        for s in range(3):
            with torch.no_grad():
                o, _ = m(**_unet_inputs(1, seed=s))
            outs.append(o)
        return float((outs[0] - outs[1]).abs().mean()) * 255.0
    he, default = sensitivity("he_normal"), sensitivity("default")
    assert he > 1.0, he
    assert he > 10.0 * default, (he, default)


def test_unet_rejects_unknown_init(rd):
    with pytest.raises(ValueError):
        _unet(rd, init="xavier_magic")


def test_flow_matching_stub_is_still_not_implemented():
    with pytest.raises(NotImplementedError):
        unet_mod.LatentFlowMatchingRenderer()


# ------------------------------------------------------------------------------------ NeuralRenderer (torch backend)

def _request(yaw=0.0, pitch=30.0, height=7.0):
    T_we = make_T(np.eye(3), [10.0, 0.0, 0.0])
    T_wv = chase_camera_pose(T_we, yaw_deg=yaw, pitch_deg=pitch, height_m=height, follow_distance_m=12.0)
    return VirtualViewRequest(T_world_virtual=T_wv, T_world_ego=T_we, K=K_from_fov(512, 288, 70.0))


def _bev(seed=7):
    return np.random.default_rng(seed).random((32, 120, 80)).astype(np.float32)


def test_renderer_torch_backend_runs_on_cpu_and_is_labelled_untrained():
    r = NeuralRenderer(backend="torch")
    assert r.backend == "torch_random"
    assert r.mode == ViewMode.NEURAL_UNTRAINED
    _assert_cpu(r._torch_model)
    img, info = r.render(_bev(), _request())
    assert img.shape == (288, 512, 3) and img.dtype == np.uint8
    assert info["mode"] == "NEURAL_UNTRAINED"
    assert "NEURAL_UNTRAINED" in info["label"] and "Not a learned renderer" in info["label"]
    assert info["weights"] == "random_untrained"
    assert info["oracle_inputs"] is False
    assert info["checkpoint"] is None


def test_renderer_torch_is_seeded_and_does_not_touch_global_rng():
    torch.manual_seed(123)
    before = torch.get_rng_state()
    a = NeuralRenderer(backend="torch")
    after = torch.get_rng_state()
    assert torch.equal(before, after), "renderer construction must not consume the global torch RNG"
    b = NeuralRenderer(backend="torch")
    ia, _ = a.render(_bev(), _request())
    ib, _ = b.render(_bev(), _request())
    assert np.array_equal(ia, ib)


def test_renderer_torch_output_depends_on_pose():
    r = NeuralRenderer(backend="torch")
    base, _ = r.render(_bev(), _request(yaw=0.0))
    other, _ = r.render(_bev(), _request(yaw=45.0))
    assert np.abs(base.astype(int) - other.astype(int)).mean() > 0.5


def test_renderer_default_backend_is_numpy_and_auto_selects_torch():
    assert NeuralRenderer().backend == "numpy_random"
    assert NeuralRenderer(backend="auto").backend == "torch_random"


# ------------------------------------------------------------------------------------ oracle separation

_FORBIDDEN_PARAM_TOKENS = ("target", "oracle", "teacher", "actor", "depth_gt", "semantic_gt", "instance",
                           "lidar", "rgb_gt", "label", "gt_")


def test_model_inference_signatures_take_camera_only_inputs():
    expected = {
        LSSBEV.forward: ["images", "scatter_index", "warp_grids"],
        LSSBEV.lift: ["images"],
        LSSBEV.splat: ["frustum_t", "scatter_index"],
        NovelViewUNet.forward: ["bev_virtual", "prev_image", "visibility", "pose_code", "six_view", "state"],
    }
    for fn, names in expected.items():
        params = [p for p in inspect.signature(fn).parameters if p not in ("self",)]
        assert params == names, (fn.__qualname__, params)
        blob = " ".join(params).lower()
        for tok in _FORBIDDEN_PARAM_TOKENS:
            assert tok not in blob, f"{fn.__qualname__} takes a forbidden input containing {tok!r}"


def test_model_sources_reference_no_targets_or_oracle_modules():
    """Executable code only (docstrings and comments ignored), like test_neural_untrained's renderer scan."""
    files = [Path(lss_mod.__file__), Path(unet_mod.__file__), REPO / "src/openrealityview/training/shape_check.py"]
    bad = ("targets/", "actors.json", "virtual_rgb", "target_rgb", "depth_gt", "semantic_gt",
           "datasets.synthetic", "oracle_loader", "oracle_schema", "teacher_views")
    for f in files:
        tree = ast.parse(f.read_text(encoding="utf-8"))
        doc = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
                b = node.body
                if b and isinstance(b[0], ast.Expr) and isinstance(getattr(b[0], "value", None), ast.Constant):
                    doc.add(id(b[0].value))
        tokens = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                tokens.append(node.id)
            elif isinstance(node, ast.Attribute):
                tokens.append(node.attr)
            elif isinstance(node, ast.alias):
                tokens.append(node.name)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc:
                tokens.append(node.value)
        blob = " ".join(tokens).lower()
        for tok in bad:
            assert tok.lower() not in blob, f"{f.name} executable code references {tok!r}"


# ------------------------------------------------------------------------------------ end to end and timing

def test_shape_check_end_to_end_passes_on_fixture():
    from openrealityview.training import shape_check

    rep = shape_check.run(latency_iters=2)
    failed = [r for r in rep["checks"] if not r["ok"]]
    assert not failed, failed
    assert rep["all_checks_passed"] is True
    assert rep["device"] == "cpu"
    assert rep["lss_params"] == rep["lss_params_analytic"] == 142_219
    assert rep["unet_params"] == 871_283
    assert rep["label"].startswith("SHAPE_AND_WIRING_CHECK")


def test_cpu_latency_p50_recorded_at_configured_sizes(tb, scatter, state_spec):
    """Timing only, a few iterations on a shared machine. The printed p50 is recorded in docs/logs (run with -s)."""
    model = _lss(tb).eval()
    T, N = tb["data"]["temporal_frames"], len(tb["data"]["camera_names"])
    x, grids, idx = _images(1, T, N), _warp_grids(state_spec, T), torch.from_numpy(scatter)
    lat = []
    with torch.no_grad():
        model(x, idx, grids)
        for _ in range(5):
            t0 = time.perf_counter()
            model(x, idx, grids)
            lat.append((time.perf_counter() - t0) * 1e3)
    unet = _unet(yaml.safe_load(RENDER_CFG.read_text())).eval()
    ulat = []
    inp = _unet_inputs(1)
    with torch.no_grad():
        unet(**inp)
        for _ in range(5):
            t0 = time.perf_counter()
            unet(**inp)
            ulat.append((time.perf_counter() - t0) * 1e3)
    p50_lss, p50_unet = float(np.percentile(lat, 50)), float(np.percentile(ulat, 50))
    print(f"\nCPU eval p50 (5 iters, threads={torch.get_num_threads()}): LSS-BEV B=1 T=4 N=6 144x256 = {p50_lss:.1f} ms; "
          f"U-Net B=1 288x512 = {p50_unet:.1f} ms")
    assert np.isfinite(p50_lss) and p50_lss > 0 and np.isfinite(p50_unet) and p50_unet > 0


# ------------------------------------------------------------------------------------ torch losses (known values)

def test_bce_with_logits_known_value_and_mask():
    from openrealityview.training.losses import bce_with_logits

    logits = torch.zeros(1, 1, 2, 2)
    target = torch.full((1, 1, 2, 2), 0.5)
    assert float(bce_with_logits(logits, target)) == pytest.approx(float(np.log(2.0)), rel=1e-6)
    # masked-out cells do not contribute
    target2 = target.clone()
    target2[..., 0, 0] = 1.0
    mask = torch.ones(1, 1, 2, 2)
    mask[..., 0, 0] = 0.0
    assert float(bce_with_logits(logits, target2, mask=mask)) == pytest.approx(float(np.log(2.0)), rel=1e-6)


def test_focal_loss_reduces_to_bce_at_gamma_zero_and_downweights_easy_cells():
    from openrealityview.training.losses import bce_with_logits, focal_occupancy_loss

    g = torch.Generator().manual_seed(0)
    logits = torch.randn(2, 1, 8, 8, generator=g)
    target = (torch.rand(2, 1, 8, 8, generator=g) > 0.5).float()
    assert float(focal_occupancy_loss(logits, target, gamma=0.0)) == pytest.approx(
        float(bce_with_logits(logits, target)), rel=1e-5)
    easy_logits = torch.full((1, 1, 4, 4), 8.0)       # confident and correct
    easy_target = torch.ones(1, 1, 4, 4)
    assert float(focal_occupancy_loss(easy_logits, easy_target, gamma=2.0)) < \
        float(bce_with_logits(easy_logits, easy_target)) * 1e-2


def test_l1_and_temporal_consistency_zero_for_identical_inputs():
    from openrealityview.training.losses import l1_loss, temporal_consistency_loss

    x = torch.rand(1, 3, 6, 6)
    assert float(l1_loss(x, x)) == pytest.approx(0.0, abs=1e-7)
    valid = torch.ones(1, 1, 6, 6)
    assert float(temporal_consistency_loss(x, x, valid)) == pytest.approx(0.0, abs=1e-7)
    assert float(temporal_consistency_loss(x, torch.zeros_like(x), torch.zeros(1, 1, 6, 6))) == pytest.approx(0.0, abs=1e-7)


def test_ssim_loss_is_positive_for_different_inputs():
    from openrealityview.training.losses import ssim_loss

    a = torch.zeros(1, 3, 32, 32)
    b = torch.ones(1, 3, 32, 32)
    assert float(ssim_loss(a, b)) > 0.5
