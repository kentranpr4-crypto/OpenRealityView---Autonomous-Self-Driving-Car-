"""Untrained neural path: NumPy renderer contract, checkpoint refusal, LSS geometry plumbing.

Torch-dependent tests use ``pytest.importorskip("torch")``. Since P25-E (CPU torch 2.14.1 installed in .venv) they
RUN and pass; they skip only where torch is absent. Deeper torch checks live in tests/test_torch_models.py.
"""

from __future__ import annotations

import inspect
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from openrealityview.datasets.schema import ViewMode
from openrealityview.geometry.frames import make_T, transform_points
from openrealityview.geometry.projection import K_from_fov, chase_camera_pose
from openrealityview.geometry.warp import BevGridSpec
from openrealityview.rendering import neural_renderer as nr
from openrealityview.rendering.neural_renderer import (
    CheckpointUnavailableError,
    NeuralRenderer,
    VirtualViewRequest,
)

REPO = Path(__file__).resolve().parents[1]
RENDERER_CFG = REPO / "configs" / "renderer.yaml"
TRAIN_CFG = REPO / "configs" / "train_bev.yaml"


# ------------------------------------------------------------------------------ fixtures

@pytest.fixture(scope="module")
def renderer() -> NeuralRenderer:
    return NeuralRenderer()


@pytest.fixture(scope="module")
def bev(renderer) -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.random((32,) + renderer.bev_spec.shape).astype(np.float32)


def _request(height_m: float = 7.0, yaw_deg: float = 0.0, pitch_deg: float = 30.0,
             follow_m: float = 12.0) -> VirtualViewRequest:
    T_world_ego = make_T(np.eye(3), [10.0, 0.0, 0.0])
    T_world_virtual = chase_camera_pose(T_world_ego, yaw_deg=yaw_deg, pitch_deg=pitch_deg,
                                        height_m=height_m, follow_distance_m=follow_m)
    return VirtualViewRequest(T_world_virtual=T_world_virtual, T_world_ego=T_world_ego,
                              K=K_from_fov(512, 288, 70.0))


# ------------------------------------------------------------------------------ renderer contract

def test_mode_is_untrained_and_label_is_stamped(renderer, bev):
    assert renderer.mode == ViewMode.NEURAL_UNTRAINED
    img, info = renderer.render(bev, _request())
    assert info["mode"] == "NEURAL_UNTRAINED"
    assert info["weights"] == "random_untrained"
    assert "NEURAL_UNTRAINED" in info["label"] and "Not a learned renderer" in info["label"]
    assert info["oracle_inputs"] is False
    assert info["checkpoint"] is None


def test_output_shape_dtype_and_latency_field(renderer, bev):
    img, info = renderer.render(bev, _request())
    assert img.shape == (288, 512, 3) and img.dtype == np.uint8
    assert isinstance(info["latency_ms"], float) and info["latency_ms"] > 0
    assert set(info["stage_ms"]) == {"ground_projection", "network"}
    assert info["output_hw"] == [288, 512]


def test_deterministic_with_fixed_seed(bev):
    a, _ = NeuralRenderer().render(bev, _request())
    b, _ = NeuralRenderer().render(bev, _request())
    assert np.array_equal(a, b)


def test_output_changes_with_virtual_pose(renderer, bev):
    """Not a fixed screenshot: height, yaw and pitch must each change the rendered view."""
    base, _ = renderer.render(bev, _request(height_m=7.0, yaw_deg=0.0, pitch_deg=30.0))
    for kwargs in ({"height_m": 9.0}, {"yaw_deg": 45.0}, {"pitch_deg": 50.0}):
        other, _ = renderer.render(bev, _request(**{**dict(height_m=7.0, yaw_deg=0.0, pitch_deg=30.0), **kwargs}))
        assert np.abs(base.astype(int) - other.astype(int)).mean() > 0.5, kwargs


def test_optional_inputs_none_and_prev_image_are_accepted(renderer, bev):
    img0, info0 = renderer.render(bev, _request(), visibility=None, prev_image=None)
    assert info0["prev_image_used"] is False and info0["visibility_source"] == "none_assumed_inside_grid"
    vis = np.zeros(renderer.bev_spec.shape, dtype=np.float32)
    img1, info1 = renderer.render(bev, _request(), visibility=vis, prev_image=img0)
    assert info1["prev_image_used"] is True and info1["visibility_source"] == "provided"
    assert img1.shape == (288, 512, 3)


def test_visibility_mask_changes_output(renderer, bev):
    full, _ = renderer.render(bev, _request(), visibility=np.ones(renderer.bev_spec.shape, np.float32))
    none, _ = renderer.render(bev, _request(), visibility=np.zeros(renderer.bev_spec.shape, np.float32))
    assert not np.array_equal(full, none)


def test_no_oracle_or_teacher_parameter_exists(renderer, bev):
    sig = inspect.signature(NeuralRenderer.render)
    names = " ".join(sig.parameters).lower()
    for bad in ("target", "teacher", "oracle", "actor", "depth", "semantic", "instance", "lidar", "rgb_gt"):
        assert bad not in names, f"render() must not accept {bad!r}"
    with pytest.raises(TypeError):
        renderer.render(bev, _request(), target_rgb=np.zeros((288, 512, 3), np.uint8))


def test_source_never_references_teacher_or_oracle_paths():
    """Scan executable code (identifiers and string literals), ignoring docstrings and comments."""
    import ast

    tree = ast.parse(Path(nr.__file__).read_text(encoding="utf-8"))
    doc_nodes = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant):
                doc_nodes.add(id(body[0].value))
    tokens = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            tokens.append(node.id)
        elif isinstance(node, ast.Attribute):
            tokens.append(node.attr)
        elif isinstance(node, ast.arg):
            tokens.append(node.arg)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_nodes:
            tokens.append(node.value)
    blob = " ".join(tokens).lower()
    for token in ("targets/", "actors.json", "virtual_rgb", "target_rgb", "depth_gt", "semantic_gt", "teacher"):
        assert token not in blob, f"neural_renderer executable code references {token}"


def test_rejects_bad_inputs(renderer, bev):
    with pytest.raises(ValueError):
        renderer.render(bev[:, :10], _request())
    with pytest.raises(ValueError):
        renderer.render(bev[:5], _request())
    with pytest.raises(ValueError):
        renderer.render(bev, _request(), prev_image=np.zeros((10, 10, 3), np.uint8))
    with pytest.raises(ValueError):
        renderer.render(bev, _request(), visibility=np.ones((3, 3)))
    bad = bev.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        renderer.render(bad, _request())
    with pytest.raises(TypeError):
        renderer.render(bev, "not a pose")


def test_virtual_pose_mapping_is_equivalent_to_request(renderer, bev):
    req = _request()
    m = {"T_world_virtual": req.T_world_virtual, "T_world_ego": req.T_world_ego, "K": req.K}
    a, _ = renderer.render(bev, req)
    b, _ = renderer.render(bev, m)
    assert np.array_equal(a, b)
    with pytest.raises(TypeError):
        renderer.render(bev, {**m, "target_rgb": None})


def test_virtual_camera_pose_schema_is_accepted(renderer, bev):
    from openrealityview.datasets.schema import Pose, VirtualCameraPose

    req = _request()
    vcp = VirtualCameraPose(pose_id="p0", yaw_deg=0, pitch_deg=30, height_m=7, follow_distance_m=12,
                            fov_h_deg=70.0, width=512, height=288,
                            T_world_virtual=Pose.from_matrix(req.T_world_virtual, name="T_world_virtual"))
    r2 = VirtualViewRequest.from_virtual_camera_pose(vcp, req.T_world_ego)
    img, _ = renderer.render(bev, r2)
    assert img.shape == (288, 512, 3)


# ------------------------------------------------------------------------------ checkpoints

def test_missing_checkpoint_fails_clearly_and_mode_stays_untrained(renderer, tmp_path):
    with pytest.raises(CheckpointUnavailableError, match="no learned checkpoint|not found"):
        renderer.load_checkpoint(tmp_path / "nope.pt")
    assert renderer.mode == ViewMode.NEURAL_UNTRAINED


def test_checkpoint_without_heldout_sidecar_is_refused(renderer, tmp_path):
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"not really a checkpoint")
    with pytest.raises(CheckpointUnavailableError, match="sidecar|held-out"):
        renderer.load_checkpoint(ckpt)
    assert renderer.mode == ViewMode.NEURAL_UNTRAINED


def test_sidecar_missing_keys_is_refused(renderer, tmp_path):
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"x")
    (tmp_path / "model.pt.eval.json").write_text('{"metrics": {}}', encoding="utf-8")
    with pytest.raises(CheckpointUnavailableError, match="lacks held-out"):
        renderer.load_checkpoint(ckpt)
    assert renderer.mode == ViewMode.NEURAL_UNTRAINED


def test_config_checkpoint_path_is_null_so_no_predicted_mode():
    cfg = yaml.safe_load(RENDERER_CFG.read_text())
    assert cfg["checkpoint"] is None


def test_constructor_with_missing_checkpoint_raises(tmp_path):
    with pytest.raises(CheckpointUnavailableError):
        NeuralRenderer(checkpoint=tmp_path / "missing.pt")


def test_torch_backend_request_without_torch_is_refused(monkeypatch):
    """The refusal branch must be tested whether or not torch is installed: the importability probe is patched to
    'absent' (previously this test skipped once torch was installed, which hid the branch)."""
    monkeypatch.setattr(nr, "_torch_importable", lambda: False)
    with pytest.raises(CheckpointUnavailableError, match="torch"):
        NeuralRenderer(backend="torch")


# ------------------------------------------------------------------------------ latency (sanity only)

def test_latency_sanity_is_recorded(renderer, bev):
    """Loose sanity bound only (CPU is shared). Real p50/p95 are measured in docs/EXPERIMENTS.md."""
    lat = []
    for i in range(8):
        t = time.perf_counter()
        renderer.render(bev, _request(yaw_deg=5.0 * i))
        lat.append((time.perf_counter() - t) * 1e3)
    assert float(np.percentile(lat, 50)) < 1000.0


# ------------------------------------------------------------------------------ import without torch

def test_importing_renderer_never_touches_torch_and_models_import_is_guarded():
    """The renderer (default path) must never IMPORT torch: torch stays out of sys.modules. Its backend
    selection only PROBES importlib.util.find_spec("torch"), which does not execute the import. The models
    package performs a GUARDED import (try/except) at module load, so a missing torch never breaks it."""
    code = r"""
import sys
class Rec:
    hits = []
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            Rec.hits.append(name)
        return None
sys.meta_path.insert(0, Rec())
import openrealityview.rendering.neural_renderer
from openrealityview.rendering.neural_renderer import NeuralRenderer
NeuralRenderer()
print("RENDERER_TORCH_IN_SYS_MODULES", "torch" in sys.modules, "PROBES", Rec.hits)
import openrealityview.models
import openrealityview.models.lss_bev
import openrealityview.models.novel_view_unet
print("MODELS_IMPORTED_OK", openrealityview.models.TORCH_AVAILABLE)
"""
    env = {k: v for k, v in os.environ.items()}
    p = subprocess.run([sys.executable, "-c", code], cwd=str(REPO), capture_output=True, text=True, timeout=120, env=env)
    assert p.returncode == 0, p.stderr
    assert "RENDERER_TORCH_IN_SYS_MODULES False" in p.stdout, p.stdout
    assert "MODELS_IMPORTED_OK" in p.stdout


# ------------------------------------------------------------------------------ LSS geometry plumbing (numpy)

def _rig():
    from openrealityview.geometry import load_rig

    return load_rig(REPO / "configs" / "cameras_6.yaml")


def test_scale_intrinsics_keeps_pixel_centres():
    from openrealityview.models.lss_bev import scale_intrinsics

    K = K_from_fov(640, 360, 80.0)
    K2 = scale_intrinsics(K, (640, 360), (256, 144))
    # the centre of the source image (pixel-centre convention) maps to the centre of the target
    assert K2[0, 2] == pytest.approx((K[0, 2] + 0.5) * 0.4 - 0.5)
    assert K2[0, 0] == pytest.approx(K[0, 0] * 0.4)
    assert K2[1, 1] == pytest.approx(K[1, 1] * 0.4)


def test_lift_index_centre_pixel_matches_known_ego_point():
    """Front camera: the optical-axis point at a bin depth d is T_ego_cam @ (0, 0, d) (known geometry).

    The principal point projects to the centre of the 18x32 feature map, so the central feature cells
    at depth bin d must land within 2 BEV cells (0.25 m) of that known ego point.
    """
    from openrealityview.models.lss_bev import depth_bin_values, lift_scatter_index

    rig = _rig()
    spec = BevGridSpec(-30, 30, -20, 20, 0.25)
    depths = depth_bin_values(1.0, 60.0, 48)
    idx = lift_scatter_index(rig, ["front"], spec, (18, 32), (144, 256), depths)
    assert idx.shape == (1, 48, 18, 32)
    T = np.asarray(rig["front"].T_ego_cam, dtype=float)
    d_idx = int(np.argmin(np.abs(depths - 10.0)))
    d = float(depths[d_idx])
    p = transform_points(T, np.array([[0.0, 0.0, d]]))[0]
    # mount xyz (3.2, 0, 1.4), pitch 6 deg down -> forward = 3.2 + d cos6, height = 1.4 - d sin6
    assert p[0] == pytest.approx(3.2 + d * np.cos(np.radians(6.0)), abs=1e-6)
    assert p[2] == pytest.approx(1.4 - d * np.sin(np.radians(6.0)), abs=1e-6)
    exp_row, exp_col, inside = spec.metric_to_index(np.array([p[0]]), np.array([p[1]]))
    assert bool(inside[0])
    cells = idx[0, d_idx, 8:10, 15:17].reshape(-1)
    assert np.all(cells != spec.rows * spec.cols)
    rows, cols = cells // spec.cols, cells % spec.cols
    dist = np.maximum(np.abs(rows - exp_row[0]), np.abs(cols - exp_col[0])).min()
    assert dist <= 2, f"central cells are {dist} BEV cells away from the known ego point"


def test_lift_index_outside_grid_uses_dummy():
    from openrealityview.models.lss_bev import depth_bin_values, lift_scatter_index

    rig = _rig()
    spec = BevGridSpec(-30, 30, -20, 20, 0.25)
    idx = lift_scatter_index(rig, ["rear"], spec, (18, 32), (144, 256), depth_bin_values(1.0, 60.0, 8))
    # rear camera looks backwards: points far in front of the ego vehicle fall outside the grid
    assert np.all((idx >= 0) & (idx <= spec.rows * spec.cols))
    assert np.any(idx == spec.rows * spec.cols)


def test_ego_warp_identity_and_translation():
    from openrealityview.models.lss_bev import ego_warp_grid

    spec = BevGridSpec(-30, 30, -20, 20, 0.5)
    g = ego_warp_grid(spec, np.eye(4))
    R, C = spec.shape
    assert g.shape == (R, C, 2)
    assert g[0, 0, 0] == pytest.approx((0.5) / C * 2 - 1)
    assert g[0, 0, 1] == pytest.approx((0.5) / R * 2 - 1)
    # Ego moved +2 m forward (T_world_ego_t = translation(+2)). The warp input is T_egot_egoprev = inv(T_t) @ I,
    # i.e. translation(-2). A current cell at x then reads the PREVIOUS grid at x + 2 (one row further forward),
    # which means the row index decreases by 4 at 0.5 m resolution.
    T_t = make_T(np.eye(3), [2.0, 0.0, 0.0])
    gt = ego_warp_grid(spec, np.linalg.inv(T_t))
    row_identity = (g[10, 20, 1] + 1) / 2 * R - 0.5
    row_shifted = (gt[10, 20, 1] + 1) / 2 * R - 0.5
    assert row_shifted == pytest.approx(row_identity - 4.0, abs=1e-4)


# ------------------------------------------------------------------------------ budget vs analytic regression

def test_budget_totals_are_pinned_regression():
    """Pinned analytic totals. Changing an architecture changes these numbers on purpose (update together)."""
    from openrealityview.training.budget import lss_bev_budget, novel_view_unet_budget

    tb = yaml.safe_load(TRAIN_CFG.read_text())
    rd = yaml.safe_load(RENDERER_CFG.read_text())
    assert lss_bev_budget(tb).params == 142_219
    assert novel_view_unet_budget(rd).params == 871_283


# ------------------------------------------------------------------------------ torch-gated (SKIP here)

def test_torch_lss_param_count_matches_analytic_budget():
    pytest.importorskip("torch")
    from openrealityview.models.lss_bev import LSSBEV
    from openrealityview.training.budget import lss_bev_budget

    tb = yaml.safe_load(TRAIN_CFG.read_text())
    model = LSSBEV.from_config(tb)
    n = sum(p.numel() for p in model.parameters())
    assert n == lss_bev_budget(tb).params


def test_torch_lss_forward_shapes_and_untrained_flag():
    torch = pytest.importorskip("torch")
    from openrealityview.models.lss_bev import LSSBEV, ego_warp_grid, lift_scatter_index, depth_bin_values
    from openrealityview.geometry.warp import BevGridSpec

    torch.manual_seed(0)
    tb = yaml.safe_load(TRAIN_CFG.read_text())
    model = LSSBEV.from_config(tb).eval()
    spec = BevGridSpec.from_dict(tb["grid"])
    state_spec = BevGridSpec(spec.x_min, spec.x_max, spec.y_min, spec.y_max, spec.resolution * 2)
    idx = lift_scatter_index(_rig(), tb["data"]["camera_names"], spec, (18, 32), (144, 256),
                             depth_bin_values(1.0, 60.0, 48))
    B, T, N = 1, 2, 6
    images = torch.zeros(B, T, N, 3, 144, 256)
    grids = torch.from_numpy(np.stack([ego_warp_grid(state_spec, np.eye(4))] * (T - 1)))
    with torch.no_grad():
        out = model(images, torch.from_numpy(idx), grids)
    assert out["drivable"].shape == (B, 1, 240, 160)
    assert out["semantic"].shape == (B, 8, 240, 160)
    assert out["uncertainty"].shape == (B, 1, 240, 160)


def test_torch_unet_param_count_and_shapes():
    torch = pytest.importorskip("torch")
    from openrealityview.models.novel_view_unet import NovelViewUNet
    from openrealityview.training.budget import novel_view_unet_budget

    rd = yaml.safe_load(RENDERER_CFG.read_text())
    model = NovelViewUNet(in_bev_channels=32, base_width=16, gru_hidden=64).eval()
    assert sum(p.numel() for p in model.parameters()) == novel_view_unet_budget(rd).params
    B, H, W = 1, 288, 512
    with torch.no_grad():
        rgb, state = model(torch.zeros(B, 32, H, W), torch.zeros(B, 3, H, W), torch.zeros(B, 1, H, W),
                           torch.zeros(B, 16), torch.zeros(B, 6, 64), None)
    assert rgb.shape == (B, 3, H, W)
    assert state.shape == (B, 64, H // 8, W // 8)
    assert float(rgb.min()) >= 0.0 and float(rgb.max()) <= 1.0


def test_flow_matching_is_explicitly_not_implemented():
    from openrealityview.models.novel_view_unet import LatentFlowMatchingRenderer

    with pytest.raises(NotImplementedError, match="NOT IMPLEMENTED"):
        LatentFlowMatchingRenderer()
