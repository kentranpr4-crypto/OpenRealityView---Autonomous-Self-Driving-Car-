"""P3-G0 audit measurements for docs/P3_LSS_AUDIT.md. CPU only. Run with -s to print the MEASURED lines.

Asserts the shapes and counts the audit states, and prints the numbers that the audit quotes (MEASURED). No
performance claim: the model is untrained and the timing is not measured here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]
TRAIN_CFG = REPO / "configs" / "train_bev.yaml"
RIG_CFG = REPO / "configs" / "cameras_6.yaml"

from openrealityview.geometry import load_rig  # noqa: E402
from openrealityview.geometry.warp import BevGridSpec  # noqa: E402
from openrealityview.models.lss_bev import (  # noqa: E402
    LSSBEV,
    depth_bin_values,
    ego_warp_grid,
    lift_scatter_index,
)
from openrealityview.geometry.frames import make_T, rot_z  # noqa: E402

torch.set_num_threads(4)


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


@pytest.fixture(scope="module")
def tb():
    return yaml.safe_load(TRAIN_CFG.read_text())


@pytest.fixture(scope="module")
def setup(tb):
    rig = load_rig(RIG_CFG)
    cams = list(tb["data"]["camera_names"])
    sp = BevGridSpec.from_dict(tb["grid"])
    st = BevGridSpec(sp.x_min, sp.x_max, sp.y_min, sp.y_max, sp.resolution * tb["model"]["bev_stride"])
    m = tb["model"]["depth"]
    dv = depth_bin_values(float(m["min_m"]), float(m["max_m"]), int(m["num_bins"]))
    idx = lift_scatter_index(rig, cams, sp, (18, 32), (144, 256), dv)
    return dict(rig=rig, cams=cams, sp=sp, st=st, dv=dv, idx=idx)


def test_audit_scatter_coverage_measured(tb, setup):
    """MEASURED: how sparse the lift is on the 0.25 m grid for the six-camera rig at 144x256 (feat 18x32, D=48)."""
    idx, sp = setup["idx"], setup["sp"]
    dummy = sp.rows * sp.cols
    n_entries = idx.size
    in_grid = idx < dummy
    per_cam_cells = [len(np.unique(idx[i][idx[i] < dummy])) for i in range(idx.shape[0])]
    all_cells = len(np.unique(idx[idx < dummy]))
    print(f"\nMEASURED scatter: entries={n_entries} in_grid={int(in_grid.sum())} "
          f"({100.0 * in_grid.mean():.1f} %) dummy={int((~in_grid).sum())}")
    print(f"MEASURED scatter: unique BEV cells touched per camera={per_cam_cells}; "
          f"all cameras={all_cells} of {dummy} ({100.0 * all_cells / dummy:.1f} %)")
    flat = idx[idx < dummy]
    cnt = np.bincount(flat, minlength=dummy)
    nz = cnt[cnt > 0]
    print(f"MEASURED scatter multiplicity per touched cell: min={nz.min()} median={int(np.median(nz))} "
          f"p99={int(np.percentile(nz, 99))} max={nz.max()}")
    assert idx.shape == (6, 48, 18, 32) and idx.dtype == np.int64
    assert 0 < all_cells < dummy


def test_audit_fp16_scatter_error_measured_cpu(setup):
    """MEASURED on CPU (not CUDA): fp16 index_add_ vs fp64 reference on the real scatter index, values in [0, 2)."""
    idx = torch.from_numpy(setup["idx"]).reshape(-1)
    n = setup["sp"].rows * setup["sp"].cols
    g = torch.Generator().manual_seed(0)
    src64 = torch.rand(1, 64, idx.numel(), generator=g, dtype=torch.float64) * 2.0

    def splat(src):
        bev = src.new_zeros(1, 64, n + 1)
        bev.index_add_(2, idx, src)
        return bev[:, :, :n]

    ref = splat(src64).float()
    h = splat(src64.half()).float()
    err = (h - ref).abs()
    mask = ref.abs() > 1e-3
    rel = (err / ref.abs().clamp_min(1e-3))[mask]
    print(f"\nMEASURED fp16 (CPU) splat vs fp64: max abs err={float(err.max()):.4f} "
          f"max rel err={float(rel.max()):.2e} median rel err={float(rel.median()):.2e}")
    assert float(rel.max()) < 5e-3


def test_audit_stage_shapes_default_config_measured(tb, setup):
    """MEASURED: every stage at the configured size (144x256, T=2, B=1, N=6, D=48, C=64, 240x160 grid, 120x80 state)."""
    torch.manual_seed(0)
    model = LSSBEV.from_config(tb).eval()
    B, T, N = 1, 2, 6
    x = torch.rand(B, T, N, 3, 144, 256, generator=torch.Generator().manual_seed(0))
    idx = torch.from_numpy(setup["idx"])
    grids = torch.from_numpy(np.stack([ego_warp_grid(setup["st"], make_T(rot_z(0.05), [1.0, 0.1, 0.0]))]).astype(np.float32))
    shapes = {}
    with torch.no_grad():
        lf = model._lift_full(x)
        shapes["neck output (B*T*N, C+D, Hf, Wf)"] = tuple(lf["features"].shape)
        shapes["depth_prob (B,T,N,D,Hf,Wf)"] = tuple(lf["depth_prob"].shape)
        shapes["frustum (B,T,N,C,D,Hf,Wf)"] = tuple(lf["frustum"].shape)
        f0 = model.stem(x.flatten(0, 2))
        shapes["stem out (B*T*N, 16, 72, 128)"] = tuple(f0.shape)
        f1 = model.block1(f0)
        shapes["block1 out (B*T*N, 32, 36, 64)"] = tuple(f1.shape)
        f2 = model.block2(f1)
        shapes["block2 out (B*T*N, 64, 18, 32)"] = tuple(f2.shape)
        f3 = model.block3(f2)
        shapes["block3 out (B*T*N, 64, 18, 32)"] = tuple(f3.shape)
        shapes["heads out channels"] = model.heads.out_channels
        bev = model.splat(lf["frustum"][:, 0], idx)
        shapes["splat BEV (B,C,240,160)"] = tuple(bev.shape)
        xt = model.bev_enc(bev)
        shapes["bev_enc state (B,bev_c,120,80)"] = tuple(xt.shape)
        out = model.forward_with_aux(x, idx, grids)
        for k, v in out.items():
            shapes[f"output {k}"] = tuple(v.shape)
    for k, v in shapes.items():
        print(f"MEASURED shape: {k} = {v}")
    assert shapes["splat BEV (B,C,240,160)"] == (1, 64, 240, 160)
    assert shapes["bev_enc state (B,bev_c,120,80)"] == (1, 32, 120, 80)
    assert shapes["output drivable"] == (1, 1, 240, 160)
    assert shapes["output depth_logits"] == (1, 2, 6, 48, 18, 32)
    assert shapes["output warp_valid"] == (1, 1, 1, 120, 80)


def test_audit_bn_and_state_count_measured(tb):
    m = LSSBEV.from_config(tb).train()
    n_params = sum(p.numel() for p in m.parameters())
    n_bn = sum(1 for mod in m.modules() if isinstance(mod, torch.nn.BatchNorm2d))
    print(f"\nMEASURED params={n_params}  BatchNorm2d modules={n_bn}")
    assert n_params == 142_219 and n_bn == 5


def test_audit_warp_numbers_measured(setup):
    """MEASURED: the physical check of the warp (same numbers as in docs/P3_LSS_AUDIT.md section 3)."""
    from openrealityview.geometry.frames import invert, transform_points
    from openrealityview.geometry.warp import relative_ego_transform

    st = setup["st"]
    C = st.centers()
    cases = {
        "forward 2 m": (make_T(np.eye(3), [2.0, 0, 0]), (10.0, 0.0)),
        "yaw left 30 deg": (make_T(rot_z(np.deg2rad(30)), [0, 0, 0]), (10.0, 0.0)),
        "yaw right 30 deg": (make_T(rot_z(np.deg2rad(-30)), [0, 0, 0]), (10.0, 0.0)),
    }
    for name, (T_wt, w) in cases.items():
        prev = np.exp(-((C - np.array(w)) ** 2).sum(-1) / (2 * 0.6 ** 2)).astype(np.float32)
        grid = torch.from_numpy(ego_warp_grid(st, relative_ego_transform(T_wt, np.eye(4)))[None])
        out = torch.nn.functional.grid_sample(torch.from_numpy(prev)[None, None], grid, align_corners=False)[0, 0]
        wv = out.clamp(min=0).numpy().astype(np.float64)
        cen = (wv[..., None] * C).sum((0, 1)) / wv.sum()
        exp_ = transform_points(invert(T_wt), np.array([[w[0], w[1], 0.0]]))[0, :2]
        print(f"MEASURED warp {name}: warped centroid (x,y)=({cen[0]:.3f},{cen[1]:.3f}) "
              f"physical (x,y)=({exp_[0]:.3f},{exp_[1]:.3f}) |err|={np.abs(cen-exp_).max():.4f} m")
        assert np.abs(cen - exp_).max() < 0.02


def test_audit_determinism_facts_from_installed_torch_docs():
    """The CUDA determinism claims cite the installed torch docstring (no GPU is used)."""
    doc = torch.use_deterministic_algorithms.__doc__
    assert doc is not None
    start = doc.index("operations will act")          # section 1: made deterministic when mode=True
    end = doc.index("operations will throw a")          # section 2: raise RuntimeError when mode=True
    assert start < end
    acting = doc[start:end]
    throwing = doc[end:]
    assert "torch.index_add" in acting or "index_add" in acting
    assert "grid_sample" in throwing
    assert "interpolate" in throwing
