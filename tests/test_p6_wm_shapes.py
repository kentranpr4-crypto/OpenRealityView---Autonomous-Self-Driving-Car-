"""P6 world model: tensor shapes of every module (default and cpu_smoke dims), rollout length, public inference API."""

from __future__ import annotations

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from openrealityview.worldmodel import (  # noqa: E402
    BCPolicy,
    CostHeads,
    OccupancyProbe,
    StubEncoder,
    TARGET_MODES,
    WorldModel,
    build_bc_policy,
    build_planner,
    load_config,
    seed_everything,
)
from openrealityview.worldmodel.model import AttentionPool  # noqa: E402
from openrealityview.worldmodel.trainer import WorldModelSystem  # noqa: E402

CONFIG = os.path.join(os.path.dirname(__file__), "..", "configs", "p6_worldmodel.yaml")
CONFIG = os.path.normpath(CONFIG)


def smoke_cfg(**overrides):
    cfg = load_config(CONFIG, "cpu_smoke")
    for section, values in overrides.items():
        cfg[section].update(values)
    return cfg


def test_default_config_loads_with_expected_dims():
    cfg = load_config(CONFIG)
    assert cfg["world_model"]["d"] == 128
    assert cfg["encoder"]["grid"] == [2, 4]
    assert cfg["world_model"]["nav_dim"] == 11
    assert cfg["world_model"]["target_mode"] in TARGET_MODES
    assert cfg["planner"]["horizon"] == 10 and cfg["planner"]["population"] == 256


def test_worldmodel_latent_rollout_and_forward_shapes():
    torch.manual_seed(0)
    b, t, k, enc, d, nav = 3, 4, 8, 16, 32, 11
    s = 6 * k
    wm = WorldModel(enc_dim=enc, n_tokens=k, d=d, n_layers=2, n_heads=2, history=2, nav_dim=nav,
                    target_mode="sigreg")
    tokens = torch.randn(b, t, 6, k, enc)
    actions = torch.rand(b, t - 1, 2) * 2 - 1
    navs = torch.randn(b, t, nav)
    z = wm.latent(tokens)
    assert z.shape == (b, t, s, d)
    assert wm.latent(tokens[:, 0]).shape == (b, s, d)  # no time axis works too
    out = wm(tokens, actions, navs)
    h = wm.history
    assert out["z_online"].shape == (b, t, s, d)
    assert out["z_target"].shape == (b, t, s, d)
    assert out["z_roll"].shape == (b, t - h, s, d)
    assert out["pred_1step"].ndim == 0 and out["pred_rollout"].ndim == 0
    assert out["sigreg_raw"].ndim == 0


@pytest.mark.parametrize("horizon", [1, 3, 6])
def test_rollout_shapes_for_h_steps(horizon):
    torch.manual_seed(0)
    b, s, d, nav = 2, 48, 32, 11
    wm = WorldModel(enc_dim=16, n_tokens=8, d=d, n_layers=2, n_heads=2, history=2, nav_dim=nav)
    z_hist = torch.randn(b, 2, s, d)
    acts = torch.rand(b, horizon, 2) * 2 - 1
    assert wm.rollout(z_hist, acts, torch.randn(b, horizon, nav)).shape == (b, horizon, s, d)
    assert wm.rollout(z_hist, acts, torch.randn(b, nav)).shape == (b, horizon, s, d)
    assert wm.predict_next(z_hist, acts[:, 0], torch.randn(b, nav)).shape == (b, s, d)


def test_predict_next_rejects_wrong_history_length():
    wm = WorldModel(enc_dim=8, n_tokens=2, d=16, n_layers=1, n_heads=2, history=2, nav_dim=3)
    with pytest.raises(ValueError):
        wm.predict_next(torch.randn(1, 3, 12, 16), torch.zeros(1, 2), torch.zeros(1, 3))


@pytest.mark.parametrize("mode", TARGET_MODES)
def test_all_target_modes_construct_and_run(mode):
    torch.manual_seed(0)
    wm = WorldModel(enc_dim=8, n_tokens=2, d=16, n_layers=1, n_heads=2, history=2, nav_dim=3, target_mode=mode)
    tokens = torch.randn(2, 4, 6, 2, 8)
    out = wm(tokens, torch.zeros(2, 3, 2), torch.zeros(2, 4, 3))
    assert out["z_roll"].shape == (2, 2, 12, 16)
    assert (wm.target_projector is not None) == (mode == "ema")
    assert wm.projector.linear.weight.requires_grad == (mode != "frozen")


def test_invalid_target_mode_raises():
    with pytest.raises(ValueError):
        WorldModel(enc_dim=8, n_tokens=2, d=16, n_layers=1, n_heads=2, target_mode="bogus")


def test_cost_heads_shapes():
    heads = CostHeads(n_tokens=48, d=32, nav_dim=11, n_queries=4, hidden=16, nav_hidden=8)
    out = heads(torch.randn(5, 48, 32), torch.randn(5, 11))
    assert set(out) == {"collision_logit", "offroad_logit", "progress"}
    assert all(v.shape == (5,) for v in out.values())


def test_attention_pool_shape():
    pool = AttentionPool(n_tokens=12, d=16, n_queries=3)
    assert pool(torch.randn(7, 12, 16)).shape == (7, 4 * 16)


def test_occupancy_probe_shapes_and_upsample():
    probe = OccupancyProbe(n_tokens=48, d=32, grid_hw=(60, 40), dq=8)
    occ, drv = probe(torch.randn(5, 48, 32))
    assert occ.shape == (5, 3, 60, 40)
    assert drv.shape == (5, 1, 60, 40)
    up = OccupancyProbe.upsample(occ, factor=4)
    assert up.shape == (5, 3, 240, 160)


def test_bc_policy_shapes_and_range():
    torch.manual_seed(0)
    pol = BCPolicy(enc_dim=8, n_tokens=2, d=16, n_queries=2, nav_dim=3, nav_hidden=4, hidden=16, chunk=3)
    out = pol(torch.randn(4, 6, 2, 8), torch.randn(4, 3))
    assert out.shape == (4, 3, 2)
    assert float(out.detach().abs().max()) <= 1.0


def test_system_builds_from_default_config_with_expected_shapes():
    cfg = load_config(CONFIG)
    system = WorldModelSystem(cfg)
    assert system.wm.S == 48
    assert system.wm.d == 128
    out = system.heads(torch.randn(2, 48, 128), torch.randn(2, 11))
    assert out["progress"].shape == (2,)
    occ, drv = system.probe(torch.randn(2, 48, 128))
    assert occ.shape == (2, 3, 60, 40)


def test_planner_act_contract_tokens_path():
    """act(obs, nav) -> ((2,) action in [-1, 1], info). Token obs need no encoder; images need one."""
    seed_everything(0)
    cfg = smoke_cfg(world_model={"target_mode": "frozen"})
    system = WorldModelSystem(cfg)
    planner = build_planner(cfg, system)
    planner.reset()
    obs = torch.randn(6, 8, cfg["encoder"]["enc_dim"])
    action, info = planner.act(obs, np.zeros(11, dtype=np.float32))
    assert action.shape == (2,) and action.dtype == np.float32
    assert np.all(np.abs(action) <= 1.0)
    h = cfg["planner"]["horizon"]
    assert info["best_plan"].shape == (h, 2)
    assert info["top_k_actions"].shape[1:] == (h, 2)
    assert info["imagined_occupancy"].shape == (h, 60, 40)
    assert info["imagined_drivable"].shape == (h, 60, 40)
    with pytest.raises(ValueError):
        planner.act(torch.zeros(6, 3, 72, 128, dtype=torch.uint8), np.zeros(11))  # images without an encoder


def test_planner_act_contract_image_path_with_encoder():
    seed_everything(0)
    cfg = smoke_cfg(world_model={"target_mode": "frozen"})
    enc = StubEncoder(out_dim=cfg["encoder"]["enc_dim"], seed=0)
    system = WorldModelSystem(cfg, encoder=enc)
    planner = build_planner(cfg, system)
    g = torch.Generator().manual_seed(0)
    img = (torch.rand(6, 3, 72, 128, generator=g) * 255).to(torch.uint8)
    action, _ = planner.act(img, np.zeros(11, dtype=np.float32))
    assert action.shape == (2,)


def test_bc_act_contract_with_encoder_and_tokens():
    seed_everything(0)
    cfg = smoke_cfg()
    enc = StubEncoder(out_dim=cfg["encoder"]["enc_dim"], seed=0)
    pol = build_bc_policy(cfg, encoder=enc)
    pol.eval()
    action, info = pol.act(torch.randn(6, 8, cfg["encoder"]["enc_dim"]), np.zeros(11, dtype=np.float32))
    assert action.shape == (2,)
    assert info["chunk"].shape == (cfg["bc"]["chunk"], 2)
    img = (torch.rand(6, 3, 72, 128) * 255).to(torch.uint8)
    action2, _ = pol.act(img, np.zeros(11, dtype=np.float32))
    assert action2.shape == (2,)
    with pytest.raises(ValueError):
        build_bc_policy(cfg).act(img, np.zeros(11, dtype=np.float32))
