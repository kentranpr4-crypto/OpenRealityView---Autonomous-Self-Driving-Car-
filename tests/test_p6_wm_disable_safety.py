"""P6 H2 ablation switch through the REAL checkpoint loader: ``load_policy(path, planner_overrides={"disable_safety": True})``
drops the collision and off-road terms of the CEM cost and nothing else. The weights are bit-identical (state sha256), and
the cost of every candidate falls by exactly the discounted safety terms. CPU only, cpu_eval profile, no simulator."""

from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")

from openrealityview.worldmodel import StubEncoder, WorldModelSystem, load_config, seed_everything  # noqa: E402
from openrealityview.worldmodel.checkpoint import load_policy, save_checkpoint, state_sha256  # noqa: E402

CONFIG = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "configs", "p6_worldmodel.yaml"))


def _checkpoint(tmp_path):
    cfg = load_config(CONFIG, "cpu_eval")
    enc = StubEncoder(out_dim=32, seed=0, grid=(2, 4))
    seed_everything(0)
    system = WorldModelSystem(cfg, encoder=enc)
    meta = {"encoder": {"name": "stub", "kwargs": {"out_dim": 32, "seed": 0, "grid": [2, 4]}, "enc_dim": 32,
                        "grid": [2, 4], "cache_grid": [2, 4], "weights_sha256": state_sha256(enc)},
            "profile": "cpu_eval", "label": "CPU_SMOKE_PLUMBING_ONLY"}
    return save_checkpoint(tmp_path / "wm.pt", system, cfg, meta)


def test_disable_safety_keeps_the_weights_and_switches_off_both_safety_terms(tmp_path):
    path = _checkpoint(tmp_path)
    base = load_policy(path, device="cpu")
    ablate = load_policy(path, device="cpu", planner_overrides={"disable_safety": True})
    assert base.meta["planner_overrides"] == {} and ablate.meta["planner_overrides"] == {"disable_safety": True}
    assert state_sha256(base.module) == state_sha256(ablate.module)  # same weights and architecture
    assert base._planner.cost.use_collision and base._planner.cost.use_offroad
    assert not ablate._planner.cost.use_collision and not ablate._planner.cost.use_offroad
    assert ablate.cfg["world_model"] == base.cfg["world_model"]
    assert ablate.cfg["planner"]["disable_safety"] is True and base.cfg["planner"]["disable_safety"] is False


def test_disabled_cost_drops_exactly_the_discounted_safety_terms(tmp_path):
    path = _checkpoint(tmp_path)
    base = load_policy(path, device="cpu")
    ablate = load_policy(path, device="cpu", planner_overrides={"disable_safety": True})
    wm = base.module.wm
    g = torch.Generator().manual_seed(1)
    z_hist = torch.randn(1, wm.history, wm.S, wm.d, generator=g)
    nav = torch.randn(1, wm.nav_dim, generator=g)
    actions = torch.rand(6, base.cfg["planner"]["horizon"], 2, generator=g) * 2 - 1
    c_base = base._planner.cost.bind(z_hist, nav)(actions)
    c_ablate = ablate._planner.cost.bind(z_hist, nav)(actions)
    # expected difference: sum_k gamma^k (w_col * sigmoid(col_k) + w_off * sigmoid(off_k)), with the heads unchanged
    cost = base._planner.cost
    with torch.no_grad():
        z_roll = wm.rollout(z_hist.expand(actions.shape[0], -1, -1, -1), actions,
                            nav.expand(actions.shape[0], -1).unsqueeze(1).expand(-1, actions.shape[1], -1))
        s, d = z_roll.shape[-2], z_roll.shape[-1]
        out = base.module.heads(z_roll.reshape(-1, s, d), nav.expand(actions.shape[0], -1).unsqueeze(1).expand(
            -1, actions.shape[1], -1).reshape(-1, wm.nav_dim))
        h = actions.shape[1]
        disc = cost.gamma ** torch.arange(h, dtype=torch.float32)
        safety = ((cost.w_collision * torch.sigmoid(out["collision_logit"]).reshape(-1, h)
                   + cost.w_offroad * torch.sigmoid(out["offroad_logit"]).reshape(-1, h)) * disc).sum(dim=1)
    assert torch.allclose(c_base - c_ablate, safety, atol=1e-5)
    assert bool(torch.all(c_ablate < c_base))  # the safety terms are positive: the ablated cost is strictly lower


def test_planner_override_refuses_a_non_boolean_switch(tmp_path):
    path = _checkpoint(tmp_path)
    with pytest.raises(ValueError, match="not allowed at eval time"):
        load_policy(path, device="cpu", planner_overrides={"use_collision": False})
