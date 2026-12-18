"""P6 world model: CEM planner and world-model cost on toy problems with known answers, plus the inference planner API."""

from __future__ import annotations

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from openrealityview.worldmodel import (  # noqa: E402
    CEMPlanner,
    WorldModelCost,
    WorldModelPlanner,
    build_planner,
    load_config,
    seed_everything,
)
from openrealityview.worldmodel.trainer import WorldModelSystem  # noqa: E402

CONFIG = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "configs", "p6_worldmodel.yaml"))


# ---------------------------------------------------------------- (a) quadratic cost with a known optimum

def test_cem_reaches_known_quadratic_optimum_within_tolerance():
    """20-dim quadratic with optimum a*; 8 CEM iterations (population 256, elites 32) get within 0.15 per entry.
    Measured: max-abs error 0.09-0.13 and best/zero-action cost ratio 0.016-0.022 over 5 seeds. With the default
    4 iterations the error is 0.29-0.45 (ratio 0.18-0.26), so the default iteration count is coarse for 20 dims."""
    for seed in range(3):
        g = torch.Generator().manual_seed(100 + seed)
        astar = torch.rand(10, 2, generator=g) * 1.2 - 0.6

        def cost(a):
            return ((a - astar) ** 2).sum(dim=(1, 2))

        res = CEMPlanner(horizon=10, population=256, elites=32, iterations=8, seed=seed).plan(cost)
        assert float((res.best_actions - astar).abs().max()) < 0.15
        assert res.best_cost < 0.05 * float(cost(torch.zeros(1, 10, 2))[0])


def test_cem_default_settings_improve_on_random_actions():
    g = torch.Generator().manual_seed(0)
    astar = torch.rand(10, 2, generator=g) * 1.2 - 0.6
    res = CEMPlanner(seed=0).plan(lambda a: ((a - astar) ** 2).sum(dim=(1, 2)))
    random_costs = ((torch.rand(256, 10, 2, generator=torch.Generator().manual_seed(1)) * 2 - 1 - astar) ** 2).sum(
        dim=(1, 2))
    assert res.best_cost < float(random_costs.min())
    assert CEMPlanner().iterations == 6  # ENGINEERING_DECISION a2 (P6-B2): default iterations 6 (was 4)
    assert len(res.elite_history) == 6
    assert res.best_actions.shape == (10, 2)
    assert res.candidates.shape == (256, 10, 2) and res.costs.shape == (256,)


def test_cem_actions_respect_bounds():
    res = CEMPlanner(population=64, elites=8, iterations=3, action_low=-0.3, action_high=0.7, seed=2).plan(
        lambda a: -a.sum(dim=(1, 2)))  # pushes towards the upper bound
    tol = 1e-6  # float32 rounding of the bounds
    assert float(res.candidates.min()) >= -0.3 - tol and float(res.candidates.max()) <= 0.7 + tol
    assert float(res.best_actions.max()) <= 0.7 + tol


def test_cem_is_deterministic_given_seed():
    cost = lambda a: ((a - 0.2) ** 2).sum(dim=(1, 2))  # noqa: E731
    r1 = CEMPlanner(seed=7).plan(cost)
    r2 = CEMPlanner(seed=7).plan(cost)
    r3 = CEMPlanner(seed=8).plan(cost)
    assert torch.equal(r1.best_actions, r2.best_actions)
    assert not torch.equal(r1.best_actions, r3.best_actions)


def test_cem_rejects_bad_configuration():
    with pytest.raises(ValueError):
        CEMPlanner(population=8, elites=16)
    with pytest.raises(ValueError):
        CEMPlanner(action_low=1.0, action_high=-1.0)


# ---------------------------------------------------------------- (b) toy dynamics: steer away from an obstacle

class _ToyWM:
    """Lateral-position dynamics: y_{k+1} = y_k + 0.2 * steer_k. Latent (N, h, S=1, d=2), channel 0 is y."""

    history = 1

    def rollout(self, z_hist, actions, nav):
        y = z_hist[:, -1, 0, 0]
        outs = []
        for k in range(actions.shape[1]):
            y = y + 0.2 * actions[:, k, 0]
            zz = torch.zeros(y.shape[0], 1, 2)
            zz[:, 0, 0] = y
            outs.append(zz)
        return torch.stack(outs, dim=1)


class _ToyHeads:
    """Collision where y > 0.2 (sharp sigmoid); never offroad; zero progress."""

    def __call__(self, z, nav):
        y = z[:, 0, 0]
        return {"collision_logit": 40.0 * (y - 0.2), "offroad_logit": torch.full_like(y, -20.0),
                "progress": torch.zeros_like(y)}


@pytest.mark.parametrize("y0,sign", [(0.25, -1), (-0.25, +1)])
def test_toy_obstacle_planner_steers_away(y0, sign):
    """Starting just inside the collision zone on the left (y0 > 0.2), a positive steering only makes it worse; the
    planner must steer right (negative). Mirror case: obstacle on the right, must steer left (positive)."""
    z_hist = torch.zeros(1, 1, 1, 2)
    z_hist[0, 0, 0, 0] = y0
    if y0 < 0:  # mirror: obstacle is on the right, i.e. collision where y < -0.2
        class _MirrorHeads(_ToyHeads):
            def __call__(self, z, nav):
                y = z[:, 0, 0]
                return {"collision_logit": -40.0 * (y + 0.2), "offroad_logit": torch.full_like(y, -20.0),
                        "progress": torch.zeros_like(y)}
        heads = _MirrorHeads()
    else:
        heads = _ToyHeads()
    cost = WorldModelCost(_ToyWM(), heads, gamma=0.9, w_collision=1.0, w_offroad=1.0, w_progress=0.0)
    res = CEMPlanner(horizon=5, population=256, elites=32, iterations=4, seed=3).plan(
        cost.bind(z_hist, torch.zeros(1, 11)))
    first = float(res.best_actions[0, 0])
    assert np.sign(first) == sign and abs(first) > 0.25, first
    assert res.best_cost < 0.2


# ---------------------------------------------------------------- world-model cost flags

def _toy_cost(**kw):
    return WorldModelCost(_ToyWM(), _ToyHeads(), gamma=0.9, w_progress=0.0, **kw)


def test_disable_safety_removes_collision_term():
    z_hist = torch.zeros(1, 1, 1, 2)
    z_hist[0, 0, 0, 0] = 0.5  # deep in the collision zone
    actions = torch.zeros(3, 4, 2)
    with_safety = _toy_cost().bind(z_hist, torch.zeros(1, 11))(actions)
    without = _toy_cost(use_collision=False, use_offroad=False).bind(z_hist, torch.zeros(1, 11))(actions)
    assert float(with_safety.min()) > 1.0
    assert float(without.abs().max()) < 1e-6  # only progress (zero) and smoothing (zero) remain


def test_smoothness_term_penalises_jerky_plans():
    z_hist = torch.zeros(1, 1, 1, 2)
    smooth = _toy_cost(w_smooth=1.0).bind(z_hist, torch.zeros(1, 11))
    plain = _toy_cost(w_smooth=0.0).bind(z_hist, torch.zeros(1, 11))
    jerky = torch.tensor([[[-1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]]])
    flat = torch.tensor([[[0.2, 0.0], [0.2, 0.0], [0.2, 0.0]]])
    assert float(smooth(jerky) - plain(jerky)) > float(smooth(flat) - plain(flat)) + 1.0


# ---------------------------------------------------------------- inference planner (tiny real world model)

def _smoke_system():
    seed_everything(0)
    cfg = load_config(CONFIG, "cpu_smoke")
    cfg["world_model"]["target_mode"] = "frozen"
    cfg["planner"]["iterations"] = 2
    cfg["planner"]["population"] = 32
    cfg["planner"]["elites"] = 4
    cfg["planner"]["horizon"] = 4
    system = WorldModelSystem(cfg)
    return cfg, system


def test_world_model_planner_history_warm_start_and_reset():
    cfg, system = _smoke_system()
    planner = build_planner(cfg, system)
    tokens = torch.randn(6, 8, cfg["encoder"]["enc_dim"])
    assert len(planner._hist) == 0
    planner.act(tokens, np.zeros(11, dtype=np.float32))
    assert len(planner._hist) == system.h  # warm start fills the history with the first latent
    planner.act(tokens * 0.5, np.zeros(11, dtype=np.float32))
    assert len(planner._hist) == system.h
    planner.reset()
    assert len(planner._hist) == 0


def test_world_model_planner_info_is_consistent():
    cfg, system = _smoke_system()
    planner = build_planner(cfg, system)
    action, info = planner.act(torch.randn(6, 8, cfg["encoder"]["enc_dim"]), np.zeros(11, dtype=np.float32))
    assert action.shape == (2,) and np.all(np.abs(action) <= 1.0)
    assert np.allclose(info["best_plan"][0].numpy(), action)
    costs = info["top_k_costs"].numpy()
    assert np.all(np.diff(costs) >= -1e-6)  # sorted ascending
    occ = info["imagined_occupancy"]
    assert set(np.unique(occ)).issubset({0, 1, 2})
    drv = info["imagined_drivable"]
    assert float(drv.min()) >= 0.0 and float(drv.max()) <= 1.0


def test_world_model_planner_without_probe_omits_imagined_maps():
    cfg, system = _smoke_system()
    planner = WorldModelPlanner(system.wm, system.heads,
                                WorldModelCost(system.wm, system.heads),
                                CEMPlanner(horizon=3, population=16, elites=4, iterations=1, seed=0),
                                probe=None, encoder=None, nav_dim=11)
    _, info = planner.act(torch.randn(6, 8, cfg["encoder"]["enc_dim"]), np.zeros(11, dtype=np.float32))
    assert "imagined_occupancy" not in info and "best_plan" in info
