"""P6 world model: eval-time CEM overrides through load_policy(planner_overrides=...). The override changes only the planner
section of the checkpoint config; the weights and the architecture are bit-identical. CPU only, cpu_eval profile."""

from __future__ import annotations

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from openrealityview.worldmodel import (  # noqa: E402
    StubEncoder,
    WorldModelSystem,
    build_bc_policy,
    build_optimizer,
    load_config,
    seed_everything,
    wm_train_step,
)
from openrealityview.worldmodel.checkpoint import load_policy, save_checkpoint, state_sha256  # noqa: E402

CONFIG = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "configs", "p6_worldmodel.yaml"))


def _checkpoint(tmp_path, mode="wm"):
    cfg = load_config(CONFIG, "cpu_eval")
    enc = StubEncoder(out_dim=32, seed=0, grid=(2, 4))
    seed_everything(0)
    g = torch.Generator().manual_seed(0)
    batch = {"feats": torch.randn(2, 3, 6, 4, 32, generator=g), "actions": torch.rand(2, 2, 2, generator=g) * 2 - 1,
             "nav": torch.randn(2, 3, 11, generator=g), "collision": torch.zeros(2, 3),
             "offroad": torch.zeros(2, 3), "progress": torch.zeros(2, 3),
             "occupancy": torch.zeros(2, 3, 2, 240, 160, dtype=torch.uint8)}
    meta = {"encoder": {"name": "stub", "kwargs": {"out_dim": 32, "seed": 0, "grid": [2, 4]}, "enc_dim": 32,
                        "grid": [2, 4], "cache_grid": [2, 4], "weights_sha256": state_sha256(enc)},
            "profile": "cpu_eval", "label": "CPU_SMOKE_PLUMBING_ONLY"}
    if mode == "wm":
        system = WorldModelSystem(cfg, encoder=enc)
        opt = build_optimizer(system, lr=1e-3)
        wm_train_step(system, batch, opt, grad_clip=1.0)
        obj = system
    else:
        obj = build_bc_policy(cfg, encoder=None)
    return save_checkpoint(tmp_path / f"{mode}.pt", obj, cfg, meta), cfg


def test_override_changes_only_the_cem_settings_and_keeps_the_weights(tmp_path):
    path, _ = _checkpoint(tmp_path)
    base = load_policy(path, device="cpu")
    over = load_policy(path, device="cpu", planner_overrides={"population": 16, "elites": 4, "iterations": 2})
    assert base.meta["planner_overrides"] == {}
    assert over.meta["planner_overrides"] == {"population": 16, "elites": 4, "iterations": 2}
    assert over._planner.cem.population == 16 and over._planner.cem.elites == 4 and over._planner.cem.iterations == 2
    assert base._planner.cem.population == 128  # checkpoint default (cpu_eval) untouched in the other load
    assert state_sha256(base.module) == state_sha256(over.module)
    assert over.cfg["world_model"] == base.cfg["world_model"] and over.cfg["encoder"] == base.cfg["encoder"]


def test_overridden_planner_still_returns_a_valid_action(tmp_path):
    path, _ = _checkpoint(tmp_path)
    pol = load_policy(path, device="cpu", planner_overrides={"population": 8, "elites": 2, "iterations": 1})
    img = np.random.default_rng(0).integers(0, 256, size=(6, 3, 144, 256), dtype=np.uint8)
    nav = np.zeros(11, np.float32)
    pol.reset()
    action, info = pol.act(img, nav)
    assert action.shape == (2,) and action.dtype == np.float32 and np.all(np.abs(action) <= 1.0)
    # top_k_actions = the planner's top_k (5) lowest-cost candidates of the last CEM round, capped by the population (8)
    assert info["top_k_actions"].shape[0] == min(pol.cfg["planner"]["top_k"], 8)


def test_architecture_and_training_keys_cannot_be_overridden_at_eval(tmp_path):
    path, _ = _checkpoint(tmp_path)
    for bad in ({"horizon_train": 3}, {"d": 999}, {"n_layers": 1}, {"target_mode": "none"}, {"lambda_sigreg": 0.0}):
        with pytest.raises(ValueError, match="not allowed at eval time"):
            load_policy(path, device="cpu", planner_overrides=bad)


def test_overrides_are_refused_for_bc_checkpoints(tmp_path):
    path, _ = _checkpoint(tmp_path, mode="bc")
    with pytest.raises(ValueError, match="world-model checkpoints only"):
        load_policy(path, device="cpu", planner_overrides={"population": 8})


def test_invalid_cem_override_fails_in_the_planner(tmp_path):
    path, _ = _checkpoint(tmp_path)
    with pytest.raises(ValueError, match="elites"):
        load_policy(path, device="cpu", planner_overrides={"population": 4, "elites": 8})
    # an empty override is a plain load
    assert load_policy(path, device="cpu", planner_overrides={}).meta["planner_overrides"] == {}


def test_no_override_argument_keeps_the_old_call_signature(tmp_path):
    path, _ = _checkpoint(tmp_path)
    pol = load_policy(path)  # the call used by the closed-loop harness before slice 2
    assert pol.mode == "wm" and pol.meta["planner_overrides"] == {}
