"""P6 world model: training step behaviour. Gradient flow per target mode, frozen-encoder contract, probe detach,
EMA update after a real optimiser step, overfit-one-batch (world model and BC), and the SIGReg anti-collapse effect.

All runs are CPU, tiny dims (cpu_smoke profile), StubEncoder features from structured random images, no downloads.
"""

from __future__ import annotations

import functools
import os

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from openrealityview.worldmodel import (  # noqa: E402
    ScratchCNNEncoder,
    StubEncoder,
    build_bc_policy,
    build_optimizer,
    load_config,
    probe_loss,
    seed_everything,
    wm_train_step,
    bc_train_step,
)
from openrealityview.worldmodel.losses import downsample_bev_targets  # noqa: E402
from openrealityview.worldmodel.trainer import WorldModelSystem  # noqa: E402

CONFIG = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "configs", "p6_worldmodel.yaml"))


def smoke_cfg(**overrides):
    cfg = load_config(CONFIG, "cpu_smoke")
    for section, values in overrides.items():
        cfg[section].update(values)
    return cfg


def blocky_images(b, t, hw=(72, 128), seed=0):
    g = torch.Generator().manual_seed(seed)
    small = torch.rand((b * t * 6 * 3, 1, 6, 8), generator=g)
    up = F.interpolate(small, size=hw, mode="nearest").reshape(b, t, 6, 3, *hw)
    return (up * 255).to(torch.uint8)


def make_batch(b=2, t=5, seed=1, images=False, enc_dim=32):
    """Window batch. With images=False the features are StubEncoder tokens (cached-feature path)."""
    g = torch.Generator().manual_seed(seed)
    imgs = blocky_images(b, t, seed=seed)
    occ = torch.randint(0, 3, (b, t, 2, 240, 160), generator=g).to(torch.uint8)
    occ[:, :, 1] = (occ[:, :, 1] > 1).to(torch.uint8)
    batch = {
        "actions": torch.rand(b, t - 1, 2, generator=g) * 2 - 1,
        "nav": torch.randn(b, t, 11, generator=g),
        "collision": (torch.rand(b, t, generator=g) < 0.3).float(),
        "offroad": (torch.rand(b, t, generator=g) < 0.2).float(),
        "progress": torch.rand(b, t, generator=g),
        "occupancy": occ,
    }
    if images:
        batch["images"] = imgs
    else:
        enc = StubEncoder(out_dim=enc_dim, seed=0)
        flat = enc.encode(imgs.reshape(b * t, 6, 3, *imgs.shape[-2:]))
        batch["feats"] = flat.reshape(b, t, *flat.shape[1:])
    return batch


# ------------------------------------------------------------------ gradient flow

@pytest.mark.parametrize("mode", ["sigreg", "ema", "none", "frozen"])
def test_gradient_flow_reaches_projector_predictor_and_heads(mode):
    seed_everything(0)
    cfg = smoke_cfg(world_model={"target_mode": mode})
    system = WorldModelSystem(cfg)
    batch = make_batch()
    out = system.compute(batch)
    out["total"].backward()

    def has_grad(module):
        return any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in module.parameters())

    assert has_grad(system.wm.predictor)
    assert has_grad(system.heads)
    assert has_grad(system.probe)
    if mode == "frozen":
        assert system.wm.projector.linear.weight.grad is None  # fixed projection gets no gradient
    else:
        assert has_grad(system.wm.projector)
    if system.wm.target_projector is not None:
        assert all(p.grad is None for p in system.wm.target_projector.parameters())


def test_frozen_encoder_is_bit_identical_after_optimizer_steps_and_stays_eval():
    seed_everything(0)
    cfg = smoke_cfg(world_model={"target_mode": "sigreg"}, encoder={"enc_dim": 32})
    enc = StubEncoder(out_dim=32, seed=0)
    system = WorldModelSystem(cfg, encoder=enc)
    snapshot = {k: v.clone() for k, v in enc.state_dict().items()}
    # deliberately hand the optimiser ALL parameters, including the frozen encoder's
    opt = torch.optim.SGD(list(system.parameters()), lr=0.5)
    batch = make_batch(images=True)
    for _ in range(5):
        system.train()
        assert enc.training is False
        opt.zero_grad(set_to_none=True)
        out = system.compute(batch)
        out["total"].backward()
        opt.step()
    assert enc.training is False
    for k, v in enc.state_dict().items():
        assert torch.equal(snapshot[k], v), f"frozen encoder tensor {k} changed"
    assert all(p.grad is None for p in enc.parameters())
    assert all(not p.requires_grad for p in enc.parameters())


def test_frozen_target_mode_projector_is_bit_identical_after_steps():
    seed_everything(0)
    cfg = smoke_cfg(world_model={"target_mode": "frozen"})
    system = WorldModelSystem(cfg)
    before = system.wm.projector.linear.weight.detach().clone()
    opt = build_optimizer(system, lr=1e-2)
    batch = make_batch()
    for _ in range(5):
        wm_train_step(system, batch, opt)
    assert torch.equal(before, system.wm.projector.linear.weight)


def test_probe_loss_does_not_reach_the_latent_path():
    seed_everything(0)
    cfg = smoke_cfg(world_model={"target_mode": "sigreg"})
    system = WorldModelSystem(cfg)
    batch = make_batch()
    h = system.h
    tokens = batch["feats"]
    out = system.wm(tokens, batch["actions"], batch["nav"])
    z_roll = out["z_roll"]
    b, k = z_roll.shape[0], z_roll.shape[1]
    occ = batch["occupancy"][:, h:].reshape(b * k, 2, 240, 160)
    cls, drv = downsample_bev_targets(occ, factor=system.factor)
    occ_logits, drv_logit = system.probe(z_roll.reshape(b * k, *z_roll.shape[-2:]))
    loss = probe_loss(occ_logits, drv_logit, cls, drv)["total"]
    loss.backward()
    assert all(p.grad is None for p in system.wm.parameters()), "probe gradient reached the world model"
    assert any(p.grad is not None for p in system.probe.parameters())


def test_probe_gradient_reaches_latent_only_when_detach_is_disabled():
    seed_everything(0)
    cfg = smoke_cfg(world_model={"target_mode": "sigreg"}, probe={"detach_input": False})
    system = WorldModelSystem(cfg)
    batch = make_batch()
    out = system.wm(batch["feats"], batch["actions"], batch["nav"])
    z_roll = out["z_roll"]
    b, k = z_roll.shape[0], z_roll.shape[1]
    occ = batch["occupancy"][:, system.h:].reshape(b * k, 2, 240, 160)
    cls, drv = downsample_bev_targets(occ, factor=system.factor)
    occ_logits, drv_logit = system.probe(z_roll.reshape(b * k, *z_roll.shape[-2:]))
    probe_loss(occ_logits, drv_logit, cls, drv)["total"].backward()
    assert any(p.grad is not None for p in system.wm.predictor.parameters())


# ------------------------------------------------------------------ EMA

def test_ema_target_equals_m_target_plus_one_minus_m_online_after_a_real_step():
    seed_everything(0)
    cfg = smoke_cfg(world_model={"target_mode": "ema", "ema_momentum": 0.9})
    system = WorldModelSystem(cfg)
    opt = build_optimizer(system, lr=1e-2)
    batch = make_batch()
    target_before = [p.detach().clone() for p in system.wm.target_projector.parameters()]
    wm_train_step(system, batch, opt)
    online_after = [p.detach().clone() for p in system.wm.projector.parameters()]
    for tb, on, tn in zip(target_before, online_after, system.wm.target_projector.parameters()):
        assert torch.allclose(tn, 0.9 * tb + 0.1 * on, atol=1e-6)
    assert all(not p.requires_grad for p in system.wm.target_projector.parameters())


def test_ema_scratch_encoder_target_is_ema_of_online_encoder():
    seed_everything(0)
    cfg = smoke_cfg(world_model={"target_mode": "ema", "ema_momentum": 0.5}, encoder={"enc_dim": 32})
    enc = ScratchCNNEncoder(out_dim=32, seed=0)
    system = WorldModelSystem(cfg, encoder=enc)
    assert system.target_encoder is not None
    opt = build_optimizer(system, lr=1e-2)
    batch = make_batch(b=1, images=True)
    t_before = [p.detach().clone() for p in system.target_encoder.parameters()]
    wm_train_step(system, batch, opt)
    for tb, on, tn in zip(t_before, enc.parameters(), system.target_encoder.parameters()):
        assert torch.allclose(tn, 0.5 * tb + 0.5 * on.detach(), atol=1e-6)


def test_no_target_copy_outside_ema_mode():
    system = WorldModelSystem(smoke_cfg(world_model={"target_mode": "sigreg"}))
    assert system.wm.target_projector is None
    system.update_target()  # no-op, must not raise


# ------------------------------------------------------------------ overfit one batch

@functools.lru_cache(maxsize=None)  # several tests share one run
def _overfit(mode, steps, lr, batch_size, lam=None):
    seed_everything(0)
    over = {"target_mode": mode}
    if lam is not None:
        over["lambda_sigreg"] = lam
    # nav_mode "future": make_batch gives every frame its own random nav, and these thresholds were measured with the
    # predictor reading it (a per-frame key to memorise). tests/test_p6_v2.py covers nav_mode "current".
    cfg = smoke_cfg(world_model=over, train={"nav_mode": "future"})
    system = WorldModelSystem(cfg)
    opt = build_optimizer(system, lr=lr)
    batch = make_batch(b=batch_size)
    first = last = None
    for _ in range(steps):
        last = wm_train_step(system, batch, opt, grad_clip=1.0)
        if first is None:
            first = last
    return first, last


def test_overfit_one_batch_frozen_pred_and_total_drop_by_80_percent():
    first, last = _overfit("frozen", steps=200, lr=1e-2, batch_size=2)
    assert last["pred"] <= 0.2 * first["pred"], (first["pred"], last["pred"])
    assert last["total"] <= 0.2 * first["total"], (first["total"], last["total"])


@pytest.mark.slow
def test_overfit_one_batch_ema_pred_and_total_drop_by_80_percent():
    # lr 1e-2 reaches ~75% pred drop in 200 steps for EMA (measured); 300 steps at lr 3e-3 reaches ~90%.
    first, last = _overfit("ema", steps=300, lr=3e-3, batch_size=2)
    assert last["pred"] <= 0.2 * first["pred"], (first["pred"], last["pred"])
    assert last["total"] <= 0.2 * first["total"], (first["total"], last["total"])


def test_overfit_one_batch_sigreg_total_drops_and_latent_does_not_collapse():
    """Total loss falls by >= 80% and the latent keeps its spread (per-dim std stays well above the collapsed value)."""
    first, last = _overfit("sigreg", steps=200, lr=1e-2, batch_size=2)
    assert last["total"] <= 0.2 * first["total"], (first["total"], last["total"])
    assert last["z_mean_std"] > 0.5


def test_overfit_one_batch_sigreg_default_lambda_pred_drops_by_80_percent():
    """Default lambda_sigreg (0.01, ENGINEERING_DECISION a1; see configs/p6_worldmodel.yaml): seed-0 pred drop >= 80%
    (measured 88.5%), latent spread in [0.5, 1.5] (measured 0.96), and effective rank >= 0.2 * d (measured 8.1 of 32;
    a floor chosen by the author, the init value is 18.9). The collapse gates use z_mean_std / effective rank.

    300 steps, not 200: rounding differs between CPUs. With the same seed, 12 settings of instruction set and threads gave
    drops of 82-88% after 200 steps and 90-97% after 300; one CI machine ended at 79% after 200. The thresholds are unchanged."""
    cfg = smoke_cfg()
    assert cfg["world_model"]["lambda_sigreg"] == pytest.approx(0.01)
    first, last = _overfit("sigreg", steps=300, lr=1e-2, batch_size=2)
    assert last["pred"] <= 0.2 * first["pred"], (first["pred"], last["pred"])
    assert 0.5 <= last["z_mean_std"] <= 1.5, last["z_mean_std"]
    d = cfg["world_model"]["d"]
    assert last["z_effective_rank"] >= 0.2 * d, (last["z_effective_rank"], d)


@pytest.mark.slow
def test_overfit_one_batch_sigreg_default_lambda_is_not_a_single_seed_fluke():
    """Mean pred drop over model-init seeds 0,1,2 (measured 88.5/81.0/82.6% at lambda 0.01). Threshold 78% on the mean."""
    drops, spreads = [], []
    for seed in (0, 1, 2):
        seed_everything(seed)
        cfg = smoke_cfg(world_model={"target_mode": "sigreg", "seed": seed}, train={"nav_mode": "future"})
        system = WorldModelSystem(cfg)
        opt = build_optimizer(system, lr=1e-2)
        batch = make_batch(b=2)
        first = last = None
        for _ in range(200):
            last = wm_train_step(system, batch, opt, grad_clip=1.0)
            first = first or last
        drops.append(1.0 - last["pred"] / first["pred"])
        spreads.append(last["z_mean_std"])
    assert sum(drops) / len(drops) >= 0.78, drops
    assert all(0.5 <= s <= 1.5 for s in spreads), spreads


@pytest.mark.slow
def test_sigreg_resists_collapse_relative_to_no_regulariser():
    """Same batch and seed: with SIGReg the latent spread ends clearly above the unregularised (none) control."""
    _, sig_last = _overfit("sigreg", steps=200, lr=1e-2, batch_size=2)
    _, none_last = _overfit("none", steps=200, lr=1e-2, batch_size=2)
    assert sig_last["z_mean_std"] > 2.0 * none_last["z_mean_std"], (sig_last["z_mean_std"], none_last["z_mean_std"])


def test_bc_overfit_one_batch_loss_drops_by_90_percent():
    seed_everything(0)
    cfg = smoke_cfg()
    policy = build_bc_policy(cfg)
    opt = build_optimizer(policy, lr=1e-3)
    g = torch.Generator().manual_seed(3)
    b = 4
    batch = {
        "feats": torch.randn(b, 5, 6, 8, cfg["encoder"]["enc_dim"], generator=g),
        "nav": torch.randn(b, 5, 11, generator=g),
        "actions": torch.rand(b, 4, 2, generator=g) * 2 - 1,
    }
    first = bc_train_step(policy, opt, batch, n_hist=2, chunk=1)["bc"]
    last = first
    for _ in range(200):
        last = bc_train_step(policy, opt, batch, n_hist=2, chunk=1)["bc"]
    assert last <= 0.1 * first, (first, last)


def test_train_step_returns_finite_loss_dict_with_stats():
    seed_everything(0)
    system = WorldModelSystem(smoke_cfg())
    opt = build_optimizer(system, lr=1e-3)
    stats = wm_train_step(system, make_batch(), opt, grad_clip=1.0)
    for key in ("total", "pred", "sigreg", "cost", "probe", "z_mean_std", "z_effective_rank"):
        assert key in stats and isinstance(stats[key], float)
        assert abs(stats[key]) < 1e12
