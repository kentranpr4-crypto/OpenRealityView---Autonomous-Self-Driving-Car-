"""P6 world model: SIGReg discrimination and anti-collapse gradient, EMA update math, BEV target downsampling, losses."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from openrealityview.worldmodel.losses import (  # noqa: E402
    SIGReg,
    bc_loss,
    cost_losses,
    downsample_bev_targets,
    prediction_loss,
    probe_loss,
)
from openrealityview.worldmodel.model import ema_update  # noqa: E402


def _sigreg_value(z: torch.Tensor, seed: int = 0) -> float:
    torch.manual_seed(seed)
    return float(SIGReg(256)(z))


def test_sigreg_small_for_isotropic_gaussian_and_large_for_degenerate_batches():
    n, d = 2048, 16
    g = torch.Generator().manual_seed(0)
    gauss = torch.randn(n, d, generator=g)
    base = [_sigreg_value(gauss, seed=s) for s in range(3)]
    ref = sum(base) / len(base)
    assert ref < 2.0  # ~1 for a correct N(0, I) sample (the Epps-Pulley statistic is O(1) under the null)

    degenerate = {
        "constant": torch.ones(n, d),
        "mean_shifted": gauss + 0.5,
        "scaled_2x": 2.0 * gauss,
        "rank_1": torch.randn(n, 1, generator=g) @ torch.randn(1, d, generator=g),
        "uniform": torch.rand(n, d, generator=g),
    }
    for name, z in degenerate.items():
        val = _sigreg_value(z)
        assert val > 20.0 * ref, f"{name}: {val} not >> {ref}"


def test_sigreg_gradient_repairs_a_collapsed_batch():
    """Starting from a collapsed latent (per-dim std 0.01), gradient descent on SIGReg alone spreads it to ~N(0, I)."""
    torch.manual_seed(0)
    sig = SIGReg(256)
    z = (0.01 * torch.randn(256, 8)).requires_grad_(True)
    opt = torch.optim.SGD([z], lr=0.5)
    start_std = float(z.detach().std(dim=0).mean())
    for _ in range(100):
        opt.zero_grad()
        loss = sig(z)
        loss.backward()
        opt.step()
    end_std = float(z.detach().std(dim=0).mean())
    assert start_std < 0.02
    assert end_std > 0.7


def test_sigreg_value_and_gradient_scale_do_not_depend_on_the_batch_size():
    """ENGINEERING_DECISION a1 (P6-B2): the statistic uses at most max_samples rows and scales by the rows used, so the
    null value (~1) and the gradient norm stay put when B*T*S grows (the reference x N factor grew linearly with N)."""
    vals, grad_norms = {}, {}
    for n in (1024, 4096):
        g = torch.Generator().manual_seed(0)
        z = torch.randn(n, 16, generator=g).requires_grad_(True)
        v = SIGReg(64, max_samples=512)(z, generator=torch.Generator().manual_seed(1))
        v.backward()
        vals[n] = float(v.detach())
        grad_norms[n] = float(z.grad.norm())
    assert 0.2 < vals[1024] < 5.0 and 0.2 < vals[4096] < 5.0  # O(1) under the null for both batch sizes
    assert vals[4096] / vals[1024] == pytest.approx(1.0, rel=0.6)
    assert 0.5 < grad_norms[4096] / grad_norms[1024] < 2.0  # per-call gradient does not grow with N


def test_sigreg_subsample_is_reproducible_and_bounded():
    z = torch.randn(3000, 8, generator=torch.Generator().manual_seed(0))
    sig = SIGReg(32, max_samples=256)
    with torch.no_grad():
        a = float(sig(z, generator=torch.Generator().manual_seed(9)))
        b = float(sig(z, generator=torch.Generator().manual_seed(9)))
    assert a == b
    with pytest.raises(ValueError):
        SIGReg(32, max_samples=1)


def test_sigreg_is_deterministic_with_a_generator_and_rejects_one_sample():
    z = torch.randn(64, 8)
    sig = SIGReg(32)
    v1 = float(sig(z, generator=torch.Generator().manual_seed(5)))
    v2 = float(sig(z, generator=torch.Generator().manual_seed(5)))
    assert v1 == v2
    with pytest.raises(ValueError):
        sig(torch.randn(1, 8))


def test_ema_update_math():
    torch.manual_seed(0)
    online = nn.Linear(4, 3)
    target = nn.Linear(4, 3)
    target.load_state_dict(online.state_dict())
    with torch.no_grad():
        for p in online.parameters():
            p.add_(torch.randn_like(p))  # the online network moved
    m = 0.9
    before = [p.detach().clone() for p in target.parameters()]
    online_now = [p.detach().clone() for p in online.parameters()]
    ema_update(target, online, m)
    for pt_before, po, pt in zip(before, online_now, target.parameters()):
        assert torch.allclose(pt, m * pt_before + (1 - m) * po, atol=1e-7)


def test_ema_update_momentum_one_is_identity_and_zero_copies_online():
    online = nn.Linear(3, 3)
    t1 = nn.Linear(3, 3)
    t0 = nn.Linear(3, 3)
    snapshot = [p.detach().clone() for p in t1.parameters()]
    ema_update(t1, online, 1.0)
    assert all(torch.equal(a, b) for a, b in zip(snapshot, t1.parameters()))
    ema_update(t0, online, 0.0)
    assert all(torch.equal(a, b) for a, b in zip(online.parameters(), t0.parameters()))
    with pytest.raises(ValueError):
        ema_update(t0, online, 1.5)


def test_downsample_bev_targets_priority_and_drivable_majority():
    occ = torch.zeros(2, 240, 160, dtype=torch.uint8)
    # block (row 0, col 0): free + static + dynamic -> dynamic
    occ[0, 0:4, 0:4] = 1
    occ[0, 1, 1] = 2
    # block (row 0, col 1): free + static only -> static
    occ[0, 0:4, 4:8] = 1
    # block (row 1, col 0): drivable in 9 of 16 cells -> drivable; 7 of 16 -> not
    occ[1, 4:7, 0:3] = 1  # 9 of 16 cells drivable (mean 0.5625 > 0.5)
    occ[1, 4, 4:8] = 1  # 7 of 16 cells drivable (mean 0.4375 <= 0.5)
    occ[1, 5, 4:7] = 1
    cls, drv = downsample_bev_targets(occ)
    assert cls.shape == (60, 40) and drv.shape == (60, 40)
    assert int(cls[0, 0]) == 2
    assert int(cls[0, 1]) == 1
    assert int(cls[0, 2]) == 0
    assert float(drv[1, 0]) == 1.0
    assert float(drv[1, 1]) == 0.0


def test_downsample_bev_targets_batch_dims_and_validation():
    occ = torch.zeros(3, 4, 2, 240, 160, dtype=torch.uint8)
    cls, drv = downsample_bev_targets(occ)
    assert cls.shape == (3, 4, 60, 40) and drv.shape == (3, 4, 60, 40)
    with pytest.raises(ValueError):
        downsample_bev_targets(torch.zeros(2, 241, 160, dtype=torch.uint8))
    bad = torch.zeros(2, 240, 160, dtype=torch.uint8)
    bad[0, 0, 0] = 3
    with pytest.raises(ValueError):
        downsample_bev_targets(bad)


def test_probe_and_cost_losses_are_finite_and_scalar():
    torch.manual_seed(0)
    n = 12
    occ_logits = torch.randn(n, 3, 60, 40, requires_grad=True)
    drv_logit = torch.randn(n, 1, 60, 40, requires_grad=True)
    cls = torch.randint(0, 3, (n, 60, 40))
    drv = torch.randint(0, 2, (n, 60, 40)).float()
    pl = probe_loss(occ_logits, drv_logit, cls, drv, drv_pos_weight=2.0)
    assert pl["total"].ndim == 0 and torch.isfinite(pl["total"])
    logits = {"collision_logit": torch.randn(n, requires_grad=True), "offroad_logit": torch.randn(n),
              "progress": torch.randn(n)}
    cl = cost_losses(logits, torch.randint(0, 2, (n,)).float(), torch.randint(0, 2, (n,)).float(), torch.randn(n))
    assert cl["total"].ndim == 0 and torch.isfinite(cl["total"])


def test_prediction_and_bc_losses_check_shapes():
    a = torch.zeros(2, 3)
    assert float(prediction_loss(a, a + 1.0)) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        prediction_loss(a, torch.zeros(3, 2))
    with pytest.raises(ValueError):
        bc_loss(torch.zeros(2, 1, 2), torch.zeros(2, 2, 2))
