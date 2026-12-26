"""Gradient sanity (C5) on CPU: finite-difference check of one head parameter, the step-1 gradient report with its
EXPECTED zero rows (semantic and uncertainty rows of the 1x1 head), and a short loss-decrease check on one fixed
sample. Label: CPU_SMOKE_PLUMBING_ONLY. The registered 60-step criterion is NOT in pytest (see p3_criterion).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from openrealityview.models.lss_bev import LSSBEV  # noqa: E402
from openrealityview.training.data import BevSceneSource, collate  # noqa: E402
from openrealityview.training.p3_losses import LossWeights, compute_losses  # noqa: E402
from openrealityview.training.p3_trainer import P3Trainer, model_call, parse_settings  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SMOKE_CFG = REPO / "configs" / "p3_cpu_smoke.yaml"
SCENE = REPO / "runs" / "p3g0" / "scenes" / "train" / "scenes" / "p3_train_4101"


@pytest.fixture(scope="module")
def cfg():
    return yaml.safe_load(SMOKE_CFG.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def batch(cfg):
    src = BevSceneSource(SCENE, cfg)
    inputs, targets, masks = collate([src.sample(3)])
    return {k: torch.as_tensor(v) for k, v in inputs.items()}, targets, masks


def _loss(model, x, targets, masks):
    out = model_call(model, x)
    return compute_losses(out, targets, masks, None, LossWeights(), device="cpu").total


@pytest.mark.requires_p3_data
def test_finite_difference_matches_autograd_on_a_head_bias(cfg, batch):
    x, targets, masks = batch
    torch.manual_seed(0)
    model = LSSBEV.from_config(cfg).eval()          # eval: BatchNorm uses running stats, so the loss is a fixed function
    param = model.heads.bias
    loss = _loss(model, x, targets, masks)
    loss.backward()
    analytic = float(param.grad[0])
    eps = 1e-2
    with torch.no_grad():
        param[0] += eps
    up = float(_loss(model, x, targets, masks).detach())
    with torch.no_grad():
        param[0] -= 2 * eps
    dn = float(_loss(model, x, targets, masks).detach())
    with torch.no_grad():
        param[0] += eps
    numeric = (up - dn) / (2 * eps)
    assert analytic != 0.0
    assert numeric == pytest.approx(analytic, rel=5e-2, abs=2e-4), (numeric, analytic)


@pytest.mark.requires_p3_data
def test_step1_gradient_report_passes_with_expected_zero_rows(tmp_path, cfg):
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    s = parse_settings(cfg, mode="cpu_smoke", device="cpu", threads=4, max_steps=3)
    tr = P3Trainer(cfg=cfg, cfg_path=cfg_path, settings=s, out_dir=tmp_path / "run", argv=["t"], evaluate=False)
    tr.run()
    rep = json.loads((tmp_path / "run" / "grad_report_step1.json").read_text(encoding="utf-8"))
    assert rep["verdict"] == "PASS", rep["unexpected_no_or_zero_gradient"]
    assert rep["unexpected_no_or_zero_gradient"] == []
    K = cfg["model"]["heads"]["semantic_occupancy_classes"]
    for hname in ("heads.weight", "heads.bias"):
        hr = rep["head_rows"][hname]
        assert hr["expected_zero_rows"] == list(range(2, 2 + K))   # uncertainty weight > 0 in the smoke config
        assert hr["zero_rows"] == list(range(2, 2 + K))
        assert hr["row_norms"][0] > 0 and hr["row_norms"][1] > 0 and hr["row_norms"][2 + K] > 0
    for name, info in rep["per_parameter"].items():
        assert info.get("grad") == "finite", (name, info)


@pytest.mark.requires_p3_data
def test_loss_decreases_on_one_fixed_sample(cfg, batch):
    x, targets, masks = batch
    torch.manual_seed(0)
    model = LSSBEV.from_config(cfg).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    losses = []
    for _ in range(8):
        loss = _loss(model, x, targets, masks)
        losses.append(float(loss.detach()))
        opt.zero_grad()
        loss.backward()
        opt.step()
    final = float(_loss(model, x, targets, masks).detach())
    assert np.isfinite(losses).all() and np.isfinite(final)
    assert final < losses[0], (losses[0], final)


@pytest.mark.requires_p3_data
def test_batchnorm_switches_between_batch_stats_in_train_and_frozen_stats_in_eval(cfg, batch):
    """C2: train mode updates the BatchNorm running statistics; eval mode (used by the validation pass) never does."""
    x, _, _ = batch
    torch.manual_seed(0)
    model = LSSBEV.from_config(cfg)
    bn_buffers = lambda: {k: v.clone() for k, v in model.state_dict().items() if "running_" in k}  # noqa: E731
    before = bn_buffers()
    model.train()
    with torch.no_grad():
        model_call(model, x)
    after_train = bn_buffers()
    assert any(not torch.equal(before[k], after_train[k]) for k in before), "train mode must update running stats"
    model.eval()
    with torch.no_grad():
        model_call(model, x)
    after_eval = bn_buffers()
    assert all(torch.equal(after_train[k], after_eval[k]) for k in after_train), "eval mode must not update BN stats"


@pytest.mark.requires_p3_data
def test_warmup_then_cosine_schedule_is_what_the_config_says(tmp_path, cfg):
    """C2: lr = base * (step+1)/warmup during warm-up, then cosine from base to min_lr_ratio * base at the last step."""
    import math

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    s = parse_settings(cfg, mode="cpu_smoke", device="cpu", threads=4, max_steps=12)
    tr = P3Trainer(cfg=cfg, cfg_path=cfg_path, settings=s, out_dir=tmp_path / "o", argv=["t"], evaluate=False)
    tr._prepare()
    tr._build_objects()
    base, warm, total, floor = s.lr, s.warmup_steps, tr.total_steps, s.min_lr_ratio
    lrs = [tr.optimizer.param_groups[0]["lr"]]
    for _ in range(total - 1):
        tr.optimizer.step()          # no gradients: no parameter change; keeps the documented call order
        tr.scheduler.step()
        lrs.append(tr.optimizer.param_groups[0]["lr"])
    assert lrs[0] == pytest.approx(base / warm)
    assert lrs[warm - 1] == pytest.approx(base)
    assert all(lrs[i] < lrs[i - 1] for i in range(warm + 1, total)), "cosine decays after warm-up"
    p = (total - 1 - warm) / (total - warm)
    assert lrs[-1] == pytest.approx(base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p))))


def test_early_stopping_stops_after_patience_non_improving_epochs(tmp_path, cfg, monkeypatch):
    """C7: strictly-greater improvement; first epoch wins ties; stop when bad epochs reach the patience."""
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    s = parse_settings(cfg, mode="cpu_smoke", device="cpu", threads=4, max_steps=3)
    tr = P3Trainer(cfg=cfg, cfg_path=cfg_path, settings=s, out_dir=tmp_path / "o", argv=["t"], evaluate=False)
    saved = []
    monkeypatch.setattr(tr, "_save_best", lambda epoch: saved.append(epoch))
    values = [0.2, 0.5, 0.5, 0.4, 0.6, 0.1, 0.1, 0.1]
    stops = [tr._select(e, {"primary_drv_iou_frame_mean": v}) for e, v in enumerate(values)]
    assert saved == [0, 1, 4], "best checkpoint only on strict improvement (epoch 2 ties, not saved)"
    assert stops.index(True) == 7, stops
    assert tr.best_epoch == 4 and tr.best_value == pytest.approx(0.6)


@pytest.mark.requires_p3_data
def test_cuda_safe_model_variants_are_numerically_equal_on_cpu(cfg, batch):
    """The CUDA path builds the model with warp_impl='gather' and head_upsample='fixed_conv' (deterministic on CUDA).
    They must equal the defaults, which is checked here on CPU (no CUDA is used)."""
    x, _, _ = batch
    torch.manual_seed(0)
    base = LSSBEV.from_config(cfg).eval()
    alt = LSSBEV.from_config(cfg).eval()
    alt.load_state_dict(base.state_dict())
    alt.warp_impl = "gather"
    alt.head_upsample = "fixed_conv"
    with torch.no_grad():
        o1 = model_call(base, x)
        o2 = model_call(alt, x)
    for k in ("drivable", "dynamic", "semantic", "uncertainty"):
        assert torch.allclose(o1[k], o2[k], atol=1e-5), (k, float((o1[k] - o2[k]).abs().max()))
