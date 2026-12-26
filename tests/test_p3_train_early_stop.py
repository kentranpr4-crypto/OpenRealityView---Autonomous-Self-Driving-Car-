"""Early stopping rules (pre-registered change, Lead decision): min_epochs, min_delta and the val-loss tie-breaker.

CPU only; the selection logic is exercised through P3Trainer._select with the checkpoint writer stubbed out.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytest.importorskip("torch")

from openrealityview.training.p3_trainer import ConfigError, P3Trainer, parse_settings  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SMOKE_CFG = REPO / "configs" / "p3_cpu_smoke.yaml"
PILOT_CFG = REPO / "configs" / "p3_pilot.yaml"


def _trainer(tmp_path, monkeypatch, early=None, patience_schedule=None):
    cfg = yaml.safe_load(SMOKE_CFG.read_text(encoding="utf-8"))
    if early is not None:
        cfg["early_stopping"] = early
    if patience_schedule is not None:
        cfg["schedule"]["early_stopping_patience"] = patience_schedule
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    s = parse_settings(cfg, mode="cpu_smoke", device="cpu", threads=4, max_steps=3)
    tr = P3Trainer(cfg=cfg, cfg_path=path, settings=s, out_dir=tmp_path / "o", argv=["t"], evaluate=False)
    saved = []
    monkeypatch.setattr(tr, "_save_best", lambda epoch: saved.append(epoch))
    return tr, saved


def _run(tr, values, losses=None):
    """Feed epochs to _select; return the epoch index at which it asked to stop (or None)."""
    losses = losses if losses is not None else [1.0] * len(values)
    for e, (v, l) in enumerate(zip(values, losses)):
        if tr._select(e, {"primary_drv_iou_frame_mean": v, "val_loss": l}):
            return e
    return None


def test_zero_iou_start_does_not_stop_before_min_epochs(tmp_path, monkeypatch):
    tr, _ = _trainer(tmp_path, monkeypatch, early={"patience": 3, "min_epochs": 4})
    stop = _run(tr, [0.0] * 12, losses=[1.0] * 12)       # IoU stays 0 and the loss never improves
    assert stop is not None, "must still stop eventually"
    assert stop >= 4 + 3 - 1, f"stopped at epoch index {stop}: patience must not count before min_epochs"
    assert stop == 6, "epoch 0 is the first improvement; epochs 1..3 are not counted; 4,5,6 are the three bad epochs"


def test_min_epochs_zero_keeps_the_original_patience_behaviour(tmp_path, monkeypatch):
    tr, saved = _trainer(tmp_path, monkeypatch, early={"patience": 3})
    stop = _run(tr, [0.2, 0.5, 0.5, 0.4, 0.6, 0.1, 0.1, 0.1], losses=[1.0] * 8)
    assert stop == 7 and saved == [0, 1, 4] and tr.best_epoch == 4


def test_tie_breaker_lower_val_loss_is_an_improvement_at_equal_iou(tmp_path, monkeypatch):
    tr, saved = _trainer(tmp_path, monkeypatch, early={"patience": 3, "min_epochs": 0})
    _run(tr, [0.3, 0.3, 0.3], losses=[2.0, 1.5, 1.8])     # epoch 1 ties on IoU with a lower loss -> improvement
    assert saved == [0, 1]
    assert tr.best_epoch == 1 and tr.best_val_loss == pytest.approx(1.5)


def test_tie_with_higher_or_equal_val_loss_is_not_an_improvement(tmp_path, monkeypatch):
    tr, saved = _trainer(tmp_path, monkeypatch, early={"patience": 3, "min_epochs": 0})
    _run(tr, [0.3, 0.3, 0.3], losses=[1.0, 1.0, 1.2])
    assert saved == [0] and tr.best_epoch == 0 and tr.bad_epochs == 2


def test_tie_breaker_needs_a_finite_loss(tmp_path, monkeypatch):
    tr, saved = _trainer(tmp_path, monkeypatch, early={"patience": 3, "min_epochs": 0})
    _run(tr, [0.3, 0.3], losses=[1.0, None])
    assert saved == [0]


def test_min_delta_requires_a_real_gain(tmp_path, monkeypatch):
    tr, saved = _trainer(tmp_path, monkeypatch, early={"patience": 3, "min_epochs": 0, "min_delta": 0.05})
    _run(tr, [0.20, 0.23, 0.26], losses=[1.0, 0.9, 0.8])  # +0.03 and +0.03 are below min_delta; 0.26 vs 0.20 is +0.06
    assert saved == [0, 2]
    assert tr.best_epoch == 2


def test_min_delta_does_not_block_a_tie_breaker_win(tmp_path, monkeypatch):
    tr, saved = _trainer(tmp_path, monkeypatch, early={"patience": 3, "min_epochs": 0, "min_delta": 0.05})
    _run(tr, [0.20, 0.20], losses=[1.0, 0.5])
    assert saved == [0, 1]


@pytest.mark.requires_p3_data
def test_best_val_loss_survives_a_checkpoint_round_trip_in_the_payload(tmp_path, monkeypatch):
    tr, _ = _trainer(tmp_path, monkeypatch, early={"patience": 3, "min_epochs": 0})
    tr._prepare()
    tr._build_objects()
    _run(tr, [0.3], losses=[1.25])
    assert tr._payload(1, 0)["best_val_loss"] == pytest.approx(1.25)


def test_pilot_config_declares_the_pre_registered_rule():
    cfg = yaml.safe_load(PILOT_CFG.read_text(encoding="utf-8"))
    es = cfg["early_stopping"]
    assert es == {"patience": 3, "min_epochs": 4, "min_delta": 0.0, "tie_breaker": "val_loss"}
    s = parse_settings(cfg, mode="gpu_pilot", device="cuda", threads=4)
    assert (s.patience, s.min_epochs, s.min_delta) == (3, 4, 0.0)


def test_unsupported_tie_breaker_and_negative_values_are_refused(tmp_path):
    cfg = yaml.safe_load(PILOT_CFG.read_text(encoding="utf-8"))
    cfg["early_stopping"]["tie_breaker"] = "none"
    with pytest.raises(ConfigError):
        parse_settings(cfg, mode="gpu_pilot", device="cuda", threads=4)
    cfg = yaml.safe_load(PILOT_CFG.read_text(encoding="utf-8"))
    cfg["early_stopping"]["min_epochs"] = -1
    with pytest.raises(ConfigError):
        parse_settings(cfg, mode="gpu_pilot", device="cuda", threads=4)
