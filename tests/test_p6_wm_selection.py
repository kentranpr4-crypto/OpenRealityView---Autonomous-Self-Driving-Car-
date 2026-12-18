"""P6 training selection logic (pure python): best-checkpoint / early-stop selector, H3 collapse gates, and the BCE
pos_weight rule used for the cost heads. No torch, no data."""

from __future__ import annotations

import math

import pytest

from openrealityview.worldmodel.data import suggested_pos_weight
from openrealityview.worldmodel.diagnostics import collapse_gates
from openrealityview.worldmodel.selection import ValSelector


def test_selector_tracks_the_best_value_and_step():
    s = ValSelector(patience=0)
    assert s.update(0, 2.0) is True
    assert s.update(100, 1.5) is True
    assert s.update(200, 1.6) is False
    assert s.update(300, 1.4) is True
    assert (s.best_value, s.best_step) == (1.4, 300)
    assert s.should_stop() is False  # patience 0 never stops


def test_selector_min_delta_requires_a_real_improvement():
    s = ValSelector(patience=0, min_delta=0.1)
    s.update(0, 1.0)
    assert s.update(1, 0.95) is False  # 0.05 < min_delta
    assert s.update(2, 0.85) is True


def test_early_stop_after_patience_evaluations_without_improvement():
    s = ValSelector(patience=2)
    s.update(0, 1.0)
    s.update(1, 1.1)
    assert not s.should_stop()
    s.update(2, 1.2)
    assert s.should_stop()
    s.update(3, 0.5)  # an improvement resets the counter
    assert not s.should_stop() and s.evals_since_best == 0


def test_non_finite_validation_is_never_selected():
    s = ValSelector(patience=3)
    s.update(0, 1.0)
    assert s.update(1, float("nan")) is False
    assert s.update(2, math.inf) is False
    assert s.best_step == 0 and s.evals_since_best == 2


def test_selector_state_survives_a_resume():
    s = ValSelector(patience=5, min_delta=0.01)
    s.update(0, 3.0)
    s.update(10, 2.0)
    s.update(20, 2.5)
    t = ValSelector()
    t.load_state_dict(s.state_dict())
    assert (t.best_value, t.best_step, t.evals_since_best, t.n_evals) == (2.0, 10, 1, 3)
    assert t.update(30, 1.0) is True


def test_selector_rejects_invalid_settings():
    with pytest.raises(ValueError):
        ValSelector(patience=-1)
    with pytest.raises(ValueError):
        ValSelector(min_delta=-0.1)


def test_collapse_gates_are_pending_inside_the_warm_up():
    g = collapse_gates({"z_mean_std": 0.01, "z_effective_rank": 1.0}, step=10, warmup_steps=100,
                       init_effective_rank=10.0)
    assert g["warmup_done"] is False and g["z_mean_std_pass"] is None and g["effective_rank_pass"] is None


def test_collapse_gates_pass_and_fail_after_the_warm_up():
    ok = collapse_gates({"z_mean_std": 0.8, "z_effective_rank": 4.0}, step=200, warmup_steps=100,
                        init_effective_rank=10.0)
    assert ok["z_mean_std_pass"] is True and ok["effective_rank_pass"] is True
    assert ok["effective_rank_frac_of_init"] == pytest.approx(0.4)
    collapsed = collapse_gates({"z_mean_std": 0.05, "z_effective_rank": 1.0}, step=200, warmup_steps=100,
                               init_effective_rank=10.0)
    assert collapsed["z_mean_std_pass"] is False and collapsed["effective_rank_pass"] is False


def test_collapse_erank_gate_is_pending_without_an_initial_rank():
    g = collapse_gates({"z_mean_std": 0.8, "z_effective_rank": 4.0}, step=500, warmup_steps=100,
                       init_effective_rank=None)
    assert g["z_mean_std_pass"] is True and g["effective_rank_pass"] is None


def test_suggested_pos_weight_is_neg_over_pos_capped_and_floored():
    assert suggested_pos_weight(pos=10, neg=90) == pytest.approx(9.0)
    assert suggested_pos_weight(pos=1, neg=10_000) == pytest.approx(50.0)  # capped
    assert suggested_pos_weight(pos=100, neg=10) == pytest.approx(1.0)  # never below 1
    assert suggested_pos_weight(pos=0, neg=100) == pytest.approx(1.0)  # nothing to up-weight
    assert suggested_pos_weight(pos=3, neg=0) == pytest.approx(1.0)
    assert suggested_pos_weight(pos=1, neg=10_000, cap=20.0) == pytest.approx(20.0)
    with pytest.raises(ValueError):
        suggested_pos_weight(pos=1, neg=1, cap=0.5)
