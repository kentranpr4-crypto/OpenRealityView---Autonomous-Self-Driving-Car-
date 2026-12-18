"""Bootstrap, paired-difference and aggregation tests for the closed-loop harness (pure numpy, fast)."""

from __future__ import annotations

import numpy as np
import pytest

from openrealityview.closed_loop.metrics import (
    bootstrap_ci,
    paired_bootstrap_diff,
    paired_comparison,
    percentiles,
    summarize_policy,
    valid_episodes,
)


def _ep(seed, *, success=0.0, collision=0.0, offroad=0.0, rc=0.0, termination="max_steps", latency=None, dsteer=0.1):
    return {
        "seed": seed, "termination": termination, "success": bool(success), "collision": bool(collision),
        "offroad": bool(offroad), "route_completion": rc, "distance_m": 10.0, "mean_abs_dsteer": dsteer,
        "latency_ms": latency if latency is not None else [1.0, 2.0],
    }


def test_all_ones_interval_is_exactly_one():
    res = bootstrap_ci([1, 1, 1, 1, 1], n_resamples=500, seed=3)
    assert res["estimate"] == 1.0
    assert res["ci_lo"] == 1.0 and res["ci_hi"] == 1.0
    assert res["n"] == 5 and res["seed"] == 3


def test_all_zeros_interval_is_exactly_zero():
    res = bootstrap_ci(np.zeros(7), n_resamples=200, seed=0)
    assert (res["estimate"], res["ci_lo"], res["ci_hi"]) == (0.0, 0.0, 0.0)


def test_bootstrap_is_deterministic_given_seed():
    vals = [0, 1, 1, 0, 1, 0, 0, 1, 1, 1]
    a = bootstrap_ci(vals, n_resamples=2000, seed=11)
    b = bootstrap_ci(vals, n_resamples=2000, seed=11)
    assert a == b
    c = bootstrap_ci(vals, n_resamples=2000, seed=12)
    assert (c["ci_lo"], c["ci_hi"]) != (a["ci_lo"], a["ci_hi"]) or c["estimate"] == a["estimate"]


def test_known_answer_half_rate_interval_contains_mean_and_stays_in_unit_range():
    vals = [0.0, 1.0] * 10  # mean 0.5, n = 20
    res = bootstrap_ci(vals, n_resamples=2000, seed=0)
    assert res["estimate"] == pytest.approx(0.5)
    assert 0.0 <= res["ci_lo"] < 0.5 < res["ci_hi"] <= 1.0
    assert res["n_resamples"] == 2000 and res["confidence"] == 0.95


def test_empty_and_single_inputs():
    empty = bootstrap_ci([], n_resamples=10, seed=0)
    assert empty["estimate"] is None and empty["ci_lo"] is None and empty["n"] == 0
    one = bootstrap_ci([0.25], n_resamples=10, seed=0)
    assert one["estimate"] == 0.25 and one["ci_lo"] == one["ci_hi"] == 0.25
    assert "degenerate" in one


def test_bootstrap_rejects_bad_arguments():
    with pytest.raises(ValueError):
        bootstrap_ci([1.0, 2.0], confidence=1.0)
    with pytest.raises(ValueError):
        bootstrap_ci([1.0, 2.0], n_resamples=0)
    with pytest.raises(ValueError):
        bootstrap_ci([1.0, float("nan")])


def test_paired_difference_of_identical_arrays_is_exactly_zero_interval():
    x = [0.0, 1.0, 0.5, 0.25, 1.0]
    res = paired_bootstrap_diff(x, list(x), n_resamples=1000, seed=7)
    assert res["estimate"] == 0.0
    assert res["ci_lo"] == 0.0 and res["ci_hi"] == 0.0
    assert res["n_pairs"] == 5


def test_paired_difference_sign_and_value():
    res = paired_bootstrap_diff([0, 0, 0], [1, 1, 1], n_resamples=100, seed=0)  # b - a = 1 everywhere
    assert res["estimate"] == 1.0 and res["ci_lo"] == 1.0 and res["ci_hi"] == 1.0
    assert res["definition"] == "b - a per paired seed"


def test_paired_arrays_must_match_in_length():
    with pytest.raises(ValueError):
        paired_bootstrap_diff([0, 1], [0, 1, 1])


def test_percentiles_and_empty():
    assert percentiles([1, 2, 3, 4, 5]) == {"p50": 3.0, "p95": pytest.approx(4.8)}
    assert percentiles([]) == {"p50": None, "p95": None}


def test_error_and_wall_timeout_episodes_are_excluded_from_metrics():
    eps = [
        _ep(1, success=1, termination="arrive_dest", rc=1.0),
        _ep(2, success=0, termination="error", rc=0.0),
        _ep(3, success=0, termination="wall_timeout", rc=0.2),
        _ep(4, collision=1, termination="crash_vehicle", rc=0.4),
    ]
    assert [e["seed"] for e in valid_episodes(eps)] == [1, 4]
    summ = summarize_policy(eps, n_resamples=300, seed=0)
    assert summ["n_episodes"] == 4 and summ["n_valid"] == 2
    assert summ["n_error"] == 1 and summ["n_wall_timeout"] == 1
    assert summ["metrics"]["success"]["rate"] == 0.5
    assert summ["metrics"]["collision"]["rate"] == 0.5
    assert summ["metrics"]["route_completion"]["mean"] == pytest.approx(0.7)
    assert summ["termination_counts"]["error"] == 1


def test_summary_mean_abs_dsteer_skips_undefined_values():
    eps = [_ep(1, dsteer=None, termination="max_steps"), _ep(2, dsteer=0.3, termination="max_steps")]
    summ = summarize_policy(eps, n_resamples=50, seed=0)
    assert summ["metrics"]["mean_abs_dsteer"]["n"] == 1
    assert summ["metrics"]["mean_abs_dsteer"]["mean"] == pytest.approx(0.3)


def test_policy_latency_is_pooled_over_valid_steps():
    eps = [_ep(1, latency=[10.0, 20.0]), _ep(2, latency=[30.0], termination="error")]
    summ = summarize_policy(eps, n_resamples=10, seed=0)
    assert summ["policy_latency_ms"]["n_steps"] == 2
    assert summ["policy_latency_ms"]["p50"] == pytest.approx(15.0)


def test_paired_comparison_joins_on_shared_valid_seeds_only():
    a = {s: _ep(s, success=s % 2, termination="arrive_dest") for s in (1, 2, 3, 4)}
    b = {s: _ep(s, success=1, termination="arrive_dest") for s in (2, 3, 4, 5)}
    b[4]["termination"] = "error"  # excluded from the pairing
    comp = paired_comparison(a, b, name_a="bc", name_b="wm", n_resamples=200, seed=0)
    assert comp["n_pairs"] == 2  # seeds 2 and 3
    assert comp["seeds_only_in_a"] == [1, 4] and comp["seeds_only_in_b"] == [5]
    assert comp["definition"] == "wm - bc (paired by map seed)"
    # seed 2: a=0 (2%2=0), b=1 -> diff 1 ; seed 3: a=1, b=1 -> diff 0
    assert comp["metrics"]["success"]["diff"] == pytest.approx(0.5)
    assert comp["metrics"]["success"]["n_pairs"] == 2


def test_paired_comparison_of_identical_policies_is_zero():
    a = {s: _ep(s, success=s % 2, rc=0.1 * s) for s in range(5)}
    comp = paired_comparison(a, dict(a), name_a="x", name_b="y", n_resamples=100, seed=0)
    for metric, row in comp["metrics"].items():
        assert row["diff"] == 0.0, metric
        assert row["ci_lo"] == 0.0 and row["ci_hi"] == 0.0, metric
