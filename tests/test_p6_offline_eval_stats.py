"""Offline evaluation math (slice 3): IoU, AUROC / AUPRC, the scene-cluster bootstrap, the per-cell train prior and the H4
verdict rule. Pure numpy on tiny arrays with known answers (no checkpoint, no data, no GPU)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


OFF = _mod("p6_offline_eval", "p6_offline_eval.py")
PROBE = _mod("p6_probe_eval", "p6_probe_eval.py")


# ----------------------------------------------------------------------------------------------- AUROC / AUPRC
def test_auroc_known_answer_from_the_sklearn_documentation():
    # sklearn: roc_auc_score([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == 0.75
    assert OFF.auroc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)


def test_auroc_separable_reversed_and_constant_scores():
    y = np.array([0, 0, 0, 1, 1])
    assert OFF.auroc(y, [0.1, 0.2, 0.3, 0.8, 0.9]) == 1.0
    assert OFF.auroc(y, [0.9, 0.8, 0.3, 0.2, 0.1]) == 0.0
    assert OFF.auroc(y, [0.5] * 5) == pytest.approx(0.5)  # all ties: chance


def test_auroc_matches_the_pairwise_definition_on_random_data():
    rng = np.random.default_rng(3)
    y = rng.random(60) < 0.3
    s = np.round(rng.random(60), 1)  # ties on purpose
    pos, neg = s[y], s[~y]
    pairs = [(1.0 if p > n else 0.5 if p == n else 0.0) for p in pos for n in neg]
    assert OFF.auroc(y, s) == pytest.approx(np.mean(pairs))


def test_auroc_and_auprc_are_nan_without_both_classes_or_positives():
    assert np.isnan(OFF.auroc([0, 0, 0], [0.1, 0.2, 0.3]))
    assert np.isnan(OFF.auroc([1, 1], [0.1, 0.2]))
    assert np.isnan(OFF.average_precision([0, 0], [0.1, 0.2]))


def test_average_precision_known_answer():
    # AP = (1 + 2/3) / 2 for the sklearn example ordering (0.8 pos, 0.4 neg, 0.35 pos, 0.1 neg)
    assert OFF.average_precision([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(5.0 / 6.0)
    assert OFF.average_precision([1, 0], [0.9, 0.1]) == pytest.approx(1.0)  # perfect ranking


# ----------------------------------------------------------------------------------------------- IoU
def test_iou_pooled_and_empty_union():
    assert OFF.iou(3, 4) == pytest.approx(0.75)
    assert np.isnan(OFF.iou(0, 0))


def test_probe_pooled_counts_match_a_loop():
    rng = np.random.default_rng(0)
    p = rng.random((4, 5, 6)) > 0.5
    t = rng.random((4, 5, 6)) > 0.4
    inter = sum(int(p[f, i, j] and t[f, i, j]) for f in range(4) for i in range(5) for j in range(6))
    union = sum(int(p[f, i, j] or t[f, i, j]) for f in range(4) for i in range(5) for j in range(6))
    assert PROBE.pooled_counts(p, t) == (inter, union)


# ----------------------------------------------------------------------------------------------- bootstrap
def test_cluster_bootstrap_point_and_known_draw_set_for_a_ratio():
    # scene A: intersection 1 of union 2; scene B: 0 of 2. Pooled IoU of any resample is 0, 1/4 or 1/2.
    per = [{"i": 1, "u": 2}, {"i": 0, "u": 2}]
    res = OFF.cluster_bootstrap(per, lambda it: OFF.iou(sum(x["i"] for x in it), sum(x["u"] for x in it)),
                                n_resamples=2000, seed=0)
    assert res["point"] == pytest.approx(0.25)
    assert 0.0 <= res["ci_lo"] <= 0.25 <= res["ci_hi"] <= 0.5
    assert res["n_scenes"] == 2 and res["n_finite_resamples"] == 2000


def test_cluster_bootstrap_reproduces_the_percentile_interval_from_its_own_draws():
    values = [1.0, 2.0, 3.0, 4.0, 10.0]
    per = [{"v": v} for v in values]

    def mean(items):
        return float(np.mean([it["v"] for it in items]))

    res = OFF.cluster_bootstrap(per, mean, n_resamples=500, seed=0, confidence=0.9)
    rng = np.random.default_rng(0)
    draws = np.array([np.mean([values[i] for i in rng.integers(0, len(values), size=len(values))]) for _ in range(500)])
    lo, hi = np.percentile(draws, [5.0, 95.0])
    assert res["ci_lo"] == pytest.approx(lo) and res["ci_hi"] == pytest.approx(hi)
    assert res["point"] == pytest.approx(np.mean(values))
    again = OFF.cluster_bootstrap(per, mean, n_resamples=500, seed=0, confidence=0.9)
    assert again["ci_lo"] == res["ci_lo"]  # deterministic for a fixed seed


def test_cluster_bootstrap_of_identical_scenes_is_degenerate():
    per = [{"v": 2.0}] * 4
    res = OFF.cluster_bootstrap(per, lambda it: float(np.mean([x["v"] for x in it])), n_resamples=100)
    assert res["ci_lo"] == res["ci_hi"] == res["point"] == 2.0


def test_reliability_flag_counts_positive_scenes():
    assert OFF.ci_reliability(4).startswith("CI_UNRELIABLE")
    assert OFF.ci_reliability(5) == "OK"


# ----------------------------------------------------------------------------------------------- prior (train only)
def test_best_threshold_is_chosen_on_train_counts_only():
    n = 10
    cnt = np.zeros((3, 2), np.int64)
    cnt[0, 0] = 10  # always dynamic in train
    cnt[2, 1] = 3  # sometimes dynamic
    best = PROBE.best_prior_threshold(cnt, n)
    # predicting the always-dynamic cell only: intersection 10, union 10 (its frames) + 3 (the sometimes cell) = 13
    assert best["train_iou"] == pytest.approx(10.0 / 13.0)
    assert best["thr"] >= 0.3  # threshold at/above the sometimes-cell frequency excludes it
    assert PROBE.prior_pred(cnt, n, best["thr"])[0, 0] and not PROBE.prior_pred(cnt, n, best["thr"])[2, 1]


def test_prior_train_iou_matches_an_explicit_enumeration():
    rng = np.random.default_rng(5)
    n = 8
    cnt = rng.integers(0, n + 1, size=(4, 3)).astype(np.int64)
    frames = np.zeros((n, 4, 3), bool)
    for i in range(4):
        for j in range(3):
            frames[: cnt[i, j], i, j] = True  # cell (i, j) is positive in cnt[i, j] of the n frames
    for thr in (0.0, 0.3, 0.5, 0.9):
        pred = PROBE.prior_pred(cnt, n, thr)
        inter = sum(int(pred[i, j] and frames[f, i, j]) for f in range(n) for i in range(4) for j in range(3))
        union = sum(int(pred[i, j] or frames[f, i, j]) for f in range(n) for i in range(4) for j in range(3))
        assert PROBE.prior_train_iou(cnt, n, thr) == pytest.approx(inter / union)


# ----------------------------------------------------------------------------------------------- H4 verdict rule
def _current(d_dyn, d_drv):
    def block(lo, hi):
        return {"diff_probe_minus_prior_best_train_threshold": {"point": (lo + hi) / 2, "ci_lo": lo, "ci_hi": hi}}

    return {"targets": {"dynamic": block(*d_dyn), "drivable": block(*d_drv)}}


def test_h4_is_supported_only_when_both_intervals_are_above_zero():
    assert PROBE.h4_verdict(_current((0.01, 0.2), (0.05, 0.3)))["verdict"] == "SUPPORTED"
    assert PROBE.h4_verdict(_current((0.01, 0.2), (-0.05, 0.3)))["verdict"] == "NOT_SUPPORTED"
    assert PROBE.h4_verdict(_current((0.0, 0.2), (0.05, 0.3)))["verdict"] == "NOT_SUPPORTED"  # 0 is not above 0
    assert PROBE.h4_verdict(_current((float("nan"), float("nan")), (0.05, 0.3)))["verdict"] == "NOT_ESTIMABLE"


def test_scripts_refuse_the_held_out_split_at_the_argument_parser():
    with pytest.raises(SystemExit):
        OFF.build_parser().parse_args(["--checkpoint", "a", "--cache", "b", "--data", "c", "--split", "test_heldout",
                                       "--out", "d"])
    with pytest.raises(SystemExit):
        PROBE.build_parser().parse_args(["--checkpoint", "a", "--cache", "b", "--data", "c", "--split", "test_heldout",
                                         "--out", "d"])
