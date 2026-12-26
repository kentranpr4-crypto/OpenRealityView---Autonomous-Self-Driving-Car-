"""Rules of scripts/p6_brake_probe.py (step 1b of docs/P6_FLOW_PLAN.md). No dataset, no GPU."""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts")]
import p6_brake_probe as p  # noqa: E402


def test_the_rule_is_the_one_of_the_plan():
    good = {"B-A": [0.03, 0.001, 0.06], "B-C": [0.02, 0.001, 0.04], "H-A": [0.05, 0.01, 0.09], "H-K": [0.01, 0.001, 0.02]}
    assert p.verdict(good) == {"flow": "PASS", "history": "PASS"}
    for k, v, name in (("B-A", [0.029, 0.01, 0.05], "flow"), ("B-A", [0.05, 0.0, 0.1], "flow"), ("B-C", [0.05, -0.01, 0.1], "flow"),
                       ("H-A", [0.029, 0.01, 0.05], "history"), ("H-K", [0.05, 0.0, 0.1], "history")):
        out = p.verdict(dict(good, **{k: v}))
        assert out.pop(name) == "FAIL" and set(out.values()) == {"PASS"}


def test_auroc_and_own_rows():
    assert p.auroc([1, 0, 1, 0], [4, 3, 2, 1]) == 0.75 and p.auroc([1, 0], [1, 1]) == 0.5
    assert p.own_rows(30)[0] == (29, 1) and p.own_rows(30)[-1] == (5, 25)
    assert all(i >= p.HISTORY - 1 for i, _ in p.own_rows(8)) and [b for _, b in p.own_rows(8)] == [1, 3]


def test_score_compares_arms_on_the_same_maps():
    rng = np.random.default_rng(1)
    y, seeds = rng.random(600) < 0.2, np.repeat(np.arange(100), 6)
    noise = rng.normal(size=600)
    out = p.score(y, {"A": noise, "B": noise + 2 * y, "C": noise}, seeds, boot=200)
    assert out["difference"]["B-A"][1] > 0 and out["difference"]["B-C"][0] == out["difference"]["B-A"][0]
    assert out["incidents"] == y.sum() and out["maps"] == 100


def test_the_fit_keeps_maps_apart_and_scores_only_braking(tmp_path, monkeypatch):
    rng, n = np.random.default_rng(0), 400
    monkeypatch.setattr(p, "STEPS", 4), monkeypatch.setattr(p, "BATCH", 64)
    np.save(tmp_path / "tokens.npy", rng.normal(size=(n, p.HISTORY, 48, 384)).astype(np.float16))
    kind = np.where(np.arange(n) % 2, "own", "pre5")
    np.savez(tmp_path / "rest.npz", flow=rng.normal(size=(n, 6, 8, 5)).astype(np.float32), nav=rng.normal(size=(n, p.HISTORY, 11)).astype(np.float32),
             state=np.arange(n), act=np.zeros((n, 3)), y=rng.random(n) < 0.3, seed=np.arange(n) // 4, kind=kind)
    folds = p.flow1.fold_of(np.arange(n) // 4)
    for arm in p.ARMS:
        _, _, _, te, s = p._fit((tmp_path, arm, 1, 0, 1))
        assert np.isfinite(s).all() and len(s) == len(te)
        assert (folds[te] == 1).all() and (kind[te] == "pre5").all()
