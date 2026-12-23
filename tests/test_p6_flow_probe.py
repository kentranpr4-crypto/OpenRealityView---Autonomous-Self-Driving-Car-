import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("p6_flow_probe", Path(__file__).parents[1] / "scripts" / "p6_flow_probe.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_pool_flow_reads_motion_and_expansion():
    yy, xx = np.mgrid[0:144, 0:256].astype(np.float32)
    f = m.pool_flow(np.stack([np.full_like(xx, 3.0), np.full_like(xx, -4.0)], -1))
    assert f.shape == (8, 5)
    np.testing.assert_allclose(f, np.tile([3, -4, 5, 0, 0], (8, 1)), atol=1e-4)
    grow = m.pool_flow(np.stack([(xx - 128) * 0.02, (yy - 72) * 0.02], -1))  # everything grows by 2% per frame
    np.testing.assert_allclose(grow[:, 4], 4.0, atol=1e-3)
    assert grow[0, 0] < 0 < grow[3, 0]  # left cells move left: cells are row-major


def test_sampled_frames_stop_before_the_collision():
    crash = np.zeros(60, bool)
    crash[40:] = True
    t, w, gap = m.sample_frames(crash)
    assert t.max() == 39 and gap.min() == 1 and set(range(30, 40)) <= set(t.tolist())
    assert (w[gap <= 10] == 1).all() and (w[gap > 10] == 5).all() and (t[gap > 10] % 5 == 0).all()
    t, _, gap = m.sample_frames(np.zeros(60, bool))
    assert (gap > 10).all() and t.max() == 55


def test_weighted_ap_and_folds():
    y = np.array([1, 0, 1, 0])
    assert m.weighted_ap(np.array([4, 3, 2, 1.0]), y, np.ones(4)) == (1 + 2 / 3) / 2
    # a weight of 2 equals the row counted twice
    a = m.weighted_ap(np.array([4, 3, 2, 1.0]), y, np.array([1, 2, 1, 1.0]))
    assert abs(a - (1 + 2 / 4) / 2) < 1e-12
    assert set(m.fold_of([f"s{i}" for i in range(200)])) == set(range(5))
