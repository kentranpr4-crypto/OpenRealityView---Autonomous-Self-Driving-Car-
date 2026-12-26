"""P6 window dataset, slice 2: the frame-0 rule (drop_first_frame) and the label-balance utilities. Synthetic dataset
written to tmp_path (tests/test_p6_cache_support.py); no MetaDrive, no tiny-data reads."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_p6_cache_support import random_feats, random_nav, write_cache, write_scene  # noqa: E402

from openrealityview.worldmodel.data import P6WindowDataset, suggested_pos_weight  # noqa: E402


def _dataset(root: Path, *, crash_frame0: bool = False):
    """train A: 6 frames (ids 0..5), vehicle crash on frame 3 and (optionally) frame 0; off-road on frame 1.
    train B: 4 frames (ids 0..3), crash on frame 2. val C: 5 frames, crash on frame 4."""
    data = root / "data"
    fa = list(range(6))
    ca = [0, 0, 0, 1, 0, 0]
    if crash_frame0:
        ca[0] = 1
    write_scene(data, "p6_train_a", "train", fa, executed=np.zeros((6, 2)), expert=np.zeros((6, 2)),
                crash_vehicle=ca, out_of_road=[0, 1, 0, 0, 0, 0])
    write_scene(data, "p6_train_b", "train", list(range(4)), executed=np.zeros((4, 2)), expert=np.zeros((4, 2)),
                crash_vehicle=[0, 0, 1, 0])
    write_scene(data, "p6_val_c", "val", list(range(5)), executed=np.zeros((5, 2)), expert=np.zeros((5, 2)),
                crash_vehicle=[0, 0, 0, 0, 1])
    cache = write_cache(root / "cache", {
        "p6_train_a": dict(split="train", frame_ids=fa, feats=random_feats(6, 32, 1), nav=random_nav(6, 1)),
        "p6_train_b": dict(split="train", frame_ids=list(range(4)), feats=random_feats(4, 32, 2), nav=random_nav(4, 2)),
        "p6_val_c": dict(split="val", frame_ids=list(range(5)), feats=random_feats(5, 32, 3), nav=random_nav(5, 3)),
    })
    return data, cache


def test_frame0_is_dropped_by_default_and_never_appears_in_a_window(tmp_path):
    data, cache = _dataset(tmp_path)
    ds = P6WindowDataset(cache, data, "train", history=2, horizon=2, purpose="train")
    assert ds.drop_first_frame is True
    assert ds.dropped_first_frames == {"p6_train_a": 0, "p6_train_b": 0}
    # scene A: 6 frames -> 5 usable (ids 1..5) -> 5-4+1 = 2 windows; scene B: 4 -> 3 usable -> 0 windows
    assert ds.windows_per_scene() == {"p6_train_a": 2, "p6_train_b": 0}
    for si, s in ds._index:  # every window starts at a row whose frame id is >= 1
        assert int(ds._scenes[si].frame_ids[s]) >= 1


def test_first_usable_row_has_no_outcome_label(tmp_path):
    data, cache = _dataset(tmp_path)
    ds = P6WindowDataset(cache, data, "train", history=2, horizon=2, purpose="train", cost_label_horizon_k=1)
    it = ds[0]
    assert int(it["start_row"]) == 0 and bool(it["outcome_valid"][0]) is False
    assert float(it["collision"][0]) == 0.0


def test_opt_out_keeps_frame0_and_its_labels(tmp_path):
    data, cache = _dataset(tmp_path)
    ds = P6WindowDataset(cache, data, "train", history=2, horizon=2, purpose="train", drop_first_frame=False)
    assert ds.dropped_first_frames == {}
    assert ds.windows_per_scene() == {"p6_train_a": 3, "p6_train_b": 1}
    assert int(ds._scenes[0].frame_ids[0]) == 0


def test_label_balance_counts_match_a_brute_force_count_over_windows(tmp_path):
    data, cache = _dataset(tmp_path)
    ds = P6WindowDataset(cache, data, "train", history=2, horizon=2, purpose="train", drop_first_frame=False,
                         cost_label_horizon_k=1)
    bal = ds.label_balance()
    # brute force (k = 1): window (si, s), labels of states j = history .. length-1 read outcome row s + j - 1
    pos_c = pos_o = total = 0
    for si, s in ds._index:
        sc = ds._scenes[si]
        for j in range(2, 4):
            r = s + j - 1
            pos_c += int(sc.crash[r])
            pos_o += int(sc.offroad[r])
            total += 1
    assert bal["windows"] == len(ds) and bal["label_positions"] == total
    assert bal["collision"]["pos"] == pos_c and bal["collision"]["neg"] == total - pos_c
    assert bal["offroad"]["pos"] == pos_o
    assert bal["split"] == "train" and bal["history"] == 2 and bal["drop_first_frame"] is False
    assert bal["cost_label_horizon_k"] == 1


def test_label_balance_k5_counts_every_state_within_five_steps_of_an_event(tmp_path):
    data, cache = _dataset(tmp_path)
    ds = P6WindowDataset(cache, data, "train", history=2, horizon=2, purpose="train", drop_first_frame=False)
    bal = ds.label_balance()
    pos_c = pos_o = total = 0
    for si, s in ds._index:
        sc = ds._scenes[si]
        n = len(sc.crash)
        for j in range(2, 4):
            q = s + j
            pos_c += int(any(sc.crash[o] for o in range(q - 1, q + 4) if 0 <= o < n))
            pos_o += int(any(sc.offroad[o] for o in range(q - 1, q + 4) if 0 <= o < n))
            total += 1
    assert bal["cost_label_horizon_k"] == 5
    assert bal["label_positions"] == total
    assert bal["collision"]["pos"] == pos_c and bal["offroad"]["pos"] == pos_o
    assert bal["collision"]["pos"] > 0  # the crash of train A (row 3) is within 4 steps of several states


def test_label_balance_excludes_a_dropped_frame0_crash(tmp_path):
    data, cache = _dataset(tmp_path, crash_frame0=True)
    kept = P6WindowDataset(cache, data, "train", history=2, horizon=2, purpose="train", drop_first_frame=False,
                           cost_label_horizon_k=1)
    dropped = P6WindowDataset(cache, data, "train", history=2, horizon=2, purpose="train", cost_label_horizon_k=1)
    assert kept.label_balance()["collision"]["pos"] == dropped.label_balance()["collision"]["pos"] + 1
    # with the horizon (k = 5) the dropped frame-0 crash can still not be counted: it is not a scene row any more
    kept5 = P6WindowDataset(cache, data, "train", history=2, horizon=2, purpose="train", drop_first_frame=False)
    dropped5 = P6WindowDataset(cache, data, "train", history=2, horizon=2, purpose="train")
    assert dropped5.label_balance()["collision"]["pos"] <= kept5.label_balance()["collision"]["pos"]


def test_val_split_balance_is_reported_separately(tmp_path):
    data, cache = _dataset(tmp_path)
    val = P6WindowDataset(cache, data, "val", history=2, horizon=2, purpose="train")
    bal = val.label_balance()
    assert bal["split"] == "val" and bal["windows"] == len(val)
    assert bal["collision"]["pos"] >= 0


def test_pos_weight_from_train_counts_is_finite_and_capped(tmp_path):
    data, cache = _dataset(tmp_path)
    bal = P6WindowDataset(cache, data, "train", history=2, horizon=2, purpose="train",
                          drop_first_frame=False).label_balance()
    pw = suggested_pos_weight(bal["collision"]["pos"], bal["collision"]["neg"], cap=50.0)
    assert 1.0 <= pw <= 50.0


def test_non_contiguous_frame_ids_refuse_the_frame0_rule(tmp_path):
    data = tmp_path / "data"
    write_scene(data, "p6_train_g", "train", [0, 2, 3, 4], executed=np.zeros((4, 2)), expert=np.zeros((4, 2)))
    cache = write_cache(tmp_path / "cache", {
        "p6_train_g": dict(split="train", frame_ids=[0, 2, 3, 4], feats=random_feats(4), nav=random_nav(4))})
    with pytest.raises(ValueError, match="not contiguous"):
        P6WindowDataset(cache, data, "train", history=2, horizon=2, purpose="train")
