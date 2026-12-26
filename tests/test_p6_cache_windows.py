"""P6 window dataset: time alignment (hand-made targets), scene boundaries, split refusal, manifest binding, load-time
pooling. The synthetic dataset is written to tmp_path (tests/test_p6_cache_support.py); no MetaDrive, no tiny-data reads.
Alignment tests pass drop_first_frame=False explicitly (the slice-2 default drops frame 0; see tests/test_p6_cache_frame0.py).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_p6_cache_support import (  # noqa: E402
    frame_id_of_occupancy,
    occupancy_grid,
    random_feats,
    random_nav,
    write_cache,
    write_scene,
)

from openrealityview.worldmodel.data import (  # noqa: E402
    DEFAULT_COST_LABEL_HORIZON_K,
    HeldoutSplitError,
    P6WindowDataset,
    build_window,
    contiguous_window_starts,
    horizon_event_labels,
    window_label_counts,
)
from openrealityview.worldmodel.tokens import pool_tokens  # noqa: E402


# ----------------------------------------------------------------------------- pure alignment (hand-made arrays)

def _hand_made_scene(n=6):
    rows = np.arange(n, dtype=np.float32)
    executed = np.stack([0.1 * rows, 0.1 * rows], axis=1)  # executed[r] = (0.1 r, 0.1 r)
    expert = -executed  # expert[r] = -executed[r]: distinguishable from executed
    crash = np.zeros(n, bool)
    crash[2] = True  # vehicle crash flagged on row 2  -> outcome of the step 2 -> 3
    if n > 4:
        crash[4] = True  # object crash flagged on row 4 -> outcome of the step 4 -> 5 (crash = vehicle | object)
    offroad = np.zeros(n, bool)
    offroad[1] = True  # off-road outcome of the step 1 -> 2
    progress = 10.0 + rows
    feats = np.arange(n * 6 * 8 * 4, dtype=np.float32).reshape(n, 6, 8, 4)
    nav = np.tile(rows[:, None], (1, 11)).astype(np.float32)
    return dict(executed=executed, expert=expert, crash=crash, offroad=offroad, progress=progress, feats=feats,
                nav=nav)


def _occ(r):
    return occupancy_grid(int(r))  # valid targets that identify row r (frame id r)


def test_build_window_aligns_actions_and_outcome_labels_to_predicted_states():
    s = _hand_made_scene()
    out = build_window(start=2, length=4, feats=s["feats"], nav=s["nav"], executed=s["executed"], expert=s["expert"],
                       crash=s["crash"], offroad=s["offroad"], progress=s["progress"], occupancy_row=_occ,
                       cost_label_horizon_k=1)
    # window rows 2,3,4,5 ; j = 0..3 ; k = 1 is the slice-2 alignment (horizon k is tested below)
    np.testing.assert_allclose(out["feats"], s["feats"][2:6])
    np.testing.assert_allclose(out["nav"], s["nav"][2:6])
    # actions[j] = executed[row 2+j], j = 0..2 (state j -> j+1)
    np.testing.assert_allclose(out["actions"], [[0.2, 0.2], [0.3, 0.3], [0.4, 0.4]], atol=1e-6)
    # BC labels: expert action of the state's own row
    np.testing.assert_allclose(out["expert_actions"], [[-0.2, -0.2], [-0.3, -0.3], [-0.4, -0.4]], atol=1e-6)
    # predicted state j (row 2+j) is labelled with the outcome of the step that produced it (row 2+j-1):
    # prev rows = 1,2,3,4 -> crash[2] (vehicle) marks state j=1 (row 3); crash[4] (object) marks state j=3 (row 5)
    np.testing.assert_array_equal(out["collision"], [0.0, 1.0, 0.0, 1.0])
    np.testing.assert_array_equal(out["offroad"], [1.0, 0.0, 0.0, 0.0])  # off-road on row 1 -> state row 2
    np.testing.assert_allclose(out["progress"], [11.0, 12.0, 13.0, 14.0])  # progress of rows 1..4
    assert out["outcome_valid"].tolist() == [True, True, True, True]
    assert [frame_id_of_occupancy(o) for o in out["occupancy"]] == [2, 3, 4, 5]


def test_outcome_labels_are_invalid_only_for_the_first_row_of_a_scene():
    s = _hand_made_scene()
    out = build_window(start=0, length=3, feats=s["feats"], nav=s["nav"], executed=s["executed"], expert=s["expert"],
                       crash=s["crash"], offroad=s["offroad"], progress=s["progress"], occupancy_row=_occ,
                       cost_label_horizon_k=1)
    assert out["outcome_valid"].tolist() == [False, True, True]
    assert out["collision"][0] == 0.0 and out["progress"][0] == 0.0 and out["offroad"][0] == 0.0
    assert out["collision"][2] == 0.0 and out["collision"][1] == 0.0  # rows 0 and 1 carry no crash
    np.testing.assert_array_equal(out["offroad"], [0.0, 0.0, 1.0])  # off-road on row 1 marks state row 2 (j=2)


def test_contiguous_window_starts_never_span_a_frame_gap():
    assert contiguous_window_starts([0, 1, 2, 4, 5, 6, 7], 3) == [0, 3, 4]
    assert contiguous_window_starts([0, 1], 3) == []


def test_build_window_rejects_out_of_range_start():
    s = _hand_made_scene(4)
    with pytest.raises(IndexError):
        build_window(start=2, length=3, feats=s["feats"], nav=s["nav"], executed=s["executed"], expert=s["expert"],
                     crash=s["crash"], offroad=s["offroad"], progress=s["progress"], occupancy_row=_occ,
                     cost_label_horizon_k=1)


# ----------------------------------------------------------------------------- dataset class on a tmp dataset

def _synthetic_dataset(root: Path, *, enc_dim=32, dataset_manifest_sha=None, extra_scene=None):
    """Dataset in root/data, cache in root/cache. train A (6 frames, vehicle crash at row 3, off-road at row 0),
    train B (4 frames), val C (5), heldout D (5)."""
    data = root / "data"
    fa = list(range(0, 6))
    ex_a = np.stack([0.01 * np.arange(6), 0.02 * np.arange(6)], 1)
    write_scene(data, "p6_train_a", "train", fa, executed=ex_a, expert=-ex_a,
                crash_vehicle=[0, 0, 0, 1, 0, 0], out_of_road=[1, 0, 0, 0, 0, 0],
                progress=[0.5 * r for r in range(6)])
    fb = list(range(0, 4))
    ex_b = np.zeros((4, 2))
    write_scene(data, "p6_train_b", "train", fb, executed=ex_b, expert=ex_b)
    write_scene(data, "p6_val_c", "val", list(range(5)), executed=np.zeros((5, 2)), expert=np.zeros((5, 2)))
    write_scene(data, "p6_test_heldout_d", "test_heldout", list(range(5)), executed=np.zeros((5, 2)),
                expert=np.zeros((5, 2)))
    scenes = {
        "p6_train_a": dict(split="train", frame_ids=fa, feats=random_feats(6, enc_dim, 1), nav=random_nav(6, 1)),
        "p6_train_b": dict(split="train", frame_ids=fb, feats=random_feats(4, enc_dim, 2), nav=random_nav(4, 2)),
        "p6_val_c": dict(split="val", frame_ids=list(range(5)), feats=random_feats(5, enc_dim, 3),
                         nav=random_nav(5, 3)),
        "p6_test_heldout_d": dict(split="test_heldout", frame_ids=list(range(5)), feats=random_feats(5, enc_dim, 4),
                                  nav=random_nav(5, 4)),
    }
    if extra_scene is not None:
        scenes.update(extra_scene)
    cache = write_cache(root / "cache", scenes, enc_dim=enc_dim, dataset_manifest_sha256=dataset_manifest_sha)
    return data, cache


def test_dataset_windows_stay_inside_scenes_and_align_labels(tmp_path):
    data, cache = _synthetic_dataset(tmp_path)
    ds = P6WindowDataset(cache, data, "train", history=2, horizon=2, purpose="train", drop_first_frame=False)
    assert ds.windows_per_scene() == {"p6_train_a": 3, "p6_train_b": 1}  # 6-4+1 and 4-4+1
    assert len(ds) == 4
    seen = set()
    for i in range(len(ds)):
        it = ds[i]
        sid = ds.scene_ids[int(it["scene_index"])]
        s = int(it["start_row"])
        seen.add((sid, s))
        assert tuple(it["feats"].shape) == (4, 6, 8, 32) and it["feats"].dtype == torch.float32
        assert tuple(it["occupancy"].shape) == (4, 2, 240, 160) and it["occupancy"].dtype == torch.uint8
        assert tuple(it["actions"].shape) == (3, 2) and tuple(it["expert_actions"].shape) == (3, 2)
        assert bool(it["outcome_valid"][1:].all())
        # occupancy identifies the frame (row r has frame id r for the scene)
        assert [frame_id_of_occupancy(it["occupancy"][j]) for j in range(4)] == [s, s + 1, s + 2, s + 3]
        assert int(it["occupancy"].max()) == 2  # valid targets: the dynamic block (class 2) is present
    assert seen == {("p6_train_a", 0), ("p6_train_a", 1), ("p6_train_a", 2), ("p6_train_b", 0)}


def test_dataset_vehicle_crash_lands_on_the_next_predicted_state(tmp_path):
    data, cache = _synthetic_dataset(tmp_path)
    ds = P6WindowDataset(cache, data, "train", history=2, horizon=2, purpose="train", drop_first_frame=False,
                         cost_label_horizon_k=1)
    idx = [i for i in range(len(ds)) if int(ds[i]["start_row"]) == 1 and ds.scene_ids[int(ds[i]["scene_index"])] ==
           "p6_train_a"][0]
    it = ds[idx]  # rows 1,2,3,4 ; vehicle crash on row 3 -> predicted state at row 4 (j = 3); k = 1 (slice-2 labels)
    assert it["collision"].tolist() == [0.0, 0.0, 0.0, 1.0]
    assert it["offroad"].tolist() == [1.0, 0.0, 0.0, 0.0]  # off-road on row 0 marks state row 1 (j=0)
    np.testing.assert_allclose(it["actions"].numpy(), [[0.01, 0.02], [0.02, 0.04], [0.03, 0.06]], atol=1e-6)
    np.testing.assert_allclose(it["expert_actions"].numpy(), -it["actions"].numpy(), atol=1e-6)
    np.testing.assert_allclose(it["progress"].numpy(), [0.0, 0.5, 1.0, 1.5], atol=1e-6)  # progress of rows 0..3


def test_dataset_feats_match_cache_after_load_time_pooling(tmp_path):
    data, cache = _synthetic_dataset(tmp_path)
    cached = np.load(cache / "p6_train_a.npz")["feats"].astype(np.float32)  # (6, 6, 8, D)
    ds = P6WindowDataset(cache, data, "train", history=2, horizon=2, k_grid=(2, 2), purpose="train",
                         drop_first_frame=False)
    it = ds[0]  # scene a, start 0
    expect = pool_tokens(torch.as_tensor(cached[0:4]), (2, 4), (2, 2)).numpy()
    assert tuple(it["feats"].shape) == (4, 6, 4, 32)
    np.testing.assert_allclose(it["feats"].numpy(), expect, atol=2e-3)  # float16 storage of pooled features


def test_heldout_split_is_refused_for_training_and_allowed_for_eval(tmp_path):
    data, cache = _synthetic_dataset(tmp_path)
    with pytest.raises(HeldoutSplitError):
        P6WindowDataset(cache, data, "test_heldout", history=2, horizon=2, purpose="train")
    ev = P6WindowDataset(cache, data, "test_heldout", history=2, horizon=2, purpose="eval", drop_first_frame=False)
    assert len(ev) == 2
    with pytest.raises(ValueError):
        P6WindowDataset(cache, data, "train", history=2, horizon=2, purpose="deploy")


def test_split_mismatch_between_cache_and_scene_metadata_is_an_error(tmp_path):
    # scene written with split "val" in metadata, but the cache claims "train"
    write_scene(tmp_path / "data", "p6_train_x", "val", [0, 1, 2, 3], executed=np.zeros((4, 2)),
                expert=np.zeros((4, 2)))
    cache = write_cache(tmp_path / "cache", {"p6_train_x": dict(split="train", frame_ids=[0, 1, 2, 3],
                                                                 feats=random_feats(4), nav=random_nav(4))})
    with pytest.raises(ValueError, match="metadata split"):
        P6WindowDataset(cache, tmp_path / "data", "train", history=2, horizon=2)


def test_cache_bound_to_a_different_dataset_manifest_is_refused(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.json").write_text('{"files": {}}', encoding="utf-8")
    _, cache = _synthetic_dataset(tmp_path, dataset_manifest_sha="0" * 64)
    with pytest.raises(ValueError, match="manifest sha256 changed"):
        P6WindowDataset(cache, data, "train", history=2, horizon=2)


def test_expected_encoder_width_is_enforced(tmp_path):
    data, cache = _synthetic_dataset(tmp_path, enc_dim=32)
    with pytest.raises(ValueError, match="enc_dim"):
        P6WindowDataset(cache, data, "train", history=2, horizon=2, expected_enc_dim=64)


def test_too_short_split_fails_loudly(tmp_path):
    data, cache = _synthetic_dataset(tmp_path)
    with pytest.raises(ValueError, match="no windows"):
        P6WindowDataset(cache, data, "val", history=4, horizon=3, purpose="train")  # val has 5 frames < 7


# ----------------------------------------------------------------------------- horizon labels (slice 3)

def _brute_label(flag, q, k):
    """Explicit definition: some outcome row o with q-1 <= o <= q+k-2 (and 0 <= o < N) has the event flag."""
    n = len(flag)
    return float(any(bool(flag[o]) for o in range(q - 1, q + k - 1) if 0 <= o < n))


def test_default_horizon_is_five_control_steps():
    assert DEFAULT_COST_LABEL_HORIZON_K == 5


def test_horizon_k1_is_exactly_the_step_into_the_state():
    rng = np.random.default_rng(0)
    for n in (1, 2, 7, 30):
        flag = rng.random(n) < 0.3
        rows = np.arange(n)
        got = horizon_event_labels(flag, rows, 1)
        want = np.array([bool(flag[q - 1]) if q >= 1 else False for q in rows])
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("k", [1, 2, 3, 5, 9])
def test_horizon_labels_match_the_explicit_definition(k):
    rng = np.random.default_rng(10 + k)
    n = 23
    flag = rng.random(n) < 0.15
    rows = np.arange(n)
    got = horizon_event_labels(flag, rows, k).astype(float)
    want = np.array([_brute_label(flag, int(q), k) for q in rows])
    np.testing.assert_array_equal(got, want)


def test_horizon_rejects_k_below_one():
    with pytest.raises(ValueError):
        horizon_event_labels(np.zeros(3, bool), np.arange(3), 0)


def test_horizon_read_reaches_outcome_rows_beyond_the_window():
    # crash flagged on row 5 (the last row of a 6-row scene; its step leaves the scene). A window of rows 0..2 cannot
    # see row 5 as a window row, but the horizon label of state row 2 (j = 2) reads outcome rows 1..5 with k = 5.
    s = _hand_made_scene()
    kw = dict(start=0, length=3, feats=s["feats"], nav=s["nav"], executed=s["executed"], expert=s["expert"],
              offroad=np.zeros(6, bool), progress=s["progress"], occupancy_row=_occ)
    crash = np.zeros(6, bool)
    crash[5] = True
    out1 = build_window(crash=crash, cost_label_horizon_k=1, **kw)
    out5 = build_window(crash=crash, cost_label_horizon_k=5, **kw)
    np.testing.assert_array_equal(out1["collision"], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(out5["collision"], [0.0, 0.0, 1.0])


def test_terminal_flag_on_last_row_has_zero_k1_positives_and_k5_labels_the_run_up(tmp_path):
    # the collector's convention: the terminal flag is on the last row of the episode (6 rows, crash on row 5)
    crash = np.zeros(6, bool)
    crash[5] = True
    starts = np.arange(0, 6 - 5 + 1)  # length-5 windows (history 2 + horizon 3)
    scene = [(starts, crash, np.zeros(6, bool))]
    c1 = window_label_counts(scene, history=2, length=5, k=1)
    c5 = window_label_counts(scene, history=2, length=5, k=5)
    assert c1["collision"]["pos"] == 0  # the terminal step is never read by a window with k = 1
    assert c5["collision"]["pos"] > 0
    # the states that can see the terminal step: rows 5-4+1 .. 5 are labelled; only window states j >= 2 count
    rows_positive = sorted({int(s + j) for s in starts for j in range(2, 5)
                            if horizon_event_labels(crash, np.array([s + j]), 5)[0]})
    assert rows_positive == [2, 3, 4, 5]


def test_dataset_labels_match_the_horizon_definition_by_brute_force(tmp_path):
    data, cache = _synthetic_dataset(tmp_path)
    for k in (1, 5):
        ds = P6WindowDataset(cache, data, "train", history=2, horizon=2, purpose="train", drop_first_frame=False,
                             cost_label_horizon_k=k)
        for i in range(len(ds)):
            it = ds[i]
            sc = ds._scenes[int(it["scene_index"])]
            s = int(it["start_row"])
            for j in range(4):
                q = s + j
                assert float(it["collision"][j]) == _brute_label(sc.crash, q, k), (k, i, j)
                assert float(it["offroad"][j]) == _brute_label(sc.offroad, q, k), (k, i, j)


def test_dataset_default_k_is_recorded_and_balance_equals_the_pure_count(tmp_path):
    data, cache = _synthetic_dataset(tmp_path)
    ds = P6WindowDataset(cache, data, "train", history=2, horizon=2, purpose="train", drop_first_frame=False)
    assert ds.cost_label_horizon_k == 5
    bal = ds.label_balance()
    assert bal["cost_label_horizon_k"] == 5
    by_scene = {}
    for si, s in ds._index:
        by_scene.setdefault(si, []).append(s)
    pure = window_label_counts([(by_scene.get(si, []), sc.crash, sc.offroad) for si, sc in enumerate(ds._scenes)],
                               history=2, length=4, k=5)
    assert bal["collision"] == pure["collision"] and bal["offroad"] == pure["offroad"]
    assert bal["label_positions"] == pure["label_positions"]


def test_dataset_rejects_a_non_positive_horizon(tmp_path):
    data, cache = _synthetic_dataset(tmp_path)
    with pytest.raises(ValueError, match="cost_label_horizon_k"):
        P6WindowDataset(cache, data, "train", history=2, horizon=2, purpose="train", cost_label_horizon_k=0)
