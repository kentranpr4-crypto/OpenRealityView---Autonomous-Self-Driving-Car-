"""P3 training data: split policy, deterministic epoch sampler, item order and the dataset hash (C1, A7).

Label: SYNTHETIC_BENCH data, CPU only. No training happens in this file.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from openrealityview.datasets import p3_splits as S
from openrealityview.training import p3_data as PD

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "runs" / "p3g0" / "splits" / "P3_SPLIT_MANIFEST.json"


@pytest.fixture(scope="module")
def manifest():
    if not MANIFEST.is_file():
        pytest.skip("P3 split manifest not present")
    return S.load_p3_manifest(MANIFEST)


def test_holdout_and_p26_test_are_refused_for_every_training_purpose(manifest):
    for split, purpose in [("p3_holdout", "train"), ("p3_holdout", "val"), ("p3_holdout", "final_eval"),
                           ("p26_test", "train"), ("p26_test", "val"), ("p26_test", "select"),
                           ("p26_test", "final_eval")]:
        with pytest.raises(S.P3SplitError):
            PD.open_split(manifest, split, purpose)


@pytest.mark.requires_p3_data
def test_train_and_val_are_allowed_for_their_purposes(manifest):
    tr = PD.open_split(manifest, "p3_train", "train")
    va = PD.open_split(manifest, "p3_val", "val")
    assert [d.name for d in tr] == sorted(d.name for d in tr)
    assert all(d.name.startswith("p3_train_") for d in tr) and len(tr) == 12
    assert all(d.name.startswith("p3_val_") for d in va) and len(va) == 6


def test_train_split_refuses_val_purpose_and_vice_versa(manifest):
    with pytest.raises(S.P3SplitError):
        PD.open_split(manifest, "p3_train", "val")
    with pytest.raises(S.P3SplitError):
        PD.open_split(manifest, "p3_val", "train")


@pytest.mark.requires_p3_data
def test_max_scenes_keeps_first_in_name_order(manifest):
    two = PD.open_split(manifest, "p3_train", "train", max_scenes=2)
    assert [d.name for d in two] == ["p3_train_4101", "p3_train_4102"]


def test_sampler_is_seeded_per_epoch_and_is_a_permutation():
    s = PD.EpochSampler(10, seed=7)
    e0, e1 = s.order(0), s.order(1)
    assert sorted(e0.tolist()) == list(range(10)) and sorted(e1.tolist()) == list(range(10))
    assert not np.array_equal(e0, e1), "epochs must differ"
    assert np.array_equal(PD.EpochSampler(10, seed=7).order(1), e1), "order depends only on (seed, epoch)"
    assert not np.array_equal(PD.EpochSampler(10, seed=8).order(1), e1)


def test_sampler_rejects_bad_input():
    with pytest.raises(ValueError):
        PD.EpochSampler(0, 0)
    with pytest.raises(ValueError):
        PD.EpochSampler(3, 0).order(-1)


def test_build_items_is_ordered_and_capped():
    items = PD.build_items(2, [[1, 2, 3], [5, 6]], frames_cap=2)
    assert items == [(0, 1), (0, 2), (1, 5), (1, 6)]
    assert PD.build_items(1, [[1, 2, 3]]) == [(0, 1), (0, 2), (0, 3)]
    with pytest.raises(ValueError):
        PD.build_items(2, [[1]])


@pytest.mark.requires_p3_data
def test_dataset_hash_uses_lock_digests_and_is_stable(manifest):
    dirs = PD.open_split(manifest, "p3_train", "train", max_scenes=1)
    h1 = PD.dataset_hash(dirs)
    h2 = PD.dataset_hash(dirs)
    assert h1["sha256"] == h2["sha256"]
    assert h1["n_files"] == 743 and h1["n_verified"] == 743 and h1["n_unlocked"] == 0
    assert h1["mismatches"] == [] and h1["verified_against_lock"] is True
    assert h1["lock_sha256"] and h1["scene_ids"] == ["p3_train_4101"]


def test_dataset_hash_changes_when_a_file_changes(tmp_path):
    root = tmp_path / "scenes"
    scene = root / "s1"
    (scene / "frames").mkdir(parents=True)
    (scene / "metadata.json").write_text("{}", encoding="utf-8")
    (scene / "frames" / "a.txt").write_text("one", encoding="utf-8")
    h1 = PD.dataset_hash([scene], scenes_root=root, lock_path=None, lock_record_path=None)
    (scene / "frames" / "a.txt").write_text("two", encoding="utf-8")
    h2 = PD.dataset_hash([scene], scenes_root=root, lock_path=None, lock_record_path=None)
    assert h1["sha256"] != h2["sha256"]
    assert h1["n_files"] == 2 and h1["n_unlocked"] == 2 and h1["n_verified"] == 0


def test_read_lock_parses_sha_relpath_lines(tmp_path):
    lock = tmp_path / "DATA_LOCK.sha256"
    lock.write_text("abc123  train/x.json\n\ndef456  val/y dir/z.npz\n", encoding="utf-8")
    assert PD.read_lock(lock) == {"train/x.json": "abc123", "val/y dir/z.npz": "def456"}
