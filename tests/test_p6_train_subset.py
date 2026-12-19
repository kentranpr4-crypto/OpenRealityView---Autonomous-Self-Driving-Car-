"""P6 data-scaling subsets: --train-subset picks nested, deterministic train scenes; val is unchanged."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_p6_cache_support import random_feats, random_nav, write_cache, write_scene  # noqa: E402
from test_p6_train_cli_selection import SMALL_CFG, _true_stub_hash  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
N_TRAIN = 10


@pytest.fixture()
def world(tmp_path):
    data = tmp_path / "data"
    rng = np.random.default_rng(0)
    scenes = {}
    names = [f"p6_train_{i:05d}" for i in range(N_TRAIN)] + ["p6_val_01000"]
    for k, sid in enumerate(names):
        split = "val" if "val" in sid else "train"
        write_scene(data, sid, split, list(range(8)), executed=rng.uniform(-0.5, 0.5, (8, 2)),
                    expert=rng.uniform(-0.5, 0.5, (8, 2)))
        scenes[sid] = dict(split=split, frame_ids=list(range(8)), feats=random_feats(8, 32, k), nav=random_nav(8, k))
    cache = write_cache(tmp_path / "cache", scenes)
    _true_stub_hash(cache)
    cfg = tmp_path / "stub.yaml"
    cfg.write_text(SMALL_CFG.replace("ENC", "stub"), encoding="utf-8")
    return cfg, cache, data


def _ds(cache, data, n, seed=0):
    from openrealityview.worldmodel.data import P6WindowDataset

    return P6WindowDataset(cache, data, "train", history=2, horizon=2, purpose="train", max_scenes=n, subset_seed=seed)


def test_subsets_are_nested_deterministic_and_not_the_first_ids(world):
    _, cache, data = world
    s3, s6, s10 = (set(_ds(cache, data, n).scene_ids) for n in (3, 6, 10))
    assert len(s3) == 3 and len(s6) == 6 and len(s10) == N_TRAIN
    assert s3 < s6 < s10
    assert set(_ds(cache, data, 3).scene_ids) == s3
    first_ids = {f"p6_train_{i:05d}" for i in range(3)}
    assert s3 != first_ids or set(_ds(cache, data, 3, seed=1).scene_ids) != first_ids


def test_subset_order_depends_on_the_seed(world):
    _, cache, data = world
    picks = {tuple(_ds(cache, data, 3, seed=s).scene_ids) for s in range(6)}
    assert len(picks) > 1


def test_cli_records_the_subset_and_refuses_bad_sizes(tmp_path, world):
    cfg, cache, data = world
    spec = importlib.util.spec_from_file_location("p6_train_subset_cli", REPO / "scripts" / "p6_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    base = ["--config", str(cfg), "--cache", str(cache), "--data", str(data), "--mode", "bc", "--device", "cpu",
            "--seed", "0", "--max-steps", "2"]
    out = tmp_path / "run"
    assert mod.main(base + ["--out", str(out), "--train-subset", "4"]) == 0
    man = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["train_subset"] == {"n": 4, "subset_seed": 0}
    assert len(man["train_scenes"]) == 4 and man["val_scenes"] == ["p6_val_01000"]
    assert set(man["train_scenes"]) == set(_ds(cache, data, 4).scene_ids)
    assert mod.main(base + ["--out", str(tmp_path / "too_many"), "--train-subset", str(N_TRAIN + 1)]) == mod.EXIT_RUNTIME
    assert mod.main(base + ["--out", str(tmp_path / "zero"), "--train-subset", "0"]) == mod.EXIT_RUNTIME
