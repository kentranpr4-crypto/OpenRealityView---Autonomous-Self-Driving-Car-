"""Training packs (scripts/p6_pack_training.py): same items as the unpacked datasets, memory-mapped, held-out refused."""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_p6_cache_support import random_feats, random_nav, write_cache, write_scene  # noqa: E402
from test_p6_train_cli_selection import SMALL_CFG, _true_stub_hash  # noqa: E402

from openrealityview.worldmodel.data import P6WindowDataset  # noqa: E402
from openrealityview.worldmodel.losses import downsample_bev_targets  # noqa: E402

REPO = Path(__file__).resolve().parents[1]




def _source(root: Path, names, k0=0):
    scenes = {}
    for k, (sid, crash) in enumerate(names, start=k0):
        split, n = sid.split("_0")[0][3:], 9
        a = np.random.default_rng(k).uniform(-1, 1, (n, 2))
        write_scene(root / "data", sid, split, list(range(n)), executed=a, expert=a / 2,
                    crash_vehicle=[False] * (n - 1) + [crash])
        scenes[sid] = dict(split=split, frame_ids=list(range(n)), feats=random_feats(n, 32, k), nav=random_nav(n, k))
    cache = write_cache(root / "cache", scenes)
    _true_stub_hash(cache)
    return cache, root / "data"


@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    root = tmp_path_factory.mktemp("pack")
    a = _source(root / "a", [("p6_train_00000", True), ("p6_train_00001", False), ("p6_val_01000", True),
                             ("p6_test_heldout_02000", False)])
    b = _source(root / "b", [("p6_train_04000", True), ("p6_val_04400", False)], k0=10)
    out = root / "pack"



    r = subprocess.run([sys.executable, str(REPO / "scripts" / "p6_pack_training.py"), "--out", str(out), "--procs", "2",
                        "--source", *map(str, a), "--source", *map(str, b)], capture_output=True, text=True,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    return a, b, out


def test_items_equal_the_unpacked_datasets(packed):
    a, b, out = packed
    for split in ("train", "val"):
        for absorbing in (False, True):
            kw = dict(history=2, horizon=3, cost_label_horizon_k=1, terminal_absorbing=absorbing)
            p = P6WindowDataset(out, out, split, **kw)
            want = {}
            for cache, data in (a, b):
                ds = P6WindowDataset(cache, data, split, **kw)
                want.update({(ds.scene_ids[si], s): ds[i] for i, (si, s) in enumerate(ds._index)})
            assert {(p.scene_ids[si], s) for si, s in p._index} == set(want)
            for i, (si, s) in enumerate(p._index):
                got, ref = p[i], want[(p.scene_ids[si], s)]
                assert set(got) == set(ref)
                for key in set(ref) - {"occupancy", "scene_index"}:
                    torch.testing.assert_close(got[key], ref[key], rtol=0, atol=0, msg=key)
                cls, drv = downsample_bev_targets(ref["occupancy"], factor=4)
                assert torch.equal(got["occupancy"][:, 0].long(), cls) and torch.equal(got["occupancy"][:, 1].float(), drv)


def test_a_pack_is_memory_mapped_and_pickles_without_its_arrays(packed):
    ds = P6WindowDataset(packed[2], packed[2], "train", history=2, horizon=3)
    assert isinstance(ds._scenes[0].feats, np.memmap) and isinstance(ds._scenes[0].occ, np.memmap)
    blob = pickle.dumps(ds)
    assert len(blob) < 60_000  # one scene's features alone are larger
    again = pickle.loads(blob)
    for k, v in ds[3].items():
        assert torch.equal(v, again[3][k]), k


def test_the_heldout_split_is_not_packed_and_pooling_is_refused(packed):
    meta = json.loads((packed[2] / "pack.json").read_text())
    assert set(meta["scenes"]) == {"p6_train_00000", "p6_train_00001", "p6_val_01000", "p6_train_04000", "p6_val_04400"}
    assert meta["contains_oracle_targets"] is True and len(meta["sources"]) == 2
    with pytest.raises(ValueError, match="pooled"):
        P6WindowDataset(packed[2], packed[2], "train", history=2, horizon=3, k_grid=(2, 2))


def test_training_on_a_pack_equals_training_on_the_source_and_resumes(packed, tmp_path):
    a, _, _ = packed
    solo = tmp_path / "solo"
    script = str(REPO / "scripts" / "p6_pack_training.py")


    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    assert subprocess.run([sys.executable, script, "--out", str(solo), "--procs", "1", "--source", *map(str, a)],
                          capture_output=True, env=env, timeout=300).returncode == 0
    cfg = tmp_path / "c.yaml"
    cfg.write_text(SMALL_CFG.replace("ENC", "stub"), encoding="utf-8")

    def train(cache, data, name, *extra):
        out = tmp_path / name
        r = subprocess.run([sys.executable, str(REPO / "scripts" / "p6_train.py"), "--config", str(cfg), "--cache",
                            str(cache), "--data", str(data), "--mode", "wm", "--device", "cpu", "--out", str(out), *extra],
                           capture_output=True, text=True, env=env, cwd=REPO, timeout=300)
        assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
        return [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()], out

    def strip(rows):
        return [{k: v for k, v in r.items() if k != "wall_s"} for r in rows]

    # same worker count: it changes how often the validation loader draws from the global generator
    ref, _ = train(*a, "ref", "--max-steps", "4", "--num-workers", "2")
    got, out = train(solo, solo, "pack", "--max-steps", "4", "--num-workers", "2")
    assert strip(got) == strip(ref)
    more, _ = train(solo, solo, "pack", "--max-steps", "6", "--resume", str(out / "checkpoints" / "last.pt"))
    man = json.loads((out / "run_manifest.json").read_text())
    assert man["steps_completed"] == 6 and man["start_step"] == 4
    assert [r["step"] for r in more if r["phase"] == "train"] == [1, 2, 3, 4, 5, 6]
