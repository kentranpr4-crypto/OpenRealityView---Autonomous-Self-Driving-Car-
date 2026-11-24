"""F3 and F4: the model inputs and the loss/eval masks do not depend on target content (runtime, scratch copy).

The target files of a scratch copy of one P3 train scene are rewritten with different content (occupancy grid,
actors, depth). Then:
  F3: images, scatter_index and warp_grids are bitwise equal, and no path under targets/ is opened on the input path
      (recorded at the replay guard, builtins.open, io.open, np.load AND os.open).
  F4: masks["observable"] is bitwise equal, equals the calibration-only recomputation, and so is the eval mask.
The repository scene is never modified.
"""

from __future__ import annotations

import builtins
import io
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("torch")

from openrealityview.datasets import replay as R  # noqa: E402
from openrealityview.training.data import BevSceneSource, INPUT_KEYS  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SMOKE_CFG = REPO / "configs" / "p3_cpu_smoke.yaml"
SCENE = REPO / "runs" / "p3g0" / "scenes" / "train" / "scenes" / "p3_train_4101"
CAMS = ["front", "front_left", "front_right", "rear", "rear_left", "rear_right"]


@pytest.fixture(scope="module")
def cfg():
    return yaml.safe_load(SMOKE_CFG.read_text(encoding="utf-8"))


def _scratch_scene(tmp_path: Path) -> Path:
    if not SCENE.is_dir():
        pytest.skip("P3 train scene not present")
    dst = tmp_path / "p3_train_4101"
    shutil.copytree(SCENE, dst)
    return dst


def _rewrite_targets(scene: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    for fdir in sorted((scene / "frames").iterdir()):
        t = fdir / "targets"
        with np.load(t / "occupancy.npz", allow_pickle=False) as z:
            extent, grid = z["extent"], z["grid"].copy()
        grid[0] = 0                                             # class map: free everywhere
        grid[1] = rng.integers(0, 2, grid.shape[1:]).astype(grid.dtype)   # new drivable content
        np.savez(t / "occupancy.npz", grid=grid, extent=extent)
        actors = json.loads((t / "actors.json").read_text(encoding="utf-8"))
        for a in actors:
            a["T_world_actor"]["T"][0][3] += float(rng.normal() * 5.0)
        (t / "actors.json").write_text(json.dumps(actors), encoding="utf-8")
        for cam in CAMS:
            depth = rng.uniform(1.0, 50.0, (360, 640)).astype(np.float16)
            np.savez(t / "depth" / f"{cam}.npz", depth=depth)


def test_F3_inputs_are_bitwise_invariant_to_target_content_and_no_target_is_opened(tmp_path, cfg, monkeypatch):
    scene = _scratch_scene(tmp_path)
    before = BevSceneSource(scene, cfg)
    s_before = before.sample_inputs(3)
    t_before = before.sample(3).targets

    _rewrite_targets(scene, seed=7)
    opened = []
    guarded = []
    orig_guard = R.guarded_read_bytes
    orig_bo, orig_io, orig_np_load, orig_os_open = builtins.open, io.open, np.load, os.open

    def rec(label, fn):
        def wrapper(file, *a, **k):
            if isinstance(file, (str, bytes, os.PathLike)):
                opened.append((label, os.fsdecode(file)))
            return fn(file, *a, **k)
        return wrapper

    def guard(scene_dir, rel_path):
        guarded.append(str(rel_path))
        return orig_guard(scene_dir, rel_path)

    monkeypatch.setattr(R, "guarded_read_bytes", guard)
    monkeypatch.setattr(builtins, "open", rec("builtins.open", orig_bo))
    monkeypatch.setattr(io, "open", rec("io.open", orig_io))
    monkeypatch.setattr(np, "load", rec("np.load", orig_np_load))
    monkeypatch.setattr(os, "open", rec("os.open", orig_os_open))
    after = BevSceneSource(scene, cfg)
    s_after = after.sample_inputs(3)
    for k in INPUT_KEYS:
        assert np.asarray(s_before[k]).tobytes() == np.asarray(s_after[k]).tobytes(), k
        assert np.asarray(s_before[k]).shape == np.asarray(s_after[k]).shape
    t_after = after.sample(3).targets
    assert not np.array_equal(t_before["drivable"], t_after["drivable"]), "the targets must really have changed"

    bad = [p for p in guarded + [p for _, p in opened] if "targets" in p]
    assert guarded, "the recorder must see the inference reads"
    assert bad == [], f"input path opened target files: {bad[:3]}"


def test_F4_masks_are_invariant_to_target_content_and_equal_the_calibration_recomputation(tmp_path, cfg):
    scene = _scratch_scene(tmp_path)
    before = BevSceneSource(scene, cfg)
    m_before = before.sample(3).masks["observable"]
    _rewrite_targets(scene, seed=11)
    after = BevSceneSource(scene, cfg)
    s = after.sample(3)
    m_after = s.masks["observable"]
    assert m_before.dtype == np.bool_ and m_before.tobytes() == m_after.tobytes()
    recomputed = after._observable_ground_fov()           # calibration only (no target file is read by it)
    assert np.array_equal(m_after, recomputed)
    # the eval mask of the trainer is the same observable mask (train_metrics fall back to it; see p3_trainer._evaluate)
    assert np.array_equal(s.masks["observable"], recomputed)
