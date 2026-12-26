"""P6 feature cache: --resume reuses per-scene files from an interrupted run instead of re-encoding.

Uses two real scenes copied from runs/p6/data/tiny (skipped when absent). Stub encoder, in-process, CPU only.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]
TINY = REPO / "runs" / "p6" / "data" / "tiny"
SCRIPT = REPO / "scripts" / "p6_cache_features.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("p6_cache_features", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def two_scene_dataset(tmp_path):
    scenes = sorted(p.name for p in (TINY / "scenes").iterdir() if p.is_dir()) if (TINY / "scenes").is_dir() else []
    if len(scenes) < 2:
        pytest.skip("runs/p6/data/tiny not present")
    data = tmp_path / "data"
    for name in scenes[:2]:
        shutil.copytree(TINY / "scenes" / name, data / "scenes" / name)
    shutil.copy(TINY / "manifest.json", data / "manifest.json")
    return data, scenes[:2]


def _run(mod, data, out, *extra):
    return mod.main(["--data", str(data), "--encoder", "stub", "--out", str(out), "--batch", "4", *extra])


def test_resume_reuses_existing_scene_files_and_matches_a_full_run(tmp_path, two_scene_dataset):
    data, (first, second) = two_scene_dataset
    mod = _load_script()

    full = tmp_path / "full"
    assert _run(mod, data, full) == 0
    full_manifest = json.loads((full / "cache_manifest.json").read_text())

    # Simulate an interrupted run: only the first scene file exists, no manifest.
    part = tmp_path / "part"
    part.mkdir()
    shutil.copy(full / f"{first}.npz", part / f"{first}.npz")
    mtime = os.stat(part / f"{first}.npz").st_mtime_ns

    assert _run(mod, data, part, "--resume") == 0
    manifest = json.loads((part / "cache_manifest.json").read_text())
    assert manifest["resumed_scenes"] == [first]
    assert os.stat(part / f"{first}.npz").st_mtime_ns == mtime  # not rewritten
    assert manifest["totals"] == full_manifest["totals"]
    for name in (first, second):
        assert manifest["scenes"][name]["sha256"] == full_manifest["scenes"][name]["sha256"]
    assert manifest["timing"]["images_encoded_this_run"] == full_manifest["scenes"][second]["n_frames"] * 6
    np.testing.assert_allclose(manifest["feature_stats"]["var_mean"], full_manifest["feature_stats"]["var_mean"],
                               rtol=1e-2)


def test_without_resume_existing_scene_files_are_re_encoded(tmp_path, two_scene_dataset):
    data, (first, _) = two_scene_dataset
    mod = _load_script()
    out = tmp_path / "out"
    assert _run(mod, data, out) == 0
    (out / "cache_manifest.json").unlink()
    assert _run(mod, data, out) == 0
    assert json.loads((out / "cache_manifest.json").read_text())["resumed_scenes"] == []


def test_resume_refuses_a_cache_from_a_different_encoder_width(tmp_path, two_scene_dataset):
    data, (first, _) = two_scene_dataset
    mod = _load_script()
    out = tmp_path / "out"
    assert _run(mod, data, out, "--enc-dim", "16") == 0
    (out / "cache_manifest.json").unlink()
    assert _run(mod, data, out, "--resume") == mod.EXIT_UNAVAILABLE
    assert not (out / "cache_manifest.json").exists()
