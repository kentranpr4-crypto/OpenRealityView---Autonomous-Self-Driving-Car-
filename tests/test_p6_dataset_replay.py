"""P6 inference loader: reads images + nav with no oracle files; identical with targets/ removed. No MetaDrive."""

from __future__ import annotations

import builtins
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from openrealityview.datasets.export import jpeg_roundtrip
from openrealityview.datasets.p6_replay import P6ReplayLoader
from openrealityview.datasets.p6_schema import NAV_DIM
from openrealityview.datasets.replay import ForbiddenInferencePathError, guarded_read_bytes

from test_p6_dataset_validate import build_p6_dataset, _scene, _rewrite_manifest  # noqa: E402  (same test dir)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory) -> Path:
    return build_p6_dataset(tmp_path_factory.mktemp("p6replay") / "ds", plan=(("train", 0, 3),), seed=3)


def test_loader_returns_images_and_nav(dataset: Path):
    loader = P6ReplayLoader(_scene(dataset))
    assert len(loader) == 3 and loader.frame_ids == [0, 1, 2]
    fr = loader[1]
    assert fr.frame_id == 1
    assert fr.nav.shape == (NAV_DIM,) and fr.nav.dtype == np.float32
    assert set(fr.inference.images) == set(loader.rig.cameras)
    for name, img in fr.inference.images.items():
        assert img.shape == (144, 256, 3) and img.dtype == np.uint8


def test_images_equal_the_jpeg_round_trip_of_the_source(dataset: Path):
    # the source images were random; the loader must return their JPEG decode, bit for bit
    loader = P6ReplayLoader(_scene(dataset))
    fr = loader[0]
    raw = (_scene(dataset) / "frames" / "000000" / "rgb" / "front.jpg").read_bytes()
    import cv2

    dec = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
    assert np.array_equal(fr.inference.images["front"], np.ascontiguousarray(dec))


def test_identical_output_with_targets_removed(dataset: Path, tmp_path: Path):
    no_t = tmp_path / "no_targets"
    shutil.copytree(dataset, no_t)
    for tdir in no_t.rglob("targets"):
        shutil.rmtree(tdir)
    assert not list(no_t.rglob("p6_step.json")) and not list(no_t.rglob("occupancy.npz"))
    a = P6ReplayLoader(_scene(dataset))
    b = P6ReplayLoader(_scene(no_t))
    assert len(a) == len(b)
    for i in range(len(a)):
        fa, fb = a[i], b[i]
        assert np.array_equal(fa.nav, fb.nav)
        assert fa.inference.timestamp == fb.inference.timestamp
        for name in fa.inference.images:
            assert np.array_equal(fa.inference.images[name], fb.inference.images[name]), name


def test_guarded_read_refuses_oracle_paths(dataset: Path):
    with pytest.raises(ForbiddenInferencePathError):
        guarded_read_bytes(_scene(dataset), "frames/000000/targets/p6_step.json")
    with pytest.raises(ForbiddenInferencePathError):
        guarded_read_bytes(_scene(dataset), "frames/000000/targets/occupancy.npz")


def test_loader_never_opens_a_targets_path(dataset: Path, monkeypatch):
    seen = []
    real_open = builtins.open

    def spy(file, *args, **kwargs):
        p = str(file)
        if "targets" in p.replace("\\", "/").split("/"):
            seen.append(p)
            raise PermissionError(f"oracle path opened: {p}")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", spy)
    monkeypatch.setattr(io, "open", spy)
    loader = P6ReplayLoader(_scene(dataset))
    for fr in loader.frames():
        assert fr.nav.shape == (NAV_DIM,)
    assert seen == []


def test_bad_nav_is_rejected_when_not_strict(tmp_path: Path):
    root = build_p6_dataset(tmp_path / "bad_nav", plan=(("train", 0, 3),))
    nav = _scene(root) / "frames" / "000001" / "nav.json"
    raw = json.loads(nav.read_text())
    raw["nav"][0] = float("inf")
    nav.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        P6ReplayLoader(_scene(root), strict=True)
    loose = P6ReplayLoader(_scene(root), strict=False)
    assert loose.frame_ids == [0, 2]
    assert 1 in loose.rejected


def test_out_of_range_index_raises(dataset: Path):
    loader = P6ReplayLoader(_scene(dataset))
    with pytest.raises(IndexError):
        loader[10]
    with pytest.raises(TypeError):
        loader["0"]  # type: ignore[index]


def test_module_import_is_oracle_free_in_a_clean_interpreter():
    code = (
        "import sys, json\n"
        "sys.path.insert(0, %r)\n"
        "import openrealityview.datasets.p6_replay\n"
        "bad = [m for m in sys.modules if m.endswith(('oracle_schema', 'oracle_loader', 'p6_oracle_loader', "
        "'synthetic')) or m.startswith(('openrealityview.sim', 'metadrive', 'panda3d'))]\n"
        "print(json.dumps(bad))\n"
    ) % str(Path(__file__).resolve().parents[1] / "src")
    res = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout.strip().splitlines()[-1]) == []
