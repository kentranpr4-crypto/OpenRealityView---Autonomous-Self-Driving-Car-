"""Synchronization tests: all six feeds share one frame id and one capture time, in the simulator,
in the disk replay, and the validator detects desynchronization.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from openrealityview.datasets.export import DatasetWriter, write_scene_from_simulator
from openrealityview.datasets.replay import ReplayCursor, ReplayError, ReplayInferenceLoader
from openrealityview.datasets.synthetic import SyntheticConfig, SyntheticSimulator, default_paths, make_rig
from openrealityview.datasets.validate import validate_scene
from openrealityview.geometry import BevGridSpec

CAMS = ["front", "front_left", "front_right", "rear", "rear_left", "rear_right"]


def _rig():
    return make_rig(default_paths()["rig"], scale=0.25)


def _bev():
    return BevGridSpec.from_yaml(default_paths()["bev"])


@pytest.fixture(scope="module")
def sync_dataset(tmp_path_factory) -> Path:
    ds = tmp_path_factory.mktemp("sync") / "ds"
    cfg = SyntheticConfig(n_frames=3, teacher_width=128, teacher_height=72, seed=7)
    sim = SyntheticSimulator(cfg, rig=_rig(), bev=_bev())
    w = DatasetWriter(ds, "sync", _bev(), jpeg_quality=cfg.jpeg_quality)
    write_scene_from_simulator(w, sim, "scene_0000", "val")
    w.finalize()
    return ds


def test_simulator_six_feeds_share_frame_id_and_capture_time():
    sim = SyntheticSimulator(SyntheticConfig(n_frames=3, seed=3), rig=_rig(), bev=_bev())
    for expected in range(3):
        inf, ora = sim.step()
        assert inf.frame_id == expected == ora.frame_id
        assert set(inf.images) == set(CAMS)
        stamps = inf.timestamp.cameras
        assert set(stamps) == set(CAMS)
        assert all(s.frame_id == expected for s in stamps.values())
        capture = {s.capture_time_s for s in stamps.values()}
        assert capture == {inf.timestamp.sim_time_s}, "all six cameras must share one capture time"
        assert inf.timestamp.is_synchronized()
        assert inf.timestamp.max_capture_skew_s() == 0.0
        assert all(im.shape == (90, 160, 3) for im in inf.images.values())


def test_simulator_frames_are_consecutive_in_time():
    sim = SyntheticSimulator(SyntheticConfig(n_frames=4, dt_s=0.1), rig=_rig(), bev=_bev())
    times = [sim.step()[0].timestamp.sim_time_s for _ in range(4)]
    assert times == pytest.approx([0.0, 0.1, 0.2, 0.3])
    with pytest.raises(StopIteration):
        sim.step()


def test_replay_six_feeds_share_frame_id_and_capture_time(sync_dataset):
    loader = ReplayInferenceLoader(sync_dataset / "scenes" / "scene_0000")
    assert len(loader) == 3
    for i, frame in enumerate(loader.frames()):
        assert frame.frame_id == i
        assert set(frame.images) == set(CAMS)
        assert all(s.frame_id == i for s in frame.timestamp.cameras.values())
        assert frame.timestamp.max_capture_skew_s() <= 0.005


def test_replay_matches_simulator_pixels_up_to_jpeg(sync_dataset):
    """Disk replay equals the simulator output up to the JPEG round trip (same frame, same camera)."""
    from openrealityview.datasets.export import jpeg_roundtrip

    cfg = SyntheticConfig(n_frames=3, teacher_width=128, teacher_height=72, seed=7)
    sim = SyntheticSimulator(cfg, rig=_rig(), bev=_bev())
    loader = ReplayInferenceLoader(sync_dataset / "scenes" / "scene_0000")
    inf_sim, _ = sim.render(2)
    inf_disk = loader[2]
    for cam in CAMS:
        expected = jpeg_roundtrip(inf_sim.images[cam], cfg.jpeg_quality)
        np.testing.assert_array_equal(inf_disk.images[cam], expected)


def test_cursor_streams_causally(sync_dataset):
    loader = ReplayInferenceLoader(sync_dataset / "scenes" / "scene_0000")
    cur: ReplayCursor = loader.cursor()
    seen = []
    while not cur.finished:
        f = cur.advance()
        seen.append(f.frame_id)
        assert all(h.frame_id <= f.frame_id for h in cur.history(8))
    assert seen == [0, 1, 2]


def test_validator_catches_frame_id_desync(tmp_path, sync_dataset):
    ds = tmp_path / "ds"
    shutil.copytree(sync_dataset, ds)
    p = ds / "scenes" / "scene_0000" / "frames" / "000001" / "timestamp.json"
    raw = json.loads(p.read_text())
    raw["cameras"]["rear_right"]["frame_id"] = 0  # one feed lags behind
    p.write_text(json.dumps(raw))
    rep = validate_scene(ds / "scenes" / "scene_0000", check_targets=False)
    assert any(i.code == "FRAME_ID_MISMATCH" and "rear_right" in i.message for i in rep.errors), rep.to_text()
    with pytest.raises(ReplayError):
        ReplayInferenceLoader(ds / "scenes" / "scene_0000")


def test_validator_catches_capture_time_desync(tmp_path, sync_dataset):
    ds = tmp_path / "ds"
    shutil.copytree(sync_dataset, ds)
    p = ds / "scenes" / "scene_0000" / "frames" / "000000" / "timestamp.json"
    raw = json.loads(p.read_text())
    raw["cameras"]["front"]["capture_time_s"] = raw["cameras"]["front"]["capture_time_s"] + 0.05
    p.write_text(json.dumps(raw))
    rep = validate_scene(ds / "scenes" / "scene_0000", check_targets=False)
    assert any(i.code == "CAPTURE_SKEW" for i in rep.errors)


def test_validator_catches_non_monotonic_time(tmp_path, sync_dataset):
    ds = tmp_path / "ds"
    shutil.copytree(sync_dataset, ds)
    p = ds / "scenes" / "scene_0000" / "frames" / "000002" / "timestamp.json"
    raw = json.loads(p.read_text())
    raw["sim_time_s"] = 0.0
    for c in raw["cameras"].values():
        c["capture_time_s"] = 0.0
    p.write_text(json.dumps(raw))
    rep = validate_scene(ds / "scenes" / "scene_0000", check_targets=False)
    assert any(i.code == "NON_MONOTONIC_TIME" for i in rep.errors)


def test_loader_never_returns_future_frames(sync_dataset):
    loader = ReplayInferenceLoader(sync_dataset / "scenes" / "scene_0000")
    for idx in range(len(loader)):
        ids = [f.frame_id for f in loader.history(idx, 10)]
        assert max(ids) == idx
