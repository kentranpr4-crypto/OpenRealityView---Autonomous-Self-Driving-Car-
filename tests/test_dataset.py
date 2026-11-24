"""Dataset tests: generator determinism, layout, inference/oracle separation, geometry consistency,
and validator negative cases. All datasets are generated into pytest temp directories at reduced
resolution (160x90 rig, 128x72 teacher), so nothing depends on examples/fixture.
"""

from __future__ import annotations

import ast
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from openrealityview.datasets import replay as replay_mod
from openrealityview.datasets import synthetic as S
from openrealityview.datasets.export import DatasetWriter, dump_json, write_scene_from_simulator
from openrealityview.datasets.oracle_loader import OracleTargetLoader
from openrealityview.datasets.replay import (
    ForbiddenInferencePathError,
    ORACLE_TIMESTAMP_KEYS,
    ReplayError,
    ReplayInferenceLoader,
    guarded_read_bytes,
)
from openrealityview.datasets.schema import InferenceFrame, forbidden_fields_in, is_forbidden_inference_path
from openrealityview.datasets.synthetic import (
    EGO_ACTOR_ID,
    SEM_ROAD,
    SyntheticConfig,
    SyntheticSimulator,
    default_paths,
    make_rig,
)
from openrealityview.datasets.validate import check_split_leakage, validate_scene, validate_target
from openrealityview.geometry import BevGridSpec, invert, project, transform_points, unproject

REPO = Path(__file__).resolve().parents[1]
CAMS = ["front", "front_left", "front_right", "rear", "rear_left", "rear_right"]
N_FRAMES = 3
TEACHER_IDS = ["tv00", "tv01", "tv02"]


def _small_rig():
    return make_rig(default_paths()["rig"], scale=0.25)  # 160 x 90


def _bev():
    return BevGridSpec.from_yaml(default_paths()["bev"])


def _cfg(**kw):
    base = dict(n_frames=N_FRAMES, teacher_width=128, teacher_height=72, seed=1234)
    base.update(kw)
    return SyntheticConfig(**base)


def make_dataset(dataset_dir: Path, *, n_frames=N_FRAMES, seed=1234, split="val", scene_id="scene_0000", **cfg_kw):
    cfg = _cfg(n_frames=n_frames, seed=seed, **cfg_kw)
    sim = SyntheticSimulator(cfg, rig=_small_rig(), bev=_bev())
    writer = DatasetWriter(dataset_dir, "unit", _bev(), jpeg_quality=cfg.jpeg_quality)
    write_scene_from_simulator(writer, sim, scene_id, split)
    writer.finalize()
    return dataset_dir


@pytest.fixture(scope="module")
def base_dataset(tmp_path_factory) -> Path:
    return make_dataset(tmp_path_factory.mktemp("base") / "ds")


@pytest.fixture
def ds_copy(base_dataset, tmp_path) -> Path:
    dst = tmp_path / "ds"
    shutil.copytree(base_dataset, dst)
    return dst


def _scene(ds: Path) -> Path:
    return ds / "scenes" / "scene_0000"


# ---------------------------------------------------------------------------
# Generator determinism and layout
# ---------------------------------------------------------------------------


def test_same_seed_gives_identical_hashes(tmp_path):
    a = make_dataset(tmp_path / "a", n_frames=2)
    b = make_dataset(tmp_path / "b", n_frames=2)
    ma = json.loads((a / "manifest.json").read_text())
    mb = json.loads((b / "manifest.json").read_text())
    assert ma["files"] == mb["files"]
    assert ma["file_count"] == len(ma["files"]) > 40


def test_different_seed_changes_content(tmp_path):
    a = make_dataset(tmp_path / "a", n_frames=1, seed=1234)
    b = make_dataset(tmp_path / "b", n_frames=1, seed=999)
    ma = json.loads((a / "manifest.json").read_text())["files"]
    mb = json.loads((b / "manifest.json").read_text())["files"]
    assert ma["scenes/scene_0000/frames/000000/rgb/front.jpg"]["sha256"] != mb["scenes/scene_0000/frames/000000/rgb/front.jpg"]["sha256"]


def test_layout_matches_spec(base_dataset):
    ds = base_dataset
    scene = _scene(ds)
    assert (ds / "manifest.json").is_file()
    for f in ("metadata.json", "calibration.json"):
        assert (scene / f).is_file()
    assert sorted(p.name for p in (scene / "frames").iterdir()) == [f"{i:06d}" for i in range(N_FRAMES)]
    fdir = scene / "frames" / "000000"
    assert (fdir / "timestamp.json").is_file()
    for cam in CAMS:
        assert (fdir / "rgb" / f"{cam}.jpg").is_file()
    t = fdir / "targets"
    for tv in TEACHER_IDS:
        assert (t / "virtual_rgb" / f"{tv}.jpg").is_file()
    assert (t / "virtual_poses.json").is_file()
    assert (t / "actors.json").is_file()
    assert (t / "occupancy.npz").is_file()
    for cam in CAMS:
        assert (t / "depth" / f"{cam}.npz").is_file()
        assert (t / "semantic" / f"{cam}.png").is_file()
        assert (t / "instance" / f"{cam}.png").is_file()
    ts = json.loads((fdir / "timestamp.json").read_text())
    assert not set(ts) & set(ORACLE_TIMESTAMP_KEYS), "target keys must not live in timestamp.json"
    meta = json.loads((scene / "metadata.json").read_text())
    assert meta["is_synthetic_fixture"] is True
    assert meta["split"] == "val"


def test_manifest_covers_every_file(base_dataset):
    man = json.loads((base_dataset / "manifest.json").read_text())
    on_disk = {p.relative_to(base_dataset).as_posix() for p in base_dataset.rglob("*") if p.is_file() and p.name != "manifest.json"}
    assert set(man["files"]) == on_disk


# ---------------------------------------------------------------------------
# Inference replay: no oracle access
# ---------------------------------------------------------------------------


def test_replay_loads_all_frames(base_dataset):
    loader = ReplayInferenceLoader(_scene(base_dataset))
    assert len(loader) == N_FRAMES
    f = loader[1]
    assert isinstance(f, InferenceFrame)
    assert f.frame_id == 1 and f.timestamp.frame_id == 1
    assert set(f.images) == set(CAMS)
    assert f.images["front"].shape == (90, 160, 3)
    assert loader[-1].frame_id == N_FRAMES - 1


def test_replay_never_opens_targets_by_recording(base_dataset, monkeypatch):
    import builtins
    import pathlib

    opened = []

    def wrap(fn):
        def inner(file, *args, **kwargs):
            opened.append(str(file))
            return fn(file, *args, **kwargs)
        return inner

    def wrap_method(fn):
        def inner(self, *args, **kwargs):
            opened.append(str(self))
            return fn(self, *args, **kwargs)
        return inner

    monkeypatch.setattr(builtins, "open", wrap(builtins.open))
    monkeypatch.setattr(io, "open", wrap(io.open))
    monkeypatch.setattr(pathlib.Path, "open", wrap_method(pathlib.Path.open))
    monkeypatch.setattr(pathlib.Path, "read_bytes", wrap_method(pathlib.Path.read_bytes))
    monkeypatch.setattr(pathlib.Path, "read_text", wrap_method(pathlib.Path.read_text))
    loader = ReplayInferenceLoader(_scene(base_dataset))
    frames = list(loader.frames())
    assert len(frames) == N_FRAMES
    # Positive control: the recorder must actually observe the reads it is meant to observe.
    assert sum(p.endswith(".jpg") for p in opened) >= N_FRAMES * 6, opened[:5]
    assert any(p.endswith("timestamp.json") for p in opened)
    leaked = [p for p in opened if "targets" in p or "virtual" in p or "actors" in p]
    assert leaked == [], leaked


def test_replay_works_when_targets_are_absent(ds_copy):
    for fdir in (_scene(ds_copy) / "frames").iterdir():
        shutil.rmtree(fdir / "targets")
    loader = ReplayInferenceLoader(_scene(ds_copy))
    frames = list(loader.frames())
    assert len(frames) == N_FRAMES
    assert all(len(f.images) == 6 for f in frames)


def test_guard_refuses_target_paths(base_dataset):
    scene = _scene(base_dataset)
    for rel in (
        "frames/000000/targets/actors.json",
        "frames/000000/targets/virtual_rgb/tv00.jpg",
        "frames/000000/targets/depth/front.npz",
        "frames/000000/targets/occupancy.npz",
    ):
        with pytest.raises(ForbiddenInferencePathError):
            guarded_read_bytes(scene, rel)
    assert is_forbidden_inference_path("frames/000000/targets/actors.json")
    assert not is_forbidden_inference_path("frames/000000/rgb/front.jpg")


def test_guard_is_relative_to_scene_dir(base_dataset, tmp_path):
    # A dataset stored under a directory whose name contains a token must still be readable.
    odd = tmp_path / "lidar_runs" / "oracle_copy"
    dst = odd / "ds"
    shutil.copytree(base_dataset, dst)
    loader = ReplayInferenceLoader(dst / "scenes" / "scene_0000")
    assert len(loader) == N_FRAMES


def test_replay_module_does_not_reference_oracle_code():
    tree = ast.parse(Path(replay_mod.__file__).read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
    forbidden = {"oracle_loader", "oracle_schema", "OracleTargets", "OracleTargetLoader", "export",
                 "DatasetWriter", "synthetic", "carla_adapter", "SyntheticSimulator"}
    assert not (names & forbidden), f"replay.py references oracle/writer code: {names & forbidden}"


def test_history_and_cursor_are_causal(base_dataset):
    loader = ReplayInferenceLoader(_scene(base_dataset))
    hist = loader.history(1, 4)
    assert [f.frame_id for f in hist] == [0, 1]  # never includes frame 2 (future)
    cur = loader.cursor()
    assert cur.history(4) == []
    first = cur.advance()
    assert first.frame_id == 0 and [f.frame_id for f in cur.history(4)] == [0]
    cur.advance()
    assert [f.frame_id for f in cur.history(4)] == [0, 1]
    with pytest.raises(IndexError):
        loader.history(N_FRAMES, 2)


def test_negative_index_and_bounds(base_dataset):
    loader = ReplayInferenceLoader(_scene(base_dataset))
    assert loader[-1].frame_id == loader[N_FRAMES - 1].frame_id
    with pytest.raises(IndexError):
        loader[N_FRAMES]
    with pytest.raises(TypeError):
        loader["0"]


def test_oracle_keys_in_timestamp_are_dropped_not_read(ds_copy):
    p = _scene(ds_copy) / "frames" / "000001" / "timestamp.json"
    raw = json.loads(p.read_text())
    raw["virtual_poses"] = [{"pose_id": "x"}]
    p.write_text(json.dumps(raw))
    loader = ReplayInferenceLoader(_scene(ds_copy), strict=True)
    assert loader.dropped_oracle_keys == {1: ["virtual_poses"]}
    assert len(loader) == N_FRAMES
    # The validator, however, reports the non-conformant layout.
    rep = validate_scene(_scene(ds_copy), check_targets=False)
    assert any(i.code == "ORACLE_KEY_IN_TIMESTAMP" for i in rep.errors)


# ---------------------------------------------------------------------------
# Oracle loader and in-memory pair separation
# ---------------------------------------------------------------------------


def test_oracle_loader_returns_targets(base_dataset):
    loader = OracleTargetLoader(_scene(base_dataset))
    assert loader.frame_ids() == list(range(N_FRAMES))
    o = loader.load(1)
    assert o.mode.value == "ORACLE_DEBUG"
    movers = [a for a in o.actors if a.is_dynamic and a.actor_id != EGO_ACTOR_ID]
    assert len(movers) >= 4
    assert sorted(v.pose_id for v in o.virtual_poses) == TEACHER_IDS
    assert set(o.virtual_rgb) == set(TEACHER_IDS)
    assert o.virtual_rgb["tv00"].shape == (72, 128, 3)
    assert o.depth["front"].shape == (90, 160) and o.depth["front"].dtype == np.float32
    assert o.semantic["front"].shape == (90, 160)
    assert o.instance["front"].dtype == np.int32
    assert o.occupancy.shape == (2, 240, 160)
    np.testing.assert_allclose(loader.load_extent(), [-30.0, 30.0, -20.0, 20.0, 0.25])


def test_inference_and_oracle_share_no_memory():
    sim = SyntheticSimulator(_cfg(n_frames=2), rig=_small_rig(), bev=_bev())
    inf, ora = sim.step()
    assert inf is not ora
    inf_arrays = list(inf.images.values())
    ora_arrays = (list(ora.depth.values()) + list(ora.semantic.values()) + list(ora.instance.values())
                  + list(ora.virtual_rgb.values()) + [ora.occupancy])
    for a in inf_arrays:
        for b in ora_arrays:
            assert not np.shares_memory(a, b)
    assert forbidden_fields_in(InferenceFrame.__dataclass_fields__) == []
    assert not hasattr(inf, "actors") and not hasattr(inf, "virtual_rgb")
    assert "virtual_poses" not in inf.timestamp.model_dump()


def test_simulator_is_deterministic_per_frame():
    sim = SyntheticSimulator(_cfg(n_frames=2), rig=_small_rig(), bev=_bev())
    a, _ = sim.render(1)
    b, _ = sim.render(1)
    for cam in CAMS:
        np.testing.assert_array_equal(a.images[cam], b.images[cam])


# ---------------------------------------------------------------------------
# Scene content and kinematics
# ---------------------------------------------------------------------------


def test_scene_has_moving_parked_and_ego_motion(base_dataset):
    rep = ReplayInferenceLoader(_scene(base_dataset))
    times = [rep[i].timestamp.sim_time_s for i in range(N_FRAMES)]
    assert np.allclose(np.diff(times), 0.1)
    for i in range(N_FRAMES):
        v = rep[i].ego.velocity_ego_mps[0]
        assert 8.0 <= v <= 12.0
    o0 = OracleTargetLoader(_scene(base_dataset)).load(0)
    o2 = OracleTargetLoader(_scene(base_dataset)).load(2)
    by_id0 = {a.actor_id: a for a in o0.actors}
    by_id2 = {a.actor_id: a for a in o2.actors}
    movers = [a for a in o0.actors if a.is_dynamic and a.actor_id != EGO_ACTOR_ID]
    parked = [a for a in o0.actors if not a.is_dynamic and a.class_name == "vehicle"]
    assert len(movers) >= 4 and len(parked) >= 1
    for a in movers:
        moved = np.linalg.norm(by_id2[a.actor_id].T_world_actor.matrix()[:3, 3] - a.T_world_actor.matrix()[:3, 3])
        assert moved > 0.5, f"moving actor {a.actor_id} did not move"
    for a in parked:
        still = np.linalg.norm(by_id2[a.actor_id].T_world_actor.matrix()[:3, 3] - a.T_world_actor.matrix()[:3, 3])
        assert still < 1e-9
    headings = {(round(float(np.arctan2(a.T_world_actor.matrix()[1, 0], a.T_world_actor.matrix()[0, 0])), 1)) for a in movers}
    assert len(headings) >= 2, "expected both same-direction and oncoming traffic"


def test_renderer_geometry_reverse_check(base_dataset):
    """Unproject every instance-labelled pixel of a car with its own depth; the 3D point must lie in the car."""
    scene = _scene(base_dataset)
    loader = ReplayInferenceLoader(scene)
    oloader = OracleTargetLoader(scene)
    checked = 0
    for fi in range(N_FRAMES):
        inf = loader[fi]
        ora = oloader.load(fi)
        Tw_e = inf.ego.T_world_ego.matrix()
        for a in ora.actors:
            if not (a.is_dynamic and a.class_name == "vehicle" and a.actor_id != EGO_ACTOR_ID):
                continue
            Ti = invert(a.T_world_actor.matrix())
            for cam in inf.rig.cameras.values():
                m = ora.instance[cam.name] == a.actor_id
                if m.sum() < 15:
                    continue
                vs, us = np.nonzero(m)
                d = ora.depth[cam.name][vs, us].astype(float)
                assert np.all(np.isfinite(d)), "instance pixels must have a valid depth"
                K = cam.intrinsics.K()
                Twc = Tw_e @ cam.T_ego_camera.matrix()
                pc = unproject(np.stack([us, vs], -1), d, K)
                pl = transform_points(Ti, transform_points(Twc, pc))
                in_body = np.all(np.abs(pl - S._BODY_C) <= np.asarray(S._BODY_H) + 0.1, axis=1)
                in_cabin = np.all(np.abs(pl - S._CABIN_C) <= np.asarray(S._CABIN_H) + 0.1, axis=1)
                # Wheels (P26): four boxes centred on the axles and tracks, box-frame centre height _WHEEL_C_Z.
                # Wheel geometry does not depend on the body clearance, so the module constants hold here
                # (the base dataset is unvaried).
                in_wheel = np.zeros(len(pl), dtype=bool)
                for sx in (-1.0, 1.0):
                    for sy in (-1.0, 1.0):
                        wc = np.array([sx * S.WHEELBASE_M / 2.0, sy * S.TRACK_M / 2.0, S._WHEEL_C_Z])
                        in_wheel |= np.all(np.abs(pl - wc) <= np.asarray(S._WHEEL_H) + 0.1, axis=1)
                frac = float(np.mean(in_body | in_cabin | in_wheel))
                assert frac > 0.99, f"frame {fi} actor {a.actor_id} {cam.name}: {frac:.3f} of pixels outside box"
                checked += int(m.sum())
    assert checked > 100, "test did not exercise enough pixels"


def test_renderer_geometry_forward_check(base_dataset):
    """Project points on camera-facing body faces; their 3x3 neighbourhood must carry the actor id."""
    scene = _scene(base_dataset)
    loader = ReplayInferenceLoader(scene)
    oloader = OracleTargetLoader(scene)
    total = matched = 0
    for fi in range(N_FRAMES):
        inf = loader[fi]
        ora = oloader.load(fi)
        Tw_e = inf.ego.T_world_ego.matrix()
        for a in ora.actors:
            if not (a.is_dynamic and a.class_name == "vehicle" and a.actor_id != EGO_ACTOR_ID):
                continue
            T = a.T_world_actor.matrix()
            for cam in inf.rig.cameras.values():
                Twc = Tw_e @ cam.T_ego_camera.matrix()
                cam_c = Twc[:3, 3]
                for ax in range(3):
                    for sg in (-1.0, 1.0):
                        others = [i for i in range(3) if i != ax]
                        pts = []
                        for x in np.linspace(-0.8, 0.8, 5):
                            for y in np.linspace(-0.8, 0.8, 5):
                                q = np.array(S._BODY_C, dtype=float)
                                q[ax] += sg * S._BODY_H[ax]
                                q[others[0]] += x * S._BODY_H[others[0]]
                                q[others[1]] += y * S._BODY_H[others[1]]
                                pts.append(q)
                        pts = np.array(pts)
                        Pw = transform_points(T, pts)
                        normal_w = T[:3, :3] @ (np.eye(3)[ax] * sg)
                        if not (normal_w @ (cam_c - Pw[0]) > 0):
                            continue  # back-facing face
                        pr = project(transform_points(invert(Twc), Pw), cam.intrinsics.K(), image_size=(cam.intrinsics.width, cam.intrinsics.height))
                        for k in range(len(pts)):
                            if not pr.valid[k]:
                                continue
                            u, v = np.round(pr.uv[k]).astype(int)
                            if not (1 <= u < cam.intrinsics.width - 1 and 1 <= v < cam.intrinsics.height - 1):
                                continue
                            d = ora.depth[cam.name][v, u]
                            if not np.isfinite(d) or abs(float(d) - float(pr.depth[k])) > 0.2:
                                continue  # occluded or grazing: not the visible surface
                            total += 1
                            nb = ora.instance[cam.name][v - 1:v + 2, u - 1:u + 2]
                            matched += int((nb == a.actor_id).any())
    assert total >= 10, f"too few visible face samples ({total})"
    assert matched / total >= 0.98, f"projection disagrees with instance map: {matched}/{total}"


def test_ground_depth_unprojects_onto_road_plane(base_dataset):
    scene = _scene(base_dataset)
    inf = ReplayInferenceLoader(scene)[1]
    ora = OracleTargetLoader(scene).load(1)
    road = S.RoadGeometry(S.SyntheticConfig.from_yaml(default_paths()["synthetic"]).road_radius_m)
    Tw_e = inf.ego.T_world_ego.matrix()
    zs, ds = [], []
    for cam in inf.rig.cameras.values():
        m = (ora.semantic[cam.name] == SEM_ROAD) & np.isfinite(ora.depth[cam.name])
        vs, us = np.nonzero(m)
        if vs.size == 0:
            continue
        d = ora.depth[cam.name][vs, us].astype(float)
        pw = transform_points(Tw_e @ cam.T_ego_camera.matrix(), unproject(np.stack([us, vs], -1), d, cam.intrinsics.K()))
        zs.append(pw[:, 2])
        _, dd = road.to_road(pw[:, 0], pw[:, 1])
        ds.append(np.abs(dd))
    z = np.concatenate(zs)
    dd = np.concatenate(ds)
    assert z.size > 200
    assert np.percentile(np.abs(z), 99) < 0.1, "road pixels must unproject onto the ground plane z = 0"
    assert np.percentile(dd, 99) <= S.ROAD_HALF_M + 0.1, "road pixels must lie inside the asphalt"


def test_day_is_brighter_than_night():
    day = SyntheticSimulator(_cfg(n_frames=1, lighting="day"), rig=_small_rig(), bev=_bev()).render(0)[0]
    night = SyntheticSimulator(_cfg(n_frames=1, lighting="night"), rig=_small_rig(), bev=_bev()).render(0)[0]
    md = float(day.images["front"].mean())
    mn = float(night.images["front"].mean())
    assert mn < 0.6 * md, f"night mean {mn:.1f} not clearly darker than day {md:.1f}"


def test_teacher_views_are_varied_and_within_limits(base_dataset):
    o = OracleTargetLoader(_scene(base_dataset)).load(0)
    yaws = [p.yaw_deg for p in o.virtual_poses]
    pitches = [p.pitch_deg for p in o.virtual_poses]
    assert len({round(y, 3) for y in yaws}) == len(yaws)
    assert max(pitches) - min(pitches) > 3.0
    for p in o.virtual_poses:
        assert 5.0 <= p.height_m <= 9.0 and 10.0 <= p.pitch_deg <= 80.0 and 6.0 <= p.follow_distance_m <= 25.0
        T = p.T_world_virtual.matrix()
        assert np.linalg.norm(T[:3, 2]) > 0.99  # optical axis is a unit vector


def test_occupancy_and_drivable_channels(base_dataset):
    o = OracleTargetLoader(_scene(base_dataset)).load(0)
    occ, drivable = o.occupancy[0], o.occupancy[1]
    assert set(np.unique(occ)).issubset({0, 1, 2})
    assert (occ == 2).any(), "a moving vehicle should appear in the BEV at frame 0"
    assert (occ == 1).any(), "static structures should appear in the BEV"
    # Ego-frame origin lies in the ego lane: row for x=0 is 120, column for y=0 is 80 (0.25 m cells).
    assert drivable[120, 80] == 1


def test_config_validation_rejects_bad_values():
    with pytest.raises(ValueError):
        SyntheticConfig(teacher_views=5)
    with pytest.raises(ValueError):
        SyntheticConfig(lighting="dusk")
    with pytest.raises(ValueError):
        SyntheticConfig(weather="snow")


def test_writer_refuses_to_overwrite_unmarked_scene(tmp_path):
    scene = tmp_path / "ds" / "scenes" / "scene_0000"
    scene.mkdir(parents=True)
    (scene / "precious.txt").write_text("keep me")
    sim = SyntheticSimulator(_cfg(n_frames=1), rig=_small_rig(), bev=_bev())
    w = DatasetWriter(tmp_path / "ds", "unit", _bev())
    with pytest.raises(FileExistsError):
        write_scene_from_simulator(w, sim, "scene_0000", "val")
    assert (scene / "precious.txt").read_text() == "keep me"


def test_writer_refuses_mismatched_oracle_frame(tmp_path):
    from openrealityview.datasets.export import write_frame

    sim = SyntheticSimulator(_cfg(n_frames=2), rig=_small_rig(), bev=_bev())
    inf, _ = sim.render(0)
    _, ora1 = sim.render(1)
    with pytest.raises(ValueError):
        write_frame(tmp_path, inf, ora1, _bev())


def test_split_leakage_helper():
    ok = check_split_leakage([("a", "train", 1), ("b", "val", 2)])
    assert ok == []
    bad_seed = check_split_leakage([("a", "train", 1), ("b", "val", 1)])
    assert [i.code for i in bad_seed] == ["SPLIT_LEAKAGE"]
    bad_id = check_split_leakage([("a", "train", 1), ("a", "val", 2)])
    assert [i.code for i in bad_id] == ["SPLIT_LEAKAGE"]


# ---------------------------------------------------------------------------
# Validator negative cases (each must FAIL)
# ---------------------------------------------------------------------------


def test_validator_passes_clean_dataset(base_dataset):
    rep = validate_target(base_dataset)
    assert rep.ok, rep.to_text()


def test_negative_deleted_camera_image(ds_copy):
    (_scene(ds_copy) / "frames" / "000001" / "rgb" / "rear_left.jpg").unlink()
    rep = validate_target(ds_copy)
    codes = {(i.code, i.where.split("/")[-1]) for i in rep.errors}
    assert any(c == "MISSING_FILE" and w == "rear_left.jpg" for c, w in codes), codes
    assert not rep.ok
    rep2 = validate_scene(_scene(ds_copy), check_targets=False)
    assert any(i.code == "MISSING_FILE" for i in rep2.errors)


def test_negative_mismatched_frame_id(ds_copy):
    p = _scene(ds_copy) / "frames" / "000001" / "timestamp.json"
    raw = json.loads(p.read_text())
    raw["cameras"]["front_left"]["frame_id"] = 2
    p.write_text(json.dumps(raw))
    rep = validate_scene(_scene(ds_copy), check_targets=False)
    assert any(i.code == "FRAME_ID_MISMATCH" for i in rep.errors), rep.to_text()
    with pytest.raises(ReplayError):
        ReplayInferenceLoader(_scene(ds_copy), strict=True)
    loose = ReplayInferenceLoader(_scene(ds_copy), strict=False)
    assert 1 in loose.rejected and len(loose) == N_FRAMES - 1


def test_negative_capture_skew(ds_copy):
    p = _scene(ds_copy) / "frames" / "000002" / "timestamp.json"
    raw = json.loads(p.read_text())
    raw["cameras"]["rear"]["capture_time_s"] += 0.02
    p.write_text(json.dumps(raw))
    rep = validate_scene(_scene(ds_copy), check_targets=False)
    assert any(i.code == "CAPTURE_SKEW" for i in rep.errors), rep.to_text()
    with pytest.raises(ReplayError):
        ReplayInferenceLoader(_scene(ds_copy), strict=True)


def test_positive_control_small_skew_within_tolerance(ds_copy):
    p = _scene(ds_copy) / "frames" / "000002" / "timestamp.json"
    raw = json.loads(p.read_text())
    raw["cameras"]["rear"]["capture_time_s"] += 0.001  # 1 ms < 5 ms tolerance
    p.write_text(json.dumps(raw))
    rep = validate_scene(_scene(ds_copy), check_targets=False)
    assert not any(i.code in ("CAPTURE_SKEW", "FRAME_ID_MISMATCH") for i in rep.issues)


def test_negative_tampered_hash(ds_copy):
    f = _scene(ds_copy) / "frames" / "000000" / "rgb" / "front.jpg"
    with f.open("ab") as fh:
        fh.write(b"\x00\x00")  # still decodes (JPEG ignores trailing bytes), but the bytes changed
    assert validate_scene(_scene(ds_copy), check_targets=False).ok
    rep = validate_target(ds_copy)
    assert any(i.code == "HASH_MISMATCH" for i in rep.errors), rep.to_text()


def test_negative_unlisted_file(ds_copy):
    (_scene(ds_copy) / "frames" / "000000" / "stray.txt").write_text("x")
    rep = validate_target(ds_copy)
    assert any(i.code == "UNLISTED_FILE" for i in rep.errors)


def test_negative_undecodable_and_wrong_size_images(ds_copy):
    (_scene(ds_copy) / "frames" / "000000" / "rgb" / "front.jpg").write_bytes(b"not a jpeg at all")
    small = np.zeros((40, 50, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", small)
    (_scene(ds_copy) / "frames" / "000001" / "rgb" / "rear.jpg").write_bytes(buf.tobytes())
    rep = validate_scene(_scene(ds_copy), check_targets=False)
    codes = [i.code for i in rep.errors]
    assert "UNDECODABLE" in codes and "IMAGE_SIZE_MISMATCH" in codes


def test_negative_split_leakage_same_scene_id(ds_copy, tmp_path):
    dst = _scene(ds_copy).parent / "scene_0001"
    shutil.copytree(_scene(ds_copy), dst)
    meta = json.loads((dst / "metadata.json").read_text())
    meta["scene_id"] = "scene_0000"  # same id ...
    meta["split"] = "train"          # ... in a different split
    meta["seed"] = 999
    dump_json(dst / "metadata.json", meta)
    rep = validate_target(ds_copy, check_manifest=False)
    assert any(i.code == "SPLIT_LEAKAGE" for i in rep.errors), rep.to_text()


def test_negative_split_leakage_same_seed(ds_copy):
    dst = _scene(ds_copy).parent / "scene_0001"
    shutil.copytree(_scene(ds_copy), dst)
    meta = json.loads((dst / "metadata.json").read_text())
    meta["scene_id"] = "scene_0001"
    meta["split"] = "train"  # same seed (1234) as scene_0000 in split val
    dump_json(dst / "metadata.json", meta)
    rep = validate_target(ds_copy, check_manifest=False)
    assert any(i.code == "SPLIT_LEAKAGE" for i in rep.errors), rep.to_text()


def test_negative_missing_camera_in_calibration(ds_copy):
    p = _scene(ds_copy) / "calibration.json"
    raw = json.loads(p.read_text())
    raw["cameras"].pop("rear_right")
    p.write_text(json.dumps(raw))
    rep = validate_scene(_scene(ds_copy), check_targets=False)
    assert any(i.code == "MISSING_CAMERA" for i in rep.errors)


def test_check_dataset_cli_exit_codes(base_dataset, ds_copy):
    script = REPO / "scripts" / "check_dataset.py"
    ok = subprocess.run([sys.executable, str(script), str(base_dataset)], capture_output=True, text=True)
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "RESULT: PASS" in ok.stdout
    (_scene(ds_copy) / "frames" / "000000" / "rgb" / "front.jpg").unlink()
    bad = subprocess.run([sys.executable, str(script), f"DATA={ds_copy}"], capture_output=True, text=True)
    assert bad.returncode == 1
    assert "RESULT: FAIL" in bad.stdout
    missing = subprocess.run([sys.executable, str(script), str(ds_copy.parent / "nope")], capture_output=True, text=True)
    assert missing.returncode == 2
