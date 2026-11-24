"""CARLA adapter tests with a FAKE `carla` module injected into sys.modules.

No CARLA module or server is needed or installed. These tests prove, against the fake:
  * synchronous settings are restored even when the body raises,
  * version mismatches are refused (module, client, server),
  * frame-id mismatches in a tick are rejected and stale frames are discarded,
  * the UE -> internal coordinate conversion has the right handedness and sign conventions.
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from openrealityview.datasets import carla_adapter as ca
from openrealityview.geometry import ypr_from_rotation, is_se3


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeSettings:
    def __init__(self, synchronous_mode=False, fixed_delta_seconds=0.0):
        self.synchronous_mode = synchronous_mode
        self.fixed_delta_seconds = fixed_delta_seconds


class FakeWorld:
    def __init__(self, tick_frames=None, fail_apply=False):
        self._settings = FakeSettings(False, 0.0)
        self.applied = []
        self.tick_frames = list(tick_frames or [])
        self.fail_apply = fail_apply

    def get_settings(self):
        # A fresh copy each time, like the real API: mutating a copy must not change the world.
        return FakeSettings(self._settings.synchronous_mode, self._settings.fixed_delta_seconds)

    def apply_settings(self, s):
        if self.fail_apply and s.synchronous_mode:
            raise RuntimeError("apply failed")
        self.applied.append((s.synchronous_mode, s.fixed_delta_seconds))
        self._settings = FakeSettings(s.synchronous_mode, s.fixed_delta_seconds)

    def tick(self):
        return self.tick_frames.pop(0)


class FakeTM:
    def __init__(self):
        self.sync_calls = []

    def set_synchronous_mode(self, flag):
        self.sync_calls.append(bool(flag))


class FakeClient:
    def __init__(self, client_version="1.0.0", server_version="1.0.0"):
        self._c = client_version
        self._s = server_version

    def get_client_version(self):
        return self._c

    def get_server_version(self):
        return self._s


class FakeCarlaModule(types.ModuleType):
    def __init__(self, version="1.0.0"):
        super().__init__("carla")
        self.__version__ = version


class FakeSensorData:
    def __init__(self, frame):
        self.frame = frame


# ---------------------------------------------------------------------------
# Synchronous mode save/restore
# ---------------------------------------------------------------------------


def test_synchronous_mode_applies_inside_and_restores_after():
    world = FakeWorld()
    tm = FakeTM()
    with ca.synchronous_mode(world, 0.05, traffic_manager=tm):
        inner = world.get_settings()
        assert inner.synchronous_mode is True and inner.fixed_delta_seconds == pytest.approx(0.05)
    after = world.get_settings()
    assert after.synchronous_mode is False and after.fixed_delta_seconds == 0.0
    assert tm.sync_calls == [True, False]


def test_settings_restored_after_exception_in_body():
    world = FakeWorld()
    tm = FakeTM()
    with pytest.raises(RuntimeError, match="boom"):
        with ca.synchronous_mode(world, 0.1, traffic_manager=tm):
            raise RuntimeError("boom")
    after = world.get_settings()
    assert after.synchronous_mode is False and after.fixed_delta_seconds == 0.0
    assert tm.sync_calls[-1] is False, "traffic manager must be restored too"


def test_settings_restored_when_applying_new_settings_fails():
    world = FakeWorld(fail_apply=True)
    with pytest.raises(RuntimeError, match="apply failed"):
        with ca.synchronous_mode(world, 0.1):
            pass  # never reached
    # The restore call (apply of the ORIGINAL, non-sync settings) must still have happened.
    assert world.applied[-1] == (False, 0.0)
    assert world.get_settings().synchronous_mode is False


def test_original_settings_are_restored_not_defaults():
    world = FakeWorld()
    world._settings = FakeSettings(False, 0.02)  # a non-default preexisting step
    with ca.synchronous_mode(world, 0.1):
        pass
    assert world.get_settings().fixed_delta_seconds == pytest.approx(0.02)


def test_rejects_non_positive_delta():
    with pytest.raises(ValueError):
        with ca.synchronous_mode(FakeWorld(), 0.0):
            pass


# ---------------------------------------------------------------------------
# Version checks
# ---------------------------------------------------------------------------


def test_version_match_accepted():
    mod = FakeCarlaModule("1.0.0")
    info = ca.check_versions(mod, FakeClient("1.0.0", "1.0.0"), "1.0")
    assert info == {"module": "1.0.0", "client": "1.0.0", "server": "1.0.0"}


def test_server_client_mismatch_refused():
    mod = FakeCarlaModule("0.9.16")
    with pytest.raises(ca.CarlaVersionError, match="server version"):
        ca.check_versions(mod, FakeClient("0.9.16", "0.9.15"), "0.9.16")


def test_module_version_mismatch_refused():
    mod = FakeCarlaModule("0.9.15")
    with pytest.raises(ca.CarlaVersionError, match="module version"):
        ca.check_versions(mod, FakeClient("1.0.0", "1.0.0"), "1.0")


def test_client_version_mismatch_refused():
    mod = FakeCarlaModule("1.0.0")
    with pytest.raises(ca.CarlaVersionError, match="client library"):
        ca.check_versions(mod, FakeClient("0.9.16", "0.9.16"), "1.0")


def test_unsupported_pin_refused():
    with pytest.raises(ca.CarlaVersionError, match="unsupported"):
        ca.check_versions(FakeCarlaModule("2.0.0"), FakeClient("2.0.0", "2.0.0"), "2.0")


def test_prefix_matching_is_patch_level_only():
    assert ca.version_matches("1.0.2", "1.0")
    assert not ca.version_matches("1.00", "1.0")
    assert not ca.version_matches("0.9.160", "0.9.16")
    assert not ca.version_matches(None, "1.0")


def test_carla_config_pin_must_be_supported(tmp_path):
    p = tmp_path / "carla.yaml"
    p.write_text('carla_version: "9.9"\n')
    with pytest.raises(ca.CarlaVersionError):
        ca.load_carla_config(p)


def test_repo_config_has_supported_pin():
    from pathlib import Path

    cfg = ca.load_carla_config(Path(__file__).resolve().parents[1] / "configs" / "carla.yaml")
    assert cfg["carla_version"] in ca.SUPPORTED_CARLA_VERSIONS


# ---------------------------------------------------------------------------
# Frame-gated ticks and bounded queues
# ---------------------------------------------------------------------------


def _filled_queue(name, frames, maxsize=8):
    q = ca.BoundedSensorQueue(name, maxsize=maxsize, put_timeout_s=0.05)
    for f in frames:
        q.callback(FakeSensorData(f))
    return q


def test_tick_with_identical_frame_ids_is_accepted():
    world = FakeWorld(tick_frames=[7])
    queues = {"front": _filled_queue("front", [7]), "rear": _filled_queue("rear", [7])}
    frame, items = ca.collect_synchronized_tick(world, queues, timeout_s=0.1)
    assert frame == 7 and set(items) == {"front", "rear"}
    assert all(int(it.frame) == 7 for it in items.values())


def test_tick_with_frame_id_mismatch_is_rejected():
    world = FakeWorld(tick_frames=[7])
    queues = {"front": _filled_queue("front", [7]), "rear": _filled_queue("rear", [8])}
    with pytest.raises(ca.FrameSyncError):
        ca.collect_synchronized_tick(world, queues, timeout_s=0.1)


def test_stale_frames_are_discarded_before_matching():
    world = FakeWorld(tick_frames=[5])
    queues = {"front": _filled_queue("front", [3, 4, 5])}
    frame, items = ca.collect_synchronized_tick(world, queues, timeout_s=0.1)
    assert frame == 5 and int(items["front"].frame) == 5


def test_future_frame_is_rejected():
    q = _filled_queue("front", [9])
    with pytest.raises(ca.FrameSyncError, match="9"):
        q.get_frame(5, timeout_s=0.05)


def test_missing_sensor_data_times_out():
    q = ca.BoundedSensorQueue("rear", maxsize=2)
    with pytest.raises(ca.CarlaTimeoutError):
        q.get_frame(1, timeout_s=0.01)


def test_queue_overflow_is_recorded_not_silent():
    q = ca.BoundedSensorQueue("front", maxsize=1, put_timeout_s=0.01)
    q.callback(FakeSensorData(1))
    q.callback(FakeSensorData(2))  # no space: must be counted
    assert q.overflows == 1
    with pytest.raises(ca.FrameSyncError, match="overflow"):
        q.get_frame(1, timeout_s=0.05)


def test_all_six_camera_queues_gate_on_same_tick():
    names = ["front", "front_left", "front_right", "rear", "rear_left", "rear_right"]
    world = FakeWorld(tick_frames=[42])
    queues = {n: _filled_queue(n, [41, 42]) for n in names}
    frame, items = ca.collect_synchronized_tick(world, queues, timeout_s=0.1)
    assert frame == 42 and set(items) == set(names)
    assert {int(v.frame) for v in items.values()} == {42}


def test_import_carla_reports_missing_module(monkeypatch):
    monkeypatch.setitem(sys.modules, "carla", None)  # makes `import carla` raise ImportError
    with pytest.raises(ca.CarlaUnavailableError, match="not installed"):
        ca.import_carla()


def test_import_carla_uses_injected_fake(monkeypatch):
    fake = FakeCarlaModule("1.0.0")
    monkeypatch.setitem(sys.modules, "carla", fake)
    assert ca.import_carla() is fake


def test_collect_script_exits_3_without_module(monkeypatch):
    import importlib.util
    from pathlib import Path

    monkeypatch.setitem(sys.modules, "carla", None)
    spec = importlib.util.spec_from_file_location("collect_carla", Path(__file__).resolve().parents[1] / "scripts" / "collect_carla.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main([]) == 3


def test_collect_script_exits_4_on_version_pin_mismatch(monkeypatch):
    import importlib.util
    from pathlib import Path

    class Client:
        def __init__(self, host, port):
            pass

        def set_timeout(self, t):
            pass

        def get_client_version(self):
            return "1.0.0"

        def get_server_version(self):
            return "1.0.0"

    fake = FakeCarlaModule("1.0.0")
    fake.Client = Client
    monkeypatch.setitem(sys.modules, "carla", fake)
    spec = importlib.util.spec_from_file_location("collect_carla2", Path(__file__).resolve().parents[1] / "scripts" / "collect_carla.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--carla-version", "0.9.16"]) == 4


# ---------------------------------------------------------------------------
# Coordinate conversion (UE left-handed, X fwd, Y right, Z up, degrees) -> internal
# ---------------------------------------------------------------------------


def test_position_flips_only_y_and_is_involutive():
    p = np.array([3.0, 2.0, 1.5])
    q = ca.ue_point_to_internal(p)
    np.testing.assert_allclose(q, [3.0, -2.0, 1.5])
    np.testing.assert_allclose(ca.internal_point_to_ue(q), p)


def test_ue_right_maps_to_internal_right():
    # Internal convention: Y is LEFT. A point 1 m to the RIGHT of the car in UE (+Y_ue) must lie at -Y.
    right_ue = np.array([0.0, 1.0, 0.0])
    right_int = ca.ue_point_to_internal(right_ue)
    assert right_int[1] == pytest.approx(-1.0)


def test_yaw_positive_turns_right_in_ue_and_negative_internal():
    # UE yaw +90 faces +Y_ue (the car's right). In internal coordinates that is -Y, i.e. a turn to the right,
    # which in our convention (yaw > 0 turns left) is a NEGATIVE yaw of -90 degrees.
    R = ca.ue_angles_to_internal_rotation(0.0, 90.0, 0.0)
    fwd_int = R[:, 0]
    np.testing.assert_allclose(fwd_int, [0.0, -1.0, 0.0], atol=1e-12)
    yaw, pitch, roll = ypr_from_rotation(R, degrees=True)
    assert yaw == pytest.approx(-90.0, abs=1e-9)


def test_pitch_positive_is_nose_up_in_ue_and_nose_up_internal():
    R = ca.ue_angles_to_internal_rotation(30.0, 0.0, 0.0)
    fwd_int = R[:, 0]
    assert fwd_int[2] == pytest.approx(np.sin(np.radians(30.0)))  # forward goes UP in both frames
    yaw, pitch, roll = ypr_from_rotation(R, degrees=True)
    # Our geometry convention has pitch > 0 = nose DOWN, so the UE +30 nose-up is internal pitch -30.
    assert pitch == pytest.approx(-30.0, abs=1e-9)


def test_converted_rotations_are_proper_for_random_angles():
    rng = np.random.default_rng(0)
    for _ in range(200):
        p, y, r = rng.uniform(-80, 80), rng.uniform(-180, 180), rng.uniform(-60, 60)
        R = ca.ue_angles_to_internal_rotation(p, y, r)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-10)
        assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-10)


def test_frame_change_is_a_reflection():
    # The UE->internal map flips one axis, so as a change of basis it has det -1 (chirality change).
    assert np.linalg.det(ca._M) == pytest.approx(-1.0)


def test_internal_basis_is_right_handed():
    # Internal forward x left = up (right-handed X fwd, Y left, Z up).
    R = ca.ue_angles_to_internal_rotation(12.0, -35.0, 7.0)
    f, l, u = R[:, 0], R[:, 1], R[:, 2]
    np.testing.assert_allclose(np.cross(f, l), u, atol=1e-10)


def test_angle_round_trip():
    rng = np.random.default_rng(1)
    for _ in range(100):
        p, y, r = rng.uniform(-80, 80), rng.uniform(-170, 170), rng.uniform(-60, 60)
        R = ca.ue_angles_to_internal_rotation(p, y, r)
        p2, y2, r2 = ca.internal_rotation_to_ue_angles(R)
        assert p2 == pytest.approx(p, abs=1e-6)
        assert y2 == pytest.approx(y, abs=1e-6)
        assert r2 == pytest.approx(r, abs=1e-6)


def test_transform_round_trip_and_validity():
    T = ca.ue_transform_to_internal([2.0, -1.0, 1.5], pitch_deg=-10.0, yaw_deg=45.0, roll_deg=5.0)
    assert is_se3(T)
    loc, (p, y, r) = ca.internal_transform_to_ue(T)
    np.testing.assert_allclose(loc, [2.0, -1.0, 1.5], atol=1e-12)
    assert (p, y, r) == pytest.approx((-10.0, 45.0, 5.0), abs=1e-6)


def test_carla_bgra_image_becomes_rgb():
    h, w = 2, 3
    bgra = np.zeros((h, w, 4), dtype=np.uint8)
    bgra[..., 0] = 10  # B
    bgra[..., 1] = 20  # G
    bgra[..., 2] = 30  # R
    bgra[..., 3] = 255
    rgb = ca.carla_image_to_rgb(bgra.tobytes(), w, h)
    assert rgb.shape == (h, w, 3)
    assert tuple(rgb[0, 0]) == (30, 20, 10)
    with pytest.raises(ValueError):
        ca.carla_image_to_rgb(b"\x00" * 5, w, h)
