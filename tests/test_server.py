"""Tests for the demo server (REST, WebSocket, oracle separation, backpressure).

Run:  .venv/bin/python -m pytest -q tests/test_server.py

The perception pipeline is replaced by ``FakePipeline`` (builds a valid PerceptionOutput from
contracts.py) and the rendering modules by small numpy fakes, so these tests do not depend on the
perception peer's timing. ``test_real_pipeline_smoke`` runs the real pipeline only when it is
importable and skips with the reason otherwise.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import struct
import time
import types
from pathlib import Path
from typing import Any, List

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from openrealityview.datasets.schema import InferenceFrame  # noqa: E402
from openrealityview.datasets.oracle_schema import OracleTargets  # noqa: E402
from openrealityview.geometry.frames import invert  # noqa: E402
from openrealityview.geometry.projection import K_from_fov, chase_camera_pose  # noqa: E402
from openrealityview.perception.contracts import (  # noqa: E402
    BEV_LAYERS,
    CONTRACT_VERSION,
    PerceptionOutput,
    PointCloud,
    Track,
)
from openrealityview.server.app import create_app  # noqa: E402
from openrealityview.server.session import RenderBackends, Session, load_server_config  # noqa: E402
from openrealityview.server.stream import Outbox, StreamConnection  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SCENE = REPO / "examples" / "fixture" / "scenes" / "scene_0000"
FIXTURE_FRAMES = 20


# ----------------------------------------------------------------------------- fakes


class FakePipeline:
    """Stands in for CameraGeometryPipeline. Records every argument it receives."""

    def __init__(self, rig, bev_spec, config=None):
        self.rig = rig
        self.bev_spec = bev_spec
        self.arg_types: List[str] = []
        self.events: List[Any] = []  # ("process", frame_id) or ("reset",)
        self.resets = 0
        self.mode_override: str | None = None
        self.depth_source_override: str | None = None

    def reset(self) -> None:
        self.resets += 1
        self.events.append(("reset",))

    def process(self, frame):
        self.arg_types.append(type(frame).__name__)
        self.events.append(("process", frame.frame_id))
        out = _make_fake_output(frame, self.rig, self.bev_spec)
        if self.mode_override is not None:
            out = dataclasses.replace(out, mode=self.mode_override)
        if self.depth_source_override is not None:
            out = dataclasses.replace(out, depth_source=self.depth_source_override)
        return out


def _make_fake_output(frame: InferenceFrame, rig, bev_spec) -> PerceptionOutput:
    rows, cols = bev_spec.shape
    xs = bev_spec.x_max - (np.arange(rows) + 0.5) * bev_spec.resolution  # row 0 = front
    ys = bev_spec.y_max - (np.arange(cols) + 0.5) * bev_spec.resolution  # col 0 = left
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    drivable = (np.abs(Y) < 3.75).astype(np.float32)
    # A block that moves with frame_id: the "dynamic" obstacle, current frame only.
    x0 = 8.0 - 0.5 * (frame.frame_id % 20)
    dyn_mask = (np.abs(X - x0) < 2.0) & (np.abs(Y + 2.0) < 1.0)
    static_mask = (np.abs(X - 12.0) < 1.0) & (np.abs(Y - 6.0) < 1.5)
    visible = (np.abs(X) < 20.0) & (np.abs(Y) < 15.0)
    unknown = ~visible
    cam_names = [c.name for c in rig]
    bev = {
        "drivable": drivable,
        "static_occupancy": (static_mask.astype(np.float32) * 0.9),
        "dynamic_occupancy": dyn_mask.astype(np.float32),
        "visibility": visible,
        "confidence": (visible.astype(np.float32) * 0.8),
        "unknown": unknown,
        "age_ms": np.where(visible, 0.0, np.inf).astype(np.float32),
        "source_cameras": np.where(visible, 0b00000111, 0).astype(np.uint8),
    }
    assert set(bev) == set(BEV_LAYERS)
    # Ground points + obstacle points coloured from each camera's mean RGB (input-derived).
    gx, gy = np.meshgrid(np.linspace(-20, 20, 80), np.linspace(-12, 12, 50), indexing="ij")
    ground = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], axis=1).astype(np.float32)
    obst = np.stack([np.full(40, x0), np.full(40, -2.0) + np.linspace(-0.8, 0.8, 40),
                     np.linspace(0.2, 1.5, 40)], axis=1).astype(np.float32)
    pts = np.vstack([ground, obst])
    kind = np.concatenate([np.zeros(len(ground), np.uint8), np.ones(len(obst), np.uint8)])
    cam_idx = (np.arange(len(pts)) % len(cam_names)).astype(np.uint8)
    means = np.array([frame.images[n].reshape(-1, 3).mean(axis=0) for n in cam_names], dtype=np.float32)
    colors = np.clip(means[cam_idx], 0, 255).astype(np.uint8)
    points = PointCloud(points_ego=pts, colors=colors, camera_index=cam_idx,
                        confidence=np.full(len(pts), 0.8, np.float32), kind=kind)
    tracks = [Track(track_id=7, center_ego=(float(x0), -2.0, 0.8), velocity_ego=(-0.5, 0.0),
                    extent_m=(4.5, 1.8, 1.5), yaw_ego=0.0, confidence=0.7, age_frames=3,
                    is_dynamic=True, source_cameras=["front"])]
    depth = {n: np.full((36, 64), np.nan, np.float32) for n in cam_names}
    return PerceptionOutput(
        contract_version=CONTRACT_VERSION, mode="CAMERA_GEOMETRY", frame_id=frame.frame_id,
        sim_time_s=frame.timestamp.sim_time_s, T_world_ego=frame.ego.T_world_ego.matrix(),
        camera_names=cam_names, bev=bev, tracks=tracks, points=points, depth=depth,
        depth_source="fake_test_depth", timings_ms={"fake_total": 0.5},
        notes=["FAKE_PIPELINE_TEST_ONLY"],
    )


@dataclasses.dataclass
class FakeVCP:
    yaw_deg: float = 0.0
    pitch_deg: float = 35.0
    height_m: float = 7.0
    follow_distance_m: float = 12.0
    fov_h_deg: float = 70.0
    width: int = 512
    height: int = 288


def _fake_virtual_camera_from_params(p: FakeVCP, T_world_ego):
    T_wv = chase_camera_pose(np.asarray(T_world_ego, float), yaw_deg=p.yaw_deg, pitch_deg=p.pitch_deg,
                             height_m=p.height_m, follow_distance_m=p.follow_distance_m)
    return T_wv, K_from_fov(p.width, p.height, p.fov_h_deg)


class _FakeGeomResult:
    def __init__(self, rgb, coverage, latency):
        self.rgb = rgb
        self.hit_mask = rgb.sum(axis=2) > 0
        self.depth = None
        self.coverage_ratio = coverage
        self.latency_ms = latency
        self.label = "CAMERA_GEOMETRY (fake z-buffer test renderer)"


def _fake_render_geometry_view(output, params, radius=1):
    """Pinhole z-buffer splat of output.points: enough to make views change with pose."""
    import time

    t0 = time.perf_counter()
    T_wv, K = _fake_virtual_camera_from_params(params, output.T_world_ego)
    P = np.asarray(output.points.points_ego, float)
    Pw = P @ output.T_world_ego[:3, :3].T + output.T_world_ego[:3, 3]
    Pc = Pw @ invert(T_wv)[:3, :3].T + invert(T_wv)[:3, 3]
    z = Pc[:, 2]
    ok = z > 0.1
    u = np.round(K[0, 0] * Pc[ok, 0] / z[ok] + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * Pc[ok, 1] / z[ok] + K[1, 2]).astype(int)
    col = output.points.colors[ok]
    inb = (u >= 0) & (u < params.width) & (v >= 0) & (v < params.height)
    rgb = np.zeros((params.height, params.width, 3), np.uint8)
    order = np.argsort(-z[ok][inb])  # far first, near last -> nearest wins
    rgb[v[inb][order], u[inb][order]] = col[inb][order]
    cov = float(np.mean(rgb.sum(axis=2) > 0))
    return _FakeGeomResult(rgb, cov, (time.perf_counter() - t0) * 1e3)


FAKE_BACKENDS = RenderBackends(
    geometry_view=types.SimpleNamespace(render_geometry_view=_fake_render_geometry_view),
    virtual_camera=types.SimpleNamespace(VirtualCameraParams=FakeVCP,
                                         virtual_camera_from_params=_fake_virtual_camera_from_params),
)

POSES = [
    "yaw_deg=0&pitch=35&height=7&dist=12&fov=70",
    "yaw=60&pitch=35&height=7&dist=12&fov=70",
    "yaw=0&pitch=60&height=9&dist=20&fov=70",
    "yaw=150&pitch=20&height=6&dist=8&fov=70",
]


def _cfg(**kw):
    base = dict(source="replay", data_dir=str(SCENE), precompute=True)
    base.update(kw)
    return load_server_config(None, **base)


def _app(tmp_path: Path, pipeline=FakePipeline, backends=FAKE_BACKENDS, **kw):
    cfg = _cfg(**kw)
    holder = {}

    def factory(**k):
        p = pipeline(**k)
        holder.setdefault("pipelines", []).append(p)
        return p

    app = create_app(cfg, pipeline_factory=factory, backends=backends,
                     frontend_dist=tmp_path / "no_dist")
    return app, holder


def _pipe(holder) -> FakePipeline:
    return holder["pipelines"][0]


def _img_mean_abs_diff(a: bytes, b: bytes) -> float:
    """Mean absolute difference of per-image standardized luma (contrast-invariant structure change).

    Raw RGB differences are dominated by overall contrast; the NEURAL_UNTRAINED output is
    intentionally low-contrast, so the test compares structure, not brightness.
    """
    def std_luma(buf: bytes) -> np.ndarray:
        g = cv2.cvtColor(cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY)
        g = g.astype(float)
        return (g - g.mean()) / (g.std() + 1e-6)

    A, B = std_luma(a), std_luma(b)
    assert A.shape == B.shape
    return float(np.mean(np.abs(A - B)))


def _next_ws(ws):
    msg = ws.receive()
    if msg.get("text") is not None:
        return "text", msg["text"]
    return "bytes", msg["bytes"]


def _recv_text_until(ws, pred, limit: int = 200) -> dict:
    for _ in range(limit):
        kind, payload = _next_ws(ws)
        if kind != "text":
            continue
        data = json.loads(payload)
        if pred(data):
            return data
    raise AssertionError("expected WebSocket message not received")


# ----------------------------------------------------------------------------- REST: status / scene / camera


def test_status_and_scene_schema_versions(tmp_path):
    app, holder = _app(tmp_path)
    with TestClient(app) as c:
        st = c.get("/api/v1/status")
        assert st.status_code == 200
        body = st.json()
        assert body["api_version"] == "1.0"
        assert body["source"] == "replay"
        assert body["is_synthetic_fixture"] is True
        assert body["data_label"] == "SYNTHETIC_FIXTURE"
        assert {"SYNTHETIC_FIXTURE", "CAMERA_GEOMETRY", "NEURAL_UNTRAINED", "ORACLE_DEBUG"} <= set(body["mode_labels"])
        assert body["contract_version"] == CONTRACT_VERSION
        assert "pipeline" in body and "measurements" in body and "ws" in body

        sc = c.get("/api/v1/scene")
        assert sc.status_code == 200
        s = sc.json()
        assert s["api_version"] == "1.0"
        assert s["frame_count"] == FIXTURE_FRAMES
        assert len(s["frame_ids"]) == FIXTURE_FRAMES
        assert s["is_synthetic_fixture"] is True
        assert set(s["camera_names"]) == {"front", "front_left", "front_right", "rear", "rear_left", "rear_right"}
        assert all(cam["calibration_status"] == "ok" for cam in s["cameras"])
        assert s["metadata"]["is_synthetic_fixture"] is True
        assert s["axis_convention"].startswith("ego:")


def test_camera_jpg_decodes_640x360(tmp_path):
    app, _ = _app(tmp_path)
    with TestClient(app) as c:
        r = c.get("/api/v1/frames/0/camera/front.jpg")
        assert r.status_code == 200
        assert r.headers["content-type"] == "image/jpeg"
        img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
        assert img is not None and img.shape == (360, 640, 3)
        assert c.get("/api/v1/frames/0/camera/nope.jpg").status_code == 404
        assert c.get(f"/api/v1/frames/{FIXTURE_FRAMES}/camera/front.jpg").status_code == 404


def test_frame_event_all_six_cameras_same_frame_id(tmp_path):
    app, _ = _app(tmp_path)
    with TestClient(app) as c:
        rest = c.get("/api/v1/frames/3").json()
        assert rest["camera_frame_ids"] and set(rest["camera_frame_ids"].values()) == {3}
        assert rest["all_cameras_same_frame_id"] is True
        with c.websocket_connect("/api/v1/stream") as ws:
            hello = json.loads(ws.receive_text())
            assert hello["type"] == "hello" and hello["api_version"] == "1.0"
            ev = _recv_text_until(ws, lambda d: d.get("type") == "frame")
        assert ev["api_version"] == "1.0"
        ids = {name: info["frame_id"] for name, info in ev["cameras"].items()}
        assert len(ids) == 6
        assert len(set(ids.values())) == 1
        assert set(ids.values()) == {ev["frame_id"]}
        assert ev["all_cameras_same_frame_id"] is True
        assert ev["max_capture_skew_s"] <= 0.005
        assert ev["output_state"] == "READY"


# ----------------------------------------------------------------------------- views (AC07)


def test_neural_view_differs_across_poses(tmp_path):
    app, _ = _app(tmp_path)
    with TestClient(app) as c:
        bodies = []
        for q in POSES:
            r = c.get(f"/api/v1/frames/0/view.jpg?mode=NEURAL_UNTRAINED&{q}")
            assert r.status_code == 200, r.text
            assert r.headers["x-orv-mode"] == "NEURAL_UNTRAINED"
            assert "untrained" in r.headers["x-orv-label"].lower()
            bodies.append(r.content)
    diffs = [_img_mean_abs_diff(bodies[0], b) for b in bodies[1:]]
    assert min(diffs) > 0.2, diffs
    img = cv2.imdecode(np.frombuffer(bodies[0], np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (288, 512, 3)


def test_geometry_view_differs_across_poses(tmp_path):
    app, _ = _app(tmp_path)
    with TestClient(app) as c:
        bodies = []
        for q in POSES:
            r = c.get(f"/api/v1/frames/0/view.jpg?mode=CAMERA_GEOMETRY&{q}")
            assert r.status_code == 200, r.text
            assert r.headers["x-orv-mode"] == "CAMERA_GEOMETRY"
            bodies.append(r.content)
    diffs = [_img_mean_abs_diff(bodies[0], b) for b in bodies[1:]]
    assert min(diffs) > 0.2, diffs


def test_view_rejects_oracle_mode_and_bad_params(tmp_path):
    app, _ = _app(tmp_path)
    with TestClient(app) as c:
        r = c.get("/api/v1/frames/0/view.jpg?mode=ORACLE_DEBUG")
        assert r.status_code == 400
        assert "oracle" in json.dumps(r.json()).lower()
        assert c.get("/api/v1/frames/0/view.jpg?pitch=95").status_code == 422
        assert c.get("/api/v1/frames/0/view.jpg?height=50").status_code == 422
        assert c.get("/api/v1/frames/99/view.jpg").status_code == 404


def test_geometry_json_bev_points_contract(tmp_path):
    app, _ = _app(tmp_path)
    with TestClient(app) as c:
        g = c.get("/api/v1/frames/2/geometry.json")
        assert g.status_code == 200
        gj = g.json()
        assert gj["mode"] == "CAMERA_GEOMETRY" and gj["api_version"] == "1.0"
        assert gj["depth_source"] == "fake_test_depth"
        assert gj["tracks"][0]["track_id"] == 7 and gj["tracks"][0]["is_dynamic"] is True
        assert 0.0 <= gj["coverage"]["unknown_ratio"] <= 1.0
        assert "bev_spec" in gj and gj["bev_spec"]["resolution"] == 0.25

        for layer in ("drivable", "dynamic_occupancy", "unknown", "age_ms", "source_cameras", "composite"):
            r = c.get(f"/api/v1/frames/2/bev.png?layer={layer}")
            assert r.status_code == 200, layer
            img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_UNCHANGED)
            assert img.shape[:2] == (240, 160), layer
        assert c.get("/api/v1/frames/2/bev.png?layer=bogus").status_code == 400

        p = c.get("/api/v1/frames/2/points.bin?max_points=1000")
        assert p.status_code == 200
        blob = p.content
        magic, ver, hdr, n, fid, t, n_total, mp, _res = struct.unpack("<4sHHIIfIII", blob[:32])
        assert magic == b"ORVP" and ver == 1 and hdr == 32
        assert fid == 2 and n <= 1000 and n_total >= n
        assert len(blob) == 32 + n * 12 + n * 3 + n


# ----------------------------------------------------------------------------- oracle separation


def test_oracle_endpoints_stamped_and_absent_from_camera_outputs(tmp_path):
    app, _ = _app(tmp_path)
    with TestClient(app) as c:
        st = c.get("/api/v1/oracle/status").json()
        assert st["mode"] == "ORACLE_DEBUG" and st["not_camera_only"] is True and st["available"] is True

        acts = c.get("/api/v1/oracle/frames/0/actors")
        assert acts.status_code == 200
        a = acts.json()
        assert a["mode"] == "ORACLE_DEBUG" and a["not_camera_only"] is True
        assert acts.headers["x-orv-mode"] == "ORACLE_DEBUG"
        assert len(a["actors"]) > 0

        listing = c.get("/api/v1/oracle/frames/0/teacher").json()
        assert listing["mode"] == "ORACLE_DEBUG" and len(listing["poses"]) >= 1

        jpg = c.get("/api/v1/oracle/frames/0/teacher.jpg")
        assert jpg.status_code == 200 and jpg.headers["x-orv-mode"] == "ORACLE_DEBUG"
        timg = cv2.imdecode(np.frombuffer(jpg.content, np.uint8), cv2.IMREAD_COLOR)
        assert timg.shape[:2] == (288, 512)
        assert c.get("/api/v1/oracle/frames/0/teacher.jpg?pose=nope").status_code == 404

        # Camera-only endpoints never carry the oracle stamp and never carry actor data.
        g = c.get("/api/v1/frames/0/geometry.json")
        assert "ORACLE" not in g.text and "actor" not in g.text.lower()
        assert g.json()["mode"] == "CAMERA_GEOMETRY"
        v = c.get("/api/v1/frames/0/view.jpg?mode=CAMERA_GEOMETRY")
        assert v.headers["x-orv-mode"] == "CAMERA_GEOMETRY"
        with c.websocket_connect("/api/v1/stream") as ws:
            ws.receive_text()  # hello
            ev = _recv_text_until(ws, lambda d: d.get("type") == "frame")
            assert "ORACLE" not in json.dumps(ev) and "actor" not in json.dumps(ev).lower()


def test_pipeline_never_receives_oracle_targets(tmp_path):
    app, holder = _app(tmp_path)
    with TestClient(app) as c:
        c.get("/api/v1/frames/19/geometry.json")  # forces full causal pass
        pipe = _pipe(holder)
        assert pipe.arg_types, "pipeline was never called"
        assert set(pipe.arg_types) == {"InferenceFrame"}
        assert "OracleTargets" not in pipe.arg_types


def test_synthetic_oracle_routed_to_sink_not_pipeline(tmp_path):
    """Synthetic source: the simulator pair is split; only the InferenceFrame reaches the pipeline."""
    app, holder = _app(tmp_path, source="synthetic", data_dir=None, frame_count=2)
    with TestClient(app) as c:
        assert c.get("/api/v1/status").json()["source"] == "synthetic"
        g = c.get("/api/v1/frames/1/geometry.json")
        assert g.status_code == 200, g.text
        pipe = _pipe(holder)
        assert set(pipe.arg_types) == {"InferenceFrame"}
        a = c.get("/api/v1/oracle/frames/1/actors")
        assert a.status_code == 200 and a.json()["mode"] == "ORACLE_DEBUG"
        t = c.get("/api/v1/oracle/frames/1/teacher.jpg")
        assert t.status_code == 200
        cam = c.get("/api/v1/scene").json()
        assert cam["is_synthetic_fixture"] is True and cam["data_label"] == "SYNTHETIC_FIXTURE"


def test_pipeline_refuses_non_camera_geometry_output(tmp_path):
    def factory(**k):
        p = FakePipeline(**k)
        p.mode_override = "ORACLE_DEBUG"
        return p

    app2 = create_app(_cfg(), pipeline_factory=factory, backends=FAKE_BACKENDS,
                      frontend_dist=tmp_path / "x")
    with TestClient(app2) as c2:
        r = c2.get("/api/v1/frames/0/geometry.json")
        assert r.status_code == 503
        assert "refusing" in r.json()["message"]
        assert c2.get("/api/v1/frames/0/camera/front.jpg").status_code == 200  # inference input still served


def test_pipeline_unavailable_is_explicit(tmp_path):
    def missing(**k):
        raise ImportError("No module named 'openrealityview.perception.pipeline' (test)")

    app = create_app(_cfg(), pipeline_factory=missing, backends=FAKE_BACKENDS, frontend_dist=tmp_path / "x")
    with TestClient(app) as c:
        assert c.get("/api/v1/frames/0/geometry.json").status_code == 503
        assert c.get("/api/v1/frames/0/view.jpg?mode=NEURAL_UNTRAINED").status_code == 503
        r = c.get("/api/v1/frames/0/camera/front.jpg")
        assert r.status_code == 200
        st = c.get("/api/v1/status").json()
        assert st["pipeline"]["state"] == "UNAVAILABLE"
        assert "not importable" in st["pipeline"]["reason"]
        with c.websocket_connect("/api/v1/stream") as ws:
            ws.receive_text()
            ev = _recv_text_until(ws, lambda d: d.get("type") == "frame")
            assert ev["output_state"] == "UNAVAILABLE"


# ----------------------------------------------------------------------------- causal runner / caches


def test_causal_sequential_processing_and_replay_after_eviction(tmp_path):
    app, holder = _app(tmp_path, cache_outputs=3)
    session = app.state.session
    with TestClient(app) as c:
        assert session.wait_precompute(timeout=60)
        pipe = _pipe(holder)
        processed = [e[1] for e in pipe.events if e[0] == "process"]
        assert processed == list(range(FIXTURE_FRAMES)), "precompute must be one sequential causal pass"
        assert pipe.resets == 0
        assert c.get("/api/v1/status").json()["measurements"]["frames_ready"] <= 3  # bounded cache
        # Frame 5 was evicted (cache holds the last 3): runner must reset and replay 0..5.
        before = len(pipe.events)
        assert c.get("/api/v1/frames/5/geometry.json").status_code == 200
        tail = pipe.events[before:]
        assert tail[0] == ("reset",)
        assert [e[1] for e in tail if e[0] == "process"] == list(range(6))


def test_loop_wrap_resets_pipeline(tmp_path):
    app, holder = _app(tmp_path)
    session = app.state.session
    with TestClient(app):
        session.wait_precompute(timeout=60)
        pipe = _pipe(holder)
        before = pipe.resets
        session.on_loop_wrap()
        assert pipe.resets == before + 1


# ----------------------------------------------------------------------------- WebSocket control and binary


def test_ws_control_roundtrip_and_errors(tmp_path):
    app, _ = _app(tmp_path)
    with TestClient(app) as c, c.websocket_connect("/api/v1/stream") as ws:
        ws.receive_text()  # hello
        ws.send_text(json.dumps({"type": "pause", "ref": "p1"}))
        ack = _recv_text_until(ws, lambda d: d.get("type") == "ack" and d.get("ref") == "p1")
        assert ack["state"]["playing"] is False and ack["api_version"] == "1.0"

        ws.send_text(json.dumps({"type": "seek", "index": 7, "ref": "s1"}))
        ack = _recv_text_until(ws, lambda d: d.get("type") == "ack" and d.get("ref") == "s1")
        assert ack["state"]["index"] == 7
        ev = _recv_text_until(ws, lambda d: d.get("type") == "frame" and d.get("index") == 7)
        assert ev["frame_id"] == 7

        ws.send_text(json.dumps({"type": "speed", "value": 2.0, "ref": "v"}))
        _recv_text_until(ws, lambda d: d.get("type") == "ack" and d.get("ref") == "v")
        ws.send_text(json.dumps({"type": "play", "ref": "pl"}))
        ack = _recv_text_until(ws, lambda d: d.get("type") == "ack" and d.get("ref") == "pl")
        assert ack["state"]["playing"] is True and ack["state"]["speed"] == 2.0

        ws.send_text(json.dumps({"type": "view", "mode": "NEURAL_UNTRAINED", "ref": "vw",
                                 "view": {"yaw_deg": 30, "pitch_deg": 40, "height_m": 8,
                                          "follow_distance_m": 10, "fov_h_deg": 70}}))
        ack = _recv_text_until(ws, lambda d: d.get("type") == "ack" and d.get("ref") == "vw")
        assert ack["state"]["mode"] == "NEURAL_UNTRAINED"

        ws.send_text("{not json")
        err = _recv_text_until(ws, lambda d: d.get("type") == "error")
        assert err["code"] == "bad_json"
        ws.send_text(json.dumps({"type": "speed", "value": 99}))
        err = _recv_text_until(ws, lambda d: d.get("type") == "error")
        assert err["code"] == "invalid_message"
        ws.send_text(json.dumps({"type": "view", "mode": "ORACLE_DEBUG", "view": {}}))
        err = _recv_text_until(ws, lambda d: d.get("type") == "error")
        assert err["code"] == "invalid_message"  # oracle is never a WebSocket mode
        ws.send_text(json.dumps({"type": "seek", "index": 999}))
        err = _recv_text_until(ws, lambda d: d.get("type") == "error")
        assert err["code"] == "index_out_of_range"
        ws.send_text(json.dumps({"type": "ping", "ref": "pg"}))
        _recv_text_until(ws, lambda d: d.get("type") == "ack" and d.get("ref") == "pg")


def test_ws_binary_view_pairs_with_json_event(tmp_path):
    app, _ = _app(tmp_path)
    with TestClient(app) as c, c.websocket_connect("/api/v1/stream") as ws:
        ws.receive_text()
        ws.send_text(json.dumps({"type": "pause", "ref": "p"}))
        _recv_text_until(ws, lambda d: d.get("type") == "ack" and d.get("ref") == "p")
        ws.send_text(json.dumps({"type": "subscribe", "binary": ["view"], "ref": "sub"}))
        _recv_text_until(ws, lambda d: d.get("type") == "ack" and d.get("ref") == "sub")
        ws.send_text(json.dumps({"type": "seek", "index": 4}))
        found = None
        meta = None
        for _ in range(200):
            kind, payload = _next_ws(ws)
            if kind == "text":
                data = json.loads(payload)
                if data.get("type") == "view":
                    meta = data
            else:
                if payload[:4] == b"ORVB" and payload[4] == 1 and meta is not None:
                    assert struct.unpack("<I", payload[8:12])[0] == meta["seq"]
                    assert struct.unpack("<I", payload[12:16])[0] == 4
                    found = (meta, payload[16:])
                    break
        assert found is not None, "no binary view pushed"
        meta, jpg = found
        assert meta["mode"] == "CAMERA_GEOMETRY" and meta["index"] == 4
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        assert img.shape == (288, 512, 3)


def test_ws_disconnect_is_clean(tmp_path):
    app, _ = _app(tmp_path)
    with TestClient(app) as c:
        with c.websocket_connect("/api/v1/stream") as ws:
            ws.receive_text()
        # Server-side cleanup runs asynchronously after the client leaves: poll briefly.
        conns = None
        for _ in range(100):
            conns = c.get("/api/v1/status").json()["ws"]["connections"]
            if conns == 0:
                break
            time.sleep(0.05)
        assert conns == 0


def test_outbox_bounded_latest_wins():
    async def run():
        box = Outbox(ctrl_max=4, frame_max=2, binary_max=2)
        for i in range(100):
            box.put_frame(json.dumps({"i": i}))
        assert box.sizes()["frame"] == 2
        assert box.dropped["frame"] == 98
        kind, payload = await box.next()
        assert kind == "frame" and json.loads(payload)["i"] == 98  # newest survives
        for i in range(10):
            box.put_binary(("bin", bytes([i])))
        assert box.sizes()["binary"] == 2 and box.dropped["binary"] == 8

    asyncio.run(run())


BACKPRESSURE_FPS = 400.0          # producer (playback loop) requested rate
BACKPRESSURE_CONSUMER_S = 0.2     # slow consumer: time per sent message
BACKPRESSURE_MIN_WINDOW_S = 1.5   # minimum observation window, as the original fixed window
BACKPRESSURE_DEADLINE_S = 30.0    # upper bound: a run that never drops fails, it does not hang


def run_backpressure_scenario(*, send_delay_s: float = BACKPRESSURE_CONSUMER_S, producer_stall_s: float = 0.0,
                              min_window_s: float = BACKPRESSURE_MIN_WINDOW_S,
                              deadline_s: float = BACKPRESSURE_DEADLINE_S) -> dict:
    """Slow consumer (``send_delay_s`` per message) against the real playback loop of one connection.

    The observation ends when, after at least ``min_window_s``, at least one frame drop and at least one
    send have been seen, or when ``deadline_s`` passes. The producer only advances as fast as its
    ``frame_event`` calls complete, which depends on host load, so the end condition is the observed
    state and not a fixed wall-clock window. The connection is then cancelled as a client disconnect
    would cancel it, and the counters are returned for the caller to assert on.

    ``producer_stall_s`` (test / stress hook) blocks the FIRST ``frame_event`` call, modelling a slow
    cold start of the producer thread.
    """
    cfg = _cfg(playback_fps=BACKPRESSURE_FPS, stream_frame_queue=2, stream_binary_queue=2, precompute=False)
    session = Session(cfg, pipeline_factory=FakePipeline, backends=FAKE_BACKENDS)
    producer = {"calls": 0}
    orig_frame_event = session.frame_event

    def frame_event(*args, **kwargs):
        producer["calls"] += 1
        if producer["calls"] == 1 and producer_stall_s > 0:
            time.sleep(producer_stall_s)
        return orig_frame_event(*args, **kwargs)

    session.frame_event = frame_event
    sent: List[str] = []
    max_lane = {"frame": 0}
    timing = {"window_s": None}

    async def slow_send_text(text: str) -> None:
        await asyncio.sleep(send_delay_s)
        sent.append(text)

    async def slow_send_bytes(data: bytes) -> None:
        await asyncio.sleep(send_delay_s)

    async def never_recv():
        await asyncio.Event().wait()  # client stays connected but sends nothing
        return None

    conn = StreamConnection(session, slow_send_text, slow_send_bytes, never_recv)

    async def run():
        loop = asyncio.get_running_loop()
        task = asyncio.ensure_future(conn.serve())
        t_start = loop.time()
        try:
            while not task.done():
                max_lane["frame"] = max(max_lane["frame"], conn.outbox.sizes()["frame"])
                elapsed = loop.time() - t_start
                if elapsed >= min_window_s and conn.dropped_frame_events > 0 and sent:
                    break
                if elapsed >= deadline_s:
                    break
                await asyncio.sleep(0.005)
            timing["window_s"] = round(loop.time() - t_start, 3)
        finally:
            task.cancel()  # same path as a client disconnect; serve() decrements the connection counter
            await asyncio.wait([task], timeout=10.0)

    asyncio.run(run())
    return {
        "dropped_frame_events": conn.dropped_frame_events,
        "session_frame_events_dropped": session.ws.frame_events_dropped,
        "sent": len(sent),
        "max_lane_frame": max_lane["frame"],
        "connections": session.ws.connections,
        "frame_events_sent": conn.frame_events_sent,
        "producer_calls": producer["calls"],
        "window_s": timing["window_s"],
    }


def test_backpressure_slow_consumer_drops_and_stays_bounded():
    """Slow consumer + fast producer: drops are counted, lanes never exceed their bound, and the
    connection is cleaned up. The observation is driven by the observed state (see
    run_backpressure_scenario), not by a fixed 1.5 s wall window, so host load delays the run rather
    than failing it. The assertions are the same as before."""
    r = run_backpressure_scenario()
    ctx = f"observed={r}"
    assert r["dropped_frame_events"] > 0, "slow consumer must cause counted drops; " + ctx
    assert r["session_frame_events_dropped"] >= r["dropped_frame_events"], ctx
    assert r["max_lane_frame"] <= 2, "frame lane must stay bounded; " + ctx
    assert r["sent"] >= 1, ctx
    assert r["connections"] == 0, ctx


# ----------------------------------------------------------------------------- frontend serving


def test_trusted_host_blocks_rebinding_names(tmp_path):
    app = create_app(_cfg(), pipeline_factory=FakePipeline, backends=FAKE_BACKENDS,
                     frontend_dist=tmp_path / "x", trusted_hosts=["127.0.0.1", "localhost"])
    with TestClient(app, base_url="http://127.0.0.1") as ok:
        assert ok.get("/api/v1/status").status_code == 200
    with TestClient(app, base_url="http://evil.example") as bad:
        assert bad.get("/api/v1/status").status_code == 400


def test_frontend_missing_message_and_api_still_served(tmp_path):
    app, _ = _app(tmp_path)
    with TestClient(app) as c:
        r = c.get("/")
        assert r.status_code == 503
        assert "npm run build" in r.text
        assert c.get("/api/v1/status").status_code == 200
        assert c.get("/api/v1/unknown").status_code == 404


def test_frontend_dist_served_when_present(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<!doctype html><title>ORV-TEST-PAGE</title>", encoding="utf-8")
    cfg = _cfg()
    app = create_app(cfg, pipeline_factory=FakePipeline, backends=FAKE_BACKENDS, frontend_dist=dist)
    with TestClient(app) as c:
        r = c.get("/")
        assert r.status_code == 200 and "ORV-TEST-PAGE" in r.text
        assert c.get("/api/v1/status").status_code == 200


# ----------------------------------------------------------------------------- real pipeline smoke


def _real_pipeline_available() -> tuple[bool, str]:
    try:
        from openrealityview.perception.pipeline import CameraGeometryPipeline  # noqa: F401
    except ImportError as exc:
        return False, f"openrealityview.perception.pipeline not importable yet: {exc}"
    return True, ""


@pytest.mark.skipif(not _real_pipeline_available()[0], reason=_real_pipeline_available()[1] or "n/a")
def test_real_pipeline_smoke(tmp_path):
    """Runs the real CAMERA_GEOMETRY pipeline on 3 replay frames when it is importable."""
    cfg = _cfg(precompute=False)
    app = create_app(cfg, frontend_dist=tmp_path / "x")
    with TestClient(app) as c:
        for i in range(3):
            r = c.get(f"/api/v1/frames/{i}/geometry.json")
            assert r.status_code == 200, r.text
            assert r.json()["mode"] == "CAMERA_GEOMETRY"
        assert c.get("/api/v1/frames/2/points.bin").status_code == 200


def _real_geometry_available() -> tuple[bool, str]:
    try:
        from openrealityview.rendering import geometry_view  # noqa: F401
        from openrealityview.rendering import virtual_camera  # noqa: F401
    except ImportError as exc:
        return False, f"rendering.geometry_view / virtual_camera not importable yet: {exc}"
    return True, ""


@pytest.mark.skipif(not (_real_pipeline_available()[0] and _real_geometry_available()[0]),
                    reason=(_real_pipeline_available()[1] or _real_geometry_available()[1] or "n/a"))
def test_real_geometry_view_changes_with_pose(tmp_path):
    """Real pipeline + real z-buffer renderer: CAMERA_GEOMETRY views must change across virtual poses (AC07)."""
    app = create_app(_cfg(precompute=False), frontend_dist=tmp_path / "x")
    bodies = []
    with TestClient(app) as c:
        for q in POSES:
            r = c.get(f"/api/v1/frames/3/view.jpg?mode=CAMERA_GEOMETRY&{q}")
            assert r.status_code == 200, r.text
            assert r.headers["x-orv-mode"] == "CAMERA_GEOMETRY"
            bodies.append(r.content)
    diffs = [_img_mean_abs_diff(bodies[0], b) for b in bodies[1:]]
    assert min(diffs) > 0.2, diffs


def test_real_pipeline_module_present_or_reported():
    """Documents the real pipeline state in the test log without failing the suite."""
    ok, reason = _real_pipeline_available()
    print("real perception pipeline:", "PRESENT" if ok else f"ABSENT ({reason})")
