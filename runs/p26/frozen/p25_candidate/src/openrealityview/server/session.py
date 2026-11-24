"""Server session: data sources, causal CAMERA_GEOMETRY runner, bounded caches, view rendering.

Dataflow
    source (synthetic simulator | replay loader)
        -> InferenceFrame  ----------------------------> CameraGeometryPipeline.process(frame)
        -> (ORACLE half, synthetic only) -> oracle_sink -> oracle store (oracle_routes.py)
    PerceptionOutput --> geometry.json / points.bin / bev.png  (CAMERA_GEOMETRY)
                    --> render_geometry_view(...)              (CAMERA_GEOMETRY view)
                    --> NeuralRenderer.render(bev features)    (NEURAL_UNTRAINED view)

Rules enforced here
* The pipeline only ever receives ``InferenceFrame`` objects. The ``oracle_sink`` receives the
  oracle half and nothing else; the oracle object is never stored in the frame cache.
* Pipeline calls are CAUSAL and SEQUENTIAL. The runner processes frames in index order from the
  last reset. A cache miss for index ``k`` when the pipeline is not positioned at ``k-1``
  resets the pipeline and replays ``0..k`` (outputs are cached on the way). Playback loop wrap
  calls :meth:`Session.on_loop_wrap` which resets the pipeline.
* Caches are bounded (LRU). A cache eviction never changes an output: recomputation is
  deterministic because the runner is causal.
* A pipeline output whose ``mode`` is not ``CAMERA_GEOMETRY`` is refused (``PipelineContractError``).
"""

from __future__ import annotations

import collections
import dataclasses
import math
import struct
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..datasets.schema import (
    SCHEMA_VERSION,
    InferenceFrame,
    RigCalibration,
    ViewMode,
    rig_calibration_from_params,
)
from ..geometry.calibration import RigParams, load_rig
from ..geometry.warp import BevGridSpec
from ..perception.contracts import BEV_LAYERS, CONTRACT_VERSION, PerceptionOutput
from .schemas import (
    POINTS_HEADER_BYTES,
    POINTS_MAGIC,
    SERVER_VERSION,
    CameraCalibrationStatus,
    CameraFrameInfo,
    CoverageOut,
    FrameEvent,
    GeometryResponse,
    Measurements,
    PipelineStatus,
    SceneResponse,
    StatusResponse,
    TrackOut,
    ViewParams,
    WsStats,
)

__all__ = [
    "REPO_ROOT",
    "ServerConfig",
    "load_server_config",
    "ReplaySource",
    "SyntheticSource",
    "PipelineUnavailable",
    "PipelineContractError",
    "ViewUnavailable",
    "RenderBackends",
    "Session",
    "WsCounters",
    "VIEW_W",
    "VIEW_H",
    "NEURAL_FEATURE_CHANNELS",
    "mode_label",
]

REPO_ROOT = Path(__file__).resolve().parents[3]
VIEW_W, VIEW_H = 512, 288
#: Channel order of the NEURAL_UNTRAINED feature stack. Remaining channels up to the renderer's
#: channel count are zero-padded.
NEURAL_FEATURE_CHANNELS: Tuple[str, ...] = (
    "drivable",
    "static_occupancy",
    "dynamic_occupancy",
    "confidence",
    "visibility",
    "unknown",
    "age_norm",
    "source_camera_fraction",
)
#: Images/PNG layers the BEV endpoint accepts.
BEV_IMAGE_LAYERS: Tuple[str, ...] = tuple(BEV_LAYERS.keys()) + ("composite",)
_AGE_FULL_SCALE_MS = 5000.0


class PipelineUnavailable(RuntimeError):
    """The perception pipeline could not be constructed (e.g. module missing)."""


class PipelineContractError(RuntimeError):
    """The pipeline returned something that violates the PerceptionOutput contract."""


class ViewUnavailable(RuntimeError):
    """A requested view backend is not importable or not configured."""


def mode_label(mode: str) -> str:
    labels = {
        "CAMERA_GEOMETRY": "CAMERA_GEOMETRY: camera RGB + estimated depth + calibration + ego pose only.",
        "NEURAL_UNTRAINED": (
            "NEURAL_UNTRAINED: random untrained weights. Not a learned renderer and not evidence of the scene."
        ),
        "ORACLE_DEBUG": "ORACLE_DEBUG: simulator ground truth. NOT CAMERA-ONLY. Not eligible for camera-only claims.",
    }
    return labels.get(mode, mode)


# --------------------------------------------------------------------------- configuration


@dataclass
class ServerConfig:
    source: str = "replay"
    data_dir: Optional[str] = None
    frame_count: int = 20
    seed: int = 1234
    rig_config: str = "configs/cameras_6.yaml"
    bev_config: str = "configs/bev.yaml"
    renderer_config: str = "configs/renderer.yaml"
    synthetic_config: str = "configs/synthetic.yaml"
    playback_fps: float = 10.0
    max_points: int = 40000
    jpeg_quality: int = 90
    default_view_mode: str = "CAMERA_GEOMETRY"
    default_view: Dict[str, float] = field(
        default_factory=lambda: {"yaw_deg": 0.0, "pitch_deg": 35.0, "height_m": 7.0,
                                 "follow_distance_m": 12.0, "fov_h_deg": 70.0}
    )
    cache_frames: int = 32
    cache_outputs: int = 32
    cache_views: int = 64
    cache_jpegs: int = 128
    cache_oracle: int = 16
    stream_frame_queue: int = 2
    stream_binary_queue: int = 2
    stream_control_queue: int = 32
    pipeline: Dict[str, Any] = field(default_factory=dict)
    frontend_dist: Optional[str] = None
    precompute: bool = True

    def __post_init__(self) -> None:
        if self.source not in ("synthetic", "replay"):
            raise ValueError("source must be 'synthetic' or 'replay'")
        if self.source == "replay" and not self.data_dir:
            raise ValueError("source 'replay' requires a scene directory (--data)")
        if self.frame_count < 1:
            raise ValueError("frame_count must be >= 1")
        if not (1.0 <= self.jpeg_quality <= 100):
            raise ValueError("jpeg_quality must be in 1..100")
        if self.playback_fps <= 0:
            raise ValueError("playback_fps must be positive")
        for name in ("cache_frames", "cache_outputs", "cache_views", "cache_jpegs", "cache_oracle",
                     "stream_frame_queue", "stream_binary_queue", "stream_control_queue"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be >= 1 (bounded caches/queues)")
        if self.default_view_mode not in ("CAMERA_GEOMETRY", "NEURAL_UNTRAINED"):
            raise ValueError("default_view_mode must be CAMERA_GEOMETRY or NEURAL_UNTRAINED")


def _abs(p: str) -> str:
    path = Path(p)
    return str(path if path.is_absolute() else REPO_ROOT / path)


def load_server_config(data: Any = None, **overrides: Any) -> ServerConfig:
    """Build a ServerConfig from a demo.yaml mapping/path (None = configs/demo.yaml) plus overrides."""
    import yaml

    if data is None:
        data = REPO_ROOT / "configs" / "demo.yaml"
    if isinstance(data, (str, Path)):
        with Path(data).open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    data = dict(data or {})
    fixture = data.get("fixture", {}) or {}
    vc = data.get("virtual_camera", {}) or {}
    srv = data.get("server", {}) or {}
    default_view = {
        "yaw_deg": float(vc.get("default_yaw_deg", 0.0)),
        "pitch_deg": float(vc.get("default_pitch_deg", 35.0)),
        "height_m": float(vc.get("default_height_m", 7.0)),
        "follow_distance_m": float(vc.get("default_follow_distance_m", 12.0)),
        "fov_h_deg": float(vc.get("fov_h_deg", 70.0)),
    }
    kwargs: Dict[str, Any] = dict(
        source=str(srv.get("source", "synthetic")),
        data_dir=(str(srv["data_dir"]) if srv.get("data_dir") else None),
        frame_count=int(fixture.get("frames", 20)),
        seed=int(fixture.get("seed", 1234)),
        rig_config=_abs(str(data.get("rig_config", "configs/cameras_6.yaml"))),
        bev_config=_abs(str(data.get("bev_config", "configs/bev.yaml"))),
        renderer_config=_abs(str(data.get("renderer_config", "configs/renderer.yaml"))),
        synthetic_config=_abs(str(data.get("synthetic_config", "configs/synthetic.yaml"))),
        default_view=default_view,
        playback_fps=float(srv.get("playback_fps", fixture.get("sample_rate_hz", 10.0))),
        max_points=int(srv.get("max_points", 40000)),
        jpeg_quality=int(srv.get("jpeg_quality", 90)),
        default_view_mode=str(srv.get("default_view_mode", "CAMERA_GEOMETRY")),
        cache_frames=int(srv.get("cache_frames", 32)),
        cache_outputs=int(srv.get("cache_outputs", 32)),
        cache_views=int(srv.get("cache_views", 64)),
        cache_jpegs=int(srv.get("cache_jpegs", 128)),
        cache_oracle=int(srv.get("cache_oracle", 16)),
        stream_frame_queue=int(srv.get("stream_frame_queue", 2)),
        stream_binary_queue=int(srv.get("stream_binary_queue", 2)),
        stream_control_queue=int(srv.get("stream_control_queue", 32)),
        pipeline=dict(srv.get("pipeline", {}) or {}),
    )
    kwargs.update({k: v for k, v in overrides.items() if v is not None})
    return ServerConfig(**kwargs)


# --------------------------------------------------------------------------- data sources


class ReplaySource:
    """Camera-only replay of a dataset scene directory (inference side only)."""

    name = "replay"

    def __init__(self, scene_dir: str | Path):
        from ..datasets.replay import ReplayInferenceLoader

        self.scene_dir = Path(scene_dir)
        self.loader = ReplayInferenceLoader(self.scene_dir)
        self.metadata = self.loader.metadata
        self.is_synthetic_fixture = bool(self.metadata.is_synthetic_fixture)
        self.data_label = "SYNTHETIC_FIXTURE" if self.is_synthetic_fixture else "REPLAY_DATASET"
        self.frame_count = len(self.loader)
        if self.frame_count == 0:
            raise ValueError(f"{self.scene_dir}: no accepted frames")
        self.frame_ids = list(self.loader.frame_ids)

    def frame_id(self, index: int) -> int:
        return int(self.frame_ids[index])

    def load(self, index: int) -> Tuple[InferenceFrame, None]:
        return self.loader[index], None

    def calibration(self) -> RigCalibration:
        return self.loader.rig

    def scene_metadata(self) -> Dict[str, object]:
        return self.metadata.model_dump()

    def scene_id(self) -> str:
        return self.metadata.scene_id


class SyntheticSource:
    """Live procedural simulator. Frames are rendered on demand (SYNTHETIC_FIXTURE)."""

    name = "synthetic"
    is_synthetic_fixture = True
    data_label = "SYNTHETIC_FIXTURE"

    def __init__(self, *, frame_count: int, seed: int, rig: RigParams, bev: BevGridSpec,
                 synthetic_config: str):
        import dataclasses as _dc

        from ..datasets.synthetic import SyntheticConfig, SyntheticSimulator

        cfg = SyntheticConfig.from_yaml(synthetic_config)
        cfg = _dc.replace(cfg, n_frames=int(frame_count), seed=int(seed))
        self.sim = SyntheticSimulator(config=cfg, rig=rig, bev=bev)
        self.rig = rig
        self.frame_count = int(frame_count)
        self._sim_lock = threading.Lock()
        self._cal = rig_calibration_from_params(rig)
        self._meta = {
            "dataset_version": SCHEMA_VERSION,
            "scene_id": f"synthetic_live_seed{seed}",
            "split": "fixture",
            "weather": cfg.weather,
            "town": cfg.town,
            "seed": int(seed),
            "generator": "openrealityview.datasets.synthetic (live)",
            "is_synthetic_fixture": True,
            "schema_version": SCHEMA_VERSION,
            "lighting": cfg.lighting,
        }

    def frame_id(self, index: int) -> int:
        return int(index)

    def load(self, index: int) -> Tuple[InferenceFrame, Any]:
        """Return (InferenceFrame, OracleTargets). The caller MUST route the second item to the oracle sink."""
        with self._sim_lock:
            return self.sim.render(int(index))

    def calibration(self) -> RigCalibration:
        return self._cal

    def scene_metadata(self) -> Dict[str, object]:
        return dict(self._meta)

    def scene_id(self) -> str:
        return str(self._meta["scene_id"])


# --------------------------------------------------------------------------- caches and stats


class _LRU:
    """Tiny bounded LRU. NOT thread-safe: callers hold a lock."""

    def __init__(self, maxsize: int):
        self.maxsize = int(maxsize)
        self._d: "collections.OrderedDict[Any, Any]" = collections.OrderedDict()

    def get(self, key: Any) -> Any:
        if key in self._d:
            self._d.move_to_end(key)
            return self._d[key]
        return None

    def put(self, key: Any, value: Any) -> None:
        self._d[key] = value
        self._d.move_to_end(key)
        while len(self._d) > self.maxsize:
            self._d.popitem(last=False)

    def __contains__(self, key: Any) -> bool:
        return key in self._d

    def __len__(self) -> int:
        return len(self._d)

    def newest_value(self) -> Any:
        """Most recently inserted/used value (None if empty)."""
        if not self._d:
            return None
        return next(reversed(self._d.values()))


class WsCounters:
    """Thread-safe WebSocket delivery counters shared by all connections."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.connections = 0
        self.frame_events_delivered = 0
        self.frame_events_dropped = 0
        self.binary_delivered = 0
        self.binary_dropped = 0
        self._delivery_times: "collections.deque[float]" = collections.deque(maxlen=4096)

    def add(self, **deltas: int) -> None:
        with self._lock:
            for k, v in deltas.items():
                setattr(self, k, getattr(self, k) + int(v))

    def delivered_frame_event(self) -> None:
        with self._lock:
            self.frame_events_delivered += 1
            self._delivery_times.append(time.monotonic())

    def snapshot(self) -> WsStats:
        now = time.monotonic()
        with self._lock:
            recent = sum(1 for t in self._delivery_times if now - t <= 5.0)
            return WsStats(
                connections=self.connections,
                frame_events_delivered=self.frame_events_delivered,
                frame_events_dropped=self.frame_events_dropped,
                binary_delivered=self.binary_delivered,
                binary_dropped=self.binary_dropped,
                delivered_fps_last_5s=round(recent / 5.0, 3),
            )


def _pct(values: "collections.deque[float]", q: float) -> Optional[float]:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=float), q))


# --------------------------------------------------------------------------- render backends


class RenderBackends:
    """Lazy resolution of the rendering modules, injectable for tests.

    ``geometry_view``: module with ``render_geometry_view(output, params, radius=1)``.
    ``virtual_camera``: module with ``VirtualCameraParams`` and ``virtual_camera_from_params``.
    If the virtual_camera module is absent, a documented fallback (``chase_camera_pose`` +
    ``K_from_fov``) is used and reported in status.
    """

    def __init__(self, geometry_view: Any = None, virtual_camera: Any = None,
                 neural_renderer_factory: Optional[Callable[[], Any]] = None):
        self._geometry_view = geometry_view
        self._virtual_camera = virtual_camera
        self._neural_factory = neural_renderer_factory
        self.virtual_camera_impl = "injected" if virtual_camera is not None else "unresolved"

    def geometry_module(self) -> Any:
        if self._geometry_view is None:
            try:
                from ..rendering import geometry_view as gv  # lazy: owned by the perception/rendering peer
            except ImportError as exc:
                raise ViewUnavailable(f"CAMERA_GEOMETRY renderer unavailable: {exc}") from exc
            self._geometry_view = gv
        return self._geometry_view

    def _resolve_virtual_camera(self) -> None:
        """Resolve rendering.virtual_camera once. Sets ``False`` when absent (documented fallback)."""
        if self._virtual_camera is None:
            try:
                from ..rendering import virtual_camera as vc

                self._virtual_camera = vc
                self.virtual_camera_impl = "rendering.virtual_camera"
            except ImportError:
                self._virtual_camera = False
                self.virtual_camera_impl = "fallback: geometry.projection.chase_camera_pose + K_from_fov"

    def virtual_pose(self, params: ViewParams, T_world_ego: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Any]:
        """Return (T_world_virtual, K, VirtualCameraParams-or-None) for the given request."""
        from ..geometry.projection import K_from_fov, chase_camera_pose

        self._resolve_virtual_camera()
        if self._virtual_camera is False:
            T_wv = chase_camera_pose(T_world_ego, yaw_deg=params.yaw_deg, pitch_deg=params.pitch_deg,
                                     height_m=params.height_m, follow_distance_m=params.follow_distance_m)
            K = K_from_fov(VIEW_W, VIEW_H, params.fov_h_deg)
            return np.asarray(T_wv, dtype=float), np.asarray(K, dtype=float), None
        vcp = self.vcam_params(params)
        T_wv, K = self._virtual_camera.virtual_camera_from_params(vcp, T_world_ego)
        return np.asarray(T_wv, dtype=float), np.asarray(K, dtype=float), vcp

    def vcam_params(self, params: ViewParams) -> Any:
        """VirtualCameraParams for ``params`` or None when the virtual_camera module is unavailable."""
        self._resolve_virtual_camera()
        if self._virtual_camera is False:
            return None
        return self._virtual_camera.VirtualCameraParams(
            yaw_deg=params.yaw_deg, pitch_deg=params.pitch_deg, height_m=params.height_m,
            follow_distance_m=params.follow_distance_m, fov_h_deg=params.fov_h_deg,
            width=VIEW_W, height=VIEW_H,
        )

    def neural_renderer(self) -> Any:
        if self._neural_factory is None:
            from ..rendering.neural_renderer import NeuralRenderer  # always importable (numpy)

            return NeuralRenderer()
        return self._neural_factory()


# --------------------------------------------------------------------------- session


class Session:
    """Owns the source, the causal pipeline runner and all bounded caches."""

    def __init__(
        self,
        cfg: ServerConfig,
        *,
        source: Any = None,
        pipeline_factory: Optional[Callable[..., Any]] = None,
        backends: Optional[RenderBackends] = None,
        oracle_sink: Optional[Callable[[int, Any], None]] = None,
        rig: Optional[RigParams] = None,
        bev_spec: Optional[BevGridSpec] = None,
    ):
        self.cfg = cfg
        self.rig: RigParams = rig if rig is not None else load_rig(cfg.rig_config)
        self.bev_spec: BevGridSpec = bev_spec if bev_spec is not None else BevGridSpec.from_yaml(cfg.bev_config)
        if source is None:
            source = self._make_source()
        self.source = source
        self.frame_count = int(source.frame_count)
        self._pipeline_factory = pipeline_factory if pipeline_factory is not None else _default_pipeline_factory
        self.backends = backends or RenderBackends()
        self._oracle_sink = oracle_sink
        self.ws = WsCounters()

        self._cache_lock = threading.RLock()
        self._pipe_lock = threading.RLock()
        self._render_lock = threading.Lock()
        self._frames = _LRU(cfg.cache_frames)
        self._outputs = _LRU(cfg.cache_outputs)      # index -> (PerceptionOutput, server_ms)
        self._views = _LRU(cfg.cache_views)
        self._jpegs = _LRU(cfg.cache_jpegs)
        self._bevs = _LRU(cfg.cache_jpegs)
        self._pipeline: Any = None
        self._pipeline_state = "LOADING"
        self._pipeline_reason: Optional[str] = None
        self._pipeline_name = "unresolved"
        self._next_expected = 0
        self._frames_processed = 0
        self._per_frame_ms: "collections.deque[float]" = collections.deque(maxlen=512)
        self._view_ms: Dict[str, "collections.deque[float]"] = {
            "CAMERA_GEOMETRY": collections.deque(maxlen=512),
            "NEURAL_UNTRAINED": collections.deque(maxlen=512),
        }
        self._precompute_state = "PENDING"
        self._precompute_thread: Optional[threading.Thread] = None
        self._closing = False
        self._neural: Any = None
        self._cal_status = self._calibration_status()

    # ------------------------------------------------------------------ construction helpers

    def _make_source(self) -> Any:
        if self.cfg.source == "replay":
            return ReplaySource(self.cfg.data_dir)
        return SyntheticSource(frame_count=self.cfg.frame_count, seed=self.cfg.seed, rig=self.rig,
                               bev=self.bev_spec, synthetic_config=self.cfg.synthetic_config)

    def _calibration_status(self) -> List[CameraCalibrationStatus]:
        scene_cal = rig_calibration_from_params(self.rig) if self.cfg.source == "synthetic" else self.source.calibration()
        pipe_cal = rig_calibration_from_params(self.rig)
        out: List[CameraCalibrationStatus] = []
        for cam in pipe_cal.cameras.values():
            sc = scene_cal.cameras.get(cam.name)
            k = cam.intrinsics
            status = "ok"
            if sc is None:
                status = "mismatch"
            else:
                K_s = sc.intrinsics.K()
                K_p = k.K()
                T_s = sc.T_ego_camera.matrix()
                T_p = cam.T_ego_camera.matrix()
                if not (np.allclose(K_s, K_p, atol=1e-6) and np.allclose(T_s, T_p, atol=1e-6)
                        and (sc.intrinsics.width, sc.intrinsics.height) == (k.width, k.height)):
                    status = "mismatch"
            if not cam.valid:
                status = "invalid"
            out.append(CameraCalibrationStatus(
                name=cam.name, width=k.width, height=k.height, valid=bool(cam.valid),
                calibration_status=status, fx=k.fx, fy=k.fy, cx=k.cx, cy=k.cy,
            ))
        return out

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> None:
        """Start background precompute (one causal pass over all frames). Idempotent."""
        if self._precompute_thread is not None:
            return
        if not self.cfg.precompute:
            self._precompute_state = "DONE"
            return
        self._precompute_thread = threading.Thread(target=self._precompute, name="orv-precompute", daemon=True)
        self._precompute_thread.start()

    def close(self, timeout: float = 60.0) -> None:
        """Stop precompute and wait (bounded) for its thread. Prevents native work running at interpreter exit."""
        self._closing = True
        t = self._precompute_thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout)

    def wait_precompute(self, timeout: float = 600.0) -> bool:
        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end:
            if self._precompute_state in ("DONE", "ERROR"):
                return self._precompute_state == "DONE"
            time.sleep(0.02)
        return False

    def _precompute(self) -> None:
        self._precompute_state = "RUNNING"
        ok = True
        for i in range(self.frame_count):
            if self._closing:
                ok = False
                break
            try:
                self.output(i)
            except PipelineUnavailable:
                break  # pipeline state already recorded
            except Exception:  # noqa: BLE001 - recorded in pipeline_reason, keep serving frames
                ok = False
                self._pipeline_reason = self._pipeline_reason or "precompute failed"
                break
        self._precompute_state = "DONE" if ok else "ERROR"

    def on_loop_wrap(self) -> None:
        """Playback wrapped to frame 0: reset the causal pipeline state (outputs stay cached)."""
        with self._pipe_lock:
            if self._pipeline is not None:
                self._pipeline.reset()
            self._next_expected = 0

    # ------------------------------------------------------------------ inference frames

    def frame_ids(self) -> List[int]:
        return [self.source.frame_id(i) for i in range(self.frame_count)]

    def camera_names(self) -> List[str]:
        return [c.name for c in self._cal_status]

    def inference_frame(self, index: int) -> InferenceFrame:
        index = self._check_index(index)
        with self._cache_lock:
            hit = self._frames.get(index)
        if hit is not None:
            return hit
        frame, oracle = self.source.load(index)
        if not isinstance(frame, InferenceFrame):
            raise TypeError("source must return an InferenceFrame as its first element")
        if oracle is not None and self._oracle_sink is not None:
            self._oracle_sink(index, oracle)  # oracle half goes ONLY to the oracle sink
        del oracle
        with self._cache_lock:
            self._frames.put(index, frame)
        return frame

    def _check_index(self, index: int) -> int:
        i = int(index)
        if not (0 <= i < self.frame_count):
            raise IndexError(f"frame index {index} out of range [0, {self.frame_count})")
        return i

    # ------------------------------------------------------------------ CAMERA_GEOMETRY pipeline

    def _ensure_pipeline(self) -> None:
        if self._pipeline is not None or self._pipeline_state in ("UNAVAILABLE", "ERROR"):
            if self._pipeline is None:
                raise PipelineUnavailable(self._pipeline_reason or self._pipeline_state)
            return
        try:
            self._pipeline = self._pipeline_factory(rig=self.rig, bev_spec=self.bev_spec,
                                                    config=dict(self.cfg.pipeline) or None)
            self._pipeline_name = type(self._pipeline).__name__
            self._pipeline_state = "READY"
        except ImportError as exc:
            self._pipeline_state = "UNAVAILABLE"
            self._pipeline_reason = f"perception pipeline not importable: {exc}"
            raise PipelineUnavailable(self._pipeline_reason) from exc
        except Exception as exc:  # noqa: BLE001
            self._pipeline_state = "ERROR"
            self._pipeline_reason = f"pipeline construction failed: {exc!r}"
            raise PipelineUnavailable(self._pipeline_reason) from exc

    def output(self, index: int) -> PerceptionOutput:
        """CAMERA_GEOMETRY perception output for ``index`` (causal, cached)."""
        return self._output_entry(index)[0]

    def _output_entry(self, index: int) -> Tuple[PerceptionOutput, float]:
        i = self._check_index(index)
        with self._cache_lock:
            hit = self._outputs.get(i)
        if hit is not None:
            return hit
        with self._pipe_lock:
            with self._cache_lock:
                hit = self._outputs.get(i)
            if hit is not None:
                return hit
            self._ensure_pipeline()
            if i != self._next_expected:
                self._pipeline.reset()
                self._next_expected = 0
                for j in range(0, i):
                    self._process(j)
            return self._process(i)

    def _process(self, j: int) -> Tuple[PerceptionOutput, float]:
        frame = self.inference_frame(j)
        if not isinstance(frame, InferenceFrame):  # pragma: no cover - defensive
            raise TypeError("pipeline may only receive InferenceFrame")
        t0 = time.perf_counter()
        try:
            out = self._pipeline.process(frame)
        except Exception as exc:
            self._pipeline_state = "ERROR"
            self._pipeline_reason = f"pipeline.process failed on frame {j}: {exc!r}"
            self._next_expected = -1
            raise PipelineContractError(self._pipeline_reason) from exc
        dt = (time.perf_counter() - t0) * 1e3
        if not isinstance(out, PerceptionOutput):
            raise PipelineContractError(f"pipeline returned {type(out).__name__}, expected PerceptionOutput")
        if out.mode != ViewMode.CAMERA_GEOMETRY.value:
            raise PipelineContractError(f"refusing pipeline output with mode {out.mode!r} (CAMERA_GEOMETRY only)")
        if "ORACLE" in str(out.depth_source).upper():
            raise PipelineContractError(f"refusing output with oracle depth_source {out.depth_source!r}")
        if out.frame_id != frame.frame_id:
            raise PipelineContractError(f"output frame_id {out.frame_id} != input {frame.frame_id}")
        if out.contract_version != CONTRACT_VERSION:
            raise PipelineContractError(f"contract version {out.contract_version} != {CONTRACT_VERSION}")
        self._next_expected = j + 1
        self._frames_processed += 1
        self._per_frame_ms.append(dt)
        entry = (out, dt)
        with self._cache_lock:
            self._outputs.put(j, entry)
        return entry

    def pipeline_state(self) -> Tuple[str, Optional[str]]:
        return self._pipeline_state, self._pipeline_reason

    # ------------------------------------------------------------------ REST payloads

    def camera_jpeg(self, index: int, name: str) -> bytes:
        i = self._check_index(index)
        key = (i, name)
        with self._cache_lock:
            hit = self._jpegs.get(key)
        if hit is not None:
            return hit
        frame = self.inference_frame(i)
        if name not in frame.images:
            raise KeyError(name)
        bgr = cv2.cvtColor(np.ascontiguousarray(frame.images[name]), cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(self.cfg.jpeg_quality)])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        data = buf.tobytes()
        with self._cache_lock:
            self._jpegs.put(key, data)
        return data

    def bev_png(self, index: int, layer: str) -> bytes:
        if layer not in BEV_IMAGE_LAYERS:
            raise KeyError(layer)
        i = self._check_index(index)
        key = (i, layer)
        with self._cache_lock:
            hit = self._bevs.get(key)
        if hit is not None:
            return hit
        out = self.output(i)
        if layer == "composite":
            img = self._composite_rgba(out)
            bgra = cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA)
        else:
            gray = self._layer_gray(out, layer)
            bgra = gray
        ok, buf = cv2.imencode(".png", bgra)
        if not ok:
            raise RuntimeError("PNG encoding failed")
        data = buf.tobytes()
        with self._cache_lock:
            self._bevs.put(key, data)
        return data

    @staticmethod
    def _layer_gray(out: PerceptionOutput, layer: str) -> np.ndarray:
        arr = np.asarray(out.bev[layer])
        if layer in ("visibility", "unknown"):
            img = arr.astype(bool).astype(np.float32)
        elif layer == "age_ms":
            a = np.where(np.isfinite(arr), arr, _AGE_FULL_SCALE_MS)
            img = np.clip(a / _AGE_FULL_SCALE_MS, 0.0, 1.0)
        elif layer == "source_cameras":
            bits = arr.astype(np.uint16)
            count = np.zeros(arr.shape, dtype=np.float32)
            for k in range(max(1, len(out.camera_names))):
                count += ((bits >> k) & 1).astype(np.float32)
            img = count / max(1, len(out.camera_names))
        else:
            img = np.clip(arr.astype(np.float32), 0.0, 1.0)
        return np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)

    @staticmethod
    def _composite_rgba(out: PerceptionOutput) -> np.ndarray:
        """R = static obstacle evidence, G = drivable, B = dynamic evidence, A = observed (opaque) vs unknown."""
        def u8(a: np.ndarray) -> np.ndarray:
            return np.clip(np.rint(np.clip(np.asarray(a, dtype=np.float32), 0, 1) * 255.0), 0, 255).astype(np.uint8)

        unknown = np.asarray(out.bev["unknown"]).astype(bool)
        alpha = np.where(unknown, 70, 255).astype(np.uint8)
        return np.dstack([u8(out.bev["static_occupancy"]), u8(out.bev["drivable"]),
                          u8(out.bev["dynamic_occupancy"]), alpha])

    def points_bin(self, index: int, max_points: Optional[int] = None) -> bytes:
        i = self._check_index(index)
        out = self.output(i)
        mp = int(max_points or self.cfg.max_points)
        pts = out.points
        n_total = int(len(pts.points_ego))
        stride = max(1, int(math.ceil(n_total / max(1, mp))))
        sel = slice(0, n_total, stride)
        xyz = np.ascontiguousarray(np.asarray(pts.points_ego, dtype=np.float32)[sel], dtype="<f4")
        rgb = np.ascontiguousarray(np.asarray(pts.colors, dtype=np.uint8)[sel])
        kind = np.ascontiguousarray(np.asarray(pts.kind, dtype=np.uint8)[sel])
        n = int(xyz.shape[0])
        header = struct.pack("<4sHHIIfIII", POINTS_MAGIC, 1, POINTS_HEADER_BYTES, n, int(out.frame_id),
                             float(out.sim_time_s), n_total, mp, 0)
        return header + xyz.tobytes() + rgb.tobytes() + kind.tobytes()

    def geometry(self, index: int) -> GeometryResponse:
        i = self._check_index(index)
        out, _ = self._output_entry(i)
        bev = out.bev
        unknown = np.asarray(bev["unknown"]).astype(bool)
        vis = np.asarray(bev["visibility"]).astype(bool)
        drv = np.asarray(bev["drivable"], dtype=np.float32) > 0.5
        mk = getattr(out, "masks", None) or {}
        def _frac(key: str) -> Optional[float]:
            return round(float(np.mean(np.asarray(mk[key], dtype=bool))), 6) if key in mk else None
        cov = CoverageOut(
            observed_ratio=round(float(np.mean(~unknown)), 6),
            unknown_ratio=round(float(np.mean(unknown)), 6),
            visible_ratio=round(float(np.mean(vis)), 6),
            drivable_ratio=round(float(np.mean(drv)), 6),
            observed_now_ratio=_frac("observed"),
            occluded_ratio=_frac("occluded"),
            generated_ratio=_frac("generated"),
            unknown_now_ratio=_frac("unknown"),
        )
        tracks = [
            TrackOut(track_id=int(t.track_id), center_ego=[float(v) for v in t.center_ego],
                     velocity_ego=[float(v) for v in t.velocity_ego],
                     extent_m=[float(v) for v in t.extent_m], yaw_ego=float(t.yaw_ego),
                     confidence=float(t.confidence), age_frames=int(t.age_frames),
                     is_dynamic=bool(t.is_dynamic), source_cameras=list(t.source_cameras))
            for t in out.tracks
        ]
        return GeometryResponse(
            label=mode_label("CAMERA_GEOMETRY"),
            frame_id=int(out.frame_id), index=i, sim_time_s=float(out.sim_time_s),
            depth_source=str(out.depth_source),
            T_world_ego=np.asarray(out.T_world_ego, dtype=float).tolist(),
            camera_names=list(out.camera_names),
            tracks=tracks,
            points_total=int(len(out.points.points_ego)),
            points_served_max=int(self.cfg.max_points),
            timings_ms={k: float(v) for k, v in out.timings_ms.items()},
            notes=list(out.notes),
            coverage=cov,
            bev_spec=self._bev_spec_dict(),
            contract_version=str(out.contract_version),
            is_synthetic_fixture=bool(getattr(self.source, "is_synthetic_fixture", False)),
        )

    def _bev_spec_dict(self) -> Dict[str, float]:
        s = self.bev_spec
        return {"x_min": s.x_min, "x_max": s.x_max, "y_min": s.y_min, "y_max": s.y_max,
                "resolution": s.resolution, "rows": s.rows, "cols": s.cols}

    def frame_event(self, index: int, seq: int, dropped_frame_events: int = 0,
                    dropped_binary: int = 0) -> FrameEvent:
        i = self._check_index(index)
        frame = self.inference_frame(i)
        stamps = frame.timestamp.cameras
        cams = {
            name: CameraFrameInfo(frame_id=int(st.frame_id), capture_time_s=float(st.capture_time_s),
                                  url=f"/api/v1/frames/{i}/camera/{name}.jpg")
            for name, st in stamps.items()
        }
        ids = {name: int(st.frame_id) for name, st in stamps.items()}
        out_state, out_reason, timings = "READY", None, {}
        try:
            out, dt = self._output_entry(i)
            timings = {**{k: float(v) for k, v in out.timings_ms.items()}, "server_pipeline_ms": float(dt)}
        except PipelineUnavailable as exc:
            out_state, out_reason = "UNAVAILABLE", str(exc)
        except PipelineContractError as exc:
            out_state, out_reason = "ERROR", str(exc)
        return FrameEvent(
            seq=seq, index=i, frame_id=int(frame.frame_id), frame_count=self.frame_count,
            sim_time_s=float(frame.timestamp.sim_time_s), source=self.source.name,
            cameras=cams, camera_frame_ids=ids,
            all_cameras_same_frame_id=len(set(ids.values())) == 1 and set(ids.values()) == {int(frame.frame_id)},
            max_capture_skew_s=float(frame.timestamp.max_capture_skew_s()),
            output_state=out_state, output_reason=out_reason,
            urls={
                "geometry": f"/api/v1/frames/{i}/geometry.json",
                "points": f"/api/v1/frames/{i}/points.bin",
                "bev": f"/api/v1/frames/{i}/bev.png?layer={{layer}}",
                "view": f"/api/v1/frames/{i}/view.jpg?mode={{mode}}&yaw={{yaw}}&pitch={{pitch}}&height={{height}}&dist={{dist}}&fov={{fov}}",
            },
            dropped_frame_events=int(dropped_frame_events), dropped_binary=int(dropped_binary),
            server_time_s=time.time(), timings_ms=timings,
        )

    # ------------------------------------------------------------------ views

    def view_jpeg(self, index: int, mode: str, params: ViewParams) -> Tuple[bytes, Dict[str, Any]]:
        """Server-side render of the virtual view for ``mode`` (CAMERA_GEOMETRY | NEURAL_UNTRAINED)."""
        if mode not in ("CAMERA_GEOMETRY", "NEURAL_UNTRAINED"):
            raise ValueError(f"mode {mode!r} is not served by the camera view endpoint")
        i = self._check_index(index)
        key = (i, mode, round(params.yaw_deg, 3), round(params.pitch_deg, 3), round(params.height_m, 3),
               round(params.follow_distance_m, 3), round(params.fov_h_deg, 3))
        with self._cache_lock:
            hit = self._views.get(key)
        if hit is not None:
            return hit
        out, _ = self._output_entry(i)
        t0 = time.perf_counter()
        with self._render_lock:
            if mode == "CAMERA_GEOMETRY":
                rgb, info = self._render_geometry(out, params)
            else:
                rgb, info = self._render_neural(out, params)
        bgr = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(self.cfg.jpeg_quality)])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        ms = (time.perf_counter() - t0) * 1e3
        self._view_ms[mode].append(ms)
        info = {**info, "frame_id": int(out.frame_id), "index": i, "mode": mode, "latency_ms": ms,
                "output_shape": [int(rgb.shape[0]), int(rgb.shape[1])]}
        result = (buf.tobytes(), info)
        with self._cache_lock:
            self._views.put(key, result)
        return result

    def _render_geometry(self, out: PerceptionOutput, params: ViewParams) -> Tuple[np.ndarray, Dict[str, Any]]:
        mod = self.backends.geometry_module()
        vcp = self.backends.vcam_params(params)
        if vcp is None:
            raise ViewUnavailable("CAMERA_GEOMETRY needs rendering.virtual_camera.VirtualCameraParams")
        res = mod.render_geometry_view(out, vcp)
        rgb = np.asarray(res.rgb, dtype=np.uint8)
        info = {
            "label": str(getattr(res, "label", mode_label("CAMERA_GEOMETRY"))),
            "coverage_ratio": float(getattr(res, "coverage_ratio", float("nan"))),
            "render_latency_ms": float(getattr(res, "latency_ms", float("nan"))),
        }
        # P25-B: pixel fractions per mask (None when the view carries no masks). Mutually exclusive.
        for key, attr in (("observed", "observed_mask"), ("occluded", "occluded_mask"),
                          ("generated", "generated_mask"), ("unknown", "unknown_mask")):
            m = getattr(res, attr, None)
            info[f"{key}_fraction"] = float(np.mean(np.asarray(m, dtype=bool))) if m is not None else None
        return rgb, info

    def _render_neural(self, out: PerceptionOutput, params: ViewParams) -> Tuple[np.ndarray, Dict[str, Any]]:
        from ..rendering.neural_renderer import VirtualViewRequest

        if self._neural is None:
            self._neural = self.backends.neural_renderer()
        nr = self._neural
        T_wv, K, _ = self.backends.virtual_pose(params, np.asarray(out.T_world_ego, dtype=float))
        feats, vis = self._neural_features(out, nr)
        req = VirtualViewRequest(T_world_virtual=T_wv, T_world_ego=np.asarray(out.T_world_ego, dtype=float),
                                 K=K, width=VIEW_W, height=VIEW_H)
        img, info = nr.render(feats, req, visibility=vis)
        return img, {"label": str(info.get("label", "")), "backend": info.get("backend"),
                     "weights": info.get("weights"), "network_ms": info.get("stage_ms", {}).get("network")}

    def _neural_features(self, out: PerceptionOutput, nr: Any) -> Tuple[np.ndarray, np.ndarray]:
        """BEV layers of PerceptionOutput resampled to the renderer grid and stacked as channels."""
        rows, cols = nr.bev_spec.shape
        C = int(nr.bev_channels)
        if C < len(NEURAL_FEATURE_CHANNELS):
            raise ValueError(f"renderer has {C} channels, need >= {len(NEURAL_FEATURE_CHANNELS)}")

        def rs(a: np.ndarray) -> np.ndarray:
            a = np.asarray(a, dtype=np.float32)
            if a.shape == (rows, cols):
                return a
            return cv2.resize(a, (cols, rows), interpolation=cv2.INTER_AREA)

        bev = out.bev
        unknown = np.asarray(bev["unknown"]).astype(np.float32)
        age = np.asarray(bev["age_ms"], dtype=np.float32)
        age_norm = np.where(np.isfinite(age), np.exp(-np.clip(age, 0, None) / 2000.0), 0.0).astype(np.float32)
        src = np.asarray(bev["source_cameras"]).astype(np.uint16)
        n_cam = max(1, len(out.camera_names))
        cnt = np.zeros(src.shape, dtype=np.float32)
        for k in range(n_cam):
            cnt += ((src >> k) & 1).astype(np.float32)
        cnt /= n_cam
        layers = [
            bev["drivable"], bev["static_occupancy"], bev["dynamic_occupancy"], bev["confidence"],
            np.asarray(bev["visibility"]).astype(np.float32), unknown, age_norm, cnt,
        ]
        feats = np.zeros((C, rows, cols), dtype=np.float32)
        for c, a in enumerate(layers):
            feats[c] = rs(a)
        vis = rs(np.asarray(bev["visibility"]).astype(np.float32))
        return np.clip(feats, -1e6, 1e6).astype(np.float32), vis

    # ------------------------------------------------------------------ status / scene

    def scene(self) -> SceneResponse:
        meta = self.source.scene_metadata()
        return SceneResponse(
            scene_id=self.source.scene_id(),
            source=self.source.name,
            data_label=self.source.data_label,
            is_synthetic_fixture=bool(self.source.is_synthetic_fixture),
            metadata=meta,
            axis_convention=str(self.source.calibration().axis_convention),
            camera_names=[c.name for c in self._cal_status],
            cameras=self._cal_status,
            frame_count=self.frame_count,
            frame_ids=self.frame_ids(),
            bev_spec=self._bev_spec_dict(),
        )

    def status(self, oracle_available: bool, renderer_info: Optional[Dict[str, Optional[str]]] = None) -> StatusResponse:
        state, reason = self.pipeline_state()
        with self._cache_lock:
            ready = len(self._outputs)
            pipe_ms = list(self._per_frame_ms)
            newest = self._outputs.newest_value()
            last = newest[0] if newest is not None else None
        last_t = {k: float(v) for k, v in last.timings_ms.items()} if last is not None else {}
        view_by_mode = {m: (round(float(np.median(list(v))), 3) if v else None) for m, v in self._view_ms.items()}
        all_view = [x for v in self._view_ms.values() for x in v]
        return StatusResponse(
            server_version=SERVER_VERSION,
            schema_version=SCHEMA_VERSION,
            contract_version=CONTRACT_VERSION,
            source=self.source.name,
            data=(str(getattr(self.source, "scene_dir", "")) or None) if self.source.name == "replay"
            else "live procedural simulator",
            data_label=self.source.data_label,
            is_synthetic_fixture=bool(self.source.is_synthetic_fixture),
            mode_labels=["SYNTHETIC_FIXTURE", "CAMERA_GEOMETRY", "NEURAL_UNTRAINED", "ORACLE_DEBUG"],
            default_view_mode=self.cfg.default_view_mode,
            default_view=ViewParams(**self.cfg.default_view),
            oracle_available=bool(oracle_available),
            frame_count=self.frame_count,
            playback_fps_default=self.cfg.playback_fps,
            pipeline=PipelineStatus(
                name=self._pipeline_name if self._pipeline is not None else "not constructed",
                state=state, reason=reason, contract_version=CONTRACT_VERSION,
                frames_processed=self._frames_processed,
                per_frame_ms_p50=_pct(collections.deque(pipe_ms), 50) if pipe_ms else None,
                per_frame_ms_p95=_pct(collections.deque(pipe_ms), 95) if pipe_ms else None,
                last_frame_timings_ms=last_t,
            ),
            renderer=renderer_info or {},
            measurements=Measurements(
                precompute_state=self._precompute_state,  # type: ignore[arg-type]
                frames_ready=ready,
                view_renders=len(all_view),
                view_render_ms_p50=_pct(collections.deque(all_view), 50) if all_view else None,
                view_render_ms_p95=_pct(collections.deque(all_view), 95) if all_view else None,
                view_render_ms_by_mode=view_by_mode,
            ),
            ws=self.ws.snapshot(),
        )

    def renderer_info(self) -> Dict[str, Optional[str]]:
        return {
            "neural_backend": getattr(self._neural, "backend", None),
            "neural_mode": "NEURAL_UNTRAINED",
            "virtual_camera_impl": self.backends.virtual_camera_impl,
            "note": "NEURAL view is random-weight and untrained; no checkpoint exists.",
        }

    def pipeline_ms_stats(self) -> Dict[str, Optional[float]]:
        vals = list(self._per_frame_ms)
        return {"p50": _pct(collections.deque(vals), 50) if vals else None,
                "p95": _pct(collections.deque(vals), 95) if vals else None,
                "n": float(len(vals))}

    def view_ms_stats(self) -> Dict[str, List[float]]:
        return {m: list(v) for m, v in self._view_ms.items()}


def _default_pipeline_factory(*, rig: RigParams, bev_spec: BevGridSpec, config: Any = None) -> Any:
    """Lazy import of the real CAMERA_GEOMETRY pipeline (owned by the perception peer)."""
    from ..perception.pipeline import CameraGeometryPipeline  # ImportError => UNAVAILABLE

    return CameraGeometryPipeline(rig=rig, bev_spec=bev_spec, config=config)
