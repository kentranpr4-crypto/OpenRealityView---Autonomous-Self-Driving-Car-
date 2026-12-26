"""Closed-loop MetaDrive adapter for the P6 world-model slice.

API (DESIGN_ASSUMPTION by the Lead; kept):

* ``P6MetaDriveEnv(config)``
* ``reset(map_seed: int) -> P6Observation``
* ``step(action: np.ndarray (2,) in [-1, 1]) -> (P6Observation, P6Supervision, done: bool, info: dict)``
* ``close()``

Control step ``dt = decision_repeat * physics_world_step_size`` (default 10 * 0.02 = 0.2 s).

Observation = what a camera-only policy may use: six RGB images (ORV rig names, 256 x 144), ego
localisation from the vehicle pose, and the route vector (``NAV_DIM`` values). The route vector's speed is the PLANAR ego speed (p6-0.2). Supervision = expert
action (MetaDrive's built-in PPO expert, privileged LiDAR/state input, deterministic mean action),
the executed action, outcome flags and the BEV occupancy. Arrays are never shared between the two.

Rendering: see ``sim/metadrive_rig.py`` and ``sim/gl_backend.py`` (headless EGL; software llvmpipe or the
hardware iGPU/GPU path, with the renderer guard).
"""

from __future__ import annotations

import logging
import math
import os
import time
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from ..datasets.p6_schema import NAV_DIM, NAV_K, NAV_SPACING_M, nav_vector, validate_action
from ..datasets.schema import EgoState, Pose
from ..geometry.warp import BevGridSpec
from .conventions import (
    T_from_panda_rows,
    T_vehicle_ego,
    T_world_ego_from_vehicle,
    ego_planar_speed,
    ego_twist,
)
from .gl_backend import (
    RendererGuardError,
    check_hardware_egl_vendor,
    check_render_backend,
    check_renderer_regex,
    names_nvidia,
    nvidia_gl_libs_mapped,
    renderer_matches,
    renderer_mismatch,
)
from .occupancy import OccupancyBuilder, box_polygon
from .types import P6Observation, P6Supervision

__all__ = ["P6EnvConfig", "P6MetaDriveEnv", "NullObservation", "RendererGuardError"]

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RIG_YAML = REPO_ROOT / "configs" / "cameras_6.yaml"
DEFAULT_BEV_YAML = REPO_ROOT / "configs" / "bev.yaml"

#: Physics world step of MetaDrive (s). decision_repeat * this = control dt.
PHYSICS_DT_S = 0.02


@dataclass
class P6EnvConfig:
    """Adapter configuration (the ``env:`` section of ``configs/p6_metadrive.yaml``)."""

    map: int = 3  # MetaDrive easy-map spec (number of blocks)
    traffic_density: float = 0.1
    decision_repeat: int = 10  # physics steps per control step
    physics_world_step_size: float = PHYSICS_DT_S
    max_steps: int = 200  # episode horizon in control steps
    settle_steps: int = 60  # zero-action physics steps at reset (no rendering) so the chassis is on the ground
    num_scenarios: int = 10000  # valid map-seed range is [0, num_scenarios)
    width: int = 256
    height: int = 144
    render: bool = True  # False: physics + expert + occupancy only (no cameras; for fast expert tests)
    msaa_samples: int = 0
    #: GL backend: "software" (forced Mesa llvmpipe; every P6 dataset so far) or "hardware" (EGL default device).
    #: Recorded with the GL renderer that was actually used (``gl_renderer``); see ``sim/metadrive_rig.py``.
    render_backend: str = "software"
    #: Hardware EGL vendor (only with render_backend="hardware"). "mesa" pins __EGL_VENDOR_LIBRARY_FILENAMES to the Mesa
    #: vendor (local Intel iGPU; refuses NVIDIA). "default" leaves EGL alone (rented GPU). See ``sim/gl_backend.py``.
    hardware_egl_vendor: str = "default"
    #: Regex that the GL renderer must match after the first reset (e.g. "Intel"). None = not required. A mismatch
    #: raises :class:`RendererGuardError` from ``reset`` (and from every later reset of the same env).
    require_renderer_regex: Optional[str] = None
    rig_yaml: str = str(DEFAULT_RIG_YAML)
    bev_yaml: str = str(DEFAULT_BEV_YAML)
    #: Chassis node height above ground at rest (m), measured on this MetaDrive build (see docs).
    chassis_drop_m: float = 0.5372
    #: MetaDrive's ``on_continuous_line_done``: end the episode (as out_of_road) when the ego touches a solid lane
    #: line. True is MetaDrive's default and was in effect for every dataset up to p6v2. False keeps the
    #: other out-of-road checks (leaving the drivable surface) but no longer ends an episode on a line touch.
    on_continuous_line_done: bool = True
    #: EVALUATION-ONLY Vietnam-style stress (sim/vn_stress.py): "default" keeps MetaDrive's IDM traffic, "vn_aggressive"
    #: uses short gaps and close cut-ins; ``motorbike_proxies`` scripted two-wheeler stand-ins around the ego (0 = off).
    traffic_profile: str = "default"
    motorbike_proxies: int = 0
    log_level: int = logging.ERROR

    def __post_init__(self) -> None:
        check_render_backend(self.render_backend)
        check_hardware_egl_vendor(self.hardware_egl_vendor)
        check_renderer_regex(self.require_renderer_regex)
        if self.traffic_profile not in ("default", "vn_aggressive"):
            raise ValueError(f"traffic_profile must be 'default' or 'vn_aggressive', got {self.traffic_profile!r}")
        if int(self.motorbike_proxies) < 0:
            raise ValueError("motorbike_proxies must be >= 0")

    @property
    def dt(self) -> float:
        return float(self.decision_repeat) * float(self.physics_world_step_size)

    @classmethod
    def from_mapping(cls, data: Optional[Mapping[str, Any]]) -> "P6EnvConfig":
        data = dict(data or {})
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - names)
        if unknown:
            raise ValueError(f"unknown P6 env config keys: {unknown}")
        return cls(**data)


class NullObservation:
    """Replaces MetaDrive's per-step observation so that no extra camera readback happens."""

    def __init__(self, config=None):
        self.config = config

    @property
    def observation_space(self):
        import gymnasium as gym

        return gym.spaces.Box(-0.0, 1.0, shape=(1,), dtype=np.float32)

    def observe(self, *args, **kwargs):
        return np.zeros(1, dtype=np.float32)

    def reset(self, env, vehicle=None):
        pass

    def destroy(self):
        pass


class P6MetaDriveEnv:
    """MetaDrive closed-loop env with six ORV cameras, a route vector, expert labels and occupancy."""

    def __init__(self, config: Optional[Mapping[str, Any]] = None):
        from .rig_config import camera_sensor_name, load_p6_rig

        self.cfg = P6EnvConfig.from_mapping(config)
        self._gl_renderer: Optional[str] = None  # GL_RENDERER of the context MetaDrive rendered with (after 1st reset)
        self._gl_renderer_queried = False
        self._renderer_mismatch_flag: Optional[bool] = None
        self._guard_error: Optional[RendererGuardError] = None
        self._nvidia_gl_libs: list = []
        if self.cfg.render:
            from .metadrive_rig import apply_msaa_shim, configure_headless_gl

            self.gl_settings = configure_headless_gl(self.cfg.render_backend, self.cfg.hardware_egl_vendor)
            apply_msaa_shim(self.cfg.msaa_samples)
        else:
            self.gl_settings = {}
        self.rig = load_p6_rig(Path(self.cfg.rig_yaml), width=self.cfg.width, height=self.cfg.height)
        self.bev = BevGridSpec.from_yaml(Path(self.cfg.bev_yaml))
        self.camera_names: Tuple[str, ...] = tuple(self.rig.names)
        self._sensor_names = {n: camera_sensor_name(n) for n in self.camera_names}
        self._sensors = {}
        if self.cfg.render:
            from .metadrive_rig import P6RGBCamera

            self._sensors = {self._sensor_names[n]: (P6RGBCamera, self.cfg.width, self.cfg.height)
                             for n in self.camera_names}
        self._md = None  # created lazily (first reset), one MetaDrive engine per process
        self._t = 0
        self._episode_over = True
        self._map_seed: Optional[int] = None
        self._occ: Optional[OccupancyBuilder] = None
        self._T_veh_ego: Optional[np.ndarray] = None
        self._swarm = None  # sim.vn_stress.MotorbikeSwarm when motorbike_proxies > 0
        self._traffic_patched = False

    # ------------------------------------------------------------------ properties
    @property
    def dt(self) -> float:
        return self.cfg.dt

    @property
    def image_hw(self) -> Tuple[int, int]:
        return (self.cfg.height, self.cfg.width)

    @property
    def nav_dim(self) -> int:
        return NAV_DIM

    @property
    def bev_spec(self) -> BevGridSpec:
        return self.bev

    @property
    def map_seed(self) -> Optional[int]:
        return self._map_seed

    @property
    def render_backend(self) -> str:
        """Requested GL backend: ``software`` (forced llvmpipe) or ``hardware``."""
        return self.cfg.render_backend

    @property
    def gl_renderer(self) -> Optional[str]:
        """GL_RENDERER string of the context the cameras were rendered with; None until the engine has started."""
        return self._gl_renderer

    @property
    def nvidia_gl_libs(self) -> list:
        """NVIDIA GL/EGL libraries mapped into the process at the renderer check (empty when none). Provenance only."""
        return list(self._nvidia_gl_libs)

    @property
    def renderer_mismatch(self) -> Optional[bool]:
        """True when the rendered GL renderer contradicts ``render_backend`` (or could not be queried while rendering).

        None when nothing is rendered or the engine has not started yet. Data from a run with True must not be mixed
        with data from another renderer; the dataset metadata string carries both values (:attr:`render_method`).
        """
        if not self.cfg.render or not self._gl_renderer_queried:
            return None
        return self._renderer_mismatch_flag

    @property
    def render_method(self) -> str:
        """Provenance string for dataset metadata: backend, GL renderer actually used, scene MSAA."""
        from .gl_backend import gl_method_string

        if not self.cfg.render:
            return "no rendering (render=false)"
        renderer = self._gl_renderer if self._gl_renderer_queried else None
        return gl_method_string(self.cfg.render_backend, renderer, self.cfg.msaa_samples)

    def _query_gl_renderer(self) -> Optional[str]:
        """GL_RENDERER from Panda3D's graphics state guardian of the MetaDrive window/buffer (None if unavailable)."""
        try:
            win = self._md.engine.win
            gsg = win.get_gsg() if win is not None else None
            return None if gsg is None else str(gsg.get_driver_renderer())
        except Exception:  # the query is a provenance check; a failure is reported as a mismatch, not raised
            return None

    def _note_gl_renderer(self, renderer: Optional[str]) -> None:
        """Record the renderer and run the backend guard.

        Without ``require_renderer_regex`` (and without the Mesa pin) a mismatch is loud (log + RuntimeWarning) and never
        raises; the collector then refuses the scene. With ``require_renderer_regex``, or with
        ``render_backend="hardware"`` + ``hardware_egl_vendor="mesa"``, a refused renderer raises
        :class:`RendererGuardError` from ``reset`` (and from every later reset of this env). Under the Mesa pin an
        NVIDIA renderer string or mapped NVIDIA GL libraries are refused as well.
        """
        import warnings

        self._gl_renderer_queried = True
        self._gl_renderer = None if renderer is None else str(renderer)
        backend = self.cfg.render_backend
        if self._gl_renderer is None:
            mismatch = True
            text = "GL renderer could not be queried after the engine started (cannot verify the backend)"
        else:
            mismatch = bool(renderer_mismatch(backend, self._gl_renderer))
            text = f"GL renderer {self._gl_renderer!r} does not match render_backend={backend!r}"
        self._renderer_mismatch_flag = mismatch

        refusal = None
        pattern = self.cfg.require_renderer_regex
        if pattern:
            if not renderer_matches(pattern, self._gl_renderer):
                refusal = f"GL renderer {self._gl_renderer!r} does not match require_renderer_regex {pattern!r}"
        if backend == "hardware" and self.cfg.hardware_egl_vendor == "mesa":
            if names_nvidia(self._gl_renderer):
                refusal = refusal or f"GL renderer {self._gl_renderer!r} names NVIDIA under hardware_egl_vendor=mesa"
            self._nvidia_gl_libs = nvidia_gl_libs_mapped()
            if self._nvidia_gl_libs:
                refusal = refusal or ("NVIDIA GL libraries are mapped under hardware_egl_vendor=mesa: "
                                      f"{self._nvidia_gl_libs}")
        if refusal is not None:
            self._guard_error = RendererGuardError(
                f"RENDERER REFUSED: {refusal}. Nothing rendered by this GL context may be written.")
            logger.error("%s", self._guard_error)
            raise self._guard_error
        if mismatch:
            msg = (f"RENDERER MISMATCH: {text}. Frames from this run must not be mixed with frames rendered by another "
                   f"GL setup (see env.renderer_mismatch / env.render_method).")
            logger.error(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=3)
        else:
            logger.info("render backend %s verified: GL renderer %r", backend, self._gl_renderer)

    # ------------------------------------------------------------------ engine lifecycle
    def _build_md_env(self):
        from metadrive.envs.metadrive_env import MetaDriveEnv

        md_cfg = dict(
            use_render=False,
            image_observation=bool(self.cfg.render),
            show_interface=False,
            show_logo=False,
            sensors=dict(self._sensors),
            vehicle_config=dict(image_source=self._sensor_names[self.camera_names[0]]) if self.cfg.render else {},
            agent_observation=NullObservation,
            map=int(self.cfg.map),
            start_seed=0,
            num_scenarios=int(self.cfg.num_scenarios),
            traffic_density=float(self.cfg.traffic_density),
            on_continuous_line_done=bool(self.cfg.on_continuous_line_done),
            decision_repeat=int(self.cfg.decision_repeat),
            physics_world_step_size=float(self.cfg.physics_world_step_size),
            window_size=(int(self.cfg.width), int(self.cfg.height)),
            norm_pixel=False,
            log_level=self.cfg.log_level,
        )
        return MetaDriveEnv(md_cfg)

    def close(self) -> None:
        self._swarm = None  # the engine owns the proxy objects and destroys them on close
        if self._md is not None:
            self._md.close()
            self._md = None
        self._episode_over = True

    # ------------------------------------------------------------------ reset / step
    def reset(self, map_seed: int) -> P6Observation:
        """Start a new episode on MetaDrive map ``map_seed`` and return the first observation (frame 0)."""
        if self._guard_error is not None:
            raise self._guard_error  # a refused renderer stays refused for every later reset of this env
        if self._md is None:
            self._md = self._build_md_env()
        seed = int(map_seed)
        if not (0 <= seed < self.cfg.num_scenarios):
            raise ValueError(f"map_seed {seed} outside [0, {self.cfg.num_scenarios})")
        if self.cfg.traffic_profile != "default" or self._traffic_patched:
            from .vn_stress import apply_traffic_profile

            apply_traffic_profile(self.cfg.traffic_profile)  # before reset: the traffic manager spawns on reset
            self._traffic_patched = True
        if self._swarm is not None:
            self._swarm.clear()
            self._swarm = None
        self._md.reset(seed=seed)
        # MetaDrive's asset loader sets PYTHONUTF8="on" (invalid) in this process, which makes every child Python
        # process fail at startup ("invalid PYTHONUTF8 environment variable value"). Restore a valid value.
        if os.environ.get("PYTHONUTF8") not in (None, "0", "1"):
            os.environ["PYTHONUTF8"] = "1"
        if self.cfg.render and not self._gl_renderer_queried:
            # the engine exists only after the first reset; RendererGuardError propagates from here
            self._note_gl_renderer(self._query_gl_renderer())
        ego = self._md.agent
        eng = self._md.engine
        self._T_veh_ego = T_vehicle_ego(float(ego.REAR_WHEELBASE), float(self.cfg.chassis_drop_m))
        if self.cfg.render:
            self._attach_rig(ego)
        for _ in range(int(self.cfg.settle_steps)):
            eng.step_physics_world()  # chassis settles on the ground; no camera rendering
        if int(self.cfg.motorbike_proxies) > 0:
            from .vn_stress import MotorbikeSwarm

            self._swarm = MotorbikeSwarm(eng, ego, int(self.cfg.motorbike_proxies), seed, self.dt)
            self._swarm.reset()
        if self.cfg.render:
            eng.task_manager.step()  # render once at the settled pose
        self._map_seed = seed
        self._t = 0
        self._episode_over = False
        self._build_occupancy_cache()
        return self._observation()

    def step(self, action) -> Tuple[P6Observation, P6Supervision, bool, Dict[str, Any]]:
        """Execute ``action`` for one control step. Returns (obs_{t+1}, supervision_t, done, info)."""
        if self._episode_over:
            raise RuntimeError("step() called on a finished episode; call reset() first")
        a = validate_action(action)
        ego = self._md.agent
        frame_id = self._t
        expert_a = self.expert_action()
        occ = self._occupancy_now()
        travelled_before = float(ego.navigation.travelled_length)

        if self._swarm is not None:
            self._swarm.before_step()
        t_md0 = time.perf_counter()
        _raw_obs, _reward, _term, _trunc, info = self._md.step(a)
        t_md_step = time.perf_counter() - t_md0

        ego = self._md.agent
        self._t += 1
        # contact with a motorbike proxy (MetaDrive crash_human) counts as a vehicle collision
        crash_proxy = self._swarm is not None and bool(info.get("crash_human", False) or getattr(ego, "crash_human", False))
        crash_vehicle = bool(info.get("crash_vehicle", False)) or crash_proxy
        crash_object = bool(info.get("crash_object", False) or info.get("crash_building", False))
        out_of_road = bool(info.get("out_of_road", False))
        arrive_dest = bool(info.get("arrive_dest", False))
        rc = float(np.clip(ego.navigation.route_completion, 0.0, 1.0))
        progress = float(ego.navigation.travelled_length) - travelled_before
        done = crash_vehicle or crash_object or out_of_road or arrive_dest or self._t >= int(self.cfg.max_steps)
        self._episode_over = bool(done)

        t_obs0 = time.perf_counter()
        obs = self._observation()
        t_observe = time.perf_counter() - t_obs0
        sup = P6Supervision(
            frame_id=frame_id,
            executed_action=a.copy(),
            expert_action=expert_a.copy(),
            crash_vehicle=crash_vehicle,
            crash_object=crash_object,
            out_of_road=out_of_road,
            arrive_dest=arrive_dest,
            route_completion=rc,
            progress_m=progress,
            occupancy=occ,
        )
        out_info: Dict[str, Any] = {
            "frame_id": self._t,
            "sim_time_s": self._t * self.dt,
            "route_completion": rc,
            "progress_m": progress,
            "crash_building": bool(info.get("crash_building", False)),
            "crash_motorbike_proxy": bool(crash_proxy),
            "vn_stress": self._swarm.stats() if self._swarm is not None else None,
            "crash_sidewalk": bool(info.get("crash_sidewalk", False)),
            "max_steps_reached": self._t >= int(self.cfg.max_steps),
            "terminal_reason": _terminal_reason(crash_vehicle, crash_object, out_of_road, arrive_dest,
                                                self._t >= int(self.cfg.max_steps)),
            # wall-clock split of this step: MetaDrive step (physics + render submission) and camera readback
            "t_md_step_s": t_md_step,
            "t_observe_s": t_observe,
        }
        return obs, sup, bool(done), out_info

    def expert_action(self) -> np.ndarray:
        """Privileged expert action for the CURRENT state (MetaDrive PPO expert, deterministic mean)."""
        from metadrive.examples.ppo_expert import expert

        a = np.asarray(expert(self._md.agent, deterministic=True), dtype=float).reshape(2)
        return np.clip(a, -1.0, 1.0)

    # ------------------------------------------------------------------ internals
    def _attach_rig(self, ego) -> None:
        from .metadrive_rig import attach_cameras_to_vehicle

        attach_cameras_to_vehicle(self._md.engine, ego, self.rig, self._sensor_names, self._T_veh_ego)

    def _ego_pose(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ego = self._md.agent
        rows = ego.origin.getMat(self._md.engine.render)
        T_world_veh = T_from_panda_rows([[rows.getCell(i, j) for j in range(4)] for i in range(4)])
        T_world_ego = T_world_ego_from_vehicle(T_world_veh, self._T_veh_ego)
        v = np.asarray(ego.body.get_linear_velocity(), dtype=float)
        w = np.asarray(ego.body.get_angular_velocity(), dtype=float)
        return T_world_ego, v, w

    def _observation(self) -> P6Observation:
        eng = self._md.engine
        ego = self._md.agent
        T_world_ego, v_world, w_world = self._ego_pose()
        v_ego, yaw_rate = ego_twist(T_world_ego, v_world, w_world)
        images = {}
        if self.cfg.render:
            for name in self.camera_names:
                raw = eng.get_sensor(self._sensor_names[name]).perceive(to_float=False)
                # MetaDrive/Panda readback is BGR (verified: a pure red card reads as [0, 0, 255]); ORV is RGB.
                images[name] = np.ascontiguousarray(np.asarray(raw, dtype=np.uint8)[..., ::-1])
        ego_state = EgoState(
            T_world_ego=Pose.from_matrix(T_world_ego, name="T_world_ego"),
            velocity_ego_mps=[float(x) for x in v_ego],
            yaw_rate_rps=float(yaw_rate),
        )
        nav = self._nav_vector(ego, T_world_ego, v_ego)
        return P6Observation(frame_id=self._t, sim_time_s=self._t * self.dt, images=images, ego=ego_state, nav=nav)

    def _nav_vector(self, ego, T_world_ego: np.ndarray, v_ego: np.ndarray) -> np.ndarray:
        """Route vector: waypoints in the ego frame and the PLANAR ego speed (norm of ego-frame vx, vy; p6-0.2)."""
        wp_world = self._route_waypoints_world(ego)
        inv = np.linalg.inv(T_world_ego)
        pts = np.hstack([wp_world, np.zeros((wp_world.shape[0], 1)), np.ones((wp_world.shape[0], 1))])
        wp_ego = (pts @ inv.T)[:, :2]
        speed = ego_planar_speed(v_ego)
        return nav_vector({"waypoints_ego_m": wp_ego, "ego_speed_mps": speed})

    def _route_waypoints_world(self, ego) -> np.ndarray:
        """``NAV_K`` route points at ``NAV_SPACING_M`` arc-length steps along the reference lane(s), world xy."""
        nav = ego.navigation
        cur = nav.current_ref_lanes[0]
        nxt = nav.next_ref_lanes
        s = float(cur.local_coordinates(ego.position)[0])
        pts = []
        for _ in range(NAV_K):
            s += NAV_SPACING_M
            while s > float(cur.length) and nxt:
                s -= float(cur.length)
                cur = nxt[0]
                nxt = None  # one road transition is enough for a 25 m look-ahead
            s_c = float(np.clip(s, 0.0, float(cur.length)))
            pts.append(np.asarray(cur.position(s_c, 0.0), dtype=float).reshape(2))
        return np.asarray(pts, dtype=float)

    def _build_occupancy_cache(self) -> None:
        lanes = self._md.engine.current_map.road_network.get_all_lanes()
        polys = []
        for lane in lanes:
            try:
                polys.append(np.asarray(lane.polygon, dtype=float))
            except (NotImplementedError, AttributeError, ValueError):
                continue
        self._occ = OccupancyBuilder(self.bev, polys)

    def _occupancy_now(self) -> np.ndarray:
        from metadrive.component.vehicle.base_vehicle import BaseVehicle

        T_world_ego, _, _ = self._ego_pose()
        ego_xy = T_world_ego[:2, 3]
        yaw = math.atan2(T_world_ego[1, 0], T_world_ego[0, 0])
        ego = self._md.agent
        dyn, sta = [], []
        for obj in self._md.engine.get_objects().values():
            if obj is ego:
                continue
            if isinstance(obj, BaseVehicle):
                dyn.append(box_polygon(float(obj.position[0]), float(obj.position[1]), float(obj.heading_theta),
                                       float(obj.LENGTH), float(obj.WIDTH)))
        return self._occ.build(ego_xy, yaw, static_world=sta, dynamic_world=dyn)


def _terminal_reason(crash_vehicle, crash_object, out_of_road, arrive_dest, max_step) -> str:
    if crash_vehicle:
        return "crash_vehicle"
    if crash_object:
        return "crash_object"
    if out_of_road:
        return "out_of_road"
    if arrive_dest:
        return "arrive_dest"
    if max_step:
        return "max_steps"
    return "running"
