"""CAMERA_GEOMETRY perception pipeline: six RGB frames + calibration + ego pose -> PerceptionOutput.

Stages (each timed into ``PerceptionOutput.timings_ms``)::

    segmentation      ground / obstacle / sky labels per camera        (segmentation.py)
    depth             predicted z-depth per camera (injected estimator) (depth.py)
    lift_points       colored ego-frame points from depth              (multiview.py)
    bev_evidence      occupancy, ground votes, occlusion-aware visibility (multiview.py)
    tracks            obstacle blobs, world association, static/dynamic (tracks.py)
    temporal          ego-compensated fusion of the static layers        (temporal.py)

Causality
    ``process(frame)`` uses the current frame and the state built from earlier frames only.
    The pipeline keeps a reference to the previous frame and nothing from the future.

Modes and oracle separation
    The module imports ONLY camera-side code (geometry, schema, perception). It never imports an
    oracle or simulator module. A depth estimator is injected from outside. If that estimator
    declares ``is_oracle = True`` (the ablation estimator does, see ``oracle_ablation.py``), the
    output is labelled ``ORACLE_DEBUG`` and ``depth_source`` carries the estimator name. Such
    output must never be reported as camera-only.
"""

from __future__ import annotations

import inspect
import time
from typing import Dict, List, Optional

import cv2
import numpy as np

from ..geometry.calibration import CameraParams, RigParams
from ..geometry.warp import BevGridSpec
from .bev_grid import build_cell_maps
from .contracts import CONTRACT_VERSION, PerceptionOutput
from .depth import GroundContactDepthEstimator, stixel_inferred, stixel_runs
from .multiview import PointRayCache, assemble_point_cloud, compute_bev_evidence, lift_points
from .segmentation import SEG_DEFAULTS, GroundGeometry, GroundSegmenter
from .temporal import TEMPORAL_DEFAULTS, TemporalBevFuser
from .tracks import TRACK_DEFAULTS, BlobTracker

__all__ = ["PIPELINE_DEFAULTS", "CameraGeometryPipeline", "rig_params_from_frame"]

PIPELINE_DEFAULTS: Dict[str, object] = {
    **SEG_DEFAULTS,
    **TRACK_DEFAULTS,
    **TEMPORAL_DEFAULTS,
    "point_stride": 3,           # full-resolution pixel stride for lifted points
    "obstacle_min_z_m": 0.3,     # obstacle points below this height do not count as occupancy
    "occlusion_margin_m": 0.5,   # cells this far behind a detected obstacle are hidden
}

_CAMERA_GEOMETRY_NOTES = [
    "FLAT_ROAD_ASSUMPTION: ground hypotheses are the plane z=0 of the ego frame (curbs, slopes and bridges violate it).",
    "Obstacle depth uses a vertical-surface stixel assumption at the bottom contact (overhangs get no depth).",
]


def rig_params_from_frame(frame) -> RigParams:
    """Convert the frame's RigCalibration (pydantic, dataset contract) into runtime RigParams."""
    cams: Dict[str, CameraParams] = {}
    for name, cc in frame.rig.cameras.items():
        intr = cc.intrinsics
        cams[name] = CameraParams(
            name=name,
            valid=bool(cc.valid),
            width=int(intr.width),
            height=int(intr.height),
            K=intr.K(),
            dist=intr.distortion.as_array(),
            T_ego_cam=cc.T_ego_camera.matrix(),
        )
    return RigParams(
        name="from_frame",
        schema_version=str(frame.rig.schema_version),
        axis_convention=str(frame.rig.axis_convention),
        cameras=cams,
    )


class CameraGeometryPipeline:
    """Strictly causal camera-only BEV / depth / point-cloud pipeline."""

    def __init__(
        self,
        rig: RigParams,
        bev_spec: BevGridSpec,
        config: Optional[dict] = None,
        depth_estimator=None,
    ):
        self.rig = rig
        self.spec = bev_spec
        self.cfg: Dict[str, object] = {**PIPELINE_DEFAULTS, **(config or {})}
        self.names: List[str] = list(rig.names)

        self.geometry = GroundGeometry(rig, self.cfg)
        self.segmenter = GroundSegmenter(rig, self.cfg, geometry=self.geometry)
        if depth_estimator is None:
            depth_estimator = GroundContactDepthEstimator(rig, self.cfg, geometry=self.geometry)
        self.depth_estimator = depth_estimator
        self._est_takes_labels = "labels" in inspect.signature(depth_estimator.estimate).parameters

        is_oracle = bool(getattr(depth_estimator, "is_oracle", False))
        self.mode = "ORACLE_DEBUG" if is_oracle else "CAMERA_GEOMETRY"

        self.cell_maps = build_cell_maps(rig, bev_spec, max_range_m=float(self.cfg["max_ground_range_m"]))
        self._rays = PointRayCache(rig, stride=int(self.cfg["point_stride"]))
        self.fuser = TemporalBevFuser(bev_spec, self.cfg)
        self.tracker = BlobTracker(bev_spec, self.cfg, cam_names=self.names)
        self._prev_frame = None

    # ------------------------------------------------------------------ lifecycle
    def reset(self) -> None:
        self.segmenter.reset()
        if hasattr(self.depth_estimator, "reset"):
            self.depth_estimator.reset()
        self.fuser.reset()
        self.tracker.reset()
        self._prev_frame = None

    @classmethod
    def from_frame_rig(cls, frame, bev_spec: BevGridSpec, config: Optional[dict] = None, depth_estimator=None):
        return cls(rig_params_from_frame(frame), bev_spec, config=config, depth_estimator=depth_estimator)

    # ------------------------------------------------------------------ main entry
    def process(self, frame) -> PerceptionOutput:
        cfg = self.cfg
        timings: Dict[str, float] = {}
        t_total = time.perf_counter()
        H, W = self.spec.shape
        names = self.names
        active = [n for n in names if self.rig[n].valid]
        for n in names:
            if n not in frame.images:
                raise KeyError(f"frame {frame.frame_id} has no image for camera {n!r}")
        T_we = np.asarray(frame.ego.T_world_ego.matrix(), dtype=float)
        t_s = float(frame.sim_time_s)

        # 1. segmentation (camera pixels only)
        t0 = time.perf_counter()
        seg = self.segmenter.segment(frame)
        timings["segmentation"] = _ms(t0)

        # 2. depth from the injected estimator
        t0 = time.perf_counter()
        history = [self._prev_frame] if self._prev_frame is not None else []
        if self._est_takes_labels:
            depth_full = self.depth_estimator.estimate(frame, history, labels=seg.labels)
        else:
            depth_full = self.depth_estimator.estimate(frame, history)
        timings["depth"] = _ms(t0)

        full_size = {n: (self.rig[n].width, self.rig[n].height) for n in names}
        labels_full = {
            n: cv2.resize(seg.labels[n], full_size[n], interpolation=cv2.INTER_NEAREST) for n in names
        }
        depth_out: Dict[str, np.ndarray] = {}
        for n in names:
            d = np.asarray(depth_full[n], dtype=np.float32)
            w, h = full_size[n]
            if d.shape != (h, w):
                raise ValueError(f"depth for {n!r} must be full resolution {(h, w)}, got {d.shape}")
            if not self.rig[n].valid:
                d = np.full((h, w), np.nan, dtype=np.float32)
            depth_out[n] = d

        # Depth provenance (P25-B): pixels whose depth is a vertical-surface extension of a stixel contact.
        # Only meaningful for the camera-only stixel model; an injected (oracle) estimator has no stixels.
        depth_inferred_full: Dict[str, np.ndarray] = {}
        for n in names:
            w, h = full_size[n]
            if self.mode == "CAMERA_GEOMETRY" and self.rig[n].valid:
                lab_w = seg.labels[n]
                run_w, _ = stixel_runs(lab_w, self.geometry.cams[n].depth)
                inf_w = stixel_inferred(lab_w, run_w).astype(np.uint8)
                inf_f = cv2.resize(inf_w, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            else:
                inf_f = np.zeros((h, w), dtype=bool)
            # Contract: never True where depth is NaN. Stixel depth is NaN beyond max_ground_range_m (P25-B2).
            depth_inferred_full[n] = inf_f & np.isfinite(depth_out[n])

        # 3. lift to colored ego-frame points
        t0 = time.perf_counter()
        parts = []
        for i, n in enumerate(names):
            if n not in active:
                continue
            parts.append(lift_points(self._rays, i, n, depth_out[n], labels_full[n], frame.images[n],
                                     inferred_full=depth_inferred_full[n]))
        points = assemble_point_cloud(parts)
        timings["lift_points"] = _ms(t0)

        # 4. BEV evidence (occupancy, ground votes, occlusion-aware visibility)
        t0 = time.perf_counter()
        ev = compute_bev_evidence(
            self.spec,
            self.cell_maps,
            names,
            active,
            labels_full,
            depth_out,
            points,
            obstacle_min_z_m=float(cfg["obstacle_min_z_m"]),
            occupancy_min_points=int(cfg["occupancy_min_points"]),
            occlusion_margin_m=float(cfg["occlusion_margin_m"]),
        )
        timings["bev_evidence"] = _ms(t0)

        # 5. blobs, tracks, static/dynamic decision
        t0 = time.perf_counter()
        trk = self.tracker.update(ev, T_we, t_s)
        timings["tracks"] = _ms(t0)

        # 6. temporal fusion of static layers
        t0 = time.perf_counter()
        occ_min = int(cfg["occupancy_min_points"])
        occ_cells = ev.occ_count >= occ_min
        occ_static = occ_cells & trk.static_gate
        free = ev.ground_obs & (ev.occ_count == 0)
        road = ev.road_votes > ev.other_votes
        other = ev.other_votes > ev.road_votes
        observed_static = ev.ground_obs | occ_static
        layers = self.fuser.step(
            T_we,
            t_s,
            occ_static=occ_static,
            free=free,
            road=road,
            other=other,
            occ_any=ev.occ_count > 0,
            observed_static=observed_static,
            clear=trk.clear_mask,
        )
        timings["temporal"] = _ms(t0)

        bev = {
            "drivable": layers["drivable"],
            "static_occupancy": layers["static_occupancy"],
            "dynamic_occupancy": trk.dynamic_layer.astype(np.float32),
            "visibility": ev.visible.astype(bool),
            "confidence": layers["confidence"],
            "age_ms": layers["age_ms"],
            "source_cameras": ev.cam_mask.astype(np.uint8),
            "unknown": layers["unknown"].astype(bool),
        }
        masks = bev_masks(ev, layers["unknown"])

        notes = list(_CAMERA_GEOMETRY_NOTES) + list(seg.notes)
        if self.mode == "ORACLE_DEBUG":
            notes.insert(0, "ORACLE_DEBUG: depth comes from an injected oracle source. NOT camera-only; ablation only.")
        if trk.n_blobs:
            notes.append(f"tracks: blobs={trk.n_blobs} dynamic={trk.n_dynamic} static={trk.n_static} tentative={trk.n_tentative}")

        timings["total"] = _ms(t_total)
        out = PerceptionOutput(
            contract_version=CONTRACT_VERSION,
            mode=self.mode,
            frame_id=int(frame.frame_id),
            sim_time_s=t_s,
            T_world_ego=T_we.copy(),
            camera_names=list(names),
            bev=bev,
            tracks=trk.tracks,
            points=points,
            depth=depth_out,
            depth_source=str(getattr(self.depth_estimator, "name", "unknown")),
            timings_ms=timings,
            notes=notes,
            masks=masks,
            depth_inferred=depth_inferred_full,
            bev_spec=self.spec,
        )
        self._prev_frame = frame
        return out


def bev_masks(ev, unknown_state: np.ndarray) -> Dict[str, np.ndarray]:
    """Mutually exclusive, exhaustive BEV masks (P25-B; semantics in contracts.MASK_KEYS).

    ``unknown_state`` is the temporal fuser's ``unknown`` (True = never observed as static evidence).
    Precedence: observed > occluded > generated > unknown. ``observed`` is always inside ``visible``.
    """
    visible = np.asarray(ev.visible, dtype=bool)
    observed = np.asarray(ev.observed, dtype=bool) & visible
    frustum = np.asarray(ev.frustum, dtype=bool) if ev.frustum is not None else visible
    occluded = frustum & ~visible
    known = ~np.asarray(unknown_state, dtype=bool)
    generated = ~observed & ~occluded & known
    unk = ~observed & ~occluded & ~known
    return {"observed": observed, "occluded": occluded, "generated": generated, "unknown": unk}


def _ms(t0: float) -> float:
    return float((time.perf_counter() - t0) * 1000.0)
