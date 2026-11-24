"""ORACLE_DEBUG store and REST routes. Simulator ground truth, NOT camera-only.

Separation rules
* This module is the only server code that holds oracle data. It is never passed to a
  :class:`~openrealityview.server.session.Session` pipeline, and no camera/geometry route reads it.
* The store keeps only SUMMARIES per frame: actor records, teacher pose metadata and encoded
  teacher JPEGs. Depth, semantic, instance and occupancy arrays are dropped immediately.
* Every response is stamped ``mode = ORACLE_DEBUG`` (JSON body) and ``X-ORV-Mode: ORACLE_DEBUG``
  (header, including binary JPEG). The WebSocket endpoint never serves oracle data.
* Synthetic source: the oracle half of the simulator pair is routed here at render time.
  Replay source: the scene's ``frames/<id>/targets`` is loaded lazily via ``OracleTargetLoader``.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse, Response

from .schemas import (
    ActorOut,
    OracleActorsResponse,
    OraclePoseOut,
    OracleStatusResponse,
    OracleTeacherListing,
)

__all__ = ["ORACLE_LABEL", "OracleStore", "make_oracle_router"]

ORACLE_LABEL = (
    "ORACLE_DEBUG: simulator ground truth and teacher views. NOT CAMERA-ONLY. "
    "Not eligible for camera-only claims. Never mixed into CAMERA_GEOMETRY or NEURAL_UNTRAINED output."
)
_ORACLE_HEADERS = {"X-ORV-Mode": "ORACLE_DEBUG", "X-ORV-Not-Camera-Only": "1"}


@dataclass
class OracleSummary:
    index: int
    frame_id: int
    actors: List[ActorOut]
    poses: List[OraclePoseOut]
    teacher_jpeg: Dict[str, bytes] = field(default_factory=dict)


def _summarize(index: int, frame_id: int, targets: Any, jpeg_quality: int) -> OracleSummary:
    actors: List[ActorOut] = []
    for a in getattr(targets, "actors", []) or []:
        T = np.asarray(a.T_world_actor.matrix(), dtype=float)
        yaw = math.atan2(float(T[1, 0]), float(T[0, 0]))
        actors.append(ActorOut(
            actor_id=int(a.actor_id), class_name=str(a.class_name), is_dynamic=bool(a.is_dynamic),
            center_world=[float(v) for v in T[:3, 3]], yaw_world_rad=float(yaw),
            extent_m=[float(v) for v in a.extent_m],
        ))
    poses: List[OraclePoseOut] = []
    jpegs: Dict[str, bytes] = {}
    rgb_map = getattr(targets, "virtual_rgb", {}) or {}
    for p in getattr(targets, "virtual_poses", []) or []:
        poses.append(OraclePoseOut(
            pose_id=str(p.pose_id), yaw_deg=float(p.yaw_deg), pitch_deg=float(p.pitch_deg),
            height_m=float(p.height_m), follow_distance_m=float(p.follow_distance_m),
            fov_h_deg=float(p.fov_h_deg), width=int(p.width), height=int(p.height),
        ))
        rgb = rgb_map.get(p.pose_id)
        if rgb is not None:
            bgr = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
            if ok:
                jpegs[str(p.pose_id)] = buf.tobytes()
    return OracleSummary(index=index, frame_id=int(frame_id), actors=actors, poses=poses, teacher_jpeg=jpegs)


class OracleStore:
    """Bounded per-frame oracle summaries. Thread-safe."""

    def __init__(self, maxsize: int = 16, jpeg_quality: int = 90):
        self._maxsize = int(maxsize)
        self._jpeg_quality = int(jpeg_quality)
        self._lock = threading.Lock()
        self._items: "OrderedDict[int, OracleSummary]" = OrderedDict()
        self._source: Any = None
        self._available = False
        self._reason: Optional[str] = None

    # -- wiring -------------------------------------------------------------------------

    def attach(self, source: Any) -> None:
        """Bind the data source (called once by create_app after the session exists)."""
        self._source = source
        if source.name == "synthetic":
            self._available, self._reason = True, None
            return
        scene_dir = Path(source.scene_dir)
        fid = source.frame_id(0)
        tdir = scene_dir / "frames" / f"{fid:06d}" / "targets"
        if tdir.is_dir():
            self._available, self._reason = True, None
        else:
            self._available = False
            self._reason = f"scene has no targets/ directory for frame {fid}: oracle data unavailable"

    @property
    def available(self) -> bool:
        return self._available

    @property
    def reason(self) -> Optional[str]:
        return self._reason

    # -- inputs -------------------------------------------------------------------------

    def put_from_targets(self, index: int, targets: Any) -> None:
        """Synthetic path: receive the oracle half of a simulator pair and keep only its summary."""
        summary = _summarize(int(index), int(getattr(targets, "frame_id", index)), targets, self._jpeg_quality)
        self._store(summary)

    def _store(self, summary: OracleSummary) -> None:
        with self._lock:
            self._items[summary.index] = summary
            self._items.move_to_end(summary.index)
            while len(self._items) > self._maxsize:
                self._items.popitem(last=False)

    def get(self, index: int) -> OracleSummary:
        with self._lock:
            hit = self._items.get(index)
            if hit is not None:
                self._items.move_to_end(index)
                return hit
        if not self._available or self._source is None:
            raise HTTPException(status_code=503, detail={"mode": "ORACLE_DEBUG", "message": self._reason})
        if self._source.name == "synthetic":
            # Evicted: regenerate the pair deterministically. The inference half is discarded here.
            _, targets = self._source.load(index)
            self.put_from_targets(index, targets)
        else:
            from ..datasets.oracle_loader import OracleLoadError, OracleTargetLoader

            fid = self._source.frame_id(index)
            try:
                targets = OracleTargetLoader(self._source.scene_dir).load(fid)
            except OracleLoadError as exc:
                raise HTTPException(status_code=503, detail={"mode": "ORACLE_DEBUG", "message": str(exc)}) from exc
            self._store(_summarize(index, fid, targets, self._jpeg_quality))
        with self._lock:
            return self._items[index]


def _oracle_json(model: Any, status: int = 200) -> JSONResponse:
    return JSONResponse(content=model.model_dump(mode="json"), status_code=status, headers=_ORACLE_HEADERS)


def make_oracle_router(session: Any, store: OracleStore) -> APIRouter:
    router = APIRouter(prefix="/api/v1/oracle", tags=["oracle_debug"])

    def _check(index: int) -> int:
        if not (0 <= index < session.frame_count):
            raise HTTPException(status_code=404, detail=f"frame index {index} out of range")
        return index

    @router.get("/status", response_model=OracleStatusResponse)
    def oracle_status() -> JSONResponse:
        return _oracle_json(OracleStatusResponse(
            label=ORACLE_LABEL, available=store.available, reason=store.reason,
            source=session.source.name, frame_count=session.frame_count,
        ))

    @router.get("/frames/{index}/actors", response_model=OracleActorsResponse)
    def oracle_actors(index: int) -> JSONResponse:
        i = _check(index)
        s = store.get(i)
        return _oracle_json(OracleActorsResponse(label=ORACLE_LABEL, frame_id=s.frame_id, index=i,
                                                 actors=s.actors))

    @router.get("/frames/{index}/teacher", response_model=OracleTeacherListing)
    def oracle_teacher_listing(index: int) -> JSONResponse:
        i = _check(index)
        s = store.get(i)
        return _oracle_json(OracleTeacherListing(label=ORACLE_LABEL, frame_id=s.frame_id, index=i,
                                                 poses=s.poses))

    @router.get("/frames/{index}/teacher.jpg")
    def oracle_teacher_jpg(index: int, pose: Optional[str] = Query(default=None)) -> Response:
        i = _check(index)
        s = store.get(i)
        if not s.poses:
            raise HTTPException(status_code=404, detail="no teacher poses for this frame")
        pid = pose or s.poses[0].pose_id
        data = s.teacher_jpeg.get(pid)
        if data is None:
            raise HTTPException(status_code=404, detail=f"unknown teacher pose {pid!r}")
        return Response(content=data, media_type="image/jpeg",
                        headers={**_ORACLE_HEADERS, "X-ORV-Pose-Id": pid})

    return router
