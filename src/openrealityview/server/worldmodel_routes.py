"""GET-only REST routes for an offline P6 world-model trace ("Reality View looks into the world model's mind").

Mounted only when ``create_app(..., wm_trace_dir=...)`` is given (see app.py). Trace format and labels:
``server/worldmodel_schemas.py``; trace writer: ``scripts/p6_make_wm_trace.py``.

    GET /api/v1/wm/status                              trace meta and labels
    GET /api/v1/wm/frames                              frame count and per-frame summary
    GET /api/v1/wm/frames/{index}                      chosen action, best plan, top-k candidates, costs, warning
    GET /api/v1/wm/frames/{index}/occupancy.bin        imagined BEV occupancy over the horizon (ORVO v1 binary)
    GET /api/v1/wm/frames/{index}/camera/{name}.jpg    one camera image of the replayed frame

Safety: the frame index is an int path parameter bounds-checked against the trace; every per-frame file name is built
from that integer only; camera names are whitelisted (REQUIRED_CAMERA_NAMES); the camera JPEG is read with
``datasets.replay.guarded_read_bytes``, which refuses oracle and target paths. This module imports no simulator, no
oracle module and no torch; it reads only the trace directory and the scene's inference files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from ..datasets.replay import guarded_read_bytes
from ..geometry.calibration import REQUIRED_CAMERA_NAMES
from .schemas import API_VERSION
from .worldmodel_schemas import (
    DATA_LABEL,
    GPU_RUN_LABEL,
    GPU_TRAINED_LABEL,
    ORACLE_INPUT_NOTE,
    RENDER_MODE,
    TRACE_JSON,
    TRAINED_CHECKPOINT_LABELS,
    TRAJECTORY_MODEL,
    VIEW_MODE_PREDICTED,
    VIEW_MODE_UNTRAINED,
    WM_TRACE_FORMAT,
    pack_occupancy_header,
)

__all__ = ["make_worldmodel_router", "WmTrace", "WmTraceError"]


class WmTraceError(RuntimeError):
    """The trace directory is missing, malformed, or its labels are inconsistent. Refused at app creation."""


class WmTrace:
    """Read-only view of one trace directory. Loads ``trace.json`` once; per-frame files are read on request."""

    def __init__(self, trace_dir: Path, scene_dir: Optional[Path] = None) -> None:
        self.dir = Path(trace_dir).resolve()
        path = self.dir / TRACE_JSON
        if not path.is_file():
            raise WmTraceError(f"no {TRACE_JSON} in {self.dir}")
        try:
            self.meta: Dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise WmTraceError(f"{path}: unreadable: {exc}") from exc
        if self.meta.get("trace_format") != WM_TRACE_FORMAT:
            raise WmTraceError(f"{path}: trace_format {self.meta.get('trace_format')!r} != {WM_TRACE_FORMAT!r}")
        labels = self.meta.get("labels") or {}
        view_mode = labels.get("view_mode")
        ckpt_label = labels.get("checkpoint_label")
        eff_label = labels.get("checkpoint_label_effective", ckpt_label)
        if eff_label != ckpt_label:
            # the only promotion the trace builder may record (worldmodel_schemas.effective_checkpoint_label)
            if (ckpt_label, eff_label) != (GPU_RUN_LABEL, GPU_TRAINED_LABEL):
                raise WmTraceError(f"{path}: checkpoint label {ckpt_label!r} cannot become {eff_label!r}")
            ckpt_label = eff_label
        if view_mode not in (VIEW_MODE_UNTRAINED, VIEW_MODE_PREDICTED):
            raise WmTraceError(f"{path}: unknown view_mode {view_mode!r}")
        if view_mode == VIEW_MODE_PREDICTED and ckpt_label not in TRAINED_CHECKPOINT_LABELS:
            raise WmTraceError(f"{path}: NEURAL_PREDICTED with checkpoint label {ckpt_label!r} is refused")
        if labels.get("render_mode") != RENDER_MODE or labels.get("trajectory_model") != TRAJECTORY_MODEL:
            raise WmTraceError(f"{path}: render_mode / trajectory_model labels are not the P6 contract")
        if labels.get("data_label") != DATA_LABEL:
            raise WmTraceError(f"{path}: data_label {labels.get('data_label')!r} is not {DATA_LABEL}")
        self.frames = list(self.meta.get("frames") or [])
        if not self.frames:
            raise WmTraceError(f"{path}: no frames")
        for n, row in enumerate(self.frames):
            if int(row.get("index", -1)) != n:
                raise WmTraceError(f"{path}: frame row {n} has index {row.get('index')}")
        scene_meta = self.meta.get("scene") or {}
        recorded = scene_meta.get("path")
        self.scene_dir: Optional[Path] = Path(scene_dir).resolve() if scene_dir is not None else (
            Path(recorded) if recorded else None)
        self.scene_available = bool(self.scene_dir and (self.scene_dir / "metadata.json").is_file())
        self.view_mode: str = view_mode

    @property
    def count(self) -> int:
        return len(self.frames)

    def check_index(self, index: int) -> Dict[str, Any]:
        if not (0 <= index < self.count):
            raise HTTPException(status_code=404, detail=f"frame index {index} out of range [0, {self.count})")
        return self.frames[index]

    def read_frame_json(self, row: Dict[str, Any]) -> Dict[str, Any]:
        return self._read_inside(row["file"], lambda p: json.loads(p.read_text(encoding="utf-8")))

    def read_frame_occupancy(self, row: Dict[str, Any]) -> tuple:
        def _load(p: Path):
            with np.load(p, allow_pickle=False) as z:
                return np.asarray(z["occ_class"], dtype=np.uint8), np.asarray(z["drivable_q"], dtype=np.uint8)
        return self._read_inside(row["npz"], _load)

    def _read_inside(self, rel: str, fn):
        p = (self.dir / rel).resolve()
        if not p.is_relative_to(self.dir):  # defence in depth: names come from the trace, not from requests
            raise HTTPException(status_code=500, detail="trace index points outside the trace directory")
        if not p.is_file():
            raise HTTPException(status_code=404, detail=f"trace file missing: {rel}")
        return fn(p)

    def labels(self) -> Dict[str, Any]:
        lab = dict(self.meta.get("labels") or {})
        lab["oracle_input"] = ORACLE_INPUT_NOTE
        return lab


def make_worldmodel_router(trace_dir: Any, scene_dir: Any = None) -> APIRouter:
    """Build the router for one trace. Raises :class:`WmTraceError` if the trace is not usable."""
    trace = WmTrace(Path(trace_dir), Path(scene_dir) if scene_dir is not None else None)
    router = APIRouter(prefix="/api/v1/wm")
    probe = trace.meta.get("probe") or {}
    planner = trace.meta.get("planner") or {}
    warning = trace.meta.get("warning") or {}
    label_headers = {"X-ORV-Api-Version": API_VERSION, "X-ORV-View-Mode": trace.view_mode,
                     "X-ORV-Data-Label": DATA_LABEL, "X-ORV-Render-Mode": RENDER_MODE}

    @router.get("/status")
    def wm_status() -> Dict[str, Any]:
        ckpt = dict(trace.meta.get("checkpoint") or {})
        if "path" in ckpt:
            ckpt["path"] = Path(str(ckpt["path"])).name  # file name only; the absolute path stays in trace.json
        return {
            "api_version": API_VERSION,
            "type": "wm_status",
            "trace_format": WM_TRACE_FORMAT,
            "view_mode": trace.view_mode,
            "labels": trace.labels(),
            "checkpoint": ckpt,
            "scene": {k: v for k, v in (trace.meta.get("scene") or {}).items() if k not in ("path", "frame_ids")},
            "scene_available": trace.scene_available,
            "planner": planner,
            "probe": probe,
            "warning": warning,
            "frame_count": trace.count,
            "camera_names": list(REQUIRED_CAMERA_NAMES),
            "summary": trace.meta.get("summary"),
            "notes": [
                "OPEN_LOOP_REPLAY: actions are the planner's choices on recorded observations; they are not executed.",
                "KINEMATIC_APPROX: trajectories are a bicycle model on the actions, not model predictions.",
                f"view_mode {trace.view_mode}: {(trace.meta.get('labels') or {}).get('view_mode_reason', '')}",
            ],
        }

    @router.get("/frames")
    def wm_frames() -> Dict[str, Any]:
        return {
            "api_version": API_VERSION,
            "type": "wm_frames",
            "view_mode": trace.view_mode,
            "frame_count": trace.count,
            "frames": [
                {"index": r["index"], "frame_id": r["frame_id"], "chosen_action": r["chosen_action"],
                 "best_cost": r["best_cost"], "safety_cost_high": r["safety_cost_high"],
                 "history_reset": r.get("history_reset", False)}
                for r in trace.frames
            ],
        }

    @router.get("/frames/{index}")
    def wm_frame(index: int) -> Dict[str, Any]:
        row = trace.check_index(index)
        body = trace.read_frame_json(row)
        body.update({
            "api_version": API_VERSION,
            "type": "wm_frame",
            "view_mode": trace.view_mode,
            "labels": trace.labels(),
            "index": index,
            "frame_count": trace.count,
            "warning_threshold": warning.get("threshold"),
            "horizon": planner.get("horizon"),
            "dt_s": planner.get("dt_s"),
        })
        return body

    @router.get("/frames/{index}/occupancy.bin")
    def wm_occupancy(index: int) -> Response:
        row = trace.check_index(index)
        cls, drv = trace.read_frame_occupancy(row)
        h, rows, cols = int(cls.shape[0]), int(cls.shape[1]), int(cls.shape[2])
        if (rows, cols) != (int(probe.get("rows", -1)), int(probe.get("cols", -1))) or cls.shape != drv.shape:
            raise HTTPException(status_code=500, detail="occupancy arrays do not match the trace probe grid")
        head = pack_occupancy_header(h, rows, cols, float(probe.get("cell_m", 1.0)), float(planner.get("dt_s", 0.2)))
        body = np.ascontiguousarray(cls).tobytes() + np.ascontiguousarray(drv).tobytes()
        return Response(content=head + body, media_type="application/octet-stream",
                        headers={**label_headers, "X-ORV-Format": "ORVO-1", "X-ORV-Frame-Index": str(index)})

    @router.get("/frames/{index}/camera/{name}.jpg")
    def wm_camera(index: int, name: str) -> Response:
        row = trace.check_index(index)
        if name not in REQUIRED_CAMERA_NAMES:
            raise HTTPException(status_code=404, detail=f"unknown camera {name!r}")
        if not trace.scene_available or trace.scene_dir is None:
            raise HTTPException(status_code=404, detail="the scene directory of this trace is not available")
        rel = f"frames/{int(row['frame_id']):06d}/rgb/{name}.jpg"
        try:
            data = guarded_read_bytes(trace.scene_dir, rel)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"camera image missing for frame {row['frame_id']}") from exc
        return Response(content=data, media_type="image/jpeg", headers=label_headers)

    return router
