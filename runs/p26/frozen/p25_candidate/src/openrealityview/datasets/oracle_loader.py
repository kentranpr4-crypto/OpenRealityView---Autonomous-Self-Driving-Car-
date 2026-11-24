"""ORACLE / TEACHER / EVALUATION loader for dataset scenes.

ORACLE_DEBUG / training / evaluation ONLY.

This module reads ``frames/<id>/targets/**`` (actors, teacher virtual views and poses, depth,
semantic and instance maps, occupancy). Its outputs must never feed a CAMERA_GEOMETRY or
NEURAL_PREDICTED result, and it must not be imported by ``replay.py`` or any camera-only
perception or rendering module. ``tests/test_dataset.py`` enforces the latter.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Dict, List, Union

import cv2
import numpy as np

from .oracle_schema import ActorRecord, OracleTargets
from .schema import VirtualCameraPose, ViewMode

__all__ = ["OracleTargetLoader", "OracleLoadError"]


class OracleLoadError(ValueError):
    """Raised when an oracle target file is missing or malformed."""


def _read(path: Path) -> bytes:
    if not path.is_file():
        raise OracleLoadError(f"missing oracle file: {path}")
    return path.read_bytes()


def _decode_png(path: Path, unchanged: bool) -> np.ndarray:
    flag = cv2.IMREAD_UNCHANGED if unchanged else cv2.IMREAD_GRAYSCALE
    arr = cv2.imdecode(np.frombuffer(_read(path), dtype=np.uint8), flag)
    if arr is None:
        raise OracleLoadError(f"not decodable: {path}")
    return arr


class OracleTargetLoader:
    """Loads :class:`OracleTargets` for a frame of a scene directory."""

    def __init__(self, scene_dir: Union[str, Path]):
        self.scene_dir = Path(scene_dir)
        if not (self.scene_dir / "metadata.json").is_file():
            raise OracleLoadError(f"{self.scene_dir}: not a scene directory")
        self._rig_cameras = self._camera_names()

    def _camera_names(self) -> List[str]:
        raw = json.loads(_read(self.scene_dir / "calibration.json").decode("utf-8"))
        return sorted(raw.get("cameras", {}).keys())

    def _fdir(self, frame_id: int) -> Path:
        return self.scene_dir / "frames" / f"{int(frame_id):06d}"

    def frame_ids(self) -> List[int]:
        fdir = self.scene_dir / "frames"
        return sorted(int(p.name) for p in fdir.iterdir() if p.is_dir() and p.name.isdigit())

    def load(self, frame_id: int) -> OracleTargets:
        """Load every oracle file of one frame. Raises :class:`OracleLoadError` on any gap."""
        tdir = self._fdir(frame_id) / "targets"
        if not tdir.is_dir():
            raise OracleLoadError(f"frame {frame_id}: no targets/ directory")

        actors_raw = json.loads(_read(tdir / "actors.json").decode("utf-8"))
        actors = [ActorRecord.model_validate(a) for a in actors_raw]

        poses_raw = json.loads(_read(tdir / "virtual_poses.json").decode("utf-8"))
        poses = [VirtualCameraPose.model_validate(p) for p in poses_raw]
        virtual_rgb: Dict[str, np.ndarray] = {}
        for p in poses:
            bgr = cv2.imdecode(np.frombuffer(_read(tdir / "virtual_rgb" / f"{p.pose_id}.jpg"), np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise OracleLoadError(f"frame {frame_id}: teacher view {p.pose_id} not decodable")
            rgb = np.ascontiguousarray(bgr[..., ::-1])
            if rgb.shape[:2] != (p.height, p.width):
                raise OracleLoadError(f"frame {frame_id}: teacher view {p.pose_id} has wrong size")
            virtual_rgb[p.pose_id] = rgb

        depth: Dict[str, np.ndarray] = {}
        semantic: Dict[str, np.ndarray] = {}
        instance: Dict[str, np.ndarray] = {}
        for cam in self._rig_cameras:
            with np.load(io.BytesIO(_read(tdir / "depth" / f"{cam}.npz")), allow_pickle=False) as z:
                depth[cam] = z["depth"].astype(np.float32)
            semantic[cam] = _decode_png(tdir / "semantic" / f"{cam}.png", unchanged=True).astype(np.uint8)
            instance[cam] = _decode_png(tdir / "instance" / f"{cam}.png", unchanged=True).astype(np.int32)

        with np.load(io.BytesIO(_read(tdir / "occupancy.npz")), allow_pickle=False) as z:
            occupancy = z["grid"].astype(np.uint8)

        return OracleTargets(
            frame_id=int(frame_id),
            actors=actors,
            virtual_poses=poses,
            virtual_rgb=virtual_rgb,
            depth=depth,
            semantic=semantic,
            instance=instance,
            occupancy=occupancy,
            mode=ViewMode.ORACLE_DEBUG,
        )

    def load_extent(self) -> np.ndarray:
        """``[x_min, x_max, y_min, y_max, resolution]`` of the BEV occupancy grid (ego frame)."""
        frame_ids = self.frame_ids()
        if not frame_ids:
            raise OracleLoadError("scene has no frames")
        with np.load(io.BytesIO(_read(self._fdir(frame_ids[0]) / "targets" / "occupancy.npz")), allow_pickle=False) as z:
            return np.asarray(z["extent"], dtype=float)
