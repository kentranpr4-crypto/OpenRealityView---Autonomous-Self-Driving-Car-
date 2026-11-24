"""INFERENCE loader for dataset scenes (camera-only).

This is the only dataset reader the perception and rendering code may use. It reads ONLY:

* ``metadata.json``          (parsed as ``SceneMetadata``; no oracle fields exist in it)
* ``calibration.json``       (``RigCalibration``)
* ``frames/<id>/timestamp.json``  (``FrameTimestamp``; oracle keys are dropped, never used)
* ``frames/<id>/rgb/<camera>.jpg``

Every file read goes through :func:`guarded_read_bytes`, which raises
:class:`ForbiddenInferencePathError` for any path that ``schema.is_forbidden_inference_path``
flags (anything under ``targets/``, teacher views, actors, depth/semantic/instance GT, ...).
The check is applied to the path RELATIVE to the scene directory, so a dataset stored under a
directory whose absolute path happens to contain a token is still readable.

This module must NOT import ``oracle_loader``, ``export``, ``synthetic`` or any other oracle code.
A test enforces that by parsing this file.

Causality: :class:`ReplayCursor` exposes the current frame and its history (frames <= current)
only. :meth:`ReplayInferenceLoader.history` takes an explicit index and returns frames <= index.
Nothing returns future frames relative to a query time.
"""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from .schema import (
    FrameTimestamp,
    InferenceFrame,
    RigCalibration,
    SceneMetadata,
    is_forbidden_inference_path,
)

__all__ = [
    "DEFAULT_SKEW_TOLERANCE_S",
    "ORACLE_TIMESTAMP_KEYS",
    "ForbiddenInferencePathError",
    "ReplayError",
    "guarded_read_bytes",
    "scan_frame_ids",
    "ReplayInferenceLoader",
    "ReplayCursor",
]

#: Maximum allowed spread of capture times across the cameras of one frame (seconds).
DEFAULT_SKEW_TOLERANCE_S = 0.005

#: Keys that older layouts put in timestamp.json. They are removed before parsing, never used.
ORACLE_TIMESTAMP_KEYS = ("virtual_poses", "target_poses", "targets", "virtual_rgb", "actors")


class ForbiddenInferencePathError(PermissionError):
    """Raised when inference code asks for a path that belongs to the oracle/target side."""


class ReplayError(ValueError):
    """Raised when a scene violates the inference-side contract (missing file, desync, bad image)."""


def guarded_read_bytes(scene_dir: Union[str, Path], rel_path: str) -> bytes:
    """Read a scene-relative file, refusing oracle/target paths."""
    rel = PurePosixPath(str(rel_path).replace("\\", "/")).as_posix()
    if is_forbidden_inference_path(rel):
        raise ForbiddenInferencePathError(f"inference loader refuses to open oracle path: {rel!r}")
    return (Path(scene_dir) / rel).read_bytes()


def _is_frame_dirname(name: str) -> bool:
    return len(name) == 6 and name.isdigit()


def scan_frame_ids(scene_dir: Union[str, Path]) -> List[int]:
    """Frame ids from directory NAMES under ``frames/`` (listing only; no target file is opened)."""
    fdir = Path(scene_dir) / "frames"
    if not fdir.is_dir():
        raise ReplayError(f"{fdir}: missing frames directory")
    names = sorted(p.name for p in fdir.iterdir() if p.is_dir() and _is_frame_dirname(p.name))
    return [int(n) for n in names]


class ReplayInferenceLoader:
    """Camera-only reader for one scene directory.

    Args:
        scene_dir: ``.../scenes/<scene_id>``.
        skew_tolerance_s: max allowed capture-time spread across cameras of a frame.
        strict: if True (default), any desynchronized or incomplete frame raises ``ReplayError``
            at construction. If False, such frames are skipped and listed in ``rejected``.

    Index semantics: ``len(loader)`` and ``loader[i]`` refer to accepted frames in ascending
    frame-id order.
    """

    def __init__(
        self,
        scene_dir: Union[str, Path],
        skew_tolerance_s: float = DEFAULT_SKEW_TOLERANCE_S,
        strict: bool = True,
    ):
        self.scene_dir = Path(scene_dir)
        self.skew_tolerance_s = float(skew_tolerance_s)
        self.metadata = SceneMetadata.model_validate_json(
            guarded_read_bytes(self.scene_dir, "metadata.json").decode("utf-8")
        )
        self.rig = RigCalibration.model_validate_json(
            guarded_read_bytes(self.scene_dir, "calibration.json").decode("utf-8")
        )
        self.rejected: Dict[int, str] = {}
        self.dropped_oracle_keys: Dict[int, List[str]] = {}
        self._frame_ids: List[int] = []
        self._timestamps: Dict[int, FrameTimestamp] = {}
        for fid in scan_frame_ids(self.scene_dir):
            try:
                ts = self._read_timestamp(fid)
                self._check_camera_files(fid)
            except (ReplayError, ValueError) as exc:
                if strict:
                    raise ReplayError(f"frame {fid}: {exc}") from exc
                self.rejected[fid] = str(exc)
                continue
            self._timestamps[fid] = ts
            self._frame_ids.append(fid)

    # -- helpers -----------------------------------------------------------------

    @property
    def frame_ids(self) -> List[int]:
        return list(self._frame_ids)

    @property
    def camera_names(self) -> Tuple[str, ...]:
        return tuple(self.rig.cameras.keys())

    def __len__(self) -> int:
        return len(self._frame_ids)

    def _frame_rel(self, fid: int) -> str:
        return f"frames/{fid:06d}"

    def _read_timestamp(self, fid: int) -> FrameTimestamp:
        rel = f"{self._frame_rel(fid)}/timestamp.json"
        raw = json.loads(guarded_read_bytes(self.scene_dir, rel).decode("utf-8"))
        dropped = [k for k in ORACLE_TIMESTAMP_KEYS if k in raw]
        for k in dropped:
            raw.pop(k)
        if dropped:
            self.dropped_oracle_keys[fid] = dropped
        ts = FrameTimestamp.model_validate(raw)
        if ts.frame_id != fid:
            raise ReplayError(f"timestamp.frame_id {ts.frame_id} != directory id {fid}")
        for cam in self.rig.cameras:
            if cam not in ts.cameras:
                raise ReplayError(f"no capture stamp for camera {cam!r}")
            if ts.cameras[cam].frame_id != fid:
                raise ReplayError(
                    f"camera {cam!r} frame_id {ts.cameras[cam].frame_id} != frame {fid} (desynchronized)"
                )
        skew = ts.max_capture_skew_s()
        if skew > self.skew_tolerance_s:
            raise ReplayError(f"capture skew {skew:.6f} s exceeds tolerance {self.skew_tolerance_s} s")
        return ts

    def _check_camera_files(self, fid: int) -> None:
        for cam in self.rig.cameras:
            p = self.scene_dir / self._frame_rel(fid) / "rgb" / f"{cam}.jpg"
            if not p.is_file():
                raise ReplayError(f"missing image for camera {cam!r}")

    def _load_frame(self, fid: int) -> InferenceFrame:
        ts = self._timestamps[fid]
        images: Dict[str, np.ndarray] = {}
        for cam, cal in self.rig.cameras.items():
            data = guarded_read_bytes(self.scene_dir, f"{self._frame_rel(fid)}/rgb/{cam}.jpg")
            bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ReplayError(f"frame {fid}: image for {cam!r} is not decodable")
            rgb = np.ascontiguousarray(bgr[..., ::-1])
            if rgb.shape[:2] != (cal.intrinsics.height, cal.intrinsics.width):
                raise ReplayError(
                    f"frame {fid}: image {cam!r} is {rgb.shape[1]}x{rgb.shape[0]}, "
                    f"calibration says {cal.intrinsics.width}x{cal.intrinsics.height}"
                )
            images[cam] = rgb
        return InferenceFrame(frame_id=fid, timestamp=ts, rig=self.rig, images=images)

    # -- public access -------------------------------------------------------------

    def __getitem__(self, index: int) -> InferenceFrame:
        if not isinstance(index, (int, np.integer)):
            raise TypeError("index must be an integer; use frames() for iteration")
        n = len(self._frame_ids)
        i = int(index)
        if i < 0:
            i += n
        if not (0 <= i < n):
            raise IndexError(f"frame index {index} out of range for {n} frames")
        return self._load_frame(self._frame_ids[i])

    def frame_by_id(self, frame_id: int) -> InferenceFrame:
        if frame_id not in self._timestamps:
            raise KeyError(f"frame id {frame_id} not in scene")
        return self._load_frame(frame_id)

    def frames(self, start: int = 0, stop: Optional[int] = None) -> Iterator[InferenceFrame]:
        """Iterate accepted frames in ascending frame-id order (streaming; one frame in memory at a time)."""
        for i in range(start, len(self) if stop is None else min(stop, len(self))):
            yield self[i]

    def history(self, index: int, length: int) -> List[InferenceFrame]:
        """Up to ``length`` frames ending at ``index`` (inclusive). Never returns frames after ``index``."""
        if length < 1:
            raise ValueError("length must be >= 1")
        n = len(self)
        if not (0 <= index < n):
            raise IndexError(f"index {index} out of range for {n} frames")
        lo = max(0, index - length + 1)
        return [self[i] for i in range(lo, index + 1)]

    def cursor(self) -> "ReplayCursor":
        return ReplayCursor(self)


class ReplayCursor:
    """Causal playback: ``advance()`` moves forward one frame; ``history(n)`` sees only the past.

    This is the interface a live/streaming perception loop should use. It has no way to look at
    frames that have not been advanced to yet.
    """

    def __init__(self, loader: ReplayInferenceLoader):
        self._loader = loader
        self._index = -1

    @property
    def index(self) -> int:
        return self._index

    @property
    def finished(self) -> bool:
        return self._index >= len(self._loader) - 1

    def advance(self) -> InferenceFrame:
        if self.finished:
            raise StopIteration("end of scene")
        self._index += 1
        return self._loader[self._index]

    def history(self, length: int) -> List[InferenceFrame]:
        if self._index < 0:
            return []
        return self._loader.history(self._index, length)
