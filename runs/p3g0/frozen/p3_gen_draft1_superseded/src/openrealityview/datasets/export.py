"""Dataset WRITER for the scene layout described in docs/DATASET_SCHEMA.md.

This module writes BOTH families: inference-side files (``metadata.json``, ``calibration.json``,
``frames/<id>/timestamp.json``, ``frames/<id>/rgb/*.jpg``) and oracle-side files under
``frames/<id>/targets/``. It is used by the simulator and collectors. It is NOT imported by
``replay.py``.

Layout written::

    <dataset_dir>/
      manifest.json                         sha256 + byte size of every file (sorted, deterministic)
      scenes/<scene_id>/
        metadata.json                       SceneMetadata
        calibration.json                    RigCalibration
        .openrealityview_generated          marker: the writer may replace this directory
        frames/<000000>/
          timestamp.json                    FrameTimestamp (no target poses; see schema.py)
          rgb/<camera>.jpg                  six required cameras (+ optional)
          targets/virtual_poses.json        VirtualCameraPose list                      [ORACLE]
          targets/virtual_rgb/<pose_id>.jpg teacher views                               [ORACLE]
          targets/depth/<camera>.npz        key "depth" float16 z-depth (NaN = invalid)  [ORACLE]
          targets/semantic/<camera>.png     uint8 class ids                              [ORACLE]
          targets/instance/<camera>.png     uint16 instance ids                          [ORACLE]
          targets/actors.json               ActorRecord list                             [ORACLE]
          targets/occupancy.npz             key "grid" uint8 (2, rows, cols); see below  [ORACLE]

``occupancy.npz`` channels: 0 = occupancy class (0 free, 1 static obstacle, 2 dynamic obstacle),
1 = drivable road mask. Extra keys ``extent`` = [x_min, x_max, y_min, y_max, resolution] (ego frame).

Determinism: JSON is written with sorted keys; ``.npz`` files are written with a fixed zip
timestamp (``np.savez`` stamps the current time, which would make hashes differ between runs).
"""

from __future__ import annotations

import io
import json
import shutil
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Union

import cv2
import numpy as np

from ..geometry.warp import BevGridSpec
from .oracle_schema import OracleTargets
from .schema import SCHEMA_VERSION, InferenceFrame, RigCalibration, SceneMetadata

__all__ = [
    "MANIFEST_NAME",
    "GENERATED_MARKER",
    "frame_dir_name",
    "dump_json",
    "save_npz_deterministic",
    "encode_jpeg",
    "jpeg_roundtrip",
    "write_frame",
    "DatasetWriter",
    "sha256_file",
    "build_manifest",
]

MANIFEST_NAME = "manifest.json"
GENERATED_MARKER = ".openrealityview_generated"
_ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)


def frame_dir_name(frame_id: int) -> str:
    """Zero-padded six-digit frame directory name, e.g. ``000007``."""
    if frame_id < 0 or frame_id > 999999:
        raise ValueError("frame_id must be in 0..999999")
    return f"{int(frame_id):06d}"


def dump_json(path: Union[str, Path], obj) -> None:
    """Write JSON with sorted keys and a trailing newline (byte-stable)."""
    text = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    Path(path).write_bytes(text.encode("utf-8"))


def save_npz_deterministic(path: Union[str, Path], arrays: Dict[str, np.ndarray]) -> None:
    """Compressed ``.npz`` with a fixed zip timestamp (byte-identical for identical arrays)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name in sorted(arrays):
            inner = io.BytesIO()
            np.save(inner, np.ascontiguousarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=_ZIP_EPOCH)
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, inner.getvalue())
    Path(path).write_bytes(buf.getvalue())


def encode_jpeg(rgb: np.ndarray, quality: int = 90) -> bytes:
    """Encode an RGB uint8 image as JPEG bytes (OpenCV expects BGR internally)."""
    arr = np.asarray(rgb)
    if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("encode_jpeg expects HxWx3 uint8 RGB")
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(arr[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def jpeg_roundtrip(rgb: np.ndarray, quality: int = 90) -> np.ndarray:
    """What a disk replay would decode for this image (lossy JPEG round trip)."""
    data = encode_jpeg(rgb, quality)
    bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    return np.ascontiguousarray(bgr[..., ::-1])


def sha256_file(path: Union[str, Path]) -> str:
    import hashlib

    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _png_bytes(arr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", np.ascontiguousarray(arr))
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()


#: Optional P3-G0 actor keys. They are omitted from actors.json when unset, so datasets without them are byte-identical.
_OPTIONAL_ACTOR_KEYS = ("body_clearance_m", "parts")


def _actor_json(actor) -> dict:
    """``ActorRecord`` as JSON-ready dict; optional keys that are unset are left out entirely."""
    d = actor.model_dump(mode="json")
    for key in _OPTIONAL_ACTOR_KEYS:
        if d.get(key) is None:
            d.pop(key, None)
    return d


def write_frame(
    scene_dir: Path,
    inference: InferenceFrame,
    oracle: OracleTargets,
    bev: BevGridSpec,
    jpeg_quality: int = 90,
    depth_dtype=np.float16,
) -> Path:
    """Write one synchronized frame (inference files and oracle targets) under ``scene_dir``."""
    if inference.frame_id != oracle.frame_id:
        raise ValueError("inference and oracle frame ids differ; refusing to write a mismatched frame")
    fdir = scene_dir / "frames" / frame_dir_name(inference.frame_id)
    rgb_dir = fdir / "rgb"
    tdir = fdir / "targets"
    for d in (rgb_dir, tdir / "virtual_rgb", tdir / "depth", tdir / "semantic", tdir / "instance"):
        d.mkdir(parents=True, exist_ok=True)

    dump_json(fdir / "timestamp.json", inference.timestamp.model_dump(mode="json"))
    for name in inference.rig.cameras:
        if name in inference.images:
            (rgb_dir / f"{name}.jpg").write_bytes(encode_jpeg(inference.images[name], jpeg_quality))

    dump_json(tdir / "virtual_poses.json", [p.model_dump(mode="json") for p in oracle.virtual_poses])
    for pose_id, img in sorted(oracle.virtual_rgb.items()):
        (tdir / "virtual_rgb" / f"{pose_id}.jpg").write_bytes(encode_jpeg(img, jpeg_quality))
    for name in sorted(oracle.depth):
        save_npz_deterministic(tdir / "depth" / f"{name}.npz", {"depth": np.asarray(oracle.depth[name]).astype(depth_dtype)})
    for name in sorted(oracle.semantic):
        (tdir / "semantic" / f"{name}.png").write_bytes(_png_bytes(np.asarray(oracle.semantic[name]).astype(np.uint8)))
    for name in sorted(oracle.instance):
        (tdir / "instance" / f"{name}.png").write_bytes(_png_bytes(np.asarray(oracle.instance[name]).astype(np.uint16)))
    if oracle.part:
        (tdir / "part").mkdir(parents=True, exist_ok=True)
        for name in sorted(oracle.part):
            (tdir / "part" / f"{name}.png").write_bytes(_png_bytes(np.asarray(oracle.part[name]).astype(np.uint8)))
    dump_json(tdir / "actors.json", [_actor_json(a) for a in oracle.actors])
    if oracle.occupancy is None:
        raise ValueError("oracle occupancy is required for the teacher layout")
    grid = np.asarray(oracle.occupancy).astype(np.uint8)
    extent = np.array([bev.x_min, bev.x_max, bev.y_min, bev.y_max, bev.resolution], dtype=float)
    save_npz_deterministic(tdir / "occupancy.npz", {"grid": grid, "extent": extent})
    return fdir


def build_manifest(dataset_dir: Path, dataset_name: str, dataset_version: str) -> dict:
    """Hash every file under ``dataset_dir`` except the manifest itself."""
    files = {}
    for p in sorted(dataset_dir.rglob("*")):
        if not p.is_file() or p.name == MANIFEST_NAME:
            continue
        rel = p.relative_to(dataset_dir).as_posix()
        files[rel] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset_name": dataset_name,
        "dataset_version": dataset_version,
        "hash_algorithm": "sha256",
        "file_count": len(files),
        "total_bytes": int(sum(v["bytes"] for v in files.values())),
        "files": files,
    }


class DatasetWriter:
    """Writes scenes into ``<dataset_dir>/scenes/<scene_id>`` and then a manifest.

    The writer only deletes a scene directory that carries the ``GENERATED_MARKER`` file it
    created itself. A pre-existing scene directory without the marker raises instead.
    """

    def __init__(
        self,
        dataset_dir: Union[str, Path],
        dataset_name: str,
        bev: BevGridSpec,
        jpeg_quality: int = 90,
        dataset_version: str = SCHEMA_VERSION,
    ):
        self.dataset_dir = Path(dataset_dir)
        self.dataset_name = dataset_name
        self.bev = bev
        self.jpeg_quality = int(jpeg_quality)
        self.dataset_version = dataset_version
        self.dataset_dir.mkdir(parents=True, exist_ok=True)

    def begin_scene(self, metadata: SceneMetadata, rig: RigCalibration) -> Path:
        scene_dir = self.dataset_dir / "scenes" / metadata.scene_id
        if scene_dir.exists():
            if not (scene_dir / GENERATED_MARKER).exists():
                raise FileExistsError(
                    f"{scene_dir} exists and is not a generated scene (no {GENERATED_MARKER}); refusing to overwrite"
                )
            shutil.rmtree(scene_dir)  # only our own generated output
        (scene_dir / "frames").mkdir(parents=True)
        (scene_dir / GENERATED_MARKER).write_text("generated by openrealityview DatasetWriter\n", encoding="utf-8")
        dump_json(scene_dir / "metadata.json", metadata.model_dump(mode="json"))
        dump_json(scene_dir / "calibration.json", rig.model_dump(mode="json"))
        return scene_dir

    def write_frame(self, scene_dir: Path, inference: InferenceFrame, oracle: OracleTargets) -> Path:
        return write_frame(scene_dir, inference, oracle, self.bev, self.jpeg_quality)

    def finalize(self) -> Path:
        manifest = build_manifest(self.dataset_dir, self.dataset_name, self.dataset_version)
        path = self.dataset_dir / MANIFEST_NAME
        dump_json(path, manifest)
        return path


@dataclass(frozen=True)
class WriteStats:
    scene_dir: Path
    n_frames: int
    seconds: float
    per_frame_s: float


def write_scene_from_simulator(
    writer: DatasetWriter,
    sim,
    scene_id: str,
    split: str,
    n_frames: Optional[int] = None,
    progress: Optional[Callable[[int, int], None]] = None,
) -> WriteStats:
    """Render ``n_frames`` from a :class:`SyntheticSimulator` and write them as one scene."""
    n = int(n_frames if n_frames is not None else sim.n_frames)
    t0 = time.perf_counter()
    meta = sim.scene_metadata(scene_id=scene_id, split=split)
    scene_dir = writer.begin_scene(meta, sim.rig_calibration)
    for fid in range(n):
        inf, ora = sim.render(fid)
        writer.write_frame(scene_dir, inf, ora)
        if progress is not None:
            progress(fid, n)
    dt = time.perf_counter() - t0
    return WriteStats(scene_dir=scene_dir, n_frames=n, seconds=dt, per_frame_s=dt / max(n, 1))
