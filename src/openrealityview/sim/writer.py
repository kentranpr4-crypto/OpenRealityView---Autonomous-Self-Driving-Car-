"""Write P6 MetaDrive episodes in the ORV dataset layout (``docs/DATASET_SCHEMA.md``) plus the P6 files.

Layout written per scene::

    scenes/<scene_id>/
      metadata.json                 SceneMetadata (split, seed = MetaDrive map seed, town, generator)
      calibration.json              RigCalibration (scaled configs/cameras_6.yaml, 256 x 144)
      episode_done.json             written when the scene is closed (p6-0.2): frame count, outcome, renderer.
                                    A scene without it is incomplete and is rewritten by a resumed run.
      .openrealityview_generated    marker (DatasetWriter may replace the scene)
      frames/<000000>/
        timestamp.json              FrameTimestamp (ego state; identical capture time for all cameras)   [INFERENCE]
        rgb/<cam>.jpg               JPEG q=90, 256 x 144 RGB                                              [INFERENCE]
        nav.json                    P6NavRecord (route vector)                                            [INFERENCE]
        targets/p6_step.json        P6StepTargets (expert/executed actions, outcome flags)                [ORACLE]
        targets/occupancy.npz       grid uint8 (2, 240, 160) + extent [x_min, x_max, y_min, y_max, res]   [ORACLE]

``dataset_dir/manifest.json`` is written by :meth:`DatasetWriter.finalize` (sha256 of every file). Parallel collector
processes must not finalize: :func:`write_manifest` builds it once after all of them have finished.
"""

from __future__ import annotations

import importlib.metadata
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from ..datasets.export import DatasetWriter, dump_json, encode_jpeg, save_npz_deterministic
from ..datasets.p6_oracle_loader import P6StepTargets
from ..datasets.p6_schema import P6_DATASET_VERSION, P6NavRecord
from ..datasets.schema import CameraStamp, FrameTimestamp, SceneMetadata, rig_calibration_from_params
from ..geometry.calibration import RigParams
from ..geometry.warp import BevGridSpec
from .types import P6Observation, P6Supervision

__all__ = [
    "P6_GENERATOR_TAG",
    "EPISODE_DONE_NAME",
    "P6_EPISODE_DONE_SCHEMA",
    "metadrive_version",
    "scene_metadata",
    "write_frame",
    "P6EpisodeWriter",
    "read_episode_done",
    "scene_is_complete",
    "write_manifest",
]

P6_GENERATOR_TAG = "openrealityview.sim.metadrive"
#: Per-scene completion record, written by :meth:`P6EpisodeWriter.finish_scene` (listed in the dataset manifest).
EPISODE_DONE_NAME = "episode_done.json"
P6_EPISODE_DONE_SCHEMA = "p6-episode-done/1"


def metadrive_version() -> str:
    try:
        return importlib.metadata.version("metadrive-simulator")
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover - not installed
        return "unknown"


def scene_metadata(scene_id: str, split: str, map_seed: int, map_spec: int, dt_s: float,
                   gl_method: str) -> SceneMetadata:
    """``SceneMetadata`` for one MetaDrive episode (``is_synthetic_fixture`` False: this is simulator data).

    ``gl_method`` must be the renderer provenance the env reports AFTER its first reset (``env.render_method``).
    Before that reset the renderer is unknown and the string says ``NOT_QUERIED``: such metadata is refused here,
    so a scene can never be labelled with a renderer that was not checked.
    """
    if not gl_method or "NOT_QUERIED" in gl_method:
        raise ValueError("scene metadata needs the GL renderer that was used: pass env.render_method read after "
                         "the first reset (the renderer is not known before it)")
    return SceneMetadata(
        dataset_version=P6_DATASET_VERSION,
        scene_id=scene_id,
        split=split,
        weather="clear",
        town=f"metadrive_map{int(map_spec)}",
        seed=int(map_seed),
        generator=f"{P6_GENERATOR_TAG}; metadrive-simulator {metadrive_version()}; dt {dt_s:g} s; render {gl_method}",
        is_synthetic_fixture=False,
    )


@dataclass
class FrameTiming:
    write_s: float
    jpeg_s: float
    bytes: int


def write_frame(scene_dir: Path, obs: P6Observation, sup: P6Supervision, bev: BevGridSpec, dt_s: float,
                noise_sigma: float, noise_burst: bool, jpeg_quality: int = 90) -> FrameTiming:
    """Write one frame (inference files + oracle targets). ``obs.frame_id`` must equal ``sup.frame_id``."""
    if obs.frame_id != sup.frame_id:
        raise ValueError("observation and supervision frame ids differ")
    fid = int(obs.frame_id)
    fdir = scene_dir / "frames" / f"{fid:06d}"
    (fdir / "rgb").mkdir(parents=True, exist_ok=True)
    (fdir / "targets").mkdir(parents=True, exist_ok=True)
    nbytes = 0
    t0 = time.perf_counter()
    stamps = {name: CameraStamp(frame_id=fid, capture_time_s=float(obs.sim_time_s)) for name in obs.images}
    ts = FrameTimestamp(frame_id=fid, sim_time_s=float(obs.sim_time_s), ego=obs.ego, cameras=stamps)
    dump_json(fdir / "timestamp.json", ts.model_dump(mode="json"))
    tj = time.perf_counter()
    for name, img in obs.images.items():
        data = encode_jpeg(img, jpeg_quality)
        nbytes += len(data)
        (fdir / "rgb" / f"{name}.jpg").write_bytes(data)
    jpeg_s = time.perf_counter() - tj
    nav = P6NavRecord.from_vector(fid, obs.nav)
    dump_json(fdir / "nav.json", nav.model_dump(mode="json"))
    step = P6StepTargets(
        frame_id=fid,
        sim_time_s=float(obs.sim_time_s),
        executed_action=[float(x) for x in sup.executed_action],
        expert_action=[float(x) for x in sup.expert_action],
        noise_sigma=float(noise_sigma),
        noise_burst=bool(noise_burst),
        crash_vehicle=bool(sup.crash_vehicle),
        crash_object=bool(sup.crash_object),
        out_of_road=bool(sup.out_of_road),
        arrive_dest=bool(sup.arrive_dest),
        route_completion=float(sup.route_completion),
        progress_m=float(sup.progress_m),
    )
    dump_json(fdir / "targets" / "p6_step.json", step.model_dump(mode="json"))
    extent = np.array([bev.x_min, bev.x_max, bev.y_min, bev.y_max, bev.resolution], dtype=float)
    save_npz_deterministic(fdir / "targets" / "occupancy.npz",
                           {"grid": np.asarray(sup.occupancy, dtype=np.uint8), "extent": extent})
    return FrameTiming(write_s=time.perf_counter() - t0, jpeg_s=jpeg_s, bytes=nbytes)


class P6EpisodeWriter:
    """Holds one :class:`DatasetWriter` for a dataset directory; call :meth:`begin`, :meth:`frame`, :meth:`finish`."""

    def __init__(self, dataset_dir: Path, bev: BevGridSpec, rig: RigParams, jpeg_quality: int = 90):
        self.bev = bev
        self.rig = rig
        self.writer = DatasetWriter(dataset_dir, dataset_name="openrealityview-p6-metadrive", bev=bev,
                                    jpeg_quality=jpeg_quality, dataset_version=P6_DATASET_VERSION)
        self.jpeg_quality = jpeg_quality
        self.scene_dir: Optional[Path] = None
        self.n_frames = 0
        self.first_frame = 0
        self.bytes = 0
        self.write_s = 0.0

    def begin(self, meta: SceneMetadata, first_frame: int = 0) -> Path:
        """``first_frame``: id of the first frame written (> 0 for a scene that starts in the middle of an episode)."""
        self.scene_dir = self.writer.begin_scene(meta, rig_calibration_from_params(self.rig))
        self.first_frame = int(first_frame)
        self.n_frames = 0
        self.bytes = 0
        self.write_s = 0.0
        return self.scene_dir

    def frame(self, obs: P6Observation, sup: P6Supervision, dt_s: float, noise_sigma: float,
              noise_burst: bool) -> FrameTiming:
        if self.scene_dir is None:
            raise RuntimeError("begin() must be called before frame()")
        if obs.frame_id != self.first_frame + self.n_frames:
            raise ValueError(f"frames must be written in order: expected {self.first_frame + self.n_frames}, got {obs.frame_id}")
        timing = write_frame(self.scene_dir, obs, sup, self.bev, dt_s, noise_sigma, noise_burst, self.jpeg_quality)
        self.n_frames += 1
        self.bytes += timing.bytes
        self.write_s += timing.write_s
        return timing

    def finish_scene(self, done: Optional[dict] = None) -> Path:
        """Close the current scene: write ``episode_done.json`` (the frame count is the writer's own count) and return
        the scene directory. ``done`` holds the episode outcome and provenance (JSON-serialisable).
        """
        if self.scene_dir is None:
            raise RuntimeError("no open scene")
        d = self.scene_dir
        record = dict(done or {})
        record.update({
            "schema": P6_EPISODE_DONE_SCHEMA,
            "scene_id": d.name,
            "dataset_version": P6_DATASET_VERSION,
            "n_frames": int(self.n_frames),
            "frame_jpeg_bytes": int(self.bytes),
        })
        dump_json(d / EPISODE_DONE_NAME, record)
        self.scene_dir = None
        return d

    def finish(self) -> Path:
        """Write ``manifest.json`` for the whole dataset directory (sha256 of every file)."""
        self.scene_dir = None
        return self.writer.finalize()


def read_episode_done(scene_dir: Path) -> Optional[dict]:
    """The ``episode_done.json`` record of a scene, or None if it is missing or unreadable."""
    import json

    path = Path(scene_dir) / EPISODE_DONE_NAME
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return rec if isinstance(rec, dict) and rec.get("schema") == P6_EPISODE_DONE_SCHEMA else None


def scene_is_complete(scene_dir: Path, scene_id: str, split: str, seed: int) -> Optional[dict]:
    """Return the done record if ``scene_dir`` is a complete, generated scene of this scene id, split and seed.

    Complete means: generated marker present, ``metadata.json`` matches (scene id, split, seed, dataset version), the
    done record exists and its ``n_frames`` equals the number of frame directories, and the last frame has its six
    JPEGs and its occupancy target. Anything else returns None (the caller rewrites the scene; a directory without the
    generated marker is never touched).
    """
    import json

    from ..datasets.export import GENERATED_MARKER

    scene_dir = Path(scene_dir)
    if not scene_dir.is_dir() or not (scene_dir / GENERATED_MARKER).is_file():
        return None
    try:
        meta = json.loads((scene_dir / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (meta.get("scene_id"), meta.get("split"), meta.get("seed"), meta.get("dataset_version")) != (
            scene_id, split, int(seed), P6_DATASET_VERSION):
        return None
    rec = read_episode_done(scene_dir)
    if rec is None or rec.get("scene_id") != scene_id:
        return None
    frames = sorted(p for p in (scene_dir / "frames").iterdir() if p.is_dir()) if (scene_dir / "frames").is_dir() else []
    n = int(rec.get("n_frames", -1))
    if n < 1 or len(frames) != n or any(len(p.name) != 6 or not p.name.isdigit() for p in frames):
        return None
    last = frames[-1]
    if len(list((last / "rgb").glob("*.jpg"))) != 6 or not (last / "targets" / "occupancy.npz").is_file():
        return None
    return rec


def write_manifest(dataset_dir: Path, bev: BevGridSpec) -> Path:
    """Write ``manifest.json`` for the whole dataset directory (sha256 of every file except the manifest)."""
    return DatasetWriter(Path(dataset_dir), dataset_name="openrealityview-p6-metadrive", bev=bev,
                         dataset_version=P6_DATASET_VERSION).finalize()


def split_seed_ranges(splits: Dict[str, Dict]) -> Dict[str, range]:
    """``{split: {"seeds": [lo, hi]}}`` (inclusive bounds) -> ``{split: range(lo, hi + 1)}``."""
    out = {}
    for name, spec in splits.items():
        lo, hi = (int(spec["seeds"][0]), int(spec["seeds"][1]))
        if hi < lo:
            raise ValueError(f"split {name}: empty seed range {lo}..{hi}")
        out[name] = range(lo, hi + 1)
    return out
