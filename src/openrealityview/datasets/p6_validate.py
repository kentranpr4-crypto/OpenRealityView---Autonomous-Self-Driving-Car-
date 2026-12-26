"""P6 dataset validator: the existing ORV checks (unchanged) plus the P6 additions.

1. ORV checks, unchanged: ``validate_target(path, check_targets=False)`` (layout, timing, RGB decode and
   size, calibration sanity, manifest hashes, split leakage by scene id and by seed).
2. P6 checks, per scene and frame:

   * ``nav.json`` present and valid (``P6NavRecord``, ``NAV_DIM`` entries, finite, frame id matches);
   * ``targets/p6_step.json`` present and valid (``P6StepTargets``: actions finite and within [-1, 1],
     route completion in [0, 1], frame id and sim time match ``timestamp.json``);
   * ``targets/occupancy.npz``: ``grid`` shape ``(2, rows, cols)`` equal to the BEV spec, channel 0 in
     {0, 1, 2}, channel 1 in {0, 1}, ``extent`` equal to ``configs/bev.yaml``;
   * scene metadata: split in the allowed set, dataset_version in ``P6_ACCEPTED_DATASET_VERSIONS`` (``p6-0.1`` and
     ``p6-0.2``), generator tag present; all scenes of one directory carry the same dataset_version;
   * p6-0.2 scenes: ``episode_done.json`` present, schema-valid, frame count equal to the frame directories;
   * optional ``require_renderer_regex``: the GL renderer in each scene's generator string (``GL renderer='...'``)
     must match the regex (e.g. "Intel" for the local iGPU run). Every scene is checked, not a sample.

Oracle files are read here on purpose (this is a dataset checker, not an inference path).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional, Union

import numpy as np
from pydantic import ValidationError

from ..geometry.warp import BevGridSpec
from .p6_oracle_loader import P6StepTargets
from .p6_schema import NAV_DIM, P6_ACCEPTED_DATASET_VERSIONS, P6_DATASET_VERSION, P6_SPLITS, P6NavRecord
from .validate import ValidationReport, validate_target

__all__ = ["validate_p6_dataset", "BEV_YAML_DEFAULT", "renderer_from_generator"]

BEV_YAML_DEFAULT = Path(__file__).resolve().parents[3] / "configs" / "bev.yaml"
_P6_GENERATOR_TAG = "openrealityview.sim.metadrive"
_P6_EPISODE_DONE_NAME = "episode_done.json"
_P6_EPISODE_DONE_SCHEMA = "p6-episode-done/1"
_GL_RENDERER_RE = re.compile(r"GL renderer=(?:'((?:[^'\\]|\\.)*)'|\"((?:[^\"\\]|\\.)*)\"|NOT_QUERIED)")


def renderer_from_generator(generator: str) -> Optional[str]:
    """The GL renderer string recorded in ``SceneMetadata.generator`` (``repr`` form), or None if absent/NOT_QUERIED."""
    m = _GL_RENDERER_RE.search(str(generator))
    if m is None:
        return None
    return m.group(1) if m.group(1) is not None else m.group(2)


def _scene_dirs(path: Path):
    if (path / "scenes").is_dir():
        return sorted(p for p in (path / "scenes").iterdir() if p.is_dir())
    if (path / "metadata.json").is_file():
        return [path]
    return []


def _first_line(exc: ValidationError) -> str:
    return str(exc).splitlines()[0] if str(exc) else "invalid"


def _check_occupancy(path: Path, where: str, bev: BevGridSpec, report: ValidationReport) -> None:
    try:
        with np.load(path, allow_pickle=False) as z:
            grid = np.asarray(z["grid"])
            extent = np.asarray(z["extent"], dtype=float) if "extent" in z.files else None
    except Exception as exc:  # noqa: BLE001 - any decode problem is a finding
        report.error("P6_OCC_UNDECODABLE", where, f"occupancy.npz not readable: {exc}")
        return
    if grid.shape != (2,) + bev.shape:
        report.error("P6_OCC_SHAPE", where, f"grid shape {grid.shape}, expected {(2,) + bev.shape}")
        return
    if grid.dtype != np.uint8:
        report.error("P6_OCC_DTYPE", where, f"grid dtype {grid.dtype}, expected uint8")
    if not set(np.unique(grid[0]).tolist()) <= {0, 1, 2}:
        report.error("P6_OCC_VALUES", where, f"channel 0 values {sorted(set(np.unique(grid[0]).tolist()))} not in {{0,1,2}}")
    if not set(np.unique(grid[1]).tolist()) <= {0, 1}:
        report.error("P6_OCC_VALUES", where, f"channel 1 values {sorted(set(np.unique(grid[1]).tolist()))} not in {{0,1}}")
    want = np.array([bev.x_min, bev.x_max, bev.y_min, bev.y_max, bev.resolution], dtype=float)
    if extent is None or extent.shape != (5,) or not np.allclose(extent, want, atol=1e-9):
        report.error("P6_OCC_EXTENT", where, f"extent {None if extent is None else extent.tolist()} != BEV {want.tolist()}")


def _check_scene_renderer(meta: dict, rel: str, pattern: "re.Pattern", report: ValidationReport,
                          renderers: set) -> None:
    gen = str(meta.get("generator", ""))
    renderer = renderer_from_generator(gen)
    if renderer is None:
        report.error("P6_RENDERER", f"{rel}/metadata.json", "no GL renderer recorded in generator (NOT_QUERIED or absent)")
        return
    renderers.add(renderer)
    if pattern.search(renderer) is None:
        report.error("P6_RENDERER", f"{rel}/metadata.json",
                     f"GL renderer {renderer!r} does not match required pattern {pattern.pattern!r}")


def validate_p6_dataset(path: Union[str, Path], *, bev_yaml: Optional[Union[str, Path]] = None,
                        skew_tolerance_s: Optional[float] = None,
                        require_renderer_regex: Optional[str] = None) -> ValidationReport:
    """Validate a P6 dataset directory (has ``scenes/``) or one scene directory. See module docstring."""
    p = Path(path)
    kwargs = {"check_targets": False}
    if skew_tolerance_s is not None:
        kwargs["skew_tolerance_s"] = skew_tolerance_s
    report = validate_target(p, **kwargs)
    report.target = str(p)
    bev = BevGridSpec.from_yaml(Path(bev_yaml) if bev_yaml else BEV_YAML_DEFAULT)
    renderer_pattern = None
    if require_renderer_regex:
        try:
            renderer_pattern = re.compile(require_renderer_regex)
        except re.error as exc:
            report.error("P6_RENDERER", "args", f"invalid require_renderer_regex: {exc}")

    scenes = _scene_dirs(p)
    n_frames = 0
    splits = set()
    versions = set()
    renderers: set = set()
    n_done = 0
    if not scenes:
        report.error("P6_NO_SCENES", str(p), "no scene directories found")
    for sd in scenes:
        rel = sd.name
        meta_path = sd / "metadata.json"
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            report.error("P6_META", f"{rel}/metadata.json", f"unreadable: {exc}")
            meta = {}
        split = meta.get("split")
        splits.add(split)
        if split not in P6_SPLITS:
            report.error("P6_SPLIT", f"{rel}/metadata.json", f"split {split!r} not in {P6_SPLITS}")
        version = meta.get("dataset_version")
        versions.add(version)
        if version not in P6_ACCEPTED_DATASET_VERSIONS:
            report.error("P6_META", f"{rel}/metadata.json",
                         f"dataset_version {version!r} not in {P6_ACCEPTED_DATASET_VERSIONS!r}")
        if _P6_GENERATOR_TAG not in str(meta.get("generator", "")):
            report.error("P6_META", f"{rel}/metadata.json", f"generator does not name {_P6_GENERATOR_TAG!r}")
        if renderer_pattern is not None:
            _check_scene_renderer(meta, rel, renderer_pattern, report, renderers)
        else:
            r = renderer_from_generator(str(meta.get("generator", "")))
            if r is not None:
                renderers.add(r)
        fdirs = sorted(d for d in (sd / "frames").iterdir() if d.is_dir()) if (sd / "frames").is_dir() else []
        if version == P6_DATASET_VERSION:
            done_path = sd / _P6_EPISODE_DONE_NAME
            done = None
            if not done_path.is_file():
                report.error("P6_SCENE_INCOMPLETE", f"{rel}/{_P6_EPISODE_DONE_NAME}", "episode_done.json missing")
            else:
                try:
                    done = json.loads(done_path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    report.error("P6_SCENE_INCOMPLETE", f"{rel}/{_P6_EPISODE_DONE_NAME}", f"unreadable: {exc}")
            if isinstance(done, dict):
                n_done += 1
                if done.get("schema") != _P6_EPISODE_DONE_SCHEMA or done.get("scene_id") != rel:
                    report.error("P6_SCENE_INCOMPLETE", f"{rel}/{_P6_EPISODE_DONE_NAME}", "schema or scene_id mismatch")
                if int(done.get("n_frames", -1)) != len(fdirs):
                    report.error("P6_SCENE_INCOMPLETE", f"{rel}/{_P6_EPISODE_DONE_NAME}",
                                 f"n_frames {done.get('n_frames')} != {len(fdirs)} frame directories")
        for fdir in fdirs:
            where = f"{rel}/frames/{fdir.name}"
            n_frames += 1
            # ---- nav (inference-side file, must exist and validate)
            nav_path = fdir / "nav.json"
            if not nav_path.is_file():
                report.error("P6_NAV_MISSING", f"{where}/nav.json", "nav.json missing")
            else:
                try:
                    rec = P6NavRecord.model_validate(json.loads(nav_path.read_text(encoding="utf-8")))
                    if rec.frame_id != int(fdir.name):
                        report.error("P6_NAV_INVALID", f"{where}/nav.json", f"frame_id {rec.frame_id} != directory")
                    if len(rec.nav) != NAV_DIM:
                        report.error("P6_NAV_INVALID", f"{where}/nav.json", f"nav has {len(rec.nav)} entries, expected {NAV_DIM}")
                except (ValidationError, ValueError) as exc:
                    report.error("P6_NAV_INVALID", f"{where}/nav.json", _first_line(exc) if isinstance(exc, ValidationError) else str(exc))
            # ---- oracle step record
            tdir = fdir / "targets"
            step_path = tdir / "p6_step.json"
            if not step_path.is_file():
                report.error("P6_STEP_MISSING", f"{where}/targets/p6_step.json", "p6_step.json missing")
            else:
                try:
                    step = P6StepTargets.model_validate(json.loads(step_path.read_text(encoding="utf-8")))
                    if step.frame_id != int(fdir.name):
                        report.error("P6_STEP_INVALID", f"{where}/targets/p6_step.json", "frame_id mismatch")
                    ts_path = fdir / "timestamp.json"
                    if ts_path.is_file():
                        ts = json.loads(ts_path.read_text(encoding="utf-8"))
                        if abs(float(ts.get("sim_time_s", np.nan)) - step.sim_time_s) > 1e-9:
                            report.error("P6_STEP_INVALID", f"{where}/targets/p6_step.json", "sim_time_s differs from timestamp.json")
                except (ValidationError, ValueError) as exc:
                    report.error("P6_STEP_INVALID", f"{where}/targets/p6_step.json",
                                 _first_line(exc) if isinstance(exc, ValidationError) else str(exc))
            # ---- occupancy
            occ = tdir / "occupancy.npz"
            if not occ.is_file():
                report.error("P6_OCC_MISSING", f"{where}/targets/occupancy.npz", "occupancy.npz missing")
            else:
                _check_occupancy(occ, f"{where}/targets/occupancy.npz", bev, report)
    if len({v for v in versions}) > 1:
        report.error("P6_MIXED_VERSION", str(p), f"scenes carry several dataset versions {sorted(map(str, versions))}; "
                                                  "one directory must hold one version")
    report.stats["p6_scenes"] = len(scenes)
    report.stats["p6_frames"] = n_frames
    report.stats["p6_splits"] = sorted(s for s in splits if s is not None)
    report.stats["p6_nav_dim"] = NAV_DIM
    report.stats["p6_dataset_versions"] = sorted(str(v) for v in versions)
    report.stats["p6_scenes_with_episode_done"] = n_done
    report.stats["p6_gl_renderers"] = sorted(renderers)
    return report
