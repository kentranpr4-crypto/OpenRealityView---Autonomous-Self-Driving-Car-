"""Dataset and scene validators (completeness, sync, calibration, leakage, hashes).

``validate_target(path)`` accepts either a dataset directory (contains ``scenes/``) or a single
scene directory (contains ``metadata.json``). It returns a :class:`ValidationReport`. Errors make
``report.ok`` False; the CLI ``scripts/check_dataset.py`` exits non-zero in that case.

Checks
    * layout: required files exist; frame directory names are six digits
    * completeness: all rig cameras have an RGB JPEG that decodes at the calibrated size
    * timing: frame id in dir name == timestamp.frame_id == every camera stamp; capture skew
      <= tolerance; sim time strictly increasing with frame id
    * oracle leakage in the inference file: ``timestamp.json`` must not contain target keys
    * targets (optional): teacher views, depth, semantic, instance, actors, occupancy present and decodable
    * calibration sanity: reuses ``geometry.calibration.check_rig`` on the stored calibration
    * manifest: every listed file exists with the recorded sha256 and size; no unlisted files
    * split leakage: one scene_id or one seed must not appear in two splits
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from pydantic import ValidationError

from ..geometry.calibration import REQUIRED_CAMERA_NAMES, CameraParams, RigParams, check_rig
from .export import MANIFEST_NAME, build_manifest, sha256_file
from .oracle_schema import ActorRecord
from .replay import DEFAULT_SKEW_TOLERANCE_S, ORACLE_TIMESTAMP_KEYS
from .schema import FrameTimestamp, RigCalibration, SceneMetadata, VirtualCameraPose

__all__ = [
    "Issue",
    "ValidationReport",
    "validate_scene",
    "validate_dataset",
    "validate_target",
    "verify_manifest",
    "check_split_leakage",
    "rig_params_from_calibration",
]


@dataclass(frozen=True)
class Issue:
    severity: str  # "error" | "warning" | "info"
    code: str
    where: str
    message: str


@dataclass
class ValidationReport:
    target: str
    issues: List[Issue] = field(default_factory=list)
    stats: Dict[str, object] = field(default_factory=dict)

    def add(self, severity: str, code: str, where: str, message: str) -> None:
        self.issues.append(Issue(severity, code, where, message))

    def error(self, code: str, where: str, message: str) -> None:
        self.add("error", code, where, message)

    @property
    def errors(self) -> List[Issue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def extend(self, other: "ValidationReport") -> None:
        self.issues.extend(other.issues)
        for k, v in other.stats.items():
            self.stats.setdefault(k, v)

    def to_text(self) -> str:
        lines = [f"validation target: {self.target}"]
        for k in sorted(self.stats):
            lines.append(f"  {k}: {self.stats[k]}")
        for it in self.issues:
            lines.append(f"  [{it.severity.upper()}] {it.code} @ {it.where}: {it.message}")
        lines.append(f"RESULT: {'PASS' if self.ok else 'FAIL'} ({len(self.errors)} error(s), "
                     f"{sum(1 for i in self.issues if i.severity == 'warning')} warning(s))")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "target": self.target,
            "ok": self.ok,
            "stats": self.stats,
            "issues": [asdict(i) for i in self.issues],
        }


# ---------------------------------------------------------------------------


def rig_params_from_calibration(cal: RigCalibration) -> RigParams:
    """Rebuild runtime :class:`RigParams` from the stored calibration (for ``check_rig``)."""
    cams = {}
    for name, c in cal.cameras.items():
        intr = c.intrinsics
        K = np.array([[intr.fx, 0.0, intr.cx], [0.0, intr.fy, intr.cy], [0.0, 0.0, 1.0]])
        cams[name] = CameraParams(
            name=name,
            valid=c.valid,
            width=intr.width,
            height=intr.height,
            K=K,
            dist=intr.distortion.as_array(),
            T_ego_cam=c.T_ego_camera.matrix(),
        )
    return RigParams(name="stored_calibration", schema_version=cal.schema_version,
                     axis_convention=cal.axis_convention, cameras=cams)


def _load_json(path: Path, report: ValidationReport, code: str, where: str):
    if not path.is_file():
        report.error("MISSING_FILE", where, f"{path.name} not found")
        return None
    try:
        return json.loads(path.read_bytes().decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        report.error(code, where, f"invalid JSON: {exc}")
        return None


def _is_scene_dir(p: Path) -> bool:
    return (p / "metadata.json").is_file() and (p / "calibration.json").is_file()


def _frame_dirs(scene_dir: Path, report: ValidationReport) -> List[Tuple[int, Path]]:
    fdir = scene_dir / "frames"
    if not fdir.is_dir():
        report.error("MISSING_FILE", str(scene_dir), "frames/ directory missing")
        return []
    out = []
    for p in sorted(fdir.iterdir()):
        if not p.is_dir():
            continue
        if len(p.name) != 6 or not p.name.isdigit():
            report.error("BAD_FRAME_DIR", str(p), "frame directory name must be six digits")
            continue
        out.append((int(p.name), p))
    return out


def validate_scene(
    scene_dir: Union[str, Path],
    *,
    skew_tolerance_s: float = DEFAULT_SKEW_TOLERANCE_S,
    check_targets: bool = True,
) -> ValidationReport:
    """Validate one scene directory (no manifest check; see :func:`validate_dataset`)."""
    scene_dir = Path(scene_dir)
    report = ValidationReport(target=str(scene_dir))
    rel_scene = scene_dir.name

    # --- metadata and calibration -------------------------------------------------
    meta_raw = _load_json(scene_dir / "metadata.json", report, "BAD_JSON", f"{rel_scene}/metadata.json")
    meta = None
    if meta_raw is not None:
        try:
            meta = SceneMetadata.model_validate(meta_raw)
        except ValidationError as exc:
            report.error("SCHEMA", f"{rel_scene}/metadata.json", str(exc).splitlines()[0])
    cal_raw = _load_json(scene_dir / "calibration.json", report, "BAD_JSON", f"{rel_scene}/calibration.json")
    cal = None
    if cal_raw is not None:
        cams_present = set(cal_raw.get("cameras", {}).keys())
        missing = sorted(set(REQUIRED_CAMERA_NAMES) - cams_present)
        if missing:
            report.error("MISSING_CAMERA", f"{rel_scene}/calibration.json", f"required cameras absent: {missing}")
        try:
            cal = RigCalibration.model_validate(cal_raw)
        except ValidationError as exc:
            report.error("SCHEMA", f"{rel_scene}/calibration.json", str(exc).splitlines()[0])
    if cal is not None:
        problems = check_rig(rig_params_from_calibration(cal))
        for pr in problems:
            report.error("CALIB_SANITY", f"{rel_scene}/calibration.json", pr)
        report.stats["cameras"] = sorted(cal.cameras.keys())
    if meta is not None:
        report.stats["scene_id"] = meta.scene_id
        report.stats["split"] = meta.split
        report.stats["seed"] = meta.seed
        report.stats["is_synthetic_fixture"] = meta.is_synthetic_fixture
        if meta.is_synthetic_fixture:
            report.add("info", "SYNTHETIC", rel_scene, "synthetic fixture: illustration, not real perception evidence")
    if cal is None:
        return report
    cam_names = sorted(cal.cameras.keys())

    # --- frames ----------------------------------------------------------------------
    frames = _frame_dirs(scene_dir, report)
    report.stats["frames"] = len(frames)
    if not frames:
        report.error("NO_FRAMES", rel_scene, "scene has no frames")
    prev_time: Optional[float] = None
    prev_id: Optional[int] = None
    for fid, fdir in frames:
        where = f"{rel_scene}/frames/{fdir.name}"
        ts_raw = _load_json(fdir / "timestamp.json", report, "BAD_JSON", f"{where}/timestamp.json")
        if ts_raw is None:
            continue
        leaked = [k for k in ORACLE_TIMESTAMP_KEYS if k in ts_raw]
        if leaked:
            report.error("ORACLE_KEY_IN_TIMESTAMP", f"{where}/timestamp.json",
                         f"target keys must live under targets/: {leaked}")
            for k in leaked:
                ts_raw.pop(k)
        try:
            ts = FrameTimestamp.model_validate(ts_raw)
        except ValidationError as exc:
            report.error("SCHEMA", f"{where}/timestamp.json", str(exc).splitlines()[0])
            continue
        if ts.frame_id != fid:
            report.error("FRAME_ID_DIR_MISMATCH", f"{where}/timestamp.json",
                         f"frame_id {ts.frame_id} != directory {fid}")
        for cam in cam_names:
            st = ts.cameras.get(cam)
            if st is None:
                report.error("MISSING_STAMP", f"{where}/timestamp.json", f"no capture stamp for {cam}")
                continue
            if st.frame_id != ts.frame_id:
                report.error("FRAME_ID_MISMATCH", f"{where}/timestamp.json",
                             f"{cam} frame_id {st.frame_id} != frame {ts.frame_id} (desynchronized)")
        skew = ts.max_capture_skew_s()
        if skew > skew_tolerance_s:
            report.error("CAPTURE_SKEW", f"{where}/timestamp.json",
                         f"capture skew {skew:.6f} s > tolerance {skew_tolerance_s} s")
        if prev_time is not None and not (ts.sim_time_s > prev_time):
            report.error("NON_MONOTONIC_TIME", f"{where}/timestamp.json",
                         f"sim_time {ts.sim_time_s} not greater than previous {prev_time}")
        if prev_id is not None and fid <= prev_id:
            report.error("NON_MONOTONIC_ID", where, "frame ids must strictly increase")
        prev_time, prev_id = ts.sim_time_s, fid

        for cam in cam_names:
            img = fdir / "rgb" / f"{cam}.jpg"
            if not img.is_file():
                report.error("MISSING_FILE", f"{where}/rgb/{cam}.jpg", "camera image missing")
                continue
            arr = cv2.imdecode(np.frombuffer(img.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if arr is None:
                report.error("UNDECODABLE", f"{where}/rgb/{cam}.jpg", "image does not decode")
                continue
            intr = cal.cameras[cam].intrinsics
            if arr.shape[:2] != (intr.height, intr.width):
                report.error("IMAGE_SIZE_MISMATCH", f"{where}/rgb/{cam}.jpg",
                             f"{arr.shape[1]}x{arr.shape[0]} != calibrated {intr.width}x{intr.height}")

        if check_targets:
            _check_targets(fdir, where, cam_names, report)

    report.stats["frame_ids_contiguous"] = bool(
        frames and [f for f, _ in frames] == list(range(frames[0][0], frames[0][0] + len(frames)))
    )
    return report


#: Tolerance (m) for the P3-G0 part-geometry consistency checks (JSON stores floats, so this is not 0).
_PART_TOL_M = 1e-4


def _check_part_geometry(rec: ActorRecord, where: str, report: ValidationReport) -> None:
    """Optional P3-G0 fields. Absent fields are not checked (old datasets have none).

    With ``parts``: exactly one body, one cabin and four wheels; every part box lies inside the whole-vehicle box
    ``extent_m``; each wheel bottom is on the road (the whole box bottom); with ``body_clearance_m``, the body sill is
    that height above the road.
    """
    if rec.parts is None and rec.body_clearance_m is None:
        return
    half = np.asarray(rec.extent_m, dtype=float) / 2.0
    if rec.parts is not None:
        kinds = sorted(p.part for p in rec.parts)
        if kinds != sorted(["body", "cabin", "wheel", "wheel", "wheel", "wheel"]):
            report.error("PART_COUNT", where, f"actor {rec.actor_id}: parts {kinds}, expected body, cabin, 4 wheels")
        for p in rec.parts:
            c = np.asarray(p.centre_actor_m, dtype=float)
            h = np.asarray(p.extent_m, dtype=float) / 2.0
            if np.any(np.abs(c) + h > half + _PART_TOL_M):
                report.error("PART_OUTSIDE_BBOX", where, f"actor {rec.actor_id}: {p.part} box exceeds the whole-vehicle box")
            bottom = c[2] - h[2]
            if p.part == "wheel" and abs(bottom + half[2]) > _PART_TOL_M:
                report.error("WHEEL_NOT_ON_ROAD", where, f"actor {rec.actor_id}: wheel bottom {bottom + half[2]:.5f} m above road")
            if p.part == "body" and rec.body_clearance_m is not None:
                sill = bottom + half[2]
                if abs(sill - float(rec.body_clearance_m)) > _PART_TOL_M:
                    report.error("CLEARANCE_MISMATCH", where,
                                 f"actor {rec.actor_id}: body sill {sill:.5f} m vs body_clearance_m {rec.body_clearance_m}")


def _check_part_maps(tdir: Path, where: str, cam_names: Sequence[str], report: ValidationReport) -> None:
    """``targets/part/<camera>.png`` (P3-G0): present for every rig camera, decodable, same shape as the semantic map."""
    for cam in cam_names:
        p = tdir / "part" / f"{cam}.png"
        if not p.is_file():
            report.error("MISSING_FILE", f"{where}/targets/part/{cam}.png", "part map missing")
            continue
        arr = cv2.imdecode(np.frombuffer(p.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        sem_p = tdir / "semantic" / f"{cam}.png"
        sem = cv2.imdecode(np.frombuffer(sem_p.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED) if sem_p.is_file() else None
        if arr is None:
            report.error("UNDECODABLE", f"{where}/targets/part/{cam}.png", "part map undecodable")
            continue
        if sem is not None and arr.shape != sem.shape:
            report.error("SCHEMA", f"{where}/targets/part/{cam}.png", f"shape {arr.shape} differs from semantic {sem.shape}")
        if int(arr.max(initial=0)) > 3:
            report.error("SCHEMA", f"{where}/targets/part/{cam}.png", "part code above 3 (PART_WHEEL)")


def _check_targets(fdir: Path, where: str, cam_names: Sequence[str], report: ValidationReport) -> None:
    tdir = fdir / "targets"
    if not tdir.is_dir():
        report.error("MISSING_FILE", f"{where}/targets", "targets/ directory missing")
        return
    poses_raw = _load_json(tdir / "virtual_poses.json", report, "BAD_JSON", f"{where}/targets/virtual_poses.json")
    if poses_raw is not None:
        for p_raw in poses_raw:
            try:
                pose = VirtualCameraPose.model_validate(p_raw)
            except ValidationError as exc:
                report.error("SCHEMA", f"{where}/targets/virtual_poses.json", str(exc).splitlines()[0])
                continue
            img = tdir / "virtual_rgb" / f"{pose.pose_id}.jpg"
            if not img.is_file():
                report.error("MISSING_FILE", f"{where}/targets/virtual_rgb/{pose.pose_id}.jpg", "teacher view missing")
                continue
            arr = cv2.imdecode(np.frombuffer(img.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if arr is None or arr.shape[:2] != (pose.height, pose.width):
                report.error("UNDECODABLE", f"{where}/targets/virtual_rgb/{pose.pose_id}.jpg",
                             "teacher view undecodable or wrong size")
    acts = _load_json(tdir / "actors.json", report, "BAD_JSON", f"{where}/targets/actors.json")
    if acts is not None:
        for a in acts:
            try:
                rec = ActorRecord.model_validate(a)
            except ValidationError as exc:
                report.error("SCHEMA", f"{where}/targets/actors.json", str(exc).splitlines()[0])
                break
            _check_part_geometry(rec, f"{where}/targets/actors.json", report)
    for cam in cam_names:
        for sub, suffix in (("depth", ".npz"), ("semantic", ".png"), ("instance", ".png")):
            if not (tdir / sub / f"{cam}{suffix}").is_file():
                report.error("MISSING_FILE", f"{where}/targets/{sub}/{cam}{suffix}", "teacher map missing")
    if (tdir / "part").is_dir():
        _check_part_maps(tdir, where, cam_names, report)
    occ = tdir / "occupancy.npz"
    if not occ.is_file():
        report.error("MISSING_FILE", f"{where}/targets/occupancy.npz", "occupancy missing")
    else:
        try:
            with np.load(occ, allow_pickle=False) as z:
                g = z["grid"]
                if g.ndim != 3 or g.shape[0] != 2:
                    report.error("SCHEMA", f"{where}/targets/occupancy.npz", f"grid shape {g.shape}, expected (2, rows, cols)")
        except Exception as exc:  # noqa: BLE001 - report any decode failure
            report.error("UNDECODABLE", f"{where}/targets/occupancy.npz", str(exc))


def check_split_leakage(scenes: Iterable[Tuple[str, str, int]]) -> List[Issue]:
    """``scenes``: iterable of ``(scene_id, split, seed)``. Same scene_id or seed across splits fails."""
    by_id: Dict[str, set] = {}
    by_seed: Dict[int, set] = {}
    for sid, split, seed in scenes:
        by_id.setdefault(sid, set()).add(split)
        by_seed.setdefault(seed, set()).add(split)
    issues: List[Issue] = []
    for sid, splits in sorted(by_id.items()):
        if len(splits) > 1:
            issues.append(Issue("error", "SPLIT_LEAKAGE", f"scene {sid}", f"scene_id appears in splits {sorted(splits)}"))
    for seed, splits in sorted(by_seed.items()):
        if len(splits) > 1:
            issues.append(Issue("error", "SPLIT_LEAKAGE", f"seed {seed}", f"seed appears in splits {sorted(splits)}"))
    return issues


def verify_manifest(dataset_dir: Union[str, Path], report: ValidationReport) -> None:
    """Check every manifest entry (existence, size, sha256) and look for unlisted files."""
    root = Path(dataset_dir)
    mpath = root / MANIFEST_NAME
    if not mpath.is_file():
        report.error("MANIFEST_MISSING", MANIFEST_NAME, "no manifest.json; hashes cannot be verified")
        return
    try:
        manifest = json.loads(mpath.read_bytes().decode("utf-8"))
    except ValueError as exc:
        report.error("BAD_JSON", MANIFEST_NAME, f"invalid JSON: {exc}")
        return
    files = manifest.get("files", {})
    report.stats["manifest_files"] = len(files)
    for rel, meta in sorted(files.items()):
        p = root / rel
        if not p.is_file():
            report.error("MISSING_FILE", rel, "listed in manifest but missing on disk")
            continue
        if p.stat().st_size != meta.get("bytes"):
            report.error("HASH_MISMATCH", rel, f"size {p.stat().st_size} != manifest {meta.get('bytes')}")
            continue
        digest = sha256_file(p)
        if digest != meta.get("sha256"):
            report.error("HASH_MISMATCH", rel, "sha256 differs from manifest (file modified or corrupted)")
    on_disk = {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and p.name != MANIFEST_NAME
    }
    for rel in sorted(on_disk - set(files)):
        report.error("UNLISTED_FILE", rel, "file present on disk but not in manifest")


def validate_dataset(
    dataset_dir: Union[str, Path],
    *,
    skew_tolerance_s: float = DEFAULT_SKEW_TOLERANCE_S,
    check_targets: bool = True,
    check_manifest: bool = True,
) -> ValidationReport:
    root = Path(dataset_dir)
    report = ValidationReport(target=str(root))
    scenes_dir = root / "scenes"
    if not scenes_dir.is_dir():
        report.error("LAYOUT", str(root), "no scenes/ directory")
        return report
    scene_dirs = sorted(p for p in scenes_dir.iterdir() if p.is_dir())
    if not scene_dirs:
        report.error("NO_SCENES", str(root), "no scenes found")
    keys: List[Tuple[str, str, int]] = []
    for sd in scene_dirs:
        sub = validate_scene(sd, skew_tolerance_s=skew_tolerance_s, check_targets=check_targets)
        report.issues.extend(sub.issues)
        report.stats.setdefault("scenes", []).append(sd.name)
        meta_path = sd / "metadata.json"
        if meta_path.is_file():
            try:
                m = SceneMetadata.model_validate_json(meta_path.read_bytes().decode("utf-8"))
                keys.append((m.scene_id, m.split, m.seed))
            except ValueError:
                pass
    report.issues.extend(check_split_leakage(keys))
    report.stats["n_scenes"] = len(scene_dirs)
    report.stats["splits"] = sorted({k[1] for k in keys})
    if check_manifest:
        verify_manifest(root, report)
    return report


def validate_target(path: Union[str, Path], **kwargs) -> ValidationReport:
    """Dataset dir (has ``scenes/``) or single scene dir (has ``metadata.json``)."""
    p = Path(path)
    if (p / "scenes").is_dir():
        return validate_dataset(p, **kwargs)
    if _is_scene_dir(p):
        skew = kwargs.get("skew_tolerance_s", DEFAULT_SKEW_TOLERANCE_S)
        ct = kwargs.get("check_targets", True)
        rep = validate_scene(p, skew_tolerance_s=skew, check_targets=ct)
        if (p.parent.parent / MANIFEST_NAME).is_file() and p.parent.name == "scenes":
            verify_manifest(p.parent.parent, rep)
        return rep
    rep = ValidationReport(target=str(p))
    rep.error("LAYOUT", str(p), "neither a dataset (scenes/) nor a scene (metadata.json + calibration.json)")
    return rep
