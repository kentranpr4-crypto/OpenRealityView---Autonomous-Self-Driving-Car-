"""P3-G2 camera-geometry reference: load the artifacts and compare a learned model on IDENTICAL frames and masks.

NumPy only at import (``training.p3_eval`` imports numpy and cv2, never torch). Learned models are scored by the
caller, who passes NumPy probabilities; this module never runs a network.

Artifacts (written by ``scripts/p3g2_geometric_reference.py``; the release copy lives in
``manifests/geometric_reference/``)::

    REFERENCE_METRICS.json   schema, frame rule, bev_spec, aggregate metrics, artifact sha256s, code hashes
    per_frame.json           one row per scored frame: ``p3_eval.frame_metrics`` output (NaN -> null), plus
                             ``mask_digest`` (eval_cells + observable) and ``gt_digest`` (drivable, dynamic, actors)
    masks.npz                ``eval_cells`` (N, R, C) bool, ``observable`` (N, R, C) bool, ``scene_id`` (N,) str,
                             ``frame_index`` (N,) int64; row i is the frame of ``per_frame.json`` row i

Public API::

    default_reference_dir() -> Path
    load_reference(directory=None) -> GeometricReference
    mask_digest(eval_cells, observable) -> str
    gt_digest(drivable, dynamic, actors=None) -> str
    reference_rows(ref) -> list[dict]
    score_learned(ref, predictions, targets, *, name="learned") -> list[dict]
    compare_paired(learned_rows, reference_rows, metric="drv_iou", *, statistic="frame_mean", direction="higher",
                   n_resamples=2000, seed=2026) -> dict
    comparison_report(learned_rows, reference_rows) -> dict

Refusals (all subclasses of ``ReferenceError``, a ``ValueError``): a different frame set (``FrameSetMismatchError``),
different masks (``MaskMismatchError``), artifacts or targets that do not match their recorded digests
(``IntegrityError``). A comparison is never returned for these cases.

Verdicts come from ``p3_eval.paired_bootstrap``: BEATS_BASELINE, WORSE_THAN_BASELINE, NO_SIGNIFICANT_DIFFERENCE,
NOT_COMPUTABLE (protocol section 3.2; 2000 resamples, seed 2026, two-stage paired cluster bootstrap over scenes).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..training.p3_eval import aggregate, frame_metrics, paired_bootstrap

__all__ = [
    "REFERENCE_SCHEMA",
    "REFERENCE_LABEL",
    "T_HISTORY",
    "ReferenceError",
    "FrameSetMismatchError",
    "MaskMismatchError",
    "IntegrityError",
    "GeometricReference",
    "default_reference_dir",
    "load_reference",
    "mask_digest",
    "gt_digest",
    "reference_rows",
    "score_learned",
    "compare_paired",
    "comparison_report",
    "json_safe",
    "from_json_value",
]

REFERENCE_SCHEMA = "p3_geometric_reference/1"
REFERENCE_LABEL = "CAMERA_GEOMETRY_REFERENCE_P3_VAL"
#: Number of history frames T of the learned model (frames with frame_index < T-1 are never scored).
T_HISTORY = 4
#: Reference rows carry this model name.
REFERENCE_MODEL_NAME = "CAMERA_GEOMETRY"

_STRING_KEYS = ("scene_id", "split", "mask_digest", "gt_digest", "model")


class ReferenceError(ValueError):
    """Base class for refusals of this module."""


class FrameSetMismatchError(ReferenceError):
    """The two sides do not cover the same (scene_id, frame_index) pairs."""


class MaskMismatchError(ReferenceError):
    """The two sides were scored on different eval-cell or observable masks."""


class IntegrityError(ReferenceError):
    """An artifact or a target array does not match its recorded digest or schema."""


def default_reference_dir() -> Path:
    """``manifests/geometric_reference`` of the release root (``parents[3]`` of this file = release root)."""
    return Path(__file__).resolve().parents[3] / "manifests" / "geometric_reference"


def json_safe(value: Any) -> Any:
    """Recursively replace non-finite floats by None (strict JSON)."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def from_json_value(value: Any, key: str = "") -> Any:
    """Inverse of :func:`json_safe` for one frame-row field: None -> NaN for numeric fields."""
    if value is None and key not in _STRING_KEYS:
        return float("nan")
    return value


def _sha256_bytes(*chunks: bytes) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c)
    return h.hexdigest()


def mask_digest(eval_cells: np.ndarray, observable: np.ndarray) -> str:
    """sha256 over the bit-packed eval_cells and observable masks (shape and bit order included)."""
    e = np.asarray(eval_cells, dtype=bool)
    o = np.asarray(observable, dtype=bool)
    if e.shape != o.shape:
        raise ReferenceError(f"eval_cells {e.shape} and observable {o.shape} differ")
    return _sha256_bytes(str(e.shape).encode(), np.packbits(e).tobytes(), np.packbits(o).tobytes())


def gt_digest(drivable: np.ndarray, dynamic: np.ndarray, actors: Optional[Sequence[Mapping[str, Any]]] = None) -> str:
    """sha256 over the drivable and dynamic GT (0/1 uint8) and the actor list (canonical JSON)."""
    d = (np.asarray(drivable) > 0.5).astype(np.uint8)
    y = (np.asarray(dynamic) > 0.5).astype(np.uint8)
    if d.shape != y.shape:
        raise ReferenceError(f"drivable {d.shape} and dynamic {y.shape} differ")
    act = json.dumps(json_safe(list(actors)) if actors is not None else None, sort_keys=True,
                     separators=(",", ":"), allow_nan=False)
    return _sha256_bytes(str(d.shape).encode(), d.tobytes(), y.tobytes(), act.encode("utf-8"))


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class GeometricReference:
    """Loaded camera-geometry reference. All arrays are aligned with ``keys``."""

    directory: Path
    metrics: Dict[str, Any]
    keys: List[Tuple[str, int]]
    rows: List[Dict[str, Any]]
    eval_cells: np.ndarray
    observable: np.ndarray
    mask_digests: Dict[Tuple[str, int], str] = field(default_factory=dict)
    gt_digests: Dict[Tuple[str, int], str] = field(default_factory=dict)

    @property
    def bev_spec(self) -> Dict[str, float]:
        return dict(self.metrics["bev_spec"])

    @property
    def index(self) -> Dict[Tuple[str, int], int]:
        return {k: i for i, k in enumerate(self.keys)}

    def key_set(self) -> set:
        return set(self.keys)


def load_reference(directory: Optional[Union[str, Path]] = None) -> GeometricReference:
    """Load and verify the reference artifacts in ``directory`` (default: the release path).

    Verifies: schema string; sha256 of ``per_frame.json`` and ``masks.npz`` against REFERENCE_METRICS.json; the
    recomputed mask digest of every frame against its recorded ``mask_digest``; unique frame keys; mask shapes.
    """
    d = Path(directory) if directory is not None else default_reference_dir()
    metrics_path, rows_path, masks_path = d / "REFERENCE_METRICS.json", d / "per_frame.json", d / "masks.npz"
    for p in (metrics_path, rows_path, masks_path):
        if not p.is_file():
            raise IntegrityError(f"reference artifact missing: {p}")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if metrics.get("schema") != REFERENCE_SCHEMA:
        raise IntegrityError(f"schema {metrics.get('schema')!r} != {REFERENCE_SCHEMA!r}")
    recorded = metrics.get("artifact_sha256", {})
    for name, path in (("per_frame.json", rows_path), ("masks.npz", masks_path)):
        if recorded.get(name) != _file_sha256(path):
            raise IntegrityError(f"{name} sha256 does not match REFERENCE_METRICS.json")
    raw_rows = json.loads(rows_path.read_text(encoding="utf-8"))
    rows = [{k: from_json_value(v, k) for k, v in r.items()} for r in raw_rows]
    with np.load(masks_path, allow_pickle=False) as z:
        eval_cells = np.asarray(z["eval_cells"], dtype=bool)
        observable = np.asarray(z["observable"], dtype=bool)
        scene_ids = [str(s) for s in z["scene_id"]]
        frame_idx = [int(v) for v in z["frame_index"]]
    n = len(rows)
    if not (eval_cells.shape[0] == observable.shape[0] == len(scene_ids) == len(frame_idx) == n):
        raise IntegrityError("row counts of per_frame.json and masks.npz differ")
    if [(r["scene_id"], int(r["frame_index"])) for r in rows] != list(zip(scene_ids, frame_idx)):
        raise IntegrityError("per_frame.json and masks.npz are not aligned frame by frame")
    keys = list(zip(scene_ids, frame_idx))
    if len(set(keys)) != len(keys):
        raise IntegrityError("duplicate (scene_id, frame_index) in the reference")
    mdig, gdig = {}, {}
    for i, k in enumerate(keys):
        dg = mask_digest(eval_cells[i], observable[i])
        if dg != rows[i].get("mask_digest"):
            raise IntegrityError(f"mask digest of frame {k} does not match its recorded digest")
        mdig[k] = dg
        gdig[k] = str(rows[i].get("gt_digest"))
    return GeometricReference(directory=d, metrics=metrics, keys=keys, rows=rows, eval_cells=eval_cells,
                              observable=observable, mask_digests=mdig, gt_digests=gdig)


def reference_rows(ref: GeometricReference) -> List[Dict[str, Any]]:
    """The reference's own per-frame rows (copies), each carrying its mask digest and model name."""
    out = []
    for r in ref.rows:
        rr = dict(r)
        rr["model"] = REFERENCE_MODEL_NAME
        out.append(rr)
    return out


def _check_prob(a: Any, name: str, shape: Tuple[int, int]) -> np.ndarray:
    arr = np.asarray(a, dtype=float)
    if arr.shape != shape:
        raise ReferenceError(f"{name} has shape {arr.shape}, expected {shape}")
    if not np.all(np.isfinite(arr)):
        raise ReferenceError(f"{name} contains non-finite values")
    return arr


def score_learned(ref: GeometricReference, predictions: Mapping[Tuple[str, int], Mapping[str, Any]],
                  targets: Mapping[Tuple[str, int], Mapping[str, Any]], *, name: str = "learned") -> List[Dict[str, Any]]:
    """Score a learned model's per-frame probabilities on the reference frames and masks.

    ``predictions[key]`` holds ``drivable_prob`` and ``dynamic_prob`` (R, C) in [0, 1] at the 0.25 m grid
    (the LSS-BEV forward output after the x2 head upsample is already at this grid). ``targets[key]`` holds
    ``drivable``, ``dynamic`` (R, C) and ``actors`` (list of dicts as in ``p3_targets(actors=True)``, or None).

    The frame set must equal the reference frame set. The targets must reproduce the reference ``gt_digest``
    (so the scorer and the reference used the same GT). Metrics are ``p3_eval.frame_metrics`` with
    ``eval_cells`` and ``observable`` taken from the reference (threshold PROB_THRESHOLD = 0.5). Depth is not
    scored here (the reference has no depth on this grid; protocol section 4.2).
    """
    keys = set(predictions)
    if keys != ref.key_set():
        raise FrameSetMismatchError(
            f"prediction frames differ from the reference: {len(keys - ref.key_set())} extra, "
            f"{len(ref.key_set() - keys)} missing")
    if set(targets) != ref.key_set():
        raise FrameSetMismatchError("target frames differ from the reference frame set")
    shape = tuple(ref.eval_cells.shape[1:])
    spec = ref.bev_spec
    out: List[Dict[str, Any]] = []
    idx = ref.index
    for key in ref.keys:
        i = idx[key]
        tg = targets[key]
        drv_t = np.asarray(tg["drivable"])
        dyn_t = np.asarray(tg["dynamic"])
        for nm, arr in (("drivable", drv_t), ("dynamic", dyn_t)):
            if arr.shape != shape:
                raise ReferenceError(f"target {nm} for {key} has shape {arr.shape}, expected {shape}")
        g = gt_digest(drv_t, dyn_t, tg.get("actors"))
        if g != ref.gt_digests[key]:
            raise IntegrityError(f"targets of frame {key} differ from the ones the reference was scored on")
        pr = predictions[key]
        pred = {"drivable_prob": _check_prob(pr["drivable_prob"], f"drivable_prob {key}", shape),
                "dynamic_prob": _check_prob(pr["dynamic_prob"], f"dynamic_prob {key}", shape)}
        target = {"drivable": drv_t, "dynamic": dyn_t, "actors": tg.get("actors")}
        masks = {"observable": ref.observable[i], "eval_cells": ref.eval_cells[i]}
        meta = {"scene_id": key[0], "frame_index": int(key[1]), "split": ref.rows[i]["split"],
                "bev_spec": spec, "temporal_frames": T_HISTORY}
        row = frame_metrics(pred, target, masks, meta)
        row["model"] = name
        row["mask_digest"] = ref.mask_digests[key]
        out.append(row)
    return out


def _require_same_frames_and_masks(a: Sequence[Mapping[str, Any]], b: Sequence[Mapping[str, Any]]) -> None:
    ka = {(str(r["scene_id"]), int(r["frame_index"])): r for r in a}
    kb = {(str(r["scene_id"]), int(r["frame_index"])): r for r in b}
    if len(ka) != len(a) or len(kb) != len(b):
        raise FrameSetMismatchError("duplicate frames in one side")
    if set(ka) != set(kb):
        raise FrameSetMismatchError(
            f"frame sets differ: {len(set(ka) - set(kb))} only in learned, {len(set(kb) - set(ka))} only in reference")
    for k in ka:
        da, db = ka[k].get("mask_digest"), kb[k].get("mask_digest")
        if da is None or db is None:
            raise MaskMismatchError(f"frame {k} has no mask digest; refusing to compare")
        if da != db:
            raise MaskMismatchError(f"frame {k} was scored on different masks")


def compare_paired(learned_rows: Sequence[Mapping[str, Any]], reference_rows_: Sequence[Mapping[str, Any]],
                   metric: str = "drv_iou", *, statistic: str = "frame_mean",
                   direction: str = "higher", n_resamples: int = 2000, seed: int = 2026) -> Dict[str, Any]:
    """Paired cluster bootstrap of (learned - reference) on the same frames and masks.

    Raises :class:`FrameSetMismatchError` or :class:`MaskMismatchError` before any statistic is computed.
    ``metric`` is a per-frame key (``statistic="frame_mean"``, e.g. ``drv_iou``, ``dyn_iou``) or a key of
    ``p3_eval.POOLED_SPECS`` (``statistic="pooled"``). The primary endpoint is ``drv_iou`` with ``frame_mean``.
    """
    _require_same_frames_and_masks(learned_rows, reference_rows_)
    res = paired_bootstrap(list(learned_rows), list(reference_rows_), metric, statistic=statistic,
                           direction=direction, n_resamples=n_resamples, seed=seed)
    res["n_frames_compared"] = int(res["n_frames"])
    res["masks_checked"] = "mask_digest equal for every frame"
    return res


def comparison_report(learned_rows: Sequence[Mapping[str, Any]], reference_rows_: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Primary endpoint (drv_iou, frame mean) plus secondary endpoints with their own CIs (exploratory, not corrected).

    Also returns per-scene means of both sides and the paired difference. Secondary endpoints that need actors
    (dyn_iou is always present; det16 needs actors) are NOT_COMPUTABLE when their values are missing.
    """
    _require_same_frames_and_masks(learned_rows, reference_rows_)
    primary = compare_paired(learned_rows, reference_rows_, "drv_iou", statistic="frame_mean", direction="higher")
    secondary = {
        "dyn_iou_frame_mean": compare_paired(learned_rows, reference_rows_, "dyn_iou", statistic="frame_mean"),
        "drv_iou_pooled": compare_paired(learned_rows, reference_rows_, "drv_iou_pooled", statistic="pooled"),
        "det16_recall": compare_paired(learned_rows, reference_rows_, "det16_recall", statistic="pooled"),
        "det16_precision": compare_paired(learned_rows, reference_rows_, "det16_precision", statistic="pooled"),
    }
    agg_l = aggregate(list(learned_rows))
    agg_r = aggregate(list(reference_rows_))
    per_scene = {}
    for sc in agg_l["scenes"]:
        pl = agg_l["per_scene"][sc]["frame_mean"]
        pr = agg_r["per_scene"][sc]["frame_mean"]
        per_scene[sc] = {"learned_drv_iou_frame_mean": pl["drv_iou_frame_mean"],
                         "reference_drv_iou_frame_mean": pr["drv_iou_frame_mean"],
                         "diff_drv_iou_frame_mean": pl["drv_iou_frame_mean"] - pr["drv_iou_frame_mean"]}
    return {"primary": {"endpoint": "drv_iou_frame_mean", **primary},
            "secondary_exploratory": secondary,
            "per_scene": per_scene,
            "learned_aggregate_primary": agg_l["primary"],
            "reference_aggregate_primary": agg_r["primary"]}
