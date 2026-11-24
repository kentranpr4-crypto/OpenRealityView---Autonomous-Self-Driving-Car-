"""P3 evaluation API for the LEARNED model (pure NumPy; no torch and no oracle-loader import at module level).

The trainer (another Peer) calls this module with NumPy arrays only. It never sees oracle objects; the caller loads
targets and passes them in. Protocol: ``docs/P3_TRAINING_PROTOCOL.md``.

Public API (the contract the trainer depends on)::

    frame_metrics(pred, target, masks, meta) -> dict         one frame; flat dict of numbers + raw counts
    aggregate(rows) -> dict                                  exact pooling (sums of counts), per-scene, per-bin tables
    paired_bootstrap(rows_a, rows_b, metric, ...) -> dict    paired two-stage cluster bootstrap (learned vs reference)
    track_metrics(per_frame_detections, per_frame_gt, ...)   CLEAR-MOT / IDF1 for ONE sequence; NOT_APPLICABLE without ids
    distance_bin_index(r) / size_bin(length_m)               the binning rules (edges are documented below)

Frame inputs (shapes are checked; all arrays are NumPy)::

    pred   : drivable_prob (R,C) float in [0,1] (finite);  dynamic_prob (R,C) same;
             optional depth_pred_m (N,Hf,Wf) expected depth in metres (NaN = no prediction; +-inf is an error)
    target : drivable (R,C) {0,1};  dynamic (R,C) {0,1};
             optional depth_m (N,Hf,Wf) metres, NaN = invalid pixel;
             optional depth_group (N,Hf,Wf) int codes {0 ground, 1 obstacle, 2 vehicle, -1 none};
             optional actors: list of dicts with keys id, class_name, is_dynamic, center_ego (x,y,z), extent (l,w,h)
    masks  : observable (R,C) bool (the loss mask);
             optional eval_cells (R,C) bool: the SCORED BEV cells. If given it is used alone (the P25 convention is
             visibility & ~unknown from the candidate pipeline); if absent the scored cells are ``observable``;
             optional depth_valid (N,Hf,Wf) bool, ANDed into the depth validity.
    meta   : scene_id (str), frame_index (int), split (str),
             bev_spec {x_min, x_max, y_min, y_max, resolution} (ego frame, row = floor((x_max-x)/res),
             col = floor((y_max-y)/res), as configs/bev.yaml);
             optional temporal_frames (int T): frames with frame_index < T-1 are refused (history frames are not scored).

Conventions
    * Empty denominators give NaN (never a fake 0 or 1). Pooled metrics sum raw counts first (ratio of sums);
      per-frame values are only averaged where the name says ``frame_mean``.
    * Unavailable inputs (no depth, no actors) give NaN counts, so pooling skips them instead of reading zeros.
    * The guard that refuses holdout/test splits lives in the data peer's ``datasets.p3_splits.assert_split_allowed``.
      The trainer must call it; this module does not repeat the check.

Definitions that were copied or reused from elsewhere are marked with their source. Differences from
``scripts/benchmark_p25.py`` are listed in ``docs/P3_TRAINING_PROTOCOL.md`` section 4.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from .baseline import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, paired_cluster_bootstrap

__all__ = [
    "SCHEMA",
    "PROB_THRESHOLD",
    "DEPTH_RANGE_LIMIT_M",
    "DIST_EDGES_M",
    "DIST_NAMES",
    "SIZE_EDGES_M",
    "SIZE_NAMES",
    "DEPTH_GROUPS",
    "GT_CLASS",
    "MATCH_RADIUS_M",
    "PRIMARY_RANGE_M",
    "MIN_DETECTION_AREA_M2",
    "PRIMARY_METRIC",
    "POOLED_SPECS",
    "frame_metrics",
    "aggregate",
    "paired_bootstrap",
    "track_metrics",
    "distance_bin_index",
    "size_bin",
    "bev_cell_centres",
    "count_keys",
]

# ----------------------------------------------------------------------------------------------- constants (pre-registered)
SCHEMA = "p3_eval/0.1"
#: Binarisation of drivable and dynamic probabilities. ``> 0.5``, as in baseline.observed_drivable_iou and P25.
PROB_THRESHOLD = 0.5
#: Depth pixels with GT depth above this are not scored (P25 ``depth.range_limit_m``, configs/p26_bench.yaml).
DEPTH_RANGE_LIMIT_M = 50.0
#: Distance bins [lo, hi) with the last bin closed at 50 m (P25 ``depth.bins_m``). Used for depth and for BEV cells,
#: GT actors and detections (range = hypot(x, y) from the ego origin).
DIST_EDGES_M = (0.0, 10.0, 20.0, 30.0, 50.0)
DIST_NAMES = ("0-10", "10-20", "20-30", "30-50")
#: Object size bins on the longest horizontal extent max(l, w): small < 4 m <= medium <= 6 m < large.
#: DESIGN_ASSUMPTION (documented in the protocol). The actor dict carries no yaw, so max(l, w) is orientation-free.
SIZE_EDGES_M = (4.0, 6.0)
SIZE_NAMES = ("small", "medium", "large")
#: Codes of ``target["depth_group"]``. Names follow P25 ``depth.classes``.
DEPTH_GROUPS = {0: "ground", 1: "obstacle", 2: "vehicle"}
#: Only actors whose ``class_name`` equals this are dynamic GT. P25 uses the same (CLASS_NAME_VEHICLE). The fixture
#: has an ``ego_vehicle`` with is_dynamic=True that is NOT in the occupancy teacher, so it must be excluded here.
GT_CLASS = "vehicle"
#: Centre-distance radius for detection <-> GT matching (P25 ``dynamic.match_radius_m`` = 4.0).
MATCH_RADIUS_M = 4.0
#: Primary detection range (P25 recall r16 = pipeline velocity validity range; reported with the full BEV region too).
PRIMARY_RANGE_M = 16.0
#: Connected components smaller than this area are not detections (DESIGN_ASSUMPTION; 1 m^2 = 16 cells at 0.25 m).
MIN_DETECTION_AREA_M2 = 1.0
#: The pre-registered primary metric (docs/P3_TRAINING_PROTOCOL.md section 3). Mean of per-frame IoU.
PRIMARY_METRIC = "drv_iou_frame_mean"
BIG = 1e6

_LAYERS = ("drv", "dyn")
_DEPTH_NAME_KEYS = ("n_gt", "n_pred", "ar", "se", "sr")
#: pooled metric name -> (numerator count keys, denominator count keys); value = sum(num) / sum(den)
POOLED_SPECS: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
    "drv_iou_pooled": (("drv_tp",), ("drv_tp", "drv_fp", "drv_fn")),
    "dyn_iou_pooled": (("dyn_tp",), ("dyn_tp", "dyn_fp", "dyn_fn")),
    "dep_absrel": (("dep_ar",), ("dep_n_pred",)),
    "det_precision": (("det_tp",), ("det_n",)),
    "det_recall": (("det_tp",), ("det_gt",)),
    "det16_precision": (("det16_tp",), ("det16_n",)),
    "det16_recall": (("det16_tp",), ("det16_gt",)),
}


def count_keys() -> List[str]:
    """Names of every additive count key written by :func:`frame_metrics` (pooled by :func:`aggregate`)."""
    keys = ["eval_cells"]
    for L in _LAYERS:
        keys += [f"{L}_tp", f"{L}_fp", f"{L}_fn"]
        for b in range(len(DIST_NAMES)):
            keys += [f"{L}_d{b}_tp", f"{L}_d{b}_fp", f"{L}_d{b}_fn"]
    for p in ["dep"] + [f"dep_d{b}" for b in range(len(DIST_NAMES))] + [f"dep_g{g}" for g in DEPTH_GROUPS.values()]:
        keys += [f"{p}_{k}" for k in _DEPTH_NAME_KEYS]
    for p in ("det", "det16"):
        keys += [f"{p}_n", f"{p}_tp", f"{p}_near", f"{p}_gt", f"{p}_gt_hit"]
    for b in range(len(DIST_NAMES)):
        keys += [f"det_gtd{b}_n", f"det_gtd{b}_hit", f"det_detd{b}_n", f"det_detd{b}_tp"]
    for s in SIZE_NAMES:
        keys += [f"det_gts_{s}_n", f"det_gts_{s}_hit"]
    return keys


# ----------------------------------------------------------------------------------------------- pure helpers
def distance_bin_index(r: Any, edges: Sequence[float] = DIST_EDGES_M) -> np.ndarray:
    """Bin index of each range value: bin b holds ``edges[b] <= r < edges[b+1]``, the last bin also includes its
    upper edge. Values outside [edges[0], edges[-1]] and NaN give -1. Edge values: 0 -> 0, 10 -> 1, 50 -> 3, 50.0001 -> -1.
    """
    r = np.asarray(r, dtype=float)
    idx = np.full(r.shape, -1, dtype=np.int64)
    nb = len(edges) - 1
    for b in range(nb):
        lo, hi = float(edges[b]), float(edges[b + 1])
        m = (r >= lo) & ((r < hi) if b < nb - 1 else (r <= hi))
        idx[m] = b
    return idx


def size_bin(length_m: float) -> str:
    """'small' for < 4 m, 'medium' for 4 m <= L <= 6 m, 'large' for > 6 m (SIZE_EDGES_M). NaN raises."""
    L = float(length_m)
    if not math.isfinite(L):
        raise ValueError(f"object length must be finite, got {length_m}")
    lo, hi = SIZE_EDGES_M
    if L < lo:
        return SIZE_NAMES[0]
    if L <= hi:
        return SIZE_NAMES[1]
    return SIZE_NAMES[2]


def _grid_shape(spec: Mapping[str, float]) -> Tuple[int, int]:
    res = float(spec["resolution"])
    if not res > 0:
        raise ValueError("bev_spec.resolution must be positive")
    R_f = (float(spec["x_max"]) - float(spec["x_min"])) / res
    C_f = (float(spec["y_max"]) - float(spec["y_min"])) / res
    R, C = int(round(R_f)), int(round(C_f))
    if abs(R - R_f) > 1e-6 or abs(C - C_f) > 1e-6 or R <= 0 or C <= 0:
        raise ValueError(f"bev_spec does not give an integer grid: {R_f} x {C_f} cells")
    return R, C


def bev_cell_centres(spec: Mapping[str, float]) -> Tuple[np.ndarray, np.ndarray]:
    """Ego-frame (x, y) of every cell centre, each (R, C). Convention of configs/bev.yaml."""
    R, C = _grid_shape(spec)
    res = float(spec["resolution"])
    x = float(spec["x_max"]) - (np.arange(R) + 0.5) * res
    y = float(spec["y_max"]) - (np.arange(C) + 0.5) * res
    X, Y = np.meshgrid(x, y, indexing="ij")
    return X, Y


def _ratio(num: float, den: float) -> float:
    if den is None or not np.isfinite(den) or den == 0:
        return float("nan")
    if not np.isfinite(num):
        return float("nan")
    return float(num) / float(den)


def _binary(a: Any, name: str, shape: Tuple[int, int]) -> np.ndarray:
    arr = np.asarray(a)
    if arr.shape != shape:
        raise ValueError(f"target {name!r} has shape {arr.shape}, expected {shape}")
    f = arr.astype(float)
    if not np.all(np.isin(f, (0.0, 1.0))):
        raise ValueError(f"target {name!r} must contain only 0 or 1")
    return f > 0.5


def _prob(a: Any, name: str, shape: Tuple[int, int]) -> np.ndarray:
    arr = np.asarray(a, dtype=float)
    if arr.shape != shape:
        raise ValueError(f"pred {name!r} has shape {arr.shape}, expected {shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"pred {name!r} contains non-finite values (a broken model output is not scored)")
    if arr.min() < 0.0 or arr.max() > 1.0:
        raise ValueError(f"pred {name!r} must lie in [0, 1]")
    return arr


# ---- Hungarian / gated matching / IDF1 / TrackScorer: copies of scripts/benchmark_p25.py (lines 316-436).
# They are copied, not imported, because benchmark_p25 is a script outside the package. tests/test_p3_eval.py checks
# that these copies return the same results as the originals on random inputs.
def hungarian(cost) -> list:
    """Minimum-cost assignment for a rectangular cost matrix (copy of benchmark_p25.hungarian). Returns (i, j) pairs."""
    C = np.asarray(cost, dtype=float)
    if C.ndim != 2 or C.size == 0:
        return []
    n, m = C.shape
    transposed = False
    if n > m:
        C = C.T
        n, m = m, n
        transposed = True
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=int)
    way = np.zeros(m + 1, dtype=int)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = C[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    pairs = [(int(p[j]) - 1, j - 1) for j in range(1, m + 1) if p[j] != 0]
    if transposed:
        pairs = [(c, r) for (r, c) in pairs]
    return sorted(pairs)


def _gated_pairs(gt_xy: np.ndarray, det_xy: np.ndarray, gate: float) -> Tuple[List[Tuple[int, int]], np.ndarray]:
    """One-to-one gated matching on 2-D centre distance (copy of benchmark_p25.match_frame)."""
    g = np.asarray(gt_xy, dtype=float).reshape(-1, 2)
    h = np.asarray(det_xy, dtype=float).reshape(-1, 2)
    if len(g) == 0 or len(h) == 0:
        return [], np.zeros((len(g), len(h)))
    D = np.hypot(g[:, None, 0] - h[None, :, 0], g[:, None, 1] - h[None, :, 1])
    C = np.where(D <= gate, D, BIG)
    pairs = [(i, j) for (i, j) in hungarian(C) if D[i, j] <= gate]
    return pairs, D


def idf1_from_cooc(cooc: Counter, n_gt: float, n_hyp: float) -> Tuple[float, float, float]:
    """Global identity assignment (copy of benchmark_p25.idf1_from_cooc). Returns (IDTP, IDFP, IDFN)."""
    if not cooc:
        return 0.0, float(n_hyp), float(n_gt)
    gids = sorted({g for g, _ in cooc})
    hids = sorted({h for _, h in cooc})
    gi = {g: i for i, g in enumerate(gids)}
    hi = {h: j for j, h in enumerate(hids)}
    M = np.zeros((len(gids), len(hids)))
    for (g, h), c in cooc.items():
        M[gi[g], hi[h]] += c
    idtp = float(sum(M[i, j] for i, j in hungarian(-M)))
    return idtp, float(n_hyp) - idtp, float(n_gt) - idtp


class _TrackScorer:
    """Per-sequence CLEAR-MOT state (copy of benchmark_p25.TrackScorer, without the per-match bookkeeping)."""

    def __init__(self, gate: float):
        self.gate = float(gate)
        self.last_hyp: Dict[int, int] = {}
        self.prev_matched: set = set()

    def update(self, gids, gxy, hids, hxy) -> dict:
        gids = [int(g) for g in gids]
        hids = [int(h) for h in hids]
        pairs, D = _gated_pairs(gxy, hxy, self.gate)
        matched = {gids[i] for i, _ in pairs}
        idsw = 0
        for i, j in pairs:
            g, h = gids[i], hids[j]
            if g in self.last_hyp and self.last_hyp[g] != h:
                idsw += 1
            self.last_hyp[g] = h
        frag = sum(1 for g in gids if g in self.prev_matched and g not in matched)
        self.prev_matched = matched
        cooc = []
        if D.size:
            for i in range(len(gids)):
                for j in range(len(hids)):
                    if D[i, j] <= self.gate:
                        cooc.append((gids[i], hids[j]))
        return {"ngt": len(gids), "nhyp": len(hids), "tp": len(pairs), "fn": len(gids) - len(pairs),
                "fp": len(hids) - len(pairs), "idsw": idsw, "frag": frag, "cooc": cooc}


# ----------------------------------------------------------------------------------------------- per-frame metrics
def _nan_counts() -> Dict[str, float]:
    return {k: float("nan") for k in count_keys()}


def _parse_spec(meta: Mapping[str, Any]) -> Tuple[Mapping[str, float], Tuple[int, int]]:
    for k in ("scene_id", "frame_index", "split", "bev_spec"):
        if k not in meta:
            raise KeyError(f"meta is missing {k!r}")
    spec = meta["bev_spec"]
    for k in ("x_min", "x_max", "y_min", "y_max", "resolution"):
        if k not in spec:
            raise KeyError(f"bev_spec is missing {k!r}")
    return spec, _grid_shape(spec)


def _check_history(meta: Mapping[str, Any]) -> None:
    T = meta.get("temporal_frames")
    if T is not None and int(meta["frame_index"]) < int(T) - 1:
        raise ValueError(f"frame_index {meta['frame_index']} < T-1 = {int(T) - 1}: history frames are not scored")


def _depth_block(out: Dict[str, float], pred_depth: Any, tgt_depth: Any, depth_valid: Any, group: Any) -> None:
    if pred_depth is None or tgt_depth is None:
        out.update({k: v for k, v in _nan_counts().items() if k.startswith("dep")})
        return
    z = np.asarray(tgt_depth, dtype=float)
    p = np.asarray(pred_depth, dtype=float)
    if p.shape != z.shape:
        raise ValueError(f"depth_pred_m {p.shape} and depth_m {z.shape} differ")
    if np.isinf(p).any():
        raise ValueError("depth_pred_m contains +-inf (NaN means no prediction; inf is a broken output)")
    valid = np.isfinite(z) & (z > 0.0) & (z <= DEPTH_RANGE_LIMIT_M)
    if depth_valid is not None:
        dv = np.asarray(depth_valid, dtype=bool)
        if dv.shape != z.shape:
            raise ValueError(f"depth_valid {dv.shape} differs from depth_m {z.shape}")
        valid &= dv
    pm = valid & np.isfinite(p)
    err = p - z
    rel = np.where(pm, err / np.where(z > 0, z, 1.0), 0.0)
    out["dep_n_gt"] = float(valid.sum())
    out["dep_n_pred"] = float(pm.sum())
    out["dep_ar"] = float(np.abs(rel[pm]).sum())
    out["dep_se"] = float((err[pm] ** 2).sum())
    out["dep_sr"] = float(rel[pm].sum())
    bins = distance_bin_index(np.where(valid, z, -1.0))
    for b in range(len(DIST_NAMES)):
        mb = valid & (bins == b)
        mbp = mb & np.isfinite(p)
        out[f"dep_d{b}_n_gt"] = float(mb.sum())
        out[f"dep_d{b}_n_pred"] = float(mbp.sum())
        out[f"dep_d{b}_ar"] = float(np.abs(rel[mbp]).sum())
        out[f"dep_d{b}_se"] = float((err[mbp] ** 2).sum())
        out[f"dep_d{b}_sr"] = float(rel[mbp].sum())
    for g_code, g_name in DEPTH_GROUPS.items():
        if group is None:
            for k in _DEPTH_NAME_KEYS:
                out[f"dep_g{g_name}_{k}"] = float("nan")
            continue
        gr = np.asarray(group)
        if gr.shape != z.shape:
            raise ValueError(f"depth_group {gr.shape} differs from depth_m {z.shape}")
        mg = valid & (gr == g_code)
        mgp = mg & np.isfinite(p)
        out[f"dep_g{g_name}_n_gt"] = float(mg.sum())
        out[f"dep_g{g_name}_n_pred"] = float(mgp.sum())
        out[f"dep_g{g_name}_ar"] = float(np.abs(rel[mgp]).sum())
        out[f"dep_g{g_name}_se"] = float((err[mgp] ** 2).sum())
        out[f"dep_g{g_name}_sr"] = float(rel[mgp].sum())


def _gt_actors(actors: Sequence[Mapping[str, Any]], spec: Mapping[str, float]) -> List[Dict[str, Any]]:
    """Dynamic GT objects whose footprint may reach the BEV region (centre within the circumscribed radius of the grid).

    Every actor needs ``class_name``: silently counting the ego is refused. Difference from P25: P25 used the centre only.
    """
    gts = []
    x_lo, x_hi = float(spec["x_min"]), float(spec["x_max"])
    y_lo, y_hi = float(spec["y_min"]), float(spec["y_max"])
    for a in actors:
        if "class_name" not in a:
            raise KeyError("every actor dict needs 'class_name' (the ego_vehicle must be excluded explicitly)")
        if not a.get("is_dynamic", False) or a["class_name"] != GT_CLASS:
            continue
        c = np.asarray(a["center_ego"], dtype=float).reshape(-1)
        ext = np.asarray(a["extent"], dtype=float).reshape(-1)
        if c.size < 2 or ext.size < 2 or not (np.all(np.isfinite(c)) and np.all(np.isfinite(ext))):
            raise ValueError(f"actor {a.get('id')}: center_ego/extent must be finite")
        x, y = float(c[0]), float(c[1])
        # A vehicle whose footprint reaches into the grid is visible there, so it must be GT. No yaw is given, so use
        # the circumscribed radius (conservative): the centre may lie up to that radius outside the region.
        r_c = 0.5 * math.hypot(float(ext[0]), float(ext[1]))
        if not (x_lo - r_c <= x <= x_hi + r_c and y_lo - r_c <= y <= y_hi + r_c):
            continue
        gts.append({"id": a.get("id"), "x": x, "y": y, "dist": math.hypot(x, y),
                    "size": size_bin(max(float(ext[0]), float(ext[1])))})
    return gts


def _components(dyn_mask: np.ndarray, spec: Mapping[str, float]) -> List[Dict[str, float]]:
    """8-connected components of the thresholded dynamic mask; centroid in ego metres; small components dropped."""
    res = float(spec["resolution"])
    x_max, y_max = float(spec["x_max"]), float(spec["y_max"])
    n, labels = cv2.connectedComponents(dyn_mask.astype(np.uint8), connectivity=8)[:2]
    dets = []
    for k in range(1, int(n)):
        rr, cc = np.nonzero(labels == k)
        if rr.size * res * res < MIN_DETECTION_AREA_M2:
            continue
        x = x_max - (float(rr.mean()) + 0.5) * res
        y = y_max - (float(cc.mean()) + 0.5) * res
        dets.append({"x": x, "y": y, "dist": math.hypot(x, y)})
    return dets


def _det_block(out: Dict[str, float], gts: List[Dict[str, Any]], dets: List[Dict[str, float]]) -> None:
    gt_xy = np.array([[g["x"], g["y"]] for g in gts], dtype=float).reshape(-1, 2)
    det_xy = np.array([[d["x"], d["y"]] for d in dets], dtype=float).reshape(-1, 2)
    gt_dist = np.array([g["dist"] for g in gts], dtype=float)
    det_dist = np.array([d["dist"] for d in dets], dtype=float)

    def counts(prefix: str, limit: Optional[float]) -> None:
        gi = np.nonzero(gt_dist <= limit)[0] if limit is not None else np.arange(len(gts))
        di = np.nonzero(det_dist <= limit)[0] if limit is not None else np.arange(len(dets))
        pairs, D = _gated_pairs(gt_xy[gi], det_xy[di], MATCH_RADIUS_M)
        out[f"{prefix}_n"] = float(len(di))
        out[f"{prefix}_gt"] = float(len(gi))
        out[f"{prefix}_tp"] = float(len(pairs))
        if D.size:
            out[f"{prefix}_near"] = float(np.count_nonzero(D.min(axis=0) <= MATCH_RADIUS_M))
            out[f"{prefix}_gt_hit"] = float(np.count_nonzero(D.min(axis=1) <= MATCH_RADIUS_M))
        else:
            out[f"{prefix}_near"] = 0.0
            out[f"{prefix}_gt_hit"] = 0.0

    counts("det", None)
    counts("det16", PRIMARY_RANGE_M)
    # breakdowns on the full BEV region, one-to-one matches (same matcher as "det")
    pairs, _ = _gated_pairs(gt_xy, det_xy, MATCH_RADIUS_M)
    matched_g = {i for i, _ in pairs}
    matched_d = {j for _, j in pairs}
    gb = distance_bin_index(gt_dist) if gts else np.zeros(0, dtype=np.int64)
    db = distance_bin_index(det_dist) if dets else np.zeros(0, dtype=np.int64)
    for b in range(len(DIST_NAMES)):
        ig = [i for i in range(len(gts)) if gb[i] == b]
        idd = [j for j in range(len(dets)) if db[j] == b]
        out[f"det_gtd{b}_n"] = float(len(ig))
        out[f"det_gtd{b}_hit"] = float(sum(1 for i in ig if i in matched_g))
        out[f"det_detd{b}_n"] = float(len(idd))
        out[f"det_detd{b}_tp"] = float(sum(1 for j in idd if j in matched_d))
    for s in SIZE_NAMES:
        ig = [i for i in range(len(gts)) if gts[i]["size"] == s]
        out[f"det_gts_{s}_n"] = float(len(ig))
        out[f"det_gts_{s}_hit"] = float(sum(1 for i in ig if i in matched_g))


def frame_metrics(pred: Dict[str, Any], target: Dict[str, Any], masks: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
    """Score one frame of the learned model. Returns a flat dict (see module docstring and ``count_keys()``).

    Keys: ``scene_id``, ``frame_index``, ``split``; per-frame ratios ``drv_iou``, ``dyn_iou``, ``dep_absrel``,
    ``dep_rmse_m``, ``dep_coverage``, ``dep_signed_rel_mean``; and every additive count in ``count_keys()``
    (TP/FP/FN, depth sums, detection counts). Counts that could not be computed are NaN, never 0.
    """
    spec, (R, C) = _parse_spec(meta)
    _check_history(meta)
    shape = (R, C)
    drv_p = _prob(pred["drivable_prob"], "drivable_prob", shape)
    dyn_p = _prob(pred["dynamic_prob"], "dynamic_prob", shape)
    drv_t = _binary(target["drivable"], "drivable", shape)
    dyn_t = _binary(target["dynamic"], "dynamic", shape)
    obs = np.asarray(masks["observable"])
    if obs.shape != shape:
        raise ValueError(f"observable mask {obs.shape} != grid {shape}")
    if masks.get("eval_cells") is not None:
        ev = np.asarray(masks["eval_cells"], dtype=bool)
        if ev.shape != shape:
            raise ValueError(f"eval_cells {ev.shape} != grid {shape}")
    else:
        ev = obs.astype(bool)

    out: Dict[str, Any] = {"scene_id": str(meta["scene_id"]), "frame_index": int(meta["frame_index"]),
                           "split": str(meta["split"]), "n_frames": 1.0}
    out.update(_nan_counts())
    out["eval_cells"] = float(ev.sum())

    # ---- BEV occupancy on the scored cells, plus the distance-binned split (cell-centre range from the ego origin)
    X, Y = bev_cell_centres(spec)
    cell_bin = distance_bin_index(np.hypot(X, Y))
    for L, p_bool, t_bool in (("drv", drv_p > PROB_THRESHOLD, drv_t), ("dyn", dyn_p > PROB_THRESHOLD, dyn_t)):
        out[f"{L}_tp"] = float(np.count_nonzero(p_bool & t_bool & ev))
        out[f"{L}_fp"] = float(np.count_nonzero(p_bool & ~t_bool & ev))
        out[f"{L}_fn"] = float(np.count_nonzero(~p_bool & t_bool & ev))
        for b in range(len(DIST_NAMES)):
            mb = ev & (cell_bin == b)
            out[f"{L}_d{b}_tp"] = float(np.count_nonzero(p_bool & t_bool & mb))
            out[f"{L}_d{b}_fp"] = float(np.count_nonzero(p_bool & ~t_bool & mb))
            out[f"{L}_d{b}_fn"] = float(np.count_nonzero(~p_bool & t_bool & mb))
        union = out[f"{L}_tp"] + out[f"{L}_fp"] + out[f"{L}_fn"]
        out[f"{L}_iou"] = _ratio(out[f"{L}_tp"], union)

    # ---- depth (only if both prediction and target carry depth)
    _depth_block(out, pred.get("depth_pred_m"), target.get("depth_m"), masks.get("depth_valid"),
                 target.get("depth_group"))
    n_gt, n_pred = out["dep_n_gt"], out["dep_n_pred"]
    out["dep_absrel"] = _ratio(out["dep_ar"], n_pred)
    out["dep_rmse_m"] = float(math.sqrt(out["dep_se"] / n_pred)) if n_pred and np.isfinite(n_pred) else float("nan")
    out["dep_coverage"] = _ratio(n_pred, n_gt)
    out["dep_signed_rel_mean"] = _ratio(out["dep_sr"], n_pred)

    # ---- dynamic detection and object-level breakdowns (only if actors are given)
    actors = target.get("actors")
    if actors is not None:
        gts = _gt_actors(actors, spec)
        dets = _components((dyn_p > PROB_THRESHOLD) & ev, spec)
        _det_block(out, gts, dets)
    out["has_actors"] = 1.0 if actors is not None else 0.0
    out["has_depth"] = 1.0 if (pred.get("depth_pred_m") is not None and target.get("depth_m") is not None) else 0.0
    return out


# ----------------------------------------------------------------------------------------------- aggregation
def _sum(rows: Sequence[Mapping[str, Any]], key: str) -> float:
    vals = np.asarray([r[key] for r in rows if key in r], dtype=float)
    fin = vals[np.isfinite(vals)]
    return float(fin.sum()) if fin.size else float("nan")


def _mean(rows: Sequence[Mapping[str, Any]], key: str) -> float:
    vals = np.asarray([r[key] for r in rows if key in r], dtype=float)
    fin = vals[np.isfinite(vals)]
    return float(fin.mean()) if fin.size else float("nan")


def _pooled(rows: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
    s = {k: _sum(rows, k) for k in count_keys()}
    out: Dict[str, float] = {"n_frames": float(len(rows)), "eval_cells": s["eval_cells"]}
    for L, name in (("drv", "drv"), ("dyn", "dyn")):
        tp, fp, fn = s[f"{L}_tp"], s[f"{L}_fp"], s[f"{L}_fn"]
        out[f"{name}_iou_pooled"] = _ratio(tp, tp + fp + fn)
        out[f"{name}_precision_pooled"] = _ratio(tp, tp + fp)
        out[f"{name}_recall_pooled"] = _ratio(tp, tp + fn)
    out["dep_absrel"] = _ratio(s["dep_ar"], s["dep_n_pred"])
    out["dep_rmse_m"] = float(math.sqrt(s["dep_se"] / s["dep_n_pred"])) if s["dep_n_pred"] else float("nan")
    out["dep_coverage"] = _ratio(s["dep_n_pred"], s["dep_n_gt"])
    out["dep_signed_rel_mean"] = _ratio(s["dep_sr"], s["dep_n_pred"])
    out["dep_n_gt_px"] = s["dep_n_gt"]
    for p in ("det", "det16"):
        out[f"{p}_precision"] = _ratio(s[f"{p}_tp"], s[f"{p}_n"])
        out[f"{p}_recall"] = _ratio(s[f"{p}_tp"], s[f"{p}_gt"])
        out[f"{p}_precision_anymatch"] = _ratio(s[f"{p}_near"], s[f"{p}_n"])
        out[f"{p}_recall_anymatch"] = _ratio(s[f"{p}_gt_hit"], s[f"{p}_gt"])
        out[f"{p}_n_gt"] = s[f"{p}_gt"]
        out[f"{p}_n_det"] = s[f"{p}_n"]
    return out


def _frame_mean(rows: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
    return {"drv_iou_frame_mean": _mean(rows, "drv_iou"), "dyn_iou_frame_mean": _mean(rows, "dyn_iou"),
            "dep_absrel_frame_mean": _mean(rows, "dep_absrel")}


def _breakdowns(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    s = {k: _sum(rows, k) for k in count_keys()}
    by_dist = {}
    for b, name in enumerate(DIST_NAMES):
        by_dist[name] = {
            "drv_iou_pooled": _ratio(s[f"drv_d{b}_tp"], s[f"drv_d{b}_tp"] + s[f"drv_d{b}_fp"] + s[f"drv_d{b}_fn"]),
            "dyn_iou_pooled": _ratio(s[f"dyn_d{b}_tp"], s[f"dyn_d{b}_tp"] + s[f"dyn_d{b}_fp"] + s[f"dyn_d{b}_fn"]),
            "dep_absrel": _ratio(s[f"dep_d{b}_ar"], s[f"dep_d{b}_n_pred"]),
            "dep_rmse_m": float(math.sqrt(s[f"dep_d{b}_se"] / s[f"dep_d{b}_n_pred"])) if s[f"dep_d{b}_n_pred"] else float("nan"),
            "dep_coverage": _ratio(s[f"dep_d{b}_n_pred"], s[f"dep_d{b}_n_gt"]),
            "dep_signed_rel_mean": _ratio(s[f"dep_d{b}_sr"], s[f"dep_d{b}_n_pred"]),
            "det_recall_gt_in_bin": _ratio(s[f"det_gtd{b}_hit"], s[f"det_gtd{b}_n"]),
            "det_precision_det_in_bin": _ratio(s[f"det_detd{b}_tp"], s[f"det_detd{b}_n"]),
            "n_gt_objects": s[f"det_gtd{b}_n"], "n_depth_px_gt": s[f"dep_d{b}_n_gt"],
        }
    by_size = {name: {"det_recall_gt_in_bin": _ratio(s[f"det_gts_{name}_hit"], s[f"det_gts_{name}_n"]),
                      "n_gt_objects": s[f"det_gts_{name}_n"]} for name in SIZE_NAMES}
    by_group = {}
    for g_name in DEPTH_GROUPS.values():
        by_group[g_name] = {
            "dep_absrel": _ratio(s[f"dep_g{g_name}_ar"], s[f"dep_g{g_name}_n_pred"]),
            "dep_rmse_m": float(math.sqrt(s[f"dep_g{g_name}_se"] / s[f"dep_g{g_name}_n_pred"])) if s[f"dep_g{g_name}_n_pred"] else float("nan"),
            "dep_coverage": _ratio(s[f"dep_g{g_name}_n_pred"], s[f"dep_g{g_name}_n_gt"]),
            "dep_signed_rel_mean": _ratio(s[f"dep_g{g_name}_sr"], s[f"dep_g{g_name}_n_pred"]),
            "n_depth_px_gt": s[f"dep_g{g_name}_n_gt"],
        }
    return {"by_distance": by_dist, "by_size": by_size, "by_depth_group": by_group}


def _check_rows(rows: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    rows = list(rows)
    if not rows:
        raise ValueError("aggregate needs at least one frame row")
    seen = set()
    for r in rows:
        for k in ("scene_id", "frame_index", "split"):
            if k not in r:
                raise KeyError(f"row is missing {k!r} (rows must come from frame_metrics)")
        key = (r["scene_id"], int(r["frame_index"]))
        if key in seen:
            raise ValueError(f"duplicate frame {key}: pooling would double count")
        seen.add(key)
    return rows


def aggregate(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Pool per-frame rows. ``pooled`` is a ratio of summed counts (exact). ``frame_mean`` is a mean of per-frame
    ratios and is named as such; ``primary`` holds the pre-registered metric (docs/P3_TRAINING_PROTOCOL.md section 3).
    """
    rows = _check_rows(rows)
    scenes = sorted({str(r["scene_id"]) for r in rows})
    per_scene = {}
    for sc in scenes:
        rs = [r for r in rows if str(r["scene_id"]) == sc]
        per_scene[sc] = {"n_frames": float(len(rs)), "pooled": _pooled(rs), "frame_mean": _frame_mean(rs),
                         "split": sorted({str(r["split"]) for r in rs})}
    pooled = _pooled(rows)
    fmean = _frame_mean(rows)
    not_computable = sorted(k for k, v in {**pooled, **fmean}.items() if isinstance(v, float) and not np.isfinite(v))
    out = {
        "schema": SCHEMA,
        "n_frames": len(rows),
        "scenes": scenes,
        "splits": sorted({str(r["split"]) for r in rows}),
        "primary": {PRIMARY_METRIC: fmean[PRIMARY_METRIC]},
        "pooled": pooled,
        "frame_mean": fmean,
        "per_scene": per_scene,
        "not_finite": not_computable,
    }
    out.update(_breakdowns(rows))
    return out


# ----------------------------------------------------------------------------------------------- paired bootstrap
def _aligned_scenes(rows_a: Sequence[Mapping[str, Any]], rows_b: Sequence[Mapping[str, Any]]):
    """Per scene (sorted by id): (frames of A, frames of B) in frame order. Both variants must cover the same frames."""
    ka = {(str(r["scene_id"]), int(r["frame_index"])): r for r in _check_rows(rows_a)}
    kb = {(str(r["scene_id"]), int(r["frame_index"])): r for r in _check_rows(rows_b)}
    if set(ka) != set(kb):
        raise ValueError("rows_a and rows_b must contain exactly the same (scene_id, frame_index) pairs")
    scenes = sorted({k[0] for k in ka})
    out = []
    for sc in scenes:
        keys = sorted(k for k in ka if k[0] == sc)
        out.append(([ka[k] for k in keys], [kb[k] for k in keys]))
    return out


def paired_bootstrap(rows_a: Sequence[Mapping[str, Any]], rows_b: Sequence[Mapping[str, Any]], metric: str, *,
                     statistic: str = "frame_mean", direction: str = "higher",
                     n_resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED,
                     level: float = 0.95) -> Dict[str, Any]:
    """Paired two-stage cluster bootstrap of (A - B) for one metric. A = learned model, B = reference (camera geometry).

    * ``statistic="frame_mean"``: ``metric`` is a per-frame key (e.g. ``drv_iou``). The statistic is the mean of the
      drawn frames. Delegates to ``training.baseline.paired_cluster_bootstrap`` (the P3 approval rule).
    * ``statistic="pooled"``: ``metric`` is a key of :data:`POOLED_SPECS`; the statistic is sum(num)/sum(den) over the
      drawn frames. Same draw order as the baseline function, so the same seed gives the same resamples.

    ``direction``: "higher" (IoU) or "lower" (AbsRel). Verdict: BEATS_BASELINE if the CI lies on the better side of
    zero, WORSE_THAN_BASELINE if on the worse side, else NO_SIGNIFICANT_DIFFERENCE, NOT_COMPUTABLE if the CI is not finite.
    """
    if direction not in ("higher", "lower"):
        raise ValueError("direction must be 'higher' or 'lower'")
    scenes = _aligned_scenes(rows_a, rows_b)
    S = len(scenes)
    if statistic == "frame_mean":
        A = [np.asarray([r.get(metric, np.nan) for r in fa], dtype=float) for fa, _ in scenes]
        B = [np.asarray([r.get(metric, np.nan) for r in fb], dtype=float) for _, fb in scenes]
        res = paired_cluster_bootstrap(A, B, n_resamples=n_resamples, seed=seed, level=level)
        point, lo, hi, n_failed = res["point_diff"], res["ci_low"], res["ci_high"], res["n_failed_resamples"]
    elif statistic == "pooled":
        if metric not in POOLED_SPECS:
            raise ValueError(f"unknown pooled metric {metric!r}; choose from {sorted(POOLED_SPECS)}")
        num_k, den_k = POOLED_SPECS[metric]

        def arrs(frames, keys):
            return np.asarray([[float(r.get(k, np.nan)) for k in keys] for r in frames], dtype=float).reshape(len(frames), len(keys))

        def pooled_value(num_rows: np.ndarray, den_rows: np.ndarray) -> float:
            n = np.nansum(num_rows)
            d = np.nansum(den_rows)
            return float(n / d) if d != 0 and np.isfinite(d) else float("nan")

        NA = [arrs(fa, num_k).sum(axis=1) for fa, _ in scenes]
        DA = [arrs(fa, den_k).sum(axis=1) for fa, _ in scenes]
        NB = [arrs(fb, num_k).sum(axis=1) for _, fb in scenes]
        DB = [arrs(fb, den_k).sum(axis=1) for _, fb in scenes]
        point = pooled_value(np.concatenate(NA), np.concatenate(DA)) - pooled_value(np.concatenate(NB), np.concatenate(DB))
        rng = np.random.default_rng(seed)
        diffs = np.empty(n_resamples, dtype=float)
        for r in range(n_resamples):
            picks = rng.integers(0, S, S)
            na, da, nb, db = [], [], [], []
            for s in picks:
                n = len(NA[int(s)])
                idx = rng.integers(0, n, n)
                na.append(NA[int(s)][idx]); da.append(DA[int(s)][idx])
                nb.append(NB[int(s)][idx]); db.append(DB[int(s)][idx])
            diffs[r] = pooled_value(np.concatenate(na), np.concatenate(da)) - pooled_value(np.concatenate(nb), np.concatenate(db))
        finite = diffs[np.isfinite(diffs)]
        alpha = (1.0 - level) / 2.0 * 100.0
        lo, hi = ((float(np.percentile(finite, alpha)), float(np.percentile(finite, 100.0 - alpha)))
                  if finite.size else (float("nan"), float("nan")))
        n_failed = int(diffs.size - finite.size)
    else:
        raise ValueError("statistic must be 'frame_mean' or 'pooled'")

    if not (np.isfinite(lo) and np.isfinite(hi)):
        verdict = "NOT_COMPUTABLE"
    elif direction == "higher":
        verdict = "BEATS_BASELINE" if lo > 0 else ("WORSE_THAN_BASELINE" if hi < 0 else "NO_SIGNIFICANT_DIFFERENCE")
    else:
        verdict = "BEATS_BASELINE" if hi < 0 else ("WORSE_THAN_BASELINE" if lo > 0 else "NO_SIGNIFICANT_DIFFERENCE")
    return {"metric": metric, "statistic": statistic, "direction": direction, "point_diff": float(point),
            "ci_low": float(lo), "ci_high": float(hi), "level": level, "n_resamples": n_resamples, "seed": seed,
            "n_scenes": S, "n_frames": int(sum(len(fa) for fa, _ in scenes)), "n_failed_resamples": n_failed,
            "verdict": verdict}


# ----------------------------------------------------------------------------------------------- tracking
def track_metrics(per_frame_detections: Sequence[Sequence[Mapping[str, Any]]],
                  per_frame_gt: Sequence[Sequence[Mapping[str, Any]]], gate_m: float = MATCH_RADIUS_M) -> Dict[str, Any]:
    """CLEAR-MOT (MOTA) and IDF1 for ONE sequence (one scene), with the definitions of benchmark_p25.

    Input per frame: detections ``{"track_id", "x", "y"}`` and GT ``{"id", "x", "y"}`` in ego metres. One-to-one gated
    Hungarian matching (``gate_m``). MOTA = 1 - (FN + FP + IDSW) / GT. IDF1 from the global identity assignment.
    Returns ``status: NOT_APPLICABLE`` (with a reason, and NaN metrics) if no detection carries ``track_id``. The
    learned P3 model emits per-frame occupancy and no ids, so this is NOT_APPLICABLE for it (protocol section 6).
    Pool across scenes by summing the returned counts (``ngt, tp, fn, fp, idsw, idtp, idfp, idfn``), not by averaging MOTA.
    """
    dets = list(per_frame_detections)
    gts = list(per_frame_gt)
    if len(dets) != len(gts):
        raise ValueError("per_frame_detections and per_frame_gt must have one entry per frame")
    if not any("track_id" in d for fr in dets for d in fr):
        return {"status": "NOT_APPLICABLE",
                "reason": "no track_id in the detections: the model produces per-frame occupancy, not tracks",
                "mota": float("nan"), "idf1": float("nan")}
    scorer = _TrackScorer(gate_m)
    cooc_total: Counter = Counter()
    tot = Counter()
    for det_f, gt_f in zip(dets, gts):
        res = scorer.update([g["id"] for g in gt_f], [(g["x"], g["y"]) for g in gt_f],
                            [d["track_id"] for d in det_f], [(d["x"], d["y"]) for d in det_f])
        for k in ("ngt", "nhyp", "tp", "fn", "fp", "idsw", "frag"):
            tot[k] += res[k]
        for pair in res["cooc"]:
            cooc_total[pair] += 1
    idtp, idfp, idfn = idf1_from_cooc(cooc_total, tot["ngt"], tot["nhyp"])
    den_idf = 2 * idtp + idfp + idfn
    return {"status": "OK", "ngt": int(tot["ngt"]), "nhyp": int(tot["nhyp"]), "tp": int(tot["tp"]),
            "fn": int(tot["fn"]), "fp": int(tot["fp"]), "idsw": int(tot["idsw"]), "frag": int(tot["frag"]),
            "idtp": idtp, "idfp": idfp, "idfn": idfn,
            "mota": (1.0 - (tot["fn"] + tot["fp"] + tot["idsw"]) / tot["ngt"]) if tot["ngt"] else float("nan"),
            "idf1": float(2 * idtp / den_idf) if den_idf > 0 else float("nan")}
