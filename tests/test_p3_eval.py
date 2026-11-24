"""Hand-computed checks for src/openrealityview/training/p3_eval.py (P3 learned-model evaluation API).

Toy arrays only: no data files, no torch, no GPU. Every expected value below is derived by hand in the comment next to it.
Grid: configs/bev.yaml (x in [-30, 30], y in [-20, 20], 0.25 m) -> 240 x 160 cells. Cell centre of (row r, col c):
x = 30 - (r + 0.5) * 0.25, y = 20 - (c + 0.5) * 0.25.  A blob of rows 76..83 and cols 76..83 has its centre at (10, 0).
"""

from __future__ import annotations

import ast
import importlib.util
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from openrealityview.training import p3_eval as E
from openrealityview.training import metrics as M
from openrealityview.training.baseline import paired_cluster_bootstrap

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
SPEC = {"x_min": -30.0, "x_max": 30.0, "y_min": -20.0, "y_max": 20.0, "resolution": 0.25}
R, C = 240, 160


def meta(frame: int = 3, scene: str = "s1", split: str = "p26_val", **extra) -> dict:
    m = {"scene_id": scene, "frame_index": frame, "split": split, "bev_spec": SPEC}
    m.update(extra)
    return m


def box(r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    """Boolean grid with rows r0..r1 and cols c0..c1 set (inclusive)."""
    a = np.zeros((R, C), dtype=bool)
    a[r0:r1 + 1, c0:c1 + 1] = True
    return a


#: 8x8 dynamic blob centred at (10, 0) ego metres: rows 76..83, cols 76..83 (64 cells = 4 m^2)
DYN_BLOB = box(76, 83, 76, 83)
#: 20x40 drivable region (800 cells)
DRV_REGION = box(100, 119, 60, 99)
ACTOR_AT_BLOB = {"id": 7, "class_name": "vehicle", "is_dynamic": True, "center_ego": [10.0, 0.0, 0.8],
                 "extent": [4.6, 1.9, 1.6]}


def perfect_inputs():
    drv, dyn = DRV_REGION, DYN_BLOB
    pred = {"drivable_prob": drv.astype(float), "dynamic_prob": dyn.astype(float)}
    target = {"drivable": drv.astype(float), "dynamic": dyn.astype(float), "actors": [dict(ACTOR_AT_BLOB)]}
    masks = {"observable": np.ones((R, C), dtype=bool)}
    return pred, target, masks


def depth_grid(n=2, hf=3, wf=4):
    return np.linspace(5.0, 25.0, n * hf * wf).reshape(n, hf, wf)


# ----------------------------------------------------------------------------------------------- binning rules
def test_distance_bin_edge_values():
    r = np.array([0.0, 9.999, 10.0, 19.999, 20.0, 30.0, 49.9, 50.0, 50.0001, -1.0, np.nan])
    got = E.distance_bin_index(r).tolist()
    # [0,10)->0, [10,20)->1, [20,30)->2, [30,50] (closed at 50)->3, >50, negative and NaN -> -1
    assert got == [0, 0, 1, 1, 2, 3, 3, 3, -1, -1, -1]


def test_size_bin_edge_values():
    assert E.size_bin(3.999) == "small"
    assert E.size_bin(4.0) == "medium"          # 4 m belongs to medium
    assert E.size_bin(5.0) == "medium"
    assert E.size_bin(6.0) == "medium"          # 6 m belongs to medium (closed at 6)
    assert E.size_bin(6.0001) == "large"
    with pytest.raises(ValueError):
        E.size_bin(float("nan"))


def test_bev_cell_centres_match_configs_bev_convention():
    X, Y = E.bev_cell_centres(SPEC)
    assert X.shape == (R, C)
    assert X[0, 0] == pytest.approx(30.0 - 0.125)            # row 0 is the front edge
    assert Y[0, 0] == pytest.approx(20.0 - 0.125)            # col 0 is the left edge (+Y)
    assert X[79, 79] == pytest.approx(30.0 - 79.5 * 0.25)    # = 10.125
    assert Y[79, 79] == pytest.approx(20.0 - 79.5 * 0.25)    # = 0.125


# ----------------------------------------------------------------------------------------------- perfect / empty / wrong
def test_perfect_prediction_scores_one_everywhere():
    pred, target, masks = perfect_inputs()
    z = depth_grid()
    pred["depth_pred_m"] = z.copy()
    target["depth_m"] = z.copy()
    r = E.frame_metrics(pred, target, masks, meta())
    assert r["drv_iou"] == 1.0 and r["dyn_iou"] == 1.0
    assert r["drv_tp"] == 800 and r["drv_fp"] == 0 and r["drv_fn"] == 0
    assert r["dyn_tp"] == 64 and r["dyn_fp"] == 0 and r["dyn_fn"] == 0
    assert r["dep_absrel"] == 0.0 and r["dep_rmse_m"] == 0.0 and r["dep_coverage"] == 1.0
    assert r["dep_signed_rel_mean"] == 0.0
    # detection: centroid (10, 0) vs actor (10, 0): distance 0 (<= 4 m, one-to-one)
    assert (r["det_n"], r["det_tp"], r["det_gt"], r["det_gt_hit"]) == (1, 1, 1, 1)
    assert (r["det16_tp"], r["det16_gt"]) == (1, 1)
    assert r["det_gtd1_n"] == 1 and r["det_gtd1_hit"] == 1  # actor range 10 m -> bin 10-20
    assert r["det_gts_medium_n"] == 1 and r["det_gts_medium_hit"] == 1  # extent 4.6 m -> medium


def test_perfect_prediction_aggregates_to_one():
    pred, target, masks = perfect_inputs()
    rows = [E.frame_metrics(pred, target, masks, meta(frame=f)) for f in (3, 4, 5)]
    agg = E.aggregate(rows)
    assert agg["primary"][E.PRIMARY_METRIC] == 1.0
    assert agg["pooled"]["det_precision"] == 1.0 and agg["pooled"]["det_recall"] == 1.0


def test_empty_prediction():
    pred, target, masks = perfect_inputs()
    pred = {"drivable_prob": np.zeros((R, C)), "dynamic_prob": np.zeros((R, C)),
            "depth_pred_m": np.zeros((2, 3, 4))}
    target["depth_m"] = depth_grid()
    r = E.frame_metrics(pred, target, masks, meta())
    assert r["drv_tp"] == 0 and r["drv_fp"] == 0 and r["drv_fn"] == 800
    assert r["drv_iou"] == 0.0                       # union 800 > 0, so IoU is 0, not NaN
    assert r["dyn_iou"] == 0.0 and r["dyn_fn"] == 64
    assert r["det_n"] == 0 and r["det_tp"] == 0 and r["det_gt"] == 1
    # every predicted depth is 0: |0 - z| / z = 1 for every pixel, signed error -1
    assert r["dep_absrel"] == pytest.approx(1.0)
    assert r["dep_signed_rel_mean"] == pytest.approx(-1.0)
    agg = E.aggregate([r])
    assert math.isnan(agg["pooled"]["det_precision"])  # no detections: precision is undefined, not 0
    assert agg["pooled"]["det_recall"] == 0.0


def test_all_wrong_prediction():
    pred, target, masks = perfect_inputs()
    pred = {"drivable_prob": 1.0 - target["drivable"], "dynamic_prob": 1.0 - target["dynamic"],
            "depth_pred_m": 2.0 * depth_grid()}
    target["depth_m"] = depth_grid()
    r = E.frame_metrics(pred, target, masks, meta())
    assert r["drv_tp"] == 0 and r["drv_fn"] == 800 and r["drv_fp"] == R * C - 800
    assert r["drv_iou"] == 0.0
    assert r["dyn_tp"] == 0 and r["dyn_fn"] == 64
    # the complement of the blob is one connected component whose centroid lies near (0, 0): 10 m from the actor,
    # so it is a false detection and the actor is missed
    assert r["det_n"] == 1 and r["det_tp"] == 0 and r["det_gt_hit"] == 0
    assert r["dep_absrel"] == pytest.approx(1.0)      # predicted 2z: |2z - z| / z = 1
    assert r["dep_signed_rel_mean"] == pytest.approx(1.0)


# ----------------------------------------------------------------------------------------------- masks
def test_observable_mask_excludes_cells_from_scoring():
    pred, target, masks = perfect_inputs()
    wrong = np.zeros((R, C))
    wrong[0:10, 0:10] = 1.0                           # false positives in a region we will mask out
    pred["drivable_prob"] = np.clip(pred["drivable_prob"] + wrong, 0, 1)
    masks["observable"] = np.ones((R, C), dtype=bool)
    masks["observable"][0:10, 0:10] = False
    r = E.frame_metrics(pred, target, masks, meta())
    assert r["drv_fp"] == 0 and r["drv_iou"] == 1.0
    assert r["eval_cells"] == R * C - 100


def test_eval_cells_overrides_observable():
    pred, target, masks = perfect_inputs()
    # observable is all False; eval_cells selects the drivable region -> it is scored, so IoU is 1
    masks["observable"] = np.zeros((R, C), dtype=bool)
    masks["eval_cells"] = DRV_REGION.copy()
    r = E.frame_metrics(pred, target, masks, meta())
    assert r["eval_cells"] == 800 and r["drv_tp"] == 800 and r["drv_iou"] == 1.0


def test_detections_are_restricted_to_eval_cells():
    pred, target, masks = perfect_inputs()
    masks["eval_cells"] = np.zeros((R, C), dtype=bool)
    masks["eval_cells"][:] = True
    masks["eval_cells"][76:84, 76:84] = False         # hide the dynamic blob: no detection can come from it
    r = E.frame_metrics(pred, target, masks, meta())
    assert r["det_n"] == 0 and r["det_gt"] == 1 and r["det_tp"] == 0


# ----------------------------------------------------------------------------------------------- depth
def test_depth_nan_zero_and_range_handling():
    # 6 pixels. target: NaN, 0, 60 (all invalid), then 10, 20, 30 (valid).
    # predictions: 5, 5, 5 (ignored, invalid pixels), NaN (valid but no prediction), 22, 33.
    z = np.array([np.nan, 0.0, 60.0, 10.0, 20.0, 30.0]).reshape(1, 1, 6)
    p = np.array([5.0, 5.0, 5.0, np.nan, 22.0, 33.0]).reshape(1, 1, 6)
    pred = {"drivable_prob": np.zeros((R, C)), "dynamic_prob": np.zeros((R, C)), "depth_pred_m": p}
    target = {"drivable": np.zeros((R, C)), "dynamic": np.zeros((R, C)), "depth_m": z}
    masks = {"observable": np.ones((R, C), dtype=bool)}
    r = E.frame_metrics(pred, target, masks, meta())
    assert r["dep_n_gt"] == 3                          # 10, 20, 30
    assert r["dep_n_pred"] == 2                        # pixel with NaN prediction is not predicted
    assert r["dep_coverage"] == pytest.approx(2 / 3)
    assert r["dep_absrel"] == pytest.approx((0.1 + 0.1) / 2)   # (22-20)/20 and (33-30)/30 are both 0.1
    assert r["dep_rmse_m"] == pytest.approx(math.sqrt((2.0 ** 2 + 3.0 ** 2) / 2))
    assert r["dep_signed_rel_mean"] == pytest.approx(0.1)
    # distance bins of the valid GT: 10 -> bin 1, 20 -> bin 2, 30 -> bin 3
    assert [r[f"dep_d{b}_n_gt"] for b in range(4)] == [0, 1, 1, 1]
    assert [r[f"dep_d{b}_n_pred"] for b in range(4)] == [0, 0, 1, 1]


def test_depth_group_and_depth_valid_masks():
    z = np.array([10.0, 20.0, 30.0]).reshape(1, 1, 3)
    p = np.array([11.0, 20.0, 33.0]).reshape(1, 1, 3)
    group = np.array([2, 0, 2]).reshape(1, 1, 3)          # vehicle, ground, vehicle
    depth_valid = np.array([True, True, False]).reshape(1, 1, 3)
    pred = {"drivable_prob": np.zeros((R, C)), "dynamic_prob": np.zeros((R, C)), "depth_pred_m": p}
    target = {"drivable": np.zeros((R, C)), "dynamic": np.zeros((R, C)), "depth_m": z, "depth_group": group}
    masks = {"observable": np.ones((R, C), dtype=bool), "depth_valid": depth_valid}
    r = E.frame_metrics(pred, target, masks, meta())
    assert r["dep_n_gt"] == 2                              # third pixel removed by depth_valid
    assert r["dep_gvehicle_n_gt"] == 1 and r["dep_gvehicle_n_pred"] == 1
    assert r["dep_gvehicle_ar"] == pytest.approx(0.1)      # |11-10|/10
    assert r["dep_gground_n_gt"] == 1 and r["dep_gground_ar"] == pytest.approx(0.0)


def test_depth_unavailable_gives_nan_not_zero():
    pred, target, masks = perfect_inputs()               # no depth in either side
    r = E.frame_metrics(pred, target, masks, meta())
    assert math.isnan(r["dep_n_gt"]) and math.isnan(r["dep_absrel"]) and math.isnan(r["dep_coverage"])
    assert r["has_depth"] == 0.0
    agg = E.aggregate([r])
    assert math.isnan(agg["pooled"]["dep_absrel"])


def test_inf_prediction_is_refused_but_nan_is_allowed():
    z = np.full((1, 1, 2), 10.0)
    base = {"drivable_prob": np.zeros((R, C)), "dynamic_prob": np.zeros((R, C))}
    target = {"drivable": np.zeros((R, C)), "dynamic": np.zeros((R, C)), "depth_m": z}
    masks = {"observable": np.ones((R, C), dtype=bool)}
    with pytest.raises(ValueError, match="inf"):
        E.frame_metrics({**base, "depth_pred_m": np.array([[[np.inf, 10.0]]])}, target, masks, meta())


# ----------------------------------------------------------------------------------------------- detection components
def test_connected_components_separate_and_diagonal():
    dyn = np.zeros((R, C), dtype=bool)
    dyn[20:24, 20:24] = True                       # blob A: rows/cols 20..23
    dyn[24:28, 24:28] = True                       # blob B: rows/cols 24..27, touches A only at (23,23)-(24,24)
    comps = E._components(dyn, SPEC)
    assert len(comps) == 1                         # 8-connectivity merges diagonal neighbours
    dyn2 = np.zeros((R, C), dtype=bool)
    dyn2[20:24, 20:24] = True
    dyn2[30:34, 30:34] = True                      # clearly separate
    assert len(E._components(dyn2, SPEC)) == 2


def test_component_area_threshold_and_centroid():
    res = 0.25
    dyn = np.zeros((R, C), dtype=bool)
    dyn[10, 10] = True                             # 1 cell: 0.0625 m^2, dropped
    dyn[40:42, 40:42] = True                       # 2x2: 0.25 m^2, dropped
    dyn[60:64, 60:64] = True                       # 4x4: 1.0 m^2, kept (threshold is inclusive)
    comps = E._components(dyn, SPEC)
    assert len(comps) == 1
    # 4x4 block rows 60..63, cols 60..63: centroid rows 61.5, cols 61.5
    assert comps[0]["x"] == pytest.approx(30.0 - (61.5 + 0.5) * res)
    assert comps[0]["y"] == pytest.approx(20.0 - (61.5 + 0.5) * res)


def test_blob_centroid_is_the_actor_position():
    comps = E._components(DYN_BLOB, SPEC)
    assert len(comps) == 1
    assert comps[0]["x"] == pytest.approx(10.0) and comps[0]["y"] == pytest.approx(0.0)


def test_one_to_one_matching_vs_any_match():
    # two separate detections (-2, 0) and (2, 0) m, one GT actor at (0, 0): both within 4 m
    d1 = box(124, 131, 76, 83)                     # centroid x = -2
    d2 = box(108, 115, 76, 83)                     # centroid x = +2
    pred = {"drivable_prob": np.zeros((R, C)), "dynamic_prob": (d1 | d2).astype(float)}
    target = {"drivable": np.zeros((R, C)), "dynamic": np.zeros((R, C)),
              "actors": [{"id": 1, "class_name": "vehicle", "is_dynamic": True, "center_ego": [0.0, 0.0, 0.8],
                          "extent": [4.6, 1.9, 1.6]}]}
    r = E.frame_metrics(pred, target, {"observable": np.ones((R, C), dtype=bool)}, meta())
    assert r["det_n"] == 2 and r["det_tp"] == 1               # one-to-one: only one detection can match
    assert r["det_near"] == 2 and r["det_gt_hit"] == 1         # P25-style any-match counts both
    agg = E.aggregate([r])
    assert agg["pooled"]["det_precision"] == pytest.approx(0.5)
    assert agg["pooled"]["det_precision_anymatch"] == pytest.approx(1.0)
    assert agg["pooled"]["det_recall"] == pytest.approx(1.0)


def test_actor_beyond_16m_is_outside_primary_range():
    # actor and detection both at x = 18 m (inside the BEV grid, outside the 16 m primary range).
    # rows 46..49 have centre row 47.5 -> x = 30 - 48 * 0.25 = 18.0 exactly; 4 x 8 cells = 2 m^2 (kept)
    blob = box(46, 49, 76, 83)
    pred = {"drivable_prob": np.zeros((R, C)), "dynamic_prob": blob.astype(float)}
    target = {"drivable": np.zeros((R, C)), "dynamic": np.zeros((R, C)),
              "actors": [{"id": 2, "class_name": "vehicle", "is_dynamic": True, "center_ego": [18.0, 0.0, 0.8],
                          "extent": [4.6, 1.9, 1.6]}]}
    r = E.frame_metrics(pred, target, {"observable": np.ones((R, C), dtype=bool)}, meta())
    assert r["det_tp"] == 1 and r["det_gt"] == 1
    assert r["det16_gt"] == 0 and r["det16_n"] == 0            # outside 16 m in both sets
    agg = E.aggregate([r])
    assert math.isnan(agg["pooled"]["det16_recall"])


def test_edge_vehicle_with_centre_outside_grid_is_gt_when_footprint_reaches_it():
    # fixture frame 3 case: centre at x = 30.5 m (outside the 30 m edge), footprint reaches into the grid.
    # Circumscribed radius = 0.5 * hypot(4.6, 1.9) = 2.49 m, so 30.5 <= 30 + 2.49: GT. Blob rows 2..5 -> centre x = 29.0.
    blob = box(2, 5, 76, 83)
    pred = {"drivable_prob": np.zeros((R, C)), "dynamic_prob": blob.astype(float)}
    target = {"drivable": np.zeros((R, C)), "dynamic": np.zeros((R, C)),
              "actors": [{"id": 3, "class_name": "vehicle", "is_dynamic": True, "center_ego": [30.5, 0.0, 0.8],
                          "extent": [4.6, 1.9, 1.6]}]}
    r = E.frame_metrics(pred, target, {"observable": np.ones((R, C), dtype=bool)}, meta())
    assert (r["det_n"], r["det_gt"], r["det_tp"]) == (1, 1, 1)
    # centre at x = 33.0 m: 33 > 30 + 2.49, so not GT; the detection becomes a false positive
    target["actors"][0]["center_ego"] = [33.0, 0.0, 0.8]
    r2 = E.frame_metrics(pred, target, {"observable": np.ones((R, C), dtype=bool)}, meta())
    assert (r2["det_n"], r2["det_gt"], r2["det_tp"]) == (1, 0, 0)


def test_ego_vehicle_and_missing_class_are_handled_explicitly():
    pred, target, masks = perfect_inputs()
    target["actors"] = [{"id": 1, "class_name": "ego_vehicle", "is_dynamic": True, "center_ego": [10.0, 0.0, 0.8],
                         "extent": [4.6, 1.9, 1.6]}]
    r = E.frame_metrics(pred, target, masks, meta())
    assert r["det_gt"] == 0                                     # ego is not a GT object
    target["actors"] = [{"id": 1, "is_dynamic": True, "center_ego": [10.0, 0.0, 0.8], "extent": [4.6, 1.9, 1.6]}]
    with pytest.raises(KeyError, match="class_name"):
        E.frame_metrics(pred, target, masks, meta())


def test_no_actors_gives_nan_detection_counts():
    pred, target, masks = perfect_inputs()
    target.pop("actors")
    r = E.frame_metrics(pred, target, masks, meta())
    assert math.isnan(r["det_n"]) and math.isnan(r["det_gt"]) and r["has_actors"] == 0.0


# ----------------------------------------------------------------------------------------------- input validation
def test_input_validation_refuses_bad_arrays():
    pred, target, masks = perfect_inputs()
    bad_t = dict(target, drivable=np.full((R, C), 0.5))
    with pytest.raises(ValueError, match="0 or 1"):
        E.frame_metrics(pred, bad_t, masks, meta())
    bad_p = dict(pred, drivable_prob=np.full((R, C), 1.5))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        E.frame_metrics(bad_p, target, masks, meta())
    nan_p = dict(pred, dynamic_prob=np.where(np.arange(R * C).reshape(R, C) == 0, np.nan, 0.0))
    with pytest.raises(ValueError, match="non-finite"):
        E.frame_metrics(nan_p, target, masks, meta())
    with pytest.raises(ValueError, match="observable mask"):
        E.frame_metrics(pred, target, {"observable": np.ones((10, 10), dtype=bool)}, meta())
    with pytest.raises(ValueError, match="integer grid"):
        E.frame_metrics(pred, target, masks, meta(bev_spec=dict(SPEC, resolution=0.3)))


def test_history_frames_are_refused():
    pred, target, masks = perfect_inputs()
    with pytest.raises(ValueError, match="history"):
        E.frame_metrics(pred, target, masks, meta(frame=1, temporal_frames=4))
    E.frame_metrics(pred, target, masks, meta(frame=3, temporal_frames=4))   # frame T-1 is the first scored frame


# ----------------------------------------------------------------------------------------------- pooling
def _drv_frame(pred_cells: np.ndarray, target_cells: np.ndarray, frame: int, scene: str = "s1") -> dict:
    pred = {"drivable_prob": pred_cells.astype(float), "dynamic_prob": np.zeros((R, C))}
    target = {"drivable": target_cells.astype(float), "dynamic": np.zeros((R, C))}
    return E.frame_metrics(pred, target, {"observable": np.ones((R, C), dtype=bool)},
                           meta(frame=frame, scene=scene))


def test_pooled_ratio_differs_from_mean_of_ratios():
    t1 = box(0, 0, 0, 9)                           # 10 target cells
    p1 = t1.copy()                                 # frame 1: perfect, tp=10, IoU 1
    t2 = box(10, 10, 0, 9)                         # 10 target cells, disjoint from the prediction
    p2 = box(20, 28, 0, 9)                         # 90 predicted cells, none correct: tp 0, fp 90, fn 10
    rows = [_drv_frame(p1, t1, 3), _drv_frame(p2, t2, 4)]
    assert rows[0]["drv_iou"] == 1.0 and rows[1]["drv_iou"] == 0.0
    agg = E.aggregate(rows)
    assert agg["frame_mean"]["drv_iou_frame_mean"] == pytest.approx(0.5)
    assert agg["pooled"]["drv_iou_pooled"] == pytest.approx(10 / (10 + 90 + 10))   # 10/110
    assert agg["pooled"]["drv_iou_pooled"] != pytest.approx(agg["frame_mean"]["drv_iou_frame_mean"])
    assert agg["primary"][E.PRIMARY_METRIC] == pytest.approx(0.5)


def test_per_scene_and_bin_counts_add_up_to_totals():
    t = box(60, 119, 40, 119)
    p = box(60, 119, 50, 130)
    rows = [_drv_frame(p, t, f, scene=sc) for sc in ("sa", "sb") for f in (3, 4)]
    agg = E.aggregate(rows)
    assert agg["scenes"] == ["sa", "sb"]
    total_tp = sum(r["drv_tp"] for r in rows)
    assert sum(r[f"drv_d{b}_tp"] for r in rows for b in range(4)) == pytest.approx(total_tp)
    assert agg["per_scene"]["sa"]["n_frames"] == 2
    assert agg["per_scene"]["sa"]["pooled"]["drv_iou_pooled"] == pytest.approx(agg["pooled"]["drv_iou_pooled"])
    per_bin = agg["by_distance"]
    assert set(per_bin) == {"0-10", "10-20", "20-30", "30-50"}


def test_duplicate_frames_are_refused():
    t = box(0, 0, 0, 0)
    row = _drv_frame(t, t, 3)
    with pytest.raises(ValueError, match="duplicate"):
        E.aggregate([row, dict(row)])


# ----------------------------------------------------------------------------------------------- paired bootstrap
def _synthetic_rows(seed: int, delta: float, n_scenes: int = 4, n_frames: int = 5):
    rng = np.random.default_rng(seed)
    rows_a, rows_b = [], []
    for s in range(n_scenes):
        base = rng.uniform(0.2, 0.8, n_frames)
        for f in range(n_frames):
            a = float(np.clip(base[f] + delta, 0, 1))
            rows_a.append({"scene_id": f"s{s}", "frame_index": f + 3, "split": "p26_val", "drv_iou": a})
            rows_b.append({"scene_id": f"s{s}", "frame_index": f + 3, "split": "p26_val", "drv_iou": float(base[f])})
    return rows_a, rows_b


def test_paired_bootstrap_identical_variants_give_zero():
    rows_a, _ = _synthetic_rows(1, 0.0)
    res = E.paired_bootstrap(rows_a, rows_a, "drv_iou", n_resamples=200)
    assert res["point_diff"] == 0.0 and res["ci_low"] == 0.0 and res["ci_high"] == 0.0
    assert res["verdict"] == "NO_SIGNIFICANT_DIFFERENCE"


def test_paired_bootstrap_frame_mean_equals_baseline_function():
    rows_a, rows_b = _synthetic_rows(2, 0.05)
    res = E.paired_bootstrap(rows_a, rows_b, "drv_iou", n_resamples=300, seed=2026)
    A = [np.array([r["drv_iou"] for r in rows_a if r["scene_id"] == f"s{s}"]) for s in range(4)]
    B = [np.array([r["drv_iou"] for r in rows_b if r["scene_id"] == f"s{s}"]) for s in range(4)]
    ref = paired_cluster_bootstrap(A, B, n_resamples=300, seed=2026)
    assert res["point_diff"] == ref["point_diff"]
    assert res["ci_low"] == ref["ci_low"] and res["ci_high"] == ref["ci_high"]


def test_paired_bootstrap_direction_for_lower_is_better():
    rows_a, rows_b = _synthetic_rows(3, 0.2)          # learned is 0.2 higher on every frame
    higher = E.paired_bootstrap(rows_a, rows_b, "drv_iou", direction="higher", n_resamples=200)
    lower = E.paired_bootstrap(rows_a, rows_b, "drv_iou", direction="lower", n_resamples=200)
    assert higher["verdict"] == "BEATS_BASELINE" and lower["verdict"] == "WORSE_THAN_BASELINE"


def test_paired_bootstrap_pooled_statistic_identical_is_zero_and_rejects_unknown():
    pred, target, masks = perfect_inputs()
    rows = [E.frame_metrics(pred, target, masks, meta(frame=f, scene=f"s{f % 3}")) for f in range(3, 9)]
    res = E.paired_bootstrap(rows, rows, "drv_iou_pooled", statistic="pooled", n_resamples=100)
    assert res["point_diff"] == 0.0 and res["verdict"] == "NO_SIGNIFICANT_DIFFERENCE"
    with pytest.raises(ValueError):
        E.paired_bootstrap(rows, rows, "not_a_metric", statistic="pooled", n_resamples=10)


def test_paired_bootstrap_refuses_misaligned_rows():
    rows_a, rows_b = _synthetic_rows(4, 0.0)
    with pytest.raises(ValueError, match="same"):
        E.paired_bootstrap(rows_a[:-1], rows_b, "drv_iou", n_resamples=10)


# ----------------------------------------------------------------------------------------------- tracking
def test_track_metrics_not_applicable_without_ids():
    gt = [[{"id": 1, "x": 0.0, "y": 0.0}]]
    det = [[{"x": 0.0, "y": 0.0}]]
    res = E.track_metrics(det, gt)
    assert res["status"] == "NOT_APPLICABLE" and math.isnan(res["mota"])


def test_track_metrics_hand_computed_mota_idsw_idf1():
    # frame 0: GT g1 at 0 m, det t5 at 0.5 m -> TP.   frame 1: GT g1 at 1 m, det t6 at 1.2 m -> TP with an ID switch;
    # GT g2 at 10 m has no detection -> FN.   Totals: ngt 3, tp 2, fn 1, fp 0, idsw 1.   MOTA = 1 - (1+0+1)/3 = 1/3.
    # Co-occurrence: (g1,t5)=1, (g1,t6)=1. One identity assignment: IDTP 1, IDFP 2-1=1, IDFN 3-1=2 -> IDF1 = 2/(2+1+2) = 0.4
    det = [[{"track_id": 5, "x": 0.5, "y": 0.0}], [{"track_id": 6, "x": 1.2, "y": 0.0}]]
    gt = [[{"id": 1, "x": 0.0, "y": 0.0}], [{"id": 1, "x": 1.0, "y": 0.0}, {"id": 2, "x": 10.0, "y": 0.0}]]
    res = E.track_metrics(det, gt)
    assert res["status"] == "OK"
    assert (res["ngt"], res["tp"], res["fn"], res["fp"], res["idsw"]) == (3, 2, 1, 0, 1)
    assert res["mota"] == pytest.approx(1 / 3)
    assert res["idf1"] == pytest.approx(0.4)


# ----------------------------------------------------------------------------------------------- equivalence with P25
def _load_p25():
    spec = importlib.util.spec_from_file_location("benchmark_p25", REPO / "scripts" / "benchmark_p25.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_copied_helpers_match_benchmark_p25_exactly():
    bm = _load_p25()
    rng = np.random.default_rng(11)
    for n in range(1, 6):
        for m in range(1, 6):
            Cm = rng.uniform(0, 10, (n, m))
            assert sorted(E.hungarian(Cm)) == sorted(bm.hungarian(Cm))
    for _ in range(30):
        g = rng.uniform(-10, 10, (rng.integers(0, 6), 2))
        h = rng.uniform(-10, 10, (rng.integers(0, 6), 2))
        pairs_e, _ = E._gated_pairs(g, h, 4.0)
        pairs_b, _ = bm.match_frame(g, h, 4.0)
        assert sorted(pairs_e) == sorted(pairs_b)
    cooc = Counter({(1, 5): 3, (1, 6): 1, (2, 6): 2, (3, 7): 1})
    assert E.idf1_from_cooc(cooc, 5, 4) == bm.idf1_from_cooc(cooc, 5, 4)
    # sequence-level CLEAR-MOT on random sequences
    for _ in range(10):
        seq_d, seq_g = [], []
        for _f in range(6):
            seq_g.append([{"id": int(i), "x": float(x), "y": float(y)}
                          for i, (x, y) in enumerate(rng.uniform(-8, 8, (rng.integers(0, 4), 2)))])
            seq_d.append([{"track_id": int(10 + j), "x": float(x), "y": float(y)}
                          for j, (x, y) in enumerate(rng.uniform(-8, 8, (rng.integers(0, 4), 2)))])
        ours = E.track_metrics(seq_d, seq_g, gate_m=4.0)
        sc = bm.TrackScorer(4.0)
        tot = Counter()
        for dfr, gfr in zip(seq_d, seq_g):
            r = sc.update([g["id"] for g in gfr], [(g["x"], g["y"]) for g in gfr],
                          [d["track_id"] for d in dfr], [(d["x"], d["y"]) for d in dfr])
            for k in ("ngt", "tp", "fn", "fp", "idsw", "frag"):
                tot[k] += r[k]
        assert (ours["ngt"], ours["tp"], ours["fn"], ours["fp"], ours["idsw"], ours["frag"]) == \
            (tot["ngt"], tot["tp"], tot["fn"], tot["fp"], tot["idsw"], tot["frag"])


def test_bev_iou_agrees_with_metrics_module():
    rng = np.random.default_rng(5)
    a = rng.uniform(size=(R, C)) > 0.5
    b = rng.uniform(size=(R, C)) > 0.5
    obs = rng.uniform(size=(R, C)) > 0.2
    pred = {"drivable_prob": a.astype(float), "dynamic_prob": np.zeros((R, C))}
    target = {"drivable": b.astype(float), "dynamic": np.zeros((R, C))}
    r = E.frame_metrics(pred, target, {"observable": obs}, meta())
    assert r["drv_iou"] == pytest.approx(M.bev_iou(a, b, valid=obs))


def test_module_has_no_torch_or_oracle_import():
    tree = ast.parse((SRC / "openrealityview" / "training" / "p3_eval.py").read_text(encoding="utf-8"))
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names.append(("." * node.level) + (node.module or ""))
    banned = ("torch", "openrealityview.datasets.oracle", "openrealityview.datasets.synthetic",
              "openrealityview.datasets.oracle_loader", "scripts")
    assert not [n for n in names if any(n == b or n.startswith(b + ".") or n.endswith(b) for b in banned)], names
    code = ("import sys; import openrealityview.training.p3_eval; "
            "bad=[m for m in sys.modules if m=='torch' or m.startswith('openrealityview.datasets.oracle') "
            "or m.startswith('openrealityview.datasets.synthetic')]; print(bad)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin", "CUDA_VISIBLE_DEVICES": ""},
                         timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]", out.stdout


def test_count_keys_are_all_written_by_frame_metrics():
    pred, target, masks = perfect_inputs()
    target["depth_m"] = depth_grid()
    pred["depth_pred_m"] = depth_grid()
    target["depth_group"] = np.full((2, 3, 4), 2)
    r = E.frame_metrics(pred, target, masks, meta())
    missing = [k for k in E.count_keys() if k not in r]
    assert missing == []
    assert len(set(E.count_keys())) == len(E.count_keys())
