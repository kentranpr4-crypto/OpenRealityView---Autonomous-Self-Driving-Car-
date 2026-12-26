"""Tests for openrealityview.release.reference (P3-G2 camera-geometry reference API).

CPU only, no network, no torch. The synthetic artifacts are written by ``_write_artifacts`` with the same rules
as scripts/p3g2_geometric_reference.py (the format is the contract); the real release artifacts are checked when
they exist under runs/p3g2/geometric_reference.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from openrealityview.release import reference as R
from openrealityview.release.reference import (
    FrameSetMismatchError,
    IntegrityError,
    MaskMismatchError,
    compare_paired,
    comparison_report,
    gt_digest,
    load_reference,
    mask_digest,
    reference_rows,
    score_learned,
)

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
REAL_DIR = REPO / "runs" / "p3g2" / "geometric_reference"

SPEC = {"x_min": 0.0, "x_max": 4.0, "y_min": 0.0, "y_max": 4.0, "resolution": 0.25}   # 16 x 16 cells
SHAPE = (16, 16)


def _frames(n_scenes=3, frames=4, seed=0):
    """Synthetic GT, eval masks and observable masks for n_scenes x frames (frame_index 3..)."""
    rng = np.random.default_rng(seed)
    keys, gt, dyn, eval_c, obs, actors = [], [], [], [], [], []
    for s in range(n_scenes):
        for f in range(3, 3 + frames):
            keys.append((f"scene_{s}", f))
            d = (rng.random(SHAPE) > 0.5)
            # ensure union > 0 for the IoU: at least one drivable cell in the eval mask
            gt.append(d.astype(np.float32))
            dyn.append((rng.random(SHAPE) > 0.9).astype(np.float32))
            e = rng.random(SHAPE) > 0.2
            e[0, 0] = True
            eval_c.append(e)
            obs.append(np.ones(SHAPE, dtype=bool))
            actors.append([{"id": 1, "class_name": "vehicle", "is_dynamic": True, "center_ego": [1.5, 0.5, 0.0],
                            "extent": [4.0, 2.0, 1.5]}] if (f + s) % 2 == 0 else [])
    return keys, gt, dyn, eval_c, obs, actors


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_artifacts(directory: Path, n_scenes=3, frames=4, seed=0, noisy=True):
    """Write a reference in the release format. Returns (directory, reference predictions dict)."""
    from openrealityview.training.p3_eval import aggregate, frame_metrics

    keys, gt, dyn, eval_c, obs, actors = _frames(n_scenes, frames, seed)
    rng = np.random.default_rng(seed + 1)
    rows, e_list, o_list = [], [], []
    preds = {}
    for i, k in enumerate(keys):
        if noisy:
            p = np.clip(gt[i] * 0.7 + rng.random(SHAPE) * 0.3, 0, 1).astype(np.float32)
        else:
            p = gt[i].copy()
        q = np.clip(dyn[i] * 0.6 + rng.random(SHAPE) * 0.2, 0, 1).astype(np.float32)
        preds[k] = {"drivable_prob": p, "dynamic_prob": q}
        meta = {"scene_id": k[0], "frame_index": k[1], "split": "p3_val", "bev_spec": SPEC, "temporal_frames": 4}
        row = frame_metrics({"drivable_prob": p, "dynamic_prob": q},
                            {"drivable": gt[i], "dynamic": dyn[i], "actors": actors[i]},
                            {"observable": obs[i], "eval_cells": eval_c[i]}, meta)
        row["mask_digest"] = mask_digest(eval_c[i], obs[i])
        row["gt_digest"] = gt_digest(gt[i], dyn[i], actors[i])
        row["model"] = "CAMERA_GEOMETRY"
        rows.append(row)
        e_list.append(eval_c[i])
        o_list.append(obs[i])
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "per_frame.json").write_text(json.dumps(R.json_safe(rows), indent=1, allow_nan=False), encoding="utf-8")
    np.savez_compressed(directory / "masks.npz", eval_cells=np.stack(e_list), observable=np.stack(o_list),
                        scene_id=np.array([k[0] for k in keys]), frame_index=np.array([k[1] for k in keys], dtype=np.int64))
    agg = aggregate(rows)
    metrics = {"schema": R.REFERENCE_SCHEMA, "bev_spec": SPEC, "primary": agg["primary"],
               "artifact_sha256": {"per_frame.json": _sha(directory / "per_frame.json"),
                                   "masks.npz": _sha(directory / "masks.npz")}}
    (directory / "REFERENCE_METRICS.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    targets = {k: {"drivable": gt[i], "dynamic": dyn[i], "actors": actors[i]} for i, k in enumerate(keys)}
    return directory, preds, targets


@pytest.fixture()
def artifacts(tmp_path):
    return _write_artifacts(tmp_path / "ref")


# ------------------------------------------------------------------------------------------------ integrity

def test_load_roundtrip_and_digests(artifacts):
    d, _, _ = artifacts
    ref = load_reference(d)
    assert len(ref.keys) == 12
    assert ref.eval_cells.shape == (12, 16, 16) and ref.eval_cells.dtype == bool
    assert set(ref.mask_digests) == set(ref.keys)
    assert all(len(v) == 64 for v in ref.mask_digests.values())


def test_tampered_masks_file_is_refused(artifacts):
    d, _, _ = artifacts
    raw = (d / "masks.npz").read_bytes()
    (d / "masks.npz").write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(IntegrityError):
        load_reference(d)


def test_tampered_row_mask_digest_is_refused(artifacts):
    d, _, _ = artifacts
    rows = json.loads((d / "per_frame.json").read_text())
    rows[0]["mask_digest"] = "0" * 64
    (d / "per_frame.json").write_text(json.dumps(rows), encoding="utf-8")
    metrics = json.loads((d / "REFERENCE_METRICS.json").read_text())
    metrics["artifact_sha256"]["per_frame.json"] = _sha(d / "per_frame.json")
    (d / "REFERENCE_METRICS.json").write_text(json.dumps(metrics), encoding="utf-8")
    with pytest.raises(IntegrityError):
        load_reference(d)


def test_missing_artifact_is_refused(tmp_path):
    with pytest.raises(IntegrityError):
        load_reference(tmp_path / "does_not_exist")


# ------------------------------------------------------------------------------------------------ scoring

def test_perfect_predictor_scores_iou_one(tmp_path):
    d, _, targets = _write_artifacts(tmp_path / "ref", noisy=True)
    ref = load_reference(d)
    perfect = {k: {"drivable_prob": targets[k]["drivable"].astype(float),
                   "dynamic_prob": targets[k]["dynamic"].astype(float)} for k in ref.keys}
    rows = score_learned(ref, perfect, targets, name="perfect")
    ious = [r["drv_iou"] for r in rows]
    assert all(abs(v - 1.0) < 1e-12 for v in ious)
    assert all(r["model"] == "perfect" for r in rows)
    assert all(r["mask_digest"] == ref.mask_digests[(r["scene_id"], r["frame_index"])] for r in rows)


def test_score_learned_uses_identical_masks_as_reference(artifacts):
    d, preds, targets = artifacts
    ref = load_reference(d)
    rows = score_learned(ref, preds, targets, name="noisy")
    for r in rows:
        k = (r["scene_id"], int(r["frame_index"]))
        i = ref.index[k]
        assert r["eval_cells"] == float(ref.eval_cells[i].sum())


def test_self_comparison_gives_zero_difference(artifacts):
    d, _, _ = artifacts
    ref = load_reference(d)
    rows = reference_rows(ref)
    res = compare_paired(rows, rows, "drv_iou")
    assert res["point_diff"] == 0.0 and res["ci_low"] == 0.0 and res["ci_high"] == 0.0
    assert res["verdict"] == "NO_SIGNIFICANT_DIFFERENCE"
    assert res["n_frames"] == 12


def test_identical_masks_are_enforced_on_compare(artifacts):
    d, preds, targets = artifacts
    ref = load_reference(d)
    learned = score_learned(ref, preds, targets, name="learned")
    ref_rows = reference_rows(ref)
    bad = [dict(r) for r in ref_rows]
    bad[3]["mask_digest"] = "f" * 64
    with pytest.raises(MaskMismatchError):
        compare_paired(learned, bad, "drv_iou")
    with pytest.raises(MaskMismatchError):
        comparison_report(learned, bad)


def test_missing_mask_digest_is_refused(artifacts):
    d, preds, targets = artifacts
    ref = load_reference(d)
    learned = score_learned(ref, preds, targets, name="learned")
    no_digest = [{k: v for k, v in r.items() if k != "mask_digest"} for r in reference_rows(ref)]
    with pytest.raises(MaskMismatchError):
        compare_paired(learned, no_digest, "drv_iou")


def test_frame_set_mismatch_is_refused(artifacts):
    d, preds, targets = artifacts
    ref = load_reference(d)
    partial = dict(preds)
    partial.pop(next(iter(partial)))
    with pytest.raises(FrameSetMismatchError):
        score_learned(ref, partial, targets)
    learned = score_learned(ref, preds, targets)
    with pytest.raises(FrameSetMismatchError):
        compare_paired(learned[:-1], reference_rows(ref), "drv_iou")


def test_targets_must_match_reference_gt_digest(artifacts):
    d, preds, targets = artifacts
    ref = load_reference(d)
    k = ref.keys[0]
    tampered = dict(targets)
    tampered[k] = {"drivable": 1.0 - targets[k]["drivable"], "dynamic": targets[k]["dynamic"],
                   "actors": targets[k]["actors"]}
    with pytest.raises(IntegrityError):
        score_learned(ref, preds, tampered)


def test_nonfinite_prediction_is_refused(artifacts):
    d, preds, targets = artifacts
    ref = load_reference(d)
    k = ref.keys[1]
    bad = dict(preds)
    bad[k] = {"drivable_prob": np.full(SHAPE, np.nan), "dynamic_prob": preds[k]["dynamic_prob"]}
    with pytest.raises(Exception):
        score_learned(ref, bad, targets)


def test_wrong_grid_prediction_is_refused(artifacts):
    d, preds, targets = artifacts
    ref = load_reference(d)
    k = ref.keys[1]
    bad = dict(preds)
    bad[k] = {"drivable_prob": np.zeros((8, 8)), "dynamic_prob": np.zeros((8, 8))}
    with pytest.raises(Exception):
        score_learned(ref, bad, targets)


# ------------------------------------------------------------------------------------------------ verdicts

def _synthetic_rows(values_by_frame, scenes):
    rows = []
    for s in scenes:
        for f in range(3, 3 + len(values_by_frame[s])):
            rows.append({"scene_id": s, "frame_index": f, "split": "p3_val", "drv_iou": float(values_by_frame[s][f - 3]),
                         "mask_digest": f"m{s}{f}"})
    return rows


def _stat_inputs(delta):
    scenes = [f"s{i}" for i in range(6)]
    base = {s: np.linspace(0.6, 0.9, 17) for s in scenes}
    lhs = {s: base[s] + delta for s in scenes}
    return _synthetic_rows(lhs, scenes), _synthetic_rows(base, scenes)


def test_verdict_beats_when_learned_is_consistently_better():
    learned, ref = _stat_inputs(+0.05)
    res = compare_paired(learned, ref, "drv_iou", n_resamples=300)
    assert res["verdict"] == "BEATS_BASELINE" and res["ci_low"] > 0


def test_verdict_worse_when_learned_is_consistently_worse():
    learned, ref = _stat_inputs(-0.05)
    res = compare_paired(learned, ref, "drv_iou", n_resamples=300)
    assert res["verdict"] == "WORSE_THAN_BASELINE" and res["ci_high"] < 0


def test_verdict_no_difference_when_equal():
    learned, ref = _stat_inputs(0.0)
    res = compare_paired(learned, ref, "drv_iou", n_resamples=300)
    assert res["verdict"] == "NO_SIGNIFICANT_DIFFERENCE"


def test_verdict_not_computable_when_all_nan():
    learned = _synthetic_rows({"s0": [np.nan] * 3, "s1": [np.nan] * 3}, ["s0", "s1"])
    ref = _synthetic_rows({"s0": [np.nan] * 3, "s1": [np.nan] * 3}, ["s0", "s1"])
    res = compare_paired(learned, ref, "drv_iou", n_resamples=50)
    assert res["verdict"] == "NOT_COMPUTABLE"


def test_primary_is_frame_mean_with_protocol_seed(artifacts):
    d, preds, targets = artifacts
    ref = load_reference(d)
    learned = score_learned(ref, preds, targets)
    res = compare_paired(learned, reference_rows(ref), "drv_iou")
    assert res["n_resamples"] == 2000 and res["seed"] == 2026 and res["statistic"] == "frame_mean"


def test_comparison_report_structure(artifacts):
    d, preds, targets = artifacts
    ref = load_reference(d)
    learned = score_learned(ref, preds, targets)
    rep = comparison_report(learned, reference_rows(ref))
    assert rep["primary"]["endpoint"] == "drv_iou_frame_mean"
    assert set(rep["per_scene"]) == {"scene_0", "scene_1", "scene_2"}
    assert "dyn_iou_frame_mean" in rep["secondary_exploratory"]


# ------------------------------------------------------------------------------------------------ module contract

def test_default_reference_dir_is_release_path():
    p = R.default_reference_dir()
    assert p.parts[-2:] == ("manifests", "geometric_reference")


def test_import_does_not_load_torch():
    code = ("import sys; sys.path.insert(0, %r); import openrealityview.release.reference as r; "
            "print('torch' in sys.modules)") % str(SRC)
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "False"


def test_json_nan_roundtrip():
    assert R.json_safe({"a": float("nan"), "b": 1.0}) == {"a": None, "b": 1.0}
    assert np.isnan(R.from_json_value(None, "drv_iou"))
    assert R.from_json_value(None, "scene_id") is None


# ------------------------------------------------------------------------------------------------ real artifacts

@pytest.mark.skipif(not (REAL_DIR / "REFERENCE_METRICS.json").is_file(), reason="reference artifacts not generated")
def test_real_reference_artifacts_load_and_match_metrics():
    ref = load_reference(REAL_DIR)
    assert len(ref.keys) == 102
    assert ref.eval_cells.shape == (102, 240, 160)
    assert ref.metrics["split"] == "p3_val"
    assert all(k[0].startswith("p3_val_") and k[1] >= 3 for k in ref.keys)
    frame_mean = np.nanmean([r["drv_iou"] for r in ref.rows])
    assert abs(frame_mean - ref.metrics["primary"]["drv_iou_frame_mean"]) < 1e-9
