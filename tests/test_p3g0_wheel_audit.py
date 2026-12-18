"""P3-G0 wheel / road audit (A3): the audit outputs are tune-only, reproduce the disk data, and are internally consistent.

Reads runs/p3g0/wheel_road_audit/*.json only (no scene data, no holdout). Label: SYNTHETIC_BENCH. Fast.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from openrealityview.datasets import p3_splits as P3

REPO = Path(__file__).resolve().parents[1]
AUDIT = REPO / "runs" / "p3g0" / "wheel_road_audit" / "WHEEL_ROAD_AUDIT.json"
MANIFEST = REPO / "runs" / "p3g0" / "splits" / "P3_SPLIT_MANIFEST.json"
TUNE_SCENES = {"p26_tune_3101", "p26_tune_3102", "p26_tune_3103", "p26_tune_3104"}


@pytest.fixture(scope="module")
def audit():
    return json.loads(AUDIT.read_text(encoding="utf-8"))


def test_audit_is_tune_only_and_uses_the_audit_policy(audit):
    assert set(audit["scenes"]) == TUNE_SCENES
    assert audit["split"].startswith("p26_tune")
    man = P3.load_p3_manifest(MANIFEST)
    P3.assert_split_allowed(man, "p26_tune", "audit")
    with pytest.raises(P3.P3SplitError):
        P3.assert_split_allowed(man, "p26_tune", "train")
    with pytest.raises(P3.P3SplitError):
        P3.assert_split_allowed(man, "p26_tune", "select")


def test_rerender_reproduces_the_disk_data_on_every_frame(audit):
    ident = audit["identity_with_disk_pooled"]
    frames = ident["frames"]
    assert frames == 80
    for key in ("rgb_jpeg_equal", "semantic_equal", "instance_equal", "depth_f16_equal", "occupancy_equal"):
        assert ident[key] == frames, f"{key}: {ident[key]} of {frames} frames equal"
    assert ident["part_present"] == frames


def test_gt_side_wheel_pixels_are_vehicle_with_an_instance(audit):
    gt = audit["gt_checks"]
    assert gt["wheel_px"] > 0
    assert gt["wheel_px_sem_vehicle"] == gt["wheel_px"]
    assert gt["wheel_px_instance_nonzero"] == gt["wheel_px"]


def test_teacher_side_rates_are_recorded_and_in_range(audit):
    """Ego footprints are class 0 in the rig occupancy by design (ego excluded from the base set); other vehicles are not."""
    r = audit["teacher_checks_rates"]
    for k in ("wheel", "body", "ego_wheel", "ego_body"):
        assert r[k]["footprint_cells"] > 0
        for name in ("drivable", "occ_dynamic", "occ_static", "occ_free"):
            assert 0.0 <= r[k][name] <= 1.0
        assert r[k]["occ_dynamic"] + r[k]["occ_static"] + r[k]["occ_free"] == pytest.approx(1.0, abs=1e-9)
    assert r["ego_wheel"]["occ_free"] == pytest.approx(1.0)
    assert r["wheel"]["occ_free"] == pytest.approx(0.0)


@pytest.mark.parametrize("group", ["wheel", "body", "cabin", "road_surface"])
def test_confusion_rows_are_proper_distributions(audit, group):
    rows = audit["confusion_by_distance"][group]
    for name, row in rows.items():
        if row["n"] == 0:
            continue
        total = sum(row[p] for p in audit["predicted_classes"])
        assert total == pytest.approx(1.0, abs=1e-9), (group, name)


def test_confusion_totals_match_across_distance_bins(audit):
    for group in ("wheel", "body", "cabin"):
        rows = audit["confusion_by_distance"][group]
        per_bin = sum(rows[b]["n"] for b in audit["bins"]["distance_m"])
        assert per_bin == rows["all"]["n"]


@pytest.mark.requires_local_artifacts("docs/logs/p3g0_data_wheel_audit_aggregate.log")
def test_log_is_present_and_pins_the_json(audit):
    log = REPO / "docs" / "logs" / "p3g0_data_wheel_audit_aggregate.log"
    assert log.is_file()
    text = log.read_text(encoding="utf-8")
    assert "wheel" in text and "ROAD=" in text
