"""P3-G0 schema compatibility (A1, A2): the optional part / clearance fields are additive and opt-in.

Fast tests (< 30 s for this file). Synthetic only (SYNTHETIC_BENCH). CPU only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from openrealityview.datasets import synthetic as S
from openrealityview.datasets.export import _actor_json
from openrealityview.datasets.oracle_schema import (
    PART_BODY,
    PART_CABIN,
    PART_WHEEL,
    ActorRecord,
    OracleTargets,
)
from openrealityview.datasets.validate import ValidationReport, _check_part_geometry

REPO = Path(__file__).resolve().parents[1]
# p26_test is NOT read here (NOT_PRISTINE; P26 rules allow only data validation of it, and this is a schema test).
LEGACY_DIRS = [REPO / "examples" / "fixture" / "scenes", REPO / "runs" / "p26" / "scenes" / "tune" / "scenes",
               REPO / "runs" / "p26" / "scenes" / "val" / "scenes",
               REPO / "runs" / "p25" / "scenes" / "tune" / "scenes", REPO / "runs" / "p25" / "scenes" / "eval" / "scenes"]


def _legacy_actor(actor_id=2, cls="vehicle"):
    T = np.eye(4)
    T[:3, 3] = [5.0, -2.0, 0.8]
    return {
        "actor_id": actor_id,
        "class_name": cls,
        "is_dynamic": True,
        "T_world_actor": {"T": T.tolist(), "name": "T_world_actor"},
        "extent_m": [4.6, 1.9, 1.6],
    }


def _small_rig():
    return S.make_rig(S.default_paths()["rig"], scale=0.25)  # 160 x 90, as the other dataset tests


def _bev():
    from openrealityview.geometry import BevGridSpec

    return BevGridSpec.from_yaml(S.default_paths()["bev"])


def test_legacy_actor_json_without_new_keys_validates_unchanged():
    rec = ActorRecord.model_validate(_legacy_actor())
    assert rec.body_clearance_m is None and rec.parts is None
    # the writer must not add the optional keys to a legacy record
    assert "body_clearance_m" not in _actor_json(rec) and "parts" not in _actor_json(rec)


def test_optional_fields_are_validated_when_present():
    bad_clear = _legacy_actor()
    bad_clear["body_clearance_m"] = 1.5
    with pytest.raises(ValidationError):
        ActorRecord.model_validate(bad_clear)
    bad_part = _legacy_actor()
    bad_part["parts"] = [{"part": "wheel", "centre_actor_m": [0, 0], "extent_m": [0.66, 0.22, 0.66]}]
    with pytest.raises(ValidationError):
        ActorRecord.model_validate(bad_part)
    unknown_kind = _legacy_actor()
    unknown_kind["parts"] = [{"part": "mirror", "centre_actor_m": [0, 0, 0], "extent_m": [0.1, 0.1, 0.1]}]
    with pytest.raises(ValidationError):
        ActorRecord.model_validate(unknown_kind)


def test_unknown_top_level_keys_are_still_rejected():
    rec = _legacy_actor()
    rec["wheel_boxes"] = []  # a non-schema key must still be refused (StrictModel)
    with pytest.raises(ValidationError):
        ActorRecord.model_validate(rec)


def test_oracle_part_map_must_match_semantic_shape():
    sem = {"front": np.zeros((4, 6), np.uint8)}
    OracleTargets(frame_id=0, semantic=sem, part={"front": np.zeros((4, 6), np.uint8)})
    with pytest.raises(ValueError):
        OracleTargets(frame_id=0, semantic=sem, part={"front": np.zeros((4, 5), np.uint8)})
    with pytest.raises(ValueError):
        OracleTargets(frame_id=0, semantic={}, part={"front": np.zeros((4, 6), np.uint8)})


def test_default_config_has_no_part_export():
    cfg = S.SyntheticConfig()
    assert cfg.export_part_geometry is False
    assert S.SyntheticConfig.from_dict({"export": {"part_geometry": True}}).export_part_geometry is True
    assert S.SyntheticConfig.from_dict({}).export_part_geometry is False


def test_part_flag_leaves_every_pixel_unchanged_and_codes_match_semantics():
    from dataclasses import replace

    base = S.SyntheticConfig(seed=3101, n_frames=2, road_radius_m=300.0, ego_v0_mps=9.0, teacher_views=2,
                             teacher_width=128, teacher_height=72, vehicle_clearance_range_m=(0.12, 0.30),
                             vehicle_scale_range=(0.9, 1.1), sun_azimuth_jitter_deg=20.0)
    off = S.SyntheticSimulator(base, rig=_small_rig(), bev=_bev()).render(1)
    on = S.SyntheticSimulator(replace(base, export_part_geometry=True), rig=_small_rig(), bev=_bev()).render(1)
    inf_a, ora_a = off
    inf_b, ora_b = on
    for cam in inf_a.images:
        assert np.array_equal(inf_a.images[cam], inf_b.images[cam])
        assert np.array_equal(ora_a.depth[cam], ora_b.depth[cam], equal_nan=True)
        assert np.array_equal(ora_a.semantic[cam], ora_b.semantic[cam])
        assert np.array_equal(ora_a.instance[cam], ora_b.instance[cam])
    assert ora_a.part == {}  # off: no part maps at all
    assert sorted(ora_b.part) == sorted(ora_b.semantic)
    for cam in ora_b.part:
        p, s = ora_b.part[cam], ora_b.semantic[cam]
        assert np.array_equal(p > 0, s == S.SEM_VEHICLE)  # every vehicle pixel has a part, nothing else does
        assert set(np.unique(p)).issubset({0, PART_BODY, PART_CABIN, PART_WHEEL})
    # actor records carry clearance and the 6 parts only on the flagged generator
    veh = [a for a in ora_b.actors if a.class_name in ("vehicle", "ego_vehicle")]
    assert veh and all(a.body_clearance_m is not None and len(a.parts) == 6 for a in veh)
    assert all(a.body_clearance_m is None and a.parts is None for a in ora_a.actors)
    for a in veh:
        kinds = sorted(p.part for p in a.parts)
        assert kinds == ["body", "cabin", "wheel", "wheel", "wheel", "wheel"]


def test_part_boxes_are_inside_the_whole_vehicle_box_and_wheels_touch_road():
    from dataclasses import replace

    cfg = S.SyntheticConfig(seed=3102, n_frames=1, road_radius_m=None, teacher_views=2, teacher_width=128,
                            teacher_height=72, export_part_geometry=True, vehicle_scale_range=(0.9, 1.1),
                            vehicle_clearance_range_m=(0.12, 0.30))
    _, ora = S.SyntheticSimulator(replace(cfg), rig=_small_rig(), bev=_bev()).render(0)
    rep = ValidationReport(target="unit")
    for a in ora.actors:
        if a.parts is None:
            continue
        _check_part_geometry(a, "unit", rep)
    assert rep.ok, rep.to_text()


def test_validator_flags_a_wheel_off_the_road_and_a_clearance_mismatch():
    rec = _legacy_actor()
    rec["body_clearance_m"] = 0.3  # declared 0.3 m, but the body below is built with a 0.2 m sill
    rec["parts"] = [
        # whole-box half z = 0.8; body bottom = c_z - 0.5 = -0.6 -> sill = -0.6 + 0.8 = 0.2 m
        {"part": "body", "centre_actor_m": [0, 0, -0.1], "extent_m": [4.6, 1.9, 1.0]},
        {"part": "cabin", "centre_actor_m": [-0.5, 0, 0.5], "extent_m": [2.2, 1.6, 0.6]},
        {"part": "wheel", "centre_actor_m": [1.35, 0.8, -0.47 + 0.07], "extent_m": [0.66, 0.22, 0.66]},
        {"part": "wheel", "centre_actor_m": [1.35, -0.8, -0.47], "extent_m": [0.66, 0.22, 0.66]},
        {"part": "wheel", "centre_actor_m": [-1.35, 0.8, -0.47], "extent_m": [0.66, 0.22, 0.66]},
        {"part": "wheel", "centre_actor_m": [-1.35, -0.8, -0.47], "extent_m": [0.66, 0.22, 0.66]},
    ]
    rep = ValidationReport(target="unit")
    _check_part_geometry(ActorRecord.model_validate(rec), "unit", rep)
    codes = {i.code for i in rep.issues}
    assert "WHEEL_NOT_ON_ROAD" in codes  # first wheel is raised by 0.07 m
    assert "CLEARANCE_MISMATCH" in codes  # body sill is not 0.3 m above the road
    assert "PART_OUTSIDE_BBOX" not in codes


@pytest.mark.parametrize("d", [p for p in LEGACY_DIRS if p.is_dir()], ids=lambda p: str(p.relative_to(REPO)))
def test_existing_datasets_have_no_optional_fields_and_no_part_maps(d):
    """Old data (fixture, P2.5, P2.6) stays byte-level untouched by the schema change: no new keys, no part maps."""
    n = 0
    for actors_json in sorted(d.glob("*/frames/000000/targets/actors.json")):
        for rec in json.loads(actors_json.read_text(encoding="utf-8")):
            assert "body_clearance_m" not in rec and "parts" not in rec, actors_json
            ActorRecord.model_validate(rec)
            n += 1
        assert not (actors_json.parent / "part").exists(), actors_json
    assert n > 0 or not any(d.glob("*/frames")), f"no actors found under {d}"
