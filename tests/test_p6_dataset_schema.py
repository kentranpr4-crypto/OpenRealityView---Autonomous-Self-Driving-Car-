"""P6 schema: nav vector, nav and step-target models, observation field names. Pure numpy/pydantic."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from pydantic import ValidationError

from openrealityview.datasets.p6_oracle_loader import P6StepTargets
from openrealityview.datasets.p6_schema import (
    NAV_DIM,
    NAV_K,
    NAV_SPACING_M,
    P6NavRecord,
    nav_vector,
    nav_vector_layout,
    validate_action,
)
from openrealityview.datasets.schema import FORBIDDEN_INFERENCE_FIELDS, forbidden_fields_in
from openrealityview.sim.expert import ExecutedActionSampler, P6NoiseConfig
from openrealityview.sim.types import P6Observation, P6Supervision


def _wp(x=None):
    return [[5.0 * k, 0.1 * k] for k in range(1, NAV_K + 1)] if x is None else x


def test_nav_constants():
    assert NAV_K == 5 and NAV_SPACING_M == 5.0 and NAV_DIM == 11
    assert "speed" in nav_vector_layout()


def test_nav_vector_layout_and_dtype():
    v = nav_vector({"waypoints_ego_m": _wp(), "ego_speed_mps": 7.5})
    assert v.shape == (NAV_DIM,) and v.dtype == np.float32
    assert np.allclose(v[:2], [5.0, 0.1], atol=1e-6)  # first waypoint (x, y), ego frame, x forward
    assert np.allclose(v[-2:-1], [0.5], atol=1e-6)  # last waypoint x (25 m ahead)
    assert v[-1] == pytest.approx(7.5)


@pytest.mark.parametrize("bad", [
    {"waypoints_ego_m": [[1.0, 0.0]] * 4, "ego_speed_mps": 1.0},  # too few waypoints
    {"waypoints_ego_m": [[1.0, 0.0, 0.0]] * 5, "ego_speed_mps": 1.0},  # 3-vectors
    {"waypoints_ego_m": [[np.nan, 0.0]] * 5, "ego_speed_mps": 1.0},  # NaN
    {"waypoints_ego_m": [[1.0, 0.0]] * 5, "ego_speed_mps": -0.1},  # negative speed
    {"waypoints_ego_m": [[1.0, 0.0]] * 5},  # missing speed
])
def test_nav_vector_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        nav_vector(bad)


def test_nav_record_round_trip_and_validation():
    vec = nav_vector({"waypoints_ego_m": _wp(), "ego_speed_mps": 3.0})
    rec = P6NavRecord.from_vector(4, vec)
    again = P6NavRecord.model_validate_json(rec.model_dump_json())
    assert again.frame_id == 4 and np.allclose(np.asarray(again.nav, np.float32), vec)
    with pytest.raises(ValidationError):
        P6NavRecord.from_vector(4, vec[:-1])
    with pytest.raises(ValidationError):
        P6NavRecord.model_validate({**rec.model_dump(), "unknown_key": 1})  # StrictModel


def test_step_targets_accept_valid_and_reject_bad_values():
    base = dict(frame_id=0, sim_time_s=0.0, executed_action=[0.2, -0.4], expert_action=[0.1, 0.3],
                crash_vehicle=False, crash_object=False, out_of_road=False, arrive_dest=False,
                route_completion=0.3, progress_m=1.2)
    P6StepTargets.model_validate(base)
    for key, val in [("executed_action", [1.5, 0.0]), ("expert_action", [float("nan"), 0.0]),
                     ("executed_action", [0.0]), ("route_completion", 1.2), ("route_completion", -0.1),
                     ("progress_m", float("inf"))]:
        with pytest.raises(ValidationError):
            P6StepTargets.model_validate({**base, key: val})
    with pytest.raises(ValidationError):
        P6StepTargets.model_validate({**base, "extra": 1})


def test_validate_action():
    assert validate_action([0.0, 1.0]).shape == (2,)
    for bad in ([2.0, 0.0], [0.0, float("nan")], [0.0, 0.0, 0.0], [-1.5, 0.0]):
        with pytest.raises(ValueError):
            validate_action(bad)


def test_inference_fields_pass_the_forbidden_field_policy():
    obs_fields = [f.name for f in dataclasses.fields(P6Observation)]
    assert forbidden_fields_in(obs_fields) == []
    assert forbidden_fields_in(P6NavRecord.model_fields.keys()) == []
    # the oracle containers are expected to contain forbidden-looking names (they are oracle data)
    sup_fields = [f.name for f in dataclasses.fields(P6Supervision)]
    assert "occupancy" in sup_fields and "occupancy" in FORBIDDEN_INFERENCE_FIELDS


def test_observation_and_supervision_share_only_the_frame_id():
    a = {f.name for f in dataclasses.fields(P6Observation)}
    b = {f.name for f in dataclasses.fields(P6Supervision)}
    assert (a & b) == {"frame_id"}  # the only shared key, by design
    assert "expert_action" not in a and "executed_action" not in a and "occupancy" not in a


def test_noise_sampler_is_deterministic_and_clipped():
    cfg = P6NoiseConfig(sigma=0.3, burst_prob=0.0)
    s1 = ExecutedActionSampler(cfg, episode_seed=5, max_steps=50)
    s2 = ExecutedActionSampler(cfg, episode_seed=5, max_steps=50)
    expert = np.array([0.95, -0.9])
    outs1 = [s1(t, expert)[0] for t in range(20)]
    outs2 = [s2(t, expert)[0] for t in range(20)]
    assert all(np.array_equal(a, b) for a, b in zip(outs1, outs2))
    assert all(np.all(np.abs(a) <= 1.0) for a in outs1)
    assert any(not np.allclose(a, expert) for a in outs1)


def test_zero_noise_returns_the_expert_action_exactly():
    s = ExecutedActionSampler(P6NoiseConfig(sigma=0.0, burst_prob=0.0), episode_seed=1, max_steps=10)
    e = np.array([0.25, -0.5])
    ex, sigma, burst = s(3, e)
    assert np.array_equal(ex, e) and sigma == 0.0 and burst is False


def test_burst_window_is_inside_the_episode_and_has_the_burst_sigma():
    cfg = P6NoiseConfig(sigma=0.0, burst_prob=1.0, burst_len_steps=5, burst_sigma=0.5)
    s = ExecutedActionSampler(cfg, episode_seed=2, max_steps=30)
    assert s.has_burst and 0 <= s.burst_start <= 30 - 5
    flags = [s.in_burst(t) for t in range(30)]
    assert sum(flags) == 5
    first = flags.index(True)
    assert first == s.burst_start
    _, sigma, burst = s(first, np.zeros(2))
    assert burst is True and sigma == pytest.approx(0.5)


def test_dataset_version_is_p6_0_2_and_p6_0_1_stays_accepted():
    from openrealityview.datasets.p6_schema import P6_ACCEPTED_DATASET_VERSIONS, P6_DATASET_VERSION, P6_SCHEMA_VERSION

    assert P6_DATASET_VERSION == "p6-0.2" and P6_SCHEMA_VERSION == "p6-0.2"
    assert P6_ACCEPTED_DATASET_VERSIONS == ("p6-0.1", "p6-0.2")
    assert "planar" in nav_vector_layout()  # the nav speed is the planar ego speed from p6-0.2 on
