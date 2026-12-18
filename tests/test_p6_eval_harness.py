"""Closed-loop harness tests with a FAKE env (same API as P6MetaDriveEnv). No MetaDrive, no torch, no rendering."""

from __future__ import annotations

import json
import numpy as np
import pytest

from openrealityview.closed_loop.harness import (
    EPISODE_SCHEMA,
    ConflictError,
    build_summary,
    episode_path,
    load_episodes,
    run_episode,
    run_suite,
)
from openrealityview.closed_loop.policies import ConstantPolicy, PolicyInputs
from openrealityview.geometry.calibration import REQUIRED_CAMERA_NAMES
from openrealityview.sim.types import P6Observation, P6Supervision

META = {"label": "CPU_SMOKE_PLUMBING_ONLY", "untrained": True, "checkpoint": None, "checkpoint_sha256": None,
        "wm_profile": "cpu_smoke", "env_config": {"max_steps": 10}, "env_config_hash": "e" * 64, "render": False,
        "max_steps": 10, "max_wall_s": None, "run_key": "k" * 64, "git": {"available": False}}


class FakeEnv:
    """Scripted env. ``script[seed]`` = {done_at, outcome, raise_at} ; ``fail_reset`` = seeds whose reset raises."""

    instances = 0

    def __init__(self, script=None, fail_reset=(), clock=None):
        FakeEnv.instances += 1
        self.script = dict(script or {})
        self.fail_reset = set(fail_reset)
        self.closed = 0
        self.seen_inputs = []
        self._seed = None
        self._t = 0

    def _obs(self, t):
        images = {n: np.full((4, 6, 3), t % 255, np.uint8) for n in REQUIRED_CAMERA_NAMES}
        return P6Observation(frame_id=t, sim_time_s=0.2 * t, images=images, ego=None,
                             nav=np.arange(11, dtype=np.float32))

    def reset(self, seed):
        if seed in self.fail_reset:
            raise ValueError(f"no such map {seed}")
        self._seed, self._t = int(seed), 0
        return self._obs(0)

    def step(self, action):
        spec = self.script.get(self._seed, {})
        self._t += 1
        if spec.get("raise_at") == self._t:
            raise RuntimeError("simulator exploded")
        done_at = spec.get("done_at")
        done = done_at is not None and self._t >= done_at
        outcome = spec.get("outcome") if done else None
        sup = P6Supervision(
            frame_id=self._t - 1, executed_action=np.asarray(action, float), expert_action=np.array([0.77, -0.77]),
            crash_vehicle=outcome == "crash_vehicle", crash_object=outcome == "crash_object",
            out_of_road=outcome == "out_of_road", arrive_dest=outcome == "arrive_dest",
            route_completion=min(1.0, 0.1 * self._t), progress_m=1.5, occupancy=np.zeros((2, 1, 1), np.uint8))
        info = {"terminal_reason": outcome or "running"}
        return self._obs(self._t), sup, bool(done), info

    def expert_action(self):
        return np.array([0.77, -0.77])

    def close(self):
        self.closed += 1


class Recorder:
    """Policy that records its inputs and returns a fixed action (the harness must give it PolicyInputs only)."""

    name = "recorder"
    uses_images = True
    privileged = False

    def __init__(self, action=(0.1, 0.2), raise_seed=None):
        self.action = np.asarray(action, float)
        self.raise_seed = raise_seed  # the policy raises on its 2nd call inside this map seed's episode
        self.calls = []
        self.resets = []
        self._in_episode = 0

    def reset(self, episode_seed=None):
        self.resets.append(episode_seed)
        self._in_episode = 0

    def act(self, inputs):
        self.calls.append(inputs)
        self._in_episode += 1
        if self.raise_seed is not None and self.resets[-1] == self.raise_seed and self._in_episode == 2:
            raise FloatingPointError("policy numerics")
        return self.action.copy(), {"best_cost": 1.5, "top_k_costs": [1.0, 2.0]}


def _suite(tmp_path, env_list, policy, seeds, *, resume=False, retry_errors=False, max_steps=10, meta=META,
           store_steps=True):
    created = []

    def factory():
        env = env_list.pop(0) if env_list else FakeEnv()
        created.append(env)
        return env

    stats = run_suite(env_factory=factory, policy=policy, seeds=seeds, split="val", out_dir=tmp_path,
                      max_steps=max_steps, meta=meta, resume=resume, retry_errors=retry_errors,
                      store_steps=store_steps, log=lambda m: None)
    return stats, created


def _read(tmp_path, seed, name="recorder"):
    return json.loads(episode_path(tmp_path, "val", seed, name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("outcome,flags,success,collision,offroad", [
    ("arrive_dest", {}, True, False, False),
    ("crash_vehicle", {}, False, True, False),
    ("crash_object", {}, False, True, False),
    ("out_of_road", {}, False, False, True),
])
def test_termination_reasons_map_to_metrics(tmp_path, outcome, flags, success, collision, offroad):
    env = FakeEnv({1: {"done_at": 3, "outcome": outcome}})
    stats, _ = _suite(tmp_path, [env], Recorder(), [1])
    rec = _read(tmp_path, 1)
    assert rec["termination"] == outcome
    assert rec["steps"] == 3
    assert rec["success"] is success and rec["collision"] is collision and rec["offroad"] is offroad
    assert rec["route_completion"] == pytest.approx(0.3)
    assert rec["distance_m"] == pytest.approx(4.5)
    assert rec["env_terminal_reason"] == outcome
    assert stats == {"ran": 1, "skipped": 0, "errors": 0}


def test_max_steps_termination_when_nothing_happens(tmp_path):
    stats, envs = _suite(tmp_path, [FakeEnv()], Recorder(), [5], max_steps=4)
    rec = _read(tmp_path, 5)
    assert rec["termination"] == "max_steps"
    assert rec["steps"] == 4 and rec["success"] is False and rec["collision"] is False
    assert envs[0].closed == 1  # env always closed at the end of a suite


def test_error_in_reset_is_recorded_and_the_suite_continues(tmp_path):
    env_a = FakeEnv(fail_reset=[2])
    env_b = FakeEnv({3: {"done_at": 1, "outcome": "arrive_dest"}})
    stats, envs = _suite(tmp_path, [env_a, env_b], Recorder(), [1, 2, 3])
    bad = _read(tmp_path, 2)
    assert bad["termination"] == "error"
    assert "ValueError" in bad["error"] and "no such map 2" in bad["error"]
    assert _read(tmp_path, 3)["termination"] == "arrive_dest"
    assert stats["errors"] == 1 and stats["ran"] == 3
    assert env_a.closed >= 1  # the env that produced the error is closed and rebuilt


def test_error_inside_the_simulator_step_is_recorded_with_partial_steps(tmp_path):
    env = FakeEnv({1: {"raise_at": 2}})
    _suite(tmp_path, [env], Recorder(), [1])
    rec = _read(tmp_path, 1)
    assert rec["termination"] == "error" and rec["steps"] == 1
    assert "simulator exploded" in rec["error"]


def test_policy_exception_is_an_episode_error_not_a_crash(tmp_path):
    pol = Recorder(raise_seed=2)
    stats, _ = _suite(tmp_path, [FakeEnv(), FakeEnv()], pol, [1, 2])
    assert _read(tmp_path, 1)["termination"] == "max_steps"
    rec2 = _read(tmp_path, 2)
    assert rec2["termination"] == "error" and "FloatingPointError" in rec2["error"]
    assert stats["errors"] == 1


def test_env_construction_failure_is_recorded_per_episode(tmp_path):
    def factory():
        raise OSError("engine did not start")

    run_suite(env_factory=factory, policy=Recorder(), seeds=[7], split="val", out_dir=tmp_path, max_steps=3,
              meta=META, log=lambda m: None)
    rec = _read(tmp_path, 7)
    assert rec["termination"] == "error" and "env construction failed" in rec["error"]


def test_wall_timeout_stops_between_steps(tmp_path):
    ticks = iter(float(i) for i in range(0, 1000))
    env = FakeEnv()
    rec = run_episode(env, Recorder(), seed=1, split="val", max_steps=50, meta=META, max_wall_s=3.5,
                      clock=lambda: next(ticks))
    assert rec["termination"] == "wall_timeout"
    assert 0 < rec["steps"] < 50


def test_policy_sees_only_inputs_never_supervision(tmp_path):
    pol = Recorder()
    env = FakeEnv({1: {"done_at": 2, "outcome": "crash_vehicle"}})
    _suite(tmp_path, [env], pol, [1])
    assert pol.calls, "the policy was never called"
    for inp in pol.calls:
        assert type(inp) is PolicyInputs
        assert set(vars(inp)) == {"frame_id", "images", "nav"}
        assert not hasattr(inp, "expert_action") and not hasattr(inp, "crash_vehicle")
        assert inp.images.shape == (6, 3, 4, 6) and inp.images.dtype == np.uint8
        # the stub env's supervision carries expert_action [0.77, -0.77]: no policy input may contain that value
        assert not np.any(np.isclose(inp.nav, 0.77))
    assert pol.resets == [1]


def test_policy_outputs_are_validated(tmp_path):
    bad = Recorder(action=(2.0, 0.0))  # out of [-1, 1]
    _suite(tmp_path, [FakeEnv()], bad, [1])
    rec = _read(tmp_path, 1)
    assert rec["termination"] == "error" and "ValueError" in rec["error"]


def test_episode_json_schema_and_provenance(tmp_path):
    _suite(tmp_path, [FakeEnv({1: {"done_at": 2, "outcome": "arrive_dest"}})], Recorder(), [1])
    rec = _read(tmp_path, 1)
    required = {"schema", "seed", "split", "policy", "label", "untrained", "checkpoint", "checkpoint_sha256",
                "run_key", "env_config_hash", "render", "max_steps", "git", "steps", "termination", "error",
                "route_completion", "collision", "offroad", "success", "distance_m", "mean_abs_dsteer",
                "latency_ms", "latency_ms_p50", "latency_ms_p95", "policy_wall_s", "sim_wall_s", "reset_s",
                "episode_wall_s", "env_terminal_reason", "created_utc", "host", "per_step"}
    assert required <= set(rec)
    assert rec["schema"] == EPISODE_SCHEMA and rec["label"] == "CPU_SMOKE_PLUMBING_ONLY"
    assert rec["untrained"] is True and rec["render"] is False
    assert rec["termination"] in ("arrive_dest", "crash_vehicle", "crash_object", "out_of_road", "max_steps",
                                  "wall_timeout", "error")
    assert len(rec["latency_ms"]) == rec["steps"] == 2
    step0 = rec["per_step"][0]
    assert step0["policy_info"]["best_cost"] == 1.5 and step0["policy_info"]["top_k_costs"] == [1.0, 2.0]
    assert rec["mean_abs_dsteer"] == pytest.approx(0.0)  # constant steering


def test_one_step_episode_has_undefined_dsteer_not_zero(tmp_path):
    _suite(tmp_path, [FakeEnv({1: {"done_at": 1, "outcome": "crash_object"}})], Recorder(), [1])
    assert _read(tmp_path, 1)["mean_abs_dsteer"] is None


def test_store_steps_false_omits_per_step_records(tmp_path):
    _suite(tmp_path, [FakeEnv({1: {"done_at": 1, "outcome": "arrive_dest"}})], Recorder(), [1], store_steps=False)
    assert "per_step" not in _read(tmp_path, 1)


def test_existing_output_without_resume_is_refused_and_nothing_overwritten(tmp_path):
    _suite(tmp_path, [FakeEnv()], Recorder(), [1])
    before = episode_path(tmp_path, "val", 1, "recorder").read_bytes()
    with pytest.raises(ConflictError):
        _suite(tmp_path, [FakeEnv()], Recorder(), [1, 2])
    assert episode_path(tmp_path, "val", 1, "recorder").read_bytes() == before
    assert not episode_path(tmp_path, "val", 2, "recorder").exists()  # refused up front, nothing ran


def test_resume_skips_finished_episodes(tmp_path):
    _suite(tmp_path, [FakeEnv(), FakeEnv()], Recorder(), [1, 2])
    stats, _ = _suite(tmp_path, [FakeEnv()], Recorder(), [1, 2, 3], resume=True)
    assert stats == {"ran": 1, "skipped": 2, "errors": 0}
    assert len(load_episodes(tmp_path)) == 3


def test_resume_refuses_a_different_run_key(tmp_path):
    _suite(tmp_path, [FakeEnv()], Recorder(), [1])
    other = dict(META, run_key="z" * 64)
    with pytest.raises(ConflictError):
        _suite(tmp_path, [FakeEnv()], Recorder(), [1], resume=True, meta=other)


def test_resume_retries_errors_only_when_asked(tmp_path):
    _suite(tmp_path, [FakeEnv(fail_reset=[4])], Recorder(), [4])
    assert _read(tmp_path, 4)["termination"] == "error"
    stats, _ = _suite(tmp_path, [FakeEnv()], Recorder(), [4], resume=True)
    assert stats["skipped"] == 1 and _read(tmp_path, 4)["termination"] == "error"
    stats2, _ = _suite(tmp_path, [FakeEnv()], Recorder(), [4], resume=True, retry_errors=True)
    assert stats2["skipped"] == 0 and _read(tmp_path, 4)["termination"] == "max_steps"


def test_privileged_policy_is_bound_to_the_env_expert(tmp_path):
    class Expert(Recorder):
        name = "expert"
        privileged = True
        uses_images = False

        def __init__(self):
            super().__init__()
            self.source = None

        def bind_privileged(self, source):
            self.source = source

        def act(self, inputs):
            return np.asarray(self.source(), float), {}

    pol = Expert()
    _suite(tmp_path, [FakeEnv({1: {"done_at": 2, "outcome": "arrive_dest"}})], pol, [1])
    rec = _read(tmp_path, 1, name="expert")
    assert rec["privileged"] is True and rec["termination"] == "arrive_dest"
    assert rec["per_step"][0]["action"] == [0.77, -0.77]


def test_build_summary_groups_labels_and_pairs_on_shared_seeds(tmp_path):
    pol_a = ConstantPolicy((0.0, 0.2))
    pol_a.name = "bc"
    pol_b = Recorder()
    pol_b.name = "wm"
    scripts = {1: {"done_at": 2, "outcome": "arrive_dest"}, 2: {"done_at": 2, "outcome": "crash_vehicle"}}
    _suite(tmp_path, [FakeEnv(scripts), FakeEnv(scripts)], pol_a, [1, 2], meta=dict(META, untrained=False,
                                                                                    label="CPU_EVAL"))
    _suite(tmp_path, [FakeEnv(scripts), FakeEnv(scripts)], pol_b, [1, 2])
    summary = build_summary(load_episodes(tmp_path), label="CPU_SMOKE_PLUMBING_ONLY", out_dir=str(tmp_path),
                            comparisons=[("bc", "wm")], n_resamples=200, seed=5)
    assert summary["schema"].startswith("p6-closed-loop-summary/")
    block = summary["splits"]["val"]
    assert set(block["groups"]) == {"bc", "wm"}
    assert block["groups"]["bc"]["label"] == "CPU_EVAL"
    assert block["groups"]["wm"]["label"] == "CPU_SMOKE_PLUMBING_ONLY"
    comp = block["comparisons"][0]
    assert comp["a"] == "bc" and comp["b"] == "wm" and comp["n_pairs"] == 2
    assert comp["metrics"]["success"]["diff"] == pytest.approx(0.0)  # both policies: success on seed 1 only
    assert any("different labels" in w for w in block["warnings"])  # labels differ: flagged, not hidden
    assert block["groups"]["wm"]["timing"]["episodes_timed"] == 2
    assert summary["bootstrap"]["seed"] == 5 and summary["bootstrap"]["n_resamples"] == 200


def test_summary_missing_partner_is_a_warning_not_a_fake_pair(tmp_path):
    bc_only = Recorder()
    bc_only.name = "bc"
    _suite(tmp_path, [FakeEnv()], bc_only, [1])
    summary = build_summary(load_episodes(tmp_path), label="x", out_dir=str(tmp_path), comparisons=[("bc", "wm")],
                            n_resamples=10, seed=0)
    block = summary["splits"]["val"]
    assert block["comparisons"] == []
    assert any("needs exactly one run of each" in w for w in block["warnings"])


def test_summary_is_silent_when_neither_policy_of_a_pair_was_run(tmp_path):
    _suite(tmp_path, [FakeEnv()], Recorder(), [1])  # policy "recorder": not part of the (bc, wm) pair
    summary = build_summary(load_episodes(tmp_path), label="x", out_dir=str(tmp_path), comparisons=[("bc", "wm")],
                            n_resamples=10, seed=0)
    assert summary["splits"]["val"]["warnings"] == []


def test_progress_lines_report_reset_and_each_step(tmp_path):
    lines = []
    env = FakeEnv({1: {"done_at": 2, "outcome": "arrive_dest"}})
    run_episode(env, Recorder(), seed=1, split="val", max_steps=5, meta=META, progress=lines.append)
    assert lines[0].startswith("[closed-loop] val seed=1 reset done")
    assert sum("t=" in ln for ln in lines) == 2 and "done=True" in lines[-1]
