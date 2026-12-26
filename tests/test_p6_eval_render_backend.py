"""Render backend selection and the hardware request guard (closed_loop/render.py, scripts/p6_closed_loop_eval.py).

No simulator, no GL: fake envs and a fake clock. The CLI test only runs while the simulator has no render_backend option
(sim peer P6-A2 not landed); once it has, that test skips itself and the guard is exercised through the functions.
"""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from openrealityview.closed_loop import render as rb  # noqa: E402
from openrealityview.closed_loop.render import (  # noqa: E402
    RenderBackendError,
    RenderRefused,
    apply_render_backend,
    env_render_backend_supported,
    gl_renderer_of,
    is_software_renderer,
    measure_render_rate,
    require_render_backend,
    resolve_render_backend,
)

SCRIPT = REPO / "scripts" / "p6_closed_loop_eval.py"


@dataclasses.dataclass
class _NoOptionConfig:  # what P6EnvConfig looks like today (no render_backend field)
    map: int = 3
    render: bool = True


@dataclasses.dataclass
class _OptionConfig(_NoOptionConfig):  # what it looks like once P6-A2 lands
    render_backend: str = "software"


class _Clock:
    """Every call advances time by 0.5 s: each measured step is 0.5 s, each reset 0.5 s."""

    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        self.t += 0.5
        return self.t


class _FakeEnv:
    def __init__(self, renderer, done_every=None):
        self.gl_renderer = renderer
        self.done_every = done_every
        self.n_steps = 0
        self.resets = []
        self.closed = False
        self.camera_names = tuple(f"cam{i}" for i in range(6))

    def reset(self, seed):
        self.resets.append(seed)
        return None

    def step(self, action):
        self.n_steps += 1
        done = bool(self.done_every and self.n_steps % self.done_every == 0)
        return None, None, done, {}

    def close(self):
        self.closed = True


# ----------------------------------------------------------------------------- renderer classification
@pytest.mark.parametrize("name, software", [
    ("llvmpipe (LLVM 15.0.7, 256 bits)", True),
    ("softpipe", True),
    ("Mesa swrast", True),
    ("", True),
    (None, True),
    ("NVIDIA GeForce RTX 4090/PCIe/SSE2", False),
    ("Mesa Intel(R) Graphics (ADL GT2)", False),
])
def test_software_renderer_names_are_recognised(name, software):
    assert is_software_renderer(name) is software


# ----------------------------------------------------------------------------- resolution and the request guard
def test_cli_flag_wins_over_env_overrides_and_nothing_is_the_sim_default():
    assert resolve_render_backend("hardware", {"render_backend": "software"}) == "hardware"
    assert resolve_render_backend(None, {"render_backend": "hardware"}) == "hardware"
    assert resolve_render_backend(None, {}) is None
    assert resolve_render_backend(None, None) is None
    with pytest.raises(RenderBackendError):
        resolve_render_backend("llvmpipe", None)


def test_hardware_needs_rendering_and_needs_the_simulator_option():
    require_render_backend("software", render=False, env_cls=_NoOptionConfig)  # software: nothing to check
    require_render_backend(None, render=False, env_cls=_NoOptionConfig)
    with pytest.raises(RenderBackendError, match="needs rendering"):
        require_render_backend("hardware", render=False, env_cls=_OptionConfig)
    with pytest.raises(RenderBackendError, match="P6-A2"):
        require_render_backend("hardware", render=True, env_cls=_NoOptionConfig)  # refused, never downgraded
    require_render_backend("hardware", render=True, env_cls=_OptionConfig)


def test_env_support_is_read_from_the_config_fields():
    assert env_render_backend_supported(_OptionConfig) is True
    assert env_render_backend_supported(_NoOptionConfig) is False


def test_apply_writes_the_option_only_when_the_simulator_has_it():
    base = {"map": 3}
    assert apply_render_backend(dict(base), None, env_cls=_OptionConfig) == base  # no request: untouched
    assert apply_render_backend(dict(base), "hardware", env_cls=_OptionConfig)["render_backend"] == "hardware"
    assert apply_render_backend(dict(base), "software", env_cls=_OptionConfig)["render_backend"] == "software"
    assert apply_render_backend(dict(base), "software", env_cls=_NoOptionConfig) == base  # today's behaviour kept


def test_the_simulator_real_config_matches_the_guard_today():
    """Pins the current state: P6EnvConfig has no render_backend field until P6-A2 lands. Update when it does."""
    from openrealityview.sim.metadrive_env import P6EnvConfig

    if env_render_backend_supported(P6EnvConfig):
        pytest.skip("P6-A2 has landed: the simulator exposes render_backend")
    assert not env_render_backend_supported(P6EnvConfig)


# ----------------------------------------------------------------------------- the GL renderer and the rate
def test_gl_renderer_is_read_from_the_env_or_its_settings():
    assert gl_renderer_of(_FakeEnv("NVIDIA")) == "NVIDIA"
    assert gl_renderer_of(_FakeEnv(None)) is None

    class _Settings:
        gl_settings = {"gl_renderer": "llvmpipe"}

    assert gl_renderer_of(_Settings()) == "llvmpipe"


def test_a_software_renderer_under_a_hardware_request_stops_before_measuring():
    env = _FakeEnv("llvmpipe (LLVM 15.0.7, 256 bits)")
    with pytest.raises(RenderRefused) as err:
        measure_render_rate(lambda: env, seeds=[2000], max_steps=30, episodes=1, action=[0.0, 0.2],
                            max_wall_s=1e9, require_hardware=True, clock=_Clock())
    assert "llvmpipe" in str(err.value)
    assert env.closed is True and env.n_steps == 0  # no step was timed on the wrong renderer


def test_measurement_summary_with_a_fake_clock():
    env = _FakeEnv("NVIDIA GeForce RTX 4090/PCIe/SSE2")
    res = measure_render_rate(lambda: env, seeds=[2000, 2001], max_steps=15, episodes=2, action=[0.0, 0.2],
                              max_wall_s=1e9, require_hardware=True, clock=_Clock())
    assert res["n_steps"] == 30 and res["n_episodes"] == 2
    assert res["steps_per_s"] == pytest.approx(2.0)  # 0.5 s per step
    assert res["reset_s_median"] == pytest.approx(0.5)
    assert res["gl_renderer"] == "NVIDIA GeForce RTX 4090/PCIe/SSE2"
    assert res["truncated"] is False
    assert env.resets == [2000, 2001] and env.closed is True


def test_software_is_measured_but_labelled_when_hardware_is_not_required():
    env = _FakeEnv("llvmpipe")
    res = measure_render_rate(lambda: env, seeds=[2000], max_steps=25, episodes=1, action=[0.0, 0.2],
                              max_wall_s=1e9, require_hardware=False, clock=_Clock())
    assert res["gl_renderer"] == "llvmpipe" and res["n_steps"] == 25


def test_too_few_steps_is_not_a_rate_and_an_early_episode_end_counts_as_fewer_steps():
    with pytest.raises(ValueError, match="not a rate"):
        measure_render_rate(lambda: _FakeEnv("NVIDIA"), seeds=[2000], max_steps=5, episodes=1, action=[0, 0],
                            max_wall_s=1e9, require_hardware=True, clock=_Clock())
    with pytest.raises(ValueError, match="not a rate"):
        measure_render_rate(lambda: _FakeEnv("NVIDIA", done_every=2), seeds=[2000], max_steps=100, episodes=1,
                            action=[0, 0], max_wall_s=1e9, require_hardware=True, clock=_Clock())


def test_the_wall_guard_truncates_and_says_so():
    res = measure_render_rate(lambda: _FakeEnv("NVIDIA"), seeds=[2000], max_steps=1000, episodes=1,
                              action=[0.0, 0.2], max_wall_s=40.0, require_hardware=True, clock=_Clock())
    assert res["truncated"] is True and res["n_steps"] >= 20


# ----------------------------------------------------------------------------- the CLI (only while no option exists)
def _cli_env():
    env = {k: v for k, v in os.environ.items() if k not in ("ORV_GPU_APPROVAL_TOKEN", "ORV_GPU_APPROVAL_FILE")}
    env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def test_cli_hardware_without_rendering_is_a_usage_error(tmp_path):
    proc = subprocess.run([sys.executable, str(SCRIPT), "--policy", "expert", "--split", "val", "--episodes", "1",
                           "--out", str(tmp_path / "o"), "--no-render", "--render-backend", "hardware"],
                          capture_output=True, text=True, env=_cli_env(), cwd=str(tmp_path), timeout=300, check=False)
    assert proc.returncode == 2, proc.stderr
    assert "needs rendering" in proc.stderr
    assert not (tmp_path / "o").exists()


def test_cli_refuses_a_hardware_request_while_the_simulator_has_no_option(tmp_path):
    from openrealityview.sim.metadrive_env import P6EnvConfig

    if env_render_backend_supported(P6EnvConfig):
        pytest.skip("P6-A2 has landed: the guard is exercised through the functions above")
    out = tmp_path / "o"
    proc = subprocess.run([sys.executable, str(SCRIPT), "--policy", "bc", "--checkpoint", "none", "--split", "val",
                           "--episodes", "1", "--out", str(out), "--render-backend", "hardware"],
                          capture_output=True, text=True, env=_cli_env(), cwd=str(tmp_path), timeout=300, check=False)
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "P6-A2" in proc.stderr and "llvmpipe" in proc.stderr
    assert not out.exists()  # nothing ran, nothing written


# ----------------------------------------------------------------------------- the harness refuses a fake hardware claim
class _NullPolicy:
    name = "bc"
    privileged = False
    uses_images = True

    def reset(self, episode_seed=None):
        return None

    def act(self, inputs):  # pragma: no cover - the refusal happens before any action
        raise AssertionError("a policy must not act when the renderer contradicts the request")


def test_harness_stops_the_run_when_hardware_was_requested_and_llvmpipe_reports(tmp_path):
    from openrealityview.closed_loop.harness import run_episode, run_suite

    with pytest.raises(RenderRefused):
        run_episode(_FakeEnv("llvmpipe"), _NullPolicy(), seed=2000, split="val", max_steps=3,
                    meta={"render_backend": "hardware"})
    env = _FakeEnv("llvmpipe")
    with pytest.raises(RenderRefused):
        run_suite(env_factory=lambda: env, policy=_NullPolicy(), seeds=[2000, 2001], split="val",
                  out_dir=tmp_path / "o", max_steps=3, meta={"render_backend": "hardware", "run_key": "k"},
                  log=lambda m: None)
    assert env.closed is True  # the env is closed even though the run stopped
    assert not (tmp_path / "o" / "episodes").exists() or not any((tmp_path / "o" / "episodes").iterdir())


def test_software_runs_are_not_refused_and_record_the_renderer(tmp_path):
    from openrealityview.closed_loop.harness import run_episode

    rec = run_episode(_FakeEnv("llvmpipe"), _NullPolicy(), seed=2000, split="val", max_steps=3,
                      meta={"render_backend": "software"})
    assert rec["gl_renderer"] == "llvmpipe"  # recorded (the episode itself errors on the stub observation)
    assert rec["render_backend"] == "software"
    assert rec["termination"] == "error"  # the stub observation is None: an episode error, not a run refusal
