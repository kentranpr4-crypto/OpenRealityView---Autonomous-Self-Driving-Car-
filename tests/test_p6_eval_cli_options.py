"""Closed-loop CLI options (slice 3): Intel-iGPU renderer flags, eval-time planner overrides and the H2 ablation switch.

Everything runs with a FAKE simulator env and (for wm) a FAKE checkpoint loader, in-process through ``main()``: no
MetaDrive, no rendering, no GPU. The real weights-unchanged check of the safety switch lives in
tests/test_p6_wm_disable_safety.py.
"""

from __future__ import annotations

import importlib
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from openrealityview.closed_loop.config import PLANNER_OVERRIDE_KINDS, parse_planner_overrides  # noqa: E402
from openrealityview.closed_loop.harness import run_key  # noqa: E402
from openrealityview.geometry.calibration import REQUIRED_CAMERA_NAMES  # noqa: E402


def _cli():
    spec = importlib.util.spec_from_file_location("p6_closed_loop_eval_cli", REPO / "scripts" / "p6_closed_loop_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------------------------- fake simulator env
class FakeEnv:
    """Stands in for P6MetaDriveEnv: same reset/step/close surface, no physics, no GL."""

    instances: list = []
    renderer = "Mesa Intel(R) Graphics (ADL GT2)"

    def __init__(self, config):
        self.config = dict(config)
        self.gl_renderer = None
        self.seeds = []
        self._t = 0
        FakeEnv.instances.append(self)

    def _obs(self):
        render = bool(self.config.get("render", False))
        images = ({name: np.zeros((144, 256, 3), np.uint8) for name in REQUIRED_CAMERA_NAMES} if render else {})
        return SimpleNamespace(frame_id=self._t, images=images, nav=np.zeros(11, np.float32))

    def reset(self, seed):
        self.seeds.append(int(seed))
        self._t = 0
        self.gl_renderer = self.renderer if self.config.get("render") else None
        return self._obs()

    def step(self, action):
        self._t += 1
        done = self._t >= 2
        sup = SimpleNamespace(crash_vehicle=False, crash_object=False, out_of_road=False, arrive_dest=False,
                              route_completion=0.1 * self._t, progress_m=0.5)
        return self._obs(), sup, done, {"terminal_reason": "max_steps" if done else None}

    def close(self):
        return None


class FakeLoaded:
    """What worldmodel.checkpoint.load_policy returns, as far as the harness reads it."""

    def __init__(self, planner_overrides=None):
        self.mode = "wm"
        self.label = "CPU_SMOKE_PLUMBING_ONLY"
        self.meta = {"planner_overrides": dict(planner_overrides or {})}

    def act(self, images, nav):
        return np.zeros(2, np.float32), {}

    def reset(self):
        return None


@pytest.fixture()
def fake_env(monkeypatch):
    import openrealityview.sim.metadrive_env as sim_env

    FakeEnv.instances = []
    monkeypatch.setattr(sim_env, "P6MetaDriveEnv", FakeEnv)
    return FakeEnv


@pytest.fixture()
def fake_loader(monkeypatch):
    """Replaces worldmodel.checkpoint.load_policy: records the call and applies overrides the way the real loader
    reports them (planner_overrides in meta)."""
    import openrealityview.worldmodel.checkpoint as ckpt

    calls = []

    def _load(path, device="cpu", planner_overrides=None):
        calls.append({"path": str(path), "device": device, "planner_overrides": planner_overrides})
        return FakeLoaded(planner_overrides)

    monkeypatch.setattr(ckpt, "load_policy", _load)
    return calls


def _episodes(out: Path):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / "episodes").glob("*.json"))]


def _summary(out: Path):
    return json.loads((out / "summary.json").read_text(encoding="utf-8"))


# -------------------------------------------------------------------------------------------- help and usage refusals
def test_help_lists_the_new_options():
    proc = __import__("subprocess").run([sys.executable, str(REPO / "scripts" / "p6_closed_loop_eval.py"), "--help"],
                                        capture_output=True, text=True, timeout=120, check=False)
    assert proc.returncode == 0
    for flag in ("--hardware-egl-vendor", "--require-renderer-regex", "--planner-override", "--planner-disable-safety"):
        assert flag in proc.stdout


@pytest.mark.parametrize("argv, needle", [
    (["--policy", "random", "--split", "val", "--planner-override", "population=8"], "apply to --policy wm only"),
    (["--policy", "wm", "--split", "val", "--planner-override", "population=8"], "trained checkpoint"),
    (["--policy", "wm", "--split", "val", "--checkpoint", "x.pt", "--planner-override", "lambda_sigreg=0.1"],
     "not allowed at eval time"),
    (["--policy", "wm", "--split", "val", "--checkpoint", "x.pt", "--planner-override", "population=2.5"],
     "takes an integer"),
    (["--policy", "wm", "--split", "val", "--checkpoint", "x.pt", "--planner-disable-safety",
      "--planner-override", "disable_safety=false"], "conflicts"),
    (["--policy", "random", "--split", "val", "--hardware-egl-vendor", "mesa"], "applies to --render-backend hardware"),
    (["--policy", "random", "--split", "val", "--render-backend", "software", "--hardware-egl-vendor", "mesa"],
     "applies to --render-backend hardware"),
    (["--policy", "random", "--split", "val", "--no-render", "--require-renderer-regex", "Intel"], "needs rendering"),
    (["--policy", "random", "--split", "val", "--render", "--require-renderer-regex", "("], "not a valid regular"),
])
def test_option_misuse_is_a_usage_error_before_anything_runs(tmp_path, fake_env, argv, needle, capsys):
    out = tmp_path / "o"
    code = _cli().main([*argv, "--out", str(out)])
    assert code == 2
    assert needle in capsys.readouterr().err
    assert not out.exists() and FakeEnv.instances == []


def test_hardware_flags_need_the_hardware_backend_even_with_a_regex(tmp_path, fake_env, capsys):
    code = _cli().main(["--policy", "random", "--split", "val", "--episodes", "1", "--render", "--render-backend",
                        "software", "--require-renderer-regex", "Intel", "--out", str(tmp_path / "o")])
    # a regex alone is allowed with software rendering (it is checked against the renderer actually used)
    assert code == 0


# ------------------------------------------------------------------------------------------------- pure parsing
def test_planner_override_keys_are_exactly_the_eval_keys_of_the_checkpoint_module():
    from openrealityview.worldmodel.checkpoint import PLANNER_EVAL_KEYS

    assert set(PLANNER_OVERRIDE_KINDS) == set(PLANNER_EVAL_KEYS)


def test_parsed_values_have_the_declared_types():
    got = parse_planner_overrides(["population=16", "w_collision=2", "gamma=0.9", "disable_safety=TRUE", "top_k=3"])
    assert got == {"population": 16, "w_collision": 2.0, "gamma": 0.9, "disable_safety": True, "top_k": 3}
    assert isinstance(got["w_collision"], float) and isinstance(got["population"], int)
    assert parse_planner_overrides([], disable_safety=True) == {"disable_safety": True}
    with pytest.raises(ValueError, match="more than once"):
        parse_planner_overrides(["population=1", "population=2"])
    with pytest.raises(ValueError, match="not KEY=VAL"):
        parse_planner_overrides(["population"])
    with pytest.raises(ValueError, match="is not a bool, int or float"):
        parse_planner_overrides(["disable_safety=yes"])
    with pytest.raises(ValueError, match="takes true or false"):
        parse_planner_overrides(["disable_safety=1"])


def test_run_key_is_unchanged_without_overrides_and_differs_with_them():
    base = dict(policy="wm", split="test_heldout", checkpoint_sha256="a" * 64, env_config_hash="b" * 64, max_steps=200,
                render=True, wm_profile="gpu_main", untrained=False)
    assert run_key(**base) == run_key(**base, planner_overrides={})
    assert run_key(**base) != run_key(**base, planner_overrides={"disable_safety": True})
    assert run_key(**base, planner_overrides={"population": 8, "elites": 2}) == \
        run_key(**base, planner_overrides={"elites": 2, "population": 8})  # order does not matter


# --------------------------------------------------------------------------------------------- in-process runs
def test_heldout_seed_range_2000_to_2049_runs_and_is_recorded(tmp_path, fake_env):
    out = tmp_path / "heldout"
    code = _cli().main(["--policy", "random", "--split", "test_heldout", "--episodes", "50", "--seed-start", "2000",
                        "--max-steps", "2", "--out", str(out)])
    assert code == 0
    seeds = sorted(e["seed"] for e in _episodes(out))
    assert seeds == list(range(2000, 2050))
    assert all(e["split"] == "test_heldout" for e in _episodes(out))


def test_renderer_flags_reach_the_env_config_episode_json_and_summary(tmp_path, fake_env):
    out = tmp_path / "intel"
    code = _cli().main(["--policy", "random", "--split", "val", "--episodes", "2", "--max-steps", "2", "--render",
                        "--render-backend", "hardware", "--hardware-egl-vendor", "mesa",
                        "--require-renderer-regex", "Intel", "--out", str(out)])
    assert code == 0
    cfg_env = FakeEnv.instances[0].config
    assert cfg_env["render_backend"] == "hardware" and cfg_env["hardware_egl_vendor"] == "mesa"
    assert cfg_env["require_renderer_regex"] == "Intel"
    eps = _episodes(out)
    assert len(eps) == 2
    for ep in eps:
        assert ep["hardware_egl_vendor"] == "mesa" and ep["require_renderer_regex"] == "Intel"
        assert ep["gl_renderer"] == FakeEnv.renderer and ep["render_backend"] == "hardware"
    prov = _summary(out)["provenance"]
    assert prov["hardware_egl_vendor"] == "mesa" and prov["require_renderer_regex"] == "Intel"
    assert prov["gl_renderers"] == [FakeEnv.renderer]


def test_renderer_flags_change_the_run_key(tmp_path, fake_env):
    common = ["--policy", "random", "--split", "val", "--episodes", "1", "--max-steps", "2", "--render",
              "--render-backend", "hardware"]
    _cli().main([*common, "--out", str(tmp_path / "a")])
    _cli().main([*common, "--hardware-egl-vendor", "mesa", "--out", str(tmp_path / "b")])
    ka = _episodes(tmp_path / "a")[0]["run_key"]
    kb = _episodes(tmp_path / "b")[0]["run_key"]
    assert ka != kb


def test_planner_overrides_go_to_the_loader_and_into_run_key_and_summary(tmp_path, fake_env, fake_loader):
    ck = tmp_path / "wm.pt"
    ck.write_bytes(b"not a real checkpoint: the loader is faked")
    out = tmp_path / "wm_ablation"
    code = _cli().main(["--policy", "wm", "--checkpoint", str(ck), "--split", "val", "--episodes", "1",
                        "--max-steps", "2", "--render", "--planner-disable-safety",
                        "--planner-override", "population=16", "--out", str(out)])
    assert code == 0
    assert fake_loader[0]["planner_overrides"] == {"population": 16, "disable_safety": True}
    ep = _episodes(out)[0]
    assert ep["planner_overrides"] == {"population": 16, "disable_safety": True}
    summ = _summary(out)["provenance"]
    assert summ["planner_overrides"] == {"population": 16, "disable_safety": True}
    assert summ["planner_disable_safety"] is True
    # the same run without the overrides has a different key (resume must never mix them)
    out0 = tmp_path / "wm_full"
    _cli().main(["--policy", "wm", "--checkpoint", str(ck), "--split", "val", "--episodes", "1", "--max-steps", "2",
                 "--render", "--out", str(out0)])
    assert _episodes(out0)[0]["run_key"] != ep["run_key"]
    assert _episodes(out0)[0]["planner_overrides"] == {}
    assert _summary(out0)["provenance"]["planner_disable_safety"] is False
