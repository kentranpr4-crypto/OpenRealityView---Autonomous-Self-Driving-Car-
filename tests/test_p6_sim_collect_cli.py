"""P6 collector CLI (scripts/p6_collect_metadrive.py): --render-backend, renderer provenance, renderer refusal.

Pure: ``P6MetaDriveEnv`` and ``P6EpisodeWriter`` are replaced by fakes; no metadrive, no Panda3D, no GL, no rendering.
The fake env reuses the real ``gl_backend`` functions for the renderer rules (mismatch, provenance string), so the
collector is exercised against the same logic the simulator uses. ``scene_metadata`` is the real function.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from openrealityview.datasets.export import GENERATED_MARKER  # noqa: E402
from openrealityview.sim import gl_backend  # noqa: E402
from openrealityview.sim import metadrive_env as env_mod  # noqa: E402
from openrealityview.sim import writer as writer_mod  # noqa: E402

SCRIPT = REPO / "scripts" / "p6_collect_metadrive.py"
CONFIG = REPO / "configs" / "p6_metadrive.yaml"
LLVMPIPE = "llvmpipe (LLVM 15.0.7, 256 bits)"
NVIDIA = "NVIDIA GeForce RTX 4090/PCIe/SSE2"
INTEL = "Mesa Intel(R) Graphics (ADL GT2)"
OLD_HARDCODED = "+ Mesa llvmpipe (swrast)"  # the string the collector used to write for every run
EXIT_REFUSED = 23


def _load_script():
    spec = importlib.util.spec_from_file_location("p6_collect_metadrive_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


collector = _load_script()

GL_VARS = tuple(gl_backend.SOFTWARE_FORCING_VARS) + (gl_backend.EGL_VENDOR_VAR, "LP_NUM_THREADS") + tuple(
    gl_backend.NVIDIA_OFFLOAD_VARS)


@pytest.fixture
def clean_gl(monkeypatch, tmp_path):
    """No GL variable set at the start; every change made by the code under test is undone at teardown."""
    for k in GL_VARS:
        monkeypatch.setenv(k, "__probe__")
        monkeypatch.delenv(k)
    monkeypatch.setattr(gl_backend, "MESA_EGL_VENDOR", tmp_path / "absent_50_mesa.json")
    return None


def _install_fakes(monkeypatch, *, renderer=LLVMPIPE, unverified=False, flip_after_steps=None, on_construct=None):
    """Replace the env and the writer the collector imports. Returns the shared log and the env registry."""
    log: list = []
    envs: list = []

    class FakeEnv:
        def __init__(self, config):
            self.config = dict(config)  # what the collector forwarded
            if on_construct is not None:
                on_construct(self.config)
            self.render_backend = self.config.get("render_backend", "software")
            self.cfg = types.SimpleNamespace(map=3, traffic_density=0.1, msaa_samples=0,
                                             max_steps=int(self.config.get("max_steps", 200)),
                                             hardware_egl_vendor=self.config.get("hardware_egl_vendor", "default"),
                                             require_renderer_regex=self.config.get("require_renderer_regex"))
            self.dt = 0.2
            self.rig = object()
            self.gl_settings = {}
            self._reset_done = False
            self._flipped = False
            self._t = 0
            self.closed = 0
            envs.append(self)

        @property
        def gl_renderer(self):
            return renderer if self._reset_done else None

        @property
        def renderer_mismatch(self):
            if not self._reset_done:
                return None
            if unverified:
                return None
            if self._flipped:
                return True
            return gl_backend.renderer_mismatch(self.render_backend, renderer)

        @property
        def render_method(self):
            return gl_backend.gl_method_string(self.render_backend, self.gl_renderer, self.cfg.msaa_samples)

        @property
        def nvidia_gl_libs(self):
            return []

        def reset(self, seed):
            self._reset_done = True
            self._t = 0
            log.append("reset")
            pattern = self.cfg.require_renderer_regex
            if pattern and gl_backend.renderer_matches(pattern, renderer) is not True:
                raise gl_backend.RendererGuardError(f"RENDERER REFUSED: {renderer!r} does not match {pattern!r}")
            return types.SimpleNamespace(frame_id=0)

        def expert_action(self):
            return np.zeros(2)

        def step(self, action):
            self._t += 1
            log.append("step")
            if flip_after_steps is not None and self._t >= flip_after_steps:
                self._flipped = True
            done = self._t >= self.cfg.max_steps
            info = {"terminal_reason": "max_steps" if done else "running", "route_completion": 0.0}
            return types.SimpleNamespace(frame_id=self._t), None, done, info

        def close(self):
            self.closed += 1
            log.append("close")

    class FakeWriter:
        def __init__(self, dataset_dir, bev, rig, jpeg_quality=90):
            self.dataset_dir = Path(dataset_dir)
            self.scene_dir = None

        def begin(self, meta):
            log.append("begin")
            d = self.dataset_dir / "scenes" / meta.scene_id
            d.mkdir(parents=True, exist_ok=True)
            (d / GENERATED_MARKER).write_text("generated by the fake writer\n", encoding="utf-8")
            (d / "metadata.json").write_text(json.dumps(meta.model_dump(mode="json")), encoding="utf-8")
            self.scene_dir = d
            return d

        def frame(self, *args, **kwargs):
            log.append("frame")

        def finish_scene(self, done=None):
            log.append("finish_scene")
            return self.scene_dir

        def finish(self):
            log.append("finish")
            path = self.dataset_dir / "manifest.json"
            path.write_text("{}\n", encoding="utf-8")
            return path

    monkeypatch.setattr(env_mod, "P6MetaDriveEnv", FakeEnv)
    monkeypatch.setattr(writer_mod, "P6EpisodeWriter", FakeWriter)
    return types.SimpleNamespace(log=log, envs=envs)


def _run(tmp_path, *extra, split="train", episodes="1", max_steps="2", config=None):
    out = tmp_path / "ds"
    argv = ["--config", str(config or CONFIG), "--split", split, "--episodes", episodes,
            "--max-steps", max_steps, "--out", str(out), *extra]
    return collector.main(argv), out


# ----------------------------------------------------------------------------- argparse
def test_parser_accepts_both_backends_and_defaults_to_the_config():
    p = collector.build_parser()
    args = p.parse_args(["--split", "train", "--episodes", "1", "--out", "x"])
    assert args.render_backend is None  # None: the config's env.render_backend applies
    for backend in ("software", "hardware"):
        args = p.parse_args(["--split", "train", "--episodes", "1", "--out", "x", "--render-backend", backend])
        assert args.render_backend == backend


@pytest.mark.parametrize("bad", ["llvmpipe", "cuda", "Software", ""])
def test_parser_rejects_other_backends(bad):
    with pytest.raises(SystemExit) as exc:
        collector.build_parser().parse_args(["--split", "train", "--episodes", "1", "--out", "x",
                                             "--render-backend", bad])
    assert exc.value.code == 2


def test_config_default_is_software():
    env = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["env"]
    assert env["render_backend"] == "software"


# ----------------------------------------------------------------------------- forwarding to the env config
def test_flag_is_forwarded_into_the_env_config(monkeypatch, tmp_path, clean_gl):
    fakes = _install_fakes(monkeypatch, renderer=NVIDIA)
    rc, _ = _run(tmp_path, "--render-backend", "hardware")
    assert rc == 0
    assert fakes.envs[0].config["render_backend"] == "hardware"


def test_without_the_flag_the_config_value_is_used(monkeypatch, tmp_path, clean_gl):
    fakes = _install_fakes(monkeypatch, renderer=LLVMPIPE)
    rc, _ = _run(tmp_path)
    assert rc == 0
    assert fakes.envs[0].config["render_backend"] == "software"


def test_flag_wins_over_the_config_value(monkeypatch, tmp_path, clean_gl):
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cfg["env"]["render_backend"] = "hardware"
    path = tmp_path / "cfg_hw.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    fakes = _install_fakes(monkeypatch, renderer=LLVMPIPE)
    rc, _ = _run(tmp_path, "--render-backend", "software", config=path)
    assert fakes.envs[0].config["render_backend"] == "software"
    assert rc == 0


def test_unknown_backend_in_the_config_is_a_usage_error(monkeypatch, tmp_path, clean_gl):
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cfg["env"]["render_backend"] = "gpu"
    path = tmp_path / "cfg_bad.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    fakes = _install_fakes(monkeypatch, renderer=LLVMPIPE)
    rc, out = _run(tmp_path, config=path)
    assert rc == 2 and fakes.envs == [] and not out.exists()


# ----------------------------------------------------------------------------- GL environment per backend
def test_hardware_sets_no_software_forcing_variable(monkeypatch, tmp_path, clean_gl):
    _install_fakes(monkeypatch, renderer=NVIDIA)
    rc, _ = _run(tmp_path, "--render-backend", "hardware")
    assert rc == 0
    for k in gl_backend.SOFTWARE_FORCING_VARS:
        assert k not in os.environ, k


def test_software_forces_llvmpipe_before_the_env_is_built(monkeypatch, tmp_path, clean_gl):
    seen = {}
    _install_fakes(monkeypatch, renderer=LLVMPIPE,
                   on_construct=lambda cfg: seen.update({k: os.environ.get(k) for k in gl_backend.HEADLESS_GL_ENV}))
    rc, _ = _run(tmp_path)
    assert rc == 0
    assert seen == dict(gl_backend.HEADLESS_GL_ENV)  # the forcing is already in place when the env is constructed


def test_importing_the_script_sets_no_gl_forcing(clean_gl):
    _load_script()  # a fresh module object: its import-time code must not force llvmpipe any more
    for k in gl_backend.HEADLESS_GL_ENV:
        assert k not in os.environ, k


# ----------------------------------------------------------------------------- provenance in the metadata
def test_generator_comes_from_env_render_method_and_is_written_after_the_reset(monkeypatch, tmp_path, clean_gl):
    fakes = _install_fakes(monkeypatch, renderer="llvmpipe (FAKE-TEST-RENDERER 1.0)")
    rc, out = _run(tmp_path)
    assert rc == 0
    assert fakes.log[:2] == ["reset", "begin"]  # the renderer is known before the scene is labelled
    meta = json.loads((out / "scenes" / "p6_train_00000" / "metadata.json").read_text(encoding="utf-8"))
    gen = meta["generator"]
    assert "GL renderer='llvmpipe (FAKE-TEST-RENDERER 1.0)'" in gen
    assert "render_backend=software" in gen
    assert OLD_HARDCODED not in gen


def test_generator_names_the_hardware_backend(monkeypatch, tmp_path, clean_gl):
    _install_fakes(monkeypatch, renderer=NVIDIA)
    rc, out = _run(tmp_path, "--render-backend", "hardware")
    assert rc == 0
    meta = json.loads((out / "scenes" / "p6_train_00000" / "metadata.json").read_text(encoding="utf-8"))
    assert "render_backend=hardware" in meta["generator"] and NVIDIA in meta["generator"]


def test_scene_metadata_refuses_a_renderer_that_was_never_queried():
    before_reset = gl_backend.gl_method_string("software", None, 0)
    with pytest.raises(ValueError, match="after the first reset"):
        writer_mod.scene_metadata("s", "train", 0, 3, 0.2, before_reset)
    with pytest.raises(ValueError):
        writer_mod.scene_metadata("s", "train", 0, 3, 0.2, "")
    ok = writer_mod.scene_metadata("s", "train", 0, 3, 0.2, gl_backend.gl_method_string("software", LLVMPIPE, 0))
    assert LLVMPIPE in ok.generator


# ----------------------------------------------------------------------------- renderer refusal
@pytest.mark.parametrize("backend, renderer, expect", [
    ("software", LLVMPIPE, 0),
    ("hardware", NVIDIA, 0),
    ("software", NVIDIA, EXIT_REFUSED),
    ("hardware", LLVMPIPE, EXIT_REFUSED),
])
def test_renderer_must_match_the_requested_backend(monkeypatch, tmp_path, clean_gl, backend, renderer, expect):
    fakes = _install_fakes(monkeypatch, renderer=renderer)
    rc, out = _run(tmp_path, "--render-backend", backend)
    assert rc == expect
    if expect == 0:
        assert (out / "scenes" / "p6_train_00000").is_dir()
        assert fakes.envs[0].closed == 1
    else:
        assert not (out / "scenes").exists() or not any((out / "scenes").iterdir())
        assert "begin" not in fakes.log and "finish" not in fakes.log


def test_mismatch_writes_nothing_and_leaves_no_summary(monkeypatch, tmp_path, clean_gl):
    fakes = _install_fakes(monkeypatch, renderer=NVIDIA)
    rc, out = _run(tmp_path, "--render-backend", "software", "--episodes", "2")
    assert rc == EXIT_REFUSED
    assert fakes.log == ["reset", "close"]  # refused on the first reset: no scene begun, no frame written
    assert not (out / "manifest.json").exists()
    assert not (tmp_path / "ds_summary_train.json").exists()
    assert fakes.envs[0].closed == 1


@pytest.mark.parametrize("renderer", [LLVMPIPE, NVIDIA])
def test_unverifiable_renderer_is_refused_fail_closed(monkeypatch, tmp_path, clean_gl, renderer):
    fakes = _install_fakes(monkeypatch, renderer=renderer, unverified=True)
    rc, out = _run(tmp_path)
    assert rc == EXIT_REFUSED
    assert "begin" not in fakes.log and not (tmp_path / "ds_summary_train.json").exists()


def test_renderer_that_flips_mid_episode_drops_the_scene_this_run_began(monkeypatch, tmp_path, clean_gl):
    fakes = _install_fakes(monkeypatch, renderer=LLVMPIPE, flip_after_steps=1)
    rc, out = _run(tmp_path, max_steps="3")
    assert rc == EXIT_REFUSED
    assert fakes.log[:2] == ["reset", "begin"] and "finish_scene" not in fakes.log
    assert not (out / "scenes" / "p6_train_00000").exists()  # the partial scene of this run is removed
    assert not (out / "manifest.json").exists() and not (tmp_path / "ds_summary_train.json").exists()


def test_discard_never_removes_a_directory_that_is_not_a_generated_scene(tmp_path):
    out = tmp_path / "ds"
    foreign = out / "scenes" / "hand_made"
    foreign.mkdir(parents=True)
    (foreign / "keep.txt").write_text("user data", encoding="utf-8")
    collector._discard_scene(out, foreign)
    assert (foreign / "keep.txt").read_text(encoding="utf-8") == "user data"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / GENERATED_MARKER).write_text("x", encoding="utf-8")
    collector._discard_scene(out, elsewhere)  # not under out/scenes: untouched
    assert elsewhere.is_dir()


# ----------------------------------------------------------------------------- summary JSON
def test_summary_records_render_backend_and_gl_renderer(monkeypatch, tmp_path, clean_gl):
    _install_fakes(monkeypatch, renderer=NVIDIA)
    rc, _ = _run(tmp_path, "--render-backend", "hardware", "--episodes", "2")
    assert rc == 0
    summary = json.loads((tmp_path / "ds_summary_train.json").read_text(encoding="utf-8"))
    assert summary["schema"] == collector.SUMMARY_SCHEMA
    assert summary["render_backend"] == "hardware"
    assert summary["gl_renderer"] == NVIDIA
    assert summary["renderer_mismatch"] is False
    assert "render_backend=hardware" in summary["render_method"]
    assert [row["scene_id"] for row in summary["scenes"]] == ["p6_train_00000", "p6_train_00001"]
    assert all(row["steps"] == 2 for row in summary["scenes"])


def test_summary_default_backend_is_the_config_software(monkeypatch, tmp_path, clean_gl):
    _install_fakes(monkeypatch, renderer=LLVMPIPE)
    rc, _ = _run(tmp_path)
    assert rc == 0
    summary = json.loads((tmp_path / "ds_summary_train.json").read_text(encoding="utf-8"))
    assert summary["render_backend"] == "software" and summary["gl_renderer"] == LLVMPIPE


# ----------------------------------------------------------------------------- hardware options, regex guard
def test_hardware_options_are_forwarded_into_the_env_config(monkeypatch, tmp_path, clean_gl):
    fakes = _install_fakes(monkeypatch, renderer=INTEL)
    rc, _ = _run(tmp_path, "--render-backend", "hardware", "--hardware-egl-vendor", "mesa",
                 "--require-renderer-regex", "Intel")
    assert rc == 0
    assert fakes.envs[0].config["hardware_egl_vendor"] == "mesa"
    assert fakes.envs[0].config["require_renderer_regex"] == "Intel"


def test_hardware_option_values_are_checked_by_the_parser():
    p = collector.build_parser()
    with pytest.raises(SystemExit) as exc:
        p.parse_args(["--split", "train", "--episodes", "1", "--out", "x", "--hardware-egl-vendor", "nvidia"])
    assert exc.value.code == 2


def test_regex_mismatch_is_refused_with_exit_23_and_writes_no_scene(monkeypatch, tmp_path, clean_gl):
    fakes = _install_fakes(monkeypatch, renderer=LLVMPIPE)
    rc, out = _run(tmp_path, "--render-backend", "hardware", "--require-renderer-regex", "Intel")
    assert rc == EXIT_REFUSED
    assert fakes.log == ["reset", "close"] and "begin" not in fakes.log
    assert not (out / "scenes").exists() or not any((out / "scenes").iterdir())


def test_invalid_regex_in_the_flag_is_a_usage_error(monkeypatch, tmp_path, clean_gl):
    fakes = _install_fakes(monkeypatch, renderer=INTEL)
    rc, out = _run(tmp_path, "--render-backend", "hardware", "--require-renderer-regex", "Intel(")
    assert rc == 2 and fakes.envs == [] and not out.exists()


# ----------------------------------------------------------------------------- real writer: resume, manifest, versions
def _real_writer_env(monkeypatch, renderer=INTEL, max_steps=2, gl_renderer_for_metadata=None):
    """Fake env that feeds the REAL writer (frames, targets, episode_done.json). Records every reset and close."""
    import numpy as np

    from openrealityview.datasets.p6_schema import nav_vector
    from openrealityview.datasets.schema import EgoState, Pose
    from openrealityview.sim.rig_config import load_p6_rig
    from openrealityview.sim.types import P6Observation, P6Supervision

    rig = load_p6_rig()
    envs = []
    rng = np.random.default_rng(0)

    class RealWriterEnv:
        def __init__(self, config):
            self.config = dict(config)
            self.render_backend = self.config.get("render_backend", "software")
            self.cfg = types.SimpleNamespace(map=3, traffic_density=0.1, msaa_samples=0,
                                             max_steps=int(self.config.get("max_steps", max_steps)),
                                             hardware_egl_vendor=self.config.get("hardware_egl_vendor", "default"),
                                             require_renderer_regex=self.config.get("require_renderer_regex"))
            self.dt = 0.2
            self.rig = rig
            self.gl_settings = {}
            self.resets = []
            self.closed = 0
            self._t = 0
            self._reset_done = False
            envs.append(self)

        @property
        def gl_renderer(self):
            return renderer if self._reset_done else None

        @property
        def renderer_mismatch(self):
            return None if not self._reset_done else gl_backend.renderer_mismatch(self.render_backend, renderer)

        @property
        def render_method(self):
            return gl_backend.gl_method_string(self.render_backend, self.gl_renderer, 0)

        @property
        def nvidia_gl_libs(self):
            return []

        def _obs(self, t):
            images = {n: rng.integers(0, 256, size=(c.height, c.width, 3), dtype=np.uint8)
                      for n, c in rig.cameras.items()}
            ego = EgoState(T_world_ego=Pose.from_matrix(np.eye(4), name="T_world_ego"),
                           velocity_ego_mps=[1.0, 0.0, 0.0], yaw_rate_rps=0.0)
            nav = nav_vector({"waypoints_ego_m": [[5.0 * k, 0.0] for k in range(1, 6)], "ego_speed_mps": 1.0})
            return P6Observation(frame_id=t, sim_time_s=t * 0.2, images=images, ego=ego, nav=nav)

        def reset(self, seed):
            self.resets.append(int(seed))
            pattern = self.cfg.require_renderer_regex
            self._reset_done = True
            self._t = 0
            if pattern and gl_backend.renderer_matches(pattern, renderer) is not True:
                raise gl_backend.RendererGuardError(f"RENDERER REFUSED: {renderer!r} does not match {pattern!r}")
            return self._obs(0)

        def expert_action(self):
            return np.zeros(2)

        def step(self, action):
            self._t += 1
            done = self._t >= self.cfg.max_steps
            occ = np.zeros((2, 240, 160), dtype=np.uint8)
            sup = P6Supervision(frame_id=self._t - 1, executed_action=np.zeros(2), expert_action=np.zeros(2),
                                crash_vehicle=False, crash_object=False, out_of_road=False, arrive_dest=False,
                                route_completion=0.01 * self._t, progress_m=0.1, occupancy=occ)
            info = {"terminal_reason": "max_steps" if done else "running", "route_completion": 0.01 * self._t,
                    "t_md_step_s": 0.0, "t_observe_s": 0.0}
            return self._obs(self._t), sup, done, info

        def close(self):
            self.closed += 1

    monkeypatch.setattr(env_mod, "P6MetaDriveEnv", RealWriterEnv)
    return types.SimpleNamespace(envs=envs)



def test_fresh_run_writes_episode_done_and_manifest_with_p6_0_2(monkeypatch, tmp_path, clean_gl):
    _real_writer_env(monkeypatch, renderer=INTEL)
    rc, out = _run(tmp_path, "--render-backend", "hardware", "--episodes", "2")
    assert rc == 0
    for sid in ("p6_train_00000", "p6_train_00001"):
        done = json.loads((out / "scenes" / sid / "episode_done.json").read_text(encoding="utf-8"))
        assert done["schema"] == writer_mod.P6_EPISODE_DONE_SCHEMA and done["n_frames"] == 2
        assert done["gl_renderer"] == INTEL and done["terminal_reason"] == "max_steps"
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset_version"] == "p6-0.2"
    assert any(k.endswith("episode_done.json") for k in manifest["files"])
    summary = json.loads((tmp_path / "ds_summary_train.json").read_text(encoding="utf-8"))
    assert summary["schema"] == collector.SUMMARY_SCHEMA and summary["manifest_written"] is True
    assert summary["effective_env"]["hardware_egl_vendor"] == "default"  # the default, since not passed
    assert summary["noise"]["sigma"] == 0.05 and summary["noise"]["burst_prob"] == 0.5
    row = summary["scenes"][0]
    for key in ("first_step_ms", "md_step_ms_per_step", "observe_ms_per_step", "write_ms_per_step", "peak_rss_mb",
                "load1", "reset_s", "steady_step_ms_median"):
        assert key in row, key


def test_resume_skips_complete_scenes_and_keeps_their_records(monkeypatch, tmp_path, clean_gl):
    envs = _real_writer_env(monkeypatch, renderer=INTEL).envs
    rc, out = _run(tmp_path, "--render-backend", "hardware", "--episodes", "2")
    assert rc == 0 and envs[0].resets == [0, 1]
    rc2, _ = _run(tmp_path, "--render-backend", "hardware", "--episodes", "2", "--resume")
    assert rc2 == 0
    assert len(envs) == 1  # nothing to run: no second engine is built
    summary = json.loads((tmp_path / "ds_summary_train.json").read_text(encoding="utf-8"))
    assert summary["scenes_resumed"] == 2 and summary["scenes_run"] == 0
    assert all(row["resumed"] for row in summary["scenes"]) and summary["gl_renderer"] == INTEL


def test_resume_reruns_a_scene_without_its_completion_record(monkeypatch, tmp_path, clean_gl):
    envs = _real_writer_env(monkeypatch, renderer=INTEL).envs
    rc, out = _run(tmp_path, "--render-backend", "hardware", "--episodes", "2")
    assert rc == 0
    (out / "scenes" / "p6_train_00001" / "episode_done.json").unlink()  # the run was killed before the scene closed
    rc2, _ = _run(tmp_path, "--render-backend", "hardware", "--episodes", "2", "--resume")
    assert rc2 == 0
    assert envs[1].resets == [1]  # only the incomplete seed is run again
    assert (out / "scenes" / "p6_train_00001" / "episode_done.json").is_file()


def test_resume_rewrites_a_partial_generated_scene(monkeypatch, tmp_path, clean_gl):
    envs = _real_writer_env(monkeypatch, renderer=INTEL).envs
    out = tmp_path / "ds"
    partial = out / "scenes" / "p6_train_00000"
    (partial / "frames" / "000000").mkdir(parents=True)
    (partial / GENERATED_MARKER).write_text("generated by openrealityview DatasetWriter\n", encoding="utf-8")
    (partial / "metadata.json").write_text("{}", encoding="utf-8")
    rc, _ = _run(tmp_path, "--render-backend", "hardware", "--episodes", "1", "--resume")
    assert rc == 0 and envs[0].resets == [0]
    assert (out / "scenes" / "p6_train_00000" / "episode_done.json").is_file()


def test_resume_never_touches_a_scene_directory_without_the_generated_marker(monkeypatch, tmp_path, clean_gl):
    envs = _real_writer_env(monkeypatch, renderer=INTEL).envs
    foreign = tmp_path / "ds" / "scenes" / "p6_train_00000"
    foreign.mkdir(parents=True)
    (foreign / "mine.txt").write_text("keep", encoding="utf-8")
    rc, _ = _run(tmp_path, "--render-backend", "hardware", "--episodes", "1", "--resume")
    assert rc == 2 and envs == []
    assert (foreign / "mine.txt").read_text(encoding="utf-8") == "keep"


def test_parallel_runs_skip_the_manifest_and_manifest_only_writes_it_once(monkeypatch, tmp_path, clean_gl):
    _real_writer_env(monkeypatch, renderer=INTEL)
    rc, out = _run(tmp_path, "--render-backend", "hardware", "--episodes", "1", "--skip-manifest")
    assert rc == 0 and not (out / "manifest.json").exists()
    rc2, _ = _run(tmp_path, "--render-backend", "hardware", "--seed-start", "1", "--episodes", "1", "--skip-manifest")
    assert rc2 == 0 and not (out / "manifest.json").exists()
    rc3 = collector.main(["--out", str(out), "--manifest-only"])
    assert rc3 == 0
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["file_count"] > 10 and manifest["dataset_version"] == "p6-0.2"
    assert collector.main(["--out", str(tmp_path / "nothing_here"), "--manifest-only"]) == 2


def test_a_directory_holding_another_renderer_is_refused(monkeypatch, tmp_path, clean_gl):
    _real_writer_env(monkeypatch, renderer=NVIDIA)
    rc, out = _run(tmp_path, "--render-backend", "hardware", "--episodes", "1")
    assert rc == 0  # the NVIDIA run is a valid run by itself (the Mesa pin is the local rule, not this collector's)
    _real_writer_env(monkeypatch, renderer=INTEL)
    rc2, _ = _run(tmp_path, "--render-backend", "hardware", "--episodes", "2", "--resume")
    assert rc2 == EXIT_REFUSED  # the dataset directory already holds an NVIDIA scene: never mix renderers
    assert not (out / "scenes" / "p6_train_00001").exists()


def test_a_resumed_run_with_a_different_renderer_than_the_existing_scenes_is_refused(monkeypatch, tmp_path, clean_gl):
    _real_writer_env(monkeypatch, renderer=INTEL)
    rc, out = _run(tmp_path, "--render-backend", "hardware", "--episodes", "1")
    assert rc == 0
    _real_writer_env(monkeypatch, renderer=LLVMPIPE)
    rc2, _ = _run(tmp_path, "--render-backend", "software", "--episodes", "2", "--resume", "--seed-start", "1")
    assert rc2 == EXIT_REFUSED  # seed 1 would be written by llvmpipe into a directory of Intel scenes
    assert not (out / "scenes" / "p6_train_00001").exists()


def test_renderer_guard_refusal_during_a_real_writer_run_writes_nothing(monkeypatch, tmp_path, clean_gl):
    _real_writer_env(monkeypatch, renderer=LLVMPIPE)
    rc, out = _run(tmp_path, "--render-backend", "hardware", "--require-renderer-regex", "Intel", "--episodes", "2")
    assert rc == EXIT_REFUSED
    assert not (out / "scenes").exists() or not any((out / "scenes").iterdir())
    assert not (out / "manifest.json").exists()
