"""P6 render backend: config validation, GL environment per backend, renderer guard (pure: no MetaDrive, no rendering).

Nothing here imports ``metadrive`` or starts a Panda3D engine. ``panda3d.core`` is replaced by a recorder in
``sys.modules`` so that ``configure_headless_gl`` can run without touching the real Panda3D configuration.
"""

from __future__ import annotations

import logging
import sys
import types
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from openrealityview.sim import gl_backend  # noqa: E402
from openrealityview.sim.metadrive_env import P6EnvConfig, P6MetaDriveEnv  # noqa: E402


class _PrcRecorder:
    def __init__(self) -> None:
        self.calls = []

    def __call__(self, prefix, data) -> None:
        self.calls.append(data)


@pytest.fixture
def prc(monkeypatch) -> _PrcRecorder:
    rec = _PrcRecorder()
    fake = types.ModuleType("panda3d.core")
    fake.loadPrcFileData = rec
    monkeypatch.setitem(sys.modules, "panda3d.core", fake)
    return rec


#: Every GL variable the backend code can set or read (software forcing, the EGL vendor pin, NVIDIA offload, threads).
ALL_GL_VARS = tuple(gl_backend.SOFTWARE_FORCING_VARS) + (gl_backend.EGL_VENDOR_VAR, "LP_NUM_THREADS") + tuple(
    gl_backend.NVIDIA_OFFLOAD_VARS)


@pytest.fixture
def clean_gl(monkeypatch, tmp_path):
    """Every GL variable absent at the start and restored at the end (set-then-delete records the original state)."""
    for k in ALL_GL_VARS:
        monkeypatch.setenv(k, "__probe__")
        monkeypatch.delenv(k)
    vendor = tmp_path / "50_mesa.json"
    monkeypatch.setattr(gl_backend, "MESA_EGL_VENDOR", vendor)  # missing by default
    return vendor


# ----------------------------------------------------------------------------- config validation
def test_config_default_backend_is_software():
    assert P6EnvConfig().render_backend == "software"
    assert P6EnvConfig.from_mapping(None).render_backend == "software"
    assert P6EnvConfig.from_mapping({"max_steps": 3}).render_backend == "software"


@pytest.mark.parametrize("backend", ["software", "hardware"])
def test_config_accepts_both_backends(backend):
    assert P6EnvConfig.from_mapping({"render_backend": backend}).render_backend == backend


@pytest.mark.parametrize("bad", ["cuda", "", "Software", "HARDWARE", "llvmpipe", "gpu", None, 1])
def test_config_rejects_unknown_backend(bad):
    with pytest.raises(ValueError, match="render_backend"):
        P6EnvConfig.from_mapping({"render_backend": bad})
    with pytest.raises(ValueError):
        P6EnvConfig(render_backend=bad)


def test_config_unknown_keys_still_rejected():
    with pytest.raises(ValueError, match="unknown P6 env config keys"):
        P6EnvConfig.from_mapping({"render_backnd": "software"})


def test_config_hardware_options_default_to_default_vendor_and_no_regex():
    cfg = P6EnvConfig()
    assert cfg.hardware_egl_vendor == "default" and cfg.require_renderer_regex is None
    cfg2 = P6EnvConfig.from_mapping({"render_backend": "hardware", "hardware_egl_vendor": "mesa",
                                     "require_renderer_regex": "Intel"})
    assert cfg2.hardware_egl_vendor == "mesa" and cfg2.require_renderer_regex == "Intel"


@pytest.mark.parametrize("bad", ["nvidia", "MESA", "", None, 2])
def test_config_rejects_unknown_hardware_egl_vendor(bad):
    with pytest.raises(ValueError, match="hardware_egl_vendor"):
        P6EnvConfig.from_mapping({"hardware_egl_vendor": bad})


@pytest.mark.parametrize("bad", ["Intel(", "[", "*x"])
def test_config_rejects_an_invalid_renderer_regex(bad):
    with pytest.raises(ValueError, match="require_renderer_regex"):
        P6EnvConfig.from_mapping({"require_renderer_regex": bad})


def test_metadrive_yaml_env_defaults_to_software():
    data = yaml.safe_load((REPO / "configs" / "p6_metadrive.yaml").read_text(encoding="utf-8"))
    env = data["env"]
    assert env["render_backend"] == "software"
    assert P6EnvConfig.from_mapping(env).render_backend == "software"


# ----------------------------------------------------------------------------- configure_headless_gl: software
def test_software_sets_forcing_variables_and_loads_headless_display(prc, clean_gl, monkeypatch):
    import os

    got = gl_backend.configure_headless_gl("software")
    for k, v in gl_backend.HEADLESS_GL_ENV.items():
        assert os.environ[k] == v, k
        assert got[k] == v
    assert "load-display p3headlessgl" in prc.calls
    assert "audio-library-name null" in prc.calls


def test_software_is_the_default_argument(prc, clean_gl):
    import os

    got = gl_backend.configure_headless_gl()
    assert os.environ["GALLIUM_DRIVER"] == "llvmpipe" and got["GALLIUM_DRIVER"] == "llvmpipe"


def test_software_keeps_an_explicit_user_setting(prc, clean_gl, monkeypatch):
    import os

    monkeypatch.setenv("GALLIUM_DRIVER", "iris")  # user override must win (setdefault semantics)
    got = gl_backend.configure_headless_gl("software")
    assert os.environ["GALLIUM_DRIVER"] == "iris" and got["GALLIUM_DRIVER"] == "iris"


def test_software_sets_egl_vendor_only_when_the_file_exists(prc, clean_gl):
    import os

    assert "__EGL_VENDOR_LIBRARY_FILENAMES" not in gl_backend.configure_headless_gl("software")
    clean_gl.write_text("{}")  # the vendor file now exists
    got = gl_backend.configure_headless_gl("software")
    assert os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] == str(clean_gl)
    assert got["__EGL_VENDOR_LIBRARY_FILENAMES"] == str(clean_gl)


# ----------------------------------------------------------------------------- configure_headless_gl: hardware
def test_hardware_sets_no_software_forcing_variable(prc, clean_gl):
    import os

    got = gl_backend.configure_headless_gl("hardware")
    for k in gl_backend.SOFTWARE_FORCING_VARS:
        assert k not in os.environ, k
    assert got == {}  # nothing present, nothing reported as forced
    assert "load-display p3headlessgl" in prc.calls  # the headless display is still loaded
    assert "audio-library-name null" in prc.calls


def test_hardware_does_not_set_the_mesa_vendor_even_if_the_file_exists(prc, clean_gl):
    import os

    clean_gl.write_text("{}")
    gl_backend.configure_headless_gl("hardware")
    assert "__EGL_VENDOR_LIBRARY_FILENAMES" not in os.environ


def test_hardware_reports_and_warns_about_preset_software_variables(prc, clean_gl, monkeypatch, caplog):
    monkeypatch.setenv("LIBGL_ALWAYS_SOFTWARE", "1")
    monkeypatch.setenv("LP_NUM_THREADS", "4")
    with caplog.at_level(logging.INFO, logger="openrealityview.sim.gl_backend"):
        got = gl_backend.configure_headless_gl("hardware")
    assert got == {"LIBGL_ALWAYS_SOFTWARE": "1", "LP_NUM_THREADS": "4"}
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("LIBGL_ALWAYS_SOFTWARE" in w and "hardware" in w for w in warnings), warnings
    # the environment is not modified by the hardware branch
    import os

    assert os.environ["LIBGL_ALWAYS_SOFTWARE"] == "1"


def test_hardware_logs_the_gl_variables_it_found(prc, clean_gl, caplog):
    with caplog.at_level(logging.INFO, logger="openrealityview.sim.gl_backend"):
        gl_backend.configure_headless_gl("hardware")
    infos = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert any("configure_headless_gl(backend=hardware" in m for m in infos), infos


def test_unknown_backend_raises_before_touching_the_environment(prc, clean_gl):
    import os

    with pytest.raises(ValueError):
        gl_backend.configure_headless_gl("cuda")
    assert all(k not in os.environ for k in gl_backend.SOFTWARE_FORCING_VARS)
    assert prc.calls == []


def test_metadrive_rig_reexports_the_same_functions():
    """Existing callers import these names from ``metadrive_rig`` (and release/p6/egl_selftest.py)."""
    pytest.importorskip("metadrive")
    from openrealityview.sim import metadrive_rig

    assert metadrive_rig.configure_headless_gl is gl_backend.configure_headless_gl
    assert metadrive_rig.HEADLESS_GL_ENV is gl_backend.HEADLESS_GL_ENV


# ----------------------------------------------------------------------------- renderer classification and guard
@pytest.mark.parametrize("renderer,expected", [
    ("llvmpipe (LLVM 15.0.7, 256 bits)", True),
    ("llvmpipe", True),
    ("softpipe", True),
    ("NVIDIA GeForce RTX 3090/PCIe/SSE2", False),
    ("Mesa Intel(R) Graphics (RPL-P)", False),
    ("", False),
    (None, None),
])
def test_is_software_renderer(renderer, expected):
    assert gl_backend.is_software_renderer(renderer) is expected


@pytest.mark.parametrize("backend,renderer,expected", [
    ("software", "llvmpipe (LLVM 15.0.7, 256 bits)", False),  # consistent
    ("software", "NVIDIA GeForce RTX 3090/PCIe/SSE2", True),  # forced software but got the GPU
    ("software", "Mesa Intel(R) Graphics (RPL-P)", True),
    ("software", "", True),  # cannot be verified
    ("software", None, None),  # not queried
    ("hardware", "Mesa Intel(R) Graphics (RPL-P)", False),  # consistent
    ("hardware", "NVIDIA GeForce RTX 3090/PCIe/SSE2", False),
    ("hardware", "llvmpipe (LLVM 15.0.7, 256 bits)", True),  # hardware requested but llvmpipe used
    ("hardware", "", True),
    ("hardware", None, None),
])
def test_renderer_mismatch_table(backend, renderer, expected):
    assert gl_backend.renderer_mismatch(backend, renderer) is expected


def test_renderer_mismatch_rejects_unknown_backend():
    with pytest.raises(ValueError):
        gl_backend.renderer_mismatch("gpu", "llvmpipe")


def test_gl_method_string_names_backend_and_renderer():
    s = gl_backend.gl_method_string("software", "llvmpipe (LLVM 15.0.7, 256 bits)", 0)
    assert "render_backend=software" in s and "llvmpipe (LLVM 15.0.7, 256 bits)" in s and "MSAA 0" in s
    s2 = gl_backend.gl_method_string("hardware", None, 0)
    assert "render_backend=hardware" in s2 and "NOT_QUERIED" in s2
    with pytest.raises(ValueError):
        gl_backend.gl_method_string("cuda", None, 0)


# ----------------------------------------------------------------------------- env-level (no engine started)
def test_env_without_rendering_reports_no_renderer_and_no_mismatch():
    env = P6MetaDriveEnv({"render": False, "render_backend": "hardware"})
    assert env.render_backend == "hardware"
    assert env.gl_renderer is None
    assert env.renderer_mismatch is None
    assert env.render_method == "no rendering (render=false)"
    assert env.gl_settings == {}


def test_env_rejects_unknown_backend_before_anything_else():
    with pytest.raises(ValueError, match="render_backend"):
        P6MetaDriveEnv({"render": False, "render_backend": "cuda"})


def test_env_render_method_before_engine_start_says_not_queried(monkeypatch):
    env = P6MetaDriveEnv({"render": False, "render_backend": "software"})
    env.cfg.render = True  # only the provenance string is checked; no engine is created
    assert env.renderer_mismatch is None  # not queried yet
    assert "NOT_QUERIED" in env.render_method and "render_backend=software" in env.render_method


def test_env_guard_flags_hardware_request_that_got_llvmpipe(caplog):
    env = P6MetaDriveEnv({"render": False, "render_backend": "hardware"})
    env.cfg.render = True  # guard logic only; no engine is created
    with pytest.warns(RuntimeWarning, match="RENDERER MISMATCH"):
        env._note_gl_renderer("llvmpipe (LLVM 15.0.7, 256 bits)")
    assert env.gl_renderer == "llvmpipe (LLVM 15.0.7, 256 bits)"
    assert env.renderer_mismatch is True
    assert "render_backend=hardware" in env.render_method
    assert "llvmpipe" in env.render_method


def test_env_guard_passes_for_consistent_software_renderer():
    env = P6MetaDriveEnv({"render": False, "render_backend": "software"})
    env.cfg.render = True
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no RuntimeWarning allowed on a consistent renderer
        env._note_gl_renderer("llvmpipe (LLVM 15.0.7, 256 bits)")
    assert env.renderer_mismatch is False


def test_env_guard_treats_an_unqueryable_renderer_as_a_mismatch():
    env = P6MetaDriveEnv({"render": False, "render_backend": "software"})
    env.cfg.render = True
    with pytest.warns(RuntimeWarning, match="could not be queried"):
        env._note_gl_renderer(None)
    assert env.gl_renderer is None
    assert env.renderer_mismatch is True


# ----------------------------------------------------------------------------- Mesa EGL vendor pin (hardware_egl_vendor)
def test_check_hardware_egl_vendor_and_regex_helpers():
    assert gl_backend.check_hardware_egl_vendor("mesa") == "mesa"
    assert gl_backend.check_hardware_egl_vendor("default") == "default"
    with pytest.raises(ValueError):
        gl_backend.check_hardware_egl_vendor("nvidia")
    assert gl_backend.check_renderer_regex(None) is None and gl_backend.check_renderer_regex("") is None
    assert gl_backend.check_renderer_regex("Intel") == "Intel"
    with pytest.raises(ValueError):
        gl_backend.check_renderer_regex("(")
    with pytest.raises(ValueError):
        gl_backend.check_renderer_regex(3)


def test_mesa_pin_sets_the_vendor_and_no_software_forcing(prc, clean_gl):
    import os

    clean_gl.write_text("{}")  # the Mesa vendor file exists
    got = gl_backend.configure_headless_gl("hardware", "mesa")
    assert os.environ[gl_backend.EGL_VENDOR_VAR] == str(clean_gl)
    assert got[gl_backend.EGL_VENDOR_VAR] == str(clean_gl)
    for k in gl_backend.SOFTWARE_FORCING_VARS:  # EGL_PLATFORM=surfaceless is NOT set on the hardware path (see module)
        assert k not in os.environ, k
    assert "load-display p3headlessgl" in prc.calls


def test_mesa_pin_refuses_when_the_vendor_file_is_missing(prc, clean_gl):
    import os

    with pytest.raises(RuntimeError, match="cannot pin the Mesa EGL vendor"):
        gl_backend.configure_headless_gl("hardware", "mesa")  # clean_gl: the file is absent
    assert gl_backend.EGL_VENDOR_VAR not in os.environ and prc.calls == []


def test_mesa_pin_refuses_a_different_vendor_already_selected(prc, clean_gl, monkeypatch):
    import os

    clean_gl.write_text("{}")
    monkeypatch.setenv(gl_backend.EGL_VENDOR_VAR, "/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    with pytest.raises(RuntimeError, match="already set"):
        gl_backend.configure_headless_gl("hardware", "mesa")
    assert os.environ[gl_backend.EGL_VENDOR_VAR].endswith("10_nvidia.json")  # not overwritten
    assert prc.calls == []


@pytest.mark.parametrize("var,value", [("__NV_PRIME_RENDER_OFFLOAD", "1"), ("__VK_LAYER_NV_optimus", "NVIDIA_only"),
                                       ("__GLX_VENDOR_LIBRARY_NAME", "nvidia")])
def test_mesa_pin_refuses_nvidia_offload_variables(prc, clean_gl, monkeypatch, var, value):
    import os

    clean_gl.write_text("{}")
    monkeypatch.setenv(var, value)
    with pytest.raises(RuntimeError, match="NVIDIA offload"):
        gl_backend.configure_headless_gl("hardware", "mesa")
    assert gl_backend.EGL_VENDOR_VAR not in os.environ and prc.calls == []


def test_mesa_pin_allows_a_non_nvidia_glx_vendor_value(prc, clean_gl, monkeypatch):
    clean_gl.write_text("{}")
    monkeypatch.setenv("__GLX_VENDOR_LIBRARY_NAME", "mesa")
    gl_backend.configure_headless_gl("hardware", "mesa")  # not refused
    assert "load-display p3headlessgl" in prc.calls


def test_default_vendor_leaves_egl_alone_even_with_offload_variables(prc, clean_gl, monkeypatch):
    import os

    clean_gl.write_text("{}")
    monkeypatch.setenv("__NV_PRIME_RENDER_OFFLOAD", "1")  # the rented-GPU path does not use the Mesa pin
    gl_backend.configure_headless_gl("hardware", "default")
    assert gl_backend.EGL_VENDOR_VAR not in os.environ


def test_unknown_hardware_vendor_raises_before_the_environment_is_touched(prc, clean_gl):
    import os

    clean_gl.write_text("{}")
    with pytest.raises(ValueError, match="hardware_egl_vendor"):
        gl_backend.configure_headless_gl("hardware", "nvidia")
    assert gl_backend.EGL_VENDOR_VAR not in os.environ and prc.calls == []


@pytest.mark.parametrize("renderer,pattern,expected", [
    ("Mesa Intel(R) Graphics (ADL GT2)", "Intel", True),
    ("llvmpipe (LLVM 15.0.7, 256 bits)", "Intel", False),
    ("NVIDIA GeForce RTX 3050 Laptop GPU/PCIe/SSE2", "Intel", False),
    ("", "Intel", False),
    (None, "Intel", False),
    ("Mesa Intel(R) Graphics (ADL GT2)", None, None),  # no pattern: not required
])
def test_renderer_matches_table(renderer, pattern, expected):
    assert gl_backend.renderer_matches(pattern, renderer) is expected


@pytest.mark.parametrize("renderer,expected", [
    ("NVIDIA GeForce RTX 3050 Laptop GPU/PCIe/SSE2", True),
    ("nvidia", True),
    ("Mesa Intel(R) Graphics (ADL GT2)", False),
    (None, False),
])
def test_names_nvidia(renderer, expected):
    assert gl_backend.names_nvidia(renderer) is expected


def test_nvidia_gl_libs_mapped_reads_a_maps_file(tmp_path):
    maps = tmp_path / "maps"
    maps.write_text(
        "7f00 r-xp 00000000 08:01 1 /usr/lib/x86_64-linux-gnu/libEGL_mesa.so.0.0.0\n"
        "7f10 r-xp 00000000 08:01 2 /usr/lib/x86_64-linux-gnu/dri/iris_dri.so\n"
        "7f20 r-xp 00000000 08:01 3 /usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0\n"
        "7f30 r-xp 00000000 08:01 4 /usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0\n"
        "7f40 r-xp 00000000 08:01 5 /usr/lib/x86_64-linux-gnu/libcuda.so.1\n", encoding="utf-8")
    assert gl_backend.nvidia_gl_libs_mapped(maps) == ["libEGL_nvidia.so.0", "libGLX_nvidia.so.0"]
    mesa = tmp_path / "maps_mesa"
    mesa.write_text("7f00 r-xp 00000000 08:01 1 /usr/lib/x86_64-linux-gnu/libEGL_mesa.so.0.0.0\n", encoding="utf-8")
    assert gl_backend.nvidia_gl_libs_mapped(mesa) == []
    assert gl_backend.nvidia_gl_libs_mapped(tmp_path / "absent") == []


def test_real_process_has_no_nvidia_gl_library_when_nothing_loads_one():
    """Smoke check of the /proc reader on this process (no GL is started by pytest)."""
    assert isinstance(gl_backend.nvidia_gl_libs_mapped(), list)


# ----------------------------------------------------------------------------- post-reset guard (env level, no engine)
def _hw_env(**extra):
    env = P6MetaDriveEnv({"render": False, "render_backend": "hardware", **extra})
    env.cfg.render = True  # guard logic only: no engine is created
    return env


def test_regex_guard_raises_on_a_mismatch_and_refuses_every_later_reset():
    env = _hw_env(require_renderer_regex="Intel")
    with pytest.raises(gl_backend.RendererGuardError, match="does not match require_renderer_regex"):
        env._note_gl_renderer("llvmpipe (LLVM 15.0.7, 256 bits)")
    assert env.renderer_mismatch is True and env.gl_renderer == "llvmpipe (LLVM 15.0.7, 256 bits)"
    with pytest.raises(gl_backend.RendererGuardError):
        env.reset(0)  # refused for good: raised before any engine is built


def test_regex_guard_raises_when_the_renderer_could_not_be_queried():
    env = _hw_env(require_renderer_regex="Intel")
    with pytest.raises(gl_backend.RendererGuardError):
        env._note_gl_renderer(None)


def test_regex_guard_passes_for_a_matching_intel_renderer():
    env = _hw_env(require_renderer_regex="Intel")
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        env._note_gl_renderer("Mesa Intel(R) Graphics (ADL GT2)")
    assert env.renderer_mismatch is False and env.gl_renderer == "Mesa Intel(R) Graphics (ADL GT2)"


def test_without_a_regex_a_hardware_mismatch_only_warns_as_before():
    env = _hw_env()
    with pytest.warns(RuntimeWarning, match="RENDERER MISMATCH"):
        env._note_gl_renderer("llvmpipe (LLVM 15.0.7, 256 bits)")
    assert env.renderer_mismatch is True


def test_mesa_pin_refuses_an_nvidia_renderer_even_without_a_regex():
    env = _hw_env(hardware_egl_vendor="mesa")
    with pytest.raises(gl_backend.RendererGuardError, match="names NVIDIA"):
        env._note_gl_renderer("NVIDIA GeForce RTX 3050 Laptop GPU/PCIe/SSE2")


def test_mesa_pin_refuses_mapped_nvidia_gl_libraries(monkeypatch):
    from openrealityview.sim import metadrive_env as env_mod

    monkeypatch.setattr(env_mod, "nvidia_gl_libs_mapped", lambda: ["libEGL_nvidia.so.0"])
    env = _hw_env(hardware_egl_vendor="mesa")
    with pytest.raises(gl_backend.RendererGuardError, match="libEGL_nvidia.so.0"):
        env._note_gl_renderer("Mesa Intel(R) Graphics (ADL GT2)")
    assert env.nvidia_gl_libs == ["libEGL_nvidia.so.0"]


def test_default_vendor_does_not_refuse_nvidia_by_itself():
    env = _hw_env(hardware_egl_vendor="default")
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        env._note_gl_renderer("NVIDIA GeForce RTX 4090/PCIe/SSE2")  # rented-GPU path: consistent for hardware
    assert env.renderer_mismatch is False


def test_env_rejects_bad_hardware_options_at_construction():
    with pytest.raises(ValueError, match="hardware_egl_vendor"):
        P6MetaDriveEnv({"render": False, "render_backend": "hardware", "hardware_egl_vendor": "nvidia"})
    with pytest.raises(ValueError, match="require_renderer_regex"):
        P6MetaDriveEnv({"render": False, "require_renderer_regex": "("})
