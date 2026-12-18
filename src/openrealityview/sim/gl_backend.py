"""GL backend selection for the MetaDrive/Panda3D renderer (pure: no ``metadrive`` or ``panda3d`` import at module level).

``render_backend`` is part of ``P6EnvConfig`` and of the P6 dataset provenance, so this module must stay importable
without any simulator installed (config validation and the tests use it).

* ``software`` (default): Mesa llvmpipe is forced. This is the setup every P6 dataset collected in slice 1 used.
* ``hardware``: no software-forcing variable is set. What EGL picks is decided by ``hardware_egl_vendor``:

  - ``mesa`` (local Intel iGPU run, S2-A): ``__EGL_VENDOR_LIBRARY_FILENAMES`` is pinned to the Mesa vendor file
    (``/usr/share/glvnd/egl_vendor.d/50_mesa.json``). The NVIDIA EGL vendor is then never loaded. NVIDIA offload
    variables (``__NV_PRIME_RENDER_OFFLOAD``, ``__VK_LAYER_NV_optimus``, ``__GLX_VENDOR_LIBRARY_NAME=nvidia``) make the
    refusal fire, and a renderer string that names NVIDIA, or NVIDIA GL libraries mapped into the process, are refused
    after the first reset (``RendererGuardError``).
  - ``default`` (rented GPU or other hosts): the vendor variable is not touched.

  The hardware branch never sets ``EGL_PLATFORM=surfaceless``. Measured on the workstation (S2-A probe, Panda3D
  ``p3headlessgl``): with the Mesa vendor pinned, ``EGL_PLATFORM=surfaceless`` falls back to llvmpipe
  ("failed to create dri2 screen"), while the default platform gives ``Mesa Intel(R) Graphics (ADL GT2)``.

The renderer that was actually used is queried from Panda3D after the engine starts (``P6MetaDriveEnv.gl_renderer``)
and checked against the backend (``renderer_mismatch``) and, if configured, against ``require_renderer_regex``. A
mismatch is never silent.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

__all__ = [
    "MESA_EGL_VENDOR",
    "EGL_VENDOR_VAR",
    "HEADLESS_GL_ENV",
    "SOFTWARE_FORCING_VARS",
    "NVIDIA_OFFLOAD_VARS",
    "NVIDIA_GL_LIB_MARKERS",
    "GL_REPORT_VARS",
    "RENDER_BACKENDS",
    "DEFAULT_RENDER_BACKEND",
    "HARDWARE_EGL_VENDORS",
    "DEFAULT_HARDWARE_EGL_VENDOR",
    "SOFTWARE_RENDERER_MARKERS",
    "RendererGuardError",
    "check_render_backend",
    "check_hardware_egl_vendor",
    "check_renderer_regex",
    "is_software_renderer",
    "renderer_mismatch",
    "renderer_matches",
    "names_nvidia",
    "nvidia_offload_settings",
    "nvidia_gl_libs_mapped",
    "gl_method_string",
    "configure_headless_gl",
]

_LOG = logging.getLogger(__name__)

MESA_EGL_VENDOR = Path("/usr/share/glvnd/egl_vendor.d/50_mesa.json")
#: glvnd variable that selects the EGL vendor library descriptor(s).
EGL_VENDOR_VAR = "__EGL_VENDOR_LIBRARY_FILENAMES"

#: Environment for software GL. Applied with ``setdefault`` so an explicit user setting wins.
HEADLESS_GL_ENV = {
    "EGL_PLATFORM": "surfaceless",
    "MESA_LOADER_DRIVER_OVERRIDE": "swrast",
    "GALLIUM_DRIVER": "llvmpipe",
    "LIBGL_ALWAYS_SOFTWARE": "1",
}

#: Variables that force Mesa software rasterisation or change the EGL platform. The ``hardware`` backend never sets them.
SOFTWARE_FORCING_VARS = tuple(HEADLESS_GL_ENV)
#: Variables that route rendering to the NVIDIA GPU (PRIME offload / NVIDIA GLX). Refused with ``hardware_egl_vendor=mesa``.
NVIDIA_OFFLOAD_VARS = ("__NV_PRIME_RENDER_OFFLOAD", "__VK_LAYER_NV_optimus", "__GLX_VENDOR_LIBRARY_NAME")
#: Basenames (substrings) of NVIDIA GL/EGL libraries. Their presence in the process is refused with the Mesa pin.
NVIDIA_GL_LIB_MARKERS = ("libEGL_nvidia", "libGLX_nvidia", "libnvidia-glcore", "libnvidia-eglcore", "libGLESv2_nvidia")
#: Variables reported back (set or not) so that a run's log shows the GL setup it actually had.
GL_REPORT_VARS = SOFTWARE_FORCING_VARS + (EGL_VENDOR_VAR, "LP_NUM_THREADS")

#: Allowed ``render_backend`` values (``P6EnvConfig.render_backend``).
RENDER_BACKENDS = ("software", "hardware")
DEFAULT_RENDER_BACKEND = "software"
#: Allowed ``hardware_egl_vendor`` values (used only when ``render_backend == "hardware"``).
HARDWARE_EGL_VENDORS = ("mesa", "default")
DEFAULT_HARDWARE_EGL_VENDOR = "default"
#: Substrings (lower case) of a GL_RENDERER string produced by a Mesa software rasteriser.
SOFTWARE_RENDERER_MARKERS = ("llvmpipe", "softpipe")


class RendererGuardError(RuntimeError):
    """The GL renderer the engine came up with is refused (regex mismatch, NVIDIA under the Mesa pin, ...).

    Raised by ``P6MetaDriveEnv.reset`` after the first reset and again on every later reset of the same env.
    """


def check_render_backend(backend: str) -> str:
    """Return ``backend`` if it is allowed, else raise ``ValueError`` (no case folding: 'Software' is an error)."""
    if backend not in RENDER_BACKENDS:
        raise ValueError(f"unknown render_backend {backend!r}; allowed: {list(RENDER_BACKENDS)}")
    return backend


def check_hardware_egl_vendor(vendor: str) -> str:
    """Return ``vendor`` if it is ``mesa`` or ``default``; raise ``ValueError`` otherwise."""
    if vendor not in HARDWARE_EGL_VENDORS:
        raise ValueError(f"unknown hardware_egl_vendor {vendor!r}; allowed: {list(HARDWARE_EGL_VENDORS)}")
    return vendor


def check_renderer_regex(pattern: Optional[str]) -> Optional[str]:
    """``None`` or ``""`` means "not required" (returns None). Otherwise the pattern must compile (``ValueError``)."""
    if pattern is None or pattern == "":
        return None
    if not isinstance(pattern, str):
        raise ValueError(f"require_renderer_regex must be a string or null, got {type(pattern).__name__}")
    try:
        re.compile(pattern)
    except re.error as exc:
        raise ValueError(f"require_renderer_regex {pattern!r} is not a valid regular expression: {exc}") from exc
    return pattern


def is_software_renderer(renderer: Optional[str]) -> Optional[bool]:
    """True for a Mesa software rasteriser (llvmpipe / softpipe), False for any other GL renderer, None if unknown."""
    if renderer is None:
        return None
    r = str(renderer).lower()
    return any(marker in r for marker in SOFTWARE_RENDERER_MARKERS)


def renderer_mismatch(backend: str, renderer: Optional[str]) -> Optional[bool]:
    """Does the GL renderer contradict the requested backend?

    None: renderer not queried (None). True: ``software`` but not llvmpipe/softpipe; ``hardware`` but llvmpipe/softpipe;
    or an empty renderer string (cannot be verified). False: consistent.
    """
    check_render_backend(backend)
    if renderer is None:
        return None
    if not str(renderer).strip():
        return True
    sw = is_software_renderer(renderer)
    if backend == "software":
        return not sw
    return bool(sw)


def renderer_matches(pattern: Optional[str], renderer: Optional[str]) -> Optional[bool]:
    """``None`` if no pattern is required. Otherwise True iff ``re.search(pattern, renderer)``; an unqueried renderer is False."""
    pat = check_renderer_regex(pattern)
    if pat is None:
        return None
    if renderer is None or not str(renderer).strip():
        return False
    return re.search(pat, str(renderer)) is not None


def names_nvidia(renderer: Optional[str]) -> bool:
    """True if the GL renderer string names an NVIDIA device (case-insensitive)."""
    return renderer is not None and "nvidia" in str(renderer).lower()


def nvidia_offload_settings(environ: Optional[Dict[str, str]] = None) -> List[str]:
    """Names of NVIDIA-offload variables present in ``environ`` (default: ``os.environ``) that would route GL to NVIDIA."""
    env = os.environ if environ is None else environ
    out = []
    for k in NVIDIA_OFFLOAD_VARS:
        if k not in env:
            continue
        if k == "__GLX_VENDOR_LIBRARY_NAME" and "nvidia" not in str(env[k]).lower():
            continue  # e.g. "mesa" is a legitimate value
        out.append(k)
    return out


def nvidia_gl_libs_mapped(maps_path: Path = Path("/proc/self/maps")) -> List[str]:
    """Sorted basenames of NVIDIA GL/EGL libraries mapped into this process (empty list if none or unreadable)."""
    try:
        text = Path(maps_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    found = set()
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 6:
            continue
        base = os.path.basename(parts[-1])
        if any(marker in base for marker in NVIDIA_GL_LIB_MARKERS):
            found.add(base)
    return sorted(found)


def gl_method_string(backend: str, renderer: Optional[str], msaa_samples: int) -> str:
    """Render provenance for dataset metadata (``SceneMetadata.generator``). Always names the backend and renderer."""
    check_render_backend(backend)
    shown = "NOT_QUERIED" if renderer is None else repr(str(renderer))
    return (f"headless-EGL p3headlessgl, render_backend={backend}, GL renderer={shown}, "
            f"scene MSAA {int(msaa_samples)}")


def _pin_mesa_vendor() -> None:
    """Pin ``__EGL_VENDOR_LIBRARY_FILENAMES`` to the Mesa vendor. Refuses (raises) on any conflicting setting."""
    vendor_file = MESA_EGL_VENDOR
    if not Path(vendor_file).is_file():
        raise RuntimeError(f"hardware_egl_vendor=mesa but {vendor_file} is missing; cannot pin the Mesa EGL vendor")
    current = os.environ.get(EGL_VENDOR_VAR)
    if current is not None and current != str(vendor_file):
        raise RuntimeError(f"{EGL_VENDOR_VAR}={current!r} is already set; hardware_egl_vendor=mesa needs "
                           f"{str(vendor_file)!r} (unset it, or use hardware_egl_vendor=default)")
    offload = nvidia_offload_settings()
    if offload:
        raise RuntimeError(f"hardware_egl_vendor=mesa refuses NVIDIA offload variables in the environment: {offload}")
    os.environ[EGL_VENDOR_VAR] = str(vendor_file)


def configure_headless_gl(backend: str = DEFAULT_RENDER_BACKEND,
                          hardware_egl_vendor: str = DEFAULT_HARDWARE_EGL_VENDOR) -> Dict[str, str]:
    """Set the GL environment for ``backend`` and the Panda3D headless display config. Call before the engine starts.

    * ``software``: Mesa llvmpipe is forced (``HEADLESS_GL_ENV`` via ``setdefault``; a user setting wins), plus the
      Mesa EGL vendor file when it exists. ``hardware_egl_vendor`` is ignored.
    * ``hardware``: no software-forcing variable is set here. ``hardware_egl_vendor="mesa"`` pins the Mesa EGL vendor
      (raises if the vendor file is missing, if another vendor is already selected, or if NVIDIA offload variables are
      set). ``"default"`` leaves the vendor variable alone. ``p3headlessgl`` is loaded in both cases. A
      software-forcing variable already present in the process environment cannot be undone here (the environment
      of the parent process is not modified by the software path); it is logged as a warning and the renderer guard
      catches the result.

    Returns the GL variables present in the environment after the call (for logging into metadata).
    """
    backend = check_render_backend(backend)
    vendor = check_hardware_egl_vendor(hardware_egl_vendor)
    if backend == "software":
        for k, v in HEADLESS_GL_ENV.items():
            os.environ.setdefault(k, v)
        if Path(MESA_EGL_VENDOR).is_file():
            os.environ.setdefault(EGL_VENDOR_VAR, str(MESA_EGL_VENDOR))
    else:
        forced = [k for k in SOFTWARE_FORCING_VARS if k in os.environ]
        if forced:
            _LOG.warning("render_backend=hardware but software-forcing GL variables are set in the environment: %s; "
                         "they will select llvmpipe unless unset before the process starts", forced)
        if vendor == "mesa":
            _pin_mesa_vendor()
    from panda3d.core import loadPrcFileData  # lazy: keeps this module importable without panda3d

    loadPrcFileData("", "load-display p3headlessgl")
    loadPrcFileData("", "audio-library-name null")
    present = {k: os.environ[k] for k in GL_REPORT_VARS if k in os.environ}
    _LOG.info("configure_headless_gl(backend=%s, hardware_egl_vendor=%s): GL variables present: %s",
              backend, vendor, present)
    return present
