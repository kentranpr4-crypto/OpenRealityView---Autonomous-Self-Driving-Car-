"""MetaDrive rendering setup and the six ORV cameras (imports ``metadrive``/``panda3d``; import lazily).

Rendering (see ``sim/gl_backend.py`` for the GL environment and the renderer guard):

* ``software`` (slice-1 data, default): headless EGL, no X server. Panda3D ``load-display p3headlessgl`` with
  ``EGL_PLATFORM=surfaceless``, Mesa swrast/llvmpipe forced (``MESA_LOADER_DRIVER_OVERRIDE=swrast``,
  ``GALLIUM_DRIVER=llvmpipe``, ``LIBGL_ALWAYS_SOFTWARE=1``). No CUDA and no NVIDIA GPU.
* ``hardware`` with ``hardware_egl_vendor=mesa`` (S2-A, local Intel iGPU, user decision): no software forcing; the Mesa
  EGL vendor is pinned and ``EGL_PLATFORM`` is not set (with surfaceless the context falls back to llvmpipe on this
  host). Measured renderer: ``Mesa Intel(R) Graphics (ADL GT2)``. NVIDIA is refused.
* ``hardware`` with ``hardware_egl_vendor=default`` (rented GPU, not run yet): EGL picks the default device.

* Anti-aliasing shim. llvmpipe cannot create MSAA targets above 4 samples (8 and 16 fail in
  ``FilterManager.render_scene_into``), while MetaDrive hard-codes 16 in two places. The shim sets the
  scene MSAA to 0 for both the simplepbr pipeline (``engine_core.init``) and the RGB camera
  (:class:`P6RGBCamera`, same float16 HDR + tonemap path). Cost: no anti-aliasing. Measured on this CPU with
  one camera: MSAA 2 took 16.4 s per frame, MSAA 0 took 0.9 s per frame (see the P6-A report).
* Shadows (PSSM) stay on: disabling the PSSM buffer did not change the frame time.

The backend and the GL renderer string that was actually used are recorded by the env (``gl_renderer``,
``renderer_mismatch``, ``render_method``, ``nvidia_gl_libs``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping

import numpy as np

from ..geometry.calibration import RigParams
from .gl_backend import (  # noqa: F401 (re-exported; the pure definitions live in gl_backend)
    DEFAULT_RENDER_BACKEND, HEADLESS_GL_ENV, MESA_EGL_VENDOR, RENDER_BACKENDS, SOFTWARE_FORCING_VARS,
    check_render_backend, configure_headless_gl, gl_method_string, is_software_renderer, renderer_mismatch,
)
from .rig_config import DEFAULT_RIG_YAML, camera_sensor_name, load_p6_rig  # noqa: F401 (re-exported)

__all__ = [
    "HEADLESS_GL_ENV",
    "SOFTWARE_FORCING_VARS",
    "RENDER_BACKENDS",
    "DEFAULT_RENDER_BACKEND",
    "check_render_backend",
    "is_software_renderer",
    "renderer_mismatch",
    "gl_method_string",
    "configure_headless_gl",
    "apply_msaa_shim",
    "load_p6_rig",
    "camera_sensor_name",
    "attach_cameras_to_vehicle",
    "P6RGBCamera",
]

_SHIM_APPLIED = {"msaa": None}


def apply_msaa_shim(msaa_samples: int = 0) -> None:
    """Clamp the MetaDrive scene MSAA (simplepbr pipeline) and remember the value for :class:`P6RGBCamera`."""
    import metadrive.engine.core.engine_core as engine_core

    _SHIM_APPLIED["msaa"] = int(msaa_samples)
    P6RGBCamera.MSAA_SAMPLES = int(msaa_samples)
    if getattr(engine_core.init, "_p6_shim", False):
        return
    original = engine_core.init

    def _init_with_msaa(**kwargs):
        kwargs["msaa_samples"] = int(_SHIM_APPLIED["msaa"] if _SHIM_APPLIED["msaa"] is not None else 0)
        return original(**kwargs)

    _init_with_msaa._p6_shim = True  # type: ignore[attr-defined]
    engine_core.init = _init_with_msaa


def _build_rgb_camera_class():  # noqa: C901 - mirrors metadrive RGBCamera._setup_effect with a sample count knob
    import panda3d.core as p3d
    from direct.filter.FilterManager import FilterManager
    from metadrive.component.sensors.rgb_camera import RGBCamera
    from metadrive.constants import CameraTagStateKey, Semantics
    from metadrive.engine.core.terrain import Terrain
    from metadrive.third_party.simplepbr import _load_shader_str

    class _P6RGBCamera(RGBCamera):
        """MetaDrive RGB camera with a configurable MSAA sample count (MetaDrive hard-codes 16)."""

        MSAA_SAMPLES = 0

        def _setup_effect(self):
            cam = self.get_cam().node()
            cam.setTagStateKey(CameraTagStateKey.RGB)
            cam.setTagState(
                Semantics.TERRAIN.label, Terrain.make_render_state(self.engine, "terrain.vert.glsl", "terrain.frag.glsl")
            )
            self.scene_tex = None
            self.manager = FilterManager(self.buffer, self.cam)
            fbprops = p3d.FrameBufferProperties()
            fbprops.float_color = True
            fbprops.set_rgba_bits(16, 16, 16, 16)
            fbprops.set_depth_bits(24)
            fbprops.set_multisamples(int(self.MSAA_SAMPLES))
            self.scene_tex = p3d.Texture()
            self.scene_tex.set_format(p3d.Texture.F_rgba16)
            self.scene_tex.set_component_type(p3d.Texture.T_float)
            self.tonemap_quad = self.manager.render_scene_into(colortex=self.scene_tex, fbprops=fbprops)
            if self.tonemap_quad is None:
                raise RuntimeError(
                    f"FilterManager could not create the HDR scene buffer (MSAA={self.MSAA_SAMPLES}); "
                    "lower MSAA_SAMPLES or check the GL driver"
                )
            post_vert_str = _load_shader_str("post.vert", {})
            post_frag_str = _load_shader_str("tonemap.frag", {})
            tonemap_shader = p3d.Shader.make(p3d.Shader.SL_GLSL, vertex=post_vert_str, fragment=post_frag_str)
            self.tonemap_quad.set_shader(tonemap_shader)
            self.tonemap_quad.set_shader_input("tex", self.scene_tex)
            self.tonemap_quad.set_shader_input("exposure", 1.0)

    return _P6RGBCamera


#: MetaDrive sensor class: ``(P6RGBCamera, W, H)`` in the sensors config (must be a real BaseSensor subclass).
P6RGBCamera = _build_rgb_camera_class()


def attach_cameras_to_vehicle(engine, vehicle, rig: RigParams, sensor_names: Mapping[str, str],
                              T_vehicle_ego: np.ndarray) -> Dict[str, np.ndarray]:
    """Parent each camera node to ``vehicle.origin`` and set its pose from the ORV rig.

    Sets the lens to the ORV pinhole model: ``hfov`` from the YAML and ``vfov = 2 atan(tan(hfov/2) H/W)``
    (square pixels). Returns the vehicle-local ``T_vehicle_camera_node`` per camera for logging/tests.
    """
    from panda3d.core import LMatrix4f

    from .conventions import T_vehicle_camera_node, panda_rows_from_T, vfov_for_hfov

    out: Dict[str, np.ndarray] = {}
    for name, cam in rig.cameras.items():
        sensor = engine.get_sensor(sensor_names[name])
        hfov = cam.fov_h_deg
        vfov = vfov_for_hfov(hfov, cam.width, cam.height)
        sensor.lens.setFov(float(hfov), float(vfov))
        sensor.lens.setNearFar(0.1, 400.0)
        T_node = T_vehicle_camera_node(T_vehicle_ego, cam.T_ego_cam)
        sensor.cam.reparentTo(vehicle.origin)
        sensor.cam.setMat(LMatrix4f(*panda_rows_from_T(T_node)))
        out[name] = T_node
    return out
