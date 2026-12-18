#!/usr/bin/env python3
"""EGL render self-test for the P6 bundle (runs FIRST after the environment is installed; fails fast).

It answers two questions and writes both to the JSON file the stage runner reads:

1. ``renderer``: which OpenGL renderer a clean Panda3D headless-EGL context reports on this host (environment with NO
   software-GL overrides). On the rented GPU this must be the NVIDIA GPU, not ``llvmpipe``/``softpipe``/``swrast``.
2. ``sim_forces_software``: whether the simulator's own render setup (``openrealityview.sim.metadrive_rig.
   configure_headless_gl``) forces software GL. Measured by calling it in a clean environment and reading back what it
   sets. Today it does (``os.environ.setdefault`` of EGL_PLATFORM=surfaceless, MESA_LOADER_DRIVER_OVERRIDE=swrast,
   GALLIUM_DRIVER=llvmpipe, LIBGL_ALWAYS_SOFTWARE=1), so a hardware renderer alone does NOT make the simulator hardware.

``hardware`` in the JSON is true only when BOTH the context renderer is hardware AND the simulator path is not forced to
software. The stage runner refuses every rendered stage unless ``hardware`` is true (or the plan sets
``allow_software_render``). The probes run in child processes so a crash cannot take the runner down.

``--render-backend hardware`` (the default, and what run_plan.yaml passes) is a REQUEST: a software renderer or a
simulator without a ``render_backend`` option then fails with exit 23. ``--render-backend software`` records the
measurement and exits 0 with ``hardware: false`` (rendered stages stay refused unless the plan allows software).

Usage::

    python egl_selftest.py --out <run_dir>/egl_selftest.json --render-backend hardware [--skip-nvidia-smi]

Exit codes: 0 hardware renderer and hardware simulator path (or an explicit software request); 23 software renderer,
software-forced simulator, or a simulator without the requested render_backend option; 24 the probe failed (no
context, crash, timeout). Read-only on the host (no installs, no driver changes).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

EXIT_HARDWARE = 0
EXIT_SOFTWARE = 23
EXIT_PROBE_FAILED = 24
SOFTWARE_RE = re.compile(r"llvmpipe|softpipe|swrast|software|mesa offscreen", re.IGNORECASE)
GL_OVERRIDES = ("EGL_PLATFORM", "MESA_LOADER_DRIVER_OVERRIDE", "GALLIUM_DRIVER", "LIBGL_ALWAYS_SOFTWARE")

PROBE_GL = r'''
import json, sys, time
from panda3d.core import loadPrcFileData
loadPrcFileData("", "load-display p3headlessgl")
loadPrcFileData("", "audio-library-name null")
loadPrcFileData("", "window-type offscreen")
t0 = time.perf_counter()
from direct.showbase.ShowBase import ShowBase
base = ShowBase()
init_s = time.perf_counter() - t0
gsg = base.win.getGsg() if base.win is not None else None
if gsg is None:
    print(json.dumps({"ok": False, "error": "no graphics state guardian (window not created)"}))
    sys.exit(0)
frames = []
for _ in range(5):
    t1 = time.perf_counter()
    base.graphicsEngine.renderFrame()
    frames.append((time.perf_counter() - t1) * 1000.0)
out = {
    "ok": True,
    "renderer": gsg.getDriverRenderer(),
    "vendor": gsg.getDriverVendor(),
    "version": gsg.getDriverVersion(),
    "init_s": round(init_s, 3),
    "frame_ms_median": round(sorted(frames)[len(frames) // 2], 2),
}
print(json.dumps(out))
'''

PROBE_SIM = r'''
import dataclasses, json, os
keys =["EGL_PLATFORM", "MESA_LOADER_DRIVER_OVERRIDE", "GALLIUM_DRIVER", "LIBGL_ALWAYS_SOFTWARE",
        "__EGL_VENDOR_LIBRARY_FILENAMES"]
for k in keys:
    os.environ.pop(k, None)
backend = os.environ.get("P6_RENDER_BACKEND", "hardware")
from openrealityview.sim import metadrive_env, metadrive_rig
# The simulator exposes the hardware option when P6EnvConfig has the render_backend field (sim peer, P6-A2): then
# configure_headless_gl(backend) takes the backend positionally. Without the field a hardware request cannot be honoured
# and the probe reports SIM_NO_HARDWARE_OPTION (exit 23), so a hardware claim never rests on llvmpipe.
field_names = {f.name for f in dataclasses.fields(metadrive_env.P6EnvConfig)}
supported = "render_backend" in field_names
if supported:
    applied = metadrive_rig.configure_headless_gl(backend)
else:
    applied = metadrive_rig.configure_headless_gl()
forced = {k: os.environ.get(k) for k in keys}
software = (forced.get("MESA_LOADER_DRIVER_OVERRIDE") == "swrast" or forced.get("EGL_PLATFORM") == "surfaceless"
            or forced.get("LIBGL_ALWAYS_SOFTWARE") == "1")
print(json.dumps({"ok": True, "sim_forces_software": bool(software), "env_after_sim_setup": forced,
                  "returned": applied, "render_backend_supported": supported}))
'''


def classify(gl: dict, sim: dict, requested: str = "hardware") -> dict:
    """Pure verdict from the two probe results (no GL here, so it is unit-testable).

    ``hardware`` is true only when the context renderer is hardware AND the simulator setup does not force software GL
    AND the simulator has the requested render_backend option. ``requested="software"`` is an explicit software request:
    it exits 0 with ``hardware: false``. Exit codes: 0 hardware path (or explicit software request); 23 software
    renderer, software-forced simulator, or no render_backend option in the simulator; 24 a probe failed.
    """
    if requested not in ("software", "hardware"):
        raise ValueError(f"requested must be 'software' or 'hardware', got {requested!r}")
    if not gl.get("ok") or not sim.get("ok"):
        return {"status": "PROBE_FAILED", "exit_code": EXIT_PROBE_FAILED, "hardware": False,
                "context_renderer_is_hardware": False}
    renderer = gl.get("renderer")
    gl_hw = bool(renderer) and not SOFTWARE_RE.search(str(renderer))
    if requested == "software":
        return {"status": "SOFTWARE_REQUESTED", "exit_code": EXIT_HARDWARE, "hardware": False,
                "context_renderer_is_hardware": gl_hw}
    sim_software = sim.get("sim_forces_software")
    if not gl_hw:
        return {"status": "SOFTWARE_RENDERER", "exit_code": EXIT_SOFTWARE, "hardware": False,
                "context_renderer_is_hardware": False}
    if sim.get("render_backend_supported") is False:
        return {"status": "SIM_NO_HARDWARE_OPTION", "exit_code": EXIT_SOFTWARE, "hardware": False,
                "context_renderer_is_hardware": True}
    if sim_software is not False:
        return {"status": "SIM_FORCES_SOFTWARE_GL", "exit_code": EXIT_SOFTWARE, "hardware": False,
                "context_renderer_is_hardware": True}
    return {"status": "HARDWARE_RENDER_PATH", "exit_code": EXIT_HARDWARE, "hardware": True,
            "context_renderer_is_hardware": True}


def _clean_gl_env(base: dict) -> dict:
    env = dict(base)
    for k in GL_OVERRIDES + ("__EGL_VENDOR_LIBRARY_FILENAMES",):
        env.pop(k, None)
    return env


def _run_child(code: str, env: dict, pythonpath: str, timeout_s: float) -> dict:
    child_env = dict(env)
    child_env["PYTHONPATH"] = pythonpath
    child_env.setdefault("PYTHONNOUSERSITE", "1")
    try:
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=child_env,
                              timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"timeout after {timeout_s:.0f} s"}
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    if proc.returncode != 0 or not lines:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
        return {"ok": False, "error": f"child exit {proc.returncode}: {' | '.join(tail)[:400]}"}
    try:
        return json.loads(lines[-1])
    except ValueError:
        return {"ok": False, "error": "child printed no JSON"}


def _nvidia_smi() -> dict:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"available": False}
    try:
        out = subprocess.run([exe, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20, check=False).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return {"available": False}
    return {"available": True, "gpu_rows": out.splitlines()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--src", type=Path, default=Path(__file__).resolve().parent / "src",
                    help="package root containing openrealityview (default: ./src next to this script)")
    ap.add_argument("--skip-nvidia-smi", action="store_true", help="do not query nvidia-smi (read-only query)")
    ap.add_argument("--timeout-s", type=float, default=180.0)
    ap.add_argument("--render-backend", choices=["software", "hardware"], default="hardware",
                    help="the backend the run requests (default hardware: a software renderer then exits 23)")
    a = ap.parse_args(argv)

    t0 = time.time()
    env = _clean_gl_env(os.environ)
    gl = _run_child(PROBE_GL, env, str(a.src), a.timeout_s)
    sim = _run_child(PROBE_SIM, dict(env, P6_RENDER_BACKEND=a.render_backend), str(a.src), a.timeout_s)
    verdict = classify(gl, sim, requested=a.render_backend)
    status, code = verdict["status"], verdict["exit_code"]
    renderer = gl.get("renderer") if gl.get("ok") else None
    result = {
        "schema": "p6-egl-selftest/1",
        "requested": a.render_backend,
        "status": status,
        "hardware": verdict["hardware"],
        "render_backend_supported": sim.get("render_backend_supported"),
        "context_renderer_is_hardware": verdict["context_renderer_is_hardware"],
        "renderer": renderer,
        "vendor": gl.get("vendor"),
        "version": gl.get("version"),
        "frame_ms_median_context": gl.get("frame_ms_median"),
        "sim_forces_software": sim.get("sim_forces_software"),
        "sim_env_after_setup": sim.get("env_after_sim_setup"),
        "probe_error": None if gl.get("ok") and sim.get("ok") else {"gl": gl.get("error"), "sim": sim.get("error")},
        "nvidia_smi": None if a.skip_nvidia_smi else _nvidia_smi(),
        "python": sys.version.split()[0],
        "elapsed_s": round(time.time() - t0, 2),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "meaning": ("hardware=true only if the context renderer is hardware AND the simulator setup does not force "
                    "software GL AND the simulator has the requested render_backend option. A software renderer "
                    "under a hardware request exits 23."),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"EGL self-test: {status}; requested={a.render_backend}; renderer={renderer!r}; "
          f"sim_forces_software={result['sim_forces_software']}; hardware={result['hardware']}")
    if status == "SOFTWARE_RENDERER":
        print("FAIL: software renderer under a hardware request. Rendered stages would be CPU-bound (3.6 to 10 s per "
              "control step measured on the workstation). Fix the GPU driver/EGL first.", file=sys.stderr)
    elif status == "SIM_FORCES_SOFTWARE_GL":
        print("FAIL: the context has a hardware renderer, but openrealityview.sim.metadrive_rig.configure_headless_gl "
              "forces software GL. Rendered stages are refused until the simulator has a hardware option (a sim-module "
              "change, owned by the sim peer).", file=sys.stderr)
    elif status == "SIM_NO_HARDWARE_OPTION":
        print("FAIL: the context has a hardware renderer, but the simulator exposes no render_backend option yet "
              "(P6EnvConfig field and configure_headless_gl parameter). A hardware request cannot be honoured.",
              file=sys.stderr)
    elif status == "PROBE_FAILED":
        print(f"FAIL: probe failed: {result['probe_error']}", file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
