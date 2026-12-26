"""Render backend selection, the measured render-rate bench and the budget gate that uses it (P6 bundle). Pure Python.

Three things live here, all used by the closed-loop CLI, the bundle's ``render_bench.py`` and the stage runner:

1. ``render_backend``: ``software`` (the simulator forces Mesa llvmpipe; the workstation default) or ``hardware`` (the
   simulator leaves the GL driver alone; the rented NVIDIA box). A ``hardware`` request is REFUSED, not silently
   downgraded, when the simulator does not expose the option yet (``P6EnvConfig`` has no ``render_backend`` field).
2. ``measure_render_rate``: runs the six-camera env for a few episodes and returns control steps per second and the
   reset time. It refuses (``RenderRefused``) when the renderer that the env reports is software while hardware was
   requested.
3. ``check_rate_gate``: the stage runner's rule. A rendered stage with a ``rate_gate`` in the run plan is refused
   (exit 8, fail closed) when, at the measured rate, its planned episodes x steps would not fit its minute cap.

No GL, no simulator import at module load: ``P6EnvConfig`` is read lazily and only for its field names.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import re
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

__all__ = [
    "RENDER_BACKENDS",
    "DEFAULT_RENDER_BACKEND",
    "BENCH_SCHEMA",
    "BENCH_FILE_NAME",
    "MIN_BENCH_STEPS",
    "RATE_GATE_KEYS",
    "SOFTWARE_RENDERER_RE",
    "RenderBackendError",
    "RenderRefused",
    "RateGateResult",
    "is_software_renderer",
    "env_render_backend_supported",
    "resolve_render_backend",
    "require_render_backend",
    "apply_render_backend",
    "gl_renderer_of",
    "measure_render_rate",
    "validate_rate_gate",
    "validate_bench",
    "rate_gate_minutes",
    "check_rate_gate",
]

RENDER_BACKENDS = ("software", "hardware")
DEFAULT_RENDER_BACKEND = "software"
BENCH_SCHEMA = "p6-render-bench/1"
BENCH_FILE_NAME = "render_bench.json"  # written into the stage run dir by release/p6/render_bench.py
MIN_BENCH_STEPS = 20  # fewer measured control steps than this is not a rate
RATE_GATE_KEYS = ("episodes", "max_steps", "policy_ms_per_step_est")
#: Same pattern as release/p6/egl_selftest.py (kept in sync by tests/test_p6_bundle_approval.py).
SOFTWARE_RENDERER_RE = re.compile(r"llvmpipe|softpipe|swrast|software|mesa offscreen", re.IGNORECASE)


class RenderBackendError(ValueError):
    """A render backend request cannot be honoured. The message says why; nothing is run."""


class RenderRefused(RuntimeError):
    """The env reports a software renderer while hardware was requested. The bench stops before measuring."""

    def __init__(self, renderer: Optional[str]) -> None:
        super().__init__(f"renderer {renderer!r} is software; hardware was requested")
        self.renderer = renderer


@dataclasses.dataclass(frozen=True)
class RateGateResult:
    ok: bool
    need_min: Optional[float]
    cap_min: float
    reason: str


def is_software_renderer(name: Any) -> bool:
    """True for an empty or unknown renderer string too (fail closed: an unknown renderer is not proof of hardware)."""
    if not name:
        return True
    return bool(SOFTWARE_RENDERER_RE.search(str(name)))


def env_render_backend_supported(env_cls: Any = None) -> bool:
    """True when the simulator's ``P6EnvConfig`` has a ``render_backend`` field (the sim peer's option has landed)."""
    if env_cls is None:
        from ..sim.metadrive_env import P6EnvConfig as env_cls  # lazy: keeps this module import-light
    return "render_backend" in {f.name for f in dataclasses.fields(env_cls)}


def resolve_render_backend(cli_value: Optional[str], env_overrides: Optional[Mapping[str, Any]]) -> Optional[str]:
    """The CLI flag wins over ``env_overrides.render_backend``. ``None`` means: the simulator's own default applies."""
    if cli_value is not None:
        value = cli_value
    elif env_overrides and env_overrides.get("render_backend") is not None:
        value = str(env_overrides["render_backend"])
    else:
        return None
    if value not in RENDER_BACKENDS:
        raise RenderBackendError(f"render_backend must be one of {list(RENDER_BACKENDS)}, got {value!r}")
    return value


def require_render_backend(backend: Optional[str], *, render: bool, env_cls: Any = None) -> None:
    """Refuse a ``hardware`` request that cannot be honoured. ``software``/``None`` need nothing."""
    if backend != "hardware":
        return
    if not render:
        raise RenderBackendError("render_backend=hardware needs rendering (drop --no-render): with no cameras there is "
                                 "nothing to hardware-render")
    if not env_render_backend_supported(env_cls):
        raise RenderBackendError(
            "render_backend=hardware was requested, but openrealityview.sim.metadrive_env.P6EnvConfig has no "
            "render_backend field yet (sim peer P6-A2 has not landed). Refusing to run: the simulator would render on "
            "llvmpipe while the run claims hardware.")


def apply_render_backend(env_cfg: Dict[str, Any], backend: Optional[str], env_cls: Any = None) -> Dict[str, Any]:
    """Add ``render_backend`` to the env kwargs. ``None`` (no request) leaves the dict untouched, so the existing
    software behaviour and run keys do not change. ``software`` is written only when the sim supports the field."""
    if backend is None:
        return env_cfg
    if backend == "software" and not env_render_backend_supported(env_cls):
        return env_cfg
    env_cfg["render_backend"] = backend
    return env_cfg


def gl_renderer_of(env: Any) -> Optional[str]:
    """The renderer string the env recorded after its first reset (``env.gl_renderer``), or None when not reported."""
    value = getattr(env, "gl_renderer", None)
    if value is None:
        settings = getattr(env, "gl_settings", None)
        if isinstance(settings, Mapping):
            value = settings.get("gl_renderer")
    return None if value in (None, "") else str(value)


def _median(values: Sequence[float]) -> float:
    return float(statistics.median(values)) if values else float("nan")


def _p90(values: Sequence[float]) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    return float(ordered[min(len(ordered) - 1, int(math.ceil(0.9 * len(ordered))) - 1)])


def measure_render_rate(env_factory: Callable[[], Any], *, seeds: Sequence[int], max_steps: int, episodes: int,
                        action: Sequence[float], max_wall_s: float, require_hardware: bool,
                        clock: Callable[[], float] = time.perf_counter) -> Dict[str, Any]:
    """Run up to ``episodes`` episodes (one reset each, then up to ``max_steps`` control steps) and summarise.

    Reset time includes the one-time engine start (first reset), so the reset median is conservative. The stop rule
    is a wall guard checked between steps; a partial run is marked ``truncated``. Raises :class:`RenderRefused` when
    ``require_hardware`` and the env's renderer is software or unknown (checked after the first reset).
    """
    if episodes < 1 or max_steps < 1:
        raise ValueError("episodes and max_steps must be >= 1")
    if len(seeds) < 1:
        raise ValueError("at least one map seed is required")
    act = [float(x) for x in action]
    t_start = clock()
    step_s: list = []
    reset_s: list = []
    env = env_factory()
    renderer: Optional[str] = None
    truncated = False
    try:
        for i, seed in enumerate(list(seeds)[: int(episodes)]):
            if clock() - t_start > max_wall_s:
                truncated = True
                break
            t0 = clock()
            env.reset(int(seed))
            reset_s.append(clock() - t0)
            if i == 0:
                renderer = gl_renderer_of(env)
                if require_hardware and is_software_renderer(renderer):
                    raise RenderRefused(renderer)
            for _ in range(int(max_steps)):
                if clock() - t_start > max_wall_s:
                    truncated = True
                    break
                t1 = clock()
                _obs, _sup, done, _info = env.step(act)
                step_s.append(clock() - t1)
                if done:
                    break
            if truncated:
                break
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # close must not hide the measurement
                pass
    if len(step_s) < MIN_BENCH_STEPS:
        raise ValueError(f"only {len(step_s)} control steps measured (need >= {MIN_BENCH_STEPS}); not a rate")
    total = sum(step_s)
    if not total > 0:
        raise ValueError("the measured step time is zero; the clock or the env is broken, not a rate")
    return {
        "gl_renderer": renderer,
        "n_steps": len(step_s),
        "n_episodes": len(reset_s),
        "steps_per_s": round(len(step_s) / total, 4),
        "step_ms_median": round(_median(step_s) * 1000.0, 3),
        "step_ms_p90": round(_p90(step_s) * 1000.0, 3),
        "reset_s_median": round(_median(reset_s), 3),
        "reset_s_max": round(max(reset_s), 3) if reset_s else None,
        "truncated": truncated,
        "wall_s": round(clock() - t_start, 3),
    }


# ------------------------------------------------------------------------------------------------ the budget gate
def validate_rate_gate(gate: Any, where: str) -> Dict[str, float]:
    """Plan-side check of a stage's ``rate_gate`` mapping. Returns the normalised mapping or raises ValueError."""
    if not isinstance(gate, dict):
        raise ValueError(f"{where}.rate_gate must be a mapping with {list(RATE_GATE_KEYS)}")
    extra = sorted(set(gate) - set(RATE_GATE_KEYS))
    if extra:
        raise ValueError(f"{where}.rate_gate has unknown keys {extra}")
    eps, steps, pol = gate.get("episodes"), gate.get("max_steps"), gate.get("policy_ms_per_step_est")
    if not (isinstance(eps, int) and not isinstance(eps, bool) and eps >= 1):
        raise ValueError(f"{where}.rate_gate.episodes must be an integer >= 1")
    if not (isinstance(steps, int) and not isinstance(steps, bool) and steps >= 1):
        raise ValueError(f"{where}.rate_gate.max_steps must be an integer >= 1")
    if not (isinstance(pol, (int, float)) and not isinstance(pol, bool) and math.isfinite(pol) and pol >= 0):
        raise ValueError(f"{where}.rate_gate.policy_ms_per_step_est must be a number >= 0")
    return {"episodes": int(eps), "max_steps": int(steps), "policy_ms_per_step_est": float(pol)}


def validate_bench(bench: Any, *, require_hardware: bool = True) -> Tuple[float, float]:
    """``(steps_per_s, reset_s_median)`` from a render bench record, or ValueError naming the failed check."""
    if not isinstance(bench, dict):
        raise ValueError("render bench record is not a JSON object")
    if bench.get("schema") != BENCH_SCHEMA:
        raise ValueError(f"render bench schema {bench.get('schema')!r} != {BENCH_SCHEMA!r}")
    if bench.get("ok") is not True:
        raise ValueError(f"render bench did not pass (status {bench.get('status')!r})")
    rate, reset = bench.get("steps_per_s"), bench.get("reset_s_median")
    if not (isinstance(rate, (int, float)) and not isinstance(rate, bool) and math.isfinite(rate) and rate > 0):
        raise ValueError("render bench steps_per_s must be a finite number > 0")
    if not (isinstance(reset, (int, float)) and not isinstance(reset, bool) and math.isfinite(reset) and reset >= 0):
        raise ValueError("render bench reset_s_median must be a finite number >= 0")
    n = bench.get("n_steps")
    if not (isinstance(n, int) and not isinstance(n, bool) and n >= MIN_BENCH_STEPS):
        raise ValueError(f"render bench n_steps must be an integer >= {MIN_BENCH_STEPS}")
    if require_hardware:
        if bench.get("render_backend") != "hardware" or bench.get("hardware") is not True:
            raise ValueError("render bench was not a hardware measurement")
        if is_software_renderer(bench.get("gl_renderer")):
            raise ValueError(f"render bench renderer {bench.get('gl_renderer')!r} is software")
    return float(rate), float(reset)


def rate_gate_minutes(gate: Mapping[str, float], steps_per_s: float, reset_s: float) -> float:
    """Worst-case minutes for a stage: every episode runs max_steps and pays one reset (episodes end early in practice,
    so this is an upper bound on the planned work, not a prediction)."""
    per_step_s = 1.0 / float(steps_per_s) + float(gate["policy_ms_per_step_est"]) / 1000.0
    total_s = int(gate["episodes"]) * (float(reset_s) + int(gate["max_steps"]) * per_step_s)
    return total_s / 60.0


def check_rate_gate(stage_id: str, gate: Mapping[str, float], cap_min: float, bench_path: Path, *,
                    require_hardware: bool = True) -> RateGateResult:
    """The stage runner's rule. Fail closed: a missing, unreadable or non-hardware bench refuses the stage."""
    path = Path(bench_path)
    if not path.is_file():
        return RateGateResult(False, None, float(cap_min), f"stage {stage_id}: {path.name} is missing (run the "
                                                              "render_bench stage first)")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        rate, reset = validate_bench(data, require_hardware=require_hardware)
    except (OSError, ValueError) as exc:
        return RateGateResult(False, None, float(cap_min), f"stage {stage_id}: {path.name} is not usable: {exc}")
    need = rate_gate_minutes(gate, rate, reset)
    if need > float(cap_min) + 1e-9:
        return RateGateResult(False, need, float(cap_min),
                              f"stage {stage_id}: at the measured {rate:.3f} steps/s, reset {reset:.1f} s, the planned "
                              f"{gate['episodes']} episodes x {gate['max_steps']} steps need {need:.1f} min, more than "
                              f"its cap of {float(cap_min):.1f} min")
    return RateGateResult(True, need, float(cap_min), f"stage {stage_id}: need {need:.1f} min <= cap {float(cap_min):.1f} min")


def load_bench(path: Path) -> Optional[Dict[str, Any]]:
    """Read a bench file if present (for display only; the gate uses :func:`check_rate_gate`)."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def host_load() -> Dict[str, Any]:
    """Conditions recorded with a measurement (contention check): 1-minute load and CPU count. Read-only."""
    try:
        load1 = os.getloadavg()[0]
    except (OSError, AttributeError):  # pragma: no cover - not on this platform
        load1 = None
    return {"loadavg_1min": None if load1 is None else round(load1, 2), "cpu_count": os.cpu_count()}
