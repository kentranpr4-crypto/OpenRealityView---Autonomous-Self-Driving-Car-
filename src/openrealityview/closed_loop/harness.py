"""Closed-loop evaluation harness: runs one policy on a list of map seeds, writes one JSON per episode, and summarises.

The harness talks to the environment through this API only (``P6MetaDriveEnv`` or a fake with the same shape):

* ``reset(seed) -> observation`` (observation has ``frame_id``, ``images``, ``nav``)
* ``step(action) -> (observation, supervision, done, info)``  (``supervision`` is used ONLY for metrics)
* ``expert_action() -> (2,)``  (privileged; called only when the policy is privileged)
* ``close()``

Each policy receives :class:`~openrealityview.closed_loop.policies.PolicyInputs` built from the observation, never the
supervision object. Errors are caught per episode (termination ``error``); the env is closed and rebuilt after an
error. A wall-time guard (``max_wall_s``) is checked between control steps; it cannot interrupt one long step (the
CLI wraps the whole process in ``timeout`` for that).
"""

from __future__ import annotations

import json
import os
import socket
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..datasets.p6_schema import validate_action
from .config import canonical_sha256, git_provenance
from .render import RenderRefused, gl_renderer_of, is_software_renderer
from .metrics import (
    DEFAULT_CONFIDENCE,
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    EXCLUDED_TERMINATIONS,
    paired_comparison,
    percentiles,
    summarize_policy,
    valid_episodes,
)
from .policies import make_policy_inputs

__all__ = [
    "EPISODE_SCHEMA",
    "SUMMARY_SCHEMA",
    "TERMINATIONS",
    "ConflictError",
    "run_key",
    "episode_path",
    "run_episode",
    "run_suite",
    "load_episodes",
    "build_summary",
]

EPISODE_SCHEMA = "p6-closed-loop-episode/1"
SUMMARY_SCHEMA = "p6-closed-loop-summary/1"
TERMINATIONS = ("arrive_dest", "crash_vehicle", "crash_object", "out_of_road", "max_steps", "wall_timeout", "error")
_MAX_ERROR_CHARS = 500


class ConflictError(RuntimeError):
    """An output directory holds episodes produced under a different configuration (or without --resume)."""


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_key(*, policy: str, split: str, checkpoint_sha256: Optional[str], env_config_hash: str, max_steps: int,
            render: bool, wm_profile: Optional[str], untrained: bool,
            planner_overrides: Optional[Mapping[str, Any]] = None) -> str:
    """Identity of one configuration. Seeds are NOT part of it: every seed of a run shares one key.

    ``planner_overrides`` enter the key only when non-empty, so keys of runs without overrides are unchanged."""
    payload: Dict[str, Any] = {
        "policy": policy, "split": split, "checkpoint_sha256": checkpoint_sha256, "env_config_hash": env_config_hash,
        "max_steps": int(max_steps), "render": bool(render), "wm_profile": wm_profile, "untrained": bool(untrained),
    }
    if planner_overrides:
        payload["planner_overrides"] = {str(k): planner_overrides[k] for k in sorted(planner_overrides)}
    return canonical_sha256(payload)


def episode_path(out_dir: Path, split: str, seed: int, policy: str) -> Path:
    return Path(out_dir) / "episodes" / f"{split}_{int(seed)}_{policy}.json"


def _termination_from_supervision(sup: Any) -> str:
    # Same priority as P6MetaDriveEnv._terminal_reason: crash_vehicle, crash_object, out_of_road, arrive_dest.
    if bool(sup.crash_vehicle):
        return "crash_vehicle"
    if bool(sup.crash_object):
        return "crash_object"
    if bool(sup.out_of_road):
        return "out_of_road"
    if bool(sup.arrive_dest):
        return "arrive_dest"
    return "max_steps"


def _base_record(policy: Any, seed: int, split: str, meta: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "schema": EPISODE_SCHEMA,
        "seed": int(seed),
        "split": split,
        "policy": str(policy.name),
        "label": meta.get("label"),
        "privileged": bool(getattr(policy, "privileged", False)),
        "uses_images": bool(getattr(policy, "uses_images", False)),
        "untrained": bool(meta.get("untrained", False)),
        "checkpoint": meta.get("checkpoint"),
        "checkpoint_sha256": meta.get("checkpoint_sha256"),
        "wm_profile": meta.get("wm_profile"),
        "run_key": meta.get("run_key"),
        "env_config": meta.get("env_config"),
        "env_config_hash": meta.get("env_config_hash"),
        "render": bool(meta.get("render", False)),
        "render_backend": meta.get("render_backend"),
        "hardware_egl_vendor": meta.get("hardware_egl_vendor"),  # None = the simulator's default
        "require_renderer_regex": meta.get("require_renderer_regex"),
        "planner_overrides": dict(meta.get("planner_overrides") or {}),
        "gl_renderer": None,  # filled after the first reset from the env (what the GL context actually reported)
        "max_steps": int(meta.get("max_steps", 0)),
        "max_wall_s": meta.get("max_wall_s"),
        "git": meta.get("git"),
        "host": socket.gethostname(),
        "created_utc": _utc(),
    }


def run_episode(env: Any, policy: Any, *, seed: int, split: str, max_steps: int, meta: Mapping[str, Any],
                max_wall_s: Optional[float] = None, store_steps: bool = True,
                clock: Callable[[], float] = time.perf_counter,
                progress: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """Run one episode and return its record. Never raises for episode-level problems (they become ``error``).

    ``progress`` (optional) receives one line after the reset and one per control step, so a stalled rendered run can be
    located from its log (reset versus steps)."""
    rec = _base_record(policy, seed, split, meta)
    t_ep = clock()
    steps: List[Dict[str, Any]] = []
    latencies: List[float] = []
    actions: List[np.ndarray] = []
    distance = 0.0
    sim_s = 0.0
    policy_s = 0.0
    reset_s = 0.0
    termination: Optional[str] = None
    error: Optional[str] = None
    last_sup: Any = None
    last_info: Mapping[str, Any] = {}
    try:
        t0 = clock()
        obs = env.reset(int(seed))
        reset_s = clock() - t0
        rec["gl_renderer"] = gl_renderer_of(env)
        rec["renderer_mismatch"] = getattr(env, "renderer_mismatch", None)
        if meta.get("render_backend") == "hardware" and is_software_renderer(rec["gl_renderer"]):
            # a hardware claim must never be backed by llvmpipe: this ends the RUN (exit 23), not one episode
            raise RenderRefused(rec["gl_renderer"])
        sim_s += reset_s
        if progress is not None:
            progress(f"[closed-loop] {split} seed={seed} reset done in {reset_s:.2f} s")
        policy.reset(episode_seed=int(seed))
        for t in range(int(max_steps)):
            if max_wall_s is not None and (clock() - t_ep) > float(max_wall_s):
                termination = "wall_timeout"
                break
            inputs = make_policy_inputs(obs)  # the policy's only input path
            t1 = clock()
            action, pinfo = policy.act(inputs)
            dt_ms = (clock() - t1) * 1000.0
            policy_s += dt_ms / 1000.0
            a = validate_action(action)
            t2 = clock()
            obs, sup, done, info = env.step(a)
            sim_s += clock() - t2
            # supervision and info are read here for METRICS only; they are not returned to the policy
            actions.append(a)
            latencies.append(round(dt_ms, 3))
            distance += float(sup.progress_m)
            last_sup, last_info = sup, info
            step_rec: Dict[str, Any] = {
                "t": t, "action": [float(a[0]), float(a[1])], "latency_ms": round(dt_ms, 3),
                "route_completion": float(sup.route_completion), "progress_m": float(sup.progress_m),
            }
            if pinfo:
                step_rec["policy_info"] = pinfo
            steps.append(step_rec)
            if progress is not None:
                progress(f"[closed-loop] {split} seed={seed} t={t} sim_ms={(clock() - t2) * 1000.0:.1f} "
                         f"policy_ms={dt_ms:.1f} rc={float(sup.route_completion):.3f} done={bool(done)}")
            if done:
                termination = _termination_from_supervision(sup)
                break
        if termination is None:
            termination = "max_steps"
    except RenderRefused:
        raise  # not an episode problem: the run stops (the CLI exits 23)
    except Exception as exc:  # per-episode isolation: record and continue with the next seed
        termination = "error"
        error = f"{type(exc).__name__}: {str(exc)[:_MAX_ERROR_CHARS]}"

    if last_sup is not None:
        rc = float(last_sup.route_completion)
        collision = bool(last_sup.crash_vehicle or last_sup.crash_object)
        offroad = bool(last_sup.out_of_road)
        success = bool(last_sup.arrive_dest)
    else:
        rc, collision, offroad, success = 0.0, False, False, False
    if len(actions) >= 2:
        dsteer: Optional[float] = float(np.mean(np.abs(np.diff([float(a[0]) for a in actions]))))
    else:
        dsteer = None
    pct = percentiles(latencies, (50.0, 95.0))
    rec.update({
        "steps": len(actions),
        "termination": termination,
        "error": error,
        "route_completion": rc,
        "collision": collision,
        "offroad": offroad,
        "success": success,
        "distance_m": distance,
        "mean_abs_dsteer": dsteer,
        "latency_ms": latencies,
        "latency_ms_p50": pct["p50"],
        "latency_ms_p95": pct["p95"],
        "policy_wall_s": round(policy_s, 4),
        "sim_wall_s": round(sim_s, 4),
        "reset_s": round(reset_s, 4),
        "episode_wall_s": round(clock() - t_ep, 4),
        "env_terminal_reason": last_info.get("terminal_reason") if isinstance(last_info, Mapping) else None,
    })
    if store_steps:
        rec["per_step"] = steps
    return rec


def _error_record(policy: Any, seed: int, split: str, meta: Mapping[str, Any], message: str) -> Dict[str, Any]:
    rec = _base_record(policy, seed, split, meta)
    rec.update({
        "steps": 0, "termination": "error", "error": message[:_MAX_ERROR_CHARS], "route_completion": 0.0,
        "collision": False, "offroad": False, "success": False, "distance_m": 0.0, "mean_abs_dsteer": None,
        "latency_ms": [], "latency_ms_p50": None, "latency_ms_p95": None, "policy_wall_s": 0.0, "sim_wall_s": 0.0,
        "reset_s": 0.0, "episode_wall_s": 0.0, "env_terminal_reason": None,
    })
    return rec


def _write_json_atomic(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConflictError(f"{path} is not a JSON object")
    return data


def _close_quietly(env: Any, log: Callable[[str], None]) -> None:
    try:
        env.close()
    except Exception as exc:  # close must never mask the episode result
        log(f"[closed-loop] WARN env.close() raised {type(exc).__name__}: {str(exc)[:200]}")


def run_suite(*, env_factory: Callable[[], Any], policy: Any, seeds: Sequence[int], split: str, out_dir: Path,
              max_steps: int, meta: Mapping[str, Any], max_wall_s: Optional[float] = None, store_steps: bool = True,
              resume: bool = False, retry_errors: bool = False, fresh_env: bool = False,
              log: Callable[[str], None] = print) -> Dict[str, int]:
    """Run ``policy`` on ``seeds``; one JSON per episode under ``out_dir/episodes``. Always closes the env.

    Existing episode files are checked UP FRONT: a file with a different run key raises :class:`ConflictError`; an
    existing file without ``resume`` raises too (nothing is overwritten silently). With ``resume``, finished
    episodes are skipped; ``retry_errors`` also re-runs episodes whose termination was ``error``.
    ``fresh_env`` closes the env after EVERY episode, so each reset builds a new MetaDrive engine: an engine carries
    state from one episode to the next, which makes an episode depend on the ones before it. The policy stays loaded.
    """
    out_dir = Path(out_dir)
    paths = {int(s): episode_path(out_dir, split, int(s), policy.name) for s in seeds}
    skip: set = set()
    for seed, path in paths.items():
        if not path.exists():
            continue
        prev = _read_json(path)
        if prev.get("run_key") != meta.get("run_key"):
            raise ConflictError(f"{path} was written by a different configuration (run key differs); use a new --out")
        if not resume:
            raise ConflictError(f"{path} exists: pass --resume to skip finished episodes, or use a new --out")
        if retry_errors and prev.get("termination") == "error":
            continue
        skip.add(seed)

    stats = {"ran": 0, "skipped": len(skip), "errors": 0}
    env: Any = None
    try:
        for seed in seeds:
            seed = int(seed)
            if seed in skip:
                log(f"[closed-loop] skip (finished) {split} seed={seed} policy={policy.name}")
                continue
            if env is None:
                try:
                    env = env_factory()
                    if getattr(policy, "privileged", False):
                        policy.bind_privileged(env.expert_action)
                except Exception as exc:
                    env = None
                    rec = _error_record(policy, seed, split, meta,
                                        f"env construction failed: {type(exc).__name__}: {exc}")
                    _write_json_atomic(paths[seed], rec)
                    stats["errors"] += 1
                    stats["ran"] += 1
                    log(f"[closed-loop] ERROR seed={seed}: env construction failed ({type(exc).__name__})")
                    continue
            rec = run_episode(env, policy, seed=seed, split=split, max_steps=max_steps, meta=meta,
                              max_wall_s=max_wall_s, store_steps=store_steps, progress=log)
            if rec["termination"] == "error":
                stats["errors"] += 1
                _close_quietly(env, log)  # rebuild the engine for the next seed
                env = None
            elif fresh_env:
                _close_quietly(env, log)
                env = None
            _write_json_atomic(paths[seed], rec)
            stats["ran"] += 1
            log(f"[closed-loop] seed={seed} policy={policy.name} termination={rec['termination']} "
                f"steps={rec['steps']} rc={rec['route_completion']:.3f} sim_s={rec['sim_wall_s']:.1f} "
                f"policy_s={rec['policy_wall_s']:.2f}")
    finally:
        if env is not None:
            _close_quietly(env, log)
    return stats


def load_episodes(out_dir: Path) -> List[Dict[str, Any]]:
    ep_dir = Path(out_dir) / "episodes"
    if not ep_dir.is_dir():
        return []
    out = []
    for p in sorted(ep_dir.glob("*.json")):
        rec = _read_json(p)
        if rec.get("schema") != EPISODE_SCHEMA:
            raise ConflictError(f"{p}: unexpected schema {rec.get('schema')!r}")
        out.append(rec)
    return out


def _group_key(rec: Mapping[str, Any]) -> Tuple[str, str, str]:
    return str(rec["split"]), str(rec["policy"]), str(rec.get("run_key"))


def _timing(eps: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    steps = sum(int(e.get("steps") or 0) for e in eps)
    sim = sum(float(e.get("sim_wall_s") or 0.0) for e in eps)
    pol = sum(float(e.get("policy_wall_s") or 0.0) for e in eps)
    resets = [float(e.get("reset_s") or 0.0) for e in eps if e.get("reset_s")]
    return {
        "episodes_timed": len(eps),
        "steps": steps,
        "sim_ms_per_step": round(1000.0 * sim / steps, 3) if steps else None,
        "policy_ms_per_step": round(1000.0 * pol / steps, 3) if steps else None,
        "reset_s_mean": round(float(np.mean(resets)), 3) if resets else None,
        "reset_s_max": round(float(np.max(resets)), 3) if resets else None,
        "note": "sim time includes rendering when render=true; policy time is the act() call only",
    }


def build_summary(episodes: Sequence[Mapping[str, Any]], *, label: str, out_dir: str,
                  comparisons: Sequence[Sequence[str]] = (), n_resamples: int = DEFAULT_RESAMPLES,
                  seed: int = DEFAULT_SEED, confidence: float = DEFAULT_CONFIDENCE,
                  provenance: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Summary JSON over all episodes of one output directory: per split, per (policy, run key) group, and paired
    comparisons on shared seeds. Groups of one policy name with several run keys get the run-key suffix."""
    by_group: Dict[Tuple[str, str, str], List[Mapping[str, Any]]] = {}
    for rec in episodes:
        by_group.setdefault(_group_key(rec), []).append(rec)
    splits: Dict[str, Any] = {}
    for split in sorted({k[0] for k in by_group}):
        groups: Dict[str, Any] = {}
        names_count: Dict[str, int] = {}
        for (sp, pol, _rk) in by_group:
            if sp == split:
                names_count[pol] = names_count.get(pol, 0) + 1
        label_of: Dict[Tuple[str, str, str], str] = {}
        for key in sorted(k for k in by_group if k[0] == split):
            _, pol, rk = key
            lab = pol if names_count[pol] == 1 else f"{pol}@{rk[:8]}"
            label_of[key] = lab
            eps = sorted(by_group[key], key=lambda e: int(e["seed"]))
            first = eps[0]
            summ = summarize_policy(eps, n_resamples=n_resamples, seed=seed, confidence=confidence)
            summ.update({
                "policy": pol,
                "run_key": rk,
                "checkpoint": first.get("checkpoint"),
                "checkpoint_sha256": first.get("checkpoint_sha256"),
                "untrained": bool(first.get("untrained")),
                "privileged": bool(first.get("privileged")),
                "render": bool(first.get("render")),
                "label": first.get("label"),
                "env_config_hash": first.get("env_config_hash"),
                "max_steps": first.get("max_steps"),
                "seeds": [int(e["seed"]) for e in eps],
                "timing": _timing(eps),
            })
            groups[lab] = summ
        warnings: List[str] = []
        comps: List[Dict[str, Any]] = []
        for a_name, b_name in comparisons:
            a_keys = [k for k in label_of if k[1] == a_name]
            b_keys = [k for k in label_of if k[1] == b_name]
            if not a_keys and not b_keys:
                continue  # neither policy of this pair was run in this split: nothing to say
            if len(a_keys) != 1 or len(b_keys) != 1:
                warnings.append(f"comparison {a_name} vs {b_name}: needs exactly one run of each in split {split} "
                                f"(found {len(a_keys)} and {len(b_keys)})")
                continue
            ka, kb = a_keys[0], b_keys[0]
            ea = {int(e["seed"]): e for e in valid_episodes(by_group[ka])}
            eb = {int(e["seed"]): e for e in valid_episodes(by_group[kb])}
            comp = paired_comparison(ea, eb, name_a=label_of[ka], name_b=label_of[kb], n_resamples=n_resamples,
                                     seed=seed, confidence=confidence)
            ra, rb = groups[label_of[ka]], groups[label_of[kb]]
            if ra.get("label") != rb.get("label"):
                warnings.append(f"{label_of[ka]} and {label_of[kb]} carry different labels "
                                f"({ra.get('label')!r} vs {rb.get('label')!r}): do not compare them as results")
            if ra.get("render") != rb.get("render") or ra.get("max_steps") != rb.get("max_steps"):
                warnings.append(f"{label_of[ka]} and {label_of[kb]} differ in render or max_steps")
            comp["label_a"] = ra.get("label")
            comp["label_b"] = rb.get("label")
            comps.append(comp)
        splits[split] = {"groups": groups, "comparisons": comps, "warnings": warnings}
    counts = {"episodes": len(episodes), "excluded_terminations": sorted(EXCLUDED_TERMINATIONS)}
    return {
        "schema": SUMMARY_SCHEMA,
        "label": label,
        "out_dir": out_dir,
        "created_utc": _utc(),
        "bootstrap": {"n_resamples": int(n_resamples), "seed": int(seed), "confidence": float(confidence),
                      "method": "percentile bootstrap over episodes; paired bootstrap of b - a on shared seeds"},
        "counts": counts,
        "splits": splits,
        "provenance": dict(provenance or {}),
    }


def make_meta(*, label: str, policy_info: Mapping[str, Any], policy_name: str, split: str, env_config: Mapping[str, Any],
              max_steps: int, render: bool, wm_profile: Optional[str], max_wall_s: Optional[float],
              repo_root: Path, render_backend: Optional[str] = None,
              planner_overrides: Optional[Mapping[str, Any]] = None, fresh_env: bool = False) -> Dict[str, Any]:
    """Per-run metadata shared by every episode of one CLI invocation (and the run key that guards resume).

    ``render_backend`` is the requested simulator GL backend (None = the simulator's default). It is also inside
    ``env_config`` when set, so it is part of the run key: a software run and a hardware run never resume each other.
    ``planner_overrides`` are the eval-time CEM settings actually applied (inside the run key when non-empty)."""
    env_hash = canonical_sha256(dict(env_config))
    untrained = bool(policy_info.get("untrained", False))
    ck_sha = policy_info.get("checkpoint_sha256")
    overrides = dict(planner_overrides or {})
    key = run_key(policy=policy_name, split=split, checkpoint_sha256=ck_sha, env_config_hash=env_hash,
                  max_steps=max_steps, render=render, wm_profile=wm_profile, untrained=untrained,
                  planner_overrides=overrides)
    if fresh_env:  # episodes of the two engine modes must never be mixed by --resume
        key = canonical_sha256({"run_key": key, "fresh_env_per_episode": True})
    return {
        "fresh_env_per_episode": bool(fresh_env),
        "label": label,
        "untrained": untrained,
        "checkpoint": policy_info.get("checkpoint"),
        "checkpoint_sha256": ck_sha,
        "wm_profile": wm_profile,
        "env_config": dict(env_config),
        "env_config_hash": env_hash,
        "render": bool(render),
        "render_backend": render_backend,
        "hardware_egl_vendor": env_config.get("hardware_egl_vendor"),
        "require_renderer_regex": env_config.get("require_renderer_regex"),
        "planner_overrides": overrides,
        "max_steps": int(max_steps),
        "max_wall_s": max_wall_s,
        "run_key": key,
        "git": git_provenance(repo_root),
    }

