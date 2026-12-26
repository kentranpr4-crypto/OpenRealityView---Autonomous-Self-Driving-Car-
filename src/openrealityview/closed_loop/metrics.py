"""Aggregation and bootstrap statistics for closed-loop episode records. Pure numpy, no simulator import.

Conventions
-----------
* A seeded percentile bootstrap over EPISODES: resample episodes with replacement, ``n_resamples`` times, take the
  percentile interval. Given the same ``seed`` and the same inputs the result is bit-identical.
* Episodes with termination ``error`` or ``wall_timeout`` are EXCLUDED from every metric and counted separately
  (``n_error``, ``n_wall_timeout``). They are not silently counted as failures or as successes.
* The paired comparison joins two policies on the SAME map seed (both valid) and bootstraps the per-seed difference
  ``b - a``. Identical per-seed values therefore give a difference interval of exactly ``[0, 0]``.
* With few episodes the intervals are wide and say so. ``n`` is always reported next to every interval.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

__all__ = [
    "DEFAULT_RESAMPLES",
    "DEFAULT_SEED",
    "DEFAULT_CONFIDENCE",
    "EXCLUDED_TERMINATIONS",
    "BINARY_METRICS",
    "CONTINUOUS_METRICS",
    "bootstrap_ci",
    "paired_bootstrap_diff",
    "percentiles",
    "valid_episodes",
    "summarize_policy",
    "paired_comparison",
]

DEFAULT_RESAMPLES = 2000
DEFAULT_SEED = 0
DEFAULT_CONFIDENCE = 0.95
EXCLUDED_TERMINATIONS = frozenset({"error", "wall_timeout"})
BINARY_METRICS = ("success", "collision", "offroad")
CONTINUOUS_METRICS = ("route_completion", "distance_m", "mean_abs_dsteer")

#: Per-episode field that feeds each metric. ``success``/``collision``/``offroad`` are 0/1 floats.
_METRIC_FIELD = {
    "success": "success",
    "collision": "collision",
    "offroad": "offroad",
    "route_completion": "route_completion",
    "distance_m": "distance_m",
    "mean_abs_dsteer": "mean_abs_dsteer",
}

_METHOD = "percentile bootstrap over episodes (resample with replacement)"


def _as_1d_finite(values: Iterable[Any]) -> np.ndarray:
    arr = np.asarray(list(values), dtype=float).reshape(-1)
    if arr.size and not np.all(np.isfinite(arr)):
        raise ValueError("bootstrap values must be finite")
    return arr


def bootstrap_ci(values: Iterable[Any], *, n_resamples: int = DEFAULT_RESAMPLES, seed: int = DEFAULT_SEED,
                 confidence: float = DEFAULT_CONFIDENCE) -> Dict[str, Any]:
    """Mean of ``values`` with a seeded percentile bootstrap interval.

    Returns ``{estimate, ci_lo, ci_hi, n, n_resamples, seed, confidence, method}``. For ``n == 0`` the estimate and
    interval are ``None``. For ``n == 1`` the interval collapses to the single value (degenerate, flagged).
    """
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be in (0, 1)")
    if int(n_resamples) < 1:
        raise ValueError("n_resamples must be >= 1")
    a = _as_1d_finite(values)
    n = int(a.size)
    out: Dict[str, Any] = {
        "estimate": None, "ci_lo": None, "ci_hi": None, "n": n, "n_resamples": int(n_resamples),
        "seed": int(seed), "confidence": float(confidence), "method": _METHOD,
    }
    if n == 0:
        return out
    out["estimate"] = float(a.mean())
    if n == 1:
        out.update(ci_lo=float(a[0]), ci_hi=float(a[0]), degenerate="n=1: interval is the single value")
        return out
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    means = a[idx].mean(axis=1)
    alpha = (1.0 - float(confidence)) / 2.0
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    out.update(ci_lo=float(lo), ci_hi=float(hi))
    return out


def paired_bootstrap_diff(values_a: Iterable[Any], values_b: Iterable[Any], *, n_resamples: int = DEFAULT_RESAMPLES,
                          seed: int = DEFAULT_SEED, confidence: float = DEFAULT_CONFIDENCE) -> Dict[str, Any]:
    """Bootstrap of the per-seed difference ``b - a`` (``a`` and ``b`` aligned by seed, same length).

    Identical arrays give ``estimate == 0`` and interval ``[0, 0]``.
    """
    a = _as_1d_finite(values_a)
    b = _as_1d_finite(values_b)
    if a.shape != b.shape:
        raise ValueError(f"paired arrays must have the same length, got {a.size} and {b.size}")
    res = bootstrap_ci(b - a, n_resamples=n_resamples, seed=seed, confidence=confidence)
    res["definition"] = "b - a per paired seed"
    res["n_pairs"] = res.pop("n")
    return res


def percentiles(values: Iterable[Any], qs: Sequence[float] = (50.0, 95.0)) -> Dict[str, Optional[float]]:
    a = _as_1d_finite(values)
    if a.size == 0:
        return {f"p{int(q)}": None for q in qs}
    return {f"p{int(q)}": float(np.percentile(a, q)) for q in qs}


def valid_episodes(episodes: Iterable[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    return [e for e in episodes if e.get("termination") not in EXCLUDED_TERMINATIONS]


def _metric_values(valid: Sequence[Mapping[str, Any]], metric: str) -> List[float]:
    field = _METRIC_FIELD[metric]
    out: List[float] = []
    for e in valid:
        v = e.get(field)
        if v is None:  # e.g. mean_abs_dsteer is undefined for a one-step episode: skipped, not zero
            continue
        out.append(float(v))
    return out


def summarize_policy(episodes: Sequence[Mapping[str, Any]], *, n_resamples: int = DEFAULT_RESAMPLES,
                     seed: int = DEFAULT_SEED, confidence: float = DEFAULT_CONFIDENCE) -> Dict[str, Any]:
    """Per-policy summary with bootstrap intervals (episodes already filtered to one policy and split)."""
    valid = valid_episodes(episodes)
    term_counts: Dict[str, int] = {}
    for e in episodes:
        t = str(e.get("termination"))
        term_counts[t] = term_counts.get(t, 0) + 1
    step_lat: List[float] = []
    for e in valid:
        step_lat.extend(float(x) for x in (e.get("latency_ms") or []))
    metrics: Dict[str, Any] = {}
    for m in BINARY_METRICS + CONTINUOUS_METRICS:
        key = "rate" if m in BINARY_METRICS else "mean"
        boot = bootstrap_ci(_metric_values(valid, m), n_resamples=n_resamples, seed=seed, confidence=confidence)
        metrics[m] = {key: boot.pop("estimate"), "ci_lo": boot.pop("ci_lo"), "ci_hi": boot.pop("ci_hi"),
                      **{k: v for k, v in boot.items() if k in ("n", "degenerate")}}
    return {
        "n_episodes": len(episodes),
        "n_valid": len(valid),
        "n_error": int(term_counts.get("error", 0)),
        "n_wall_timeout": int(term_counts.get("wall_timeout", 0)),
        "termination_counts": dict(sorted(term_counts.items())),
        "metrics": metrics,
        "policy_latency_ms": {**percentiles(step_lat, (50.0, 95.0)), "n_steps": len(step_lat)},
    }


def paired_comparison(valid_a: Mapping[int, Mapping[str, Any]], valid_b: Mapping[int, Mapping[str, Any]], *,
                      name_a: str, name_b: str, n_resamples: int = DEFAULT_RESAMPLES,
                      seed: int = DEFAULT_SEED, confidence: float = DEFAULT_CONFIDENCE) -> Dict[str, Any]:
    """Paired difference ``b - a`` on the map seeds present in BOTH (valid episodes only).

    ``valid_a`` / ``valid_b`` map seed -> episode record. Seeds present in only one are listed, not used.
    """
    # Defensive: error/wall_timeout episodes never enter a pairing, whatever the caller passed.
    valid_a = {s: e for s, e in valid_a.items() if e.get("termination") not in EXCLUDED_TERMINATIONS}
    valid_b = {s: e for s, e in valid_b.items() if e.get("termination") not in EXCLUDED_TERMINATIONS}
    common = sorted(set(valid_a) & set(valid_b))
    only_a = sorted(set(valid_a) - set(valid_b))
    only_b = sorted(set(valid_b) - set(valid_a))
    out: Dict[str, Any] = {
        "a": name_a, "b": name_b, "definition": f"{name_b} - {name_a} (paired by map seed)",
        "n_pairs": len(common), "seeds_only_in_a": only_a, "seeds_only_in_b": only_b, "metrics": {},
    }
    for m in BINARY_METRICS + CONTINUOUS_METRICS:
        field = _METRIC_FIELD[m]
        xa, xb = [], []
        for s in common:
            va, vb = valid_a[s].get(field), valid_b[s].get(field)
            if va is None or vb is None:
                continue
            xa.append(float(va))
            xb.append(float(vb))
        res = paired_bootstrap_diff(xa, xb, n_resamples=n_resamples, seed=seed, confidence=confidence)
        out["metrics"][m] = {"diff": res["estimate"], "ci_lo": res["ci_lo"], "ci_hi": res["ci_hi"],
                             "n_pairs": res["n_pairs"]}
    return out

