"""Cumulative GPU-hour pool for the P6 bundle. Standard library only (no torch, no CUDA).

Why a new pool and not ``training.p3_budget_ledger.BudgetLedger``: that ledger accepts only the segment kinds
smoke/train/evaluate and scans P3's ``outputs/*/budget`` tree. The P6 bundle has more stage kinds, and the rule here is
different: a stage RESERVES its full cap before it starts, and settles to the measured wall time afterwards.

Accounting (fail-closed)
------------------------
* ``reserve(stage, cap_s)`` is refused (``BudgetRefused``) when ``spent + cap_s > cap``. The reservation is
  ``stage cap + kill grace`` because the stage runs under ``timeout --kill-after``.
* ``settle(entry, actual_s)`` replaces the reservation with the measured wall time of the stage (charged = actual).
* A process that dies between reserve and settle leaves the entry RESERVED. The next run marks it CRASHED and keeps
  the FULL reservation charged (conservative; never under-counts).
* ``spent`` = sum of DONE/CRASHED charged seconds + RESERVED reservations.
* The pool is keyed by an approval id (sha256 over the approval files of the plan's scopes). A renewed approval is a new
  pool. A fresh run under the same approval reads the SAME pool file, so it gets no fresh budget.
* One runner at a time: a lock file (O_EXCL) guards the pool. A stale lock is refused with a message (the operator
  removes it after checking that nothing is running). Two runners are never detected any other way.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

__all__ = [
    "POOL_SCHEMA",
    "KILL_GRACE_S",
    "PoolError",
    "BudgetRefused",
    "Pool",
    "effective_cap_h",
]

POOL_SCHEMA = "p6_gpu_pool/1"
KILL_GRACE_S = 60.0


class PoolError(RuntimeError):
    """The pool file is unreadable, belongs to another approval, or is locked by another runner."""


class BudgetRefused(PoolError):
    """A reservation does not fit in the remaining pool. Nothing was started."""


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def effective_cap_h(plan_cap_h: float, approval_max_h: Optional[float]) -> float:
    """``min(plan cap, approval max_gpu_hours)``. The approval can only lower the plan cap, never raise it."""
    if not float(plan_cap_h) > 0:
        raise PoolError("plan cap_gpu_h must be > 0")
    if approval_max_h is None:
        raise PoolError("no approval max_gpu_hours: nothing may run without an approval")
    if not float(approval_max_h) > 0:
        raise PoolError("approval max_gpu_hours must be > 0")
    return min(float(plan_cap_h), float(approval_max_h))


class Pool:
    """One pool file (``<pool_dir>/pool_<approval12>.json``) plus its lock file."""

    def __init__(self, path: Path, data: Dict[str, Any]) -> None:
        self.path = Path(path)
        self.data = data
        self._lock_path = self.path.with_suffix(".lock")
        self._locked = False

    # ------------------------------------------------------------ lifecycle
    @classmethod
    def open(cls, path: Path, *, approval_id: str, cap_h: float, plan_sha256: str) -> "Pool":
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise PoolError(f"pool file unreadable: {path} ({type(exc).__name__})") from exc
            if data.get("schema") != POOL_SCHEMA:
                raise PoolError(f"pool schema {data.get('schema')!r} != {POOL_SCHEMA!r}")
            if data.get("approval_id") != approval_id:
                raise PoolError("pool file belongs to another approval (a renewal is a new pool; see runbook)")
            if abs(float(data.get("cap_s", -1)) - float(cap_h) * 3600.0) > 1e-6:
                raise PoolError(f"pool cap {data.get('cap_s')} s differs from the effective cap {cap_h * 3600:.1f} s; "
                                "a cap change needs a new approval (new pool)")
            if data.get("plan_sha256") != plan_sha256:
                # A changed plan keeps the same pool (same approval) but must be re-approved: refuse.
                raise PoolError("the run plan changed since this pool was created; re-approve (new approval id)")
        else:
            data = {"schema": POOL_SCHEMA, "approval_id": approval_id, "cap_s": round(float(cap_h) * 3600.0, 3),
                    "cap_h": float(cap_h), "plan_sha256": plan_sha256, "created_utc": _utc(), "entries": []}
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp, path)
        return cls(path, data)

    def acquire_lock(self) -> None:
        try:
            fd = os.open(str(self._lock_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError as exc:
            raise PoolError(f"pool lock exists: {self._lock_path}. Another runner may be active. Check with ps, then "
                            "remove the lock file yourself. Nothing was started.") from exc
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(f"pid={os.getpid()} started={_utc()}\n")
        self._locked = True

    def release_lock(self) -> None:
        if self._locked and self._lock_path.exists():
            self._lock_path.unlink()
        self._locked = False

    def flush(self) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    # ------------------------------------------------------------ accounting
    @property
    def cap_s(self) -> float:
        return float(self.data["cap_s"])

    def spent_s(self) -> float:
        total = 0.0
        for e in self.data["entries"]:
            if e["status"] == "RESERVED":
                total += float(e["reserved_s"])
            elif e["status"] in ("DONE", "CRASHED"):
                total += float(e["charged_s"])
        return round(total, 3)

    def remaining_s(self) -> float:
        return round(self.cap_s - self.spent_s(), 3)

    def mark_crashed_reservations(self) -> List[int]:
        """Entries still RESERVED belong to a dead runner: keep their full reservation charged, mark CRASHED."""
        changed = []
        for i, e in enumerate(self.data["entries"]):
            if e["status"] == "RESERVED":
                e.update({"status": "CRASHED", "charged_s": float(e["reserved_s"]), "t_end": _utc(),
                          "note": "runner died before settle; full reservation kept (conservative)"})
                changed.append(i)
        if changed:
            self.flush()
        return changed

    def reserve(self, stage_id: str, stage_cap_s: float, *, run_dir: str) -> int:
        reserved = float(stage_cap_s) + KILL_GRACE_S
        if self.spent_s() + reserved > self.cap_s + 1e-6:
            raise BudgetRefused(
                f"stage {stage_id!r} needs {reserved:.0f} s (cap + grace) but only {self.remaining_s():.0f} s of the "
                f"{self.cap_s:.0f} s pool remain. The stage was NOT started.")
        self.data["entries"].append({"stage": stage_id, "status": "RESERVED", "reserved_s": reserved,
                                     "charged_s": None, "actual_s": None, "t_start": _utc(), "t_end": None,
                                     "run_dir": run_dir})
        self.flush()
        return len(self.data["entries"]) - 1

    def settle(self, index: int, actual_s: float) -> None:
        e = self.data["entries"][index]
        if e["status"] != "RESERVED":
            raise PoolError(f"entry {index} is {e['status']}, not RESERVED")
        e.update({"status": "DONE", "charged_s": round(float(actual_s), 3), "actual_s": round(float(actual_s), 3),
                  "t_end": _utc()})
        self.flush()

    def done_stage_ids(self, run_dir: str) -> set:
        return {e["stage"] for e in self.data["entries"] if e["status"] == "DONE" and e.get("run_dir") == run_dir}

    def summary(self) -> Dict[str, Any]:
        return {"cap_h": round(self.cap_s / 3600.0, 4), "spent_h": round(self.spent_s() / 3600.0, 4),
                "remaining_h": round(self.remaining_s() / 3600.0, 4), "entries": len(self.data["entries"])}
