"""Cumulative GPU-time ledger for the P3 release run (``outputs/<run_id>/budget/ledger.json``).

Standard library only (no torch, no CUDA). Used by ``p3_release_run`` for every GPU-using segment: the smoke, each train
segment (one process from start to exit) and the evaluation. Atomic writes (temporary file + os.replace).

ACCOUNTING POLICY (what is charged; decided and documented here, tested in tests/test_p3_full_budget.py)
---------------------------------------------------------------------------------------------------------
1. A SEGMENT is one process invocation of a GPU-using stage (``smoke``, ``train``, ``evaluate``). Its clock starts when
   the stage starts (after argument parsing and the approval gate, before any torch import, device initialisation,
   dataset verification, model build, training, validation, checkpoint writes) and stops when the stage returns (or
   raises). The charged value is the monotonic wall time of that interval, in seconds, rounded to milliseconds.
2. Everything INSIDE a segment is charged: the trainer's own dataset verification (every byte against DATA_LOCK, done
   when the trainer is built), CUDA initialisation, model construction, the host-side data loading while the GPU waits,
   validation passes and checkpoint writes. This is deliberate: a rented or shared GPU is billed for that time, and the
   0.5 h cap is a wall-clock cap. The launcher's stage C (``verify_data.sh``, ``data_verify``) runs BEFORE any segment is
   opened and is therefore NOT charged; it reads the data but starts no GPU work.
3. NOT charged: time between segments (launcher start-up, venv and pip set-up, stage C, the approval prompt, the user's
   reading time), and the time of a crashed process after its last heartbeat (see 5).
4. The trainer's own ``elapsed_s`` (checkpoint field, cumulative train-loop time) is a DIFFERENT quantity and is NOT
   added to the ledger: the ledger never adds checkpoint values, so nothing is counted twice. The trainer uses its
   own ``elapsed_s`` only for its internal checks; the release orchestrator additionally passes a ledger check
   (``budget_check``) to the trainer, which is evaluated after every optimizer step and after every validation pass.
5. Heartbeat and crashes: while a segment is open, its elapsed value is written to the ledger at most every
   HEARTBEAT_MIN_INTERVAL_S seconds (and at every close). If a process dies without closing its segment (SIGKILL,
   power loss), the next invocation closes that segment as RECOVERED and charges
   ``last heartbeat + RECOVERY_SLACK_S`` (a bounded allowance for the time after the last heartbeat). The slack is
   charged once per recovered segment.
6. Spent = sum of closed segments + the elapsed time of the open segment. The check is ``spent > effective cap``.

APPROVAL-WIDE (CUMULATIVE) ACCOUNTING -- P3-G2-FIX D3, the user's requirement
-------------------------------------------------------------------------------
The reviewed GPU-hour budget is CUMULATIVE per approval, not per run. One approval file (one token, one sha256 of the
file bytes) buys one budget; a fresh run, a resumed run and the smoke of a new run all draw on the same pool.

* Every segment records ``approval_sha256`` = sha256 of the approval FILE bytes (never the token). Each ledger records
  its mode (``full`` or ``cpu_mini``).
* ``approval total`` for a segment = the charged seconds of ALL closed or recovered segments, in every
  ``outputs/*/budget/ledger.json`` of this release, whose ``approval_sha256`` equals the current approval AND whose
  ledger mode equals the current mode, plus the elapsed time of the open segment. The current run's own ledger is
  included. Mode is part of the key, so a cpu-mini developer run never consumes the full-mode budget of an approval.
* Before a fresh or resumed run starts a GPU-charged segment, ``assert_can_start`` refuses when the approval total has
  reached the effective cap (``spent >= cap``). The refusal is ``BUDGET_EXHAUSTED`` with exit 8 (see
  :class:`BudgetSpent`). While training, ``check`` uses the same approval total, so the stop happens at the step boundary
  where the shared pool is exceeded.
* RENEWAL: a new approval file (new token, hence a new sha256 of the file) starts a new pool. To raise the cap ABOVE
  0.5 h as well, the config ``budget.max_gpu_hours_cap`` must change (new config sha256; the approval is bound to the
  config sha256, so a new approval is needed anyway). A fresh run under the SAME approval never receives a fresh budget.
* A resume of an exhausted run needs the renewed approval AND the raised config cap (see :meth:`assert_resumable`).
* Limitation: the pool is read from the ledgers on disk when the process starts. Two runs of this release started
  concurrently under one approval are not detected here (the RUN.lock is per run, and the busy-GPU preflight is the
  guard against a second workload on the same GPU).
* Keep for legacy callers: when no ``approval_sha256`` is given (unit tests, tools), the pool is the run's own ledger.

EFFECTIVE CAP
-------------
``effective = min(approval max_gpu_hours, config budget.max_gpu_hours_cap)`` in seconds. The approval comes from the
approval file read by the gate (never edited here). A test-only override (``ORV_DEV_BUDGET_CAP_S``) is accepted by the
orchestrator ONLY in cpu-mini mode and then replaces the config cap (``min(approval, override)``); it is recorded in the
ledger as ``source``. Raising the cap is a config edit (and a renewed approval); see ``assert_resumable``.

EXHAUSTION
----------
On expiry the orchestrator closes the segment, calls :meth:`BudgetLedger.mark_exhausted` (status BUDGET_EXHAUSTED,
the cap in force, the spent value), saves a checkpoint and exits 8. A later resume is refused by
:meth:`BudgetLedger.assert_resumable` unless the new effective cap is strictly greater than the cap that was exhausted
AND the spent value is below it. A renewed cap is recorded in ``cap_history`` (never silently overwritten).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

__all__ = [
    "LEDGER_SCHEMA",
    "RECOVERY_SLACK_S",
    "HEARTBEAT_MIN_INTERVAL_S",
    "LedgerError",
    "LedgerRefused",
    "BudgetSpent",
    "effective_cap",
    "approval_total_s",
    "BudgetLedger",
]

LEDGER_SCHEMA = "p3_budget_ledger/1"
RECOVERY_SLACK_S = 120.0
HEARTBEAT_MIN_INTERVAL_S = 15.0
SEGMENT_KINDS = ("smoke", "train", "evaluate")


class LedgerError(RuntimeError):
    """The ledger file is unreadable, belongs to another run, or is in an impossible state."""


class LedgerRefused(LedgerError):
    """A stage may not start (budget already exhausted, or cap not raised for a resume)."""


class BudgetSpent(LedgerRefused):
    """The approval's cumulative GPU-time pool is exhausted (or the run is BUDGET_EXHAUSTED). The orchestrator maps this
    to exit 8 with status BUDGET_EXHAUSTED: nothing was started, and renewal needs a NEW approval file (and a config
    change to raise the cap)."""


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def effective_cap(approval_max_gpu_hours: Optional[float], config_cap_hours: Optional[float], *,
                  dev_override_s: Optional[float] = None) -> Dict[str, Any]:
    """The cap in force, in seconds, with its components. Pure.

    ``dev_override_s`` (cpu-mini only, enforced by the caller) replaces the config cap; the approval still bounds it.
    """
    if approval_max_gpu_hours is None or not float(approval_max_gpu_hours) > 0:
        raise LedgerError("approval max_gpu_hours must be a positive number")
    approval_s = float(approval_max_gpu_hours) * 3600.0
    if dev_override_s is not None:
        if not float(dev_override_s) > 0:
            raise LedgerError("dev budget override must be positive")
        eff = min(approval_s, float(dev_override_s))
        source = "min(approval max_gpu_hours, ORV_DEV_BUDGET_CAP_S) (cpu-mini developer override)"
        config_s = None
    else:
        if config_cap_hours is None or not float(config_cap_hours) > 0:
            raise LedgerError("config budget.max_gpu_hours_cap must be a positive number")
        config_s = float(config_cap_hours) * 3600.0
        eff = min(approval_s, config_s)
        source = "min(approval max_gpu_hours, config budget.max_gpu_hours_cap)"
    return {
        "approval_max_gpu_hours": float(approval_max_gpu_hours),
        "config_max_gpu_hours_cap": None if config_cap_hours is None else float(config_cap_hours),
        "dev_override_s": None if dev_override_s is None else float(dev_override_s),
        "approval_s": approval_s,
        "config_s": config_s,
        "effective_s": float(eff),
        "effective_h": float(eff) / 3600.0,
        "source": source,
    }


def _segment_s(seg: Dict[str, Any]) -> float:
    return float(seg.get("elapsed_s") or 0.0)


def approval_total_s(outputs_dir: Union[str, Path], approval_sha256: str, mode: str, *,
                     exclude: Optional[Union[str, Path]] = None) -> float:
    """Charged seconds of every CLOSED or RECOVERED segment, in every ``<outputs_dir>/*/budget/ledger.json``, that was
    charged under ``approval_sha256`` in a ledger of ``mode``. ``exclude`` is a ledger path to skip (the current run:
    its own segments are added from memory by :class:`BudgetLedger`).

    FAIL CLOSED: an unreadable or foreign ledger raises :class:`LedgerError`; a pool is never under-counted silently."""
    total = 0.0
    excl = Path(exclude).resolve() if exclude is not None else None
    root = Path(outputs_dir)
    if not root.is_dir():
        return 0.0
    for led_path in sorted(root.glob("*/budget/ledger.json")):
        if excl is not None and led_path.resolve() == excl:
            continue
        try:
            data = json.loads(led_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise LedgerError(f"cannot read budget ledger {led_path.parent.parent.name}/budget/ledger.json "
                              f"({type(exc).__name__}); the approval pool cannot be computed, nothing was started") from exc
        if not isinstance(data, dict) or data.get("schema") != LEDGER_SCHEMA or data.get("mode") != mode:
            continue
        for seg in data.get("segments") or []:
            if seg.get("status") != "OPEN" and seg.get("approval_sha256") == approval_sha256:
                total += _segment_s(seg)
    return round(total, 4)


class BudgetLedger:
    """One ledger per run directory. Construct with :meth:`load_or_create`; then open/close segments."""

    def __init__(self, path: Union[str, Path], data: Dict[str, Any], *,
                 clock: Callable[[], float] = time.monotonic, approval_sha256: Optional[str] = None):
        self.path = Path(path)
        self.data = data
        self.clock = clock
        self.approval_sha256 = approval_sha256
        self.external_s = 0.0          # charged under this approval in OTHER runs' ledgers (see attach_approval_pool)
        self._t0: Optional[float] = None
        self._last_write = float("-inf")

    # ------------------------------------------------------------------ construction and persistence

    @classmethod
    def load_or_create(cls, path: Union[str, Path], *, run_id: str, label: str, mode: str, cap: Dict[str, Any],
                       clock: Callable[[], float] = time.monotonic,
                       approval_sha256: Optional[str] = None) -> "BudgetLedger":
        p = Path(path)
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise LedgerError(f"budget ledger unreadable: {p} ({type(exc).__name__})") from exc
            if data.get("schema") != LEDGER_SCHEMA:
                raise LedgerError(f"budget ledger schema {data.get('schema')!r}, expected {LEDGER_SCHEMA!r}")
            for key, want in (("run_id", run_id), ("label", label), ("mode", mode)):
                if data.get(key) != want:
                    raise LedgerError(f"budget ledger {key} {data.get(key)!r} != {want!r} (another run's ledger)")
            led = cls(p, data, clock=clock, approval_sha256=approval_sha256)
        else:
            data = {"schema": LEDGER_SCHEMA, "run_id": run_id, "label": label, "mode": mode, "status": "OK",
                    "cap": dict(cap), "cap_history": [dict(cap, set_utc=_utc(), reason="initial")],
                    "segments": [], "exhausted": None, "updated_utc": _utc(),
                    "accounting_policy": "approval-wide pool, see openrealityview.training.p3_budget_ledger"}
            led = cls(p, data, clock=clock, approval_sha256=approval_sha256)
            led.flush()
        return led

    def flush(self, *, force: bool = True) -> None:
        self.data["updated_utc"] = _utc()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)
        self._last_write = self.clock()

    def attach_approval_pool(self, outputs_dir: Union[str, Path]) -> float:
        """Read the seconds already charged under this approval and mode in OTHER runs. Call once per process, after
        :meth:`recover_open_segments` (so a crashed segment of this run is closed). Returns the value added."""
        if self.approval_sha256 is None:
            self.external_s = 0.0
            return 0.0
        self.external_s = approval_total_s(outputs_dir, self.approval_sha256, self.data["mode"], exclude=self.path)
        return self.external_s

    # ------------------------------------------------------------------ segments

    def open_segment(self, kind: str, *, stage: str, pid: int) -> int:
        if kind not in SEGMENT_KINDS:
            raise LedgerError(f"unknown segment kind {kind!r}")
        if any(s["status"] == "OPEN" for s in self.data["segments"]):
            raise LedgerError("an open segment exists in the ledger: recover it first (a previous process died)")
        idx = len(self.data["segments"])
        self._t0 = self.clock()
        self.data["segments"].append({"index": idx, "kind": kind, "stage": stage, "pid": int(pid), "status": "OPEN",
                                      "start_utc": _utc(), "end_utc": None, "elapsed_s": 0.0, "heartbeat_s": 0.0,
                                      "outcome": None, "approval_sha256": self.approval_sha256})
        self.flush()
        return idx

    def _open(self) -> Optional[Dict[str, Any]]:
        for s in self.data["segments"]:
            if s["status"] == "OPEN":
                return s
        return None

    def current_segment_elapsed(self) -> float:
        return float(self.clock() - self._t0) if self._t0 is not None else 0.0

    def heartbeat(self) -> None:
        seg = self._open()
        if seg is None or self._t0 is None:
            return
        seg["heartbeat_s"] = round(self.current_segment_elapsed(), 4)
        if self.clock() - self._last_write >= HEARTBEAT_MIN_INTERVAL_S:
            self.flush()

    def close_segment(self, outcome: str) -> float:
        seg = self._open()
        if seg is None:
            raise LedgerError("no open segment to close")
        elapsed = round(self.current_segment_elapsed(), 4)
        seg.update({"status": "CLOSED", "end_utc": _utc(), "elapsed_s": elapsed, "heartbeat_s": elapsed,
                    "outcome": str(outcome)})
        self._t0 = None
        self.flush()
        return elapsed

    def recover_open_segments(self) -> List[Dict[str, Any]]:
        """Close segments left OPEN by a dead process: charge last heartbeat + RECOVERY_SLACK_S (see docstring 5)."""
        recovered = []
        for seg in self.data["segments"]:
            if seg["status"] == "OPEN":
                seg.update({"status": "RECOVERED", "end_utc": _utc(),
                            "elapsed_s": round(float(seg["heartbeat_s"]) + RECOVERY_SLACK_S, 4),
                            "outcome": "RECOVERED_AFTER_CRASH (charged heartbeat + slack)"})
                recovered.append(dict(seg))
        if recovered:
            self._t0 = None
            self.flush()
        return recovered

    # ------------------------------------------------------------------ accounting

    def closed_total_s(self) -> float:
        """This run's own closed and recovered segments (all approvals)."""
        return float(sum(_segment_s(s) for s in self.data["segments"] if s["status"] != "OPEN"))

    def spent_s(self) -> float:
        """This run's own spent time (closed + the open segment). Per run, not per approval; see approval_spent_s."""
        return self.closed_total_s() + self._live_s()

    def _live_s(self) -> float:
        seg = self._open()
        if seg is None:
            return 0.0
        return self.current_segment_elapsed() if self._t0 is not None else float(seg["heartbeat_s"])

    def approval_closed_s(self) -> float:
        """Closed and recovered seconds under THIS approval and mode: the other runs' pool plus this run's own closed
        segments that carry this approval's sha256. Without an approval sha (legacy callers) it is the run's own total."""
        if self.approval_sha256 is None:
            return self.closed_total_s()
        own = sum(_segment_s(s) for s in self.data["segments"]
                  if s["status"] != "OPEN" and s.get("approval_sha256") == self.approval_sha256)
        return float(self.external_s) + float(own)

    def approval_spent_s(self) -> float:
        """The approval-wide pool in use: :meth:`approval_closed_s` plus the open segment (if any). The check value."""
        if self.approval_sha256 is None:
            return self.spent_s()
        live = self._live_s() if self._open() is not None and self._open().get("approval_sha256") == self.approval_sha256 \
            else 0.0
        return self.approval_closed_s() + live

    def cap_s(self) -> float:
        return float(self.data["cap"]["effective_s"])

    def remaining_s(self) -> float:
        return self.cap_s() - self.spent_s()

    def approval_remaining_s(self) -> float:
        return self.cap_s() - self.approval_spent_s()

    def check(self) -> Optional[str]:
        """Reason string when the approval-wide pool exceeds the cap, else None. Pure apart from the clock."""
        spent = self.approval_spent_s()
        if spent > self.cap_s():
            pool = "" if self.approval_sha256 is None else \
                f"; cumulative for this approval (sha256 {self.approval_sha256[:12]}..., mode {self.data['mode']}) "
            return (f"GPU-time ledger {spent:.1f} s > effective cap {self.cap_s():.1f} s "
                    f"({self.data['cap']['effective_h']:.4f} h; {self.data['cap']['source']}){pool}")
        return None

    def assert_can_start(self) -> None:
        """Refuse a new GPU stage when the run is exhausted or the approval's pool has reached the cap (exit 8)."""
        if self.data["status"] == "BUDGET_EXHAUSTED":
            raise BudgetSpent(
                f"budget exhausted: the run stopped at cap {self.data['exhausted']['cap_s']:.1f} s. A new GPU stage "
                "needs a renewed approval with a higher max_gpu_hours AND a config with a higher "
                "budget.max_gpu_hours_cap (a new config sha256). Nothing was started.")
        spent = self.approval_spent_s()
        if spent >= self.cap_s():
            raise BudgetSpent(
                f"budget exhausted for this approval: {spent:.1f} s of {self.cap_s():.1f} s already spent under this "
                f"approval (sha256 {str(self.approval_sha256)[:12]}..., mode {self.data['mode']}), across all runs. A "
                "FRESH run under the same approval does not get a fresh budget. Renewal = a NEW approval file (new token) "
                "and, to raise the cap above the config value, a new config budget.max_gpu_hours_cap. Nothing was started.")

    def assert_resumable(self, new_cap: Dict[str, Any]) -> bool:
        """Decide whether a resume with ``new_cap`` may proceed. Returns True when the cap is being raised (the caller
        must then record the config change). Raises LedgerRefused otherwise."""
        if self.data["status"] != "BUDGET_EXHAUSTED":
            return False
        old = float(self.data["exhausted"]["cap_s"])
        if float(new_cap["effective_s"]) <= old:
            raise LedgerRefused(
                f"resume refused: the run is BUDGET_EXHAUSTED at cap {old:.1f} s and the new effective cap is "
                f"{float(new_cap['effective_s']):.1f} s. A resume needs a renewed approval with a higher max_gpu_hours "
                "AND a config with a higher budget.max_gpu_hours_cap (a new sha256). Nothing was started.")
        if self.approval_spent_s() >= float(new_cap["effective_s"]):
            raise LedgerRefused("resume refused: the spent GPU time already reaches the new cap")
        return True

    def set_cap(self, new_cap: Dict[str, Any], reason: str) -> None:
        """Install a renewed cap (only after :meth:`assert_resumable` accepted it). The previous cap stays in
        ``cap_history``. An exhausted ledger is reopened (status OK); the exhaustion record is kept in ``exhausted_history``."""
        if self.data["status"] == "BUDGET_EXHAUSTED":
            self.data.setdefault("exhausted_history", []).append(self.data["exhausted"])
            self.data["status"] = "OK"
            self.data["exhausted"] = None
        self.data["cap"] = dict(new_cap)
        self.data["cap_history"].append(dict(new_cap, set_utc=_utc(), reason=reason))
        self.flush()

    def mark_exhausted(self, reason: str) -> None:
        self.data["status"] = "BUDGET_EXHAUSTED"
        self.data["exhausted"] = {"cap_s": self.cap_s(), "spent_s_at_stop": round(self.spent_s(), 4),
                                  "approval_spent_s_at_stop": round(self.approval_spent_s(), 4),
                                  "reason": reason, "time_utc": _utc()}
        self.flush()

    def summary(self) -> Dict[str, Any]:
        return {"status": self.data["status"], "spent_s": round(self.spent_s(), 3), "cap_s": self.cap_s(),
                "remaining_s": round(self.remaining_s(), 3), "segments": len(self.data["segments"]),
                "source": self.data["cap"]["source"],
                "approval_sha256": self.approval_sha256,
                "approval_spent_s": round(self.approval_spent_s(), 3),
                "approval_remaining_s": round(self.approval_remaining_s(), 3)}
