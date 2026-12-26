"""GPU monitor for the P3 remote release (stdlib only; read-only nvidia-smi queries).

Adapted from runs/p3g0/gpu_bundle/monitor_gpu.py (historical, read-only). Differences, on purpose:

* Measures OUR process tree. ``--root-pid`` is the train.sh PID; every descendant is "own". The per-process memory
  is taken from ``nvidia-smi --query-compute-apps`` for the own PIDs (where the driver reports it; in some containers
  it does not, and the CSV then says so with an empty ``own_used_mib``).
* The old rule (total ``memory.used`` > 3584 MiB, a RTX 3050 cap) counted other users' processes on a shared
  workstation. It is NOT used. The cap rule now is: own used VRAM > ``--own-cap-mib`` (train.sh default:
  92 % of the GPU's total VRAM, see env_check.default_own_cap_mib). It is a physical guard for our process; the
  trainer's own budget (config budget.max_vram_gb, allocated memory) is a separate, stricter check inside the trainer.
* A foreign compute process (a PID that is not ours) is LOGGED and counted. It is never signalled, never killed.
* On an own-cap breach the monitor sends SIGINT to OUR compute PIDs only, once per breach episode, so the trainer can
  checkpoint and stop. A SIGINT is not a budget stop; the trainer's own exit code says what happened.
* Unreadable nvidia-smi is logged; the monitor keeps running and never signals anything for it.

Outputs (under the run's logs/ dir): a CSV (one row per sample), an events log, and monitor_summary.json at exit.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

__all__ = ["CSV_FIELDS", "descendants", "parse_gpu_line", "parse_apps", "decide", "run_monitor", "main"]

CSV_FIELDS = ["utc", "mem_used_mib", "mem_total_mib", "util_gpu_pct", "temp_c", "power_w",
              "own_used_mib", "own_pids", "foreign_pids", "event"]

QUERY_GPU = ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"]
QUERY_APPS = ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"]

_NA = {"", "[N/A]", "N/A", "[Not Supported]", "[Unknown Error]"}


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _num(tok: str) -> Optional[float]:
    tok = (tok or "").strip()
    if tok in _NA:
        return None
    try:
        return float(tok)
    except ValueError:
        return None


def descendants(root_pid: int, proc_root: str = "/proc") -> Set[int]:
    """PIDs of ``root_pid`` and all its descendants, from ``<proc_root>/<pid>/stat`` (ppid is field 4)."""
    children: Dict[int, List[int]] = {}
    base = Path(proc_root)
    try:
        entries = list(base.iterdir())
    except OSError:
        return {root_pid}
    for ent in entries:
        if not ent.name.isdigit():
            continue
        try:
            stat = (ent / "stat").read_text(encoding="utf-8", errors="replace")
            fields = stat.rsplit(")", 1)[1].split()
            ppid = int(fields[1])
        except (OSError, IndexError, ValueError):
            continue
        children.setdefault(ppid, []).append(int(ent.name))
    seen: Set[int] = {root_pid}
    stack = [root_pid]
    while stack:
        cur = stack.pop()
        for kid in children.get(cur, []):
            if kid not in seen:
                seen.add(kid)
                stack.append(kid)
    return seen


def parse_gpu_line(text: str) -> Optional[Dict[str, Optional[float]]]:
    """First line of the --query-gpu output: memory.used, memory.total, utilization, temperature, power."""
    for line in (text or "").splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            raise ValueError(f"unexpected nvidia-smi line: {line!r}")
        return {"mem_used_mib": _num(parts[0]), "mem_total_mib": _num(parts[1]), "util_gpu_pct": _num(parts[2]),
                "temp_c": _num(parts[3]), "power_w": _num(parts[4])}
    raise ValueError("nvidia-smi returned no GPU line")


def parse_apps(text: str) -> List[Dict[str, Any]]:
    apps: List[Dict[str, Any]] = []
    for line in (text or "").splitlines():
        s = line.strip()
        if not s or "no running processes" in s.lower():
            continue
        parts = [p.strip() for p in s.split(",")]
        try:
            pid: Optional[int] = int(parts[0])
        except ValueError:
            pid = None
        apps.append({"pid": pid, "process_name": parts[1] if len(parts) > 1 else "",
                     "used_mib": _num(parts[2]) if len(parts) > 2 else None})
    return apps


def decide(apps: Sequence[Dict[str, Any]], own_pids: Iterable[int], own_cap_mib: Optional[float]) -> Dict[str, Any]:
    """Pure decision. Returns action in {"ok", "own_over_cap"}, the own usage (None if the driver does not report it
    for our PIDs), the own compute PIDs to signal on a breach, and the foreign PIDs (logged, never signalled)."""
    own = set(own_pids)
    own_apps = [a for a in apps if a.get("pid") in own]
    foreign = [a for a in apps if a.get("pid") not in own]
    own_used: Optional[float] = None
    if own_apps and all(a.get("used_mib") is not None for a in own_apps):
        own_used = float(sum(a["used_mib"] for a in own_apps))
    action = "ok"
    if own_cap_mib is not None and own_used is not None and own_used > own_cap_mib:
        action = "own_over_cap"
    return {
        "action": action,
        "own_used_mib": own_used,
        "own_pids": sorted(a["pid"] for a in own_apps if a.get("pid") is not None),
        "foreign_pids": sorted(a["pid"] for a in foreign if a.get("pid") is not None),
        "foreign_names": [a.get("process_name", "") for a in foreign],
    }


def _run(cmd: List[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd[0]} rc={proc.returncode}: {proc.stderr.strip()[:200]}")
    return proc.stdout


def _event(path: Path, msg: str) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(f"{_utc()} {msg}\n")


def run_monitor(*, root_pid: int, csv_path: Path, events_path: Path, interval: float, own_cap_mib: Optional[float],
                max_samples: Optional[int] = None, proc_root: str = "/proc",
                query_gpu=None, query_apps=None, signal_fn=os.kill) -> Dict[str, Any]:
    """Sampling loop. ``query_gpu``/``query_apps``/``signal_fn`` are injectable for tests; the CLI uses nvidia-smi.
    Stops on SIGTERM/SIGINT (the monitor itself) or after ``max_samples``. Never signals a foreign process."""
    stop = {"flag": False}

    def _on_stop(signum, frame):  # pragma: no cover - exercised by the CLI process
        stop["flag"] = True

    try:
        signal.signal(signal.SIGTERM, _on_stop)
        signal.signal(signal.SIGINT, _on_stop)
    except ValueError:  # not in the main thread (tests)
        pass

    gq = query_gpu or (lambda: _run(QUERY_GPU))
    aq = query_apps or (lambda: _run(QUERY_APPS))
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    events_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.exists()
    summary: Dict[str, Any] = {"samples": 0, "unreadable_samples": 0, "peak_mem_used_mib": None,
                               "peak_own_used_mib": None, "own_over_cap_events": 0,
                               "foreign_process_samples": 0, "foreign_pids_seen": [], "own_cap_mib": own_cap_mib,
                               "root_pid": root_pid, "rule": "own process tree; foreign processes logged, never "
                               "signalled; own cap breach -> SIGINT to own compute PIDs"}
    breach_active = False
    n = 0
    _event(events_path, f"monitor start root_pid={root_pid} own_cap_mib={own_cap_mib} interval_s={interval}")
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        while not stop["flag"]:
            n += 1
            event = ""
            row: Dict[str, Any] = {k: "" for k in CSV_FIELDS}
            row["utc"] = _utc()
            try:
                gpu = parse_gpu_line(gq())
                apps = parse_apps(aq())
            except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
                summary["unreadable_samples"] += 1
                event = f"nvidia-smi unreadable: {exc}"
                _event(events_path, event)
                row["event"] = event
                w.writerow(row)
                fh.flush()
            else:
                own = descendants(root_pid, proc_root)
                dec = decide(apps, own, own_cap_mib)
                row.update({"mem_used_mib": gpu["mem_used_mib"], "mem_total_mib": gpu["mem_total_mib"],
                            "util_gpu_pct": gpu["util_gpu_pct"], "temp_c": gpu["temp_c"], "power_w": gpu["power_w"],
                            "own_used_mib": "" if dec["own_used_mib"] is None else dec["own_used_mib"],
                            "own_pids": ";".join(map(str, dec["own_pids"])),
                            "foreign_pids": ";".join(map(str, dec["foreign_pids"]))})
                summary["samples"] += 1
                if gpu["mem_used_mib"] is not None:
                    pk = summary["peak_mem_used_mib"]
                    summary["peak_mem_used_mib"] = max(gpu["mem_used_mib"], pk or 0.0)
                if dec["own_used_mib"] is not None:
                    pk = summary["peak_own_used_mib"]
                    summary["peak_own_used_mib"] = max(dec["own_used_mib"], pk or 0.0)
                if dec["foreign_pids"]:
                    summary["foreign_process_samples"] += 1
                    for pid in dec["foreign_pids"]:
                        if pid not in summary["foreign_pids_seen"]:
                            summary["foreign_pids_seen"].append(pid)
                            _event(events_path, f"FOREIGN compute process pid={pid} (logged only; never signalled)")
                if dec["action"] == "own_over_cap":
                    if not breach_active:
                        breach_active = True
                        summary["own_over_cap_events"] += 1
                        msg = (f"own used {dec['own_used_mib']:.0f} MiB > own cap {own_cap_mib:.0f} MiB: "
                               f"SIGINT to own compute pids {dec['own_pids']} (trainer checkpoints and stops)")
                        event = msg
                        _event(events_path, "ACTION " + msg)
                        for pid in dec["own_pids"]:
                            try:
                                signal_fn(pid, signal.SIGINT)
                            except ProcessLookupError:
                                pass
                else:
                    breach_active = False
                row["event"] = event
                w.writerow(row)
                fh.flush()
            if max_samples is not None and n >= max_samples:
                break
            time.sleep(interval)
    _event(events_path, "monitor stop")
    summary["stopped_utc"] = _utc()
    (csv_path.parent / "monitor_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                                                          encoding="utf-8")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="read-only GPU monitor for the P3 release (own process tree)")
    ap.add_argument("--root-pid", type=int, required=True, help="PID of train.sh; its descendants are 'own'")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--own-cap-mib", type=float, default=None,
                    help="own-process VRAM cap in MiB (train.sh passes 92 %% of total VRAM); omit to disable")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--proc-root", default="/proc")
    ap.add_argument("--once", action="store_true", help="one sample: print the decision as JSON, no signal")
    a = ap.parse_args(argv)
    if a.once:
        try:
            gpu = parse_gpu_line(_run(QUERY_GPU))
            apps = parse_apps(_run(QUERY_APPS))
        except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
            print(json.dumps({"action": "unreadable", "error": str(exc)}))
            return 1
        dec = decide(apps, descendants(a.root_pid, a.proc_root), a.own_cap_mib)
        print(json.dumps({"gpu": gpu, **dec}, sort_keys=True))
        return 0
    run_monitor(root_pid=a.root_pid, csv_path=Path(a.csv), events_path=Path(a.events), interval=a.interval,
                own_cap_mib=a.own_cap_mib, max_samples=a.max_samples, proc_root=a.proc_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
