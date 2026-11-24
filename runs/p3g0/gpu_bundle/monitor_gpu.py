#!/usr/bin/env python3
"""GPU monitor for the P3 pilot (standard library only; read-only nvidia-smi queries).

Every --interval seconds it runs two read-only queries, appends one CSV row, and acts on two conditions:

  * memory.used (MiB, from nvidia-smi, so it includes the CUDA context) > --mem-cap-mib      -> SIGTERM the trainer
  * a compute process on the GPU whose PID is not the trainer's PID                       -> SIGTERM the trainer

It never starts, changes or allocates a GPU workload. A SIGTERM is NOT a trainer-recorded budget stop: the trainer
has no signal handler, so it dies at once, the last epoch-end checkpoint (last.pt) is the resume point, and this
monitor writes its own MONITOR_STOP.json next to the CSV. The events file gets every decision.

Pid namespaces: nvidia-smi reports PIDs of the host namespace. If the trainer runs in a container, pass
--trainer-pid-host (the host PID) or the foreign-process rule will fire on the trainer itself.

    monitor_gpu.py --pid 12345 --csv runs/p3_pilot_X/gpu_monitor.csv --events runs/p3_pilot_X/gpu_monitor_events.log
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
from typing import Dict, List, Optional, Sequence, Tuple

QUERY_GPU = ["nvidia-smi", "--query-gpu=timestamp,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"]
QUERY_APPS = ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"]
CSV_FIELDS = ["utc", "timestamp_nvidia", "mem_used_mib", "mem_total_mib", "util_gpu_pct", "temp_c", "power_w",
              "foreign_or_trainer_apps"]


def _num(tok: str) -> Optional[float]:
    tok = tok.strip()
    if tok in ("", "[N/A]", "N/A", "[Not Supported]"):
        return None
    try:
        return float(tok)
    except ValueError:
        return None


def parse_gpu_csv(text: str) -> List[Dict[str, object]]:
    """Parse ``--query-gpu=timestamp,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw`` output."""
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            raise ValueError(f"unexpected nvidia-smi line: {line!r}")
        rows.append({"timestamp": parts[0], "mem_used_mib": _num(parts[1]), "mem_total_mib": _num(parts[2]),
                     "util_gpu_pct": _num(parts[3]), "temp_c": _num(parts[4]), "power_w": _num(parts[5])})
    return rows


def parse_apps(text: str) -> List[Dict[str, object]]:
    """Parse ``--query-compute-apps=pid,process_name,used_memory``. Empty output or a 'No running processes' line
    means no compute process."""
    apps = []
    for line in text.splitlines():
        s = line.strip()
        if not s or "no running processes" in s.lower():
            continue
        parts = [p.strip() for p in s.split(",")]
        try:
            pid = int(parts[0])
        except ValueError:
            pid = None
        apps.append({"pid": pid, "process_name": parts[1] if len(parts) > 1 else "",
                     "used_mib": _num(parts[2]) if len(parts) > 2 else None})
    return apps


def decide(mem_used_mib: Optional[float], apps: Sequence[Dict[str, object]], trainer_pid: int,
           mem_cap_mib: float, extra_allowed_pids: Sequence[int] = ()) -> Tuple[str, List[str]]:
    """Return ("ok" | "kill_memory" | "kill_foreign" | "unreadable", reasons). Pure function (tested)."""
    reasons: List[str] = []
    if mem_used_mib is None:
        return "unreadable", ["memory.used not readable: stop rather than run blind"]
    if mem_used_mib > mem_cap_mib:
        reasons.append(f"memory.used {mem_used_mib:.0f} MiB > cap {mem_cap_mib:.0f} MiB")
    allowed = {trainer_pid, *extra_allowed_pids}
    foreign = [a for a in apps if a.get("pid") not in allowed]
    if foreign:
        reasons.append("foreign compute process(es): " + "; ".join(
            f"pid={a.get('pid')} name={a.get('process_name')} used={a.get('used_mib')} MiB" for a in foreign))
        return "kill_foreign", reasons
    if reasons:
        return "kill_memory", reasons
    return "ok", []


def _run(cmd: List[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed rc={proc.returncode}: {proc.stderr.strip()[:200]}")
    return proc.stdout


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _event(path: Path, msg: str) -> None:
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with path.open("a", encoding="utf-8") as fh:
        fh.write(f"{stamp} {msg}\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="read-only GPU monitor; SIGTERMs the trainer on memory or foreign process")
    ap.add_argument("--pid", type=int, required=True, help="trainer PID (host namespace)")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--mem-cap-mib", type=float, default=3584.0)
    ap.add_argument("--max-minutes", type=float, default=None, help="stop monitoring after N minutes (not a kill)")
    ap.add_argument("--allow-pid", type=int, action="append", default=[], help="extra allowed compute PID")
    ap.add_argument("--dry-run-once", action="store_true", help="one query round, print, exit (no kill)")
    args = ap.parse_args(argv)

    csv_path, ev_path = Path(args.csv), Path(args.events)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.exists()
    t_end = time.monotonic() + args.max_minutes * 60 if args.max_minutes else None
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        _event(ev_path, f"monitor start trainer_pid={args.pid} cap_mib={args.mem_cap_mib} interval_s={args.interval}")
        while True:
            utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            try:
                gpu_rows = parse_gpu_csv(_run(QUERY_GPU))
                apps = parse_apps(_run(QUERY_APPS))
            except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
                _event(ev_path, f"query error: {exc}")
                gpu_rows, apps = [], []
                action, reasons = "unreadable", [str(exc)]
            else:
                g = gpu_rows[0] if gpu_rows else {}
                action, reasons = decide(g.get("mem_used_mib"), apps, args.pid, args.mem_cap_mib, args.allow_pid)
                w.writerow({"utc": utc, "timestamp_nvidia": g.get("timestamp"), "mem_used_mib": g.get("mem_used_mib"),
                            "mem_total_mib": g.get("mem_total_mib"), "util_gpu_pct": g.get("util_gpu_pct"),
                            "temp_c": g.get("temp_c"), "power_w": g.get("power_w"),
                            "foreign_or_trainer_apps": ";".join(str(a.get("pid")) for a in apps)})
                fh.flush()
            if args.dry_run_once:
                print(json.dumps({"action": action, "reasons": reasons, "apps": apps}))
                return 0
            if action in ("kill_memory", "kill_foreign", "unreadable"):
                _event(ev_path, f"ACTION {action}: {'; '.join(reasons)}; sending SIGTERM to trainer {args.pid}")
                if _alive(args.pid):
                    os.kill(args.pid, signal.SIGTERM)
                (csv_path.parent / "MONITOR_STOP.json").write_text(json.dumps(
                    {"action": action, "reasons": reasons, "utc": utc, "trainer_pid": args.pid,
                     "note": "SIGTERM is not a trainer budget stop; resume from the last epoch-end last.pt"},
                    indent=2) + "\n", encoding="utf-8")
                return 10
            if not _alive(args.pid):
                _event(ev_path, f"trainer pid {args.pid} exited; monitor stops")
                return 0
            if t_end is not None and time.monotonic() > t_end:
                _event(ev_path, "max-minutes reached; monitor stops (trainer not signalled)")
                return 0
            time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
