#!/usr/bin/env python3
"""P26-D stress harness for tests/test_server.py::test_backpressure_slow_consumer_drops_and_stays_bounded.

Repeats the backpressure scenario N times under seeded timing perturbations and records, per run,
which assertion (if any) failed together with the counters that decide it.

Scenarios (--scenario)
    legacy   verbatim copy of the test body as it was before P26-D (fixed 1.5 s wall window).
    current  calls tests/test_server.py::run_backpressure_scenario (the post-fix test helper).

Perturbations (--perturb, comma list; each block of --runs-per-block runs uses one perturbation)
    none            no perturbation
    consumer_jitter send delay = 0.2 s * U(0.5, 1.5)   (seeded)
    producer_stall  the FIRST session.frame_event call blocks for U(0, --stall-max) s (seeded),
                    modelling cold-start / IO / scheduler stalls of the producer thread
    gil_hog         one extra pure-Python busy thread inside this process for the run
    cpu_burn        --burners external busy processes (<= 4, auto-terminated, own deadline)
    combined        producer_stall + consumer_jitter + gil_hog + 2 external burners

Safety: external burners are children of this harness only, capped at 4, carry their own
wall-clock deadline and are terminated/killed in a finally block. Nothing else is signalled.

Usage (example):
    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/p26_stress_backpressure.py \
        --scenario legacy --runs-per-block 40 --seed 2026 \
        --perturb none,consumer_jitter,producer_stall,gil_hog,cpu_burn,combined \
        --json runs/p26/reliability/stress_before.json --log docs/logs/p26_d_stress_before.log
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import math
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))

import test_server as T  # noqa: E402  (fakes, _cfg, FAKE_BACKENDS)
from openrealityview.server.session import Session  # noqa: E402
from openrealityview.server.stream import StreamConnection  # noqa: E402

ALL_PERTURBS = ["none", "consumer_jitter", "producer_stall", "gil_hog", "cpu_burn", "combined"]
MAX_BURNERS = 4
WINDOW_S = 1.5          # the legacy fixed wall window
CONSUMER_S = 0.2        # the legacy consumer delay per send


# ----------------------------------------------------------------------------- perturbation helpers


def _burner_code() -> str:
    # Busy loop until the absolute epoch deadline passed as argv[1]; niced by the child itself.
    return ("import os,sys,time\n"
            "try:\n os.nice(5)\nexcept OSError:\n pass\n"
            "d=float(sys.argv[1])\n"
            "while time.time()<d:\n  pass\n")


class Burners:
    """Start k bounded busy processes; always terminate them on exit."""

    def __init__(self, k: int, seconds: float):
        if not (0 <= k <= MAX_BURNERS):
            raise ValueError(f"burners must be within 0..{MAX_BURNERS}")
        self.k = k
        self.seconds = seconds
        self.procs: List[subprocess.Popen] = []

    def __enter__(self) -> "Burners":
        deadline = time.time() + self.seconds
        for _ in range(self.k):
            self.procs.append(subprocess.Popen([sys.executable, "-c", _burner_code(), str(deadline)],
                                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        return self

    def __exit__(self, *exc) -> None:
        for p in self.procs:
            if p.poll() is None:
                p.terminate()
        for p in self.procs:
            try:
                p.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=2.0)
        self.procs.clear()


class GilHog:
    """One busy pure-Python thread inside this process (shares the GIL with the event loop)."""

    def __init__(self) -> None:
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, name="p26-gil-hog", daemon=True)

    def _run(self) -> None:
        x = 0
        while not self._stop.is_set():
            x += 1

    def __enter__(self) -> "GilHog":
        self._t.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._t.join(timeout=2.0)


def loadavg() -> List[float]:
    with open("/proc/loadavg") as f:
        return [float(v) for v in f.read().split()[:3]]


def plan_for(perturb: str, rng: random.Random) -> Dict[str, Any]:
    """Seeded per-run plan. Burners are a block-level resource, handled by the caller."""
    plan = dict(send_scale=1.0, stall_s=0.0, gil_hog=False)
    if perturb in ("consumer_jitter", "combined"):
        plan["send_scale"] = rng.uniform(0.5, 1.5)
    if perturb in ("producer_stall", "combined"):
        plan["stall_s"] = rng.uniform(0.0, STALL_MAX_S)
    if perturb in ("gil_hog", "combined"):
        plan["gil_hog"] = True
    return plan


def burners_for(perturb: str) -> int:
    if perturb == "cpu_burn":
        return BURNERS
    if perturb == "combined":
        return 2
    return 0


STALL_MAX_S = 1.6
BURNERS = 4


# ----------------------------------------------------------------------------- scenarios


def _instrument_producer(session: Session, stall_s: float) -> Dict[str, Any]:
    """Wrap frame_event: counts calls, records first-call latency, optional blocking first stall."""
    orig = session.frame_event
    st: Dict[str, Any] = {"calls": 0, "first_call_s": None, "t0": None}

    def wrapped(*a, **k):
        st["calls"] += 1
        t = time.perf_counter()
        if st["calls"] == 1 and stall_s > 0:
            time.sleep(stall_s)  # blocking inside the worker thread, like a cold IO/pipeline start
        r = orig(*a, **k)
        if st["calls"] == 1:
            st["first_call_s"] = time.perf_counter() - t
        return r

    session.frame_event = wrapped
    return st


def legacy_scenario(plan: Dict[str, Any]) -> Dict[str, Any]:
    """Verbatim behaviour of the pre-P26-D test body (same config, same fixed 1.5 s window)."""
    cfg = T._cfg(playback_fps=400.0, stream_frame_queue=2, stream_binary_queue=2, precompute=False)
    session = Session(cfg, pipeline_factory=T.FakePipeline, backends=T.FAKE_BACKENDS)
    prod = _instrument_producer(session, plan["stall_s"])
    sent: List[str] = []
    max_lane = {"frame": 0}
    send_s = CONSUMER_S * plan["send_scale"]

    async def slow_send_text(text: str) -> None:
        await asyncio.sleep(send_s)
        sent.append(text)

    async def slow_send_bytes(data: bytes) -> None:
        await asyncio.sleep(send_s)

    async def never_recv():
        await asyncio.Event().wait()
        return None

    conn = StreamConnection(session, slow_send_text, slow_send_bytes, never_recv)

    async def run():
        async def watch():
            while True:
                max_lane["frame"] = max(max_lane["frame"], conn.outbox.sizes()["frame"])
                await asyncio.sleep(0.005)

        w = asyncio.ensure_future(watch())
        try:
            await asyncio.wait_for(conn.serve(), timeout=WINDOW_S)
        except asyncio.TimeoutError:
            pass
        finally:
            w.cancel()

    asyncio.run(run())
    return dict(dropped_frame_events=conn.dropped_frame_events,
                session_frame_events_dropped=session.ws.frame_events_dropped, sent=len(sent),
                max_lane_frame=max_lane["frame"], connections=session.ws.connections,
                frame_events_sent=conn.frame_events_sent, producer_calls=prod["calls"],
                first_call_s=prod["first_call_s"])


def current_scenario(plan: Dict[str, Any]) -> Dict[str, Any]:
    """Post-fix test helper (tests/test_server.py::run_backpressure_scenario), same perturbation plan."""
    return T.run_backpressure_scenario(send_delay_s=CONSUMER_S * plan["send_scale"],
                                       producer_stall_s=plan["stall_s"])


SCENARIOS = {"legacy": legacy_scenario, "current": current_scenario}


def check(res: Dict[str, Any]) -> List[str]:
    """Same assertions as the test, in the same order. Returns the failed ones."""
    failed = []
    if not res["dropped_frame_events"] > 0:
        failed.append("A1_drops_counted(dropped_frame_events>0)")
    if not res["session_frame_events_dropped"] >= res["dropped_frame_events"]:
        failed.append("A2_session_counter(ws.frame_events_dropped>=conn.dropped)")
    if not res["max_lane_frame"] <= 2:
        failed.append("A3_lane_bounded(max_lane<=2)")
    if not res["sent"] >= 1:
        failed.append("A4_first_send(len(sent)>=1)")
    if not res["connections"] == 0:
        failed.append("A5_connection_cleanup(ws.connections==0)")
    return failed


def run_one(scenario: str, seed: int, perturb: str) -> Dict[str, Any]:
    rng = random.Random(seed)
    plan = plan_for(perturb, rng)
    t0 = time.perf_counter()
    la0 = loadavg()[0]
    hog = GilHog() if plan["gil_hog"] else None
    err = None
    try:
        if hog:
            hog.__enter__()
        res = SCENARIOS[scenario](plan)
    except Exception as exc:  # noqa: BLE001 - record, do not abort the campaign
        res = {}
        err = repr(exc)[:300]
    finally:
        if hog:
            hog.__exit__(None, None, None)
    wall = time.perf_counter() - t0
    failed = check(res) if res else ["EXCEPTION"]
    out = dict(seed=seed, perturb=perturb, plan={k: (round(v, 4) if isinstance(v, float) else v) for k, v in plan.items()},
               loadavg1_start=la0, loadavg1_end=loadavg()[0], wall_s=round(wall, 3),
               failed=failed, passed=not failed, exception=err)
    out.update(res)
    if isinstance(out.get("first_call_s"), float):
        out["first_call_s"] = round(out["first_call_s"], 4)
    return out


def wilson(k: int, n: int, z: float = 1.96) -> List[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=sorted(SCENARIOS), default="legacy")
    ap.add_argument("--runs-per-block", type=int, default=40)
    ap.add_argument("--runs-map", default="",
                    help="per-perturbation override of runs-per-block, e.g. gil_hog=20,combined=20 "
                         "(seeds are unchanged, so a shorter block is the prefix of the longer one)")
    ap.add_argument("--seed", type=int, default=2026, help="base seed; run i of block b uses seed base+1000*b+i")
    ap.add_argument("--perturb", default=",".join(ALL_PERTURBS))
    ap.add_argument("--burners", type=int, default=4)
    ap.add_argument("--stall-max", type=float, default=1.6)
    ap.add_argument("--json", required=True)
    ap.add_argument("--log", required=True)
    args = ap.parse_args(argv)

    global BURNERS, STALL_MAX_S
    BURNERS = max(0, min(MAX_BURNERS, args.burners))
    STALL_MAX_S = args.stall_max
    perturbs = [p for p in args.perturb.split(",") if p]
    for p in perturbs:
        if p not in ALL_PERTURBS:
            raise SystemExit(f"unknown perturbation {p}")
    n_map: Dict[str, int] = {}
    for item in filter(None, args.runs_map.split(",")):
        k, v = item.split("=", 1)
        if k.strip() not in ALL_PERTURBS:
            raise SystemExit(f"unknown perturbation in --runs-map: {k}")
        n_map[k.strip()] = int(v)

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logf = open(log_path, "w", encoding="utf-8")

    def emit(msg: str) -> None:
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    emit(f"# p26_stress_backpressure scenario={args.scenario} runs_per_block={args.runs_per_block} "
         f"perturb={perturbs} base_seed={args.seed} burners={BURNERS} stall_max={STALL_MAX_S}")
    emit(f"# started {time.strftime('%Y-%m-%d %H:%M:%S')} loadavg={loadavg()} cwd={os.getcwd()}")
    emit(f"# python={sys.version.split()[0]} cmd={' '.join(sys.argv)}")

    runs: List[Dict[str, Any]] = []
    t_all = time.perf_counter()
    for b, perturb in enumerate(perturbs):
        n_block = n_map.get(perturb, args.runs_per_block)
        burners = Burners(burners_for(perturb), seconds=n_block * (WINDOW_S + 1.5) + 10)
        emit(f"## block {b} perturb={perturb} n={n_block} burners={burners_for(perturb)} loadavg_before={loadavg()}")
        with burners:
            for i in range(n_block):
                seed = args.seed + 1000 * b + i
                r = run_one(args.scenario, seed, perturb)
                r["block"] = b
                r["index"] = i
                runs.append(r)
                status = "PASS" if r["passed"] else "FAIL " + ",".join(r["failed"])
                emit(f"run b={b} i={i:03d} seed={seed} perturb={perturb} {status} "
                     f"drops={r.get('dropped_frame_events')} sent={r.get('sent')} "
                     f"max_lane={r.get('max_lane_frame')} conns={r.get('connections')} "
                     f"calls={r.get('producer_calls')} first_call_s={r.get('first_call_s')} "
                     f"stall_s={r['plan']['stall_s']} send_scale={r['plan']['send_scale']} "
                     f"wall_s={r['wall_s']} la1={r['loadavg1_start']}->{r['loadavg1_end']}"
                     + (f" EXC={r['exception']}" if r.get("exception") else ""))
        emit(f"## block {b} done loadavg_after={loadavg()}")

    total_wall = time.perf_counter() - t_all
    summary: Dict[str, Any] = {"scenario": args.scenario, "runs_per_block": args.runs_per_block,
                               "perturbations": perturbs, "base_seed": args.seed,
                               "burners_max": BURNERS, "stall_max_s": STALL_MAX_S,
                               "total_runs": len(runs), "total_wall_s": round(total_wall, 1),
                               "by_perturb": {}, "overall": {}}
    for p in perturbs:
        rs = [r for r in runs if r["perturb"] == p]
        fails = [r for r in rs if not r["passed"]]
        counts: Dict[str, int] = {}
        for r in fails:
            for f in r["failed"]:
                counts[f] = counts.get(f, 0) + 1
        summary["by_perturb"][p] = dict(n=len(rs), failures=len(fails), rate=round(len(fails) / max(1, len(rs)), 4),
                                        wilson95=wilson(len(fails), len(rs)), failed_assertions=counts,
                                        median_drops=_median([r.get("dropped_frame_events", 0) for r in rs]),
                                        min_drops=min([r.get("dropped_frame_events", 0) for r in rs] or [0]))
    n_all = len(runs)
    f_all = sum(1 for r in runs if not r["passed"])
    summary["overall"] = dict(n=n_all, failures=f_all, rate=round(f_all / max(1, n_all), 4),
                              wilson95=wilson(f_all, n_all))
    emit("# SUMMARY " + json.dumps(summary["overall"]))
    for p, s in summary["by_perturb"].items():
        emit(f"# SUMMARY perturb={p} n={s['n']} failures={s['failures']} rate={s['rate']} "
             f"wilson95={s['wilson95']} assertions={s['failed_assertions']}")
    emit(f"# total_wall_s={summary['total_wall_s']} finished {time.strftime('%Y-%m-%d %H:%M:%S')}")

    out = Path(args.json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "runs": runs, "env": env_info()}, indent=1, default=str),
                   encoding="utf-8")
    logf.close()
    return 0


def _median(xs: List[float]) -> Optional[float]:
    xs = sorted(xs)
    if not xs:
        return None
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2


def env_info() -> Dict[str, Any]:
    cpu = ""
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return dict(cpu=cpu, nproc=os.cpu_count(), python=sys.version.split()[0], loadavg=loadavg(),
                cwd=os.getcwd(), harness=str(Path(__file__).resolve()))


if __name__ == "__main__":
    sys.exit(main())
