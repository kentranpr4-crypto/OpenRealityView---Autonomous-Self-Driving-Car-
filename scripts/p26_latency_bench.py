#!/usr/bin/env python
"""P26-D controlled latency benchmark for the CAMERA_GEOMETRY camera path.

Times ``CameraGeometryPipeline.process`` only (replay frames are pre-loaded into memory before the
timer starts; no oracle, no server, no rendering). Each variant runs in its own subprocess with
``PYTHONPATH=<variant src>`` (same mechanism as scripts/benchmark_p25.py), so a baseline and a candidate
tree can be compared with ABAB interleaving under the same ambient load.

Per run the worker records: warm-up count (untimed), timed sample size n, per-call latency list, p50/p95/
mean/std/min/max, the CPU affinity that was actually applied, thread env vars, and the package path it
imported. The parent records the hardware, the process load (``/proc/loadavg``, whole-machine busy %, and
the top-5 CPU consumers from /proc deltas) before the campaign, sampled once per second during each child,
and after the campaign.

Statistics (parent, deterministic seed --boot-seed)
    per run      : p50, p95, mean and a 95% bootstrap CI of p50 (resampling the n timed calls, 2000x)
    per variant  : across-run median of p50, min, max, and a 95% bootstrap CI of that median (resampling runs)
    paired       : for every non-reference variant, per-repeat difference (variant - reference) of p50 and of
                   p95, their median, min, max and a 95% bootstrap CI (resampling repeats). Because the runs of
                   one repeat are adjacent in time, the pair shares the ambient load as far as possible.
    Latencies are wall-clock ms of a single thread of work; they are only comparable when the host state
    (governor, affinity, background load) is recorded and similar. The record is kept with the numbers.

Subcommands
    run     : campaign (parent). Example (validation, short):
                .venv/bin/python scripts/p26_latency_bench.py run --repeats 2 --frames 30 --warmup 5 \
                    --variant baseline=runs/baseline_p2/code/src --variant candidate=src \
                    --cores 0-3 --json runs/p26/reliability/latency_validation.json \
                    --log docs/logs/p26_d_latency_validation.log
    worker  : one variant on one scene in a child process (invoked by ``run``; can be called by hand).

Environment set for children (before numpy is imported):
    OMP_NUM_THREADS, MKL_NUM_THREADS, OPENBLAS_NUM_THREADS, NUMEXPR_NUM_THREADS = --threads (default 1)
    CUDA_VISIBLE_DEVICES= (CPU only), PYTHONHASHSEED=0.
This script never changes governors, priorities, or other processes. It only sets the affinity of its own
children when --cores is given.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SCENE = REPO / "examples" / "fixture" / "scenes" / "scene_0000"
BEV_CONFIG = REPO / "configs" / "bev.yaml"
SCHEMA = "p26_latency/0.1"
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
CLK_TCK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100


# =============================================================================== host / process probes
def parse_cores(spec: Optional[str]) -> Optional[List[int]]:
    if not spec:
        return None
    out: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def _read(path: str) -> Optional[str]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return None


def host_record() -> Dict[str, object]:
    """Hardware + power/frequency state, as far as it is readable without root."""
    rec: Dict[str, object] = {"platform": platform.platform(), "machine": platform.machine(),
                              "python": sys.version.split()[0], "cpu_count_os": os.cpu_count(),
                              "affinity_parent": sorted(os.sched_getaffinity(0))}
    model, phys, cores_seen, siblings = "", set(), set(), None
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            cur = {}
            for line in f:
                if not line.strip():
                    if "processor" in cur:
                        phys.add((cur.get("physical id"), cur.get("core id")))
                        cores_seen.add(cur["processor"])
                    cur = {}
                    continue
                if ":" in line:
                    k, v = line.split(":", 1)
                    k, v = k.strip(), v.strip()
                    cur.setdefault(k, v)
                    if k == "model name" and not model:
                        model = v
                    if k == "siblings" and siblings is None:
                        siblings = int(v)
            if "processor" in cur:
                phys.add((cur.get("physical id"), cur.get("core id")))
                cores_seen.add(cur["processor"])
    except OSError:
        pass
    rec["cpu_model"] = model
    rec["logical_cpus_cpuinfo"] = len(cores_seen)
    rec["physical_cores"] = len(phys) or None
    rec["threads_per_core"] = (len(cores_seen) // len(phys)) if phys else None
    govs, cur_f, min_f, max_f = set(), [], set(), set()
    for cpu in sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*")):
        g = _read(str(cpu / "cpufreq" / "scaling_governor"))
        if g:
            govs.add(g)
        cf = _read(str(cpu / "cpufreq" / "scaling_cur_freq"))
        if cf and cf.isdigit():
            cur_f.append(int(cf))
        mn = _read(str(cpu / "cpufreq" / "cpuinfo_min_freq"))
        mx = _read(str(cpu / "cpufreq" / "cpuinfo_max_freq"))
        if mn and mn.isdigit():
            min_f.add(int(mn))
        if mx and mx.isdigit():
            max_f.add(int(mx))
    rec["governors"] = sorted(govs) if govs else "NOT_READABLE"
    rec["scaling_cur_mhz_min_med_max"] = (
        [round(min(cur_f) / 1000), round(sorted(cur_f)[len(cur_f) // 2] / 1000), round(max(cur_f) / 1000)]
        if cur_f else "NOT_READABLE")
    rec["cpuinfo_min_max_mhz"] = ([round(min(min_f) / 1000), round(max(max_f) / 1000)]
                                  if min_f and max_f else "NOT_READABLE")
    rec["intel_pstate_status"] = _read("/sys/devices/system/cpu/intel_pstate/status") or "NOT_READABLE"
    rec["turbo_disabled"] = _read("/sys/devices/system/cpu/intel_pstate/no_turbo") or "NOT_READABLE"
    mem = _read("/proc/meminfo") or ""
    for line in mem.splitlines():
        if line.startswith("MemTotal:"):
            rec["ram_total_gib"] = round(int(line.split()[1]) / 1024 / 1024, 2)
        if line.startswith("MemAvailable:"):
            rec["ram_available_gib_at_start"] = round(int(line.split()[1]) / 1024 / 1024, 2)
    rec["loadavg_start"] = loadavg()
    return rec


def loadavg() -> List[float]:
    v = _read("/proc/loadavg")
    return [float(x) for x in v.split()[:3]] if v else []


def proc_ticks() -> Dict[int, tuple]:
    out: Dict[int, tuple] = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat", "r", encoding="utf-8") as f:
                s = f.read()
            lp, rp = s.index("("), s.rindex(")")
            comm = s[lp + 1:rp]
            rest = s[rp + 2:].split()
            out[int(d)] = (comm, int(rest[11]) + int(rest[12]), os.stat(f"/proc/{d}").st_uid)
        except (OSError, ValueError, IndexError):
            continue
    return out


def sys_busy() -> Optional[tuple]:
    line = (_read("/proc/stat") or "").splitlines()
    if not line or not line[0].startswith("cpu "):
        return None
    v = [int(x) for x in line[0].split()[1:]]
    idle = v[3] + (v[4] if len(v) > 4 else 0)
    return sum(v), idle


def snapshot_load(interval_s: float = 1.0, top: int = 5) -> Dict[str, object]:
    """Whole-machine busy % and the top CPU consumers over ``interval_s`` (from /proc deltas)."""
    a_t, a_b = proc_ticks(), sys_busy()
    time.sleep(interval_s)
    b_t, b_b = proc_ticks(), sys_busy()
    dt = max(1e-6, interval_s)
    rows = []
    for pid, (comm, tb, uid) in b_t.items():
        if pid in a_t:
            d = tb - a_t[pid][1]
            if d > 0:
                rows.append({"pid": pid, "comm": comm, "uid": uid, "cpu_pct": round(100.0 * d / CLK_TCK / dt, 1)})
    rows.sort(key=lambda r: -r["cpu_pct"])
    busy = None
    if a_b and b_b and (b_b[0] - a_b[0]) > 0:
        busy = round(100.0 * (1 - (b_b[1] - a_b[1]) / (b_b[0] - a_b[0])), 1)
    return {"t": round(time.time(), 2), "loadavg": loadavg(), "machine_busy_pct": busy,
            "top": rows[:top], "self_pid": os.getpid()}


class LoadSampler(threading.Thread):
    """Samples the machine once per second while a child runs (parent side)."""

    def __init__(self, period_s: float = 1.0):
        super().__init__(daemon=True, name="p26-load-sampler")
        self.period = period_s
        self.samples: List[Dict[str, object]] = []
        self._halt = threading.Event()

    def run(self) -> None:
        prev_t, prev_b = proc_ticks(), sys_busy()
        while not self._halt.wait(self.period):
            cur_t, cur_b = proc_ticks(), sys_busy()
            rows = []
            for pid, (comm, tb, uid) in cur_t.items():
                if pid in prev_t and pid != os.getpid():
                    d = tb - prev_t[pid][1]
                    if d > 0:
                        rows.append({"pid": pid, "comm": comm, "uid": uid,
                                     "cpu_pct": round(100.0 * d / CLK_TCK / self.period, 1)})
            rows.sort(key=lambda r: -r["cpu_pct"])
            busy = None
            if prev_b and cur_b and (cur_b[0] - prev_b[0]) > 0:
                busy = round(100.0 * (1 - (cur_b[1] - prev_b[1]) / (cur_b[0] - prev_b[0])), 1)
            self.samples.append({"t": round(time.time(), 2), "loadavg": loadavg(), "machine_busy_pct": busy,
                                 "top": rows[:5]})
            prev_t, prev_b = cur_t, cur_b

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=5)


# =============================================================================== statistics
def pctl(xs: Sequence[float], q: float) -> float:
    import numpy as np

    return float(np.percentile(np.asarray(xs, dtype=float), q))


def boot_ci_stat(xs: Sequence[float], stat, rng, n_boot: int = 2000) -> List[float]:
    import numpy as np

    a = np.asarray(xs, dtype=float)
    if len(a) < 2:
        v = float(stat(a)) if len(a) else float("nan")
        return [v, v]
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    vals = np.array([stat(a[i]) for i in idx])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def summarize_runs(runs: List[Dict[str, object]], boot_seed: int) -> Dict[str, object]:
    import numpy as np

    rng = np.random.default_rng(boot_seed)
    out: Dict[str, object] = {}
    variants = sorted({r["variant"] for r in runs}, key=lambda v: [r["variant"] for r in runs].index(v))
    for v in variants:
        rs = [r for r in runs if r["variant"] == v]
        p50s = [float(r["p50_ms"]) for r in rs]
        p95s = [float(r["p95_ms"]) for r in rs]
        out[v] = {
            "runs": len(rs), "n_timed_per_run": [r["n_timed"] for r in rs],
            "p50_ms_per_run": [round(x, 3) for x in p50s],
            "p95_ms_per_run": [round(x, 3) for x in p95s],
            "p50_across_runs": {"median": round(float(np.median(p50s)), 3), "min": round(min(p50s), 3),
                                "max": round(max(p50s), 3),
                                "boot95_of_median": [round(x, 3) for x in boot_ci_stat(p50s, np.median, rng)]},
            "p95_across_runs": {"median": round(float(np.median(p95s)), 3), "min": round(min(p95s), 3),
                                "max": round(max(p95s), 3),
                                "boot95_of_median": [round(x, 3) for x in boot_ci_stat(p95s, np.median, rng)]},
            "within_run_boot95_p50": [[round(x, 3) for x in r["p50_boot95"]] for r in rs],
            "cv_pct_across_runs_p50": round(100.0 * float(np.std(p50s, ddof=1)) / float(np.mean(p50s)), 2)
            if len(p50s) > 1 and np.mean(p50s) > 0 else None,
        }
    ref = variants[0]
    paired: Dict[str, object] = {}
    for v in variants[1:]:
        by_rep = {}
        for r in runs:
            by_rep.setdefault(r["repeat"], {})[r["variant"]] = r
        d50, d95 = [], []
        for rep in sorted(by_rep):
            if ref in by_rep[rep] and v in by_rep[rep]:
                d50.append(float(by_rep[rep][v]["p50_ms"]) - float(by_rep[rep][ref]["p50_ms"]))
                d95.append(float(by_rep[rep][v]["p95_ms"]) - float(by_rep[rep][ref]["p95_ms"]))
        if not d50:
            continue
        paired[f"{v}_minus_{ref}"] = {
            "pairs": len(d50), "p50_diff_ms_per_pair": [round(x, 3) for x in d50],
            "p50_diff_median_ms": round(float(np.median(d50)), 3),
            "p50_diff_min_ms": round(min(d50), 3), "p50_diff_max_ms": round(max(d50), 3),
            "p50_diff_boot95_of_median": [round(x, 3) for x in boot_ci_stat(d50, np.median, rng)],
            "p95_diff_median_ms": round(float(np.median(d95)), 3),
            "p95_diff_boot95_of_median": [round(x, 3) for x in boot_ci_stat(d95, np.median, rng)],
            "ratio_p50_median": round(float(np.median([float(by_rep[rep][v]["p50_ms"]) /
                                                        float(by_rep[rep][ref]["p50_ms"])
                                                        for rep in sorted(by_rep)
                                                        if ref in by_rep[rep] and v in by_rep[rep]])), 4),
        }
    out["paired_vs_reference"] = {"reference": ref, **paired}
    return out


# =============================================================================== worker (child)
def worker_main(a: argparse.Namespace) -> int:
    src = Path(a.src).resolve()
    sys.path.insert(0, str(src))
    cores = parse_cores(a.cores)
    aff_before = sorted(os.sched_getaffinity(0))
    if cores:
        os.sched_setaffinity(0, set(cores))
    import numpy as np  # noqa: E402  (after env + affinity)
    import cv2  # noqa: E402

    cv2.setNumThreads(int(a.threads))
    import openrealityview  # noqa: E402

    pkg = Path(openrealityview.__file__).resolve()
    if src not in pkg.parents:
        print(f"WORKER_ERROR: openrealityview imported from {pkg}, expected under {src}", file=sys.stderr)
        return 3

    from openrealityview.datasets.replay import ReplayInferenceLoader  # noqa: E402
    from openrealityview.geometry import BevGridSpec  # noqa: E402
    from openrealityview.perception.pipeline import CameraGeometryPipeline  # noqa: E402

    loader = ReplayInferenceLoader(Path(a.scene_dir))
    n_scene = len(loader)
    # Pre-load every frame used by the campaign so that disk / JPEG decoding is outside the timer.
    frames = [loader[i] for i in range(n_scene)]
    spec = BevGridSpec.from_yaml(BEV_CONFIG)
    pipe = CameraGeometryPipeline.from_frame_rig(frames[0], spec, config=None)

    total = a.warmup + a.frames
    lat: List[float] = []
    load_before = loadavg_local()
    for k in range(total):
        i = k % n_scene
        if k > 0 and i == 0:
            pipe.reset()  # causal loop wrap, as Session.on_loop_wrap does
        t0 = time.perf_counter()
        out = pipe.process(frames[i])
        dt = (time.perf_counter() - t0) * 1000.0
        if str(out.mode) != "CAMERA_GEOMETRY" or "ORACLE" in str(out.depth_source).upper():
            print("WORKER_ERROR: non-camera-only output", file=sys.stderr)
            return 4
        if k >= a.warmup:
            lat.append(dt)
    load_after = loadavg_local()
    arr = np.asarray(lat, dtype=float)
    rec = {
        "schema": SCHEMA, "variant_src": str(src), "package_path": str(pkg),
        "scene_dir": str(a.scene_dir), "scene_frames": n_scene, "warmup_calls": a.warmup,
        "n_timed": int(arr.size), "timed_from_frame_index": int(a.warmup % n_scene),
        "latency_ms": [round(float(x), 4) for x in arr],
        "p50_ms": float(np.percentile(arr, 50)), "p95_ms": float(np.percentile(arr, 95)),
        "mean_ms": float(arr.mean()), "std_ms": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min_ms": float(arr.min()), "max_ms": float(arr.max()),
        "affinity_before": aff_before, "affinity_applied": sorted(os.sched_getaffinity(0)),
        "threads_env": {k: os.environ.get(k) for k in THREAD_VARS}, "cv2_threads": cv2.getNumThreads(),
        "numpy": np.__version__, "cv2": cv2.__version__, "loadavg_before_timing": load_before,
        "loadavg_after_timing": load_after, "pid": os.getpid(),
    }
    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(rec), encoding="utf-8")
    return 0


def loadavg_local() -> List[float]:
    return list(os.getloadavg())


# =============================================================================== parent (campaign)
def parse_variants(items: List[str]) -> List[tuple]:
    out = []
    for it in items:
        if "=" not in it:
            raise SystemExit(f"--variant must be NAME=SRC_DIR, got {it!r}")
        name, src = it.split("=", 1)
        p = (REPO / src).resolve() if not Path(src).is_absolute() else Path(src).resolve()
        if not (p / "openrealityview" / "__init__.py").is_file():
            raise SystemExit(f"variant {name}: {p} has no openrealityview package")
        out.append((name, p))
    if len(out) < 1:
        raise SystemExit("at least one --variant is required")
    return out


def run_main(a: argparse.Namespace) -> int:
    import numpy as np

    variants = parse_variants(a.variant) if a.variant else parse_variants(
        ["baseline=runs/baseline_p2/code/src", "candidate=src"])
    scene = Path(a.scene_dir).resolve()
    out_json = Path(a.json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    log_path = Path(a.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logf = open(log_path, "w", encoding="utf-8")

    def emit(msg: str) -> None:
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    host = host_record()
    emit(f"# p26_latency_bench {time.strftime('%Y-%m-%d %H:%M:%S')} cmd={' '.join(sys.argv)}")
    emit(f"# host: {json.dumps(host)}")
    pre = [snapshot_load(1.0), snapshot_load(1.0)]
    emit(f"# load before campaign (2 x 1 s snapshots): {json.dumps(pre)}")
    if a.cores:
        emit(f"# affinity requested for children: {a.cores} ({parse_cores(a.cores)})")
    emit(f"# scene={scene} warmup={a.warmup} frames={a.frames} repeats={a.repeats} "
         f"threads={a.threads} order=ABAB variants={[(n, str(p)) for n, p in variants]}")
    if host.get("governors") not in (None, "NOT_READABLE") and "performance" not in host.get("governors", []):
        emit(f"# WARNING: cpu governor is {host.get('governors')} (not performance); absolute latencies are "
             f"frequency-dependent. Paired differences are still measured under the same state.")

    runs: List[Dict[str, object]] = []
    env_base = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONHASHSEED="0")
    for k in THREAD_VARS:
        env_base[k] = str(a.threads)
    tmp = out_json.parent / (out_json.stem + "_worker")
    tmp.mkdir(parents=True, exist_ok=True)
    for rep in range(a.repeats):
        for name, src in variants:              # ABAB: same order in every repeat, adjacent in time
            wj = tmp / f"{name}_r{rep}.json"
            cmd = [sys.executable, str(Path(__file__).resolve()), "worker", "--src", str(src),
                   "--scene-dir", str(scene), "--warmup", str(a.warmup), "--frames", str(a.frames),
                   "--threads", str(a.threads), "--out-json", str(wj)]
            if a.cores:
                cmd += ["--cores", a.cores]
            env = dict(env_base, PYTHONPATH=str(src))
            sampler = LoadSampler(1.0)
            la_before = loadavg()
            sampler.start()
            t0 = time.perf_counter()
            res = subprocess.run(cmd, env=env, cwd=str(REPO), capture_output=True, text=True)
            wall = time.perf_counter() - t0
            sampler.stop()
            if res.returncode != 0:
                raise SystemExit(f"worker failed: variant={name} repeat={rep} rc={res.returncode}\n"
                                 f"{res.stderr[-3000:]}")
            rec = json.loads(wj.read_text(encoding="utf-8"))
            rec.update(variant=name, repeat=rep, child_wall_s=round(wall, 2), loadavg_before_child=la_before,
                       loadavg_after_child=loadavg(), load_samples_during_child=sampler.samples,
                       busy_pct_during_child=[s["machine_busy_pct"] for s in sampler.samples
                                              if s["machine_busy_pct"] is not None])
            # per-run bootstrap CI of p50 over the n timed calls (2000 resamples, seed fixed per run)
            arr = np.asarray(rec["latency_ms"], dtype=float)
            rng = np.random.default_rng(a.boot_seed + 97 * rep + (0 if name == variants[0][0] else 1))
            rec["p50_boot95"] = boot_ci_stat(arr, lambda x: np.percentile(x, 50), rng)
            runs.append(rec)
            busy = rec["busy_pct_during_child"]
            emit(f"run rep={rep} variant={name} n={rec['n_timed']} p50={rec['p50_ms']:.2f} "
                 f"p95={rec['p95_ms']:.2f} mean={rec['mean_ms']:.2f} std={rec['std_ms']:.2f} "
                 f"p50_boot95={[round(x, 2) for x in rec['p50_boot95']]} child_wall_s={rec['child_wall_s']} "
                 f"loadavg_before={la_before} loadavg_after={loadavg()} "
                 f"machine_busy_pct_during(min/med/max)={(min(busy), sorted(busy)[len(busy)//2], max(busy)) if busy else None} "
                 f"affinity={rec['affinity_applied'][:16]}{'...' if len(rec['affinity_applied']) > 16 else ''}")
            top_seen: Dict[str, float] = {}
            for s in sampler.samples:
                for row in s["top"]:
                    key = f"{row['comm']}(uid {row['uid']})"
                    top_seen[key] = max(top_seen.get(key, 0.0), row["cpu_pct"])
            emit(f"    top CPU consumers during child (max over samples, %): "
                 f"{sorted(top_seen.items(), key=lambda kv: -kv[1])[:5]}")

    summary = summarize_runs(runs, a.boot_seed)
    post = [snapshot_load(1.0), snapshot_load(1.0)]
    emit(f"# load after campaign (2 x 1 s snapshots): {json.dumps(post)}")
    emit("# SUMMARY " + json.dumps(summary, indent=1))
    result = {"schema": SCHEMA, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "argv": sys.argv,
              "host": host, "load_before": pre, "load_after": post,
              "config": {"scene": str(scene), "warmup": a.warmup, "frames": a.frames, "repeats": a.repeats,
                         "threads": a.threads, "cores": a.cores, "boot_seed": a.boot_seed,
                         "variants": [(n, str(p)) for n, p in variants], "order": "ABAB"},
              "summary": summary, "runs": runs}
    out_json.write_text(json.dumps(result, indent=1), encoding="utf-8")
    emit(f"# wrote {out_json}")
    logf.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="campaign: variants interleaved ABAB over repeats")
    r.add_argument("--variant", action="append", help="NAME=SRC_DIR (repeatable; first = reference)")
    r.add_argument("--scene-dir", default=str(DEFAULT_SCENE))
    r.add_argument("--warmup", type=int, default=20, help="untimed process() calls per child")
    r.add_argument("--frames", type=int, default=200, help="timed process() calls per child (sample size n)")
    r.add_argument("--repeats", type=int, default=5)
    r.add_argument("--threads", type=int, default=1, help="OMP/MKL/OPENBLAS/NUMEXPR/cv2 threads in children")
    r.add_argument("--cores", default=None, help="affinity for children, e.g. 0-3 (default: no pinning)")
    r.add_argument("--boot-seed", type=int, default=2026)
    r.add_argument("--json", required=True)
    r.add_argument("--log", required=True)

    w = sub.add_parser("worker", help="child: time one variant on one scene")
    w.add_argument("--src", required=True)
    w.add_argument("--scene-dir", required=True)
    w.add_argument("--warmup", type=int, required=True)
    w.add_argument("--frames", type=int, required=True)
    w.add_argument("--threads", type=int, default=1)
    w.add_argument("--cores", default=None)
    w.add_argument("--out-json", required=True)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd == "run":
        return run_main(a)
    return worker_main(a)


if __name__ == "__main__":
    sys.exit(main())
