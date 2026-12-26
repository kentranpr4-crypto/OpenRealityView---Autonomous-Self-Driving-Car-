#!/usr/bin/env python3
"""Run the OpenRealityView browser demo, or a headless benchmark.

Examples
    .venv/bin/python scripts/run_demo.py --source replay --data examples/fixture/scenes/scene_0000 --no-browser
    .venv/bin/python scripts/run_demo.py --source synthetic
    .venv/bin/python scripts/run_demo.py --bench --source replay --data examples/fixture/scenes/scene_0000

Safety defaults
    * Binds 127.0.0.1 only. A non-loopback host is refused unless --allow-nonlocal-host is given
      (that is an explicit, user-authorised exposure, never a default).
    * No GPU, no downloads, no CARLA. Everything runs on the local CPU.

Labels
    Every page and API response carries SYNTHETIC_FIXTURE / CAMERA_GEOMETRY / NEURAL_UNTRAINED /
    ORACLE_DEBUG labels as appropriate. The demo is not evidence of real-world perception.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import socket
import statistics
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
_SRC = REPO / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))  # allow running from a checkout without an editable install

LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def _parse(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OpenRealityView browser demo (CPU only).")
    p.add_argument("--source", choices=["synthetic", "replay"], default=None,
                   help="data source (default: configs/demo.yaml server.source)")
    p.add_argument("--data", default=None, help="scene directory for --source replay")
    p.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    p.add_argument("--config", default=str(REPO / "configs" / "demo.yaml"))
    p.add_argument("--allow-nonlocal-host", action="store_true",
                   help="permit a non-loopback --host (exposes the server on the network; needs user approval)")
    p.add_argument("--pipeline-factory", default=None,
                   help="optional 'module:callable' overriding the CAMERA_GEOMETRY pipeline factory (dev/test)")
    p.add_argument("--frontend-dist", default=None, help="frontend build dir (default frontend/dist)")
    p.add_argument("--bench", action="store_true", help="headless benchmark instead of serving")
    p.add_argument("--bench-seconds", type=float, default=5.0, help="WebSocket measurement window per run")
    p.add_argument("--log-level", default="warning")
    p.add_argument("--wm-trace", default=None,
                   help="P6 world-model trace directory (scripts/p6_make_wm_trace.py output); enables /api/v1/wm")
    return p.parse_args(argv)


def _load_factory(spec: Optional[str]):
    if not spec:
        return None
    mod_name, _, attr = spec.partition(":")
    if not mod_name or not attr:
        raise SystemExit("--pipeline-factory must look like 'module:callable'")
    fn = getattr(importlib.import_module(mod_name), attr)
    if not callable(fn):
        raise SystemExit(f"{spec} is not callable")
    return fn


def _build_app(args: argparse.Namespace):
    from openrealityview.server.app import create_app
    from openrealityview.server.session import load_server_config

    cfg = load_server_config(args.config, source=args.source, data_dir=args.data,
                             frontend_dist=args.frontend_dist)
    if cfg.source == "replay" and not cfg.data_dir:
        raise SystemExit("--source replay needs --data <scene_dir>")
    if cfg.source == "replay" and not (Path(cfg.data_dir) / "metadata.json").is_file():
        raise SystemExit(f"--data {cfg.data_dir}: not a scene directory (no metadata.json)")
    trusted = sorted({"127.0.0.1", "localhost", "::1", args.host})
    wm_trace = getattr(args, "wm_trace", None)
    if wm_trace and not (Path(wm_trace) / "trace.json").is_file():
        raise SystemExit(f"--wm-trace {wm_trace}: no trace.json (write one with scripts/p6_make_wm_trace.py)")
    return create_app(cfg, pipeline_factory=_load_factory(args.pipeline_factory), trusted_hosts=trusted,
                      wm_trace_dir=wm_trace)


def _url(host: str, port: int) -> str:
    return f"http://{host}:{port}/"


def serve(args: argparse.Namespace) -> int:
    import uvicorn

    if args.host not in LOOPBACK and not args.allow_nonlocal_host:
        print(f"REFUSED: --host {args.host} is not loopback. Non-local binding needs explicit approval "
              "(--allow-nonlocal-host). Use 127.0.0.1.", file=sys.stderr)
        return 2
    app = _build_app(args)
    cfg = app.state.config
    url = _url(args.host, args.port)
    print(f"OpenRealityView demo: {url}", flush=True)
    print(f"  source={cfg.source} data={cfg.data_dir or 'live simulator'} "
          f"label={'SYNTHETIC_FIXTURE' if app.state.session.source.is_synthetic_fixture else 'REPLAY_DATASET'}",
          flush=True)
    print(f"  API: {url}api/v1/status   (Ctrl-C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level, lifespan="on")
    return 0


# --------------------------------------------------------------------------- benchmark


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _env_note() -> Dict[str, Any]:
    import numpy as np

    try:
        load = os.getloadavg()
    except OSError:
        load = (float("nan"),) * 3
    return {"python": sys.version.split()[0], "numpy": np.__version__, "cpus": os.cpu_count(),
            "loadavg_1_5_15": [round(x, 2) for x in load],
            "note": "CPU only; shared host. Load average is reported so contention is visible."}


def _pct(vals: List[float], q: float) -> Optional[float]:
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * q / 100.0
    f, c = int(k), min(int(k) + 1, len(s) - 1)
    return round(s[f] + (s[c] - s[f]) * (k - f), 3)


def bench(args: argparse.Namespace) -> int:
    import uvicorn
    from openrealityview.server.schemas import ViewParams

    results: Dict[str, Any] = {"env": _env_note()}
    app = _build_app(args)
    session = app.state.session
    cfg = app.state.config
    results["source"] = {"source": cfg.source, "data": cfg.data_dir, "frame_count": session.frame_count,
                         "label": session.source.data_label}

    # 1) per-frame CAMERA_GEOMETRY pipeline time: one cold causal pass over all frames
    t0 = time.perf_counter()
    session.start()
    done = session.wait_precompute(timeout=1800)
    pass_s = time.perf_counter() - t0
    st = session.pipeline_ms_stats()
    state, reason = session.pipeline_state()
    results["pipeline"] = {
        "state": state, "reason": reason, "precompute_complete": bool(done),
        "pass_wall_s": round(pass_s, 3), "per_frame_ms_p50": _pct([x for x in session._per_frame_ms], 50),
        "per_frame_ms_p95": _pct([x for x in session._per_frame_ms], 95),
        "frames_processed": len(session._per_frame_ms),
        "name": session._pipeline_name,
    }

    # 2) view render latency at several virtual poses (uncached: distinct pose x frame keys)
    poses = [
        ViewParams(yaw_deg=0, pitch_deg=35, height_m=7, follow_distance_m=12, fov_h_deg=60),
        ViewParams(yaw_deg=60, pitch_deg=35, height_m=7, follow_distance_m=12, fov_h_deg=60),
        ViewParams(yaw_deg=-60, pitch_deg=45, height_m=8, follow_distance_m=15, fov_h_deg=60),
        ViewParams(yaw_deg=150, pitch_deg=25, height_m=6, follow_distance_m=9, fov_h_deg=60),
        ViewParams(yaw_deg=0, pitch_deg=60, height_m=9, follow_distance_m=20, fov_h_deg=60),
        ViewParams(yaw_deg=90, pitch_deg=30, height_m=5.5, follow_distance_m=7, fov_h_deg=60),
    ]
    results["view_latency_ms"] = {}
    for mode in ("CAMERA_GEOMETRY", "NEURAL_UNTRAINED"):
        lat: List[float] = []
        errors: List[str] = []
        for k, pose in enumerate(poses):
            for fi in range(min(3, session.frame_count)):
                idx = (fi + k) % session.frame_count
                try:
                    _, info = session.view_jpeg(idx, mode, pose)
                    lat.append(float(info["latency_ms"]))
                except Exception as exc:  # noqa: BLE001 - report, do not hide
                    errors.append(f"{type(exc).__name__}: {exc}"[:200])
                    break
            if errors:
                break
        results["view_latency_ms"][mode] = {
            "n": len(lat), "p50": _pct(lat, 50), "p95": _pct(lat, 95),
            "mean": round(statistics.fmean(lat), 3) if lat else None,
            "error": errors[0] if errors else None,
        }

    # 3) WebSocket frame delivery rate, headless client against a real uvicorn server on loopback
    from websockets.sync.client import connect

    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error", lifespan="on")
    server = uvicorn.Server(config)
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    t_wait = time.time() + 30
    while not server.started and time.time() < t_wait:
        time.sleep(0.05)
    if not server.started:
        raise SystemExit("benchmark server did not start")
    results["ws_delivery"] = {}
    try:
        for label, subscribe in (("frame_events_only", None), ("frame_events_plus_neural_view_jpeg", ["view"])):
            ws = connect(f"ws://127.0.0.1:{port}/api/v1/stream", max_size=32 * 1024 * 1024, open_timeout=10)
            errors_seen: List[str] = []
            try:
                ws.recv(timeout=10)  # hello
                if subscribe:
                    # NEURAL_UNTRAINED is used for the view run: CAMERA_GEOMETRY may be unavailable.
                    ws.send(json.dumps({"type": "mode", "mode": "NEURAL_UNTRAINED", "ref": "bench-mode"}))
                    ws.send(json.dumps({"type": "subscribe", "binary": subscribe, "ref": "bench"}))
                # warm-up 1 s, then measure for bench_seconds
                t_end_warm = time.time() + 1.0
                while time.time() < t_end_warm:
                    ws.recv(timeout=5)
                frames = 0
                views = 0
                binary = 0
                first_frame_ids: List[int] = []
                last_dropped = 0
                t_start = time.perf_counter()
                while time.perf_counter() - t_start < float(args.bench_seconds):
                    msg = ws.recv(timeout=5)
                    if isinstance(msg, (bytes, bytearray)):
                        binary += 1
                        continue
                    data = json.loads(msg)
                    if data.get("type") == "frame":
                        frames += 1
                        last_dropped = data.get("dropped_frame_events", last_dropped)
                        if len(first_frame_ids) < 25:
                            first_frame_ids.append(data["frame_id"])
                    elif data.get("type") == "view":
                        views += 1
                    elif data.get("type") == "error" and len(errors_seen) < 3:
                        errors_seen.append(f"{data.get('code')}: {data.get('message', '')[:160]}")
                elapsed = time.perf_counter() - t_start
                results["ws_delivery"][label] = {
                    "window_s": round(elapsed, 3),
                    "frame_events": frames, "frame_events_per_s": round(frames / elapsed, 2),
                    "binary_messages": binary, "view_events": views,
                    "dropped_frame_events_reported": last_dropped,
                    "error_events_seen": errors_seen,
                    "frame_id_sequence_head": first_frame_ids[:12],
                }
            finally:
                ws.close()
        status = app.state.session.status(oracle_available=app.state.oracle_store.available,
                                          renderer_info=app.state.session.renderer_info())
        results["server_status_after"] = {"ws": status.ws.model_dump(), "measurements": status.measurements.model_dump()}
    finally:
        server.should_exit = True
        th.join(timeout=15)
    print(json.dumps(results, indent=2, default=str))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse(argv)
    if args.bench:
        return bench(args)
    return serve(args)


if __name__ == "__main__":
    raise SystemExit(main())
