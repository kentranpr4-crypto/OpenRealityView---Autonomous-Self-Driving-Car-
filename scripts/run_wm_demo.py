#!/usr/bin/env python3
"""Serve the Reality View "World model (P6)" tab for one offline trace. Loopback only (127.0.0.1).

The trace comes from scripts/p6_make_wm_trace.py (OPEN_LOOP_REPLAY of a checkpoint planner on recorded frames). The
server also serves the same P6 scene through the camera-only replay source (precompute off), so the dashboard's
other tabs load. The ORACLE_DEBUG tab stays on its own endpoints and is not used by the world-model tab.

Usage:
    CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/run_wm_demo.py \\
        --trace runs/p6/s2c/trace_smoke --scene runs/p6/data/tiny/scenes/p6_val_01000 [--port 8765] [--open]
    then open http://127.0.0.1:8765/#wm

Safety: --host accepts only 127.0.0.1 (no option to expose the server). The scene given must be the scene the trace
was built from. No GPU, no simulator, no download.

Exit codes: 0 served (until Ctrl-C) | 2 refused (bad trace, scene mismatch, usage)
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import webbrowser
from pathlib import Path
from typing import List, Optional

REPO = Path(__file__).resolve().parents[1]
_SRC = REPO / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))  # allow running from a checkout without an editable install

LOOPBACK = "127.0.0.1"
EXIT_OK, EXIT_REFUSED = 0, 2


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Reality View world-model (P6) tab, offline trace, loopback only.")
    p.add_argument("--trace", required=True, help="trace directory written by scripts/p6_make_wm_trace.py")
    p.add_argument("--scene", required=True, help="the P6 scene directory the trace was built from")
    p.add_argument("--host", default=LOOPBACK, choices=[LOOPBACK], help="bind address (only 127.0.0.1 is allowed)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--open", action="store_true", help="open the world-model tab in a browser")
    p.add_argument("--frontend-dist", default=None, help="frontend build dir (default frontend/dist)")
    p.add_argument("--log-level", default="warning")
    return p.parse_args(argv)


def check_pair(trace_dir: Path, scene_dir: Path) -> Optional[str]:
    """None if the trace was built from this scene; otherwise the reason to refuse."""
    from openrealityview.server.worldmodel_schemas import TRACE_JSON

    trace_json = trace_dir / TRACE_JSON
    if not trace_json.is_file():
        return f"no {TRACE_JSON} in {trace_dir} (build it with scripts/p6_make_wm_trace.py)"
    if not (scene_dir / "metadata.json").is_file():
        return f"{scene_dir} is not a scene directory (no metadata.json)"
    meta = json.loads(trace_json.read_text(encoding="utf-8"))
    recorded = Path(str((meta.get("scene") or {}).get("path", ""))).resolve()
    if recorded != scene_dir.resolve():
        return f"the trace was built from {recorded}, not from {scene_dir.resolve()}"
    scene_id = json.loads((scene_dir / "metadata.json").read_text(encoding="utf-8")).get("scene_id", scene_dir.name)
    if scene_id != (meta.get("scene") or {}).get("scene_id"):
        return f"scene_id {scene_id!r} does not match the trace's scene_id"
    return None


def build_app(trace_dir: Path, scene_dir: Path, frontend_dist: Optional[str]):
    from openrealityview.server.app import create_app
    from openrealityview.server.session import load_server_config

    cfg = load_server_config(None, source="replay", data_dir=str(scene_dir), precompute=False,
                             frontend_dist=frontend_dist)
    trusted = ["127.0.0.1", "localhost"]
    return create_app(cfg, trusted_hosts=trusted, wm_trace_dir=trace_dir)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    trace_dir = Path(args.trace).resolve()
    scene_dir = Path(args.scene).resolve()
    reason = check_pair(trace_dir, scene_dir)
    if reason is not None:
        print(f"REFUSED: {reason}", file=sys.stderr)
        return EXIT_REFUSED
    import uvicorn

    from openrealityview.server.worldmodel_routes import WmTraceError

    try:
        app = build_app(trace_dir, scene_dir, args.frontend_dist)
    except WmTraceError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    url = f"http://{args.host}:{args.port}/#wm"
    print(f"OpenRealityView world-model tab: {url}", flush=True)
    print(f"  trace={trace_dir}  scene={scene_dir.name}  labels: OPEN_LOOP_REPLAY, KINEMATIC_APPROX, SIMULATOR_METADRIVE",
          flush=True)
    print(f"  API: http://{args.host}:{args.port}/api/v1/wm/status   (Ctrl-C to stop)", flush=True)
    if args.open:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level, lifespan="on")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
