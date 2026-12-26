#!/usr/bin/env python3
"""Measure the six-camera control-step rate on the rented GPU box (run-plan stage ``render_bench``).

It runs the simulator's six-camera env with ``render_backend=hardware`` on held-out maps, times the control steps and the
resets, and writes ``<run_dir>/render_bench.json``. The stage runner reads that file and REFUSES every rate-gated
stage (eval_bc_test, eval_wm_test, the collect_* stages if enabled) whose planned episodes x steps do not fit their
minute caps at the measured rate (exit 8). Nothing is trained, nothing is saved except the JSON.

Usage::

    python render_bench.py --out <run_dir>/render_bench.json --render-backend hardware [--episodes 2] [--max-steps 100]

Exit codes: 0 measured on hardware; 2 usage; 23 the renderer is software or unknown, or the simulator has no
render_backend option (rendered stages must not run); 24 the bench itself failed (too few steps, not six cameras,
exception). A software measurement is never written as ``ok: true``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXIT_OK, EXIT_USAGE, EXIT_SOFTWARE, EXIT_FAILED = 0, 2, 23, 24
N_CAMERAS = 6


def _write(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=ROOT, help="bundle root (configs/ and src/ are read from here)")
    ap.add_argument("--config", type=Path, default=None, help="default: <root>/configs/p6_eval.yaml")
    ap.add_argument("--split", default="test_heldout", choices=["val", "test_heldout"])
    ap.add_argument("--episodes", type=int, default=2, help="episodes (one reset each); default 2")
    ap.add_argument("--max-steps", type=int, default=100, help="control steps per episode; default 100")
    ap.add_argument("--max-wall-s", type=float, default=200.0,
                    help="wall guard for the whole bench (the stage cap is 5 min incl. engine start)")
    ap.add_argument("--render-backend", choices=["software", "hardware"], default="hardware")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    root = args.root.resolve()
    src = root / "src"
    if src.is_dir() and str(src) not in sys.path:
        sys.path.insert(0, str(src))
    base = {"schema": "p6-render-bench/1", "render_backend": args.render_backend, "hardware": False,
            "six_cameras": False, "host": platform.node(), "python": sys.version.split()[0],
            "requested": {"episodes": args.episodes, "max_steps": args.max_steps, "split": args.split,
                          "max_wall_s": args.max_wall_s}}
    if args.episodes < 1 or args.max_steps < 1 or args.max_wall_s <= 0:
        print("error: --episodes, --max-steps and --max-wall-s must be positive", file=sys.stderr)
        return EXIT_USAGE

    from openrealityview.closed_loop.config import env_config_for, load_eval_config, load_splits, load_yaml, \
        resolve_seeds, canonical_sha256  # noqa: E402
    from openrealityview.closed_loop.render import (  # noqa: E402
        RenderBackendError, RenderRefused, host_load, is_software_renderer, measure_render_rate,
        require_render_backend, apply_render_backend,
    )

    cfg_path = args.config or (root / "configs" / "p6_eval.yaml")
    try:
        cfg = load_eval_config(cfg_path)
        md_cfg = load_yaml(Path(cfg["_paths"]["metadrive"]))
        splits = load_splits(Path(cfg["_paths"]["metadrive"]))
        seeds = resolve_seeds(splits, args.split, int(args.episodes))
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: configuration: {exc}", file=sys.stderr)
        return EXIT_USAGE

    try:
        require_render_backend(args.render_backend, render=True)
    except RenderBackendError as exc:
        _write(args.out, dict(base, ok=False, status="UNSUPPORTED", reason=str(exc)))
        print(f"REFUSED: {exc}", file=sys.stderr)
        return EXIT_SOFTWARE

    env_cfg = env_config_for(md_cfg, splits, args.split, max_steps=args.max_steps, render=True,
                             overrides=cfg.get("env_overrides") or {})
    env_cfg = apply_render_backend(env_cfg, args.render_backend)
    constant = cfg.get("constant_action", [0.0, 0.2])
    base.update({"env_config_sha256": canonical_sha256(env_cfg), "map_seeds": list(seeds)})
    load_start = host_load()
    created = {}

    from openrealityview.sim.metadrive_env import P6MetaDriveEnv  # noqa: E402  (imports the simulator stack)

    def env_factory():
        env = P6MetaDriveEnv(env_cfg)
        created["n_cameras"] = len(getattr(env, "camera_names", ()) or ())
        return env

    try:
        res = measure_render_rate(env_factory, seeds=seeds, max_steps=args.max_steps, episodes=args.episodes,
                                  action=constant, max_wall_s=args.max_wall_s,
                                  require_hardware=args.render_backend == "hardware")
    except RenderRefused as exc:
        _write(args.out, dict(base, ok=False, status="SOFTWARE_RENDERER", gl_renderer=exc.renderer,
                              reason=str(exc), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
        print(f"FAIL: {exc}. Rendered stages cannot run on this renderer.", file=sys.stderr)
        return EXIT_SOFTWARE
    except Exception as exc:  # the bench failed: record it, never write a rate
        _write(args.out, dict(base, ok=False, status="FAILED", reason=f"{type(exc).__name__}: {str(exc)[:300]}",
                              utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
        print(f"FAIL: render bench: {type(exc).__name__}: {str(exc)[:300]}", file=sys.stderr)
        return EXIT_FAILED

    n_cam = created.get("n_cameras", 0)
    hardware = args.render_backend == "hardware" and not is_software_renderer(res["gl_renderer"])
    ok = hardware and n_cam == N_CAMERAS
    status = "MEASURED" if ok else ("NOT_HARDWARE" if not hardware else "NOT_SIX_CAMERAS")
    record = dict(base, **res, n_cameras=n_cam, six_cameras=n_cam == N_CAMERAS, hardware=hardware,
                  ok=ok, status=status,
                  load_start=load_start, load_end=host_load(),
                  utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  note=("MEASURED on this box with the env's own rendering. The stage runner converts it to minutes "
                        "with each stage's rate_gate (release/p6/run_plan.yaml)"))
    _write(args.out, record)
    print(f"render bench: status={record['status']} renderer={res['gl_renderer']!r} "
          f"steps_per_s={res['steps_per_s']} reset_s_median={res['reset_s_median']} n_steps={res['n_steps']} "
          f"cameras={n_cam}")
    if not ok:
        print("FAIL: not a six-camera hardware measurement; the rate gate will refuse rendered stages.",
              file=sys.stderr)
        return EXIT_SOFTWARE if not hardware else EXIT_FAILED
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
