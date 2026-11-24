#!/usr/bin/env python3
"""CARLA collection entry point. Fails helpfully unless a pinned module AND a matching server are present.

Exit codes:
    0  reserved (not reachable in this revision)
    3  `carla` Python module not installed
    4  server unreachable or version pin mismatch
    5  server and module verified, but the scenario/collection loop is NOT implemented in this revision

Nothing is collected or written by this script in this revision. The adapter primitives
(synchronous mode with restore, bounded sensor queues, frame-gated ticks) are in
src/openrealityview/datasets/carla_adapter.py and are unit-tested with a fake module only.

Usage: .venv/bin/python scripts/collect_carla.py [--carla-version 1.0] [--host localhost] [--port 2000]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
try:
    import openrealityview  # noqa: F401
except ImportError:
    sys.path.insert(0, str(REPO / "src"))

from openrealityview.datasets import carla_adapter as ca  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(REPO / "configs" / "carla.yaml"))
    p.add_argument("--carla-version", default=None, help="override the pinned version (must be supported)")
    p.add_argument("--host", default=None)
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--out", default=None, help="output dataset dir (unused until collection is implemented)")
    args = p.parse_args(argv)

    cfg = ca.load_carla_config(args.config)
    pin = args.carla_version or cfg["carla_version"]
    host = args.host or cfg["connection"]["host"]
    port = args.port or cfg["connection"]["port"]
    timeout = float(cfg["connection"]["timeout_s"])

    try:
        carla_mod = ca.import_carla()
    except ca.CarlaUnavailableError as exc:
        print(f"[collect_carla] BLOCKED: {exc}", file=sys.stderr)
        print("[collect_carla] Use the synthetic path instead: .venv/bin/python scripts/generate_fixture.py",
              file=sys.stderr)
        return 3

    try:
        client = carla_mod.Client(host, port)
        client.set_timeout(timeout)
        versions = ca.check_versions(carla_mod, client, pin)
    except ca.CarlaVersionError as exc:
        print(f"[collect_carla] REFUSED (version): {exc}", file=sys.stderr)
        return 4
    except Exception as exc:  # noqa: BLE001 - connection errors vary by backend
        print(f"[collect_carla] BLOCKED: cannot reach CARLA server at {host}:{port}: {exc}", file=sys.stderr)
        print("[collect_carla] Start a server of the pinned version yourself, or use the synthetic path.",
              file=sys.stderr)
        return 4

    print(f"[collect_carla] versions verified: {versions} (pin {pin})")
    print("[collect_carla] NOT IMPLEMENTED in this revision: the scenario spawn and collection loop is unverified.",
          file=sys.stderr)
    print("[collect_carla] Nothing was collected. See docs/DATASET_SCHEMA.md, section 'CARLA adapter status'.",
          file=sys.stderr)
    return 5


if __name__ == "__main__":
    raise SystemExit(main())
