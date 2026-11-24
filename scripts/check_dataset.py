#!/usr/bin/env python3
"""Validate a dataset directory or a single scene directory. Exits non-zero on any error.

Usage:
    .venv/bin/python scripts/check_dataset.py examples/fixture
    .venv/bin/python scripts/check_dataset.py DATA=examples/fixture          # make-style is also accepted
    .venv/bin/python scripts/check_dataset.py examples/fixture/scenes/scene_0000 --json

Exit codes: 0 = PASS, 1 = validation FAILED, 2 = usage / path error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
try:
    import openrealityview  # noqa: F401
except ImportError:
    sys.path.insert(0, str(REPO / "src"))

from openrealityview.datasets.replay import DEFAULT_SKEW_TOLERANCE_S  # noqa: E402
from openrealityview.datasets.validate import validate_target  # noqa: E402


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    argv = [a[len("DATA="):] if a.startswith("DATA=") else a for a in argv]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", help="dataset dir (contains scenes/) or scene dir (contains metadata.json)")
    p.add_argument("--skew-tolerance-s", type=float, default=DEFAULT_SKEW_TOLERANCE_S)
    p.add_argument("--no-targets", action="store_true", help="skip targets/ checks (inference-only data)")
    p.add_argument("--json", action="store_true", help="print a JSON report instead of text")
    args = p.parse_args(argv)

    path = Path(args.data)
    if not path.exists():
        print(f"error: {path} does not exist", file=sys.stderr)
        return 2
    report = validate_target(path, skew_tolerance_s=args.skew_tolerance_s, check_targets=not args.no_targets)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True, default=str))
    else:
        print(report.to_text())
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
