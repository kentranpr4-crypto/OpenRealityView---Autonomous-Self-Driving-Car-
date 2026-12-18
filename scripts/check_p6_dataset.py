#!/usr/bin/env python3
"""Validate a P6 MetaDrive dataset: the ORV checks (inference + manifest + split leakage) plus the P6 additions.

Usage:
    .venv/bin/python scripts/check_p6_dataset.py runs/p6/data/tiny
    .venv/bin/python scripts/check_p6_dataset.py runs/p6/data/tiny/scenes/p6_train_00000 --json
    .venv/bin/python scripts/check_p6_dataset.py runs/p6/data/p6v2 --require-renderer-regex Intel

Exit codes: 0 = PASS, 1 = validation FAILED, 2 = usage / path error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from openrealityview.datasets.p6_validate import validate_p6_dataset  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", help="P6 dataset dir (contains scenes/) or one scene dir")
    p.add_argument("--json", action="store_true", help="print a JSON report")
    p.add_argument("--bev-yaml", default=str(REPO / "configs" / "bev.yaml"))
    p.add_argument("--require-renderer-regex", default=None,
                   help="every scene's recorded GL renderer must match this regex (e.g. 'Intel' for the local iGPU run)")
    args = p.parse_args(argv)
    path = Path(args.data)
    if not path.exists():
        print(f"error: {path} does not exist", file=sys.stderr)
        return 2
    report = validate_p6_dataset(path, bev_yaml=args.bev_yaml, require_renderer_regex=args.require_renderer_regex)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True, default=str))
    else:
        print(report.to_text())
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
