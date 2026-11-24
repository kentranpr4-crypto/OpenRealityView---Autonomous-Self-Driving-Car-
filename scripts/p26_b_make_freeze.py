#!/usr/bin/env python
"""P26-B: write the freeze record that the final test run needs (benchmark_p25.py run --split p26_test --final-test).

It only hashes files and writes one JSON (refuses to overwrite). It runs no perception and reads no test results.

Usage (repo root)::

    .venv/bin/python scripts/p26_b_make_freeze.py --out runs/p26/frozen/p26_test_freeze.json \
        --variant baseline=runs/baseline_p2/code/src --variant p25cand=runs/p26/frozen/p25_candidate/src \
        --reason "frozen candidate for the single final test evaluation"
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _harness():
    spec = importlib.util.spec_from_file_location("benchmark_p25", REPO / "scripts" / "benchmark_p25.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", action="append", required=True, help="NAME=SRC_ROOT (repeatable)")
    ap.add_argument("--split", default="p26_test")
    ap.add_argument("--config", default=str(REPO / "configs" / "p26_bench.yaml"))
    ap.add_argument("--reason", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        print(f"REFUSED: {out} exists")
        return 2
    h = _harness()
    cfg = h.load_config(a.config)
    manifest = REPO / "runs" / "p26" / "splits" / "SPLIT_MANIFEST.json"
    sidecar = REPO / "runs" / "p26" / "splits" / "SPLIT_MANIFEST.sha256"
    pinned = sidecar.read_text(encoding="utf-8").split()[0]
    actual = h.sha256_file(manifest)
    if pinned != actual:
        print("REFUSED: manifest does not match its pinned sha256")
        return 2
    cands = {}
    for item in a.variant:
        name, src = item.split("=", 1)
        p = Path(src)
        p = (REPO / p) if not p.is_absolute() else p
        cands[name] = {"src": str(p.resolve().relative_to(REPO)) if REPO in p.resolve().parents else str(p.resolve()),
                       "tree_sha256": h.code_tree_sha256(p.resolve())}
    rec = {"schema": h.FREEZE_SCHEMA, "split": a.split, "config_sha256": cfg["_sha256"],
           "manifest_sha256": actual, "candidates": cands, "reason": a.reason,
           "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    print(json.dumps(rec, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
