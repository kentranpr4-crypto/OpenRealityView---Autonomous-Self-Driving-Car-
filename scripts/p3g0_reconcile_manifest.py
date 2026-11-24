#!/usr/bin/env python
"""P3-G0 manifest reconciliation (A5): explain the 7 mismatches of runs/baseline_p2/MANIFEST.sha256 WITHOUT editing it.

Label: SYNTHETIC_BENCH (no new numbers; this checks existing files). Writes ONLY under
runs/p3g0/manifest_reconciliation/: a JSON with the evidence and an addendum manifest (ADDENDUM.sha256, sha256sum
format) that pins the CURRENT bytes of the 7 files. The old manifest and the 7 files are only read.

Usage (repo root)::

    .venv/bin/python scripts/p3g0_reconcile_manifest.py write    # evidence JSON + ADDENDUM.sha256
    .venv/bin/python scripts/p3g0_reconcile_manifest.py verify   # old manifest still 93 OK / 7 FAIL; addendum matches
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OLD_MANIFEST = REPO / "runs" / "baseline_p2" / "MANIFEST.sha256"
P26_PRESERVED = REPO / "runs" / "p26" / "PRESERVED_PRE_P26.sha256"
P3G0_PRESERVED = REPO / "runs" / "p3g0" / "PRESERVED_PRE_P3G0.sha256"
OUT = REPO / "runs" / "p3g0" / "manifest_reconciliation"
EVIDENCE = OUT / "RECONCILIATION_EVIDENCE.json"
ADDENDUM = OUT / "ADDENDUM.sha256"
EXPECTED_MISMATCH = [
    "runs/p25/baseline/eval_summary.json",
    "runs/p25/baseline/fixture_summary.json",
    "runs/p25/baseline/tune_summary.json",
    "runs/p25/compare_baseline_vs_candidate/eval_summary.json",
    "runs/p25/compare_baseline_vs_candidate/fixture_summary.json",
    "runs/p25/compare_baseline_vs_candidate/tune_summary.json",
    "runs/p25/sanity_baseline_vs_baseline/eval_summary.json",
]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_list(path: Path) -> dict:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) == 2 and len(parts[0]) == 64:
            out[parts[1].strip()] = parts[0]
    return out


def utc(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


def cmd_write(_a) -> int:
    if EVIDENCE.exists() or ADDENDUM.exists():
        print("REFUSED: reconciliation outputs exist; never overwrite evidence")
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    old = read_list(OLD_MANIFEST)
    p26 = read_list(P26_PRESERVED)
    p3 = read_list(P3G0_PRESERVED)
    man_mtime = os.stat(OLD_MANIFEST).st_mtime
    rows, mism = [], []
    for rel, old_hash in sorted(old.items()):
        p = REPO / rel
        if not p.is_file():
            rows.append({"file": rel, "old_sha256": old_hash, "status": "MISSING"})
            continue
        cur = sha(p)
        st = p.stat()
        if cur == old_hash:
            continue
        mism.append(rel)
        rows.append({
            "file": rel,
            "old_sha256_in_manifest": old_hash,
            "current_sha256": cur,
            "file_mtime_utc": utc(st.st_mtime),
            "file_bytes": st.st_size,
            "manifest_mtime_utc": utc(man_mtime),
            "seconds_after_manifest": round(st.st_mtime - man_mtime, 1),
            "same_as_P26_preserved_list": p26.get(rel) == cur,
            "same_as_P3G0_preserved_list": p3.get(rel) == cur,
            "raw_counterpart_unchanged": (rel.replace("_summary.json", ".json") in old and
                                          sha(REPO / rel.replace("_summary.json", ".json")) ==
                                          old[rel.replace("_summary.json", ".json")])
            if rel.endswith("_summary.json") else None,
        })
    if sorted(mism) != sorted(EXPECTED_MISMATCH):
        raise SystemExit(f"unexpected mismatch set: {sorted(mism)}")
    total = len(old)
    evidence = {
        "schema": "p3g0_manifest_reconciliation/1",
        "label": "SYNTHETIC_BENCH",
        "old_manifest": OLD_MANIFEST.relative_to(REPO).as_posix(),
        "old_manifest_sha256": sha(OLD_MANIFEST),
        "old_manifest_mtime_utc": utc(man_mtime),
        "entries": total,
        "mismatches": len(mism),
        "matches": total - len(mism),
        "files": rows,
        "note": ("The pre-rewrite bytes of these 7 files do not exist anywhere in the repository (no copy, no hash "
                 "elsewhere). The rewrite is recorded only by the files' mtimes (13:29:14-13:29:32 local, 1-4 minutes after "
                 "the manifest at 13:28:11 local). Numeric values reproduce from the raw files (see RECONCILIATION.md)."),
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    EVIDENCE.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [f"{sha(REPO / rel)}  {rel}" for rel in sorted(old) if (REPO / rel).is_file()]
    # addendum pins every file the old manifest lists, with its CURRENT bytes (7 differ from the old manifest)
    ADDENDUM.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"evidence={EVIDENCE.relative_to(REPO)} mismatches={len(mism)} addendum_lines={len(lines)}")
    return 0


def cmd_verify(_a) -> int:
    ok = True
    old = read_list(OLD_MANIFEST)
    bad = [rel for rel, h in old.items() if (REPO / rel).is_file() and sha(REPO / rel) != h]
    print(f"old manifest: {len(old) - len(bad)} OK, {len(bad)} differ")
    ok &= sorted(bad) == sorted(EXPECTED_MISMATCH)
    add = read_list(ADDENDUM)
    addm = [rel for rel, h in add.items() if sha(REPO / rel) != h]
    print(f"addendum: {len(add)} lines, {len(addm)} mismatches")
    ok &= not addm and len(add) == len(old)
    ev = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    ok &= ev["mismatches"] == len(EXPECTED_MISMATCH)
    print("VERDICT", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("write").set_defaults(func=cmd_write)
    sub.add_parser("verify").set_defaults(func=cmd_verify)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
