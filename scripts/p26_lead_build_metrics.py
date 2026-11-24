#!/usr/bin/env python
"""Build docs/P26_METRICS.json from the P26 result files (Lead integration step). Reads only; writes one JSON.

Usage (repo root):  .venv/bin/python scripts/p26_lead_build_metrics.py --out docs/P26_METRICS.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

KEYS = [
    "depth.absrel.ground", "depth.absrel.obstacle", "depth.absrel.vehicle",
    "depth.rmse_m.ground", "depth.rmse_m.obstacle", "depth.rmse_m.vehicle",
    "depth.absrel.vehicle.bin0", "depth.absrel.vehicle.bin1", "depth.absrel.vehicle.bin2", "depth.absrel.vehicle.bin3",
    "bias.vehicle_signed_median.ALL",
    "dyn.precision", "dyn.recall.r16", "dyn.recall.r25", "dyn.false_per_frame",
    "trk.mota.r16", "trk.idf1.r16",
    "bev.drivable.iou_pooled", "bev.static.iou_pooled", "bev.dynamic.iou_pooled",
    "cov.D_unknown", "cov.mask_violation_cells", "vir.mask_violation_pixels", "depth.inferred_on_nan_px",
    "lat.p50_ms", "lat.p95_ms",
]

SPLITS = {
    "p26_tune": ("runs/p26/bench/tune", "TUNING (looked at)"),
    "p26_val": ("runs/p26/bench/val", "VALIDATION (selection only; no candidate was submitted)"),
    "p26_test": ("runs/p26/bench/test", "UNTOUCHED TEST, evaluated once by the Lead (ledger: runs/p26/TEST_RUN_LEDGER.jsonl)"),
    "p26_test_in_family": ("runs/p26/bench/test_subsets/in_family_summary.json", "re-analysis subset of the single test run (8 scenes)"),
    "p26_test_ood_radius": ("runs/p26/bench/test_subsets/ood_radius_summary.json", "re-analysis subset of the single test run (2 scenes, radii 220/450 m)"),
    "historical_p25_eval": ("runs/p26/bench/historical", "HISTORICAL_LEGACY_GENERATOR (P2.5 eval seeds 201-206; not pristine)"),
}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def find_summary(path: str) -> Path:
    p = REPO / path
    if p.is_file():
        return p
    c = sorted(p.glob("*_summary.json"))
    if len(c) != 1:
        raise SystemExit(f"expected one summary in {p}, found {c}")
    return c[0]


def pick(summary: dict) -> dict:
    m = summary["metrics"] if "metrics" in summary else summary
    out = {}
    for k in KEYS:
        if k not in m:
            out[k] = "MISSING"
            continue
        e = m[k]
        row = {"direction": e.get("direction"), "per_variant": {}, "paired_vs_reference": {}}
        for vn, pv in e.get("per_variant", {}).items():
            row["per_variant"][vn] = {"point": pv.get("point"), "ci95": pv.get("ci95")}
        for vn, d in e.get("paired_vs_reference", {}).items():
            row["paired_vs_reference"][vn] = {"diff": d.get("point_diff"), "ci95": d.get("ci95"), "verdict": d.get("verdict")}
        out[k] = row
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/P26_METRICS.json")
    a = ap.parse_args()
    res = {
        "schema": "p26_metrics/1",
        "label": "SYNTHETIC_BENCH (procedural; not real-world evidence)",
        "statistics": "paired two-stage cluster bootstrap (scenes, then frames), 2000 resamples, seed 2026, 95 % percentile CI",
        "split_manifest": {"path": "runs/p26/splits/SPLIT_MANIFEST.json", "sha256": sha(REPO / "runs/p26/splits/SPLIT_MANIFEST.json")},
        "config": {"path": "configs/p26_bench.yaml", "sha256": sha(REPO / "configs/p26_bench.yaml")},
        "freeze_record": {"path": "runs/p26/frozen/p26_test_freeze.json", "sha256": sha(REPO / "runs/p26/frozen/p26_test_freeze.json")},
        "test_ledger_lines": sum(1 for _ in open(REPO / "runs/p26/TEST_RUN_LEDGER.jsonl")),
        "variants": {"baseline": "runs/baseline_p2/code/src (frozen P2)", "p25cand": "runs/p26/frozen/p25_candidate/src (frozen P2.5 perception)"},
        "improvement_verdict": "UNSUPPORTED: p25cand == baseline on every non-latency metric on tune, val, test, historical; no P26 perception candidate was produced (P26-B2 diagnosed on tune only)",
        "splits": {},
    }
    for name, (path, label) in SPLITS.items():
        p = find_summary(path)
        s = json.loads(p.read_text())
        res["splits"][name] = {"label": label, "source": str(p.relative_to(REPO)), "source_sha256": sha(p), "metrics": pick(s)}
    abl = REPO / "runs/p26/bench/ablation"
    abl_json = sorted(abl.glob("*.json"))
    res["fidelity_ablation"] = {
        "label": "FIDELITY_ABLATION: baseline perception on legacy-generator vs fixed-generator data, same seeds 3101-3104, variation off; seed-paired bootstrap",
        "table": "runs/p26/bench/ablation/ablation_table.md",
        "sources": {str(p.relative_to(REPO)): sha(p) for p in abl_json},
    }
    lat = json.loads((REPO / "runs/p26/reliability/latency_final.json").read_text())
    res["latency_controlled"] = {"source": "runs/p26/reliability/latency_final.json", "host": lat.get("host"),
                                 "config": lat.get("config"), "summary": lat.get("summary"),
                                 "label": "controlled as far as possible on a shared host (pinned cores 0-3, 1 thread, warmup 30, 200 frames x 10 runs ABAB); foreign processes not stoppable; governor powersave"}
    ml = REPO / "runs/p26/ml"
    res["ml_cpu"] = {p.name: sha(p) for p in sorted(ml.glob("*.json"))}
    (REPO / a.out).write_text(json.dumps(res, indent=1, sort_keys=False) + "\n", encoding="utf-8")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
