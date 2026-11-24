#!/usr/bin/env python
"""P26-B data ablation: seed-paired comparison of the LEGACY generator dataset vs the FIXED generator dataset.

Both datasets hold the same seeds, road radii, ego speeds and weather, with variation OFF. Only the generator
geometry differs (legacy: floating boxes, no wheels, oracle bottom 0.3 m; fixed: road-contact wheels, bottom at 0).
The same frozen baseline perception runs on both. The question: does the far vehicle depth bias of P2.5 follow the
data defect (it shrinks on the fixed data) or not?

Method: the two raw files (from ``benchmark_p25.py run --split p26_abl_*``) are combined into ONE raw file with two
variants, ``legacygen`` (reference) and ``fixedgen``. Scene ids are identical in both datasets, so the existing
paired two-stage cluster bootstrap (scenes = seeds, then frames; 2000 resamples; seed 2026) applies without change.
A few derived metrics are added (absolute signed vehicle bias: |median of (d-z)/z|), because the question is whether
the bias is closer to zero, not its sign.

Usage (repo root)::

    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/p26_data_ablation.py \
        --legacy-raw runs/p26/bench/ablation_legacygen/p26_abl_legacygen.json \
        --fixed-raw runs/p26/bench/ablation_fixedgen/p26_abl_fixedgen.json --out runs/p26/bench/ablation
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("benchmark_p25", REPO / "scripts" / "benchmark_p25.py")
bm = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bm)

CONFIG = REPO / "configs" / "p26_bench.yaml"
REF = "legacygen"
NEW = "fixedgen"

# ids of the metrics the Lead asked for (vehicle signed bias, depth by class and bin, dynamic, tracking, BEV)
KEY_IDS = [
    "bias.vehicle_signed_median.ALL", "bias.vehicle_signed_median.bin0", "bias.vehicle_signed_median.bin1",
    "bias.vehicle_signed_median.bin2", "bias.vehicle_signed_median.bin3",
    "bias.vehicle_abs_signed_median.ALL", "bias.vehicle_abs_signed_median.bin0", "bias.vehicle_abs_signed_median.bin1",
    "bias.vehicle_abs_signed_median.bin2", "bias.vehicle_abs_signed_median.bin3",
    "depth.absrel.vehicle", "depth.absrel.obstacle", "depth.absrel.ground",
    "depth.rmse_m.vehicle", "depth.rmse_m.obstacle", "depth.rmse_m.ground",
    "depth.absrel.vehicle.bin0", "depth.absrel.vehicle.bin1", "depth.absrel.vehicle.bin2", "depth.absrel.vehicle.bin3",
    "depth.absrel.obstacle.bin0", "depth.absrel.obstacle.bin1", "depth.absrel.obstacle.bin2", "depth.absrel.obstacle.bin3",
    "depth.rmse_m.vehicle.bin0", "depth.rmse_m.vehicle.bin1", "depth.rmse_m.vehicle.bin2", "depth.rmse_m.vehicle.bin3",
    "depth.rmse_m.obstacle.bin0", "depth.rmse_m.obstacle.bin1", "depth.rmse_m.obstacle.bin2", "depth.rmse_m.obstacle.bin3",
    "dyn.precision", "dyn.recall.r16", "dyn.recall.r25",
    "trk.mota.r16", "trk.mota.r25", "trk.idf1.r16", "trk.idf1.r25",
    "bev.drivable.iou_pooled", "bev.static.iou_pooled", "bev.dynamic.iou_pooled",
]


def combine(legacy_raw: dict, fixed_raw: dict) -> dict:
    """One raw with two variants on identical scene ids and frame ids (checked)."""
    if legacy_raw["scene_order"] != fixed_raw["scene_order"]:
        raise SystemExit(f"scene order differs: {legacy_raw['scene_order']} vs {fixed_raw['scene_order']}")
    if legacy_raw["config"]["sha256"] != fixed_raw["config"]["sha256"]:
        raise SystemExit("the two raw files were produced with different configs")
    for sid in legacy_raw["scene_order"]:
        a = [f["frame_id"] for f in legacy_raw["variants"]["baseline"]["scenes"][sid]["frames"]]
        b = [f["frame_id"] for f in fixed_raw["variants"]["baseline"]["scenes"][sid]["frames"]]
        if a != b:
            raise SystemExit(f"scene {sid}: frame ids differ between the datasets: {a} vs {b}")
    lv = legacy_raw["variants"]["baseline"]
    fv = fixed_raw["variants"]["baseline"]
    return {
        "schema": legacy_raw["schema"], "split": "p26_ablation_pair", "config": legacy_raw["config"],
        "bootstrap": legacy_raw["bootstrap"], "scene_order": list(legacy_raw["scene_order"]),
        "data": {REF: {"raw_split": legacy_raw["split"], "scene_dirs": {s: legacy_raw["variants"]["baseline"]["scenes"][s]["scene_dir"] for s in legacy_raw["scene_order"]}},
                 NEW: {"raw_split": fixed_raw["split"], "scene_dirs": {s: fixed_raw["variants"]["baseline"]["scenes"][s]["scene_dir"] for s in fixed_raw["scene_order"]}}},
        "variants": {REF: dict(lv), NEW: dict(fv)},
    }


def derived_specs(cfg: dict) -> list:
    """|median| of the signed vehicle relative error, per GT-depth bin and pooled (lower is better: closer to zero)."""
    sb = cfg["signed_bias"]
    lo_r, hi_r = (float(x) for x in sb["range_rel"])
    step = float(sb["bin_step"])
    K = int(round((hi_r - lo_r) / step))
    nb = len(cfg["depth"]["bins_m"]) - 1
    out = []
    for b in list(range(nb)) + ["ALL"]:
        tag = str(b)
        keys = [f"sb|veh|{tag}|h{j}" for j in range(K)]

        def fn(S, keys=keys):
            m = bm.hist_median([S[k] for k in keys], lo_r, step)
            return float(abs(m)) if np.isfinite(m) else float("nan")

        out.append({"id": f"bias.vehicle_abs_signed_median.{'bin' + tag if b != 'ALL' else 'ALL'}",
                    "direction": "lower", "kind": "add", "fn": fn, "primary": False,
                    "note": "derived: |median of (d-z)/z| over vehicle pixels (P26-B ablation); lower = closer to zero",
                    "needs": [keys[0]]})
    return out


def run_ablation(legacy_raw: dict, fixed_raw: dict, cfg: dict, n_resamples=None) -> dict:
    combined = combine(legacy_raw, fixed_raw)
    orig = bm.metric_specs
    bm.metric_specs = lambda c: orig(c) + derived_specs(c)
    try:
        summary = bm.analyse(combined, cfg, ref=REF, n_resamples=n_resamples)
    finally:
        bm.metric_specs = orig
    return summary


def table_rows(summary: dict) -> list:
    rows = []
    for mid in KEY_IDS:
        e = summary["metrics"][mid]
        lg = e["per_variant"][REF]
        fx = e["per_variant"][NEW]
        pd = e["paired_vs_reference"][NEW]
        rows.append({"id": mid, "legacy": lg["point"], "legacy_ci": lg["ci95"], "fixed": fx["point"],
                     "fixed_ci": fx["ci95"], "diff": pd["point_diff"], "diff_ci": pd["ci95"],
                     "verdict": pd["verdict"], "direction": e["direction"]})
    return rows


def _fmt(x) -> str:
    return "nan" if x is None or not np.isfinite(x) else f"{x:.4f}"


def _sfmt(x) -> str:
    return "nan" if x is None or not np.isfinite(x) else f"{x:+.4f}"


def to_markdown(rows: list, summary: dict) -> str:
    lines = [
        "| metric | legacygen (ref) [CI95] | fixedgen [CI95] | fixed - legacy [CI95] | verdict (direction) |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['id']}` | {_fmt(r['legacy'])} [{_fmt(r['legacy_ci'][0])}, {_fmt(r['legacy_ci'][1])}] | "
            f"{_fmt(r['fixed'])} [{_fmt(r['fixed_ci'][0])}, {_fmt(r['fixed_ci'][1])}] | "
            f"{_sfmt(r['diff'])} [{_sfmt(r['diff_ci'][0])}, {_sfmt(r['diff_ci'][1])}] | {r['verdict']} ({r['direction']}) |")
    lines.append("")
    lines.append(f"scenes (seeds) = {summary['n_scenes']}, frames = {summary['n_frames']}, "
                 f"resamples = {summary['bootstrap']['n_resamples']}, seed = {summary['bootstrap']['seed']}. "
                 "Point estimates are on the pooled frames of all scenes; CI from the paired two-stage cluster bootstrap.")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--legacy-raw", required=True)
    ap.add_argument("--fixed-raw", required=True)
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--n-resamples", type=int, default=None)
    a = ap.parse_args(argv)
    cfg = bm.load_config(a.config)
    legacy = json.loads(Path(a.legacy_raw).read_text(encoding="utf-8"))
    fixed = json.loads(Path(a.fixed_raw).read_text(encoding="utf-8"))
    summary = run_ablation(legacy, fixed, cfg, n_resamples=a.n_resamples)
    rows = table_rows(summary)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bm.write_json(out / "ablation_summary.json", summary)
    (out / "ablation_table.md").write_text(to_markdown(rows, summary), encoding="utf-8")
    bm.write_json(out / "ablation_rows.json", rows)
    print(to_markdown(rows, summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
