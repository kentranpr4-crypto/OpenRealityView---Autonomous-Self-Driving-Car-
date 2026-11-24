#!/usr/bin/env python
"""P26-B: format the key-metric tables (markdown) from the benchmark summaries. No numbers are typed by hand.

Usage (repo root)::

    .venv/bin/python scripts/p26_b_key_metrics.py --out runs/p26/bench/KEY_METRICS.md \
        --block "p26_tune (tuning, 4 scenes)=runs/p26/bench/tune/p26_tune_summary.json" \
        --block "p26_val (validation, 6 scenes)=runs/p26/bench/val/p26_val_summary.json" \
        --block "HISTORICAL p25 eval (legacy generator, 6 scenes)=runs/p26/bench/historical/eval_summary.json" \
        --sanity "p26_tune baseline vs baseline_rerun=runs/p26/bench/tune_sanity/p26_tune_summary.json" \
        --ablation runs/p26/bench/ablation/ablation_summary.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

KEY = [
    "depth.absrel.ground", "depth.absrel.obstacle", "depth.absrel.vehicle",
    "depth.rmse_m.ground", "depth.rmse_m.obstacle", "depth.rmse_m.vehicle",
    "depth.coverage.vehicle",
    "depth.absrel.vehicle.bin0", "depth.absrel.vehicle.bin1", "depth.absrel.vehicle.bin2", "depth.absrel.vehicle.bin3",
    "depth.absrel.obstacle.bin0", "depth.absrel.obstacle.bin1", "depth.absrel.obstacle.bin2", "depth.absrel.obstacle.bin3",
    "depth.rmse_m.vehicle.bin0", "depth.rmse_m.vehicle.bin1", "depth.rmse_m.vehicle.bin2", "depth.rmse_m.vehicle.bin3",
    "bias.vehicle_signed_median.ALL", "bias.vehicle_signed_median.bin0", "bias.vehicle_signed_median.bin1",
    "bias.vehicle_signed_median.bin2", "bias.vehicle_signed_median.bin3",
    "dyn.precision", "dyn.recall.r16", "dyn.recall.r25", "dyn.false_per_frame",
    "trk.mota.r16", "trk.mota.r25", "trk.idf1.r16", "trk.idf1.r25", "trk.det_recall_matched.r16",
    "trk.idsw_per_100gt.r16", "trk.frag_per_100gt.r16",
    "bev.drivable.iou_pooled", "bev.static.iou_pooled", "bev.dynamic.iou_pooled", "bev.static.iou_frame_mean",
    "cov.D_unknown", "tmp.static_flip_rate", "tmp.vel_jitter_mps",
    "lat.p50_ms",
]


def _f(x) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:.4f}"


def _ci(ci) -> str:
    return f"[{_f(ci[0])}, {_f(ci[1])}]"


def _sd(x) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:+.4f}"


def block_table(summary: dict, cand: str | None = None) -> str:
    ref = summary["reference"]
    cand = cand or [v for v in summary["variants"] if v != ref][0]
    lines = [
        f"| metric | dir | {ref} (ref) [95% CI] | {cand} [95% CI] | {cand} - {ref} [95% CI] | verdict |",
        "|---|---|---|---|---|---|",
    ]
    for mid in KEY:
        e = summary["metrics"].get(mid)
        if e is None:
            continue
        pr = e["per_variant"][ref]
        pc = e["per_variant"][cand]
        pd = e["paired_vs_reference"][cand]
        lines.append(f"| `{mid}` | {e['direction']} | {_f(pr['point'])} {_ci(pr['ci95'])} | "
                     f"{_f(pc['point'])} {_ci(pc['ci95'])} | {_sd(pd['point_diff'])} {_ci(pd['ci95'])} | "
                     f"{pd['verdict']} |")
    return "\n".join(lines) + "\n"


def _is_nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def sanity_line(summary: dict) -> str:
    """Counts the non-latency paired differences that are not exactly zero (a sanity rerun must give none)."""
    ref = summary["reference"]
    other = [v for v in summary["variants"] if v != ref][0]
    compared, nonzero, nan_pairs = 0, [], 0
    for mid, e in summary["metrics"].items():
        if e["direction"] == "advisory":
            continue
        pd = e["paired_vs_reference"][other]
        if pd["verdict"] in ("NOT_AVAILABLE_IN_BASELINE", "NOT_AVAILABLE_IN_VARIANT"):
            continue
        if _is_nan(pd["point_diff"]):
            nan_pairs += 1
            continue
        compared += 1
        if pd["point_diff"] != 0.0 or [pd["ci95"][0], pd["ci95"][1]] != [0.0, 0.0]:
            nonzero.append(mid)
    return (f"non-latency metrics with a defined paired difference: {compared}; undefined (NaN in both): {nan_pairs}; "
            f"with a non-zero paired difference or CI other than [0, 0]: {len(nonzero)}"
            + (f" {nonzero[:8]}" if nonzero else ""))


def ablation_block(path: Path) -> str:
    rows_path = path.with_name("ablation_rows.json")
    if not rows_path.is_file():
        return "(ablation rows missing)\n"
    rows = json.loads(rows_path.read_text(encoding="utf-8"))
    lines = ["| metric | legacygen (ref) [95% CI] | fixedgen [95% CI] | fixed - legacy [95% CI] | verdict |",
             "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| `{r['id']}` | {_f(r['legacy'])} {_ci(r['legacy_ci'])} | {_f(r['fixed'])} {_ci(r['fixed_ci'])} | "
                     f"{_sd(r['diff'])} {_ci(r['diff_ci'])} | {r['verdict']} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--block", action="append", default=[], help="TITLE=summary.json")
    ap.add_argument("--sanity", action="append", default=[], help="TITLE=summary.json")
    ap.add_argument("--ablation", default="")
    ap.add_argument("--cand-name", action="append", default=[], help="TITLE=variant name (default: the non-reference)")
    a = ap.parse_args(argv)
    cand_names = dict(x.split("=", 1) for x in a.cand_name)
    parts = ["# P26-B key metrics (generated by scripts/p26_b_key_metrics.py; do not edit by hand)", "",
             "Label: SYNTHETIC_BENCH. Procedural scenes; relative comparisons on identical frames. Not real-world evidence.",
             "CIs: paired two-stage cluster bootstrap (scenes = seeds, then frames), 2000 resamples, seed 2026, 95 %.",
             "Latency (`lat.p50_ms`) is ADVISORY: the host is shared and its load average is high (see each summary's host block).",
             "Verdicts follow the P25 rules: IMPROVED / WORSE only when the CI of the paired difference excludes zero.", ""]
    for item in a.block:
        title, path = item.split("=", 1)
        s = json.loads(Path(path).read_text(encoding="utf-8"))
        parts += [f"## {title}", "", f"split `{s['split']}`, scenes {s['n_scenes']} ({', '.join(s['scene_ids'])}), "
                  f"frames {s['n_frames']}, config sha256 `{s['config_sha256'][:16]}...`, "
                  f"variants {', '.join(s['variants'])} (reference {s['reference']}).", "",
                  block_table(s, cand_names.get(title)), ""]
    for item in a.sanity:
        title, path = item.split("=", 1)
        s = json.loads(Path(path).read_text(encoding="utf-8"))
        parts += [f"## Sanity: {title}", "", sanity_line(s), ""]
    if a.ablation:
        parts += ["## Data ablation: legacy generator vs fixed generator (baseline perception, variation off, same seeds)", "",
                  ablation_block(Path(a.ablation)), ""]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"[key-metrics] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
