"""Pick lambda_sigreg from the short sweep runs (P6_SPEC section 7: retune on real features with z_mean_std and rank).

    python scripts/p6_select_lambda.py --out RUN_DIR/lambda_choice.json RUN_DIR/lam_sweep_*

Each sweep run is a scripts/p6_train.py --mode wm run with --lambda-sigreg. From its LAST validation row:
  * collapse gate: val_z_mean_std >= 0.5 and val_z_effective_rank >= 0.25 x the step-0 value (H3's thresholds);
  * among the runs that pass, the highest val_z_effective_rank wins (spec: retune with z_mean_std and effective rank,
    not prediction loss; user decision 2026-12-19); ties go to the smaller lambda. val_pred is recorded, not used.
If no run passes, the largest lambda that ran is written with status NO_LAMBDA_PASSED (the most anti-collapse
weight tried), so the main runs still start, and the report flags it. A run without validation rows is skipped.
The JSON is read by scripts/p6_train.py --lambda-from. Exit 0 when a choice was written, 2 when none could be.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

MIN_Z_MEAN_STD = 0.5
MIN_ERANK_FRAC = 0.25
PRED_KEY = "val_pred"


def _val_rows(run: Path) -> List[dict]:
    rows = []
    f = run / "metrics.jsonl"
    if not f.is_file():
        return rows
    for line in f.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("phase") == "val" and r.get("val_z_mean_std") is not None:
            rows.append(r)
    return rows


def _lambda_of(run: Path) -> Optional[float]:
    m = run / "run_manifest.json"
    if not m.is_file():
        return None
    ov = json.loads(m.read_text(encoding="utf-8")).get("lambda_sigreg_override") or {}
    v = ov.get("value")
    return float(v) if v is not None else None


def evaluate(run: Path) -> Optional[dict]:
    lam, rows = _lambda_of(run), _val_rows(run)
    if lam is None or not rows:
        return None
    first, last = rows[0], rows[-1]
    e0, e1 = first.get("val_z_effective_rank"), last.get("val_z_effective_rank")
    z = float(last["val_z_mean_std"])
    erank_ok = bool(e0) and e1 is not None and float(e1) >= MIN_ERANK_FRAC * float(e0)
    return {"run": str(run), "lambda_sigreg": lam, "step": last.get("step"), "val_pred": last.get(PRED_KEY),
            "val_z_mean_std": z, "val_z_effective_rank": e1, "erank_step0": e0,
            "passes_collapse_gate": bool(z >= MIN_Z_MEAN_STD and erank_ok)}


def choose(cands: List[dict]) -> dict:
    passing = [c for c in cands if c["passes_collapse_gate"] and c["val_z_effective_rank"] is not None]
    if passing:
        best = min(passing, key=lambda c: (-float(c["val_z_effective_rank"]), c["lambda_sigreg"]))
        return {"lambda_sigreg": best["lambda_sigreg"], "status": "SELECTED", "chosen_run": best["run"]}
    largest = max(cands, key=lambda c: c["lambda_sigreg"])
    return {"lambda_sigreg": largest["lambda_sigreg"], "status": "NO_LAMBDA_PASSED", "chosen_run": largest["run"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path, help="sweep run directories")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    cands = [c for c in (evaluate(r) for r in args.runs) if c is not None]
    if not cands:
        print("error: no sweep run with a lambda override and validation rows", file=sys.stderr)
        return 2
    result = choose(cands)
    result.update(rule=f"collapse gate (z_mean_std >= {MIN_Z_MEAN_STD}, erank >= {MIN_ERANK_FRAC} x step 0) on the "
                       f"last val row; highest val_z_effective_rank among passing runs (ties: smaller lambda); none passing -> "
                       f"largest lambda",
                  candidates=sorted(cands, key=lambda c: c["lambda_sigreg"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(f"lambda_sigreg = {result['lambda_sigreg']} ({result['status']}); "
          f"{sum(c['passes_collapse_gate'] for c in cands)}/{len(cands)} runs pass the collapse gate -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
