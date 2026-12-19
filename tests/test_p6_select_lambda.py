"""P6 lambda selection: collapse gate first, then the lowest val prediction error; NO_LAMBDA_PASSED fallback."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location("p6_select_lambda_under_test", REPO / "scripts" / "p6_select_lambda.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(root: Path, lam: float, z_last: float, erank_last: float, pred_last: float) -> Path:
    d = root / f"lam_{lam}"
    d.mkdir(parents=True)
    (d / "run_manifest.json").write_text(json.dumps({"lambda_sigreg_override": {"value": lam}}))
    rows = [{"phase": "train", "step": 0, "loss": 1.0},
            {"phase": "val", "step": 0, "val_z_mean_std": 1.0, "val_z_effective_rank": 20.0, "val_pred": 1.0},
            {"phase": "val", "step": 3000, "val_z_mean_std": z_last, "val_z_effective_rank": erank_last,
             "val_pred": pred_last}]
    (d / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return d


def test_highest_effective_rank_among_runs_that_pass_the_collapse_gate(tmp_path):
    runs = [_run(tmp_path, 0.003, 0.2, 3.0, 0.10),   # collapsed: excluded
            _run(tmp_path, 0.01, 0.8, 12.0, 0.30),
            _run(tmp_path, 0.03, 0.9, 17.0, 0.25),    # highest rank among passing (prediction error is not used)
            _run(tmp_path, 0.1, 1.0, 15.0, 0.20)]
    out = tmp_path / "choice.json"
    assert _mod().main(["--out", str(out), *map(str, runs)]) == 0
    c = json.loads(out.read_text())
    assert c["lambda_sigreg"] == 0.03 and c["status"] == "SELECTED"
    assert [x["lambda_sigreg"] for x in c["candidates"]] == [0.003, 0.01, 0.03, 0.1]
    assert [x["passes_collapse_gate"] for x in c["candidates"]] == [False, True, True, True]


def test_low_effective_rank_fails_the_gate_and_none_passing_falls_back_to_the_largest(tmp_path):
    runs = [_run(tmp_path, 0.01, 0.9, 2.0, 0.2), _run(tmp_path, 0.1, 0.3, 15.0, 0.3)]
    out = tmp_path / "choice.json"
    assert _mod().main(["--out", str(out), *map(str, runs)]) == 0
    c = json.loads(out.read_text())
    assert c["status"] == "NO_LAMBDA_PASSED" and c["lambda_sigreg"] == 0.1


def test_runs_without_validation_rows_are_skipped_and_all_missing_is_an_error(tmp_path):
    good = _run(tmp_path, 0.01, 0.9, 15.0, 0.2)
    empty = tmp_path / "empty"
    empty.mkdir()
    out = tmp_path / "choice.json"
    mod = _mod()
    assert mod.main(["--out", str(out), str(good), str(empty)]) == 0
    assert json.loads(out.read_text())["lambda_sigreg"] == 0.01
    assert mod.main(["--out", str(tmp_path / "none.json"), str(empty)]) == 2


def test_equal_rank_goes_to_the_smaller_lambda(tmp_path):
    runs = [_run(tmp_path, 0.03, 0.9, 16.0, 0.5), _run(tmp_path, 0.1, 1.0, 16.0, 0.1)]
    out = tmp_path / "choice.json"
    assert _mod().main(["--out", str(out), *map(str, runs)]) == 0
    assert json.loads(out.read_text())["lambda_sigreg"] == 0.03
