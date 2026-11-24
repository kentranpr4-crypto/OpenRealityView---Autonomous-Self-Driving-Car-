"""P3-G0 CPU loss-reduction criterion (C11b): registration rules, config binding, and the pass rule as written in the
result file. The 60-step run itself is NOT in pytest (it is run once, after registration, and logged under
docs/logs/p3g0_train_criterion*.log). CPU_SMOKE_PLUMBING_ONLY.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

pytest.importorskip("torch")

from openrealityview.training import p3_criterion as C  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SMOKE_CFG = REPO / "configs" / "p3_cpu_smoke.yaml"
RESULT = REPO / "runs" / "p3g0" / "criteria" / "run_registered" / "CRITERION_RESULT.json"


def test_register_writes_once_and_refuses_to_overwrite(tmp_path):
    crit = tmp_path / "CRIT.json"
    rec = C.register(crit, SMOKE_CFG)
    assert rec["criterion_id"] == C.CRITERION_ID and rec["registered_utc"].endswith("Z")
    assert rec["n_steps"] == 60 and rec["threshold_final_over_initial"] == 0.5
    with pytest.raises(FileExistsError):
        C.register(crit, SMOKE_CFG)


def test_run_refuses_when_the_config_changed_after_registration(tmp_path):
    cfg = tmp_path / "cfg.yaml"
    shutil.copy(SMOKE_CFG, cfg)
    crit = tmp_path / "CRIT.json"
    C.register(crit, cfg)
    cfg.write_text(cfg.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
    with pytest.raises(ValueError, match="config sha256"):
        C.run(crit, cfg, tmp_path / "out")


def test_run_refuses_without_registration(tmp_path):
    with pytest.raises(FileNotFoundError):
        C.run(tmp_path / "missing.json", SMOKE_CFG, tmp_path / "out")


def test_run_refuses_a_criterion_whose_rule_was_edited(tmp_path):
    crit = tmp_path / "CRIT.json"
    C.register(crit, SMOKE_CFG)
    data = json.loads(crit.read_text(encoding="utf-8"))
    data["threshold_final_over_initial"] = 0.9
    crit.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="threshold_final_over_initial"):
        C.run(crit, SMOKE_CFG, tmp_path / "out")


def test_pre_registered_constants_are_the_ones_in_the_code():
    assert C.REGISTERED["n_steps"] == 60
    assert C.REGISTERED["threshold_final_over_initial"] == 0.5
    assert C.REGISTERED["optimizer"]["lr"] == 1e-3
    assert C.REGISTERED["scene"] == "p3_train_4101" and C.REGISTERED["frame_index"] == 3


@pytest.mark.skipif(not RESULT.is_file(), reason="criterion run result not present yet")
def test_recorded_criterion_result_obeys_its_own_pass_rule():
    res = json.loads(RESULT.read_text(encoding="utf-8"))
    curve = res["loss_curve"]
    init, fin = curve[0]["loss_total"], curve[-1]["loss_total"]
    assert res["label"] == "CPU_SMOKE_PLUMBING_ONLY"
    assert res["loss_initial"] == pytest.approx(init) and res["loss_final"] == pytest.approx(fin)
    expect = "PASS" if (res["all_losses_finite"] and fin / init <= res["threshold"]) else "FAIL"
    assert res["verdict"] == expect
    assert res["criterion_registered_utc"] <= res["finished_utc"]
