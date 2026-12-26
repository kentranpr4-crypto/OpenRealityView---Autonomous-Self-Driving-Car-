"""The showcase takes the numbers of v2 to v4 from the gate files; without the files it shows nothing."""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import p6_export_showcase as ex  # noqa: E402


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if isinstance(value, str) else json.dumps(value), encoding="utf-8")


def _files(root: Path) -> None:
    drive = {"n": 30, "errors": 0, "rc": 0.8, "incident": 0.4, "collision": 0.3, "offroad": 0.1}
    _write(root / "v2/drive/gate3.json", {"bc": drive, "rows": {"wm_p10_u0": drive}})
    _write(root / "v2/gpu_ledger.tsv", "p6_train\ta\t1\t3600\np6_eval\tb\t2\t1800\n")
    _write(root / "v3/runs/wm_v3_s0/gate1.json", {"criteria": {"b_order_auroc": {"value": 0.65}}})
    state = {"auroc": 0.75, "interval": [0.7, 0.8]}
    _write(root / "v4/runs/wm_v4_s0/gate1.json", {"drives": 40, "criteria": {"b_order_auroc": {"min": 0.8}},
                                                  "parts": {"planner_states": state}, "wm_v3_s0": {"planner_states": {**state, "auroc": 0.6}}})
    own, brake = {"incident": 10, "incident_missed": 3}, {"safe": 5, "safe_called_incident": 2, "incident": 1, "incident_missed": 0}
    part = {"pre10_own_course": own, "pre5_own_course": own, **{k: brake for k in ("pre10_brake", "pre10_mild", "pre5_brake", "pre5_mild")}}
    _write(root / "v4/runs/wm_v4_s0/fit_check.json", {f"{m}/gate1_drives": part for m in ("wm_v3_s0", "wm_v4_s0")})


def test_numbers_come_from_the_gate_files(tmp_path):
    _files(tmp_path)
    v = ex.export_versions(tmp_path)
    assert v["same_drives"]["wm_v3_s0"]["auroc"] == 0.6 and v["same_drives"]["wm_v4_s0"]["auroc"] == 0.75
    assert v["calls"]["wm_v4_s0"] == {"danger_seen": 14, "dangers": 20, "false_alarms": 8, "safe_brakes": 20}
    assert v["need"] == 0.8 and v["v3_own_gate"] == 0.65 and v["local_gpu_h"] == 1.5


def test_a_missing_file_gives_nothing(tmp_path):
    _files(tmp_path)
    (tmp_path / "v4/runs/wm_v4_s0/fit_check.json").unlink()
    assert ex.export_versions(tmp_path) is None
