"""P3-G2 config contract: configs/p3_full.yaml is derived from configs/p3_pilot.yaml, the difference is exactly the documented
set (configs/P3_PILOT_VS_FULL.md), the pilot file is unchanged, and the full config parses through the trainer's own
validation. No data, no GPU, no network."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
PILOT = REPO / "configs" / "p3_pilot.yaml"
FULL = REPO / "configs" / "p3_full.yaml"
DOC = REPO / "configs" / "P3_PILOT_VS_FULL.md"
PILOT_SHA = "8f6e263e3954f34638826ff0b684571da773b3065723ba5fa9f81524da4e47ad"

#: The documented difference set. Keys are dotted paths; "p3.dataset_dir_map.*" covers the two map entries.
EXPECTED_DIFF_KEYS = {
    "mode", "label", "run_name", "p3.manifest", "p3.scenes_root", "p3.data_lock", "p3.data_lock_record",
    "p3.dataset_dir_map.runs/p3g0/scenes/train", "p3.dataset_dir_map.runs/p3g0/scenes/val",
    "budget.max_gpu_hours_cap", "budget_inputs.gpu_name", "budget_inputs.gpu_total_mem_gb",
    "budget_inputs.efficiency_note", "approval.approval_file", "approval.approval_file_env",
}


def _flat(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flat(v, f"{prefix}.{k}" if prefix else str(k)))
    else:
        out[prefix] = d
    return out


def _load(p):
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def test_pilot_config_is_unchanged_by_this_package():
    assert hashlib.sha256(PILOT.read_bytes()).hexdigest() == PILOT_SHA


def test_full_config_diff_vs_pilot_is_exactly_the_documented_set():
    a, b = _flat(_load(PILOT)), _flat(_load(FULL))
    changed = {k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>")}
    assert changed == EXPECTED_DIFF_KEYS, sorted(changed ^ EXPECTED_DIFF_KEYS)


def test_documented_diff_table_lists_exactly_the_changed_keys():
    text = DOC.read_text(encoding="utf-8")
    # first column of the table in section 3 (rows whose key is in backticks, before the "not changed" table)
    section = text.split("## 3.", 1)[1].split("Values deliberately NOT changed", 1)[0]
    keys = set(re.findall(r"^\| `([^`]+)` \|", section, flags=re.M))
    assert keys == EXPECTED_DIFF_KEYS, sorted(keys ^ EXPECTED_DIFF_KEYS)


def test_documented_hashes_match_the_files():
    text = DOC.read_text(encoding="utf-8")
    full_sha = hashlib.sha256(FULL.read_bytes()).hexdigest()
    assert PILOT_SHA in text and full_sha in text, "configs/P3_PILOT_VS_FULL.md must state both current hashes"


def test_model_optimizer_schedule_losses_and_early_stopping_are_identical():
    a, b = _flat(_load(PILOT)), _flat(_load(FULL))
    for prefix in ("model.", "optimizer.", "schedule.", "losses.", "early_stopping.", "batch.", "runtime.", "grid.",
                   "data.", "seed", "task", "schema_version", "status"):
        keys = [k for k in a if k.startswith(prefix) or k == prefix.rstrip(".")]
        assert keys, prefix
        for k in keys:
            assert a[k] == b[k], k


def test_reviewed_values_are_pinned():
    c = _load(FULL)
    assert c["mode"] == "gpu_full" and c["label"] == "GPU_FULL"
    assert c["optimizer"]["lr"] == pytest.approx(3.0e-4)
    assert c["schedule"]["epochs"] == 10
    assert c["losses"]["dynamic_occupancy_bce"]["pos_weight"] == pytest.approx(4.0)
    assert c["batch"] == {"size": 1, "grad_accum_steps": 4, "precision": "fp32", "amp": False}
    assert c["seed"] == 0
    assert c["budget"]["max_wall_minutes"] == 60 and c["budget"]["max_vram_gb"] == pytest.approx(3.5)
    assert c["budget"]["max_gpu_hours_cap"] == pytest.approx(0.5)
    assert c["approval"]["approval_file"] == "approval/gpu_approval.json"
    assert c["approval"]["scope"] == "train_bev"


def test_release_paths_are_relative_and_manifest_pin_is_unchanged():
    p3 = _load(FULL)["p3"]
    assert p3["manifest_sha256"] == "d2d1c3a2661827b2362a409e241a1afbc8c93a94b522227d78b740cf42ec23da"
    for key in ("manifest", "scenes_root", "data_lock", "data_lock_record"):
        assert not Path(p3[key]).is_absolute(), key
    for k, v in p3["dataset_dir_map"].items():
        assert not Path(k).is_absolute() and not Path(v).is_absolute()
    assert p3["dataset_dir_map"] == {"runs/p3g0/scenes/train": "data/train", "runs/p3g0/scenes/val": "data/val"}


def test_full_config_parses_through_the_trainer_validation_in_gpu_full_mode():
    pytest.importorskip("torch")
    from openrealityview.training import p3_trainer as T

    s = T.parse_settings(_load(FULL), mode="gpu_full", device="cuda", threads=4)
    assert s.epochs == 10 and s.accum == 4 and s.batch_size == 1 and s.amp is False
    assert s.weights.dynamic_pos_weight == pytest.approx(4.0) and s.weights.depth == 0.0
    assert s.train_split == "p3_train" and s.val_split == "p3_val"
    assert s.manifest == "manifests/P3_SPLIT_MANIFEST.json"


def test_legacy_train_bev_cli_refuses_the_full_config(capsys):
    pytest.importorskip("torch")
    from openrealityview.training import train_bev

    rc = train_bev.main(["--config", str(FULL), "--i-have-gpu-approval", "--device", "cuda", "--out", "x"])
    assert rc == 2
    assert "p3_release_run" in capsys.readouterr().out
