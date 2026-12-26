"""P3-G0 GPU pilot bundle: fast static checks, dry-run behaviour and the no-CUDA rule of the measurement script.

Nothing here touches a GPU, installs software, downloads anything or starts training. The dry-run tests run
``launch.sh --dry-run`` (which runs only the no-GPU preflight and the gate), with a clean environment and a temporary
approval file. The real ``.local/gpu_approval.json`` is never read or written by these tests.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
BUNDLE = REPO / "runs" / "p3g0" / "gpu_bundle"
CONFIG = REPO / "configs" / "p3_pilot.yaml"
TEMPLATE = BUNDLE / "APPROVAL_TEMPLATE.json"
MEASURE = REPO / "scripts" / "p3g0_resource_measure.py"
RESOURCE = REPO / "runs" / "p3g0" / "resource"

REQUIRED = [
    "common.sh", "preflight.sh", "launch.sh", "monitor_gpu.sh", "monitor_gpu.py", "APPROVAL_TEMPLATE.json",
    "requirements-gpu.lock.txt", "OOM_RECOVERY.md", "ROLLBACK.md", "REMOTE_RUNBOOK.md", "BUNDLE_MANIFEST.sha256",
    "history/P3_GPU_APPROVAL_P26_version.md", "history/RUN_APPROVAL_pre_P3G0.md",
]


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean_env(**extra: str) -> dict:
    env = {k: v for k, v in os.environ.items()
           if k not in ("ORV_GPU_APPROVAL_TOKEN", "ORV_GPU_APPROVAL_FILE", "ORV_GPU_PY", "CUDA_VISIBLE_DEVICES")}
    env["CUDA_VISIBLE_DEVICES"] = ""
    env.update(extra)
    return env


def _pin(name: str) -> str:
    text = (BUNDLE / "common.sh").read_text(encoding="utf-8")
    m = re.search(rf'^{name}="([^"]+)"', text, flags=re.M)
    assert m, f"{name} not pinned in common.sh"
    return m.group(1)


def _run_dirs() -> set:
    return {p.name for p in REPO.glob("runs/p3_pilot_*")}


# ------------------------------------------------------------------------------------------ static bundle checks

@pytest.mark.requires_local_artifacts("runs/p3g0/gpu_bundle/ROLLBACK.md")
def test_required_bundle_files_exist():
    missing = [f for f in REQUIRED if not (BUNDLE / f).is_file()]
    assert not missing, f"missing bundle files: {missing}"


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
@pytest.mark.parametrize("script", ["common.sh", "preflight.sh", "launch.sh", "monitor_gpu.sh"])
def test_shell_scripts_pass_bash_syntax_check(script):
    proc = subprocess.run(["bash", "-n", str(BUNDLE / script)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_monitor_python_compiles(tmp_path):
    import py_compile

    # cfile goes to tmp_path so no __pycache__ is written into the bundle (the bundle manifest must stay exact)
    py_compile.compile(str(BUNDLE / "monitor_gpu.py"), cfile=str(tmp_path / "monitor_gpu.pyc"), doraise=True)


def test_pins_match_the_current_files():
    assert _pin("PIN_CONFIG_SHA256") == _sha(CONFIG), "config pin must equal the current configs/p3_pilot.yaml"
    assert _pin("PIN_SPLIT_MANIFEST_SHA256") == _sha(REPO / "runs/p3g0/splits/P3_SPLIT_MANIFEST.json")
    assert _pin("PIN_DATA_LOCK_SHA256") == _sha(REPO / "runs/p3g0/scenes/DATA_LOCK.sha256")
    assert _pin("PIN_DATA_LOCK_RECORD_SHA256") == _sha(REPO / "runs/p3g0/splits/P3_DATA_LOCK_RECORD.json")


def test_code_tree_pin_matches_src():
    from openrealityview.training.p3_repro import code_tree_sha256

    assert code_tree_sha256()["sha256"] == _pin("PIN_CODE_TREE_SHA256"), (
        "src/openrealityview changed since the P3-G0 code-tree pin: re-pin and re-issue the approval")


def test_template_config_sha_equals_current_config():
    tpl = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    assert tpl["config_sha256"] == _sha(CONFIG)
    assert tpl["scope"] == "train_bev"
    assert 0 < float(tpl["max_gpu_hours"]) <= 1.0, "proposed cap must be positive and within the 60 min wall budget"


def test_template_is_a_placeholder_token():
    tpl = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    assert tpl["token"].startswith("<") and "USER_FILLS" in tpl["token"]


def test_template_is_rejected_by_gate_as_is():
    from openrealityview.training.gate import check_gpu_approval

    d = check_gpu_approval(scope="train_bev", config_path=CONFIG, flag_present=True, env={}, approval_file=TEMPLATE)
    assert not d.approved
    assert any("ORV_GPU_APPROVAL_TOKEN is not set" in r for r in d.reasons)


def test_regression_gate_rejects_a_placeholder_copied_into_the_env():
    """REGRESSION (fixed by the training peer after SCOPE_CHANGE_REQUEST S1): the gate rejects a copied template token,
    both when it is in the approval file and when it is exported in the env var."""
    from openrealityview.training.gate import check_gpu_approval

    tpl = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    d = check_gpu_approval(scope="train_bev", config_path=CONFIG, flag_present=True,
                           env={"ORV_GPU_APPROVAL_TOKEN": tpl["token"]}, approval_file=TEMPLATE)
    assert not d.approved
    assert any("placeholder" in r for r in d.reasons)


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
@pytest.mark.requires_local_artifacts(".venv/bin/python", "runs/p3g0/gpu_bundle/ROLLBACK.md")
def test_launch_refuses_the_template_placeholder_token_before_preflight(tmp_path):
    tpl = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    before = _run_dirs()
    proc = subprocess.run(["bash", str(BUNDLE / "launch.sh")], cwd=str(REPO), capture_output=True, text=True,
                          env=_clean_env(ORV_GPU_APPROVAL_TOKEN=tpl["token"], ORV_GPU_APPROVAL_FILE=str(TEMPLATE)),
                          timeout=600)
    assert proc.returncode == 3, proc.stdout + proc.stderr
    assert "placeholder" in proc.stdout
    assert tpl["token"] not in proc.stdout, "the token value must never be printed"
    assert _run_dirs() == before, "no run directory may be created"


# ------------------------------------------------------------------------------------------ launch and preflight

@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_launch_dry_run_refuses_without_approval(tmp_path):
    before = _run_dirs()
    missing = tmp_path / "no_such_approval.json"
    proc = subprocess.run(["bash", str(BUNDLE / "launch.sh"), "--dry-run"], cwd=str(REPO), capture_output=True,
                          text=True, env=_clean_env(ORV_GPU_APPROVAL_FILE=str(missing)), timeout=600)
    assert proc.returncode == 3, proc.stdout + proc.stderr
    assert "REFUSED by the gate" in proc.stdout
    assert _run_dirs() == before


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
@pytest.mark.requires_local_artifacts(".venv/bin/python", "runs/p3g0/gpu_bundle/ROLLBACK.md")
def test_launch_dry_run_passes_with_a_temporary_approval(tmp_path):
    approval = tmp_path / "approval.json"
    token = "T" * 24 + "_dry_run_only"
    approval.write_text(json.dumps({"token": token, "scope": "train_bev", "config_sha256": _sha(CONFIG),
                                    "max_gpu_hours": 0.5}), encoding="utf-8")
    before = _run_dirs()
    proc = subprocess.run(["bash", str(BUNDLE / "launch.sh"), "--dry-run"], cwd=str(REPO), capture_output=True,
                          text=True, env=_clean_env(ORV_GPU_APPROVAL_FILE=str(approval),
                                                    ORV_GPU_APPROVAL_TOKEN=token), timeout=600)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "DRY RUN RESULT: gate APPROVED" in proc.stdout
    assert token not in proc.stdout, "the token value must never be printed"
    assert _run_dirs() == before, "a dry run must not create a run directory"


def test_preflight_starts_no_training():
    text = (BUNDLE / "preflight.sh").read_text(encoding="utf-8")
    # preflight imports p3_repro only for the code-tree hash; it must never call the trainer entry point
    assert "openrealityview.training.train_bev" not in text, "preflight must not run the trainer"
    assert "p3_trainer" not in text
    assert "-m openrealityview" not in text
    assert "--i-have-gpu-approval" not in text
    assert "--device cuda" not in text


def test_launch_contains_the_exact_trainer_cli_and_no_empty_cuda_visible():
    text = re.sub(r"\s+", " ", (BUNDLE / "launch.sh").read_text(encoding="utf-8"))
    assert ('-m openrealityview.training.train_bev --config configs/p3_pilot.yaml '
            '--i-have-gpu-approval --device cuda --out "$RUN_DIR"') in text
    assert "CUDA_VISIBLE_DEVICES=0" in text          # an empty value would make the trainer refuse (exit 5)
    assert "CUDA_VISIBLE_DEVICES=''" not in text and 'CUDA_VISIBLE_DEVICES=""' not in text


def test_launch_uses_no_placeholder_token_in_files():
    for f in ("launch.sh", "preflight.sh", "monitor_gpu.py", "monitor_gpu.sh", "common.sh"):
        assert "ORV_GPU_APPROVAL_TOKEN=" not in (BUNDLE / f).read_text(encoding="utf-8"), f


# ------------------------------------------------------------------------------------------ monitor

def _load_monitor():
    spec = importlib.util.spec_from_file_location("monitor_gpu_under_test", BUNDLE / "monitor_gpu.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_monitor_parses_canned_nvidia_smi_output():
    mon = _load_monitor()
    gpu = "2026/11/23 13:50:00.000, 14, 4096, 3, 41, 9.80\n"
    rows = mon.parse_gpu_csv(gpu)
    assert rows[0]["mem_used_mib"] == 14.0 and rows[0]["mem_total_mib"] == 4096.0
    na = mon.parse_gpu_csv("2026/11/23 13:50:00.000, [N/A], 4096, [N/A], 41, [N/A]\n")
    assert na[0]["mem_used_mib"] is None and na[0]["power_w"] is None
    assert mon.parse_apps("") == []
    assert mon.parse_apps("No running processes found\n") == []
    apps = mon.parse_apps("1234, python, 900\n")
    assert apps == [{"pid": 1234, "process_name": "python", "used_mib": 900.0}]


def test_monitor_decisions():
    mon = _load_monitor()
    assert mon.decide(14.0, [], 1234, 3584.0)[0] == "ok"
    assert mon.decide(4000.0, [], 1234, 3584.0)[0] == "kill_memory"
    assert mon.decide(14.0, [{"pid": 999, "process_name": "x", "used_mib": 5}], 1234, 3584.0)[0] == "kill_foreign"
    assert mon.decide(14.0, [{"pid": 1234, "process_name": "p", "used_mib": 5}], 1234, 3584.0)[0] == "ok"
    assert mon.decide(None, [], 1234, 3584.0)[0] == "unreadable"


# ------------------------------------------------------------------------------------------ measurement script

def test_measure_script_has_no_cuda_call_in_its_own_code():
    tree = ast.parse(MEASURE.read_text(encoding="utf-8"))
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and "cuda" in node.attr.lower():
            bad.append(f"attribute .{node.attr} at line {node.lineno}")
        if isinstance(node, ast.Name) and node.id.lower() == "cuda":
            bad.append(f"name {node.id} at line {node.lineno}")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.strip().lower() == "cuda":
            bad.append(f"string 'cuda' at line {node.lineno}")
    assert not bad, bad


def test_measure_script_refuses_when_cuda_is_visible():
    proc = subprocess.run([sys.executable, str(MEASURE), "step", "--batch", "1"], cwd=str(REPO),
                          capture_output=True, text=True, env=_clean_env(CUDA_VISIBLE_DEVICES="0"), timeout=120)
    assert proc.returncode != 0
    assert "refused" in (proc.stdout + proc.stderr)


# ------------------------------------------------------------------------------------------ resource JSON and docs

def test_resource_measurements_are_labelled_and_consistent():
    b1 = json.loads((RESOURCE / "cpu_pilot_b1.json").read_text(encoding="utf-8"))
    assert b1["params_EXACT"] == 142219
    assert "NOT a GPU measurement" in b1["label"]
    assert b1["saved_for_backward_trainer_path_bytes"]["total_bytes"] > 0
    ac = json.loads((RESOURCE / "autocast_cpu_bf16.json").read_text(encoding="utf-8"))
    assert ac["finite_loss_bf16"] and ac["finite_outputs_bf16"] and ac["finite_grads_bf16"]
    st = json.loads((RESOURCE / "storage.json").read_text(encoding="utf-8"))
    assert st["holdout"]["dir_present"] is False
    der = json.loads((RESOURCE / "pilot_derived_estimates.json").read_text(encoding="utf-8"))
    assert der["cost"]["remote_gpu_max_spend_USD"]["cap_hours_proposed"] == 0.5


def test_approval_doc_and_template_use_the_final_config_hash():
    current = _sha(CONFIG)
    doc = (REPO / "docs" / "P3_GPU_APPROVAL.md").read_text(encoding="utf-8")
    assert current in doc
    assert current in TEMPLATE.read_text(encoding="utf-8")
    assert current in (BUNDLE / "common.sh").read_text(encoding="utf-8")


def test_run_approval_points_to_the_p3g0_doc():
    text = (REPO / "docs" / "RUN_APPROVAL.md").read_text(encoding="utf-8")
    assert "P3_GPU_APPROVAL.md" in text
    assert "SUPERSEDED" in text


def test_bundle_text_contains_no_secrets():
    pat = re.compile(r"BEGIN (RSA|OPENSSH|EC|PRIVATE) |AKIA[0-9A-Z]{12,}|password\s*=|token\s*=\s*\S{8,}", re.I)
    for f in BUNDLE.rglob("*"):
        if f.is_file() and f.suffix in (".md", ".sh", ".py", ".json", ".txt", ".sha256"):
            assert not pat.search(f.read_text(encoding="utf-8", errors="ignore")), f


@pytest.mark.requires_local_artifacts("runs/p3g0/gpu_bundle/ROLLBACK.md")
def test_bundle_manifest_verifies_and_lists_pins():
    lines = [ln for ln in (BUNDLE / "BUNDLE_MANIFEST.sha256").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert lines, "manifest is empty"
    bad = []
    listed = set()
    for ln in lines:
        if ln.startswith("#"):
            continue
        digest, rel = ln.split(None, 1)
        listed.add(rel.strip())
        p = REPO / rel.strip()
        if not p.is_file() or _sha(p) != digest:
            bad.append(rel)
    assert not bad, f"bundle manifest mismatch: {bad}"
    for pinned in ("configs/p3_pilot.yaml", "runs/p3g0/scenes/DATA_LOCK.sha256",
                   "runs/p3g0/splits/P3_SPLIT_MANIFEST.json"):
        assert pinned in listed, f"{pinned} must be pinned in the bundle manifest"
