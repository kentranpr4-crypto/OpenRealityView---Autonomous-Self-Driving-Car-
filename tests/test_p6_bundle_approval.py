"""Typed-phrase approval (release/p6/approve_p6.py) and the EGL self-test verdict (pure logic, no GL context)."""

from __future__ import annotations

import builtins
import importlib.util
import json
import os
import stat
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from openrealityview.closed_loop import stages as st  # noqa: E402
from openrealityview.closed_loop.gpu_gate import make_phrase  # noqa: E402


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


approve = _load(REPO / "release" / "p6" / "approve_p6.py", "approve_p6_under_test")
egl = _load(REPO / "release" / "p6" / "egl_selftest.py", "egl_selftest_under_test")


def _root(tmp_path: Path) -> Path:
    root = tmp_path / "bundle"
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "p6_eval.yaml").write_text("eval: 1\n", encoding="utf-8")
    (root / "configs" / "p6_worldmodel.yaml").write_text("wm: 1\n", encoding="utf-8")
    (root / "run_plan.yaml").write_text(
        "schema: p6-run-plan/0.1\ncap_gpu_h: 2.0\nstages:\n"
        "  - id: s1\n    scope: p6_setup\n    config: run_plan.yaml\n    cap_min: 1\n"
        "    estimate_basis: \"ESTIMATE: test\"\n    argv: [bash, x.sh]\n"
        "  - id: s2\n    scope: p6_eval\n    config: configs/p6_eval.yaml\n    cap_min: 1\n"
        "    estimate_basis: \"ESTIMATE: test\"\n"
        "    argv: [\"{python}\", scripts/e.py, --device, cuda, --i-have-gpu-approval]\n", encoding="utf-8")
    return root


def test_wrong_phrase_writes_nothing(tmp_path, monkeypatch, capsys):
    root = _root(tmp_path)
    monkeypatch.setattr(builtins, "input", lambda prompt="": "APPROVE nope")
    rc = approve.main(["--plan", str(root / "run_plan.yaml")])
    assert rc == 3
    assert "did not match" in capsys.readouterr().out
    assert not (root / "approval").exists() or not any((root / "approval").iterdir())


def test_right_phrase_writes_one_file_per_scope_with_one_token_and_passes_the_gate(tmp_path, monkeypatch, capsys):
    root = _root(tmp_path)
    plan = st.load_plan(root / "run_plan.yaml")
    phrase = make_phrase(plan.sha256, 2.0)
    monkeypatch.setattr(builtins, "input", lambda prompt="": phrase)
    rc = approve.main(["--plan", str(root / "run_plan.yaml"), "--approved-by", "tester"])
    out = capsys.readouterr().out
    assert rc == 0, out
    files = {s: root / "approval" / f"gpu_approval_{s}.json" for s in plan.scopes()}
    tokens = set()
    for scope, path in files.items():
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["scope"] == scope and data["max_gpu_hours"] == 2.0
        assert data["run_plan_sha256"] == plan.sha256 and data["approved_by"] == "tester"
        assert len(data["config_sha256"]) == 64
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
        tokens.add(data["token"])
    assert len(tokens) == 1  # one human approval, one token
    token = tokens.pop()
    assert token not in out  # the token value is never printed
    assert "gate p6_setup        GPU_APPROVED_NOT_LAUNCHED" in out or "GPU_APPROVED_NOT_LAUNCHED" in out
    assert out.count("GPU_APPROVED_NOT_LAUNCHED") == len(files)
    status, cap, reasons = st.approval_status(plan, root / "approval", root)
    assert reasons == [] and cap == 2.0


def test_existing_approval_is_never_overwritten(tmp_path, monkeypatch, capsys):
    root = _root(tmp_path)
    plan = st.load_plan(root / "run_plan.yaml")
    monkeypatch.setattr(builtins, "input", lambda prompt="": make_phrase(plan.sha256, 2.0))
    assert approve.main(["--plan", str(root / "run_plan.yaml")]) == 0
    before = (root / "approval" / "gpu_approval_p6_setup.json").read_bytes()
    capsys.readouterr()
    assert approve.main(["--plan", str(root / "run_plan.yaml")]) == 3
    assert "never overwritten" in capsys.readouterr().out
    assert (root / "approval" / "gpu_approval_p6_setup.json").read_bytes() == before


def test_cap_can_only_be_lowered_by_the_operator(tmp_path, monkeypatch, capsys):
    root = _root(tmp_path)
    plan = st.load_plan(root / "run_plan.yaml")
    lowered = make_phrase(plan.sha256, 1.0)
    monkeypatch.setattr(builtins, "input", lambda prompt="": lowered)
    assert approve.main(["--plan", str(root / "run_plan.yaml"), "--max-gpu-hours", "1.0"]) == 0
    data = json.loads((root / "approval" / "gpu_approval_p6_eval.json").read_text(encoding="utf-8"))
    assert data["max_gpu_hours"] == 1.0
    capsys.readouterr()
    # a larger --max-gpu-hours cannot raise the plan cap: the phrase must be for min(2.0, 50) = 2.0, not 1.0
    root2 = _root(tmp_path / "second")
    monkeypatch.setattr(builtins, "input", lambda prompt="": make_phrase(plan.sha256, 1.0))
    assert approve.main(["--plan", str(root2 / "run_plan.yaml"), "--max-gpu-hours", "50"]) == 3


def test_check_mode_is_read_only(tmp_path, capsys):
    root = _root(tmp_path)
    assert approve.main(["--plan", str(root / "run_plan.yaml"), "--check"]) == 0
    assert not (root / "approval").exists()
    out = capsys.readouterr().out
    assert "MISSING" in out and "effective cap: NOT APPROVED" in out


# ----------------------------------------------------------------------------- EGL verdict (no GL context here)
def test_egl_hardware_only_when_context_is_hardware_and_sim_does_not_force_software():
    hw = egl.classify({"ok": True, "renderer": "NVIDIA GeForce RTX 4090/PCIe/SSE2"},
                      {"ok": True, "sim_forces_software": False})
    assert hw["status"] == "HARDWARE_RENDER_PATH" and hw["hardware"] is True and hw["exit_code"] == 0


def test_egl_software_renderer_is_refused_with_exit_23():
    sw = egl.classify({"ok": True, "renderer": "llvmpipe (LLVM 15.0.7, 256 bits)"},
                      {"ok": True, "sim_forces_software": False})
    assert sw["status"] == "SOFTWARE_RENDERER" and sw["hardware"] is False and sw["exit_code"] == 23


def test_egl_hardware_context_but_software_forcing_simulator_is_refused():
    # the situation measured on the workstation: hardware context (Intel iGPU), simulator forces llvmpipe
    forced = egl.classify({"ok": True, "renderer": "Mesa Intel(R) Graphics (ADL GT2)"},
                          {"ok": True, "sim_forces_software": True})
    assert forced["status"] == "SIM_FORCES_SOFTWARE_GL" and forced["hardware"] is False
    assert forced["context_renderer_is_hardware"] is True and forced["exit_code"] == 23


def test_egl_probe_failure_is_exit_24_and_never_hardware():
    failed = egl.classify({"ok": False, "error": "no context"}, {"ok": True, "sim_forces_software": False})
    assert failed["status"] == "PROBE_FAILED" and failed["exit_code"] == 24 and failed["hardware"] is False
    nothing = egl.classify({"ok": True, "renderer": "NVIDIA"}, {"ok": False, "error": "child died"})
    assert nothing["status"] == "PROBE_FAILED" and nothing["hardware"] is False


def test_egl_missing_renderer_string_is_not_hardware():
    res = egl.classify({"ok": True, "renderer": ""}, {"ok": True, "sim_forces_software": False})
    assert res["hardware"] is False
