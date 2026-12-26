"""P3-G2 orchestrator CLI refusals (no data, no GPU, no training): approval gate, device rules, usage errors, resume
preconditions, and the rule that a refusal creates nothing. Tokens are random and live in tmp_path only."""

from __future__ import annotations

import hashlib
import json
import secrets
from pathlib import Path

import pytest

pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]
FULL = REPO / "configs" / "p3_full.yaml"
PILOT = REPO / "configs" / "p3_pilot.yaml"

from openrealityview.training import p3_release_run as R  # noqa: E402


@pytest.fixture
def env(monkeypatch, tmp_path):
    """Approval present and matching by default; CUDA hidden; no real approval anywhere."""
    token = secrets.token_urlsafe(24)
    approval = tmp_path / "approval" / "gpu_approval.json"
    approval.parent.mkdir(parents=True)
    approval.write_text(json.dumps({"token": token, "scope": "train_bev",
                                    "config_sha256": hashlib.sha256(FULL.read_bytes()).hexdigest(),
                                    "max_gpu_hours": 0.5}), encoding="utf-8")
    monkeypatch.setenv("ORV_GPU_APPROVAL_FILE", str(approval))
    monkeypatch.setenv("ORV_GPU_APPROVAL_TOKEN", token)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv("ORV_DEV_BUDGET_CAP_S", raising=False)
    return {"token": token, "approval": approval, "root": tmp_path / "root"}


def _run(env, *args):
    return R.main(["--config", str(FULL), "--root", str(env["root"]), *args])


def _nothing_created(env):
    assert not (env["root"] / "outputs").exists()


def test_exit_code_table_is_the_documented_one():
    assert R.EXIT_CODES == {0: "ok", 1: "unexpected error", 2: "usage or configuration error", 3: "refused",
                            4: "not implemented (evaluate module missing)", 5: "no usable CUDA", 6: "CUDA out of memory",
                            7: "non-finite loss or gradient", 8: "budget stop", 9: "smoke failed",
                            10: "interrupted (resumable)", 11: "forced stop (second signal)",
                            21: "GPU identity mismatch (torch device vs hardware preflight)"}   # P3-G2-FIX D5


def test_no_approval_flag_is_refused_with_3_and_creates_nothing(env, capsys):
    assert _run(env, "smoke", "--run-id", "a1", "--mode", "cpu-mini") == 3
    assert "approval" in capsys.readouterr().out.lower()
    _nothing_created(env)


def test_token_mismatch_is_refused_and_the_token_is_never_printed(env, monkeypatch, capsys):
    monkeypatch.setenv("ORV_GPU_APPROVAL_TOKEN", secrets.token_urlsafe(24))
    assert _run(env, "smoke", "--run-id", "a2", "--mode", "cpu-mini", "--approve-gpu") == 3
    out = capsys.readouterr().out
    assert "does not match" in out
    assert env["token"] not in out
    _nothing_created(env)


def test_config_hash_mismatch_is_refused_3(env, tmp_path, capsys):
    wrong = json.loads(env["approval"].read_text())
    wrong["config_sha256"] = hashlib.sha256(PILOT.read_bytes()).hexdigest()    # a pilot approval
    env["approval"].write_text(json.dumps(wrong))
    assert _run(env, "smoke", "--run-id", "a3", "--mode", "cpu-mini", "--approve-gpu") == 3
    assert "config_sha256 does not match" in capsys.readouterr().out
    _nothing_created(env)


def test_wrong_scope_is_refused_3(env, capsys):
    rec = json.loads(env["approval"].read_text())
    rec["scope"] = "train_renderer"
    env["approval"].write_text(json.dumps(rec))
    assert _run(env, "train", "--run-id", "a4", "--mode", "cpu-mini", "--approve-gpu") == 3
    assert "scope" in capsys.readouterr().out
    _nothing_created(env)


def test_missing_approval_file_is_refused_3(env, monkeypatch, tmp_path):
    monkeypatch.setenv("ORV_GPU_APPROVAL_FILE", str(tmp_path / "nope.json"))
    assert _run(env, "smoke", "--run-id", "a5", "--mode", "cpu-mini", "--approve-gpu") == 3
    _nothing_created(env)


def test_cpu_mini_refuses_cuda_with_usage_2(env):
    assert _run(env, "smoke", "--run-id", "b1", "--mode", "cpu-mini", "--device", "cuda", "--approve-gpu") == 2
    _nothing_created(env)


def test_full_mode_refuses_cpu_with_usage_2(env):
    assert _run(env, "smoke", "--run-id", "b2", "--device", "cpu", "--approve-gpu") == 2
    _nothing_created(env)


def test_dev_budget_override_is_refused_in_full_mode(env, monkeypatch):
    monkeypatch.setenv("ORV_DEV_BUDGET_CAP_S", "60")
    assert _run(env, "train", "--run-id", "b3", "--approve-gpu") == 2
    _nothing_created(env)


def test_full_mode_with_hidden_gpu_exits_5_and_never_falls_back_to_cpu(env, capsys):
    assert _run(env, "smoke", "--run-id", "b4", "--approve-gpu") == 5
    assert "CUDA_VISIBLE_DEVICES is empty" in capsys.readouterr().out
    _nothing_created(env)


def test_smoke_with_resume_is_a_usage_error(env):
    assert _run(env, "smoke", "--run-id", "b5", "--approve-gpu", "--resume") == 2


def test_resume_without_a_checkpoint_is_refused_and_creates_nothing(env, capsys):
    assert _run(env, "train", "--run-id", "c1", "--mode", "cpu-mini", "--approve-gpu", "--resume") == 3
    assert "never silently restarted" in capsys.readouterr().out
    _nothing_created(env)


def test_evaluate_without_a_run_directory_is_a_usage_error(env):
    assert _run(env, "evaluate", "--run-id", "c2", "--mode", "cpu-mini", "--approve-gpu") == 2


def test_status_of_an_unknown_run_is_a_usage_error(env):
    assert _run(env, "status", "--run-id", "nope") == 2


def test_run_id_must_be_a_safe_name(env):
    assert _run(env, "status", "--run-id", "../escape") == 2


def test_cpu_mini_directory_is_prefixed_so_it_cannot_be_mistaken_for_a_gpu_run():
    assert R.run_id_dir_name("x1", "cpu_mini") == "cpu-mini_x1"
    assert R.run_id_dir_name("cpu-mini_x1", "cpu_mini") == "cpu-mini_x1"
    assert R.run_id_dir_name("x1", "full") == "x1"


def test_evaluate_stage_is_not_implemented_or_runs_the_module(env, monkeypatch, capsys):
    """If the evaluate module is not importable the stage reports NOT_IMPLEMENTED (exit 4) and charges no GPU time.
    (Lead P3-G2 integration: the module now exists, so its absence is simulated instead of skipping this test.)"""
    monkeypatch.setattr(R, "EVALUATE_MODULE", "openrealityview.release._absent_evaluate_module_for_test")
    run_dir = env["root"] / "outputs" / "cpu-mini_d1"           # cpu-mini: the full mode would stop at the CUDA check
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "checkpoints" / "best.pt").write_bytes(b"x")
    (run_dir / "manifest.json").write_text(json.dumps({"status": "COMPLETED", "config": {"sha256": hashlib.sha256(
        FULL.read_bytes()).hexdigest()}}))
    assert _run(env, "evaluate", "--run-id", "d1", "--mode", "cpu-mini", "--approve-gpu") == 4
    assert "NOT_IMPLEMENTED" in capsys.readouterr().out
    ledger = run_dir / "budget" / "ledger.json"
    assert not ledger.exists() or json.loads(ledger.read_text())["segments"] == []
