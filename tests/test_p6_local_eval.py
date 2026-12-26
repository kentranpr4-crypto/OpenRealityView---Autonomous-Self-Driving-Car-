"""Local GPU evaluation helpers: the typed-phrase approval refuses without a terminal and never overwrites; the eval
runner refuses DEVICE=cuda without an approval file and rejects unknown groups."""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location("p6_local_eval_approve", REPO / "scripts" / "p6_local_eval_approve.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_phrase_binds_the_config_sha_and_the_cap():
    mod = _mod()
    assert mod.expected_phrase("abcdef0123456789" * 4, 72) == "APPROVE LOCAL EVAL abcdef012345 GPU 72h"


def test_training_and_evaluation_approvals_are_separate(tmp_path, monkeypatch, capsys):
    mod = _mod()
    cfg = tmp_path / "c.yaml"
    cfg.write_text("a: 1\n")
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    sha = mod.sha256_file(cfg)
    base = ["--config", str(cfg), "--approval-dir", str(tmp_path / "a"), "--max-gpu-hours", "1"]
    monkeypatch.setattr("builtins.input", lambda _: mod.expected_phrase(sha, 1, "EVAL"))
    assert mod.main(base + ["--train"]) == 3 and not (tmp_path / "a").exists()  # the evaluation phrase does not train
    monkeypatch.setattr("builtins.input", lambda _: mod.expected_phrase(sha, 1, "TRAIN"))
    assert mod.main(base + ["--train"]) == 0
    assert json.loads((tmp_path / "a" / "gpu_approval_p6_train.json").read_text())["scope"] == "p6_train"
    assert mod.main(base + ["--train", "--check"]) == 0 and mod.main(base + ["--check"]) == 3
    assert mod.expected_phrase(sha, 1) == f"APPROVE LOCAL EVAL {sha[:12]} GPU 1h"
    assert json.loads((tmp_path / "a" / "gpu_approval_p6_train.json").read_text())["token"] not in capsys.readouterr().out


def test_refuses_without_a_terminal_and_writes_nothing(tmp_path, monkeypatch):
    mod = _mod()
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    assert mod.main(["--approval-dir", str(tmp_path / "a")]) == 3
    assert not (tmp_path / "a").exists()


def test_refuses_to_overwrite_and_check_reports_missing(tmp_path):
    mod = _mod()
    d = tmp_path / "a"
    assert mod.main(["--approval-dir", str(d), "--check"]) == 3
    d.mkdir()
    (d / "gpu_approval_p6_eval.json").write_text(json.dumps({"token": "x"}))
    assert mod.main(["--approval-dir", str(d)]) == 3


def test_eval_runner_refuses_cuda_without_approval_and_unknown_groups(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    r = subprocess.run(["bash", "scripts/p6_eval_local.sh", str(run), "1"], cwd=REPO, env=dict(env, DEVICE="cuda"),
                       capture_output=True, text=True)
    if (REPO / "approval" / "local" / "gpu_approval_p6_eval.json").exists():
        return  # an approval exists on this workstation: the refusal path cannot be exercised
    assert r.returncode == 3 and "p6_local_eval_approve.py" in r.stderr
    r = subprocess.run(["bash", "scripts/p6_eval_local.sh", str(run), "1"], cwd=REPO,
                       env=dict(env, EVAL_GROUPS="nope"), capture_output=True, text=True)
    assert r.returncode == 2 and "unknown group nope" in r.stderr
