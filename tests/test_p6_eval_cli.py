"""CLI contract tests for scripts/p6_closed_loop_eval.py (subprocess; no MetaDrive is imported on refusal paths)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "p6_closed_loop_eval.py"
EVAL_CFG = REPO / "configs" / "p6_eval.yaml"


def _env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in ("ORV_GPU_APPROVAL_TOKEN", "ORV_GPU_APPROVAL_FILE")}
    env["CUDA_VISIBLE_DEVICES"] = ""
    env.update(extra)
    return env


def _run(args, cwd, **env_extra):
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, cwd=str(cwd),
                          env=_env(**env_extra), timeout=300, check=False)


def test_help_exits_zero():
    proc = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, env=_env(),
                          timeout=120, check=False)
    assert proc.returncode == 0
    assert "--device" in proc.stdout and "--i-have-gpu-approval" in proc.stdout


def test_cuda_without_approval_is_refused_with_exit_3_and_writes_nothing(tmp_path):
    out = tmp_path / "eval_out"
    proc = _run(["--policy", "expert", "--split", "val", "--episodes", "1", "--out", str(out), "--device", "cuda",
                 "--no-render"], cwd=tmp_path, ORV_GPU_APPROVAL_FILE=str(tmp_path / "absent.json"))
    assert proc.returncode == 3, proc.stderr
    assert "REFUSED" in proc.stderr and "approval file not found" in proc.stderr
    assert not out.exists()


def test_cuda_with_approval_but_no_flag_is_refused_with_exit_3(tmp_path):
    from openrealityview.closed_loop.gpu_gate import write_new_json_0600
    from openrealityview.training.gate import sha256_file

    token = "t0ken-value-long-enough-0123456789"
    approval = tmp_path / "gpu_approval_p6_eval.json"
    write_new_json_0600(approval, {"token": token, "scope": "p6_eval", "config_sha256": sha256_file(EVAL_CFG),
                                   "max_gpu_hours": 1.0})
    out = tmp_path / "eval_out"
    proc = _run(["--policy", "expert", "--split", "val", "--episodes", "1", "--out", str(out), "--device", "cuda",
                 "--no-render"], cwd=tmp_path, ORV_GPU_APPROVAL_FILE=str(approval), ORV_GPU_APPROVAL_TOKEN=token)
    assert proc.returncode == 3
    assert "--i-have-gpu-approval is missing" in proc.stderr
    assert token not in proc.stdout and token not in proc.stderr  # the token value is never printed
    assert not out.exists()


def test_cuda_with_approval_for_another_config_is_refused(tmp_path):
    from openrealityview.closed_loop.gpu_gate import write_new_json_0600

    token = "t0ken-value-long-enough-0123456789"
    approval = tmp_path / "gpu_approval_p6_eval.json"
    write_new_json_0600(approval, {"token": token, "scope": "p6_eval", "config_sha256": "0" * 64,
                                   "max_gpu_hours": 1.0})
    proc = _run(["--policy", "expert", "--split", "val", "--episodes", "1", "--out", str(tmp_path / "o"),
                 "--device", "cuda", "--no-render", "--i-have-gpu-approval"], cwd=tmp_path,
                ORV_GPU_APPROVAL_FILE=str(approval), ORV_GPU_APPROVAL_TOKEN=token)
    assert proc.returncode == 3
    assert "config_sha256 does not match" in proc.stderr


def test_no_render_with_an_image_policy_is_a_usage_error(tmp_path):
    proc = _run(["--policy", "bc", "--split", "val", "--episodes", "1", "--out", str(tmp_path / "o"),
                 "--no-render"], cwd=tmp_path)
    assert proc.returncode == 2
    assert "only valid for expert/random/constant" in proc.stderr


def test_seeds_outside_the_split_are_a_usage_error(tmp_path):
    proc = _run(["--policy", "random", "--split", "val", "--episodes", "5", "--seed-start", "1048",
                 "--out", str(tmp_path / "o"), "--no-render"], cwd=tmp_path)
    assert proc.returncode == 2
    assert "fall outside split val" in proc.stderr


def test_missing_checkpoint_is_a_usage_error(tmp_path):
    proc = _run(["--policy", "bc", "--checkpoint", str(tmp_path / "nope.pt"), "--split", "val", "--episodes", "1",
                 "--out", str(tmp_path / "o")], cwd=tmp_path)
    assert proc.returncode == 2
    assert "checkpoint not found" in proc.stderr


@pytest.mark.slow
def test_resume_conflict_is_a_usage_error_not_an_overwrite(tmp_path):
    pytest.importorskip("metadrive")  # runs the real physics env (render off): needs the simulator
    out = tmp_path / "o"
    first = _run(["--policy", "random", "--split", "val", "--episodes", "1", "--max-steps", "2", "--out", str(out),
                  "--no-render"], cwd=tmp_path)
    assert first.returncode == 0, first.stderr + first.stdout
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["splits"]["val"]["groups"]["random"]["n_episodes"] == 1
    second = _run(["--policy", "random", "--split", "val", "--episodes", "1", "--max-steps", "2", "--out", str(out),
                   "--no-render"], cwd=tmp_path)
    assert second.returncode == 2
    assert "pass --resume" in second.stderr
