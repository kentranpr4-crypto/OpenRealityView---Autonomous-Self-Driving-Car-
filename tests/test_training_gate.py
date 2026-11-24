"""GPU approval gate: refusal paths, dry-run, and proof that neither path imports torch.

Subprocess tests use a meta-path recorder that logs every attempt to import torch. torch is not installed
here, so the recorder returns "not found" and records the attempt. A dry-run or refusal must record none.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from openrealityview.training import gate

REPO = Path(__file__).resolve().parents[1]
TRAIN_BEV_CFG = REPO / "configs" / "train_bev.yaml"
RENDERER_CFG = REPO / "configs" / "renderer.yaml"
BEV_CFG = REPO / "configs" / "bev.yaml"
TOKEN = "a-long-local-approval-token-0123456789"


def _clean_env(**extra: str) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("ORV_GPU_")}
    env.update(extra)
    return env


def _run_module(module: str, args: list, env: dict, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", module, *args],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _write_approval(path: Path, *, scope: str, config: Path, token: str = TOKEN, hours: float = 2.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "token": token,
        "scope": scope,
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "max_gpu_hours": hours,
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


# ------------------------------------------------------------------ unit: gate decision logic

def test_gate_refuses_with_no_approval_at_all(tmp_path):
    d = gate.check_gpu_approval(scope="train_bev", config_path=TRAIN_BEV_CFG, flag_present=False,
                                env={}, approval_file=tmp_path / "missing.json")
    assert not d.approved
    assert d.status == gate.STATUS_AWAITING == "AWAITING_GPU_APPROVAL"
    joined = " | ".join(d.reasons)
    assert "CLI flag" in joined and gate.ENV_TOKEN in joined and "approval file not found" in joined


def test_gate_refuses_flag_without_env_token(tmp_path):
    f = _write_approval(tmp_path / "a.json", scope="train_bev", config=TRAIN_BEV_CFG)
    d = gate.check_gpu_approval(scope="train_bev", config_path=TRAIN_BEV_CFG, flag_present=True,
                                env={}, approval_file=f)
    assert not d.approved and any(gate.ENV_TOKEN in r for r in d.reasons)


def test_gate_refuses_wrong_token(tmp_path):
    f = _write_approval(tmp_path / "a.json", scope="train_bev", config=TRAIN_BEV_CFG)
    d = gate.check_gpu_approval(scope="train_bev", config_path=TRAIN_BEV_CFG, flag_present=True,
                                env={gate.ENV_TOKEN: "x" * 20 + "WRONG"}, approval_file=f)
    assert not d.approved
    assert any("does not match" in r for r in d.reasons)
    assert TOKEN not in d.as_text(), "token value must never be echoed"


@pytest.mark.parametrize("placeholder", ["", "REPLACE_ME", "changeme", "short"])
def test_gate_refuses_placeholder_or_short_token(tmp_path, placeholder):
    f = _write_approval(tmp_path / "a.json", scope="train_bev", config=TRAIN_BEV_CFG, token=TOKEN)
    d = gate.check_gpu_approval(scope="train_bev", config_path=TRAIN_BEV_CFG, flag_present=True,
                                env={gate.ENV_TOKEN: placeholder}, approval_file=f)
    assert not d.approved


def test_gate_refuses_scope_mismatch(tmp_path):
    f = _write_approval(tmp_path / "a.json", scope="train_renderer", config=TRAIN_BEV_CFG)
    d = gate.check_gpu_approval(scope="train_bev", config_path=TRAIN_BEV_CFG, flag_present=True,
                                env={gate.ENV_TOKEN: TOKEN}, approval_file=f)
    assert not d.approved and any("scope" in r for r in d.reasons)


def test_gate_refuses_when_config_was_edited_after_approval(tmp_path):
    cfg_copy = tmp_path / "train_bev.yaml"
    cfg_copy.write_bytes(TRAIN_BEV_CFG.read_bytes())
    f = _write_approval(tmp_path / "a.json", scope="train_bev", config=cfg_copy)
    cfg_copy.write_text(cfg_copy.read_text() + "\n# edited after approval\n", encoding="utf-8")
    d = gate.check_gpu_approval(scope="train_bev", config_path=cfg_copy, flag_present=True,
                                env={gate.ENV_TOKEN: TOKEN}, approval_file=f)
    assert not d.approved and any("config_sha256" in r for r in d.reasons)


def test_gate_refuses_invalid_json_and_bad_hours(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    d = gate.check_gpu_approval(scope="train_bev", config_path=TRAIN_BEV_CFG, flag_present=True,
                                env={gate.ENV_TOKEN: TOKEN}, approval_file=bad)
    assert not d.approved and any("not valid JSON" in r for r in d.reasons)
    f = _write_approval(tmp_path / "h.json", scope="train_bev", config=TRAIN_BEV_CFG, hours=0)
    d2 = gate.check_gpu_approval(scope="train_bev", config_path=TRAIN_BEV_CFG, flag_present=True,
                                 env={gate.ENV_TOKEN: TOKEN}, approval_file=f)
    assert not d2.approved and any("max_gpu_hours" in r for r in d2.reasons)


def test_gate_approves_only_when_every_condition_holds(tmp_path):
    f = _write_approval(tmp_path / "a.json", scope="train_bev", config=TRAIN_BEV_CFG)
    d = gate.check_gpu_approval(scope="train_bev", config_path=TRAIN_BEV_CFG, flag_present=True,
                                env={gate.ENV_TOKEN: TOKEN}, approval_file=f)
    assert d.approved and d.reasons == ()
    assert d.status == gate.STATUS_APPROVED


def test_gate_source_has_no_torch_or_cuda_import():
    """Static proof: the gate and both entry points never import torch or call CUDA."""
    pat = re.compile(r"^\s*(import|from)\s+torch\b", re.M)
    for name in ("gate.py", "train_bev.py", "train_renderer.py", "budget.py"):
        src = (REPO / "src/openrealityview/training" / name).read_text(encoding="utf-8")
        assert not pat.search(src), f"{name} imports torch at module level"
        assert "torch.cuda" not in src and ".cuda(" not in src, f"{name} references CUDA"


# ------------------------------------------------------------------ CLI (subprocess)

@pytest.mark.parametrize("module,cfg", [
    ("openrealityview.training.train_bev", "configs/train_bev.yaml"),
    ("openrealityview.training.train_renderer", "configs/renderer.yaml"),
])
def test_cli_refuses_by_default_with_nonzero_exit(module, cfg, tmp_path):
    env = _clean_env(ORV_GPU_APPROVAL_FILE=str(tmp_path / "none.json"))
    p = _run_module(module, ["--config", cfg], env)
    assert p.returncode == 3, p.stdout + p.stderr
    assert "AWAITING_GPU_APPROVAL" in p.stdout
    assert "No training was started" in p.stdout


def test_cli_refuses_flag_alone(tmp_path):
    env = _clean_env(ORV_GPU_APPROVAL_FILE=str(tmp_path / "none.json"))
    p = _run_module("openrealityview.training.train_bev",
                    ["--config", "configs/train_bev.yaml", "--i-have-gpu-approval"], env)
    assert p.returncode == 3
    assert gate.ENV_TOKEN in p.stdout


def test_cli_approved_path_still_launches_nothing(tmp_path):
    """Even with full approval, this package stops after the checks (no torch here -> exit 5)."""
    f = _write_approval(tmp_path / "a.json", scope="train_bev", config=TRAIN_BEV_CFG)
    env = _clean_env(ORV_GPU_APPROVAL_FILE=str(f), ORV_GPU_APPROVAL_TOKEN=TOKEN)
    p = _run_module("openrealityview.training.train_bev",
                    ["--config", "configs/train_bev.yaml", "--i-have-gpu-approval"], env)
    assert p.returncode in (4, 5), p.stdout + p.stderr
    assert "Nothing was launched" in (p.stdout + p.stderr) or "NOT_IMPLEMENTED" in p.stdout
    assert TOKEN not in p.stdout + p.stderr


def test_cli_missing_config_is_usage_error(tmp_path):
    env = _clean_env()
    p = _run_module("openrealityview.training.train_bev", ["--config", "configs/nope.yaml"], env)
    assert p.returncode == 2


@pytest.mark.parametrize("module,cfg", [
    ("openrealityview.training.train_bev", "configs/train_bev.yaml"),
    ("openrealityview.training.train_renderer", "configs/renderer.yaml"),
])
def test_dry_run_exits_zero_and_prints_budget(module, cfg, tmp_path):
    env = _clean_env(ORV_GPU_APPROVAL_FILE=str(tmp_path / "none.json"))
    p = _run_module(module, ["--config", cfg, "--dry-run"], env)
    out = p.stdout
    assert p.returncode == 0, out + p.stderr
    assert "DRY_RUN" in out
    assert "== budget:" in out and "params (EXACT, analytic)" in out
    assert "VRAM ESTIMATE" in out and "GPU-hours ESTIMATE" in out
    assert "AWAITING_GPU_APPROVAL" in out  # informational gate status
    assert "ESTIMATE" in out


# ------------------------------------------------------------------ torch never imported

_RECORDER = r"""
import sys, json
class Recorder:
    attempts = []
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            Recorder.attempts.append(name)
        return None
sys.meta_path.insert(0, Recorder())
from openrealityview.training import {mod} as m
rc = m.main({argv!r})
print("RC=", rc)
print("TORCH_ATTEMPTS=", json.dumps(Recorder.attempts))
print("TORCH_IN_SYS_MODULES=", "torch" in sys.modules)
"""


@pytest.mark.parametrize("mod,argv", [
    ("train_bev", ["--config", "configs/train_bev.yaml", "--dry-run"]),
    ("train_bev", ["--config", "configs/train_bev.yaml"]),
    ("train_renderer", ["--config", "configs/renderer.yaml", "--dry-run"]),
    ("train_renderer", ["--config", "configs/renderer.yaml"]),
])
def test_dry_run_and_refusal_never_import_torch(mod, argv, tmp_path):
    env = _clean_env(ORV_GPU_APPROVAL_FILE=str(tmp_path / "none.json"))
    code = _RECORDER.format(mod=mod, argv=argv)
    p = subprocess.run([sys.executable, "-c", code], cwd=str(REPO), env=env, capture_output=True,
                       text=True, timeout=120)
    out = p.stdout
    assert "TORCH_ATTEMPTS= []" in out, out + p.stderr
    assert "TORCH_IN_SYS_MODULES= False" in out, out + p.stderr


# ------------------------------------------------------------------ config consistency

def test_train_bev_grid_matches_bev_yaml():
    bev = yaml.safe_load(BEV_CFG.read_text())["grid"]
    tb = yaml.safe_load(TRAIN_BEV_CFG.read_text())["grid"]
    assert tb == bev, "configs/train_bev.yaml grid must equal configs/bev.yaml grid"


def test_renderer_bev_grid_is_state_resolution():
    """Renderer consumes the temporal state (bev_stride 2 => 0.5 m) produced by train_bev."""
    bev = yaml.safe_load(BEV_CFG.read_text())["grid"]
    tb = yaml.safe_load(TRAIN_BEV_CFG.read_text())
    rd = yaml.safe_load(RENDERER_CFG.read_text())["bev_features"]
    stride = tb["model"]["bev_stride"]
    assert rd["resolution"] == pytest.approx(bev["resolution"] * stride)
    for k in ("x_min", "x_max", "y_min", "y_max"):
        assert rd[k] == bev[k]
    assert rd["channels"] == tb["model"]["bev_channels"]


def test_splits_are_by_scene_never_frame():
    tb = yaml.safe_load(TRAIN_BEV_CFG.read_text())
    assert tb["splits"]["unit"] == "scene"
    assert "PLACEHOLDER" in tb["data"]["root"], "no training dataset may be assumed to exist"


def test_configs_declare_awaiting_status_and_no_oracle_inputs():
    tb = yaml.safe_load(TRAIN_BEV_CFG.read_text())
    assert tb["status"] == "AWAITING_GPU_APPROVAL"
    rd = yaml.safe_load(RENDERER_CFG.read_text())
    assert rd["checkpoint"] is None
    assert rd["flow_matching"]["status"] == "NOT_IMPLEMENTED"
    forbidden = {"targets/actors.json", "targets/virtual_rgb", "lidar"}
    assert forbidden <= set(tb["data"]["oracle_forbidden_at_inference"])
