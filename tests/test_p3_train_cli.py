"""CLI contract (C9) and GPU preflight decisions with mocks (no CUDA is ever called; CUDA_VISIBLE_DEVICES is '').

Exit codes checked here: 0 ok, 2 usage/config, 3 refused, 4 legacy placeholder approved, 5 torch/CUDA unavailable.
Exit codes 6, 7, 8 are checked in test_p3_train_failures.py. Label: CPU_SMOKE_PLUMBING_ONLY.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
TRAIN_CFG = REPO / "configs" / "train_bev.yaml"
SMOKE_CFG = REPO / "configs" / "p3_cpu_smoke.yaml"
PILOT_CFG = REPO / "configs" / "p3_pilot.yaml"
TOKEN = "p3-test-approval-token-0123456789"

pytest.importorskip("torch")

from openrealityview.training import p3_trainer as T  # noqa: E402
from openrealityview.training import train_bev  # noqa: E402


@pytest.fixture(autouse=True)
def _hidden_gpu_and_no_real_approval(monkeypatch, tmp_path):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv("ORV_GPU_APPROVAL_TOKEN", raising=False)
    monkeypatch.setenv("ORV_GPU_APPROVAL_FILE", str(tmp_path / "no_such_approval.json"))


def _approval(tmp_path: Path, cfg: Path, scope: str = "train_bev") -> Path:
    f = tmp_path / "approval.json"
    f.write_text(json.dumps({"token": TOKEN, "scope": scope,
                             "config_sha256": hashlib.sha256(cfg.read_bytes()).hexdigest(),
                             "max_gpu_hours": 0.5}), encoding="utf-8")
    return f


def _mode_cfg(tmp_path: Path, name: str = "cfg.yaml", edit=None, src: Path = SMOKE_CFG) -> Path:
    cfg = yaml.safe_load(src.read_text(encoding="utf-8"))
    if edit:
        edit(cfg)
    p = tmp_path / name
    p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return p


# ------------------------------------------------------------------ CLI exit codes

def test_dry_run_of_the_smoke_config_exits_zero(capsys):
    assert train_bev.main(["--config", str(SMOKE_CFG), "--dry-run"]) == 0
    assert "DRY_RUN" in capsys.readouterr().out


def test_default_run_without_approval_is_refused_with_3(capsys):
    assert train_bev.main(["--config", str(TRAIN_CFG)]) == 3
    assert "No training was started" in capsys.readouterr().out


def test_cpu_smoke_with_the_placeholder_config_is_refused_3(capsys):
    assert train_bev.main(["--config", str(TRAIN_CFG), "--cpu-smoke", "--out", "x"]) == 3
    assert "mode" in capsys.readouterr().out


def test_cpu_smoke_with_the_pilot_config_is_refused_3(tmp_path, capsys):
    assert train_bev.main(["--config", str(PILOT_CFG), "--cpu-smoke", "--out", str(tmp_path / "o")]) == 3
    assert "cpu_smoke" in capsys.readouterr().out
    assert not (tmp_path / "o").exists()


def test_cpu_smoke_usage_errors_are_2(tmp_path):
    assert train_bev.main(["--config", str(SMOKE_CFG), "--cpu-smoke"]) == 2                   # no --out
    assert train_bev.main(["--config", str(SMOKE_CFG), "--cpu-smoke", "--out", str(tmp_path / "o"),
                           "--device", "cuda"]) == 2
    assert train_bev.main(["--config", str(SMOKE_CFG), "--cpu-smoke", "--out", str(tmp_path / "o"),
                           "--max-steps", "999"]) == 2                                       # above the cap
    assert train_bev.main(["--config", str(SMOKE_CFG), "--dry-run", "--cpu-smoke"]) == 2


def test_cpu_smoke_refuses_a_gpu_approval_flag(tmp_path, capsys):
    assert train_bev.main(["--config", str(SMOKE_CFG), "--cpu-smoke", "--out", str(tmp_path / "o"),
                           "--i-have-gpu-approval"]) == 3
    assert "not a GPU run" in capsys.readouterr().out


def test_cpu_smoke_refuses_when_cuda_may_be_visible_and_is_available(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(T, "_cuda_available", lambda: True)           # mock: torch would report CUDA
    assert train_bev.main(["--config", str(SMOKE_CFG), "--cpu-smoke", "--out", str(tmp_path / "o")]) == 3
    assert "CUDA_VISIBLE_DEVICES" in capsys.readouterr().out


def test_pure_cpu_preflight_decisions():
    cfg = yaml.safe_load(SMOKE_CFG.read_text(encoding="utf-8"))
    never = lambda: (_ for _ in ()).throw(AssertionError("CUDA must not be queried here"))  # noqa: E731
    code, _ = T.cpu_preflight(cfg, has_out=True, device=None, gpu_approval_flag=False,
                              env={"CUDA_VISIBLE_DEVICES": ""}, cuda_available=never, torch_present=lambda: True)
    assert code == 0
    code, msg = T.cpu_preflight(cfg, has_out=True, device=None, gpu_approval_flag=False,
                                env={"CUDA_VISIBLE_DEVICES": "0"}, cuda_available=lambda: True,
                                torch_present=lambda: True)
    assert code == 3 and "CUDA" in msg
    code, _ = T.cpu_preflight(cfg, has_out=True, device=None, gpu_approval_flag=False,
                              env={"CUDA_VISIBLE_DEVICES": "0"}, cuda_available=never, torch_present=lambda: True)
    assert code == 3, "F13: only the exact empty string is accepted; CUDA is not even queried"
    code, _ = T.cpu_preflight(cfg, has_out=True, device=None, gpu_approval_flag=False,
                              env={"CUDA_VISIBLE_DEVICES": ""}, cuda_available=never, torch_present=lambda: False)
    assert code == 5


# ------------------------------------------------------------------ GPU path (approval mocked; never trains here)

def test_gpu_path_without_approval_is_refused_3_and_creates_nothing(tmp_path, capsys):
    out = tmp_path / "gpu_out"
    assert train_bev.main(["--config", str(PILOT_CFG), "--i-have-gpu-approval", "--device", "cuda",
                           "--out", str(out)]) == 3
    assert not out.exists()
    assert "AWAITING_GPU_APPROVAL" in capsys.readouterr().out


def test_gpu_path_with_mocked_approval_but_no_gpu_exits_5_and_never_trains_on_cpu(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("ORV_GPU_APPROVAL_FILE", str(_approval(tmp_path, PILOT_CFG)))
    monkeypatch.setenv("ORV_GPU_APPROVAL_TOKEN", TOKEN)
    out = tmp_path / "gpu_out"
    assert train_bev.main(["--config", str(PILOT_CFG), "--i-have-gpu-approval", "--device", "cuda",
                           "--out", str(out)]) == 5
    assert not out.exists(), "nothing may be written when the GPU is not usable"
    assert "CUDA_VISIBLE_DEVICES is empty" in capsys.readouterr().out


def test_gpu_path_with_mocked_approval_and_cuda_not_available_exits_5(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("ORV_GPU_APPROVAL_FILE", str(_approval(tmp_path, PILOT_CFG)))
    monkeypatch.setenv("ORV_GPU_APPROVAL_TOKEN", TOKEN)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(T, "_cuda_available", lambda: False)
    out = tmp_path / "gpu_out"
    assert train_bev.main(["--config", str(PILOT_CFG), "--i-have-gpu-approval", "--device", "cuda",
                           "--out", str(out)]) == 5
    assert not out.exists()
    assert "Refusing to fall back to CPU" in capsys.readouterr().out


def test_gpu_path_rejects_cpu_device_and_missing_out(monkeypatch, tmp_path):
    monkeypatch.setenv("ORV_GPU_APPROVAL_FILE", str(_approval(tmp_path, PILOT_CFG)))
    monkeypatch.setenv("ORV_GPU_APPROVAL_TOKEN", TOKEN)
    assert train_bev.main(["--config", str(PILOT_CFG), "--i-have-gpu-approval", "--device", "cpu",
                           "--out", str(tmp_path / "o")]) == 2
    assert train_bev.main(["--config", str(PILOT_CFG), "--i-have-gpu-approval", "--device", "cuda"]) == 2


def test_placeholder_config_with_approval_is_not_trained(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("ORV_GPU_APPROVAL_FILE", str(_approval(tmp_path, TRAIN_CFG)))
    monkeypatch.setenv("ORV_GPU_APPROVAL_TOKEN", TOKEN)
    assert train_bev.main(["--config", str(TRAIN_CFG), "--i-have-gpu-approval"]) == 4
    assert "placeholder" in capsys.readouterr().out


def test_gpu_preflight_pure_decisions():
    never = lambda: (_ for _ in ()).throw(AssertionError("must not be queried"))  # noqa: E731
    yes = lambda: True  # noqa: E731
    no = lambda: False  # noqa: E731
    code, _ = T.gpu_preflight(gate_approved=False, gate_text="refused", device="cuda", has_out=True,
                              env={"CUDA_VISIBLE_DEVICES": "0"}, cuda_available=yes, torch_present=yes)
    assert code == 3
    code, _ = T.gpu_preflight(gate_approved=True, gate_text="", device="cuda", has_out=True,
                              env={"CUDA_VISIBLE_DEVICES": ""}, cuda_available=never, torch_present=yes)
    assert code == 5
    code, _ = T.gpu_preflight(gate_approved=True, gate_text="", device="cuda", has_out=True,
                              env={"CUDA_VISIBLE_DEVICES": "0"}, cuda_available=no, torch_present=yes)
    assert code == 5
    code, _ = T.gpu_preflight(gate_approved=True, gate_text="", device="cuda", has_out=True,
                              env={"CUDA_VISIBLE_DEVICES": "0"}, cuda_available=yes, torch_present=no)
    assert code == 5
    code, _ = T.gpu_preflight(gate_approved=True, gate_text="", device="cuda", has_out=True,
                              env={"CUDA_VISIBLE_DEVICES": "0"}, cuda_available=yes, torch_present=yes)
    assert code == 0, "with a usable GPU the preflight passes (the loop itself is not run in tests)"


# ------------------------------------------------------------------ one real CPU run (2 steps) and its manifest

@pytest.mark.requires_p3_data
def test_cpu_smoke_run_writes_labelled_outputs_and_a_complete_manifest(tmp_path):
    import types

    cfg = _mode_cfg(tmp_path)
    out = tmp_path / "run"
    ns = types.SimpleNamespace(out=str(out), resume=None, max_steps=3, force_resume=False, device=None,
                               gpu_approval=False, cpu_smoke=True)
    assert T.run_cli(cfg_path=cfg, args=ns, argv=["test"]) == 0
    m = json.loads((out / "RUN_MANIFEST.json").read_text(encoding="utf-8"))
    assert m["schema"] == "p3_run_manifest/1" and m["exit_code"] == 0 and m["status"] == "COMPLETED"
    assert m["label"] == "CPU_SMOKE_PLUMBING_ONLY" and m["device"] == "cpu"
    assert m["config_sha256"] == hashlib.sha256(cfg.read_bytes()).hexdigest()
    assert len(m["dataset"]["sha256"]) == 64 and m["dataset"]["n_files"] > 0
    assert m["split_manifest"]["sha256"] == "d2d1c3a2661827b2362a409e241a1afbc8c93a94b522227d78b740cf42ec23da"
    assert m["split_manifest"]["splits_read"] == [["p3_train", "train"], ["p3_val", "val"]]
    assert len(m["code_tree"]["sha256"]) == 64
    env = m["environment"]
    assert env["cuda_available"] is False and env["deterministic_algorithms"] is True
    assert env["torch_threads"] == 4 and env["python"] and env["torch"] and env["numpy"]
    assert m["seed"] == 0 and m["stop_reason"] == "max_steps" and m["steps"]["global_step"] == 3
    assert "command_line" in m and m["start_utc"] and m["end_utc"]
    assert m["policy_note"].startswith("Eval cells = observable")
    assert (out / "checkpoints" / "last.pt").is_file() and (out / "train_log.jsonl").is_file()


@pytest.mark.requires_p3_data
def test_resume_with_changed_config_is_refused_3_through_the_cli(tmp_path):
    import types

    cfg = _mode_cfg(tmp_path)
    out = tmp_path / "first"
    ns = types.SimpleNamespace(out=str(out), resume=None, max_steps=3, force_resume=False, device=None,
                               gpu_approval=False, cpu_smoke=True)
    assert T.run_cli(cfg_path=cfg, args=ns, argv=["t"]) == 0
    cfg2 = _mode_cfg(tmp_path, name="cfg_changed.yaml", edit=lambda c: c["optimizer"].__setitem__("lr", 1.0e-4))
    ns2 = types.SimpleNamespace(out=str(tmp_path / "second"), resume=str(out / "checkpoints" / "last.pt"),
                                max_steps=3, force_resume=False, device=None, gpu_approval=False, cpu_smoke=True)
    assert T.run_cli(cfg_path=cfg2, args=ns2, argv=["t"]) == 3
    m = json.loads((tmp_path / "second" / "RUN_MANIFEST.json").read_text(encoding="utf-8"))
    assert m["status"] == "REFUSED_RESUME" and m["exit_code"] == 3
