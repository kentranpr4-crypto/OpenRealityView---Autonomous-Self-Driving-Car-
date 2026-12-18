"""Failure handling (C5, C6, C9 exit codes) on CPU: injected NaN -> exit 7 with a failure record; simulated CUDA OOM ->
exit 6; budget and VRAM decisions with mocks (no CUDA call anywhere). Label: CPU_SMOKE_PLUMBING_ONLY.
"""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")

from openrealityview.training import p3_checkpoint as CK  # noqa: E402
from openrealityview.training import p3_trainer as T  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SMOKE_CFG = REPO / "configs" / "p3_cpu_smoke.yaml"


@pytest.fixture(autouse=True)
def _gpu_hidden(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")     # --cpu-smoke requires exactly the empty string (F13)


def _cli_args(out: Path, **kw):
    base = dict(out=str(out), resume=None, max_steps=6, force_resume=False, device=None, gpu_approval=False,
                cpu_smoke=True)
    base.update(kw)
    return types.SimpleNamespace(**base)


@pytest.fixture
def cfg_every_step(tmp_path):
    cfg = yaml.safe_load(SMOKE_CFG.read_text(encoding="utf-8"))
    cfg["runtime"]["checkpoint_every_steps"] = 1       # a last-good checkpoint exists after every step
    path = tmp_path / "cfg_every_step.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


@pytest.mark.requires_p3_data
def test_injected_nan_exits_7_with_failure_record_and_last_good_checkpoint(cfg_every_step, tmp_path):
    out = tmp_path / "nan_run"

    def hook(event, step, o):
        if event == "after_forward" and step == 2:
            o = dict(o)
            o["drivable"] = o["drivable"] * float("nan")        # injected fault: NaN logits at step 2
        return o

    code = T.run_cli(cfg_path=cfg_every_step, args=_cli_args(out), argv=["test"], hooks=hook)
    assert code == T.EXIT_NONFINITE == 7
    rec = json.loads((out / "FAILURE_RECORD.json").read_text(encoding="utf-8"))
    assert rec["exit_code"] == 7 and rec["step"] == 2
    assert rec["term"] in {"drivable_bce", "total"}, rec["term"]
    assert rec["label"] == "CPU_SMOKE_PLUMBING_ONLY"
    good = rec["last_good_checkpoint"]
    assert good and Path(good).is_file(), "the failure record must point to an existing last good checkpoint"
    ck = CK.load_checkpoint(good)
    assert ck["step"] == 1, "the last good checkpoint is the one written after step 1, before the fault"
    manifest = json.loads((out / "RUN_MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["exit_code"] == 7 and manifest["status"] == "FAILED_NONFINITE"


@pytest.mark.requires_p3_data
def test_nan_in_the_update_is_never_applied_to_the_saved_state(cfg_every_step, tmp_path):
    out = tmp_path / "nan_run2"

    def hook(event, step, o):
        if event == "after_forward" and step == 2:
            o = dict(o)
            o["dynamic"] = o["dynamic"] * float("inf")
        return o

    assert T.run_cli(cfg_path=cfg_every_step, args=_cli_args(out), argv=["t"], hooks=hook) == 7
    ck = CK.load_checkpoint(json.loads((out / "FAILURE_RECORD.json").read_text())["last_good_checkpoint"])
    assert all(torch.isfinite(v).all() for v in ck["model"].values() if torch.is_tensor(v) and v.is_floating_point())


@pytest.mark.requires_p3_data
def test_simulated_cuda_oom_exits_6_with_emergency_record(cfg_every_step, tmp_path):
    out = tmp_path / "oom_run"

    def hook(event, step, o):
        if event == "after_forward" and step == 2:
            # a mock: the exception class of torch.cuda, raised on CPU; no CUDA call is made
            raise torch.cuda.OutOfMemoryError("mock OOM at step 2")
        return o

    code = T.run_cli(cfg_path=cfg_every_step, args=_cli_args(out), argv=["t"], hooks=hook)
    assert code == T.EXIT_OOM == 6
    rec = json.loads((out / "OOM_RECORD.json").read_text(encoding="utf-8"))
    assert rec["exit_code"] == 6 and rec["step_in_progress"] == 2
    assert rec["last_good_checkpoint"] and Path(rec["last_good_checkpoint"]).is_file()


def test_exit_code_mapping_for_each_stop_type():
    assert T.exit_code_for(T.NonFiniteError("total", 3)) == 7
    assert T.exit_code_for(T.OOMStop("x")) == 6
    assert T.exit_code_for(T.BudgetStop("wall_or_gpu_hours", "x")) == 8
    assert T.exit_code_for(T.ConfigError("x")) == 2
    assert T.exit_code_for(RuntimeError("x")) == 1


def test_budget_decisions_are_pure_and_correct():
    assert T.budget_decision(121.0, 2.0, None) is not None          # 2.02 min > 2 min
    assert T.budget_decision(119.0, 2.0, None) is None
    assert T.budget_decision(3600.0 * 0.6, None, 0.5) is not None   # 0.6 h > 0.5 h
    assert T.budget_decision(3600.0 * 0.4, None, 0.5) is None
    assert T.vram_decision(3.6, 3.5) is not None
    assert T.vram_decision(3.4, 3.5) is None
    assert T.vram_decision(9.9, None) is None


def test_gpu_checks_stop_on_reserved_vram_plus_overhead_with_mocked_queries(monkeypatch):
    """_gpu_checks reads memory_reserved (the cap) and max_memory_allocated (logged). Both are mocked: no CUDA call.
    reserved 3.0 GB + overhead 0.6 GB = 3.6 GB > 3.5 GB cap -> stop, even though allocated (2.0) is below the cap."""
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda dev=None: int(2.0 * 1024 ** 3))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev=None: int(3.0 * 1024 ** 3))
    tr = T.P3Trainer.__new__(T.P3Trainer)
    tr.dev = torch.device("cpu")          # the check is entered for cuda only; call it directly with a cpu device
    tr.steps_log = [{}]
    tr.s = types.SimpleNamespace(max_vram_gb=3.5, max_wall_minutes=None, context_overhead_gb=0.6)
    tr.clock, tr._t0, tr.elapsed_prior, tr.gpu_hours_cap = (lambda: 0.0), None, 0.0, None
    with pytest.raises(T.BudgetStop) as ei:
        tr._gpu_checks()
    assert ei.value.reason == "max_vram_gb"
    rec = tr.steps_log[-1]
    assert rec["vram_allocated_peak_gb"] == pytest.approx(2.0, abs=1e-3)
    assert rec["vram_reserved_gb"] == pytest.approx(3.0, abs=1e-3)
    assert rec["vram_check_gb"] == pytest.approx(3.6, abs=1e-3)


def test_vram_decision_counts_the_overhead():
    assert T.vram_decision(2.9, 3.5, overhead_gb=0.6) is None        # 3.5 is not above 3.5
    assert T.vram_decision(2.95, 3.5, overhead_gb=0.6) is not None


@pytest.mark.requires_p3_data
def test_cpu_run_never_queries_cuda(monkeypatch, cfg_every_step, tmp_path):
    """A CPU smoke run must not call torch.cuda.max_memory_allocated (or any cuda query)."""
    calls = []
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a, **k: calls.append("max_memory") or 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: calls.append("is_available") or False)
    out = tmp_path / "no_cuda"
    code = T.run_cli(cfg_path=cfg_every_step, args=_cli_args(out, max_steps=3), argv=["t"])
    assert code == 0
    assert calls == [], f"CUDA queried on a CPU run: {calls}"
