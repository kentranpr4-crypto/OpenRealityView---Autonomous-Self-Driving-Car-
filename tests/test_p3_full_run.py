"""P3-G2 end-to-end CPU-mini runs through the real orchestrator, trainer and ledger (DEVELOPER mode only; labelled
CPU_MINI_DEV_ONLY). Uses the real P3 train/val scenes through symlinks in a staging release root (no data copy).
Covers: smoke, train, SIGTERM -> resumable checkpoint, resume without repeating epochs and with the ledger preserved,
second signal -> exit 11, mocked CUDA OOM -> exit 6, budget expiry -> BUDGET_EXHAUSTED + checkpoint + refused resume
until a renewed cap AND a new config hash, config change on resume refused, smoke failure -> no training.
No GPU, no network. Tokens are random and live in tmp_path.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import secrets
import shutil
import signal
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.requires_p3_data

torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]
FULL = REPO / "configs" / "p3_full.yaml"
SCENES = REPO / "runs" / "p3g0" / "scenes"
MANIFEST_DIR = REPO / "runs" / "p3g0" / "splits"

from openrealityview.training import p3_checkpoint as CK  # noqa: E402
from openrealityview.training import p3_release_run as R  # noqa: E402


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _make_release(root: Path, config_text: str = None) -> Path:
    """A staging release root: config (byte-identical unless config_text is given), manifests, symlinked scenes."""
    (root / "config").mkdir(parents=True)
    (root / "manifests").mkdir()
    (root / "data").mkdir()
    cfg = root / "config" / "p3_full.yaml"
    cfg.write_text(config_text if config_text is not None else FULL.read_text(encoding="utf-8"), encoding="utf-8")
    shutil.copy(MANIFEST_DIR / "P3_SPLIT_MANIFEST.json", root / "manifests")
    shutil.copy(MANIFEST_DIR / "P3_SPLIT_MANIFEST.sha256", root / "manifests")
    shutil.copy(MANIFEST_DIR / "P3_DATA_LOCK_RECORD.json", root / "manifests")
    shutil.copy(SCENES / "DATA_LOCK.sha256", root / "manifests")
    (root / "data" / "train").symlink_to(SCENES / "train")
    (root / "data" / "val").symlink_to(SCENES / "val")
    return cfg


def _approval(path: Path, cfg: Path, hours: float = 0.5):
    token = secrets.token_urlsafe(24)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"token": token, "scope": "train_bev", "config_sha256": _sha(cfg),
                                "max_gpu_hours": hours}), encoding="utf-8")
    return token


@pytest.fixture
def rel(tmp_path, monkeypatch):
    if not (SCENES / "train").is_dir() or not (SCENES / "val").is_dir():
        pytest.skip("P3 scenes absent")
    root = tmp_path / "release"
    cfg = _make_release(root)
    token = _approval(tmp_path / "approval" / "gpu_approval.json", cfg)
    monkeypatch.setenv("ORV_GPU_APPROVAL_FILE", str(tmp_path / "approval" / "gpu_approval.json"))
    monkeypatch.setenv("ORV_GPU_APPROVAL_TOKEN", token)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv("ORV_DEV_BUDGET_CAP_S", raising=False)
    return {"root": root, "cfg": cfg, "token": token, "tmp": tmp_path, "monkeypatch": monkeypatch}


def _cli(rel, *args, hooks=None, config: Path = None):
    cfg = config or rel["cfg"]
    return R.main(["--config", str(cfg), "--root", str(rel["root"]), "--mode", "cpu-mini", "--approve-gpu", *args],
                  hooks=hooks)


def _smoke_first(rel, run_id):
    """The launcher runs the smoke stage before the train stage. Hooks in these tests target the TRAIN trainer, so the
    smoke (which also receives the test hook) must already have passed. Without this the hook would fire in the smoke."""
    assert _cli(rel, "smoke", "--run-id", run_id) == 0


def _run_dir(rel, run_id):
    return rel["root"] / "outputs" / f"cpu-mini_{run_id}"


def _status(rel, run_id):
    return json.loads((_run_dir(rel, run_id) / "status.json").read_text(encoding="utf-8"))


def _train_rows(rel, run_id):
    with (_run_dir(rel, run_id) / "metrics" / "train.csv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _train_log(rel, run_id):
    return [json.loads(x) for x in (_run_dir(rel, run_id) / "train_log.jsonl").read_text().splitlines() if x.strip()]


# ------------------------------------------------------------------------------------------------ smoke

def test_smoke_cpu_mini_runs_four_real_steps_and_passes_every_check(rel):
    assert _cli(rel, "smoke", "--run-id", "smk") == 0
    res = json.loads((_run_dir(rel, "smk") / "smoke" / "SMOKE_RESULT.json").read_text())
    assert res["verdict"] == "PASS" and res["steps"] == 4 and res["label"] == "CPU_MINI_DEV_ONLY"
    checks = res["checks"]
    for name in ("tensors_on_device", "forward_backward_ok", "loss_finite", "grads_finite",
                 "optimizer_changed_weights", "checkpoint_round_trip", "loader_keys_shapes", "no_oom"):
        assert checks[name]["ok"] is True, name
    assert checks["optimizer_changed_weights"]["max_abs_delta"] > 0
    assert checks["loader_keys_shapes"]["model_input_keys"] == ["images", "scatter_index", "warp_grids"]
    assert checks["vram_measured"]["status"] == "NOT_MEASURED"        # CPU: never a number
    assert res["fingerprint"]["device"] == "cpu" and res["fingerprint"]["gpu_name"] is None
    assert len(res["fingerprint"]["code_tree_sha256"]) == 64 and len(res["dataset_sha256"]) == 64
    assert (_run_dir(rel, "smk") / "smoke" / "checkpoints" / "last.pt.sha256.json").is_file()
    assert not (_run_dir(rel, "smk") / "checkpoints").exists(), "smoke never writes the run's checkpoints"


def test_smoke_failure_exits_nonzero_and_no_training_starts(rel):
    def hook(event, step, out):
        if event == "after_forward" and step == 1:
            out = dict(out)
            out["drivable"] = out["drivable"] * float("nan")   # injected NaN: the trainer raises NonFiniteError
        return out

    assert _cli(rel, "smoke", "--run-id", "smkbad", hooks=hook) == 7
    res = json.loads((_run_dir(rel, "smkbad") / "smoke" / "SMOKE_RESULT.json").read_text())
    assert res["verdict"] == "FAIL"
    assert not (_run_dir(rel, "smkbad") / "checkpoints" / "last.pt").exists()
    assert not (_run_dir(rel, "smkbad") / "train_log.jsonl").exists()


# ------------------------------------------------------------------------------------------------ train, labels, outputs

def test_train_cpu_mini_end_to_end_writes_labelled_outputs_and_no_token(rel, capsys):
    assert _cli(rel, "train", "--run-id", "e2e") == 0
    st = _status(rel, "e2e")
    assert st["status"] == "COMPLETED" and st["exit_code"] == 0 and st["label"] == "CPU_MINI_DEV_ONLY"
    rows = _train_rows(rel, "e2e")
    assert [r["step"] for r in rows] == ["1", "2", "3", "4"] and all(r["label"] == "CPU_MINI_DEV_ONLY" for r in rows)
    vrows = list(csv.DictReader((_run_dir(rel, "e2e") / "metrics" / "validation.csv").open()))
    assert [v["epoch"] for v in vrows] == ["0", "1"] and sum(v["best"] == "1" for v in vrows) == 1
    assert (_run_dir(rel, "e2e") / "checkpoints" / "best.pt").is_file()
    cfgcopy = _run_dir(rel, "e2e") / "config.yaml"
    assert cfgcopy.read_bytes() == FULL.read_bytes() and not os.access(cfgcopy, os.W_OK)
    man = json.loads((_run_dir(rel, "e2e") / "manifest.json").read_text())
    assert man["cpu_mini_overrides"]["applied_in_memory_only"] is True
    assert man["config"]["sha256"] == _sha(FULL)
    for p in _run_dir(rel, "e2e").rglob("*"):
        if p.is_file() and p.suffix != ".pt":
            assert rel["token"] not in p.read_text(errors="ignore"), f"token leaked into {p}"
    led = json.loads((_run_dir(rel, "e2e") / "budget" / "ledger.json").read_text())
    assert led["label"] == "CPU_MINI_DEV_ONLY" and led["status"] == "OK" and led["segments"][0]["kind"] == "train"
    assert led["cap"]["effective_s"] == pytest.approx(1800.0)


def test_status_stage_reports_a_completed_run_read_only(rel, capsys):
    assert _cli(rel, "train", "--run-id", "stat") == 0
    capsys.readouterr()
    assert R.main(["status", "--run-id", "stat", "--mode", "cpu-mini", "--root", str(rel["root"])]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "COMPLETED" and out["smoke_verdict"] == "PASS" and out["label"] == "CPU_MINI_DEV_ONLY"
    assert "best.pt" in out["checkpoints"]


# ------------------------------------------------------------------------------------------------ interrupt and resume

def test_sigterm_mid_run_writes_a_resumable_checkpoint_and_resume_continues_without_repeating(rel):
    sent = {"n": 0}

    def hook(event, step, out):
        if event == "after_forward" and step == 3 and sent["n"] == 0:
            sent["n"] += 1
            os.kill(os.getpid(), signal.SIGTERM)           # handled by the orchestrator: a stop request, not a kill
        return out

    _smoke_first(rel, "rs")
    assert _cli(rel, "train", "--run-id", "rs", hooks=hook) == R.EXIT_INTERRUPTED == 10
    st = _status(rel, "rs")
    assert st["status"] == "INTERRUPTED" and st["exit_code"] == 10
    ck = CK.load_checkpoint(_run_dir(rel, "rs") / "checkpoints" / "last.pt")   # sidecar verified
    assert (ck["epoch"], ck["cursor"], ck["step"]) == (1, 4, 3), "stopped at the optimizer-step boundary of step 3"
    segs = json.loads((_run_dir(rel, "rs") / "budget" / "ledger.json").read_text())["segments"]
    assert [x["kind"] for x in segs] == ["smoke", "train"]
    seg_before = segs[-1]
    assert seg_before["status"] == "CLOSED" and seg_before["outcome"].startswith("INTERRUPTED")

    assert _cli(rel, "train", "--run-id", "rs", "--resume") == 0
    st2 = _status(rel, "rs")
    assert st2["status"] == "COMPLETED" and st2["global_step"] == 4
    log = _train_log(rel, "rs")
    steps = [r["step"] for r in log]
    assert steps == [1, 2, 3, 4], "no step was applied twice and none was skipped"
    assert [r["epoch"] for r in log] == [0, 0, 1, 1]
    vrows = list(csv.DictReader((_run_dir(rel, "rs") / "metrics" / "validation.csv").open()))
    assert [v["epoch"] for v in vrows] == ["0", "1"], "epoch 0 was validated once, not again on resume"
    led = json.loads((_run_dir(rel, "rs") / "budget" / "ledger.json").read_text())
    assert [x["kind"] for x in led["segments"]] == ["smoke", "train", "train"]
    assert [x["status"] for x in led["segments"]] == ["CLOSED", "CLOSED", "CLOSED"]
    assert led["segments"][1]["elapsed_s"] == pytest.approx(seg_before["elapsed_s"]), "earlier spend is preserved"
    assert led["segments"][2]["elapsed_s"] > 0
    man = json.loads((_run_dir(rel, "rs") / "manifest.json").read_text())
    assert len(man["stage_history"]) >= 2


def test_second_signal_forces_exit_11_and_the_last_epoch_checkpoint_is_the_resume_point(rel):
    sent = {"n": 0}

    def hook(event, step, out):
        if event == "after_forward" and step == 3 and sent["n"] == 0:
            sent["n"] += 1
            os.kill(os.getpid(), signal.SIGTERM)
            os.kill(os.getpid(), signal.SIGTERM)
        return out

    _smoke_first(rel, "forced")
    assert _cli(rel, "train", "--run-id", "forced", hooks=hook) == R.EXIT_FORCED == 11
    assert _status(rel, "forced")["status"] == "INTERRUPTED_FORCED"
    ck = CK.load_checkpoint(_run_dir(rel, "forced") / "checkpoints" / "last.pt")
    assert (ck["epoch"], ck["cursor"]) == (1, 0), "the resume point is the end of epoch 0 (older than the forced stop)"
    assert _cli(rel, "train", "--run-id", "forced", "--resume") == 0
    assert _status(rel, "forced")["status"] == "COMPLETED"


def test_resume_refuses_a_config_change_other_than_the_budget_cap(rel, tmp_path):
    sent = {"n": 0}

    def hook(event, step, out):
        if event == "after_forward" and step == 3 and sent["n"] == 0:
            sent["n"] += 1
            os.kill(os.getpid(), signal.SIGTERM)
        return out

    _smoke_first(rel, "chg")
    assert _cli(rel, "train", "--run-id", "chg", hooks=hook) == 10
    changed = (REPO / "configs" / "p3_full.yaml").read_text().replace("  lr: 3.0e-4 ", "  lr: 1.0e-4 ")
    assert changed != FULL.read_text()
    cfg2 = rel["root"] / "config" / "p3_full_lr.yaml"
    cfg2.write_text(changed, encoding="utf-8")
    _approval(rel["tmp"] / "approval" / "gpu_approval.json", cfg2)
    rel["monkeypatch"].setenv("ORV_GPU_APPROVAL_TOKEN", json.loads(
        (rel["tmp"] / "approval" / "gpu_approval.json").read_text())["token"])
    assert _cli(rel, "train", "--run-id", "chg", "--resume", config=cfg2) == 3
    assert _status(rel, "chg")["status"] == "INTERRUPTED", "a refused resume does not change the run status"


# ------------------------------------------------------------------------------------------------ OOM and budget

def test_mocked_cuda_oom_exits_6_with_an_oom_record(rel):
    def hook(event, step, out):
        if event == "after_forward" and step == 3:
            raise torch.cuda.OutOfMemoryError("mock OOM at step 3 (test hook, no CUDA call)")
        return out

    _smoke_first(rel, "oom")
    assert _cli(rel, "train", "--run-id", "oom", hooks=hook) == R.EXIT_OOM == 6
    rec = json.loads((_run_dir(rel, "oom") / "OOM_RECORD.json").read_text())
    assert rec["exit_code"] == 6 and rec["step_in_progress"] == 3 and rec["last_good_checkpoint"]
    assert _status(rel, "oom")["status"] == "FAILED_OOM"


def test_budget_expiry_stops_cleanly_and_a_resume_needs_a_raised_cap_and_a_new_config(rel):
    """Fake clock: +1900 s after step 2 (the cap is 1800 s). The stop is at a step boundary; the checkpoint is saved;
    a resume with the same cap is refused; a resume with a raised cap AND a new config hash is accepted."""
    offset = {"s": 0.0}
    rel["monkeypatch"].setattr(R, "_clock", lambda: time.monotonic() + offset["s"])
    sent = {"n": 0}

    def hook(event, step, out):
        if event == "after_forward" and step == 2 and sent["n"] == 0:
            sent["n"] += 1
            offset["s"] += 1900.0
        return out

    _smoke_first(rel, "bud")
    assert _cli(rel, "train", "--run-id", "bud", hooks=hook) == R.EXIT_BUDGET == 8
    st = _status(rel, "bud")
    assert st["status"] == "BUDGET_EXHAUSTED" and st["budget"]["status"] == "BUDGET_EXHAUSTED"
    stop = json.loads((_run_dir(rel, "bud") / "STOP_RECORD.json").read_text())
    assert stop["reason"] == "gpu_budget_ledger" and stop["exit_code"] == 8
    ck = CK.load_checkpoint(_run_dir(rel, "bud") / "checkpoints" / "last.pt")
    assert ck["step"] == 2, "the checkpoint is the state after the last applied step"

    # same cap, same config: refused, nothing changes
    assert _cli(rel, "train", "--run-id", "bud", "--resume") == 3
    led = json.loads((_run_dir(rel, "bud") / "budget" / "ledger.json").read_text())
    assert led["status"] == "BUDGET_EXHAUSTED" and len(led["cap_history"]) == 1

    # raised cap in a NEW config (budget.max_gpu_hours_cap 0.6) and a renewed approval for it
    cfg06 = rel["root"] / "config" / "p3_full_cap06.yaml"
    cfg06.write_text(FULL.read_text().replace("max_gpu_hours_cap: 0.5", "max_gpu_hours_cap: 0.6"), encoding="utf-8")
    assert _sha(cfg06) != _sha(FULL)
    new_approval = rel["tmp"] / "approval" / "gpu_approval_v2.json"
    token2 = _approval(new_approval, cfg06, hours=1.0)
    rel["monkeypatch"].setenv("ORV_GPU_APPROVAL_FILE", str(new_approval))
    rel["monkeypatch"].setenv("ORV_GPU_APPROVAL_TOKEN", token2)
    assert _cli(rel, "train", "--run-id", "bud", "--resume", config=cfg06) == 0
    st2 = _status(rel, "bud")
    assert st2["status"] == "COMPLETED"
    led2 = json.loads((_run_dir(rel, "bud") / "budget" / "ledger.json").read_text())
    assert led2["status"] == "OK" and len(led2["cap_history"]) == 2 and len(led2["exhausted_history"]) == 1
    assert led2["cap"]["effective_s"] == pytest.approx(2160.0)
    man = json.loads((_run_dir(rel, "bud") / "manifest.json").read_text())
    assert man["config"]["sha256"] == _sha(cfg06)
    assert any("budget.max_gpu_hours_cap raised" in m for m in man["forced_resume_mismatches"])


def test_cap_raised_without_a_config_change_is_refused(rel):
    """Raising the cap is a config edit. A renewed approval with the same config does not lift the stop."""
    offset = {"s": 0.0}
    rel["monkeypatch"].setattr(R, "_clock", lambda: time.monotonic() + offset["s"])
    sent = {"n": 0}

    def hook(event, step, out):
        if event == "after_forward" and step == 2 and sent["n"] == 0:
            sent["n"] += 1
            offset["s"] += 1900.0
        return out

    _smoke_first(rel, "nocfg")
    assert _cli(rel, "train", "--run-id", "nocfg", hooks=hook) == 8
    new_approval = rel["tmp"] / "approval" / "gpu_approval_nocfg.json"
    token = _approval(new_approval, rel["cfg"], hours=1.0)
    rel["monkeypatch"].setenv("ORV_GPU_APPROVAL_FILE", str(new_approval))
    rel["monkeypatch"].setenv("ORV_GPU_APPROVAL_TOKEN", token)
    rel["monkeypatch"].setenv("ORV_DEV_BUDGET_CAP_S", "2160")       # a dev override is cpu-mini only ...
    assert _cli(rel, "train", "--run-id", "nocfg", "--resume") == 3   # ... and a raise still needs a config change
    assert _status(rel, "nocfg")["status"] == "BUDGET_EXHAUSTED"


# ------------------------------------------------------------------------------------------------ P3-G2-FIX D3 (e2e)

def test_two_fresh_cpu_mini_runs_share_one_approval_pool_and_a_new_approval_renews_it(rel):
    """D3 end to end: run A spends 1000 s of the 1800 s pool of approval X; a FRESH run B under the same approval is
    refused at the first step boundary where the shared pool exceeds the cap (exit 8). A fresh run C is refused at its
    start (BUDGET_EXHAUSTED, exit 8). A NEW approval file (new sha256) starts a new pool and run D passes.
    Deterministic fake clock: the ledger clock is an offset that only the test advances."""
    offset = {"s": 0.0}
    rel["monkeypatch"].setattr(R, "_clock", lambda: offset["s"])
    rel["monkeypatch"].setenv("ORV_DEV_BUDGET_CAP_S", "1800")          # cpu-mini developer cap (shared pool applies)

    def add_at_step2(seconds):
        sent = {"n": 0}

        def hook(event, step, out):
            if event == "after_forward" and step == 2 and sent["n"] == 0:
                sent["n"] += 1
                offset["s"] += seconds
            return out
        return hook

    _smoke_first(rel, "poolA")
    assert _cli(rel, "train", "--run-id", "poolA", hooks=add_at_step2(1000.0)) == 0
    assert _status(rel, "poolA")["status"] == "COMPLETED"

    _smoke_first(rel, "poolB")                                          # smoke charges 0 s on the fake clock
    assert _cli(rel, "train", "--run-id", "poolB", hooks=add_at_step2(900.0)) == R.EXIT_BUDGET == 8
    assert _status(rel, "poolB")["status"] == "BUDGET_EXHAUSTED"
    stop = json.loads((_run_dir(rel, "poolB") / "STOP_RECORD.json").read_text())
    assert stop["reason"] == "gpu_budget_ledger" and "cumulative for this approval" in stop["detail"]
    ledB = json.loads((_run_dir(rel, "poolB") / "budget" / "ledger.json").read_text())
    assert ledB["segments"][-1]["approval_sha256"] == _sha(rel["tmp"] / "approval" / "gpu_approval.json")

    # run C: a fresh run under the same approval is refused at the start, with the budget status
    assert _cli(rel, "smoke", "--run-id", "poolC") == R.EXIT_BUDGET == 8
    assert _status(rel, "poolC")["status"] == "BUDGET_EXHAUSTED"
    assert not (_run_dir(rel, "poolC") / "smoke" / "SMOKE_RESULT.json").exists(), "nothing was started"

    # renewal: a NEW approval file (new token, new sha256) starts a new pool
    new_approval = rel["tmp"] / "approval" / "gpu_approval_renewed.json"
    token2 = _approval(new_approval, rel["cfg"], hours=0.5)
    rel["monkeypatch"].setenv("ORV_GPU_APPROVAL_FILE", str(new_approval))
    rel["monkeypatch"].setenv("ORV_GPU_APPROVAL_TOKEN", token2)
    _smoke_first(rel, "poolD")
    assert _cli(rel, "train", "--run-id", "poolD") == 0
    assert _status(rel, "poolD")["status"] == "COMPLETED"


def test_cpu_mini_smoke_writes_the_effective_config_and_leaves_config_yaml_verbatim(rel):
    """D7: config.yaml is the verbatim full config (the file the approval hashes); config_effective.yaml carries the
    label CPU_MINI_DEV_ONLY and the mini caps actually applied; the report points to the effective config."""
    import yaml as _yaml

    assert _cli(rel, "train", "--run-id", "effcfg") == 0
    run = _run_dir(rel, "effcfg")
    eff_file = run / "config_effective.yaml"
    assert eff_file.is_file()
    eff = _yaml.safe_load(eff_file.read_text(encoding="utf-8"))
    assert eff["label"] == "CPU_MINI_DEV_ONLY"
    assert eff["mini_caps_applied"]["epochs"] == 2 and eff["mini_caps_applied"]["max_train_scenes"] == 2
    assert eff["config"]["schedule"]["epochs"] == 2 and eff["config"]["mode"] == "cpu_mini"
    assert eff["source_config_sha256"] == _sha(rel["cfg"])
    # the on-disk copies are not rewritten: no label line, no header comment, the verbatim bytes only
    assert (run / "config.yaml").read_bytes() == FULL.read_bytes() and not os.access(run / "config.yaml", os.W_OK)
    assert "CPU_MINI_DEV_ONLY" not in FULL.read_text(encoding="utf-8")


# ------------------------------------------------------------------------------------------------ P3-G2-FIX D5 (identity)

def test_gpu_identity_compares_the_preflight_name_with_torch_device_zero():
    """D5: torch's device 0 must be the GPU the hardware preflight measured (names compared after normalisation)."""
    ok, why = R.gpu_identity_matches("NVIDIA GeForce RTX 4090", "NVIDIA  GeForce RTX 4090 ")
    assert ok and "equals" in why
    ok2, why2 = R.gpu_identity_matches("NVIDIA GeForce RTX 3090", "NVIDIA GeForce RTX 4090")
    assert not ok2 and "GPU identity mismatch" in why2 and "exit 21" in why2
    assert R.gpu_identity_matches("NVIDIA GeForce RTX 4090", None)[0] is False      # no preflight name: never a pass
    assert R.gpu_identity_matches(None, "NVIDIA GeForce RTX 4090")[0] is False


def test_identity_mismatch_maps_to_exit_21_and_budget_pool_refusal_to_exit_8():
    code, status, _ = R._map_exception(R.GpuIdentityMismatch("torch is 3090, preflight 4090"))
    assert (code, status) == (21, "REFUSED_GPU_IDENTITY") and R.EXIT_CODES[21].startswith("GPU identity")
    from openrealityview.training.p3_budget_ledger import BudgetSpent, LedgerRefused

    code2, status2, _ = R._map_exception(BudgetSpent("budget exhausted for this approval"))
    assert (code2, status2) == (8, "BUDGET_EXHAUSTED")
    code3, status3, _ = R._map_exception(LedgerRefused("resume refused"))
    assert (code3, status3) == (3, "REFUSED_BUDGET"), "a resume refusal stays exit 3 (documented)"


def test_cuda_refuses_a_cuda_device_order_other_than_pci_bus_id(rel, monkeypatch):
    """D5: the release needs nvidia-smi order (PCI_BUS_ID); any other CUDA_DEVICE_ORDER is a usage error, before any
    CUDA call. The GPU is hidden here, so the refusal can only come from the order check."""
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    rc = R.main(["--config", str(rel["cfg"]), "--root", str(rel["root"]), "--mode", "full", "--device", "cuda",
                 "--approve-gpu", "smoke", "--run-id", "ord"])
    assert rc == 2
    assert not (rel["root"] / "outputs" / "ord").exists()


def test_preflight_option_is_refused_for_cpu_mini(rel, tmp_path):
    pf = tmp_path / "pf.json"
    pf.write_text(json.dumps({"gpu": {"name": "NVIDIA GeForce RTX 4090"}}), encoding="utf-8")
    rc = R.main(["--config", str(rel["cfg"]), "--root", str(rel["root"]), "--mode", "cpu-mini", "--approve-gpu",
                 "--preflight", str(pf), "smoke", "--run-id", "pfmini2"])
    assert rc == 2
