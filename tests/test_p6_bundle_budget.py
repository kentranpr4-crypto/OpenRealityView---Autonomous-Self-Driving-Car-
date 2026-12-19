"""P6 bundle budget pool, stage plan and stage runner tests. Fake runner only: no subprocess, no GPU, no nvidia-smi."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from openrealityview.closed_loop import stages as st  # noqa: E402
from openrealityview.closed_loop.budget import (  # noqa: E402
    KILL_GRACE_S,
    BudgetRefused,
    Pool,
    PoolError,
    effective_cap_h,
)
from openrealityview.closed_loop.gpu_gate import (  # noqa: E402
    KNOWN_SCOPES,
    approval_file_for_scope,
    build_scope_record,
    write_new_json_0600,
)

SHIPPED_PLAN = REPO / "release" / "p6" / "run_plan.yaml"


def _load_builder():
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_p6_bundle", REPO / "scripts" / "build_p6_bundle.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------- pool
def _pool(tmp_path, cap_h=1.0, approval_id="a" * 64, plan_sha="p" * 64):
    return Pool.open(tmp_path / "pool.json", approval_id=approval_id, cap_h=cap_h, plan_sha256=plan_sha)


def test_effective_cap_is_min_of_plan_and_approval_and_never_raised():
    assert effective_cap_h(20.0, 5.0) == 5.0
    assert effective_cap_h(20.0, 50.0) == 20.0
    with pytest.raises(PoolError):
        effective_cap_h(20.0, None)  # no approval -> nothing runs
    with pytest.raises(PoolError):
        effective_cap_h(0.0, 5.0)
    with pytest.raises(PoolError):
        effective_cap_h(20.0, 0.0)


def test_reserve_refuses_a_stage_that_does_not_fit(tmp_path):
    pool = _pool(tmp_path, cap_h=0.1)  # 360 s pool
    pool.reserve("first", 200 * 1.0, run_dir="r")  # 200 + 60 grace = 260 s
    with pytest.raises(BudgetRefused, match="NOT started"):
        pool.reserve("second", 120.0, run_dir="r")  # 180 s more would exceed 360 s
    assert len(pool.data["entries"]) == 1  # refused reservations are never recorded


def test_settle_charges_measured_time_and_frees_the_rest(tmp_path):
    pool = _pool(tmp_path, cap_h=1.0)
    idx = pool.reserve("train", 600.0, run_dir="r")
    assert pool.spent_s() == pytest.approx(600.0 + KILL_GRACE_S)
    pool.settle(idx, 123.4)
    assert pool.spent_s() == pytest.approx(123.4)
    assert pool.remaining_s() == pytest.approx(3600.0 - 123.4)
    reloaded = Pool.open(tmp_path / "pool.json", approval_id="a" * 64, cap_h=1.0, plan_sha256="p" * 64)
    assert reloaded.spent_s() == pytest.approx(123.4)


def test_dead_runner_reservation_stays_charged(tmp_path):
    pool = _pool(tmp_path, cap_h=1.0)
    pool.reserve("eval", 300.0, run_dir="r")  # runner dies here: never settled
    reloaded = Pool.open(tmp_path / "pool.json", approval_id="a" * 64, cap_h=1.0, plan_sha256="p" * 64)
    crashed = reloaded.mark_crashed_reservations()
    assert crashed == [0]
    assert reloaded.data["entries"][0]["status"] == "CRASHED"
    assert reloaded.spent_s() == pytest.approx(300.0 + KILL_GRACE_S)  # conservative: full reservation kept


def test_pool_refuses_another_approval_another_cap_or_a_changed_plan(tmp_path):
    _pool(tmp_path, cap_h=1.0)
    with pytest.raises(PoolError, match="another approval"):
        Pool.open(tmp_path / "pool.json", approval_id="b" * 64, cap_h=1.0, plan_sha256="p" * 64)
    with pytest.raises(PoolError, match="cap"):
        Pool.open(tmp_path / "pool.json", approval_id="a" * 64, cap_h=2.0, plan_sha256="p" * 64)
    with pytest.raises(PoolError, match="plan changed"):
        Pool.open(tmp_path / "pool.json", approval_id="a" * 64, cap_h=1.0, plan_sha256="q" * 64)


def test_pool_lock_is_exclusive(tmp_path):
    pool = _pool(tmp_path)
    pool.acquire_lock()
    other = Pool.open(tmp_path / "pool.json", approval_id="a" * 64, cap_h=1.0, plan_sha256="p" * 64)
    with pytest.raises(PoolError, match="lock exists"):
        other.acquire_lock()
    pool.release_lock()
    other.acquire_lock()
    other.release_lock()


# ----------------------------------------------------------------------------- shipped plan
def test_shipped_plan_loads_and_its_budget_fits_the_default_cap():
    plan = st.load_plan(SHIPPED_PLAN)
    total_min = sum(r["reserved_min"] for r in st.plan_rows(plan))
    assert total_min / 60.0 <= plan.cap_gpu_h <= 20.0 + 1e-9
    assert plan.cap_gpu_h == 20.0
    assert plan.allow_software_render is False
    scopes = set(plan.scopes())
    # collect and eval are disabled: data is uploaded and closed-loop eval runs locally on the Intel iGPU (D1 = B)
    assert scopes == {"p6_setup", "p6_cache", "p6_train"}
    text = st.format_plan(plan, cap_h=20.0, approvals={})
    assert "budget sum" in text and "fits the effective cap: YES" in text
    assert "NOTE: caps bill rent time" in text


def test_shipped_plan_gpu_stages_carry_the_gate_flag_and_a_scope():
    plan = st.load_plan(SHIPPED_PLAN)
    for s in plan.enabled():
        if "--device" in s.argv and "cuda" in s.argv and any(t.endswith(".py") for t in s.argv):
            assert "--i-have-gpu-approval" in s.argv, s.id
        assert s.scope in KNOWN_SCOPES


_GOOD_BENCH = {"schema": "p6-render-bench/1", "ok": True, "status": "MEASURED", "render_backend": "hardware",
               "hardware": True, "gl_renderer": "NVIDIA GeForce RTX 4090/PCIe/SSE2", "n_steps": 200,
               "steps_per_s": 50.0, "reset_s_median": 1.0}


def _write_plan(path: Path, stages_yaml: str, cap: float = 1.0, extra: str = "") -> Path:
    path.write_text(
        "schema: p6-run-plan/0.1\n"
        f"cap_gpu_h: {cap}\n"
        f"{extra}"
        "stages:\n" + stages_yaml, encoding="utf-8")
    return path


_B = '    estimate_basis: "ESTIMATE: test"\n'  # every cap is labelled (load_plan refuses an unlabelled one)


@pytest.mark.parametrize("bad, msg", [
    ("  - id: a\n    scope: p6_setup\n    config: c.yaml\n    cap_min: 1\n" + _B + "    argv: [x]\n"
     "  - id: a\n    scope: p6_setup\n    config: c.yaml\n    cap_min: 1\n" + _B + "    argv: [x]\n", "duplicate stage id"),
    ("  - id: a\n    scope: nope\n    config: c.yaml\n    cap_min: 1\n" + _B + "    argv: [x]\n", "scope must be one of"),
    ("  - id: a\n    scope: p6_setup\n    config: c.yaml\n    cap_min: 1\n" + _B + "    argv: [x, '{secret}']\n",
     "unknown placeholder"),
    ("  - id: a\n    scope: p6_setup\n    config: c.yaml\n    cap_min: 0\n" + _B + "    argv: [x]\n",
     "cap_min must be > 0"),
    ("  - id: a\n    scope: p6_train\n    config: c.yaml\n    cap_min: 1\n" + _B + "    argv: [x, --device, cuda, s.py]\n",
     "must pass --i-have-gpu-approval"),
    ("  - id: a\n    scope: p6_setup\n    config: ../c.yaml\n    cap_min: 1\n" + _B + "    argv: [x]\n",
     "bundle-relative"),
    ("  - id: a\n    scope: p6_setup\n    config: c.yaml\n    cap_min: 1\n    argv: [x]\n",
     "estimate_basis must start with"),
], ids=["dup-id", "scope", "placeholder", "cap", "gate-flag", "config-path", "unlabelled-cap"])
def test_plan_validation_names_the_bad_field(tmp_path, bad, msg):
    p = _write_plan(tmp_path / "plan.yaml", bad)
    with pytest.raises(st.PlanError, match=msg):
        st.load_plan(p)


# ----------------------------------------------------------------------------- runner with a fake root
def _fake_root(tmp_path, *, cap=1.0, stages_extra="", plan_stage_cap=1.0, egl_stage=False):
    """A plan with setup_stage (p6_setup) and eval_stage (p6_eval). With ``egl_stage``: a render_bench stage that
    measures the rate, and eval_stage becomes a rendered, rate-gated stage (hardware request, rate_gate)."""
    root = tmp_path / "bundle"
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "p6_eval.yaml").write_text("eval: 1\n", encoding="utf-8")
    (root / "configs" / "p6_worldmodel.yaml").write_text("wm: 1\n", encoding="utf-8")
    (root / "run_plan.yaml").write_text("status: test\n", encoding="utf-8")
    bench = (
        f"  - id: render_bench\n    scope: p6_eval\n    config: configs/p6_eval.yaml\n    cap_min: {plan_stage_cap}\n"
        + _B + "    requires_egl_hardware: true\n    measures_render_rate: true\n"
        "    argv: [\"{python}\", render_bench.py, --out, \"{run_dir}/render_bench.json\", --render-backend, hardware]\n"
    ) if egl_stage else ""
    rendered = (
        "    requires_egl_hardware: true\n"
        "    rate_gate: {episodes: 2, max_steps: 10, policy_ms_per_step_est: 0}\n"
        "    argv: [\"{python}\", scripts/p6_closed_loop_eval.py, --device, cuda, --i-have-gpu-approval,"
        " --render-backend, hardware, --episodes, \"2\", --max-steps, \"10\", --out, \"{run_dir}/eval\"]\n"
    ) if egl_stage else (
        "    argv: [\"{python}\", scripts/p6_closed_loop_eval.py, --device, cuda, --i-have-gpu-approval,"
        " --out, \"{run_dir}/eval\"]\n"
    )
    stages = (
        f"  - id: setup_stage\n    scope: p6_setup\n    config: run_plan.yaml\n    cap_min: {plan_stage_cap}\n"
        + _B + "    argv: [bash, setup.sh, --device, cuda]\n"
        + bench
        + f"  - id: eval_stage\n    scope: p6_eval\n    config: configs/p6_eval.yaml\n    cap_min: {plan_stage_cap}\n"
        + _B + rendered
        + stages_extra
    )
    plan = _write_plan(root / "run_plan.yaml", stages, cap=cap)
    return root, plan


def _approve(root: Path, plan_path: Path, cap_h: float, scopes=("p6_setup", "p6_eval")):
    plan = st.load_plan(plan_path)
    approval_dir = root / "approval"
    token = "tok-" + "x" * 32
    for scope in scopes:
        cfg = root / next(s.config for s in plan.enabled() if s.scope == scope)
        rec = build_scope_record(scope=scope, config_path=cfg, token=token, cap_hours=cap_h,
                                 run_plan_sha256=plan.sha256, approved_by="test")
        write_new_json_0600(approval_file_for_scope(approval_dir, scope), rec)
    return approval_dir


class FakeRunner:
    def __init__(self, rc_by_stage=None):
        self.calls = []
        self.rc_by_stage = rc_by_stage or {}

    def __call__(self, cmd, cwd=None, env=None, stdout=None, stderr=None, check=False):
        self.calls.append({"cmd": list(cmd), "env_token_set": bool(env and env.get("ORV_GPU_APPROVAL_TOKEN")),
                           "env_file": (env or {}).get("ORV_GPU_APPROVAL_FILE")})
        rc = 0
        for key, val in self.rc_by_stage.items():
            if key in " ".join(cmd):
                rc = val
        return SimpleNamespace(returncode=rc)


def test_refuses_to_start_anything_without_approvals(tmp_path):
    root, plan_path = _fake_root(tmp_path)
    runner = FakeRunner()
    rc = st.run_plan(st.load_plan(plan_path), root=root, run_dir=tmp_path / "run", approval_dir=root / "approval",
                     runner=runner, pool_dir=tmp_path / "pool", log=lambda m: None)
    assert rc == st.EXIT_REFUSED == 3
    assert runner.calls == []
    assert not (tmp_path / "pool").exists() or not any((tmp_path / "pool").iterdir())


def test_approved_run_wraps_each_stage_in_timeout_settles_and_resumes(tmp_path):
    root, plan_path = _fake_root(tmp_path, cap=1.0, plan_stage_cap=5.0)
    approval_dir = _approve(root, plan_path, cap_h=1.0)
    plan = st.load_plan(plan_path)
    run_dir = tmp_path / "run"
    pool_dir = tmp_path / "pool"
    runner = FakeRunner()
    logs = []
    rc = st.run_plan(plan, root=root, run_dir=run_dir, approval_dir=approval_dir, runner=runner,
                     pool_dir=pool_dir, log=logs.append)
    assert rc == 0, logs
    assert [c["cmd"][0] for c in runner.calls] == ["timeout", "timeout"]
    assert runner.calls[0]["cmd"][1].startswith("--kill-after=")
    assert runner.calls[0]["cmd"][2] == "300s"
    assert runner.calls[1]["env_token_set"] is True  # the child gets the token, never printed
    assert all("tok-" not in line for line in logs)
    done = json.loads((run_dir / "stages_done.json").read_text(encoding="utf-8"))
    assert set(done["stages"]) == {"setup_stage", "eval_stage"}
    pool_files = list(pool_dir.glob("pool_*.json"))
    assert len(pool_files) == 1
    pool = json.loads(pool_files[0].read_text(encoding="utf-8"))
    assert [e["status"] for e in pool["entries"]] == ["DONE", "DONE"]
    assert not list(pool_dir.glob("*.lock"))  # the lock is released

    runner2 = FakeRunner()
    rc2 = st.run_plan(plan, root=root, run_dir=run_dir, approval_dir=approval_dir, runner=runner2,
                      pool_dir=pool_dir, log=lambda m: None)
    assert rc2 == 0 and runner2.calls == []  # finished stages are skipped, nothing is re-billed


def test_stage_failure_stops_the_run_and_keeps_the_failed_stage_unfinished(tmp_path):
    root, plan_path = _fake_root(tmp_path, cap=1.0, plan_stage_cap=5.0)
    approval_dir = _approve(root, plan_path, cap_h=1.0)
    runner = FakeRunner(rc_by_stage={"setup.sh": 124})
    rc = st.run_plan(st.load_plan(plan_path), root=root, run_dir=tmp_path / "run", approval_dir=approval_dir,
                     runner=runner, pool_dir=tmp_path / "pool", log=lambda m: None)
    assert rc == 124
    assert len(runner.calls) == 1  # the eval stage never started


def test_plan_that_cannot_fit_the_pool_is_refused_before_any_stage(tmp_path):
    root, plan_path = _fake_root(tmp_path, cap=0.1, plan_stage_cap=5.0)  # 6 min reserved per stage, 12 > 6 min
    approval_dir = _approve(root, plan_path, cap_h=0.1)
    runner = FakeRunner()
    rc = st.run_plan(st.load_plan(plan_path), root=root, run_dir=tmp_path / "run", approval_dir=approval_dir,
                     runner=runner, pool_dir=tmp_path / "pool", log=lambda m: None)
    assert rc == st.EXIT_BUDGET == 8
    assert runner.calls == []


def test_egl_hardware_requirement_refuses_a_rendered_stage(tmp_path):
    root, plan_path = _fake_root(tmp_path, cap=1.0, plan_stage_cap=1.0, egl_stage=True)
    approval_dir = _approve(root, plan_path, cap_h=1.0)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "egl_selftest.json").write_text(json.dumps({"hardware": False, "renderer": "llvmpipe"}),
                                               encoding="utf-8")
    runner = FakeRunner()
    rc = st.run_plan(st.load_plan(plan_path), root=root, run_dir=run_dir, approval_dir=approval_dir, runner=runner,
                     pool_dir=tmp_path / "pool", log=lambda m: None)
    assert rc == st.EXIT_EGL == 23
    assert len(runner.calls) == 1  # setup_stage ran; render_bench (and so eval_stage) was refused before it started

    (run_dir / "egl_selftest.json").write_text(json.dumps({"hardware": True, "renderer": "NVIDIA"}), encoding="utf-8")
    # the bench is faked here (the FakeRunner writes nothing): a hardware measurement that fits the eval cap
    (run_dir / "render_bench.json").write_text(json.dumps(_GOOD_BENCH), encoding="utf-8")
    runner2 = FakeRunner()
    rc2 = st.run_plan(st.load_plan(plan_path), root=root, run_dir=run_dir, approval_dir=approval_dir,
                      runner=runner2, pool_dir=tmp_path / "pool", log=lambda m: None)
    assert rc2 == 0


def test_changed_config_after_approval_is_refused_by_the_gate(tmp_path):
    root, plan_path = _fake_root(tmp_path, cap=1.0, plan_stage_cap=1.0)
    approval_dir = _approve(root, plan_path, cap_h=1.0)
    (root / "configs" / "p6_eval.yaml").write_text("eval: 2  # edited after approval\n", encoding="utf-8")
    runner = FakeRunner()
    rc = st.run_plan(st.load_plan(plan_path), root=root, run_dir=tmp_path / "run", approval_dir=approval_dir,
                     runner=runner, pool_dir=tmp_path / "pool", log=lambda m: None)
    assert rc == 3 and runner.calls == []


def test_refused_budget_on_a_single_stage_does_not_start_it(tmp_path):
    root, plan_path = _fake_root(tmp_path, cap=1.0, plan_stage_cap=5.0)
    approval_dir = _approve(root, plan_path, cap_h=1.0)
    pool_dir = tmp_path / "pool"
    plan = st.load_plan(plan_path)
    # pre-fill the pool so that the first stage alone cannot fit any more
    pool = Pool.open(pool_dir / f"pool_{st.approval_id_for(approval_dir, plan.scopes())[:12]}.json",
                     approval_id=st.approval_id_for(approval_dir, plan.scopes()), cap_h=1.0, plan_sha256=plan.sha256)
    pool.reserve("prior", 3500.0, run_dir="old")
    runner = FakeRunner()
    rc = st.run_plan(plan, root=root, run_dir=tmp_path / "run", approval_dir=approval_dir, runner=runner,
                     pool_dir=pool_dir, log=lambda m: None)
    assert rc == 8 and runner.calls == []


# ----------------------------------------------------------------------------- dry run never touches GPU tools
def test_plan_subcommand_never_calls_subprocess_or_nvidia_smi(monkeypatch, capsys):
    import subprocess

    def boom(*a, **k):
        raise AssertionError("dry-run must not start a process (nvidia-smi would be one)")

    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(subprocess, "Popen", boom)
    monkeypatch.setattr(shutil, "which", lambda name: (_ for _ in ()).throw(AssertionError(f"which {name}")))
    rc = st.main(["plan", "--plan", str(SHIPPED_PLAN), "--root", str(REPO), "--approval-dir",
                  str(REPO / "runs" / "p6" / "no_such_approval_dir")])
    out = capsys.readouterr().out
    assert rc == 0
    assert "budget sum" in out and "approval state: not approved yet" in out
    assert not (REPO / "runs" / "p6" / "no_such_approval_dir").exists()


def test_bundle_dry_run_script_never_runs_nvidia_smi(tmp_path):
    """Build a small bundle in tmp, extract it, run run_p6.sh --dry-run with a fake nvidia-smi first on PATH."""
    import subprocess

    mod = _load_builder()
    out = tmp_path / "out"
    mod.build(REPO, out)
    archive = out / mod.ARCHIVE_NAME
    dest = tmp_path / "x"
    dest.mkdir()
    subprocess.run(["tar", "-xzf", str(archive), "-C", str(dest)], check=True)
    bundle = dest / mod.RELEASE_NAME
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    marker = tmp_path / "nvidia_called"
    smi = fake_bin / "nvidia-smi"
    smi.write_text(f"#!/bin/sh\necho called > {marker}\nexit 1\n", encoding="utf-8")
    smi.chmod(0o755)
    env = dict(os.environ, PATH=f"{fake_bin}:{os.environ.get('PATH', '')}", ORV_BASE_PYTHON=sys.executable,
               CUDA_VISIBLE_DEVICES="")
    proc = subprocess.run(["bash", "run_p6.sh", "--dry-run"], cwd=str(bundle), env=env, capture_output=True,
                          text=True, timeout=300, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "budget sum" in proc.stdout
    assert not marker.exists(), "dry-run must never touch nvidia-smi"
    assert not (bundle / "runs").exists()
