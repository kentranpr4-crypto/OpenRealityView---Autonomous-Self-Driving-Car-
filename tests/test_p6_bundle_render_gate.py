"""P6 bundle: the measured-rate budget gate, the hardware EGL verdict and the new plan rules. No GPU, no subprocess to a
simulator, no GL: fake runner, fake bench files, and pure functions."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from openrealityview.closed_loop import render as rb  # noqa: E402
from openrealityview.closed_loop import stages as st  # noqa: E402
from openrealityview.closed_loop.gpu_gate import approval_file_for_scope, build_scope_record, write_new_json_0600  # noqa: E402

SHIPPED_PLAN = REPO / "release" / "p6" / "run_plan.yaml"
GATE_EXAMPLE = {"episodes": 100, "max_steps": 200, "policy_ms_per_step_est": 30}
GOOD_BENCH = {"schema": "p6-render-bench/1", "ok": True, "status": "MEASURED", "render_backend": "hardware",
              "hardware": True, "gl_renderer": "NVIDIA GeForce RTX 4090/PCIe/SSE2", "n_steps": 200,
              "steps_per_s": 20.0, "reset_s_median": 5.0}


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


egl = _load(REPO / "release" / "p6" / "egl_selftest.py", "egl_selftest_gate_under_test")


# ----------------------------------------------------------------------------- the shipped plan
def test_shipped_plan_measures_the_rate_before_any_rated_stage_and_labels_every_cap():
    plan = st.load_plan(SHIPPED_PLAN)
    bench = [s for s in plan.stages if s.measures_render_rate]
    assert [s.id for s in bench] == ["render_bench"]
    assert bench[0].requires_egl_hardware and bench[0].cap_min <= 5.0
    # D1 = B (2026-12-19): rendering and closed-loop eval run locally on the Intel iGPU, so the remote plan renders
    # nothing. The bench and every rated stage stay in the plan, disabled; re-enabled, the bench still comes first.
    assert not bench[0].enabled
    order = [s.id for s in plan.stages]
    rated = [s for s in plan.stages if s.rate_gate is not None]
    assert {s.id for s in rated} >= {"eval_bc_test", "eval_wm_test"}
    assert not any(s.enabled for s in rated)
    assert all(order.index("render_bench") < order.index(s.id) for s in rated)
    assert not any(s.enabled and s.requires_egl_hardware for s in plan.stages)
    for s in plan.stages:
        assert s.estimate_basis.startswith(("ESTIMATE:", "UNMEASURED:", "MEASURED:")), s.id
        if s.requires_egl_hardware:
            argv = list(s.argv)
            assert any(argv[i] == "--render-backend" and argv[i + 1] == "hardware" for i in range(len(argv) - 1)), s.id


def test_shipped_plan_collection_stages_are_disabled_and_rate_gated():
    plan = st.load_plan(SHIPPED_PLAN)
    collect = [s for s in plan.stages if s.scope == "p6_collect"]
    assert collect and all(not s.enabled for s in collect)
    assert all(s.rate_gate is not None for s in collect)


def test_shipped_plan_egl_selftest_requests_hardware_and_the_total_fits_20_gpu_h():
    plan = st.load_plan(SHIPPED_PLAN)
    egl_stage = next(s for s in plan.stages if s.id == "egl_selftest")
    assert "--render-backend" in egl_stage.argv and "hardware" in egl_stage.argv
    total_min = sum(r["reserved_min"] for r in st.plan_rows(plan))
    assert total_min / 60.0 <= 20.0


def test_shipped_plan_rate_gates_match_their_argv_and_the_cap_is_reachable_at_a_plausible_rate():
    plan = st.load_plan(SHIPPED_PLAN)
    for s in plan.enabled():
        if s.rate_gate is None:
            continue
        # at 5 steps/s and a 20 s reset the planned work must fit (a plausible but UNMEASURED rate: the point is that the
        # gate is not silently impossible)
        need = rb.rate_gate_minutes(s.rate_gate, 5.0, 20.0)
        assert need <= s.cap_min, (s.id, need, s.cap_min)


# ----------------------------------------------------------------------------- the arithmetic
def test_rate_gate_minutes_is_episodes_times_reset_plus_steps_times_step_time():
    gate = {"episodes": 100, "max_steps": 200, "policy_ms_per_step_est": 30.0}
    assert rb.rate_gate_minutes(gate, 20.0, 5.0) == pytest.approx(100 * (5 + 200 * (0.05 + 0.03)) / 60)  # 35 min
    assert rb.rate_gate_minutes(gate, 2.0, 20.0) == pytest.approx(100 * (20 + 200 * (0.5 + 0.03)) / 60)  # 210 min


@pytest.mark.parametrize("bad, msg", [
    ({"episodes": 0, "max_steps": 200, "policy_ms_per_step_est": 1}, "episodes"),
    ({"episodes": True, "max_steps": 200, "policy_ms_per_step_est": 1}, "episodes"),
    ({"episodes": 1, "max_steps": 0, "policy_ms_per_step_est": 1}, "max_steps"),
    ({"episodes": 1, "max_steps": 1, "policy_ms_per_step_est": -1}, "policy_ms_per_step_est"),
    ({"episodes": 1, "max_steps": 1, "policy_ms_per_step_est": 1, "cap_min": 9}, "unknown keys"),
    ("100 episodes", "mapping"),
])
def test_rate_gate_mapping_is_validated(bad, msg):
    with pytest.raises(ValueError, match=msg):
        rb.validate_rate_gate(bad, "stage_x")


def _write_bench(path: Path, **over) -> Path:
    path.write_text(json.dumps(dict(GOOD_BENCH, **over)), encoding="utf-8")
    return path


def test_check_rate_gate_passes_fast_and_refuses_slow(tmp_path):
    fast = _write_bench(tmp_path / "fast.json")
    assert rb.check_rate_gate("eval_bc_test", GATE_EXAMPLE, 120, fast).ok is True
    slow = _write_bench(tmp_path / "slow.json", steps_per_s=2.0, reset_s_median=20.0)
    res = rb.check_rate_gate("eval_bc_test", GATE_EXAMPLE, 120, slow)
    assert res.ok is False and res.need_min == pytest.approx(210.0, rel=1e-3)
    assert "need 210.0 min" in res.reason and "cap of 120.0 min" in res.reason


def test_check_rate_gate_is_fail_closed(tmp_path):
    assert rb.check_rate_gate("s", GATE_EXAMPLE, 120, tmp_path / "absent.json").ok is False
    (tmp_path / "junk.json").write_text("not json", encoding="utf-8")
    assert rb.check_rate_gate("s", GATE_EXAMPLE, 120, tmp_path / "junk.json").ok is False
    assert rb.check_rate_gate("s", GATE_EXAMPLE, 120, _write_bench(tmp_path / "sw.json", hardware=False,
                                                                   render_backend="software",
                                                                   gl_renderer="llvmpipe")).ok is False
    assert rb.check_rate_gate("s", GATE_EXAMPLE, 120, _write_bench(tmp_path / "few.json", n_steps=5)).ok is False
    assert rb.check_rate_gate("s", GATE_EXAMPLE, 120, _write_bench(tmp_path / "bad.json", ok=False)).ok is False
    assert rb.check_rate_gate("s", GATE_EXAMPLE, 120, _write_bench(tmp_path / "inf.json",
                                                                   steps_per_s=float("inf"))).ok is False


def test_check_rate_gate_boundary_is_inclusive(tmp_path):
    need = rb.rate_gate_minutes(GATE_EXAMPLE, 20.0, 5.0)
    bench = _write_bench(tmp_path / "b.json")
    assert rb.check_rate_gate("s", GATE_EXAMPLE, need, bench).ok is True
    assert rb.check_rate_gate("s", GATE_EXAMPLE, need - 0.01, bench).ok is False


# ----------------------------------------------------------------------------- the EGL verdict (pure)
def test_egl_software_renderer_under_a_hardware_request_exits_23():
    res = egl.classify({"ok": True, "renderer": "llvmpipe (LLVM 15.0.7, 256 bits)"},
                       {"ok": True, "sim_forces_software": False, "render_backend_supported": True},
                       requested="hardware")
    assert res["exit_code"] == 23 and res["hardware"] is False and res["status"] == "SOFTWARE_RENDERER"


def test_egl_hardware_context_but_simulator_without_the_option_exits_23():
    res = egl.classify({"ok": True, "renderer": "NVIDIA GeForce RTX 4090/PCIe/SSE2"},
                       {"ok": True, "sim_forces_software": False, "render_backend_supported": False})
    assert res["exit_code"] == 23 and res["status"] == "SIM_NO_HARDWARE_OPTION" and res["hardware"] is False


def test_egl_full_hardware_path_exits_0_only_with_the_option():
    res = egl.classify({"ok": True, "renderer": "NVIDIA GeForce RTX 4090/PCIe/SSE2"},
                       {"ok": True, "sim_forces_software": False, "render_backend_supported": True})
    assert res["exit_code"] == 0 and res["hardware"] is True


def test_egl_explicit_software_request_is_recorded_not_failed():
    res = egl.classify({"ok": True, "renderer": "llvmpipe"}, {"ok": True, "sim_forces_software": True},
                       requested="software")
    assert res["exit_code"] == 0 and res["hardware"] is False and res["status"] == "SOFTWARE_REQUESTED"
    with pytest.raises(ValueError):
        egl.classify({"ok": True, "renderer": "x"}, {"ok": True}, requested="llvmpipe")


def test_egl_and_render_use_the_same_software_renderer_pattern():
    assert egl.SOFTWARE_RE.pattern == rb.SOFTWARE_RENDERER_RE.pattern


# ----------------------------------------------------------------------------- the plan rules
def _plan(tmp_path, stages: str, name="plan.yaml") -> Path:
    p = tmp_path / name
    p.write_text("schema: p6-run-plan/0.1\ncap_gpu_h: 20.0\nstages:\n" + stages, encoding="utf-8")
    return p


_BENCH = (
    "  - id: render_bench\n    scope: p6_eval\n    config: configs/p6_eval.yaml\n    cap_min: 5\n"
    "    estimate_basis: \"ESTIMATE: t\"\n    requires_egl_hardware: true\n    measures_render_rate: true\n"
    "    argv: [\"{python}\", render_bench.py, --out, \"{run_dir}/render_bench.json\", --render-backend, hardware]\n"
)
_RATED = (
    "  - id: eval_rated\n    scope: p6_eval\n    config: configs/p6_eval.yaml\n    cap_min: 10\n"
    "    estimate_basis: \"UNMEASURED: t\"\n    requires_egl_hardware: true\n"
    "    rate_gate: {episodes: 100, max_steps: 200, policy_ms_per_step_est: 30}\n"
    "    argv: [\"{python}\", e.py, --device, cuda, --i-have-gpu-approval, --render-backend, hardware,"
    " --episodes, \"100\", --max-steps, \"200\"]\n"
)


def test_a_rendered_eval_stage_without_a_rate_gate_is_refused(tmp_path):
    bad = _BENCH + _RATED.replace("    rate_gate: {episodes: 100, max_steps: 200, policy_ms_per_step_est: 30}\n", "")
    with pytest.raises(st.PlanError, match="needs a rate_gate"):
        st.load_plan(_plan(tmp_path, bad))


def test_a_rendered_stage_without_the_hardware_flag_is_refused(tmp_path):
    bad = _BENCH + _RATED.replace("--render-backend, hardware,", "")
    with pytest.raises(st.PlanError, match="--render-backend hardware"):
        st.load_plan(_plan(tmp_path, bad))


def test_a_rate_gate_needs_a_measuring_stage_before_it(tmp_path):
    with pytest.raises(st.PlanError, match="measures_render_rate"):
        st.load_plan(_plan(tmp_path, _RATED))
    later = _RATED + _BENCH.replace("render_bench", "render_bench2")
    with pytest.raises(st.PlanError, match="measures_render_rate"):
        st.load_plan(_plan(tmp_path, later, "p2.yaml"))


def test_a_rate_gate_must_match_the_argv_episodes_and_steps(tmp_path):
    bad = _BENCH + _RATED.replace("--episodes, \"100\"", "--episodes, \"50\"")
    with pytest.raises(st.PlanError, match="does not match argv --episodes"):
        st.load_plan(_plan(tmp_path, bad))


def test_a_rate_gate_is_only_valid_on_a_hardware_stage(tmp_path):
    bad = _BENCH + _RATED.replace("    requires_egl_hardware: true\n", "")
    with pytest.raises(st.PlanError, match="only valid on a requires_egl_hardware"):
        st.load_plan(_plan(tmp_path, bad))


def test_the_measuring_stage_must_write_the_bench_file_it_is_read_from(tmp_path):
    bad = _BENCH.replace("{run_dir}/render_bench.json", "{run_dir}/elsewhere.json")
    with pytest.raises(st.PlanError, match="must write --out"):
        st.load_plan(_plan(tmp_path, bad))


def test_at_most_one_stage_measures_the_rate(tmp_path):
    with pytest.raises(st.PlanError, match="at most one"):
        st.load_plan(_plan(tmp_path, _BENCH + _BENCH.replace("render_bench", "render_bench2")))


def test_a_valid_gated_plan_loads(tmp_path):
    plan = st.load_plan(_plan(tmp_path, _BENCH + _RATED))
    gated = [s for s in plan.enabled() if s.rate_gate is not None]
    assert [s.id for s in gated] == ["eval_rated"] and gated[0].rate_gate["episodes"] == 100


# ----------------------------------------------------------------------------- the runner, with a fake runner
class _Runner:
    def __init__(self):
        self.calls = []

    def __call__(self, cmd, cwd=None, env=None, stdout=None, stderr=None, check=False):
        self.calls.append(" ".join(cmd))
        return type("R", (), {"returncode": 0})()


def _rate_root(tmp_path: Path, *, cap_min=120, allow_sw=False):
    root = tmp_path / "bundle"
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "p6_eval.yaml").write_text("eval: 1\n", encoding="utf-8")
    plan_text = (
        "schema: p6-run-plan/0.1\ncap_gpu_h: 20.0\n"
        f"allow_software_render: {'true' if allow_sw else 'false'}\nstages:\n"
        + _BENCH.replace("    requires_egl_hardware: true\n", "    requires_egl_hardware: true\n")
        + _RATED.replace("cap_min: 10", f"cap_min: {cap_min}")
    )
    plan = root / "run_plan.yaml"
    plan.write_text(plan_text, encoding="utf-8")
    plan_obj = st.load_plan(plan)
    rec = build_scope_record(scope="p6_eval", config_path=root / "configs" / "p6_eval.yaml", token="tok-" + "z" * 32,
                             cap_hours=5.0, run_plan_sha256=plan_obj.sha256, approved_by="test")
    approval_dir = root / "approval"
    write_new_json_0600(approval_file_for_scope(approval_dir, "p6_eval"), rec)
    return root, plan, approval_dir


def _egl_ok(run_dir: Path, hardware: bool = True) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "egl_selftest.json").write_text(json.dumps({"hardware": hardware, "renderer": "NVIDIA"}),
                                               encoding="utf-8")


def _run(root, plan_path, approval_dir, run_dir, runner):
    lines = []
    rc = st.run_plan(st.load_plan(plan_path), root=root, run_dir=run_dir, approval_dir=approval_dir, runner=runner,
                     pool_dir=run_dir.parent / "pool", log=lines.append)
    return rc, lines


def test_a_fast_measured_rate_lets_the_rated_stage_run(tmp_path):
    root, plan, approval = _rate_root(tmp_path)
    run_dir = tmp_path / "run"
    _egl_ok(run_dir)
    _write_bench(run_dir / "render_bench.json")  # what the bench stage would have written on the box
    runner = _Runner()
    rc, lines = _run(root, plan, approval, run_dir, runner)
    assert rc == 0, lines
    assert len(runner.calls) == 2 and " e.py " in runner.calls[1]  # the rated stage started
    assert any(line.startswith("[rate] stage eval_rated: need") for line in lines), lines


def test_a_slow_measured_rate_refuses_the_rated_stage_with_exit_8(tmp_path):
    root, plan, approval = _rate_root(tmp_path)
    run_dir = tmp_path / "run"
    _egl_ok(run_dir)
    _write_bench(run_dir / "render_bench.json", steps_per_s=2.0, reset_s_median=20.0)
    runner = _Runner()
    rc, lines = _run(root, plan, approval, run_dir, runner)
    assert rc == st.EXIT_BUDGET == 8, lines
    assert len(runner.calls) == 1  # only the bench process; the rated stage never started
    assert any("REFUSED (rate gate)" in line and "210" in line for line in lines)


def test_a_missing_bench_refuses_the_rated_stage_fail_closed(tmp_path):
    root, plan, approval = _rate_root(tmp_path)
    runner = _Runner()
    _egl_ok(tmp_path / "run")
    rc, lines = _run(root, plan, approval, tmp_path / "run", runner)  # the fake bench writes nothing
    assert rc == 8 and len(runner.calls) == 1
    assert any("render_bench.json is missing" in line for line in lines)


def test_a_software_bench_is_not_accepted_unless_the_plan_allows_software(tmp_path):
    root, plan, approval = _rate_root(tmp_path)
    run_dir = tmp_path / "run"
    _egl_ok(run_dir)
    _write_bench(run_dir / "render_bench.json", hardware=False, render_backend="software", gl_renderer="llvmpipe")
    rc, _ = _run(root, plan, approval, run_dir, _Runner())
    assert rc == 8

    root2, plan2, approval2 = _rate_root(tmp_path / "sw", allow_sw=True)
    run_dir2 = tmp_path / "run2"  # allow_software_render: the EGL gate is not applied; the rate gate still is
    run_dir2.mkdir()
    _write_bench(run_dir2 / "render_bench.json", hardware=False, render_backend="software", gl_renderer="llvmpipe")
    rc2, _ = _run(root2, plan2, approval2, run_dir2, _Runner())
    assert rc2 == 0  # the plan explicitly accepted software rendering (a new approval would be needed to ship that)


def test_the_render_bench_cli_refuses_bad_arguments_before_any_simulator_is_built(tmp_path):
    script = REPO / "release" / "p6" / "render_bench.py"
    proc = subprocess.run([sys.executable, str(script), "--out", str(tmp_path / "b.json"), "--episodes", "0"],
                          capture_output=True, text=True, timeout=120, check=False)
    assert proc.returncode == 2 and not (tmp_path / "b.json").exists()
    empty_root = tmp_path / "no_bundle"
    empty_root.mkdir()
    proc2 = subprocess.run([sys.executable, str(script), "--out", str(tmp_path / "c.json"), "--root", str(empty_root)],
                           capture_output=True, text=True, timeout=120, check=False)
    assert proc2.returncode == 2 and "configuration" in proc2.stderr
    assert not (tmp_path / "c.json").exists()
