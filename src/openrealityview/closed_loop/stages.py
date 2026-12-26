"""P6 bundle stage plan: load and validate ``release/p6/run_plan.yaml``, print the budget, and run it under the pool.

Stage order and what each one is for (see docs/P6_REMOTE_GPU_RUNBOOK.md):
  verify_bundle, gpu_preflight, env_setup, sim_setup, egl_selftest, render_bench, data_verify, [collect_*], cache_*,
  train_*, eval_*. Every stage is billed rent time (the instance is charged while it runs), so every stage has a scope
  and a reserved cap. Each stage runs as ``timeout --kill-after=<grace> <cap>s <argv>`` and reserves cap + grace in the
  pool.

The runner refuses (exit code in brackets) before a stage starts when:
  * no approval file exists for one of the stage scopes [3], or the ORV gate refuses that scope's file [3];
  * the effective cap (min(plan cap, approval max_gpu_hours)) is not positive [8];
  * the plan's remaining stages do not fit in the remaining pool [8];
  * the stage needs a hardware EGL renderer and ``egl_selftest.json`` does not report one [23], unless the plan sets
    ``allow_software_render: true``;
  * the stage has a ``rate_gate`` and ``render_bench.json`` is missing, unusable, or shows that the stage's planned
    episodes x steps (at the measured six-camera rate and reset time) do not fit its minute cap [8]. Fail closed.

Plan validation (``load_plan``) additionally requires: every stage's ``estimate_basis`` starts with ESTIMATE:,
UNMEASURED: or MEASURED: (every cap is labelled); a ``requires_egl_hardware`` stage passes
``--render-backend hardware``; a rendered eval/collect stage has a ``rate_gate`` whose episodes and max_steps match its
argv, and an enabled ``render_bench`` stage comes before it.

Usage::

    python -m openrealityview.closed_loop.stages plan --plan run_plan.yaml [--root DIR] [--approval-dir DIR]
    python -m openrealityview.closed_loop.stages run  --plan run_plan.yaml --run-dir DIR [--root DIR] [...]

``plan`` is read-only and never touches a GPU or nvidia-smi.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .gpu_gate import KNOWN_SCOPES, approval_file_for_scope, check_scope, read_json_object, read_token
from .budget import KILL_GRACE_S, BudgetRefused, Pool, PoolError, effective_cap_h
from .config import file_sha256
from .render import BENCH_FILE_NAME, check_rate_gate, validate_rate_gate

__all__ = [
    "PLAN_SCHEMA",
    "PlanError",
    "StageSpec",
    "RunPlan",
    "load_plan",
    "plan_rows",
    "format_plan",
    "approval_id_for",
    "run_plan",
    "main",
]

PLAN_SCHEMA = "p6-run-plan/0.1"
PLACEHOLDERS = ("python", "root", "run_dir", "data")
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_REFUSED = 3
EXIT_BUDGET = 8
EXIT_EGL = 23
_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_PH_RE = re.compile(r"\{([a-z_]+)\}")
GATED_FLAG = "--i-have-gpu-approval"


class PlanError(ValueError):
    """The run plan is malformed (the message names the field)."""


@dataclass(frozen=True)
class StageSpec:
    id: str
    scope: str
    config: str
    cap_min: float
    argv: Tuple[str, ...]
    enabled: bool = True
    requires_egl_hardware: bool = False
    estimate_basis: str = ""
    #: Measured-rate gate (closed_loop.render): episodes, max_steps, policy_ms_per_step_est. None = no rate gate.
    rate_gate: Optional[Dict[str, float]] = None
    #: True for the one stage that writes ``<run_dir>/render_bench.json`` (the measurement the rate gates read).
    measures_render_rate: bool = False


@dataclass(frozen=True)
class RunPlan:
    path: Path
    sha256: str
    cap_gpu_h: float
    allow_software_render: bool
    data_dir: str
    stages: Tuple[StageSpec, ...]
    status: str = "DRAFT"
    notes: Tuple[str, ...] = field(default_factory=tuple)

    def enabled(self) -> List[StageSpec]:
        return [s for s in self.stages if s.enabled]

    def scopes(self) -> List[str]:
        return sorted({s.scope for s in self.enabled()})


def _need(cond: bool, msg: str) -> None:
    if not cond:
        raise PlanError(msg)


def _argv_value(argv: Sequence[str], flag: str) -> Optional[str]:
    if flag not in argv:
        return None
    i = list(argv).index(flag)
    return argv[i + 1] if i + 1 < len(argv) else None


def _has_pair(argv: Sequence[str], flag: str, value: str) -> bool:
    return any(argv[i] == flag and argv[i + 1] == value for i in range(len(argv) - 1))


def _gate_matches_argv(sid: str, gate: Mapping[str, float], argv: Sequence[str]) -> None:
    """The rate gate must describe the work the stage actually does: its episodes / max_steps are the argv values."""
    for flag, key in (("--episodes", "episodes"), ("--max-steps", "max_steps")):
        v = _argv_value(argv, flag)
        if v is None:
            continue  # an optional flag the stage does not pass (its default then applies: not checkable here)
        _need(str(v).isdigit() and int(v) == int(gate[key]),
              f"{sid}.rate_gate.{key}={gate[key]} does not match argv {flag} {v}")


def load_plan(path: Path) -> RunPlan:
    import yaml

    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    _need(isinstance(raw, dict), "plan: top level must be a mapping")
    _need(raw.get("schema") == PLAN_SCHEMA, f"plan.schema must be {PLAN_SCHEMA!r}")
    cap = raw.get("cap_gpu_h")
    _need(isinstance(cap, (int, float)) and not isinstance(cap, bool) and cap > 0, "plan.cap_gpu_h must be > 0")
    paths = raw.get("paths") or {}
    data_dir = str(paths.get("data", "data/p6"))
    stage_rows = raw.get("stages")
    _need(isinstance(stage_rows, list) and stage_rows, "plan.stages must be a non-empty list")
    seen: set = set()
    stages: List[StageSpec] = []
    for i, row in enumerate(stage_rows):
        where = f"stages[{i}]"
        _need(isinstance(row, dict), f"{where} must be a mapping")
        sid = str(row.get("id", ""))
        _need(bool(_ID_RE.match(sid)), f"{where}.id must match {_ID_RE.pattern}")
        _need(sid not in seen, f"duplicate stage id {sid!r}")
        seen.add(sid)
        scope = str(row.get("scope", ""))
        _need(scope in KNOWN_SCOPES, f"{sid}.scope must be one of {list(KNOWN_SCOPES)}")
        config = str(row.get("config", ""))
        _need(bool(config) and not Path(config).is_absolute() and ".." not in Path(config).parts,
              f"{sid}.config must be a bundle-relative path")
        enabled = bool(row.get("enabled", True))
        cap_min = row.get("cap_min")
        _need(isinstance(cap_min, (int, float)) and not isinstance(cap_min, bool) and cap_min >= 0,
              f"{sid}.cap_min must be a number >= 0")
        _need(not enabled or cap_min > 0, f"{sid}.cap_min must be > 0 for an enabled stage")
        argv = row.get("argv")
        _need(isinstance(argv, list) and argv and all(isinstance(x, str) for x in argv),
              f"{sid}.argv must be a non-empty list of strings")
        for tok in argv:
            for ph in _PH_RE.findall(tok):
                _need(ph in PLACEHOLDERS, f"{sid}.argv uses unknown placeholder {{{ph}}}")
        is_py_entry = any(tok.endswith(".py") for tok in argv)
        if enabled and is_py_entry and "--device" in argv and argv[argv.index("--device") + 1:][:1] == ["cuda"]:
            _need(GATED_FLAG in argv, f"{sid}: a python --device cuda stage must pass {GATED_FLAG}")
        basis = str(row.get("estimate_basis", ""))
        _need(bool(re.match(r"^(ESTIMATE|UNMEASURED|MEASURED):", basis)),
              f"{sid}.estimate_basis must start with 'ESTIMATE:', 'UNMEASURED:' or 'MEASURED:' (every cap is labelled)")
        requires_hw = bool(row.get("requires_egl_hardware", False))
        if requires_hw:
            _need(_has_pair(argv, "--render-backend", "hardware"),
                  f"{sid}: a requires_egl_hardware stage must pass --render-backend hardware (nothing may fall back "
                  "to llvmpipe silently)")
        measures = bool(row.get("measures_render_rate", False))
        if measures:
            _need(not any(s.measures_render_rate for s in stages), "at most one stage may set measures_render_rate")
            _need(requires_hw, f"{sid}: measures_render_rate needs requires_egl_hardware")
            _need(_argv_value(argv, "--out") == "{run_dir}/" + BENCH_FILE_NAME,
                  f"{sid}: a measures_render_rate stage must write --out {{run_dir}}/{BENCH_FILE_NAME}")
        rate_gate = None
        if "rate_gate" in row:
            _need(requires_hw, f"{sid}.rate_gate is only valid on a requires_egl_hardware stage")
            try:
                rate_gate = validate_rate_gate(row["rate_gate"], sid)
            except ValueError as exc:
                raise PlanError(str(exc)) from exc
            _gate_matches_argv(sid, rate_gate, argv)
        if requires_hw and scope in ("p6_eval", "p6_collect") and not measures:
            _need(rate_gate is not None,
                  f"{sid}: a rendered {scope} stage needs a rate_gate (the measured-rate budget gate)")
        stages.append(StageSpec(
            id=sid, scope=scope, config=config, cap_min=float(cap_min), argv=tuple(argv), enabled=enabled,
            requires_egl_hardware=requires_hw, estimate_basis=basis, rate_gate=rate_gate,
            measures_render_rate=measures,
        ))
    _need(any(s.enabled for s in stages), "plan has no enabled stage")
    bench_seen = False
    for s in stages:
        if s.enabled and s.measures_render_rate:
            bench_seen = True
        if s.enabled and s.rate_gate is not None:
            _need(bench_seen, f"{s.id}: a rate_gate needs an enabled measures_render_rate stage earlier in the plan")
    n_bench = sum(1 for s in stages if s.measures_render_rate)
    _need(n_bench <= 1, "at most one stage may set measures_render_rate")
    return RunPlan(path=path, sha256=file_sha256(path), cap_gpu_h=float(cap), data_dir=data_dir,
                   allow_software_render=bool(raw.get("allow_software_render", False)), stages=tuple(stages),
                   status=str(raw.get("status", "DRAFT")),
                   notes=tuple(str(x) for x in (raw.get("notes") or [])))


def plan_rows(plan: RunPlan) -> List[Dict[str, Any]]:
    rows = []
    for s in plan.stages:
        rows.append({
            "id": s.id, "enabled": s.enabled, "scope": s.scope, "config": s.config, "cap_min": s.cap_min,
            "reserved_min": (s.cap_min + KILL_GRACE_S / 60.0) if s.enabled else 0.0,
            "egl_hw": s.requires_egl_hardware, "basis": s.estimate_basis, "rate_gate": s.rate_gate,
        })
    return rows


def format_plan(plan: RunPlan, *, cap_h: float, approvals: Mapping[str, str]) -> str:
    approved = bool(approvals) and all(str(v).startswith("GPU_APPROVED") for v in approvals.values())
    rows = plan_rows(plan)
    total_min = sum(r["reserved_min"] for r in rows)
    lines = [
        f"P6 bundle stage plan (status: {plan.status}; every cap is an ESTIMATE unless measured)",
        f"plan: {plan.path.name} sha256={plan.sha256[:12]}...  data dir: {plan.data_dir}",
        "",
        f"{'stage':<22}{'on':<4}{'scope':<11}{'cap_min':>8}{'reserve_min':>12}  {'EGL':<4} basis",
    ]
    for r in rows:
        lines.append(f"{r['id']:<22}{'yes' if r['enabled'] else 'no':<4}{r['scope']:<11}{r['cap_min']:>8.1f}"
                     f"{r['reserved_min']:>12.1f}  {'hw' if r['egl_hw'] else '-':<4} {r['basis']}")
    lines += [
        "",
        f"budget sum (cap + {KILL_GRACE_S / 60:.0f} min kill grace per enabled stage): {total_min:.1f} min = "
        f"{total_min / 60:.2f} GPU-h",
        (f"plan cap_gpu_h: {plan.cap_gpu_h:g} h; effective cap (min with approval max_gpu_hours): {cap_h:g} h"
         if approved else
         f"plan cap_gpu_h: {plan.cap_gpu_h:g} h; NO APPROVAL YET (the plan cap is shown; the effective cap is "
         "min(plan, approval) once approved)"),
        f"plan fits the effective cap: {'YES' if total_min / 60 <= cap_h + 1e-9 else 'NO (the run would be refused)'}",
        "",
    ]
    gated = [r for r in rows if r["enabled"] and r["rate_gate"] is not None]
    if gated:
        lines.append(f"rate gates (need {BENCH_FILE_NAME} from the render_bench stage; refused with exit 8 when the "
                     "planned episodes x steps do not fit the cap at the measured rate):")
        for r in gated:
            g = r["rate_gate"]
            lines.append(f"  {r['id']:<22}{g['episodes']} episodes x {g['max_steps']} steps, policy "
                         f"{g['policy_ms_per_step_est']:g} ms/step (ESTIMATE), cap {r['cap_min']:g} min")
        lines.append("")
    lines.append("approvals (one file per scope; the ORV gate checks each):")
    for scope in plan.scopes():
        lines.append(f"  {scope:<11} {approvals.get(scope, 'MISSING')}")
    lines.append("")
    lines.append("NOTE: caps bill rent time (the instance is charged while a stage runs). Time between stages, instance "
                 "boot and file transfer are NOT in this sum; budget them separately.")
    return "\n".join(lines)


def approval_id_for(approval_dir: Path, scopes: Sequence[str]) -> str:
    h = hashlib.sha256()
    for scope in sorted(scopes):
        p = approval_file_for_scope(approval_dir, scope)
        h.update(scope.encode("utf-8") + b"\0")
        h.update(p.read_bytes())
    return h.hexdigest()


def approval_status(plan: RunPlan, approval_dir: Path, root: Path) -> Tuple[Dict[str, str], Optional[float], List[str]]:
    """Read-only: per-scope status text, the minimum approved max_gpu_hours, and blocking reasons."""
    status: Dict[str, str] = {}
    caps: List[float] = []
    reasons: List[str] = []
    for scope in plan.scopes():
        p = approval_file_for_scope(approval_dir, scope)
        if not p.exists():
            status[scope] = "MISSING (run approve_p6.py)"
            reasons.append(f"approval missing for scope {scope}")
            continue
        data = read_json_object(p) or {}
        try:
            caps.append(float(data.get("max_gpu_hours")))
        except (TypeError, ValueError):
            pass
        cfg_path = root / next(s.config for s in plan.enabled() if s.scope == scope)
        token = read_token(p)
        env = {"ORV_GPU_APPROVAL_TOKEN": token or "", "ORV_GPU_APPROVAL_FILE": str(p)}
        dec = check_scope(scope=scope, config_path=cfg_path, flag_present=True, env=env, approval_file=p)
        status[scope] = dec.status if dec.approved else f"REFUSED: {'; '.join(dec.reasons)}"
        if not dec.approved:
            reasons.append(f"gate refuses scope {scope}")
    cap_h = min(caps) if caps and not reasons else None
    return status, cap_h, reasons


def _resolve(argv: Sequence[str], ctx: Mapping[str, str]) -> List[str]:
    out = []
    for tok in argv:
        for ph in _PH_RE.findall(tok):
            tok = tok.replace("{" + ph + "}", ctx[ph])
        out.append(tok)
    return out


def _python_for(root: Path) -> str:
    run_py = root / ".venv-release" / "RUN_PYTHON"
    if run_py.is_file():
        return run_py.read_text(encoding="utf-8").strip().splitlines()[0]
    return sys.executable


def _atomic_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(dict(data), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run_plan(plan: RunPlan, *, root: Path, run_dir: Path, approval_dir: Path, data_dir: Optional[str] = None,
             runner: Callable[..., Any] = subprocess.run, log: Callable[[str], None] = print,
             pool_dir: Optional[Path] = None, run_id: str = "") -> int:
    """Execute the enabled stages in order under approval, pool and EGL checks. Returns a process exit code."""
    root = Path(root).resolve()
    run_dir = Path(run_dir).resolve()
    approval_dir = Path(approval_dir)
    data = data_dir or plan.data_dir
    status, approval_cap_h, reasons = approval_status(plan, approval_dir, root)
    if reasons:
        for scope in plan.scopes():
            log(f"approval {scope}: {status.get(scope)}")
        log("REFUSED: approvals are missing or refused. Nothing was started.")
        return EXIT_REFUSED
    cap_h = effective_cap_h(plan.cap_gpu_h, approval_cap_h)
    pool_dir = Path(pool_dir) if pool_dir is not None else root / "runs" / "p6" / "budget"
    approval_id = approval_id_for(approval_dir, plan.scopes())
    pool_path = pool_dir / f"pool_{approval_id[:12]}.json"
    try:
        pool = Pool.open(pool_path, approval_id=approval_id, cap_h=cap_h, plan_sha256=plan.sha256)
        pool.acquire_lock()
    except PoolError as exc:
        log(f"REFUSED (pool): {exc}")
        return EXIT_BUDGET
    try:
        crashed = pool.mark_crashed_reservations()
        if crashed:
            log(f"pool: {len(crashed)} reservation(s) of a dead runner kept as charged (CRASHED)")
        run_dir.mkdir(parents=True, exist_ok=True)
        done_path = run_dir / "stages_done.json"
        done = read_json_object(done_path) or {"stages": {}}
        remaining_min = sum(s.cap_min + KILL_GRACE_S / 60.0 for s in plan.enabled() if s.id not in done["stages"])
        if remaining_min / 60.0 > pool.remaining_s() / 3600.0 + 1e-9:
            log(f"REFUSED (budget): the remaining stages need {remaining_min / 60:.2f} GPU-h but the pool has "
                f"{pool.remaining_s() / 3600:.2f} h. Nothing was started.")
            return EXIT_BUDGET
        log(f"pool: cap {cap_h:g} h, spent {pool.summary()['spent_h']:.3f} h, remaining "
            f"{pool.remaining_s() / 3600:.3f} h (approval id {approval_id[:12]})")
        ctx_base = {"root": str(root), "run_dir": str(run_dir), "data": data}
        for stage in plan.enabled():
            if stage.id in done["stages"]:
                log(f"[skip] {stage.id}: finished in an earlier attempt")
                continue
            if stage.requires_egl_hardware and not plan.allow_software_render:
                eg = read_json_object(run_dir / "egl_selftest.json") or {}
                if eg.get("hardware") is not True:
                    log(f"REFUSED: stage {stage.id} needs a hardware EGL renderer; {run_dir / 'egl_selftest.json'} "
                        f"does not report one (renderer={eg.get('renderer', 'unknown')}). Nothing was started.")
                    return EXIT_EGL
            if stage.rate_gate is not None:
                res = check_rate_gate(stage.id, stage.rate_gate, stage.cap_min, run_dir / BENCH_FILE_NAME,
                                      require_hardware=not plan.allow_software_render)
                if not res.ok:
                    log(f"REFUSED (rate gate): {res.reason}. Nothing was started.")
                    return EXIT_BUDGET
                log(f"[rate] {res.reason}")
            try:
                idx = pool.reserve(stage.id, stage.cap_min * 60.0, run_dir=str(run_dir))
            except BudgetRefused as exc:
                log(f"REFUSED (budget): {exc}")
                return EXIT_BUDGET
            ctx = dict(ctx_base, python=_python_for(root))
            argv = _resolve(stage.argv, ctx)
            cmd = ["timeout", f"--kill-after={int(KILL_GRACE_S)}s", f"{int(round(stage.cap_min * 60))}s", *argv]
            env = dict(os.environ)
            p_scope = approval_file_for_scope(approval_dir, stage.scope)
            env["ORV_GPU_APPROVAL_FILE"] = str(p_scope)
            env["ORV_GPU_APPROVAL_TOKEN"] = read_token(p_scope) or ""
            log_dir = run_dir / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / f"{stage.id}.log"
            log(f"[start] {stage.id} (scope {stage.scope}, cap {stage.cap_min:g} min) -> {log_path.name}")
            t0 = time.monotonic()
            with log_path.open("ab") as fh:
                fh.write(f"# {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {' '.join(argv)}\n".encode())
                fh.flush()
                try:
                    proc = runner(cmd, cwd=str(root), env=env, stdout=fh, stderr=subprocess.STDOUT, check=False)
                    rc = int(proc.returncode)
                except FileNotFoundError as exc:
                    rc = 127
                    fh.write(f"launch failed: {exc}\n".encode())
            actual = time.monotonic() - t0
            pool.settle(idx, actual)
            log(f"[end] {stage.id} rc={rc} wall={actual / 60:.2f} min spent={pool.summary()['spent_h']:.3f} h "
                f"remaining={pool.remaining_s() / 3600:.3f} h")
            if rc != 0:
                log(f"FAILED: {stage.id} exited {rc} (124 = timeout). Stop; resume with the same --run-dir.")
                return rc if rc in (3, 8, 20, 21, 22, 23, 24, 124) else 1
            done["stages"][stage.id] = {"rc": rc, "wall_s": round(actual, 2), "utc": time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            _atomic_json(done_path, done)
        log("RUN COMPLETE: every enabled stage finished.")
        return EXIT_OK
    finally:
        pool.release_lock()


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m openrealityview.closed_loop.stages")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "run"):
        p = sub.add_parser(name)
        p.add_argument("--plan", type=Path, required=True)
        p.add_argument("--root", type=Path, default=None, help="bundle root (default: the plan's directory)")
        p.add_argument("--approval-dir", type=Path, default=None, help="default: <root>/approval")
        p.add_argument("--data-dir", default=None)
        if name == "run":
            p.add_argument("--run-dir", type=Path, required=True)
            p.add_argument("--pool-dir", type=Path, default=None)
    a = ap.parse_args(list(argv) if argv is not None else None)
    try:
        plan = load_plan(a.plan)
    except (OSError, ValueError) as exc:
        print(f"error: plan: {exc}", file=sys.stderr)
        return EXIT_USAGE
    root = (a.root or a.plan.resolve().parent).resolve()
    approval_dir = a.approval_dir or (root / "approval")
    if a.cmd == "plan":
        status, cap_h, reasons = approval_status(plan, approval_dir, root)
        eff = effective_cap_h(plan.cap_gpu_h, cap_h) if cap_h is not None else plan.cap_gpu_h
        print(format_plan(plan, cap_h=eff, approvals=status))
        if reasons:
            print("approval state: not approved yet (dry run only; nothing was started)")
        return EXIT_OK
    return run_plan(plan, root=root, run_dir=a.run_dir, approval_dir=approval_dir, data_dir=a.data_dir,
                    pool_dir=a.pool_dir)


if __name__ == "__main__":
    raise SystemExit(main())
