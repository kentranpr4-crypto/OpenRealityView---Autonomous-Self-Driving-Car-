#!/usr/bin/env python3
"""Typed-phrase GPU approval for the P6 bundle. It FEEDS the ORV gate; it never replaces it.

    python3 approve_p6.py --plan run_plan.yaml [--approval-dir approval] [--max-gpu-hours H] [--approved-by NAME]
    python3 approve_p6.py --plan run_plan.yaml --check        (read-only: per-scope gate status)

Interactive flow (needs a terminal): shows the plan sha256, the scopes and the effective cap, then requires the exact
phrase ``APPROVE <first 12 hex of run_plan sha256> GPU <cap>h``. Only then it writes one file per scope,
``approval/gpu_approval_<scope>.json`` (mode 0600, O_EXCL: never overwritten), all with the SAME random token, the cap
and the sha256 of the config that scope uses, and runs the ORV gate on each file. Nothing is written when the phrase
does not match. No token value is printed.

The cap is min(plan cap_gpu_h, --max-gpu-hours when given). It can only be lowered here, never raised.
Exit codes: 0 approved (or --check finished), 2 usage or plan error, 3 refused (phrase, existing files, gate).
"""

from __future__ import annotations

import argparse
import getpass
import os
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from openrealityview.closed_loop.gpu_gate import (  # noqa: E402
    approval_file_for_scope,
    build_scope_record,
    check_scope,
    make_phrase,
    phrase_matches,
    write_new_json_0600,
)
from openrealityview.closed_loop.stages import approval_status, load_plan, PlanError  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="approve_p6.py")
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--approval-dir", type=Path, default=None)
    ap.add_argument("--max-gpu-hours", type=float, default=None)
    ap.add_argument("--approved-by", default=None)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    try:
        plan = load_plan(a.plan)
    except (OSError, PlanError, ValueError) as exc:
        print(f"error: plan: {exc}", file=sys.stderr)
        return 2
    root = a.plan.resolve().parent
    approval_dir = (a.approval_dir or (root / "approval")).resolve()

    if a.check:
        status, cap, reasons = approval_status(plan, approval_dir, root)
        for scope in plan.scopes():
            print(f"{scope:<11} {status.get(scope)}")
        print(f"effective cap: {cap if cap is not None else 'NOT APPROVED'}")
        return 0

    cap = plan.cap_gpu_h
    if a.max_gpu_hours is not None:
        if not a.max_gpu_hours > 0:
            print("error: --max-gpu-hours must be > 0", file=sys.stderr)
            return 2
        cap = min(cap, float(a.max_gpu_hours))
    phrase = make_phrase(plan.sha256, cap)
    existing = [approval_file_for_scope(approval_dir, s) for s in plan.scopes()]
    existing = [p for p in existing if p.exists()]
    print("=== P6 GPU APPROVAL (the ORV gate still decides every stage) ===")
    print(f"plan:            {plan.path} (sha256 {plan.sha256})")
    print(f"scopes:          {', '.join(plan.scopes())}")
    print(f"effective cap:   {cap:g} GPU-h (plan cap {plan.cap_gpu_h:g} h, rent time is billed)")
    print(f"approval dir:    {approval_dir}")
    if existing:
        print("REFUSED: approval files already exist (never overwritten). Move them aside on purpose to renew:")
        for p in existing:
            print(f"  {p}")
        return 3
    print("")
    print(f"To approve, type exactly:   {phrase}")
    typed = input("> ")
    if not phrase_matches(typed, phrase):
        print("REFUSED: the phrase did not match. Nothing was written. Nothing was started.")
        return 3
    token = secrets.token_urlsafe(32)
    who = a.approved_by or _user()
    written = []
    for scope in plan.scopes():
        cfg = root / next(s.config for s in plan.enabled() if s.scope == scope)
        record = build_scope_record(scope=scope, config_path=cfg, token=token, cap_hours=cap,
                                    run_plan_sha256=plan.sha256, approved_by=who)
        dest = approval_file_for_scope(approval_dir, scope)
        write_new_json_0600(dest, record)
        written.append(dest)
    ok = True
    for scope in plan.scopes():
        cfg = root / next(s.config for s in plan.enabled() if s.scope == scope)
        dec = check_scope(scope=scope, config_path=cfg, flag_present=True,
                          env={"ORV_GPU_APPROVAL_TOKEN": token,
                               "ORV_GPU_APPROVAL_FILE": str(approval_file_for_scope(approval_dir, scope))},
                          approval_file=approval_file_for_scope(approval_dir, scope))
        print(f"gate {scope:<11} {dec.status}" + ("" if dec.approved else f" ({'; '.join(dec.reasons)})"))
        ok = ok and dec.approved
    print(f"approval files written (mode 0600), token not shown: {len(written)} file(s) in {approval_dir}")
    return 0 if ok else 3


def _user() -> str:
    try:
        return getpass.getuser()
    except Exception:  # pragma: no cover
        return "operator"


if __name__ == "__main__":
    os.umask(0o077)
    raise SystemExit(main())
