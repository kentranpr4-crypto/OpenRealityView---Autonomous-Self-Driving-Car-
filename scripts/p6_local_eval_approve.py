#!/usr/bin/env python3
"""Typed-phrase approval for closed-loop evaluation on THIS workstation's GPU (scope p6_eval). It feeds the ORV gate.

    .venv-cuda/bin/python scripts/p6_local_eval_approve.py [--max-gpu-hours 72] [--approved-by NAME]
    .venv-cuda/bin/python scripts/p6_local_eval_approve.py --check

Needs an interactive terminal: it shows the config sha256 and the cap, then requires the exact phrase
``APPROVE LOCAL EVAL <first 12 hex of the eval config sha256> GPU <cap>h``. Only then it writes
``approval/local/gpu_approval_p6_eval.json`` (mode 0600, never overwritten) with a fresh random token bound to the
sha256 of configs/p6_eval.yaml, and runs the ORV gate on it. No token is printed. ``scripts/p6_eval_local.sh`` with
``DEVICE=cuda`` reads the file. A changed eval config needs a new approval (delete the old file yourself).
Exit codes: 0 approved / check done, 2 usage, 3 refused (no terminal, phrase mismatch, existing file, gate).
"""

from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from openrealityview.closed_loop.gpu_gate import (  # noqa: E402
    SCOPE_EVAL,
    approval_file_for_scope,
    build_scope_record,
    check_scope,
    new_token,
    phrase_matches,
    read_token,
    write_new_json_0600,
)
from openrealityview.training.gate import ENV_APPROVAL_FILE, ENV_TOKEN, sha256_file  # noqa: E402

DEFAULT_DIR = REPO / "approval" / "local"
DEFAULT_CONFIG = REPO / "configs" / "p6_eval.yaml"


def expected_phrase(config_sha256: str, cap_hours: float) -> str:
    return f"APPROVE LOCAL EVAL {config_sha256[:12]} GPU {float(cap_hours):g}h"


def gate_env(path: Path) -> dict:
    return {ENV_APPROVAL_FILE: str(path), ENV_TOKEN: read_token(path) or ""}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--approval-dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--max-gpu-hours", type=float, default=72.0)
    ap.add_argument("--approved-by", default=None)
    ap.add_argument("--check", action="store_true", help="read-only: run the gate on the existing file")
    args = ap.parse_args(argv)
    if not args.config.is_file():
        print(f"error: {args.config} not found", file=sys.stderr)
        return 2
    path = approval_file_for_scope(args.approval_dir, SCOPE_EVAL)
    if args.check:
        if not path.is_file():
            print(f"no approval file at {path}")
            return 3
        d = check_scope(scope=SCOPE_EVAL, config_path=args.config, flag_present=True, env=gate_env(path),
                        approval_file=path)
        print(d.as_text())
        return 0 if d.approved else 3
    if args.max_gpu_hours <= 0:
        print("error: --max-gpu-hours must be > 0", file=sys.stderr)
        return 2
    if path.exists():
        print(f"REFUSED: {path} exists (never overwritten). Delete it yourself to approve again.", file=sys.stderr)
        return 3
    if not sys.stdin.isatty():
        print("REFUSED: needs an interactive terminal (the phrase must be typed by a person)", file=sys.stderr)
        return 3
    sha = sha256_file(args.config)
    phrase = expected_phrase(sha, args.max_gpu_hours)
    print("Local GPU closed-loop evaluation approval (scope p6_eval)")
    print(f"  config      {args.config}  sha256 {sha[:12]}...")
    print(f"  cap         {args.max_gpu_hours:g} GPU-hours on this workstation (no rental, no cost)")
    print(f"  writes      {path} (mode 0600)")
    print(f"Type exactly:  {phrase}")
    typed = input("> ")
    if not phrase_matches(typed, phrase):
        print("REFUSED: the phrase does not match. Nothing was written.", file=sys.stderr)
        return 3
    who = args.approved_by or getpass.getuser()
    rec = build_scope_record(scope=SCOPE_EVAL, config_path=args.config, token=new_token(),
                             cap_hours=args.max_gpu_hours, run_plan_sha256=f"local-eval:{sha}", approved_by=who)
    rec["created_by"] = "scripts/p6_local_eval_approve.py"
    write_new_json_0600(path, rec)
    d = check_scope(scope=SCOPE_EVAL, config_path=args.config, flag_present=True, env=gate_env(path),
                    approval_file=path)
    print(d.as_text())
    if not d.approved:
        print("REFUSED by the gate (see above); the file was written but does not pass", file=sys.stderr)
        return 3
    print(f"APPROVED. Run: DEVICE=cuda bash scripts/p6_eval_local.sh <RUN_DIR>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
