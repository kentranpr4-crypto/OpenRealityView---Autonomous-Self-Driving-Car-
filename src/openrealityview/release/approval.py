"""GPU approval workflow for the P3 remote release. It FEEDS the gate; it never replaces it.

The trainer's gate (``openrealityview.training.gate.check_gpu_approval``, read-only, unchanged) still decides every
GPU run: flag, env token, approval file, scope ``train_bev`` and config sha256. This module only:

* ``interactive``: shows the config hash, the effective GPU-hour cap and the measured GPU, requires the operator to
  type the exact phrase ``APPROVE <first 12 hex of config sha256> GPU <cap>h``, and only then writes
  ``approval/gpu_approval.json`` (mode 0600, token = ``secrets.token_urlsafe(32)``). It never overwrites a file, and an
  existing file for another config hash is refused (renewal = move the old file aside on purpose).
* ``non-interactive-check``: requires an operator-created approval file AND ``ORV_GPU_APPROVAL_TOKEN`` in the
  environment; never creates anything; exits 3 with the exact prerequisite when one is missing.
* ``exec``: runs one GPU command with ``ORV_GPU_APPROVAL_TOKEN`` and ``ORV_GPU_APPROVAL_FILE`` set in the CHILD
  environment only, after the gate has approved. The token is read from the file inside this process and is never
  printed, logged or passed on a command line.

  Token source (P3-G2-FIX D6, deliberate): ``exec`` takes the token from the approval FILE when
  ``ORV_GPU_APPROVAL_TOKEN`` is not set in the environment. The interactive flow relies on this (the operator typed
  the phrase in this terminal, so no environment variable is needed). The enforcement point for NON-interactive runs is
  ``train.sh`` (its pre-check refuses with exit 3 unless the approval file exists AND ``ORV_GPU_APPROVAL_TOKEN`` is set
  in the environment, before any stage runs); the trainer's gate then re-checks the token against the file. A
  non-interactive run therefore never starts on a file-only token.
* ``scan``: checks a directory tree or a results archive for the token value (and for approval file names). It reports
  offending file names only, never content.

Nothing here writes a pre-signed or template approval. The template in ``approval/APPROVAL_TEMPLATE.json`` is rejected
by the gate (placeholder token, placeholder hash).
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import secrets
import socket
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, TextIO

from openrealityview.training.gate import (
    ENV_APPROVAL_FILE,
    ENV_TOKEN,
    GateDecision,
    check_gpu_approval,
    sha256_file,
)

__all__ = [
    "SCOPE",
    "EXIT_OK",
    "EXIT_REFUSED",
    "EXIT_USAGE",
    "load_cap",
    "make_phrase",
    "phrase_matches",
    "build_record",
    "write_approval_file",
    "interactive_approve",
    "non_interactive_check",
    "gate_for_file",
    "scan_tree",
    "scan_archive",
    "effective_cap",
]

SCOPE = "train_bev"
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_REFUSED = 3  # same meaning as the trainer's exit 3 (refused)


def load_cap(config_path: Path) -> float:
    """``budget.max_gpu_hours_cap`` from the config. Raises ValueError if missing or not a positive number."""
    import yaml

    with Path(config_path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    raw = ((data.get("budget") or {}).get("max_gpu_hours_cap"))
    try:
        cap = float(raw)
    except (TypeError, ValueError):
        raise ValueError("config has no numeric budget.max_gpu_hours_cap") from None
    if not cap > 0:
        raise ValueError("budget.max_gpu_hours_cap must be > 0")
    return cap


def effective_cap(approval_hours: Optional[float], config_cap: float) -> float:
    """The trainer's rule: min(approval max_gpu_hours, config cap)."""
    if approval_hours is None:
        return config_cap
    return min(float(approval_hours), float(config_cap))


def make_phrase(config_sha256: str, cap_hours: float) -> str:
    return f"APPROVE {config_sha256[:12]} GPU {cap_hours:g}h"


def phrase_matches(typed: str, expected: str) -> bool:
    return " ".join((typed or "").split()) == expected


def build_record(*, config_sha256: str, cap_hours: float, run_id: str, mode: str,
                 gpu_name: str, gpu_total_mib: Optional[float], token: Optional[str] = None) -> Dict[str, Any]:
    try:
        who = getpass.getuser()
    except Exception:  # pragma: no cover - no login name in some containers
        who = "operator"
    return {
        "token": token or secrets.token_urlsafe(32),
        "scope": SCOPE,
        "config_sha256": config_sha256,
        "max_gpu_hours": float(cap_hours),
        "approved_by": who,
        "approved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": socket.gethostname(),
        "run_id": run_id,
        "mode": mode,
        "gpu_name": gpu_name,
        "gpu_vram_total_mib": gpu_total_mib,
        "created_by": "openrealityview.release.approval interactive (train.sh --approve-gpu)",
        "note": ("effective GPU-hour budget = min(max_gpu_hours, config budget.max_gpu_hours_cap); a new config "
                 "hash needs a new approval; the token is a secret"),
    }


def write_approval_file(path: Path, record: Mapping[str, Any]) -> None:
    """Create a NEW file with mode 0600. O_EXCL: never overwrites."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(record), indent=2, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.chmod(str(path), 0o600)


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def gate_for_file(*, config_path: Path, approval_file: Path, env: Optional[Mapping[str, str]] = None) -> GateDecision:
    """The real gate, called with the given environment (token from env, or from the file if env has none)."""
    env_map = dict(os.environ if env is None else env)
    if not env_map.get(ENV_TOKEN):
        data = _read_json(approval_file) or {}
        if isinstance(data.get("token"), str):
            env_map[ENV_TOKEN] = data["token"]
    return check_gpu_approval(scope=SCOPE, config_path=config_path, flag_present=True, env=env_map,
                              approval_file=approval_file)


def interactive_approve(*, config_path: Path, approval_file: Path, run_id: str, mode: str,
                        gpu_name: str, gpu_total_mib: Optional[float],
                        input_fn=input, out: TextIO = sys.stdout) -> int:
    """Interactive approval. Returns EXIT_OK (approved, file present and gate-approved) or EXIT_REFUSED."""
    config_sha = sha256_file(config_path)
    cap = load_cap(config_path)
    phrase = make_phrase(config_sha, cap)
    existing = _read_json(approval_file) if approval_file.exists() else None

    print("=== GPU APPROVAL: train_bev (the trainer's gate still decides every run) ===", file=out)
    print(f"config:             {config_path}", file=out)
    print(f"config sha256:      {config_sha}", file=out)
    print(f"run id:             {run_id} (mode {mode})", file=out)
    vram = f"{gpu_total_mib:.0f} MiB" if gpu_total_mib else "unknown"
    print(f"GPU (measured):     {gpu_name} ({vram} VRAM; system RAM is NOT VRAM)", file=out)
    print(f"GPU-hour cap:       {cap:g} h (config budget.max_gpu_hours_cap); effective = min(approval, config)", file=out)
    print(f"approval file:      {approval_file}", file=out)

    if approval_file.exists():
        if existing is None:
            print("REFUSED: approval file exists but is not a JSON object. Move it aside; it is never overwritten.",
                  file=out)
            return EXIT_REFUSED
        if existing.get("config_sha256") != config_sha or existing.get("scope") != SCOPE:
            print("REFUSED: an approval file already exists for a DIFFERENT config (or scope). This is a renewal: "
                  "move the old file aside on purpose (never overwritten here), then run again.", file=out)
            return EXIT_REFUSED
        try:
            file_hours = float(existing.get("max_gpu_hours"))
        except (TypeError, ValueError):
            file_hours = None
        eff = effective_cap(file_hours, cap)
        print(f"existing approval for this config found (created {existing.get('approved_at_utc', '?')}); "
              f"its max_gpu_hours={file_hours}; effective={eff:g} h. Reusing it after confirmation.", file=out)
        if file_hours is not None and file_hours > cap:
            print(f"WARNING: approval max_gpu_hours {file_hours:g} exceeds the config cap {cap:g}; the effective "
                  f"cap is {cap:g} h.", file=out)

    print("", file=out)
    print(f"To approve, type exactly:   {phrase}", file=out)
    typed = input_fn("> ")
    if not phrase_matches(typed, phrase):
        print("REFUSED: the phrase did not match. Nothing was written. Nothing was launched.", file=out)
        return EXIT_REFUSED

    if existing is None:
        record = build_record(config_sha256=config_sha, cap_hours=cap, run_id=run_id, mode=mode,
                              gpu_name=gpu_name, gpu_total_mib=gpu_total_mib)
        write_approval_file(approval_file, record)
        token = record["token"]
        print(f"approval file written (mode 0600): {approval_file} (token not shown)", file=out)
    else:
        token = str(existing.get("token", ""))
    decision = check_gpu_approval(scope=SCOPE, config_path=config_path, flag_present=True,
                                  env={ENV_TOKEN: token}, approval_file=approval_file)
    print(decision.as_text(), file=out)
    if not decision.approved:
        return EXIT_REFUSED
    print(f"gate: {decision.status} (scope={SCOPE}, config_sha256={config_sha[:12]}...)", file=out)
    return EXIT_OK


def non_interactive_check(*, config_path: Path, approval_file: Path, env: Optional[Mapping[str, str]] = None,
                          out: TextIO = sys.stdout) -> int:
    env_map = dict(os.environ if env is None else env)
    if not approval_file.exists():
        print("REFUSED (non-interactive): approval file missing: " + str(approval_file), file=out)
        print("  Create it yourself from approval/APPROVAL_TEMPLATE.json (a copy, never the template as-is):", file=out)
        print("    1. config_sha256 = sha256sum config/p3_full.yaml (first field)", file=out)
        print("    2. token = a random string of >= 16 characters, e.g. python3 -c "
              "'import secrets; print(secrets.token_urlsafe(32))'", file=out)
        print("    3. export ORV_GPU_APPROVAL_TOKEN=<the same token> in this shell", file=out)
        print("  Or re-run without --non-interactive and type the approval phrase.", file=out)
        return EXIT_REFUSED
    if not env_map.get(ENV_TOKEN):
        print(f"REFUSED (non-interactive): environment variable {ENV_TOKEN} is not set (value never shown).", file=out)
        print("  export it in this shell with the token from the approval file, then re-run.", file=out)
        return EXIT_REFUSED
    decision = gate_for_file(config_path=config_path, approval_file=approval_file, env=env_map)
    print(decision.as_text(), file=out)
    if not decision.approved:
        return EXIT_REFUSED
    _warn_if_over_cap(config_path, approval_file, out)
    print(f"gate: {decision.status} (non-interactive, scope={SCOPE})", file=out)
    return EXIT_OK


def _warn_if_over_cap(config_path: Path, approval_file: Path, out: TextIO) -> None:
    """Loud warning when the approval asks for more GPU-hours than the config allows. The effective cap is still
    min(approval, config); the trainer applies the same rule."""
    try:
        cap = load_cap(config_path)
        hours = float((_read_json(approval_file) or {}).get("max_gpu_hours"))
    except (TypeError, ValueError, OSError):
        return
    if hours > cap:
        print("!" * 72, file=out)
        print(f"WARNING: the approval file asks for max_gpu_hours={hours:g}, but the config cap is "
              f"budget.max_gpu_hours_cap={cap:g}.", file=out)
        print(f"WARNING: the EFFECTIVE cap is min(approval, config) = {min(hours, cap):g} h. Re-issue the approval "
              "to silence this.", file=out)
        print("!" * 72, file=out)


def scan_tree(root: Path, secrets_: Sequence[str], *, skip_dirs: Iterable[str] = ()) -> List[str]:
    """Relative paths under ``root`` whose bytes contain any secret, or whose name is an approval file. Content is
    never reported."""
    secrets_b = [s.encode("utf-8") for s in secrets_ if s]
    offenders: List[str] = []
    skip = set(skip_dirs)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in skip]
        for name in filenames:
            full = Path(dirpath) / name
            rel = full.relative_to(root).as_posix()
            if "gpu_approval" in name:
                offenders.append(rel + " (approval file name)")
                continue
            if secrets_b and _file_contains(full, secrets_b):
                offenders.append(rel + " (contains a secret)")
    return sorted(offenders)


def _file_contains(path: Path, needles: List[bytes]) -> bool:
    overlap = max(len(n) for n in needles) - 1
    tail = b""
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                return False
            buf = tail + chunk
            if any(n in buf for n in needles):
                return True
            tail = buf[-overlap:] if overlap > 0 else b""


def scan_archive(archive: Path, secrets_: Sequence[str]) -> List[str]:
    secrets_b = [s.encode("utf-8") for s in secrets_ if s]
    offenders: List[str] = []
    with tarfile.open(str(archive), "r:gz") as tf:
        for m in tf.getmembers():
            if "gpu_approval" in m.name or "/approval/" in f"/{m.name}" or m.name.endswith(".token"):
                offenders.append(m.name + " (approval/token file name)")
                continue
            if not m.isfile() or not secrets_b:
                continue
            fh = tf.extractfile(m)
            if fh is None:
                continue
            overlap = max(len(n) for n in secrets_b) - 1
            tail = b""
            hit = False
            while True:
                chunk = fh.read(1 << 20)
                if not chunk:
                    break
                buf = tail + chunk
                if any(n in buf for n in secrets_b):
                    hit = True
                    break
                tail = buf[-overlap:] if overlap > 0 else b""
            if hit:
                offenders.append(m.name + " (contains a secret)")
    return sorted(offenders)


def _secrets_from(approval_file: Optional[Path], env: Mapping[str, str]) -> List[str]:
    vals: List[str] = []
    if env.get(ENV_TOKEN):
        vals.append(env[ENV_TOKEN])
    if approval_file is not None and approval_file.exists():
        data = _read_json(approval_file) or {}
        if isinstance(data.get("token"), str) and len(data["token"]) >= 8:
            vals.append(data["token"])
    return [v for v in vals if len(v) >= 8]


# ----------------------------------------------------------------------------- CLI

def _cmd_cap(a: argparse.Namespace) -> int:
    try:
        print(f"{load_cap(Path(a.config)):g}")
        return EXIT_OK
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE


def _cmd_interactive(a: argparse.Namespace) -> int:
    try:
        return interactive_approve(config_path=Path(a.config), approval_file=Path(a.approval_file),
                                   run_id=a.run_id, mode=a.mode, gpu_name=a.gpu_name,
                                   gpu_total_mib=a.gpu_total_mib)
    except (OSError, ValueError) as exc:
        print(f"REFUSED: {exc}")
        return EXIT_REFUSED


def _cmd_non_interactive(a: argparse.Namespace) -> int:
    return non_interactive_check(config_path=Path(a.config), approval_file=Path(a.approval_file))


def _cmd_gate_check(a: argparse.Namespace) -> int:
    decision = gate_for_file(config_path=Path(a.config), approval_file=Path(a.approval_file))
    print(decision.as_text())
    return EXIT_OK if decision.approved else EXIT_REFUSED


def _cmd_exec(a: argparse.Namespace) -> int:
    cmd = list(a.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("usage: approval exec --approval-file F --config C -- <command...>", file=sys.stderr)
        return EXIT_USAGE
    approval_file = Path(a.approval_file)
    data = _read_json(approval_file)
    if data is None or not isinstance(data.get("token"), str):
        print("REFUSED: approval file missing or unreadable (value never shown).", file=sys.stderr)
        return EXIT_REFUSED
    env = dict(os.environ)
    decision = gate_for_file(config_path=Path(a.config), approval_file=approval_file, env=env)
    if not decision.approved:
        print(decision.as_text(), file=sys.stderr)
        return EXIT_REFUSED
    env[ENV_TOKEN] = data["token"]  # the same value the gate just compared
    env[ENV_APPROVAL_FILE] = str(approval_file.resolve())
    os.execvpe(cmd[0], cmd, env)  # never returns
    return EXIT_REFUSED  # pragma: no cover


def _cmd_scan(a: argparse.Namespace) -> int:
    env = dict(os.environ)
    approval = Path(a.approval_file) if a.approval_file else None
    secrets_ = _secrets_from(approval, env)
    if a.archive:
        offenders = scan_archive(Path(a.archive), secrets_)
    else:
        offenders = scan_tree(Path(a.root), secrets_, skip_dirs=a.skip or [])
    if offenders:
        print("SECRET SCAN: FAIL (names only, content never shown)")
        for o in offenders:
            print("  " + o)
        return 1
    print(f"SECRET SCAN: PASS (secrets checked: {len(secrets_)})")
    return EXIT_OK


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m openrealityview.release.approval")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("cap", help="print the effective config GPU-hour cap")
    p.add_argument("--config", required=True)
    p.set_defaults(func=_cmd_cap)

    p = sub.add_parser("interactive", help="typed-phrase approval; writes approval file only after the phrase")
    p.add_argument("--config", required=True)
    p.add_argument("--approval-file", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--mode", default="full")
    p.add_argument("--gpu-name", default="unknown")
    p.add_argument("--gpu-total-mib", type=float, default=None)
    p.set_defaults(func=_cmd_interactive)

    p = sub.add_parser("non-interactive-check", help="require an operator-made file and ORV_GPU_APPROVAL_TOKEN")
    p.add_argument("--config", required=True)
    p.add_argument("--approval-file", required=True)
    p.set_defaults(func=_cmd_non_interactive)

    p = sub.add_parser("gate-check", help="run the trainer's gate on the file (token from env or file)")
    p.add_argument("--config", required=True)
    p.add_argument("--approval-file", required=True)
    p.set_defaults(func=_cmd_gate_check)

    p = sub.add_parser("exec", help="gate-check, then run a GPU command with the token in its environment")
    p.add_argument("--config", required=True)
    p.add_argument("--approval-file", required=True)
    p.add_argument("command", nargs=argparse.REMAINDER)
    p.set_defaults(func=_cmd_exec)

    p = sub.add_parser("scan", help="scan a tree or results archive for the token and approval file names")
    p.add_argument("--root")
    p.add_argument("--archive")
    p.add_argument("--approval-file")
    p.add_argument("--skip", action="append")
    p.set_defaults(func=_cmd_scan)

    args = ap.parse_args(argv)
    if args.cmd == "scan" and not (args.root or args.archive):
        ap.error("scan needs --root or --archive")
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
