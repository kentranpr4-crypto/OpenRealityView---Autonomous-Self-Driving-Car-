"""GPU approval gate shared by ``train_bev`` and ``train_renderer``.

Training is REFUSED (exit 3, status ``AWAITING_GPU_APPROVAL``) unless ALL of these hold:

1. the CLI flag ``--i-have-gpu-approval`` is present;
2. the environment variable ``ORV_GPU_APPROVAL_TOKEN`` is set, is not a placeholder, and has >= 16 chars;
3. the local, UNTRACKED approval file exists (default ``<repo>/.local/gpu_approval.json``, override with
   ``ORV_GPU_APPROVAL_FILE``) and is valid JSON with keys ``token``, ``scope``, ``config_sha256``,
   ``max_gpu_hours`` (> 0);
4. ``token`` in the file equals the environment token (constant-time comparison);
5. ``scope`` in the file equals the command's scope (``train_bev`` or ``train_renderer``);
6. ``config_sha256`` equals the SHA-256 of the config file actually used, so an approval cannot be
   reused for a silently edited config.

The gate never imports torch and never touches a GPU. A dry-run never needs the gate to pass.
Token values are never printed; only reasons are.
"""

from __future__ import annotations

import hashlib
import hmac
import importlib.util
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import yaml

__all__ = [
    "STATUS_AWAITING",
    "STATUS_APPROVED",
    "ENV_TOKEN",
    "ENV_APPROVAL_FILE",
    "FLAG",
    "REPO_ROOT",
    "DEFAULT_APPROVAL_FILE",
    "GateDecision",
    "sha256_file",
    "load_yaml",
    "resolve_path",
    "check_gpu_approval",
    "run_gated_cli",
    "read_approval_record",
    "is_template_token",
]

STATUS_AWAITING = "AWAITING_GPU_APPROVAL"
STATUS_APPROVED = "GPU_APPROVED_NOT_LAUNCHED"
ENV_TOKEN = "ORV_GPU_APPROVAL_TOKEN"
ENV_APPROVAL_FILE = "ORV_GPU_APPROVAL_FILE"
FLAG = "--i-have-gpu-approval"
MIN_TOKEN_LEN = 16
PLACEHOLDER_TOKENS = frozenset({"", "replace_me", "changeme", "todo", "token", "your_token_here"})
#: Template tokens copied from documentation (e.g. "<USER_FILLS_<=16_CHARS>"): never a real approval token.
_TEMPLATE_PREFIXES = ("USER_FILLS", "<USER")


def is_template_token(token: str) -> bool:
    """True if the token looks like a copied template: contains '<' or '>', any whitespace, or starts with a
    template prefix (case-insensitive). Real tokens are random strings without these properties."""
    t = str(token)
    if any(ch in t for ch in "<>") or any(ch.isspace() for ch in t):
        return True
    return t.upper().startswith(tuple(p.upper() for p in _TEMPLATE_PREFIXES))

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_APPROVAL_FILE = REPO_ROOT / ".local" / "gpu_approval.json"

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_REFUSED = 3
EXIT_NOT_IMPLEMENTED = 4
EXIT_NO_TORCH = 5


@dataclass(frozen=True)
class GateDecision:
    approved: bool
    status: str
    scope: str
    config_path: str
    config_sha256: str
    reasons: tuple = field(default_factory=tuple)

    def as_text(self) -> str:
        lines = [f"status: {self.status}", f"scope: {self.scope}", f"config: {self.config_path}",
                 f"config_sha256: {self.config_sha256}"]
        if self.reasons:
            lines.append("refused because:")
            lines += [f"  - {r}" for r in self.reasons]
        return "\n".join(lines)


def sha256_file(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def load_yaml(path: Union[str, Path]) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return data


def resolve_path(p: Union[str, Path]) -> Path:
    """Resolve relative paths against the current directory first, then the repository root."""
    path = Path(p)
    if path.is_absolute():
        return path
    if path.exists():
        return path.resolve()
    return (REPO_ROOT / path).resolve()


def _approval_file_path(approval_file: Optional[Union[str, Path]], env: Mapping[str, str]) -> Path:
    if approval_file is not None:
        return Path(approval_file)
    override = env.get(ENV_APPROVAL_FILE)
    return Path(override) if override else DEFAULT_APPROVAL_FILE


def read_approval_record(approval_file: Optional[Union[str, Path]] = None,
                         env: Optional[Mapping[str, str]] = None) -> Optional[Dict[str, Any]]:
    """Parsed approval file, or None if it is missing or not a JSON object.

    Call only AFTER :func:`check_gpu_approval` returned approved (it does not re-validate). Used by the GPU path
    to read ``max_gpu_hours``. The token is returned as part of the dict and must never be printed.
    """
    env = os.environ if env is None else env
    path = _approval_file_path(approval_file, env)
    if not path.exists():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None
    return parsed if isinstance(parsed, dict) else None


def check_gpu_approval(
    *,
    scope: str,
    config_path: Union[str, Path],
    flag_present: bool,
    env: Optional[Mapping[str, str]] = None,
    approval_file: Optional[Union[str, Path]] = None,
) -> GateDecision:
    """Evaluate every gate condition and report ALL failing reasons (never raises on refusal)."""
    env = os.environ if env is None else env
    cfg = Path(config_path)
    reasons: List[str] = []
    try:
        cfg_sha = sha256_file(cfg)
    except OSError as exc:
        reasons.append(f"config file unreadable: {exc.__class__.__name__}")
        cfg_sha = "unavailable"

    if not flag_present:
        reasons.append(f"CLI flag {FLAG} is missing")

    env_token = env.get(ENV_TOKEN, "")
    if not env_token:
        reasons.append(f"environment variable {ENV_TOKEN} is not set")
    elif (env_token.strip().lower() in PLACEHOLDER_TOKENS or len(env_token) < MIN_TOKEN_LEN
          or is_template_token(env_token)):
        reasons.append(f"environment variable {ENV_TOKEN} is a placeholder or shorter than {MIN_TOKEN_LEN} chars")

    path = _approval_file_path(approval_file, env)
    data: Optional[Dict[str, Any]] = None
    if not path.exists():
        reasons.append(f"approval file not found: {path} (see docs/RUN_APPROVAL.md)")
    else:
        try:
            parsed = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("not an object")
            data = parsed
        except (ValueError, OSError):
            reasons.append(f"approval file is not valid JSON: {path}")

    if data is not None:
        file_token = str(data.get("token", ""))
        if not file_token or len(file_token) < MIN_TOKEN_LEN:
            reasons.append("approval file token is missing or shorter than 16 chars")
        elif is_template_token(file_token):
            reasons.append("approval file token is a template placeholder (contains '<', '>' or whitespace, or "
                           "starts with USER_FILLS/<USER)")
        elif env_token and not hmac.compare_digest(env_token.encode(), file_token.encode()):
            reasons.append(f"{ENV_TOKEN} does not match the approval file token")
        if str(data.get("scope", "")) != scope:
            reasons.append(f"approval scope is {data.get('scope')!r}, command needs {scope!r}")
        if str(data.get("config_sha256", "")) != cfg_sha:
            reasons.append("approval config_sha256 does not match this config file "
                           "(approval was issued for a different config version)")
        try:
            hours = float(data.get("max_gpu_hours", 0))
            if not hours > 0:
                raise ValueError
        except (TypeError, ValueError):
            reasons.append("approval file max_gpu_hours must be a positive number")

    approved = not reasons
    return GateDecision(
        approved=approved,
        status=STATUS_APPROVED if approved else STATUS_AWAITING,
        scope=scope,
        config_path=str(cfg),
        config_sha256=cfg_sha,
        reasons=tuple(reasons),
    )


def _budget_text(kind: str, cfg: Mapping[str, Any], renderer_cfg: Optional[Mapping[str, Any]]) -> str:
    # Imported here so the gate module itself stays light.
    from .budget import build_report, format_report

    return format_report(build_report(kind, cfg, renderer_cfg))


def run_gated_cli(argv: Optional[Sequence[str]], *, kind: str, scope: str, prog: str,
                  default_config: str, description: str) -> int:
    """Shared entry point. ``kind`` is ``bev`` or ``renderer``. Returns a process exit code.

    Order: parse -> load config -> dry-run (no gate needed) -> gate -> (approved only) torch check ->
    training loop. The training loop is NOT implemented in this work package, so an approved run stops
    with EXIT_NOT_IMPLEMENTED after the checks. No CUDA API is called from this module.
    """
    import argparse

    parser = argparse.ArgumentParser(prog=prog, description=description)
    parser.add_argument("--config", default=default_config, help="YAML config (default: %(default)s)")
    parser.add_argument(FLAG, dest="gpu_approval", action="store_true",
                        help="assert that the user approved GPU use (ALSO requires the token file and env var)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print resolved config, analytic parameter counts and budget; exit 0; no training")
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:  # argparse usage error
        return EXIT_USAGE if exc.code not in (0, None) else 0

    cfg_path = resolve_path(args.config)
    if not cfg_path.exists():
        print(f"error: config not found: {args.config}", file=sys.stderr)
        return EXIT_USAGE
    cfg = load_yaml(cfg_path)
    # For kind="renderer" the --config file IS the renderer config (budget and training fields).
    renderer_cfg = cfg if kind == "renderer" else None

    if args.dry_run:
        decision = check_gpu_approval(scope=scope, config_path=cfg_path, flag_present=args.gpu_approval)
        print("DRY_RUN (no training, no GPU, torch not imported)")
        print(f"config: {cfg_path}")
        print(f"config_sha256: {decision.config_sha256}")
        print("resolved config:")
        print(yaml.safe_dump(cfg, sort_keys=False, default_flow_style=None).rstrip())
        print("gate (informational for dry-run):")
        print(f"  status: {STATUS_AWAITING if not decision.approved else STATUS_APPROVED}")
        for r in decision.reasons:
            print(f"  - {r}")
        print(_budget_text(kind, cfg, renderer_cfg))
        return EXIT_OK

    decision = check_gpu_approval(scope=scope, config_path=cfg_path, flag_present=args.gpu_approval)
    if not decision.approved:
        print(decision.as_text())
        print("No training was started. See docs/RUN_APPROVAL.md for the approval checklist.")
        return EXIT_REFUSED

    print(f"gate: {STATUS_APPROVED} (scope={scope}, config_sha256={decision.config_sha256[:12]}...)")
    if importlib.util.find_spec("torch") is None:
        print("error: torch is not installed. Installing torch (CPU or CUDA wheel) is a separate approval item "
              "(size > 50 MB). Nothing was launched.")
        return EXIT_NO_TORCH
    print("status: NOT_IMPLEMENTED. The training loop depends on an exported teacher dataset (P1 exporter) and "
          "is not part of this work package. Nothing was launched.")
    return EXIT_NOT_IMPLEMENTED
