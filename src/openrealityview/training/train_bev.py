"""P3 LSS-BEV entry point: dry-run, CPU smoke (no approval) and the GATED GPU path.

    .venv/bin/python -m openrealityview.training.train_bev --config configs/train_bev.yaml --dry-run          # exit 0
    .venv/bin/python -m openrealityview.training.train_bev --config configs/train_bev.yaml                    # refused, exit 3
    .venv/bin/python -m openrealityview.training.train_bev --config configs/p3_cpu_smoke.yaml \
        --cpu-smoke --out runs/p3g0/cpu_smoke/<run>                                                      # CPU only
    .venv/bin/python -m openrealityview.training.train_bev --config configs/p3_pilot.yaml \
        --i-have-gpu-approval --device cuda --out runs/<pilot_run>                                       # gated GPU

The full 10-epoch release run (mode gpu_full) is NOT started here: use p3_release_run (see that module).

Exit codes: 0 ok | 2 usage/config | 3 refused (gate or policy) | 4 legacy placeholder approved (train_bev.yaml; never
trained) | 5 torch missing, or GPU approved but CUDA unavailable (never a silent CPU fallback) | 6 CUDA OOM |
7 non-finite loss or gradient | 8 budget stop (wall-clock, max_gpu_hours, max_vram_gb). Full table in p3_trainer.py.

This module never imports torch and never mentions CUDA; the training code lives in ``p3_trainer`` and is imported
only on the new paths. The dry-run and the refusal path are unchanged (tests/test_training_gate.py).
See docs/RUN_APPROVAL.md and docs/P3_GPU_APPROVAL.md.
"""

from __future__ import annotations

import argparse
import sys
from typing import Any, Optional, Sequence

from .gate import EXIT_OK, check_gpu_approval, resolve_path, run_gated_cli

DEFAULT_CONFIG = "configs/train_bev.yaml"
EXIT_USAGE = 2
EXIT_NOT_IMPLEMENTED = 4
PROG = "openrealityview.training.train_bev"
DESCRIPTION = "Gated LSS-BEV training (refused without explicit GPU approval). CPU smoke: --cpu-smoke."


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=PROG, description=DESCRIPTION)
    p.add_argument("--config", default=DEFAULT_CONFIG, help="YAML config (default: %(default)s)")
    p.add_argument("--i-have-gpu-approval", dest="gpu_approval", action="store_true",
                   help="assert GPU approval (ALSO requires the token, approval file and matching config hash)")
    p.add_argument("--dry-run", action="store_true", help="print config and budget; exit 0; no training")
    p.add_argument("--cpu-smoke", action="store_true", help="CPU-only plumbing run (mode: cpu_smoke config)")
    p.add_argument("--out", help="run output directory (required for --cpu-smoke and the GPU path)")
    p.add_argument("--resume", help="checkpoint to resume from (deterministic resume; see p3_checkpoint)")
    p.add_argument("--max-steps", type=int, help="cap on optimizer steps (cpu_smoke caps apply)")
    p.add_argument("--device", choices=["cpu", "cuda"], help="cpu for --cpu-smoke; cuda for the GPU path")
    p.add_argument("--force-resume", action="store_true",
                   help="resume even if the config, dataset or code-tree hash differs (recorded in the manifest)")
    return p


def _read_mode(path: Any) -> Optional[str]:
    import yaml

    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data.get("mode") if isinstance(data, dict) else None


def _legacy_argv(args: argparse.Namespace) -> list:
    out = ["--config", args.config]
    if args.gpu_approval:
        out.append("--i-have-gpu-approval")
    if args.dry_run:
        out.append("--dry-run")
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw = list(argv) if argv is not None else list(sys.argv[1:])
    try:
        args = build_parser().parse_args(raw)
    except SystemExit as exc:
        return EXIT_OK if exc.code in (0, None) else EXIT_USAGE

    new_flags = bool(args.cpu_smoke or args.out or args.resume or args.max_steps is not None
                     or args.device or args.force_resume)
    cfg_path = resolve_path(args.config)
    if args.dry_run:
        if new_flags:
            print("usage: --dry-run takes no run flags (--cpu-smoke, --out, --resume, --device ...)")
            return EXIT_USAGE
        return _legacy(args)
    if not cfg_path.exists():
        return _legacy(args)                       # legacy message and exit 2
    mode = _read_mode(cfg_path)
    if mode == "gpu_full":
        print("usage: configs/p3_full.yaml (mode gpu_full) runs only through "
              "'python -m openrealityview.training.p3_release_run' (stages smoke / train / evaluate / status). "
              "Nothing was started.")
        return EXIT_USAGE

    if args.cpu_smoke:
        from .p3_trainer import run_cli            # imported only on the new paths

        return run_cli(cfg_path=cfg_path, args=args, argv=raw)
    if mode == "gpu_pilot" and args.gpu_approval:
        from .p3_trainer import run_cli

        return run_cli(cfg_path=cfg_path, args=args, argv=raw)
    if new_flags and mode != "gpu_pilot":
        print(f"usage: run flags need --cpu-smoke (mode: cpu_smoke) or a gpu_pilot config with "
              f"--i-have-gpu-approval; this config has mode {mode!r}. Nothing was started.")
        return EXIT_USAGE
    if mode is None and args.gpu_approval:
        decision = check_gpu_approval(scope="train_bev", config_path=cfg_path, flag_present=True)
        if decision.approved:
            print("status: NOT_IMPLEMENTED for this config. configs/train_bev.yaml is the legacy placeholder "
                  "(no data, no mode). The approved pilot is configs/p3_pilot.yaml (mode: gpu_pilot). "
                  "Nothing was launched.")
            return EXIT_NOT_IMPLEMENTED
    if mode == "gpu_pilot" and not args.gpu_approval:
        return _legacy(args)                       # refused (exit 3) by the gate
    return _legacy(args)


def _legacy(args: argparse.Namespace) -> int:
    return run_gated_cli(_legacy_argv(args), kind="bev", scope="train_bev", prog=PROG,
                         default_config=DEFAULT_CONFIG, description=DESCRIPTION)


if __name__ == "__main__":
    sys.exit(main())
