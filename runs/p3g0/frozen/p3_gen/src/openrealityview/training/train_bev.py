"""GATED entry point for the LSS-BEV training (P3). Refuses to train without explicit GPU approval.

    .venv/bin/python -m openrealityview.training.train_bev --config configs/train_bev.yaml --dry-run
    .venv/bin/python -m openrealityview.training.train_bev --config configs/train_bev.yaml   # refused, exit 3
    .venv/bin/python -m openrealityview.training.train_bev --config configs/train_bev.yaml --i-have-gpu-approval

Exit codes: 0 dry-run ok | 2 usage/config error | 3 AWAITING_GPU_APPROVAL (refused) |
4 approved but training loop not implemented in this package | 5 approved but torch missing.
See docs/RUN_APPROVAL.md. This module never imports torch or touches CUDA.
"""

from __future__ import annotations

import sys
from typing import Optional, Sequence

from .gate import EXIT_OK, run_gated_cli

DEFAULT_CONFIG = "configs/train_bev.yaml"


def main(argv: Optional[Sequence[str]] = None) -> int:
    return run_gated_cli(
        argv,
        kind="bev",
        scope="train_bev",
        prog="openrealityview.training.train_bev",
        default_config=DEFAULT_CONFIG,
        description="Gated LSS-BEV training (refused without explicit GPU approval).",
    )


if __name__ == "__main__":
    sys.exit(main())
