"""GATED entry point for the novel-view renderer training (P4 design). Refuses without explicit GPU approval.

    .venv/bin/python -m openrealityview.training.train_renderer --config configs/renderer.yaml --dry-run
    .venv/bin/python -m openrealityview.training.train_renderer --config configs/renderer.yaml   # refused, exit 3
    .venv/bin/python -m openrealityview.training.train_renderer --config configs/renderer.yaml --i-have-gpu-approval

Exit codes match train_bev: 0 dry-run | 2 usage | 3 AWAITING_GPU_APPROVAL | 4 not implemented | 5 no torch.
Flow-matching / mean-flow variants are NOT implemented (design only; configs/renderer.yaml flow_matching).
This module never imports torch or touches CUDA.
"""

from __future__ import annotations

import sys
from typing import Optional, Sequence

from .gate import run_gated_cli

DEFAULT_CONFIG = "configs/renderer.yaml"


def main(argv: Optional[Sequence[str]] = None) -> int:
    return run_gated_cli(
        argv,
        kind="renderer",
        scope="train_renderer",
        prog="openrealityview.training.train_renderer",
        default_config=DEFAULT_CONFIG,
        description="Gated novel-view renderer training (refused without explicit GPU approval).",
    )


if __name__ == "__main__":
    sys.exit(main())
