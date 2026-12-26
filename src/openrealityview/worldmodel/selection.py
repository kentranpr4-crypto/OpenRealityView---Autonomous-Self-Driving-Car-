"""Best-checkpoint selection and early stopping on a validation loss (lower is better). Pure python, no I/O.

``ValSelector.update(step, value)`` returns True when ``value`` improves the best value by more than ``min_delta`` (the
caller then writes the best checkpoint). ``should_stop()`` is True after ``patience`` consecutive evaluations without an
improvement; ``patience=0`` disables early stopping (selection still runs). ``state_dict``/``load_state_dict`` make the
selector survive ``--resume``.
"""

from __future__ import annotations

import math
from typing import Optional

__all__ = ["ValSelector"]


class ValSelector:
    def __init__(self, *, patience: int = 0, min_delta: float = 0.0) -> None:
        if patience < 0:
            raise ValueError("patience must be >= 0 (0 disables early stopping)")
        if min_delta < 0:
            raise ValueError("min_delta must be >= 0")
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best_value: Optional[float] = None
        self.best_step: Optional[int] = None
        self.evals_since_best = 0
        self.n_evals = 0

    def update(self, step: int, value: float) -> bool:
        v = float(value)
        if not math.isfinite(v):
            # a non-finite validation loss is never a best; it counts as a non-improving evaluation
            self.n_evals += 1
            self.evals_since_best += 1
            return False
        self.n_evals += 1
        if self.best_value is None or v < self.best_value - self.min_delta:
            self.best_value = v
            self.best_step = int(step)
            self.evals_since_best = 0
            return True
        self.evals_since_best += 1
        return False

    def should_stop(self) -> bool:
        return self.patience > 0 and self.evals_since_best >= self.patience

    def state_dict(self) -> dict:
        return {"patience": self.patience, "min_delta": self.min_delta, "best_value": self.best_value,
                "best_step": self.best_step, "evals_since_best": self.evals_since_best, "n_evals": self.n_evals}

    def load_state_dict(self, state: dict) -> None:
        self.best_value = state.get("best_value")
        self.best_step = state.get("best_step")
        self.evals_since_best = int(state.get("evals_since_best", 0))
        self.n_evals = int(state.get("n_evals", 0))
