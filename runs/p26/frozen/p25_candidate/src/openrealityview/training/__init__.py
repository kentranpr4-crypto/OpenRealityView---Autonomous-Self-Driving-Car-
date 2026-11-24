"""Training package: GPU-gated entry points, analytic budgets, metrics and losses.

Nothing in this package imports torch at import time. ``train_bev`` and ``train_renderer`` refuse to
run without the approval gate (``gate.py``, docs/RUN_APPROVAL.md). ``budget.py`` and ``metrics.py`` are
pure NumPy/Python and usable now.
"""

__all__ = ["gate", "budget", "metrics", "losses", "train_bev", "train_renderer"]
