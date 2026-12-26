"""P6 closed-loop evaluation harness: policies, episode runner, metrics, GPU gate, GPU-hour pool and stage plan.

Import-light: nothing here imports ``metadrive`` or ``torch`` at module load. Simulator and model imports happen
inside the functions that need them (see ``harness.py``, ``policies.py``, ``scripts/p6_closed_loop_eval.py``).
"""

__all__: list = []
