"""P6 closed-loop simulator adapters (MetaDrive) and the dataset collection helpers.

Import-light: this package does NOT import ``metadrive`` or ``panda3d``. Pure-numpy helpers live in
``conventions``, ``occupancy``, ``expert`` (sampler) and ``types``. Simulator-backed modules are
``metadrive_rig`` and ``metadrive_env`` and are imported lazily by the collector and the tests
(``pytest.importorskip("metadrive")``).

Oracle note: observations (``types.P6Observation``) are inference-safe; supervision
(``types.P6Supervision``) is oracle data for training and evaluation only.
"""

__all__: list = []
