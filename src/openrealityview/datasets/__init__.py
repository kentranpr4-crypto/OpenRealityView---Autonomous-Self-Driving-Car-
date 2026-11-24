"""Dataset contracts.

``schema`` defines the inference-side contract (``InferenceFrame`` and calibration/timing models).
``oracle_schema`` defines ORACLE / teacher / evaluation targets, which the inference path must never read.
"""

# Added by Work Package B (datasets). The inference reader is exported here; the ORACLE loader
# (oracle_loader.py) is intentionally NOT re-exported so that importing the package never loads
# oracle/teacher code into a camera-only process.
from .replay import ReplayInferenceLoader, ReplayCursor, ForbiddenInferencePathError  # noqa: E402,F401
