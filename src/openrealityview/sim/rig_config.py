"""Six-camera rig for the P6 simulator, loaded from the ORV YAML. Pure Python (no simulator import).

``configs/cameras_6.yaml`` is the single source of the extrinsics and horizontal FOVs. This module only rescales
the image size (640 x 360 -> 256 x 144 is an exact 0.4 scale; the horizontal FOV is kept, so ``fx`` scales with W).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml

from ..geometry.calibration import RigParams, rig_from_dict

__all__ = ["REPO_ROOT", "DEFAULT_RIG_YAML", "load_p6_rig", "camera_sensor_name"]

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RIG_YAML = REPO_ROOT / "configs" / "cameras_6.yaml"


def load_p6_rig(rig_yaml: Optional[Path] = None, width: int = 256, height: int = 144) -> RigParams:
    """Load ``configs/cameras_6.yaml`` and set every camera to ``width x height`` at the same horizontal FOV.

    Extrinsics come unchanged from the YAML (``mount`` -> ``T_ego_cam`` via ``geometry.calibration``).
    Intrinsics: ``fx = fy = (W/2) / tan(fov_h/2)``, ``cx = (W-1)/2``, ``cy = (H-1)/2`` (ORV pixel-centre convention).
    """
    path = Path(rig_yaml) if rig_yaml is not None else DEFAULT_RIG_YAML
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    for cam in data["cameras"]:
        cam["width"] = int(width)
        cam["height"] = int(height)
    return rig_from_dict(data, validate=True)


def camera_sensor_name(cam_name: str) -> str:
    """MetaDrive engine sensor id for an ORV camera name (``front`` -> ``p6cam_front``)."""
    return f"p6cam_{cam_name}"
