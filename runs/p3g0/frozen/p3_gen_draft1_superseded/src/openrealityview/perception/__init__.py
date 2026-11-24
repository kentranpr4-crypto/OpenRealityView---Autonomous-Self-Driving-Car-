"""Perception package: camera-only CAMERA_GEOMETRY pipeline.

``pipeline`` and the default estimators import no oracle code. ``oracle_ablation`` is a separate
module and must be imported explicitly by evaluation or debug code only. See contracts.py for the
interface (owned by the Lead).
"""

from .contracts import BEV_LAYERS, CONTRACT_VERSION, DepthEstimator, PerceptionOutput, PointCloud, Track
from .depth import GroundContactDepthEstimator, stixel_depth
from .pipeline import PIPELINE_DEFAULTS, CameraGeometryPipeline, rig_params_from_frame
from .segmentation import (
    LABEL_NAMES,
    LABEL_OBSTACLE,
    LABEL_OTHER_GROUND,
    LABEL_ROAD,
    LABEL_SKY,
    LABEL_UNKNOWN,
    GroundGeometry,
    GroundSegmenter,
)

__all__ = [
    "BEV_LAYERS",
    "CONTRACT_VERSION",
    "DepthEstimator",
    "PerceptionOutput",
    "PointCloud",
    "Track",
    "GroundContactDepthEstimator",
    "stixel_depth",
    "PIPELINE_DEFAULTS",
    "CameraGeometryPipeline",
    "rig_params_from_frame",
    "GroundGeometry",
    "GroundSegmenter",
    "LABEL_NAMES",
    "LABEL_ROAD",
    "LABEL_OTHER_GROUND",
    "LABEL_OBSTACLE",
    "LABEL_SKY",
    "LABEL_UNKNOWN",
]
