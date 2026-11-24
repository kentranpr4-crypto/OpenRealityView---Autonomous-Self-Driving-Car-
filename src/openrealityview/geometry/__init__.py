"""Pure-function geometry library: frames, calibration, projection, IPM, warp, z-buffer.

Import style for other packages::

    import openrealityview.geometry as g
    rig = g.load_rig("configs/cameras_6.yaml")

No pose in this package is hardcoded; all camera poses come from calibration files.
See ``frames.py`` for the naming convention ``T_a_b`` (maps points in frame b to frame a).
"""

from .calibration import (
    ALLOWED_CAMERA_NAMES,
    OPTIONAL_CAMERA_NAMES,
    REQUIRED_CAMERA_NAMES,
    CalibrationError,
    CameraConfig,
    CameraParams,
    DistortionConfig,
    MountConfig,
    RigConfig,
    RigParams,
    build_camera,
    check_camera,
    check_rig,
    load_rig,
    mount_to_T_ego_cam,
    rig_from_config,
    rig_from_dict,
    validate_rig,
)
from .frames import (
    AXIS_CONVENTION,
    EGO_AXES,
    OPTICAL_AXES,
    ORTHO_TOL,
    R_BODY_OPTICAL,
    T_BODY_OPTICAL,
    check_se3,
    compose,
    heading_of,
    invert,
    is_rotation,
    is_se3,
    look_at_pose,
    make_T,
    pose_from_ypr,
    rot_x,
    rot_y,
    rot_z,
    rotation_error,
    rotation_from_ypr,
    rotation_of,
    translation_of,
    transform_points,
    transform_vectors,
    ypr_from_rotation,
)
from .ipm import (
    FLAT_ROAD_ASSUMPTION,
    BevCoverage,
    GroundHits,
    bev_coverage,
    ground_points_from_pixels,
    ipm_sample_image,
)
from .projection import (
    Projection,
    K_from_fov,
    chain_pixels_to_virtual,
    chase_camera_pose,
    camera_pixels_to_frame,
    frame_points_to_pixels,
    make_K,
    pixel_grid,
    project,
    project_distorted,
    undistort_pixels,
    unproject,
    unproject_depth_map,
)
from .warp import BevGridSpec, relative_ego_transform, transform_points_between_egos, warp_bev
from .zbuffer import ZBufferResult, splat_points

__all__ = [
    # frames
    "AXIS_CONVENTION", "EGO_AXES", "OPTICAL_AXES", "ORTHO_TOL", "R_BODY_OPTICAL", "T_BODY_OPTICAL",
    "rot_x", "rot_y", "rot_z", "rotation_from_ypr", "ypr_from_rotation", "make_T", "pose_from_ypr",
    "rotation_of", "translation_of", "rotation_error", "is_rotation", "is_se3", "check_se3",
    "invert", "compose", "transform_points", "transform_vectors", "heading_of", "look_at_pose",
    # calibration
    "ALLOWED_CAMERA_NAMES", "REQUIRED_CAMERA_NAMES", "OPTIONAL_CAMERA_NAMES", "CalibrationError",
    "DistortionConfig", "MountConfig", "CameraConfig", "RigConfig", "CameraParams", "RigParams",
    "build_camera", "rig_from_config", "rig_from_dict", "load_rig", "mount_to_T_ego_cam",
    "check_camera", "check_rig", "validate_rig",
    # projection
    "Projection", "K_from_fov", "make_K", "pixel_grid", "unproject", "unproject_depth_map", "project",
    "project_distorted", "undistort_pixels", "camera_pixels_to_frame", "frame_points_to_pixels",
    "chain_pixels_to_virtual", "chase_camera_pose",
    # ipm
    "FLAT_ROAD_ASSUMPTION", "GroundHits", "BevCoverage", "ground_points_from_pixels", "bev_coverage",
    "ipm_sample_image",
    # warp
    "BevGridSpec", "relative_ego_transform", "transform_points_between_egos", "warp_bev",
    # zbuffer
    "ZBufferResult", "splat_points",
]
