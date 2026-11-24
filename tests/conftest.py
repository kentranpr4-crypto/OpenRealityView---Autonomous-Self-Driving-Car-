"""Shared fixtures for the OpenRealityView foundation tests.

All tests are CPU-only, use no network, and need no GPU or CARLA.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CAMERAS_YAML = REPO_ROOT / "configs" / "cameras_6.yaml"
BEV_YAML = REPO_ROOT / "configs" / "bev.yaml"


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def rig():
    """The validated six-camera rig loaded from configs/cameras_6.yaml."""
    from openrealityview.geometry import load_rig

    return load_rig(CAMERAS_YAML)


@pytest.fixture(scope="session")
def rig_yaml_dict() -> dict:
    """Raw parsed YAML of the rig, used to build corrupted variants."""
    with CAMERAS_YAML.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@pytest.fixture
def rig_dict_copy(rig_yaml_dict) -> dict:
    """A fresh deep copy of the rig YAML dict that a test may mutate."""
    return copy.deepcopy(rig_yaml_dict)


@pytest.fixture(scope="session")
def bev_spec():
    """BevGridSpec from configs/bev.yaml (0.25 m cells, X [-30, 30], Y [-20, 20])."""
    from openrealityview.geometry import BevGridSpec

    return BevGridSpec.from_yaml(BEV_YAML)


@pytest.fixture
def rng() -> np.random.Generator:
    """Deterministic RNG; every test gets the same stream for reproducibility."""
    return np.random.default_rng(20260223)


@pytest.fixture(scope="session")
def ego_pose() -> np.ndarray:
    """A non-trivial ego pose: translation plus yaw, used across geometry tests (world <- ego)."""
    from openrealityview.geometry import pose_from_ypr

    return pose_from_ypr([120.0, -35.0, 0.0], 0.6, 0.0, 0.0)
