"""Shared fixtures for the OpenRealityView foundation tests.

All tests are CPU-only, use no network, and need no GPU or CARLA.
"""

from __future__ import annotations

import copy
import json as _json
import os as _os
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CAMERAS_YAML = REPO_ROOT / "configs" / "cameras_6.yaml"
BEV_YAML = REPO_ROOT / "configs" / "bev.yaml"


@pytest.fixture(autouse=True)
def _restore_torch_threads():
    """Command-line entry points run inside a test set torch's thread count for the whole process, which changes the numbers of the
    tests that follow. Only when torch is already imported: a test must not import it for this."""
    import sys

    torch = sys.modules.get("torch")
    n = torch.get_num_threads() if torch is not None else None
    yield
    if n is not None and torch.get_num_threads() != n:
        torch.set_num_threads(n)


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


# ----------------------------------------------------------------------------------------------------------------------
# Data-presence markers (P3-G2). A test that needs local data it cannot get on a clean checkout is marked:
#   @pytest.mark.requires_p3_data                      -> the full P3 train+val scene set (18 scenes) under runs/p3g0
#   @pytest.mark.requires_local_artifacts("path", ...)  -> named files relative to the repo root (gitignored or local)
# When the data is absent the test is DESELECTED (never silently skipped) and listed in the terminal summary with the
# reason. Environment switches turn absence into a hard FAILURE instead (used by the release gate):
#   ORV_REQUIRE_P3_DATA=1          missing P3 scenes -> marked tests run and the session fails
#   ORV_REQUIRE_LOCAL_ARTIFACTS=1  missing local artifacts -> marked tests run and the session fails
# No test logic is changed; the markers only decide whether the test is collected.
# ----------------------------------------------------------------------------------------------------------------------
_P3_MANIFEST = REPO_ROOT / "runs" / "p3g0" / "splits" / "P3_SPLIT_MANIFEST.json"
_P3_REQUIRED_SPLITS = ("p3_train", "p3_val")
_marker_cache: dict = {}


def _p3_data_missing() -> list:
    """Missing P3 scene directories (empty list = the whole train+val set is present). Cached per session."""
    if "p3" in _marker_cache:
        return _marker_cache["p3"]
    missing: list = []
    if not _P3_MANIFEST.is_file():
        missing.append("runs/p3g0/splits/P3_SPLIT_MANIFEST.json absent")
    else:
        try:
            man = _json.loads(_P3_MANIFEST.read_text(encoding="utf-8"))
            for split in _P3_REQUIRED_SPLITS:
                entry = (man.get("splits") or {}).get(split)
                if entry is None:
                    missing.append(f"{split} missing from the manifest")
                    continue
                for sc in entry.get("scenes", []):
                    meta = REPO_ROOT / entry["dataset_dir"] / "scenes" / sc["scene_id"] / "metadata.json"
                    if not meta.is_file():
                        missing.append(f"{entry['dataset_dir']}/scenes/{sc['scene_id']}")
        except (ValueError, OSError, KeyError) as exc:
            missing.append(f"manifest unreadable: {exc}")
    _marker_cache["p3"] = missing
    return missing


def _local_missing(paths) -> list:
    return [p for p in paths if not (REPO_ROOT / p).exists()]


def pytest_collection_modifyitems(config, items):
    strict_p3 = _os.environ.get("ORV_REQUIRE_P3_DATA") == "1"
    strict_local = _os.environ.get("ORV_REQUIRE_LOCAL_ARTIFACTS") == "1"
    keep, deselected, strict_hits = [], [], []
    p3_missing = None
    for item in items:
        reasons = []
        if item.get_closest_marker("requires_p3_data") is not None:
            p3_missing = _p3_data_missing() if p3_missing is None else p3_missing
            if p3_missing:
                head = f"P3 data absent ({len(p3_missing)} path(s), first: {p3_missing[0]})"
                if strict_p3:
                    strict_hits.append(f"{item.nodeid}: {head}")
                else:
                    reasons.append(head)
        marker = item.get_closest_marker("requires_local_artifacts")
        if marker is not None:
            miss = _local_missing(marker.args)
            if miss:
                head = "local artifact absent: " + ", ".join(miss)
                if strict_local:
                    strict_hits.append(f"{item.nodeid}: {head}")
                else:
                    reasons.append(head)
        if reasons:
            deselected.append((item, "; ".join(reasons)))
        else:
            keep.append(item)
    if deselected:
        items[:] = keep
        config.hook.pytest_deselected(items=[d[0] for d in deselected])
    # accumulate (never overwrite) so a second loading of this hook cannot erase the first report
    config._orv_deselected = getattr(config, "_orv_deselected", []) + [(d[0].nodeid, d[1]) for d in deselected]
    config._orv_strict_hits = getattr(config, "_orv_strict_hits", []) + strict_hits


def pytest_sessionfinish(session, exitstatus):
    # Hard failure, not a deselection, when the release gate demands the artifacts and they are absent.
    if getattr(session.config, "_orv_strict_hits", None):
        session.exitstatus = 1


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    if getattr(config, "_orv_reported", False):  # print the report once, even if this module is loaded twice
        return
    config._orv_reported = True
    tr = terminalreporter
    rows = getattr(config, "_orv_deselected", [])
    hits = getattr(config, "_orv_strict_hits", [])
    tr.section("requires_p3_data / requires_local_artifacts: DESELECTED tests (artifact absent, NOT skipped)")
    if not rows:
        tr.write_line("none: every marked test ran (all marked artifacts are present)")
    for nodeid, reason in rows:
        tr.write_line(f"DESELECTED {nodeid}")
        tr.write_line(f"    reason: {reason}")
    if rows:
        tr.write_line(f"{len(rows)} test(s) deselected; the remaining tests ran normally.")
    if hits:
        tr.section("ORV_REQUIRE_* set and artifacts absent: HARD FAILURE")
        for line in hits:
            tr.write_line(f"FAILURE {line}")
