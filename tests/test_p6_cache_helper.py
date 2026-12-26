"""Regression tests for the cache-test helper (tests/test_p6_cache_support.py).

Slice-3 root-cause fix: the slice-2 helper wrote ``grid[0,0,0] = frame_id % 250`` into the occupancy channel 0, which
``worldmodel.losses.downsample_bev_targets`` rejects (ch0 must be 0..2). Any training step that reads a helper scene's
targets failed; the other suites masked it. These tests pin the helper's targets as VALID and run the real trainer
compute on helper data WITHOUT rewriting the targets. Synthetic data only (no MetaDrive, no GPU).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_p6_cache_support import (  # noqa: E402
    FRAME_ID_BITS,
    frame_id_of_occupancy,
    occupancy_grid,
    random_feats,
    random_nav,
    write_cache,
    write_scene,
)

from openrealityview.worldmodel.data import P6WindowDataset  # noqa: E402
from openrealityview.worldmodel.losses import downsample_bev_targets  # noqa: E402
from openrealityview.worldmodel.trainer import DEFAULT_CONFIG, WorldModelSystem, _deep_merge  # noqa: E402


@pytest.mark.parametrize("fid", [0, 1, 2, 3, 249, 250, 4095, 2 ** FRAME_ID_BITS - 1])
def test_helper_targets_are_valid_occupancy_and_carry_the_frame_id(fid):
    grid = occupancy_grid(fid)
    assert grid.shape == (2, 240, 160) and grid.dtype == np.uint8
    assert int(grid[0].max()) <= 2 and int(grid[1].max()) <= 1  # the probe-target range check of losses.py
    cls, drv = downsample_bev_targets(torch.as_tensor(grid), factor=4)  # must not raise
    assert tuple(cls.shape) == (60, 40) and tuple(drv.shape) == (60, 40)
    assert frame_id_of_occupancy(grid) == fid


def test_frame_ids_that_do_not_fit_are_refused():
    with pytest.raises(ValueError):
        occupancy_grid(2 ** FRAME_ID_BITS)


def test_write_scene_writes_valid_targets_for_every_frame(tmp_path):
    data = tmp_path / "data"
    write_scene(data, "p6_train_v", "train", list(range(7)), executed=np.zeros((7, 2)), expert=np.zeros((7, 2)))
    for fid in range(7):
        with np.load(data / "scenes" / "p6_train_v" / "frames" / f"{fid:06d}" / "targets" / "occupancy.npz") as z:
            grid = z["grid"]
        assert int(grid[0].max()) <= 2 and int(grid[1].max()) <= 1
        assert frame_id_of_occupancy(grid) == fid


def test_trainer_compute_runs_on_helper_data_without_rewriting_targets(tmp_path):
    """The path that failed: window dataset (occupancy loaded) -> WorldModelSystem.compute with the probe on."""
    data = tmp_path / "data"
    ex = np.zeros((8, 2))
    write_scene(data, "p6_train_h", "train", list(range(8)), executed=ex, expert=ex,
                crash_vehicle=[0, 0, 0, 0, 0, 0, 0, 1])
    cache = write_cache(tmp_path / "cache", {"p6_train_h": dict(split="train", frame_ids=list(range(8)),
                                                               feats=random_feats(8, 32, 5), nav=random_nav(8, 5))})
    ds = P6WindowDataset(cache, data, "train", history=2, horizon=3, purpose="train", expected_enc_dim=32,
                         cost_label_horizon_k=5)
    cfg = _deep_merge(DEFAULT_CONFIG, {"encoder": {"name": "stub", "enc_dim": 32},
                                       "world_model": {"d": 32, "n_layers": 1, "n_heads": 2},
                                       "heads": {"hidden": 32, "nav_hidden": 8, "n_queries": 2},
                                       "probe": {"dq": 8}})
    system = WorldModelSystem(cfg, encoder=None)
    batch = {k: v.unsqueeze(0) for k, v in ds[0].items() if torch.is_tensor(v) and k not in ("scene_index", "start_row")}
    batch["feats"] = batch["feats"].float()
    out = system.compute(batch)
    assert torch.isfinite(out["total"]) and "probe_occ_ce" in out and "probe_drv_bce" in out
