"""P6 env: MetaDrive's on_continuous_line_done is configurable, recorded, and off in the collection config."""

from __future__ import annotations

from pathlib import Path

import yaml

from openrealityview.sim.metadrive_env import P6EnvConfig

REPO = Path(__file__).resolve().parents[1]


def test_default_matches_metadrive_and_the_p6v2_data():
    assert P6EnvConfig().on_continuous_line_done is True


def test_collection_config_turns_line_termination_off():
    env = yaml.safe_load((REPO / "configs" / "p6_metadrive.yaml").read_text())["env"]
    assert P6EnvConfig.from_mapping(env).on_continuous_line_done is False


def test_flag_is_passed_to_metadrive_and_recorded_in_the_collection_summary():
    src = (REPO / "src" / "openrealityview" / "sim" / "metadrive_env.py").read_text()
    assert "on_continuous_line_done=bool(self.cfg.on_continuous_line_done)" in src
    collect = (REPO / "scripts" / "p6_collect_metadrive.py").read_text()
    assert '"on_continuous_line_done")}' in collect


def test_train_split_covers_one_thousand_maps_without_overlapping_val_or_test():
    splits = yaml.safe_load((REPO / "configs" / "p6_metadrive.yaml").read_text())["splits"]
    train, val, test = (splits[k]["seeds"] for k in ("train", "val", "test_heldout"))
    assert train == [0, 999]
    assert train[1] < val[0] and val[1] < test[0]
