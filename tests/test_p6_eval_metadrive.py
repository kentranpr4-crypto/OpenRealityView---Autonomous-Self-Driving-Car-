"""One real MetaDrive episode through the closed-loop harness: expert (PRIVILEGED reference), render=False. Slow."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("metadrive")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from openrealityview.closed_loop.config import env_config_for, load_splits, load_yaml  # noqa: E402
from openrealityview.closed_loop.harness import episode_path, load_episodes, make_meta, run_suite  # noqa: E402
from openrealityview.closed_loop.policies import build_policy  # noqa: E402


@pytest.mark.slow
def test_expert_episode_on_a_val_map_without_rendering(tmp_path):
    metadrive_cfg = REPO / "configs" / "p6_metadrive.yaml"
    splits = load_splits(metadrive_cfg)
    env_cfg = env_config_for(load_yaml(metadrive_cfg), splits, "val", max_steps=30, render=False)
    policy, info = build_policy("expert", checkpoint=None)
    meta = make_meta(label="EXPERT_PRIVILEGED_REFERENCE", policy_info=info, policy_name="expert", split="val",
                     env_config=env_cfg, max_steps=30, render=False, wm_profile=None, max_wall_s=120.0,
                     repo_root=REPO)

    from openrealityview.sim.metadrive_env import P6MetaDriveEnv

    stats = run_suite(env_factory=lambda: P6MetaDriveEnv(env_cfg), policy=policy, seeds=[1000], split="val",
                      out_dir=tmp_path, max_steps=30, meta=meta, log=lambda m: None)
    assert stats["ran"] == 1
    rec = json.loads(episode_path(tmp_path, "val", 1000, "expert").read_text(encoding="utf-8"))
    assert rec["label"] == "EXPERT_PRIVILEGED_REFERENCE"
    assert rec["privileged"] is True and rec["uses_images"] is False and rec["render"] is False
    assert rec["termination"] in ("arrive_dest", "crash_vehicle", "crash_object", "out_of_road", "max_steps")
    assert rec["steps"] >= 1 and len(rec["latency_ms"]) == rec["steps"]
    assert 0.0 <= rec["route_completion"] <= 1.0
    assert rec["error"] is None
    assert len(load_episodes(tmp_path)) == 1
