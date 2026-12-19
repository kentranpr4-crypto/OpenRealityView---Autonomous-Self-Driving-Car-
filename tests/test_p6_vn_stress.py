"""P6 Vietnam-style stress test (evaluation only): configs, env fields, traffic profile and the motorbike proxies."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]


def _y(name):
    return yaml.safe_load((REPO / "configs" / name).read_text(encoding="utf-8"))


def test_vn_metadrive_config_equals_the_collection_config_plus_one_eval_split():
    base, vn = _y("p6_metadrive.yaml"), _y("p6_metadrive_vn.yaml")
    assert {k: v for k, v in base.items() if k != "splits"} == {k: v for k, v in vn.items() if k != "splits"}
    extra = {k: v for k, v in vn["splits"].items() if k not in base["splits"]}
    assert {k: vn["splits"][k] for k in base["splits"]} == base["splits"]
    assert list(extra) == ["test_vn_stress"]
    spec = extra["test_vn_stress"]
    assert spec["env"] == {"traffic_density": 0.3, "traffic_profile": "vn_aggressive", "motorbike_proxies": 8}
    lo, hi = spec["seeds"]
    for name, other in base["splits"].items():
        olo, ohi = other["seeds"]
        assert hi < olo or lo > ohi, name  # disjoint map seeds


def test_vn_eval_config_differs_only_in_the_metadrive_source():
    base, vn = _y("p6_eval.yaml"), _y("p6_eval_vn.yaml")
    assert vn["sources"]["metadrive"] == "configs/p6_metadrive_vn.yaml"
    vn["sources"]["metadrive"] = base["sources"]["metadrive"]
    assert vn == base


def test_eval_cli_accepts_the_vn_split_and_the_collector_config_does_not_have_it():
    assert "test_vn_stress" in (REPO / "scripts" / "p6_closed_loop_eval.py").read_text()
    assert "test_vn_stress" not in _y("p6_metadrive.yaml")["splits"]  # never collected as training data


def test_env_fields_default_off_and_are_validated():
    from openrealityview.sim.metadrive_env import P6EnvConfig

    c = P6EnvConfig(render=False)
    assert c.traffic_profile == "default" and c.motorbike_proxies == 0
    with pytest.raises(ValueError):
        P6EnvConfig(render=False, traffic_profile="chaos")
    with pytest.raises(ValueError):
        P6EnvConfig(render=False, motorbike_proxies=-1)


def test_traffic_profile_sets_and_restores_metadrive_idm_parameters():
    pytest.importorskip("metadrive")
    from metadrive.policy.idm_policy import IDMPolicy

    from openrealityview.sim import vn_stress

    before = {k: getattr(IDMPolicy, k) for k in vn_stress.VN_AGGRESSIVE_IDM}
    init_before = IDMPolicy.__init__
    try:
        vn_stress.apply_traffic_profile("vn_aggressive")
        vn_stress.apply_traffic_profile("vn_aggressive")  # idempotent
        assert vn_stress.traffic_profile_active()
        for k, v in vn_stress.VN_AGGRESSIVE_IDM.items():
            assert getattr(IDMPolicy, k) == v, k
        assert IDMPolicy.__init__ is not init_before
    finally:
        vn_stress.apply_traffic_profile("default")
    assert not vn_stress.traffic_profile_active()
    assert {k: getattr(IDMPolicy, k) for k in vn_stress.VN_AGGRESSIVE_IDM} == before
    assert IDMPolicy.__init__ is init_before
    with pytest.raises(ValueError):
        vn_stress.apply_traffic_profile("chaos")


@pytest.mark.slow
def test_physics_episode_with_proxies_runs_and_proxies_never_start_next_to_the_ego():
    pytest.importorskip("metadrive")
    import numpy as np

    from openrealityview.sim.metadrive_env import P6MetaDriveEnv

    cfg = _y("p6_metadrive_vn.yaml")
    env_cfg = dict(cfg["env"])
    env_cfg.update(cfg["splits"]["test_vn_stress"]["env"])
    env_cfg.update(render=False, max_steps=30)
    env = P6MetaDriveEnv(env_cfg)
    try:
        for seed in (3000, 3001):
            env.reset(seed)
            ego = env._md.agent
            sw = env._swarm
            assert sw is not None and len(sw.bikes) == 8
            ego_s, ego_lat = sw._ego_coords()
            for b in sw.bikes:
                assert not (-12.0 < b.s - ego_s < 8.0 and abs(b.lat - ego_lat) < 3.0)
            done, info = False, {}
            while not done:
                _, _, done, info = env.step(env.expert_action())
            assert info["vn_stress"]["n_proxies"] == 8 and info["vn_stress"]["cut_ins"] >= 0
            assert isinstance(info["crash_motorbike_proxy"], bool)
            assert np.isfinite(ego.position).all()
    finally:
        env.close()
        from openrealityview.sim import vn_stress

        vn_stress.apply_traffic_profile("default")
