"""P6 world model v2: held nav, terminal-absorbing windows, incident sampling, cost-head committee, latent behaviour
prior, and the planner terms that use them. CPU, tiny dims, synthetic data. Everything is off in the p6run1 profiles."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from openrealityview.worldmodel import introspect  # noqa: E402
from openrealityview.worldmodel.checkpoint import load_policy, save_checkpoint, state_sha256  # noqa: E402
from openrealityview.worldmodel.data import (  # noqa: E402
    P6WindowDataset,
    build_absorbing_window,
    build_window,
    incident_sampling_weights,
)
from openrealityview.worldmodel.heads import CostHeads, EnsembleCostHeads  # noqa: E402
from openrealityview.worldmodel.planner import CEMPlanner, WorldModelCost  # noqa: E402
from openrealityview.worldmodel.trainer import (  # noqa: E402
    WorldModelSystem,
    build_optimizer,
    build_planner,
    load_config,
    seed_everything,
    wm_train_step,
)
from tests.test_p6_cache_windows import _synthetic_dataset  # noqa: E402
from tests.test_p6_wm_train import CONFIG, make_batch, smoke_cfg  # noqa: E402

V2 = dict(heads={"ensemble": 3}, prior={"enabled": True, "hidden": 32},
          planner={"absorbing": True, "w_uncertainty": 1.0, "w_prior": 2.0})


# ------------------------------------------------------------------ absorbing windows

def _scene(n=6, crash=True):
    r = np.arange(n, dtype=np.float32)
    flag = np.zeros(n, dtype=bool)
    flag[-1] = crash
    return dict(feats=np.broadcast_to(r[:, None, None, None], (n, 6, 2, 3)).copy(), nav=np.tile(r[:, None], (1, 11)),
                executed=np.stack([r / 10, -r / 10], 1), expert=np.stack([r, r], 1), crash=flag,
                offroad=np.zeros(n, dtype=bool), progress=r + 100, cost_label_horizon_k=1,
                occupancy_row=lambda i: np.full((2, 4, 4), i % 3, dtype=np.uint8))


def test_absorbed_rows_carry_the_incident_and_the_action_that_caused_it():
    w = build_absorbing_window(start=3, length=6, scene_key=7, **_scene())  # rows 3 4 5 | 6 7 8 absorbed (N = 6)
    assert w["state_valid"].tolist() == [True] * 3 + [False] * 3
    assert w["collision"].tolist() == [0, 0, 0, 1, 1, 1] and w["offroad"].sum() == 0
    assert w["progress"].tolist() == [102, 103, 104, 105, 0, 0]  # state 6 is produced by row 5; later: no progress
    np.testing.assert_allclose(w["actions"][:3], [[0.3, -0.3], [0.4, -0.4], [0.5, -0.5]])  # row 5 caused the incident
    assert np.abs(w["actions"][3:]).max() <= 1.0 and w["expert_valid"].tolist() == [True] * 3 + [False] * 2
    assert w["feats"][:, 0, 0, 0].tolist() == [3, 4, 5, 5, 5, 5]
    again = build_absorbing_window(start=3, length=6, scene_key=7, **_scene())
    np.testing.assert_array_equal(w["actions"], again["actions"])  # deterministic


def test_a_window_inside_the_scene_equals_build_window_and_only_incident_scenes_are_absorbed():
    a = build_absorbing_window(start=1, length=5, scene_key=0, **_scene())
    b = build_window(start=1, length=5, **_scene())
    assert set(a) - set(b) == {"state_valid", "expert_valid"} and a["state_valid"].all() and a["expert_valid"].all()
    for k in b:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)
    with pytest.raises(ValueError, match="absorbed rows"):
        build_absorbing_window(start=3, length=6, scene_key=0, **_scene(crash=False))


@pytest.fixture(scope="module")
def absorbing_ds(tmp_path_factory):
    data, cache = _synthetic_dataset(tmp_path_factory.mktemp("v2"))
    kw = dict(history=2, horizon=2, cost_label_horizon_k=1)
    return P6WindowDataset(cache, data, "train", **kw), P6WindowDataset(cache, data, "train", terminal_absorbing=True, **kw)


def _set_flags(ds, crash_last):
    for sc in ds._scenes:
        sc.crash[:] = False
        sc.offroad[:] = False
        sc.crash[-1] = crash_last
    ds._index = [(si, s) for si, sc in enumerate(ds._scenes) for s in ds._window_starts(sc)]


def test_dataset_counts_and_incident_windows_match_the_items(absorbing_ds):
    plain, ds = absorbing_ds
    _set_flags(ds, True)
    n_plain = sum(max(0, sc.frame_ids.shape[0] - ds.length + 1) for sc in ds._scenes)
    assert len(ds) == n_plain + sum(min(ds.horizon, sc.frame_ids.shape[0] - ds.history + 1) for sc in ds._scenes)
    items = [ds[i] for i in range(len(ds))]
    pos = sum(float(it["collision"][ds.history:].sum()) for it in items)
    assert ds.label_balance()["collision"]["pos"] == pos > 0
    assert ds.incident_windows().tolist() == [bool(it["collision"][ds.history:].any()) for it in items]
    assert all(bool(it["state_valid"][:ds.history].all()) for it in items)  # the history is always real
    _set_flags(ds, False)
    assert len(ds) == n_plain and not ds.incident_windows().any()
    assert "state_valid" not in plain[0]


def test_incident_sampling_weights():
    w = incident_sampling_weights(np.array([True, False, False, False]), 0.25)
    assert w.sum() == pytest.approx(1.0) and w[0] == pytest.approx(0.25) and w[1] == pytest.approx(0.25)
    for bad in (np.zeros(3, bool), np.ones(3, bool)):
        with pytest.raises(ValueError, match="both kinds"):
            incident_sampling_weights(bad, 0.5)


# ------------------------------------------------------------------ objective

def _absorb(batch, first_absorbed):
    b, t = batch["nav"].shape[:2]
    batch["state_valid"] = (torch.arange(t) < first_absorbed).expand(b, t)
    batch["expert_valid"] = batch["state_valid"][:, :-1]
    batch["expert_actions"] = batch["actions"].clone()
    batch["scene_index"] = torch.arange(b)
    return batch


@pytest.mark.parametrize("mode,leaks", [("current", False), ("future", True)])
def test_the_rollout_objective_reads_later_navs_only_in_future_mode(mode, leaks):
    cfg = smoke_cfg(train={"nav_mode": mode})
    seed_everything(0)
    system = WorldModelSystem(cfg).eval()
    batch = make_batch()
    h = system.h
    other = dict(batch, nav=batch["nav"].clone())
    other["nav"][:, h:] += 5.0  # every nav after the current frame
    a, b = system.compute(batch), system.compute(other)
    for key in ("pred_rollout", "cost_progress", "cost_collision"):
        assert (float(a[key]) != float(b[key])) == leaks, key


def test_absorbed_states_do_not_enter_the_prediction_sigreg_probe_or_prior_losses():
    seed_everything(0)
    system = WorldModelSystem(smoke_cfg(prior={"enabled": True, "hidden": 32})).eval()
    batch = _absorb(make_batch(), 3)
    other = {k: v.clone() for k, v in batch.items()}
    other["feats"][:, 3:] += 3.0
    other["occupancy"][:, 3:] = 0
    other["expert_actions"][:, 3:] = 0.9
    out = []
    for b in (batch, other):
        torch.manual_seed(5)  # SIGReg draws random directions
        out.append(system.compute(b))
    for key in ("pred_1step", "pred_rollout", "sigreg_raw", "probe", "prior_bc", "z_mean_std"):
        assert float(out[0][key]) == pytest.approx(float(out[1][key]), abs=1e-7), key
    # but the cost heads do learn from them
    flipped = dict(batch, collision=batch["collision"].clone())
    flipped["collision"][:, 3:] = 1 - flipped["collision"][:, 3:]
    assert float(system.compute(flipped)["cost_collision"]) != pytest.approx(float(out[0]["cost_collision"]))


def test_ensemble_members_skip_their_fold_and_average_their_probabilities():
    seed_everything(0)
    system = WorldModelSystem(smoke_cfg(heads={"ensemble": 3})).train()
    batch = _absorb(make_batch(b=2), 5)
    batch["scene_index"] = torch.tensor([1, 4])  # both windows belong to fold 1
    system.compute(batch)["cost"].backward()
    grads = [sum(float(p.grad.abs().sum()) for p in m.parameters() if p.grad is not None) for m in system.heads.members]
    assert grads[1] == 0.0 and grads[0] > 0 and grads[2] > 0
    z, nav = torch.randn(4, 48, 32), torch.randn(4, 11)
    out = system.heads(z, nav)
    p = torch.sigmoid(out["members"]["collision_logit"])
    assert p.shape == (3, 4)
    torch.testing.assert_close(torch.sigmoid(out["collision_logit"]), p.mean(0), atol=1e-5, rtol=0)


def test_prior_is_trained_on_detached_latents_and_learns_the_expert():
    seed_everything(0)
    system = WorldModelSystem(smoke_cfg(prior={"enabled": True, "hidden": 32}, train={
        "w_pred": 0.0, "w_rollout": 0.0, "w_cost": 0.0, "w_probe": 0.0}, world_model={"lambda_sigreg": 0.0}))
    batch = _absorb(make_batch(), 5)
    system.compute(batch)["total"].backward()
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0 for p in system.wm.parameters())
    opt = build_optimizer(system.prior, lr=1e-2)
    first = last = None
    for _ in range(150):
        last = wm_train_step(system, batch, opt)["prior_bc"]
        first = first or last
    assert last < 0.1 * first


def test_defaults_add_no_parameters_and_the_run1_profiles_keep_the_leaky_nav():
    cfg = smoke_cfg()
    seed_everything(0)
    system = WorldModelSystem(cfg)
    assert isinstance(system.heads, CostHeads) and system.prior is None
    old = copy.deepcopy(cfg)  # a p6run1 checkpoint has none of the v2 keys
    for section, keys in {"heads": ["ensemble"], "planner": ["absorbing", "w_uncertainty", "w_prior"],
                          "train": ["nav_mode", "terminal_absorbing", "incident_sample_frac", "w_prior"]}.items():
        for k in keys:
            del old[section][k]
    del old["prior"]
    seed_everything(0)
    assert state_sha256(WorldModelSystem(old)) == state_sha256(system)
    build_planner(old, system)
    for name in ("gpu_main", "abl_frozen", "abl_none", "abl_tdmpc"):
        assert load_config(CONFIG, name)["train"]["nav_mode"] == "future", name
    v2 = load_config(CONFIG, "gpu_v2")
    assert v2["train"]["nav_mode"] == "current" and v2["train"]["H_train"] == v2["planner"]["horizon"]
    main = load_config(CONFIG, "gpu_main")
    assert {k: v2["world_model"][k] for k in ("d", "n_layers", "history")} == {
        k: main["world_model"][k] for k in ("d", "n_layers", "history")}


# ------------------------------------------------------------------ planner

def test_absorbing_cost_keeps_an_incident_and_stops_progress():
    cost = WorldModelCost(None, None, absorbing=True)
    col = torch.logit(torch.tensor([[0.01, 0.9, 0.05, 0.02]]))
    off = torch.logit(torch.full((1, 4), 0.02))
    p, _, prog = cost.step_terms(col, off, torch.ones(1, 4))
    torch.testing.assert_close(p, torch.tensor([[0.01, 0.9, 0.9, 0.9]]))
    torch.testing.assert_close(prog, 1 - torch.tensor([[0.02, 0.9, 0.9, 0.9]]))
    plain = WorldModelCost(None, None).step_terms(col, off, torch.ones(1, 4))
    torch.testing.assert_close(plain[0], torch.sigmoid(col))


def test_cost_terms_that_need_a_module_refuse_to_run_without_it():
    with pytest.raises(ValueError, match="ensemble"):
        WorldModelCost(None, object(), w_uncertainty=1.0)
    with pytest.raises(ValueError, match="prior"):
        WorldModelCost(None, None, w_prior=1.0)
    with pytest.raises(ValueError, match="absorbed"):
        WorldModelSystem(smoke_cfg(value={"enabled": True}, train={"terminal_absorbing": True}))


def test_cem_evaluates_the_starting_plan_itself():
    seen = []
    start = torch.full((4, 2), 0.37)

    def cost_fn(a):
        seen.append(a.clone())
        return a.square().sum(dim=(1, 2))

    CEMPlanner(horizon=4, population=8, elites=2, iterations=2).plan(cost_fn, init_mean=start)
    torch.testing.assert_close(seen[0][0], start)


def _v2_system():
    seed_everything(0)
    system = WorldModelSystem(smoke_cfg(**V2)).eval()
    return system


def test_a_strong_prior_weight_pulls_the_plan_to_the_prior_and_zero_ignores_it():
    system = _v2_system()
    obs, nav = torch.randn(6, 8, 32), np.zeros(11, dtype=np.float32)
    gaps = {}
    for w in (0.0, 1000.0):
        cfg = smoke_cfg(**{**V2, "planner": {**V2["planner"], "w_prior": w}})
        _, info = build_planner(cfg, system).act(obs, nav)
        assert ("prior_plan" in info) == (w > 0)
        if w:
            gaps[w] = float((info["best_plan"] - info["prior_plan"]).abs().max())
    assert gaps[1000.0] < 0.15


def test_introspection_reproduces_the_planner_cost_with_every_v2_term():
    system = _v2_system()
    planner = build_planner(smoke_cfg(**V2), system)
    obs, nav = torch.randn(6, 8, 32), np.linspace(-1, 1, 11, dtype=np.float32)
    _, info = planner.act(obs, nav)
    out = introspect.candidate_breakdown(planner, introspect.history_from_planner(planner), nav, info["top_k_actions"])
    np.testing.assert_allclose(out["total"], info["top_k_costs"].numpy(), atol=1e-4)
    assert (out["uncertainty"] >= 0).all() and (out["prior"] > 0).all()


def test_v2_checkpoint_round_trip_acts_the_same(tmp_path):
    system = _v2_system()
    cfg = smoke_cfg(**V2)
    spec = {"name": "stub", "kwargs": {"out_dim": 32, "seed": 0, "grid": [2, 4]}, "enc_dim": 32, "grid": [2, 4],
            "cache_grid": [2, 4], "weights_sha256": None}
    path = save_checkpoint(tmp_path / "v2.pt", system, cfg, {"encoder": spec, "step": 1, "label": "CPU_SMOKE_PLUMBING_ONLY"})
    policy = load_policy(path)
    img = np.random.default_rng(0).integers(0, 255, (6, 3, 144, 256), dtype=np.uint8)
    a, info = policy.act(img, np.zeros(11, dtype=np.float32))
    b, _ = load_policy(path).act(img, np.zeros(11, dtype=np.float32))
    np.testing.assert_array_equal(a, b)
    assert isinstance(policy.module.heads, EnsembleCostHeads) and "prior_plan" in info
    off = load_policy(path, planner_overrides={"w_prior": 0.0, "w_uncertainty": 0.0, "absorbing": False})
    assert "prior_plan" not in off.act(img, np.zeros(11, dtype=np.float32))[1]


# ------------------------------------------------------------------ data collection: maneuvers

def test_maneuver_sampler_is_deterministic_and_leaves_the_expert_only_inside_its_schedule():
    from openrealityview.sim.expert import ExecutedActionSampler, ManeuverActionSampler, ManeuverConfig, P6NoiseConfig

    noise, man = P6NoiseConfig(sigma=0.05), ManeuverConfig(gap_steps=(3, 9), len_steps=(4, 8), hold_steps=3)
    expert = np.array([0.1, 0.2])
    a, b = (ManeuverActionSampler(noise, man, 11, 200) for _ in range(2))
    base = ExecutedActionSampler(noise, 11, 200)
    assert a.schedule == b.schedule and {k for *_, k in a.schedule} == {
        "full_throttle", "hard_brake", "steer_bias", "random_hold"}
    held = {}
    for t in range(200):
        (x, _, burst), (y, *_), (z, *_) = a(t, expert), b(t, expert), base(t, expert)
        np.testing.assert_array_equal(x, y)
        assert np.abs(x).max() <= 1.0
        hit = a.active(t)
        assert burst == (hit is not None)
        if hit is None:
            np.testing.assert_array_equal(x, z)  # the base noise stream is untouched
        elif hit[1] == "full_throttle":
            assert x[1] == 1.0 and x[0] == z[0]
        elif hit[1] == "hard_brake":
            assert x[1] == -1.0 and x[0] == z[0]
        elif hit[1] == "steer_bias":
            assert 0.14 < abs(x[0] - z[0]) < 0.51 and x[1] == z[1]
        else:
            held.setdefault((hit[0], (t - hit[0]) // 3), set()).add(tuple(x))
    assert held and all(len(v) == 1 for v in held.values())


def test_maneuver_config_is_checked_and_the_v4_seeds_are_disjoint_from_every_other_split():
    import yaml

    from openrealityview.sim.expert import ManeuverConfig
    from openrealityview.sim.writer import split_seed_ranges

    for bad in ({"speed": 1}, {"weights": {"drift": 1.0}}, {"gap_steps": [5, 2]}, {"weights": {"hard_brake": 0.0}}):
        with pytest.raises(ValueError):
            ManeuverConfig.from_mapping(bad)
    assert ManeuverConfig.from_mapping(None) is None
    cfgs = Path(CONFIG).parent
    v4 = yaml.safe_load((cfgs / "p6_metadrive_v4.yaml").read_text())
    base = yaml.safe_load((cfgs / "p6_metadrive.yaml").read_text())
    assert ManeuverConfig.from_mapping(v4["noise"]["maneuvers"]).weights == (0.35, 0.10, 0.35, 0.20)
    v4_ranges = split_seed_ranges(v4["splits"])
    assert set(v4_ranges) == {"train", "val"} and not set(v4_ranges["train"]) & set(v4_ranges["val"])
    new = set(v4_ranges["train"]) | set(v4_ranges["val"])
    assert not any(new & set(r) for r in split_seed_ranges(base["splits"]).values())
    ranges = split_seed_ranges(base["splits"])
    assert len(ranges["test_v2"]) == 100 and base["splits"]["test_v2"]["env"] == base["splits"]["test_heldout"]["env"]
    assert not any(set(ranges["test_v2"]) & set(r) for k, r in ranges.items() if k != "test_v2")
    assert {k: v for k, v in v4["env"].items() if k != "traffic_density"} == {
        k: v for k, v in base["env"].items() if k != "traffic_density"}


# ------------------------------------------------------------------ training CLI

def test_train_cli_runs_a_v2_configuration_end_to_end(tmp_path):
    import json

    from tests.test_p6_cache_support import random_feats, random_nav, write_cache, write_scene
    from tests.test_p6_train_cli_selection import SMALL_CFG, _true_stub_hash
    from tests.test_p6_train_subset import _train_mod

    data, scenes = tmp_path / "data", {}
    crash = [False] * 9 + [True]
    for k, (sid, hit) in enumerate([("p6_train_00000", True), ("p6_train_00001", False), ("p6_train_00002", True),
                                    ("p6_val_01000", True), ("p6_val_01001", False)]):
        a = np.random.default_rng(k).uniform(-0.5, 0.5, (10, 2))
        split = sid.split("_")[1]
        write_scene(data, sid, split, list(range(10)), executed=a, expert=a, crash_vehicle=crash if hit else None)
        scenes[sid] = dict(split=split, frame_ids=list(range(10)), feats=random_feats(10, 32, k), nav=random_nav(10, k))
    cache = write_cache(tmp_path / "cache", scenes)
    _true_stub_hash(cache)
    import yaml

    raw = yaml.safe_load(SMALL_CFG.replace("ENC", "stub"))
    for sec, over in dict(V2, train={"terminal_absorbing": True, "incident_sample_frac": 0.4, "cost_label_horizon_k": 1,
                                     "H_train": 4, "val_max_windows": 5}).items():
        raw.setdefault(sec, {}).update(over)
    cfg = tmp_path / "v2.yaml"
    cfg.write_text(yaml.safe_dump(raw), encoding="utf-8")
    base = ["--config", str(cfg), "--cache", str(cache), "--data", str(data), "--device", "cpu", "--max-steps", "3"]
    assert _train_mod().main(base + ["--mode", "wm", "--out", str(tmp_path / "wm")]) == 0
    man = json.loads((tmp_path / "wm" / "run_manifest.json").read_text())
    assert man["nav_mode"] == "current" and man["terminal_absorbing"] is True
    assert man["incident_sampling"]["frac"] == 0.4 and man["incident_sampling"]["incident_windows"] > 0
    assert man["label_balance"]["train"]["collision"]["pos"] > 0 and man["val_windows"] == 5
    val = [r for r in map(json.loads, (tmp_path / "wm" / "metrics.jsonl").read_text().splitlines()) if r["phase"] == "val"]
    assert np.isfinite(val[-1]["val_prior_bc"]) and np.isfinite(val[-1]["val_total"])
    policy = load_policy(tmp_path / "wm" / "checkpoints" / "best.pt")
    assert policy.module.prior is not None and len(policy.module.heads.members) == 3
    import importlib.util

    spec = importlib.util.spec_from_file_location("p6_v2_gate", Path(CONFIG).parents[1] / "scripts" / "p6_v2_gate.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    rc = gate.main(["--checkpoint", str(tmp_path / "wm" / "checkpoints" / "best.pt"), "--cache", str(cache), "--data",
                    str(data), "--out", str(tmp_path / "gate1.json")])
    res = json.loads((tmp_path / "gate1.json").read_text())
    c = res["criteria"]
    assert rc == (0 if res["pass"] else 5) and res["val_scenes"] == 2
    assert c["c_pre_crash_probability"]["scenes"] == 1 and c["b_collision_auroc"]["positives"] > 0
    assert _train_mod().main(base + ["--mode", "bc", "--out", str(tmp_path / "bc")]) == 0  # bc ignores the wm-only parts
    man = json.loads((tmp_path / "bc" / "run_manifest.json").read_text())
    assert man["terminal_absorbing"] is False and man["incident_sampling"] is None


# ------------------------------------------------------------------ gates 2 and 3

def test_driving_gates_apply_the_rules_of_the_plan(tmp_path, monkeypatch, capsys):
    import importlib.util
    import json

    from openrealityview.closed_loop.config import parse_planner_overrides

    spec = importlib.util.spec_from_file_location("p6_v2_drive", Path(CONFIG).parents[1] / "scripts" / "p6_v2_drive.py")
    d = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(d)
    bc = {"rc": 0.8, "incident": 0.10}
    rows = {"a": {"rc": 0.63, "incident": 0.0}, "b": {"rc": 0.65, "incident": 0.2}, "c": {"rc": 0.70, "incident": 0.2}}
    assert d.choose_setting(bc, rows) == "c"  # a is safe but too slow (< 0.64); b and c tie: higher route completion
    assert d.choose_setting({"rc": 1.0, "incident": 0}, rows) is None
    assert d.confirm_verdict(bc, {"rc": 0.70, "incident": 0.20})
    assert not d.confirm_verdict(bc, {"rc": 0.69, "incident": 0.0}) and not d.confirm_verdict(bc, {"rc": 0.9, "incident": 0.25})
    assert len(d.GRID) == 8 and {s[0] for s in d.GRID} == {0, 3, 10, 30}
    sel, con = (set(range(s["seed_start"], s["seed_start"] + s["maps"])) for s in (d.SELECT, d.CONFIRM))
    assert sel == set(range(1000, 1020)) and con == set(range(1020, 1050))
    cmd = d.command((3.0, 1.0), d.SELECT, 5, tmp_path)
    over = parse_planner_overrides([cmd[i + 1] for i, a in enumerate(cmd) if a == "--planner-override"])
    assert over == {"population": 128, "elites": 16, "w_prior": 3.0, "w_uncertainty": 1.0}
    assert "test" not in cmd[cmd.index("--split") + 1]

    monkeypatch.setattr(d, "OUT", tmp_path)
    for s in [None, *d.GRID]:
        ep = tmp_path / "gate2" / d.name_of(s) / "episodes"
        ep.mkdir(parents=True)
        for i in range(20):
            (ep / f"{i}.json").write_text(json.dumps({"route_completion": 0.8 if s in (None, (10.0, 1.0)) else 0.1,
                                                      "collision": i < 4, "offroad": False, "error": None}))
    d.report()
    assert "chosen wm_p10_u1" in capsys.readouterr().out and d.chosen() == (10.0, 1.0)
    (tmp_path / "gate2" / "bc" / "episodes" / "0.json").unlink()
    (tmp_path / "gate2.json").unlink()
    d.report()
    assert "no verdict" in capsys.readouterr().out and not (tmp_path / "gate2.json").exists()


def test_driving_stops_at_the_approved_gpu_hours(tmp_path, monkeypatch, capsys):
    import calendar
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location("p6_v2_drive", Path(CONFIG).parents[1] / "scripts" / "p6_v2_drive.py")
    d = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(d)
    approval = {"approved_at_utc": "2026-12-21T04:37:47Z", "max_gpu_hours": 24.0, "token": "x"}
    t0 = calendar.timegm((2026, 12, 21, 4, 37, 47))
    ledger = tmp_path / "ledger.tsv"
    assert d.cap_seconds_left(approval, ledger) == 24 * 3600
    ledger.write_text(f"p6_eval\told\t{t0 - 1}\t9999\np6_train\twm\t{t0 + 5}\t9999\np6_eval\ta\t{t0}\t3600\n")
    assert d.cap_seconds_left(approval, ledger) == 23 * 3600  # only p6_eval rows started since the approval count

    (tmp_path / "a.json").write_text(json.dumps({**approval, "max_gpu_hours": 1.0}))
    for k, v in {"APPROVAL": tmp_path / "a.json", "LEDGER": ledger, "OUT": tmp_path}.items():
        monkeypatch.setattr(d, k, v)
    monkeypatch.setattr(d.subprocess, "Popen", lambda *a, **k: pytest.fail("started past the cap"))
    assert d.drive("gate2", d.SELECT, [None], None) is False
    assert "used up" in capsys.readouterr().out
