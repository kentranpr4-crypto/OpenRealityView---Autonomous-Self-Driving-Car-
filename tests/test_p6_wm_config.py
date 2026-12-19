"""P6 world model: configs/p6_worldmodel.yaml loads, profiles merge, default-config parameter counts (printed)."""

from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")

from openrealityview.worldmodel import (  # noqa: E402
    DEFAULT_CONFIG,
    TARGET_MODES,
    StubEncoder,
    build_bc_policy,
    load_config,
)
from openrealityview.worldmodel.diagnostics import count_parameters, parameter_table  # noqa: E402
from openrealityview.worldmodel.trainer import WorldModelSystem  # noqa: E402

CONFIG = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "configs", "p6_worldmodel.yaml"))


def test_yaml_has_every_section_and_valid_values():
    cfg = load_config(CONFIG)
    for section in ("encoder", "world_model", "heads", "probe", "train", "planner", "bc"):
        assert section in cfg, section
    assert "profiles" not in cfg
    assert cfg["world_model"]["target_mode"] in TARGET_MODES
    assert cfg["world_model"]["d"] % cfg["world_model"]["n_heads"] == 0
    assert cfg["planner"]["elites"] <= cfg["planner"]["population"]
    assert cfg["probe"]["grid_hw"] == [240 // cfg["probe"]["factor"], 160 // cfg["probe"]["factor"]]
    assert cfg["world_model"]["nav_dim"] == 11
    assert cfg["encoder"]["enc_dim"] == 384  # DINOv2-small hidden size (default profile)


def test_cpu_smoke_profile_overrides_only_its_keys():
    base = load_config(CONFIG)
    smoke = load_config(CONFIG, "cpu_smoke")
    assert smoke["world_model"]["d"] == 32 and smoke["encoder"]["name"] == "stub"
    assert smoke["world_model"]["target_mode"] == base["world_model"]["target_mode"]  # not overridden
    assert smoke["planner"]["horizon"] == 5 and base["planner"]["horizon"] == 10
    assert smoke["train"]["H_train"] == base["train"]["H_train"]


def test_unknown_profile_raises():
    with pytest.raises(KeyError):
        load_config(CONFIG, "no_such_profile")


def test_defaults_fill_missing_keys(tmp_path):
    p = tmp_path / "partial.yaml"
    p.write_text("world_model:\n  d: 64\n  n_heads: 4\n", encoding="utf-8")
    cfg = load_config(str(p))
    assert cfg["world_model"]["d"] == 64
    assert cfg["world_model"]["history"] == DEFAULT_CONFIG["world_model"]["history"]
    assert cfg["planner"]["population"] == DEFAULT_CONFIG["planner"]["population"]


def test_default_config_parameter_counts_are_printed_and_sane():
    cfg = load_config(CONFIG)
    system = WorldModelSystem(cfg)  # no encoder: features are cached
    bc = build_bc_policy(cfg)
    table = parameter_table({"world_model": system.wm, "cost_heads": system.heads, "occupancy_probe": system.probe,
                             "bc_policy": bc})
    print("\nP6 default-config parameter counts (encoder excluded: frozen, cached):")
    for name, counts in table.items():
        print(f"  {name:16s} total={counts['total']:>10,d} trainable={counts['trainable']:>10,d}")
    total_wm = count_parameters(system.wm) + count_parameters(system.heads) + count_parameters(system.probe)
    print(f"  world model + heads + probe total = {total_wm:,d}")
    assert 0.3e6 < count_parameters(system.wm) < 3e6
    assert count_parameters(bc) > 0


# ----------------------------------------------------------------------------- profiles referenced by the run plan
RUN_PLAN = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "release", "p6", "run_plan.yaml"))


def _plan_profile_uses():
    """(stage id, config path, profile, mode) for every enabled-or-disabled stage that passes --profile."""
    import yaml

    with open(RUN_PLAN, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    uses = []
    for stage in raw["stages"]:
        argv = list(stage.get("argv", []))
        if "--profile" not in argv:
            continue
        cfg_rel = argv[argv.index("--config") + 1]
        mode = argv[argv.index("--mode") + 1] if "--mode" in argv else "wm"
        uses.append((stage["id"], os.path.normpath(os.path.join(os.path.dirname(RUN_PLAN), "..", "..", cfg_rel)),
                     argv[argv.index("--profile") + 1], mode))
    return uses


PLAN_USES = _plan_profile_uses()


def test_run_plan_references_the_expected_gpu_profiles():
    names = {profile for _, _, profile, _ in PLAN_USES}
    assert {"gpu_main", "abl_frozen", "abl_none"} <= names
    assert all(os.path.normpath(cfg) == CONFIG for _, cfg, _, _ in PLAN_USES)  # all read the world-model config


@pytest.mark.parametrize("stage_id, cfg_path, profile, mode", PLAN_USES, ids=[u[0] for u in PLAN_USES])
def test_every_profile_in_the_run_plan_loads_and_builds_with_a_stub_encoder(stage_id, cfg_path, profile, mode):
    cfg = load_config(cfg_path, profile)  # KeyError here means the run plan names a profile that does not exist
    enc_c = cfg["encoder"]
    # stub encoder of the matching width and the cache grid: no pretrained weights, no forward pass
    stub = StubEncoder(out_dim=int(enc_c["enc_dim"]), grid=tuple(enc_c["cache_grid"]), n_cams=int(enc_c["n_cams"]))
    assert stub.enc_dim == int(enc_c["enc_dim"]) == 384
    if mode == "wm":
        system = WorldModelSystem(cfg, encoder=stub)
        assert system.wm.target_mode == cfg["world_model"]["target_mode"]
    else:
        build_bc_policy(cfg, encoder=stub)


def test_gpu_main_pins_the_architecture_and_ablations_differ_only_in_target_mode():
    main = load_config(CONFIG, "gpu_main")
    assert main["encoder"]["name"] == "dinov2" and main["encoder"]["enc_dim"] == 384
    assert main["encoder"]["grid"] == main["encoder"]["cache_grid"] == [2, 4]
    assert main["world_model"]["d"] == 128 and main["world_model"]["n_layers"] == 4
    assert main["world_model"]["history"] == 2 and main["world_model"]["target_mode"] == "sigreg"
    assert main["world_model"]["d"] == DEFAULT_CONFIG["world_model"]["d"]  # the GPU profile is the default architecture
    for name, mode in (("abl_frozen", "frozen"), ("abl_none", "none")):
        abl = load_config(CONFIG, name)
        assert abl["world_model"]["target_mode"] == mode
        abl_wm = dict(abl["world_model"], target_mode=main["world_model"]["target_mode"])
        assert abl_wm == main["world_model"], name
        assert abl["encoder"] == main["encoder"] and abl["train"] == main["train"], name


# ----------------------------------------------------------------------------- equal training budget (P6-F)
#: The world-model comparison: the main profile and the two ablations (deep-merged over the top-level defaults).
COMPARISON_PROFILES = ("gpu_main", "abl_frozen", "abl_none")
#: The run-plan stages that train the comparison (WM main + the two WM ablations). BC is the closed-loop baseline.
WM_COMPARISON_STAGES = ("train_wm_main", "train_wm_frozen", "train_wm_none")
#: Repeats of the main comparison (training seeds 1 and 2) and the data-scaling subsets; same profile, same steps.
SEED_STAGES = ("train_wm_seed1", "train_wm_seed2", "train_bc_seed1", "train_bc_seed2")
SUBSET_STAGES = ("train_wm_sub100", "train_wm_sub300", "train_bc_sub100", "train_bc_sub300")
#: Short lambda_sigreg sweep (read only by select_lambda) and the WM stages that use the selected value.
SWEEP_STAGES = ("lam_sweep_0p003", "lam_sweep_0p01", "lam_sweep_0p03", "lam_sweep_0p1")
#: Baselines (methods/law_style and profile abl_tdmpc), seed 0, equal train.steps; placed last in the plan.
BASELINE_STAGES = ("train_law_main", "train_tdmpc_main")
LAMBDA_FROM_STAGES = ("train_wm_main", "train_wm_seed1", "train_wm_seed2", "train_wm_sub100", "train_wm_sub300")


def _raw_yaml(path: str):
    import yaml

    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _plan_stage_rows():
    return {row["id"]: row for row in _raw_yaml(RUN_PLAN)["stages"]}


def _argv_value(argv, flag):
    return argv[argv.index(flag) + 1]


def test_comparison_profiles_set_the_same_explicit_train_steps():
    raw = _raw_yaml(CONFIG)
    # explicit in the YAML of every profile (not inherited from the top-level default of 1000)
    explicit = {name: raw["profiles"][name]["train"]["steps"] for name in COMPARISON_PROFILES}
    assert len(set(explicit.values())) == 1, explicit
    assert explicit["gpu_main"] == 20000  # the P6-F decision: UNTUNED / ESTIMATE, see configs/p6_worldmodel.yaml
    for name in COMPARISON_PROFILES:
        assert load_config(CONFIG, name)["train"]["steps"] == explicit["gpu_main"], name


def test_every_train_stage_of_the_run_plan_uses_the_equal_budget():
    rows = _plan_stage_rows()
    train_rows = {sid: row for sid, row in rows.items() if "--profile" in row["argv"]}
    # the four training stages of the plan, and each one reads a comparison profile
    assert set(train_rows) == ({"train_wm_main", "train_bc_main", "train_wm_frozen", "train_wm_none"}
                               | set(SEED_STAGES) | set(SUBSET_STAGES) | set(SWEEP_STAGES) | set(BASELINE_STAGES))
    steps = set()
    for sid, row in train_rows.items():
        profile = _argv_value(row["argv"], "--profile")
        assert profile in COMPARISON_PROFILES + ("abl_tdmpc",), sid
        steps.add(load_config(CONFIG, profile)["train"]["steps"])
    assert len(steps) == 1, steps


def test_wm_comparison_stages_have_equal_minute_caps_and_wall_clock_stops():
    rows = _plan_stage_rows()
    caps = {}
    for sid in WM_COMPARISON_STAGES:
        row = rows[sid]
        assert row.get("enabled", True) is True, sid
        assert _argv_value(row["argv"], "--mode") == "wm", sid
        assert float(_argv_value(row["argv"], "--max-minutes")) == float(row["cap_min"]), sid  # wall-clock stop = cap
        caps[sid] = row["cap_min"]
    assert len(set(caps.values())) == 1, caps
    assert caps["train_wm_main"] == 60


def test_seed_and_subset_stages_repeat_the_main_runs_with_only_seed_or_subset_changed():
    rows = _plan_stage_rows()

    def strip(argv, sid):
        out, skip = [], False
        for i, a in enumerate(argv):
            if skip:
                skip = False
                continue
            if a in ("--seed", "--train-subset", "--out"):
                skip = True
                continue
            out.append(a)
        return out

    for sid in SEED_STAGES + SUBSET_STAGES:
        mode = "wm" if sid.startswith("train_wm") else "bc"
        main = rows[f"train_{mode}_main"]
        row = rows[sid]
        assert row.get("enabled", True) is True and row["cap_min"] == main["cap_min"], sid
        assert strip(row["argv"], sid) == strip(main["argv"], sid), sid
        if sid in SEED_STAGES:
            assert _argv_value(row["argv"], "--seed") == sid[-1] and "--train-subset" not in row["argv"], sid
        else:
            assert _argv_value(row["argv"], "--seed") == "0", sid
            assert _argv_value(row["argv"], "--train-subset") == sid.split("sub")[1], sid


def test_lambda_sweep_runs_before_selection_and_only_sigreg_runs_read_the_choice():
    rows = _plan_stage_rows()
    order = list(rows)
    values = []
    for sid in SWEEP_STAGES:
        argv = rows[sid]["argv"]
        assert rows[sid].get("enabled", True) is True and _argv_value(argv, "--mode") == "wm", sid
        assert _argv_value(argv, "--profile") == "gpu_main" and "--lambda-from" not in argv, sid
        assert float(_argv_value(argv, "--max-minutes")) == float(rows[sid]["cap_min"]), sid
        values.append(float(_argv_value(argv, "--lambda-sigreg")))
        assert order.index("cache_dinov2") < order.index(sid) < order.index("select_lambda"), sid
    assert len(set(values)) == len(values) == 4 and 0.01 in values  # brackets the old default
    select = rows["select_lambda"]["argv"]
    assert _argv_value(select, "--out") == "{run_dir}/lambda_choice.json"
    assert all(f"{{run_dir}}/{sid}" in select for sid in SWEEP_STAGES)
    for sid, row in rows.items():
        if sid.startswith("train_"):
            uses = "--lambda-from" in row["argv"]
            assert uses == (sid in LAMBDA_FROM_STAGES), sid
            if uses:
                assert _argv_value(row["argv"], "--lambda-from") == "{run_dir}/lambda_choice.json", sid
                assert order.index("select_lambda") < order.index(sid), sid


def test_data_verify_runs_remotely_before_any_gpu_stage():
    rows = _plan_stage_rows()
    dv = rows["data_verify"]
    assert dv.get("enabled", True) is True
    assert dv["argv"] == ["bash", "scripts/p6_remote_data_verify.sh", "{data}", "{python}"]
    order = list(rows)
    assert order.index("data_verify") < order.index("cache_dinov2")
