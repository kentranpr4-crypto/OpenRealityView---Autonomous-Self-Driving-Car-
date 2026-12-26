"""P6 baselines: TD-MPC2-style (stop-grad consistency + TD value head + terminal value in the planner) and LAW-style
(BC + auxiliary next-latent loss, saved and evaluated as BC). Off by default: the main runs are unchanged."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_p6_train_subset import world  # noqa: E402,F401  (pytest fixture)

REPO = Path(__file__).resolve().parents[1]
CONFIG = str(REPO / "configs" / "p6_worldmodel.yaml")


def _cfg(profile):
    from openrealityview.worldmodel.trainer import load_config

    return load_config(CONFIG, profile)


def _batch(cfg, b=4, t=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    k = cfg["encoder"]["grid"][0] * cfg["encoder"]["grid"][1]
    return {
        "feats": torch.randn(b, t, 6, k, cfg["encoder"]["enc_dim"], generator=g),
        "nav": torch.randn(b, t, 11, generator=g),
        "actions": torch.rand(b, t - 1, 2, generator=g) * 2 - 1,
        "expert_actions": torch.rand(b, t - 1, 2, generator=g) * 2 - 1,
        "collision": (torch.rand(b, t, generator=g) < 0.2).float(),
        "offroad": (torch.rand(b, t, generator=g) < 0.1).float(),
        "progress": torch.rand(b, t, generator=g),
    }


# ----------------------------------------------------------------------------- TD-MPC2-style
def test_value_head_is_off_by_default_and_the_main_state_dict_is_unchanged():
    from openrealityview.worldmodel.trainer import WorldModelSystem

    main = WorldModelSystem(_cfg("gpu_main"))
    assert main.value is None
    assert not any(k.startswith("value.") for k in main.state_dict())
    td = WorldModelSystem(_cfg("abl_tdmpc"))
    assert td.value is not None
    extra = set(td.state_dict()) - set(main.state_dict())
    assert extra and all(k.startswith("value.") for k in extra)
    assert set(main.state_dict()) <= set(td.state_dict())


def test_tdmpc_profile_uses_stopgrad_consistency_without_sigreg_and_trains_the_value():
    from openrealityview.worldmodel.trainer import WorldModelSystem

    cfg = _cfg("abl_tdmpc")
    assert cfg["world_model"]["stopgrad_target"] is True and cfg["world_model"]["lambda_sigreg"] == 0.0
    sys_ = WorldModelSystem(cfg)
    out = sys_.compute(_batch(cfg))
    assert torch.isfinite(out["value_td"]) and float(out["sigreg"]) == 0.0
    out["total"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in sys_.value.parameters())
    assert any(q.grad is not None and q.grad.abs().sum() > 0 for q in sys_.wm.projector.parameters())


def test_planner_adds_the_discounted_terminal_value():
    from openrealityview.worldmodel.planner import WorldModelCost
    from openrealityview.worldmodel.trainer import WorldModelSystem

    cfg = _cfg("abl_tdmpc")
    sys_ = WorldModelSystem(cfg).eval()

    class Const(torch.nn.Module):
        def forward(self, z, nav):
            return torch.full((z.shape[0],), 2.0)

    pc = cfg["planner"]
    kw = dict(gamma=pc["gamma"], w_collision=pc["w_collision"], w_offroad=pc["w_offroad"], w_progress=pc["w_progress"])
    with_v = WorldModelCost(sys_.wm, sys_.heads, value_head=Const(), w_value=1.5, **kw)
    without = WorldModelCost(sys_.wm, sys_.heads, **kw)
    s = sys_.wm.S if hasattr(sys_.wm, "S") else 48
    z_hist = torch.randn(1, cfg["world_model"]["history"], s, cfg["world_model"]["d"])
    nav = torch.zeros(1, 11)
    acts = torch.rand(7, 10, 2) * 2 - 1
    diff = with_v.bind(z_hist, nav)(acts) - without.bind(z_hist, nav)(acts)
    assert torch.allclose(diff, torch.full((7,), 1.5 * pc["gamma"] ** 10 * 2.0), atol=1e-5)


# ----------------------------------------------------------------------------- LAW-style
def test_law_step_trains_bc_and_the_auxiliary_predictor_and_shapes_the_projector():
    from openrealityview.methods.law_style import build_law_aux, law_train_step
    from openrealityview.worldmodel.trainer import build_bc_policy, build_optimizer

    cfg = _cfg("gpu_main")
    torch.manual_seed(0)
    pol = build_bc_policy(cfg)
    aux = build_law_aux(cfg, pol)
    opt = build_optimizer(torch.nn.ModuleList([pol, aux]), lr=1e-3)
    batch = _batch(cfg)
    first = law_train_step(pol, aux, opt, batch, n_hist=2, w_aux=1.0)
    for _ in range(40):
        last = law_train_step(pol, aux, opt, batch, n_hist=2, w_aux=1.0)
    assert last["law_aux"] < first["law_aux"] and last["bc"] < first["bc"]
    # the auxiliary loss alone puts a gradient on BC's projector
    opt.zero_grad()
    from openrealityview.worldmodel.losses import prediction_loss

    z_c = pol.projector(batch["feats"][:, 1]).reshape(4, pol.S, pol.d)
    prediction_loss(aux(z_c, batch["actions"][:, 1]), z_c.detach() * 0).backward()
    assert pol.projector.weight.grad is not None and pol.projector.weight.grad.abs().sum() > 0


def _train_mod():
    spec = importlib.util.spec_from_file_location("p6_train_baselines", REPO / "scripts" / "p6_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_law_cli_run_saves_a_bc_checkpoint_and_refuses_resume(tmp_path, world):
    cfg, cache, data = world
    mod = _train_mod()
    base = ["--config", str(cfg), "--cache", str(cache), "--data", str(data), "--device", "cpu", "--seed", "0",
            "--max-steps", "3"]
    out = tmp_path / "law"
    assert mod.main(base + ["--mode", "law", "--out", str(out)]) == 0
    man = json.loads((out / "run_manifest.json").read_text())
    assert man["mode"] == "law" and man["status"] == "DONE" and man["best_checkpoint"]["key"] == "val_bc"
    rows = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert any("law_aux" in r for r in rows if r.get("phase") == "train")
    from openrealityview.worldmodel.checkpoint import load_policy

    pol = load_policy(out / "checkpoints" / "last.pt", device="cpu")
    assert pol.mode == "bc"
    assert mod.main(base + ["--mode", "law", "--out", str(tmp_path / "r"),
                            "--resume", str(out / "checkpoints" / "last.pt")]) == mod.EXIT_USAGE


def test_tdmpc_cli_run_loads_with_a_value_head_in_the_planner(tmp_path, world):
    cfg, cache, data = world
    text = cfg.read_text().replace("history: 2,", "history: 2, target_mode: sigreg, stopgrad_target: true, "
                                                 "lambda_sigreg: 0.0,") + "value: {enabled: true}\n"
    tcfg = tmp_path / "tdmpc.yaml"
    tcfg.write_text(text)
    mod = _train_mod()
    out = tmp_path / "td"
    assert mod.main(["--config", str(tcfg), "--cache", str(cache), "--data", str(data), "--device", "cpu", "--seed",
                     "0", "--max-steps", "3", "--mode", "wm", "--out", str(out)]) == 0
    rows = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert any("value_td" in r for r in rows if r.get("phase") == "train")
    from openrealityview.worldmodel.checkpoint import load_policy

    pol = load_policy(out / "checkpoints" / "last.pt", device="cpu")
    assert pol.module.value is not None and pol._planner.cost.value_head is pol.module.value


# ----------------------------------------------------------------------------- plan
def test_baseline_stages_run_last_with_their_own_settings():
    import yaml

    stages = yaml.safe_load((REPO / "release" / "p6" / "run_plan.yaml").read_text())["stages"]
    ids = [s["id"] for s in stages]
    train_ids = [i for i in ids if i.startswith("train_")]
    assert train_ids[-2:] == ["train_law_main", "train_tdmpc_main"]
    law = next(s for s in stages if s["id"] == "train_law_main")["argv"]
    td = next(s for s in stages if s["id"] == "train_tdmpc_main")["argv"]
    assert law[law.index("--mode") + 1] == "law" and law[law.index("--profile") + 1] == "gpu_main"
    assert td[td.index("--mode") + 1] == "wm" and td[td.index("--profile") + 1] == "abl_tdmpc"
    assert "--lambda-from" not in law and "--lambda-from" not in td


# ----------------------------------------------------------------------------- method folders
METHODS = REPO / "src" / "openrealityview" / "methods"


def test_each_method_has_its_own_folder_readme_and_entry_points():
    import openrealityview.methods.jepa_sigreg as jepa
    import openrealityview.methods.law_style as law
    import openrealityview.methods.tdmpc_style as td

    for name in ("jepa_sigreg", "law_style", "tdmpc_style"):
        assert (METHODS / name / "README.md").is_file() and (METHODS / name / "__init__.py").is_file()
    assert jepa.PROFILE == "gpu_main" and td.PROFILE == "abl_tdmpc" and law.MODE == "law"
    assert not (REPO / "src" / "openrealityview" / "worldmodel" / "law.py").exists()
    from openrealityview.worldmodel import heads

    assert not hasattr(heads, "ValueHead")  # method-specific code lives in methods/, not in the shared modules


def test_method_modules_import_no_simulator_oracle_or_target_code():
    import ast

    forbidden = ("openrealityview.sim", "openrealityview.datasets", "metadrive", "panda3d", "p6_oracle_loader")
    for path in METHODS.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for n in names:
                assert not n.startswith(forbidden), (path, n)
        assert "targets/" not in path.read_text(encoding="utf-8"), path


# ----------------------------------------------------------------------------- planner device handling
def test_planner_cost_returns_cpu_costs_and_runs_on_cuda_when_available():
    from openrealityview.worldmodel.trainer import WorldModelSystem, build_planner

    cfg = _cfg("gpu_main")
    cfg["planner"] = dict(cfg["planner"], population=16, elites=4, iterations=2)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    results = {}
    for dev in devices:
        torch.manual_seed(0)
        sys_ = WorldModelSystem(cfg).to(dev).eval()
        planner = build_planner(cfg, sys_)
        k = cfg["encoder"]["grid"][0] * cfg["encoder"]["grid"][1]
        tokens = torch.randn(6, k, cfg["encoder"]["enc_dim"], generator=torch.Generator().manual_seed(1)).to(dev)
        planner.reset()
        action, info = planner.act(tokens, np.zeros(11, np.float32))
        assert action.shape == (2,) and info["top_k_costs"].device.type == "cpu"
        results[dev] = action
    if "cuda" in results:
        assert np.allclose(results["cpu"], results["cuda"], atol=1e-3)
