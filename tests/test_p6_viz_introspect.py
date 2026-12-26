"""P6 Reality View: planner introspection (worldmodel/introspect.py) and the KINEMATIC_APPROX model.

Fast, CPU, tiny random world model (cpu_smoke profile, no checkpoint needed):
  I1  per-candidate cost terms re-rolled through WorldModel/CostHeads sum to the planner's own top-k costs
      (with and without the smoothing terms), within 1e-4;
  I2  disabling the safety terms zeroes collision and off-road, and the total is progress + smoothing only;
  I3  imagined occupancy and drivable probability of the best plan equal the planner's own info fields;
  I4  kinematic model sanity (straight for zero steer, LEFT (+Y) for positive steer, rest at zero speed, speed cap);
  I5  the kinematic constants match the installed MetaDrive 0.4.3 source at the cited lines (skipped without .venv);
  I6  the module names no simulator, oracle or target data (the P6 leak scan also covers it).
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from openrealityview.worldmodel import introspect as I  # noqa: E402
from openrealityview.worldmodel.trainer import build_planner, load_config, seed_everything, WorldModelSystem  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "p6_worldmodel.yaml"
METADRIVE = REPO / ".venv" / "lib" / "python3.10" / "site-packages" / "metadrive"


def _tiny_planner(smooth_wm: float = 0.0, smooth_cem: float = 0.0, top_k: int = 6):
    seed_everything(0)
    cfg = load_config(str(CONFIG), "cpu_smoke")
    cfg["world_model"]["target_mode"] = "frozen"
    cfg["planner"]["iterations"] = 2
    cfg["planner"]["population"] = 16
    cfg["planner"]["elites"] = 4
    cfg["planner"]["horizon"] = 4
    cfg["planner"]["w_smooth"] = smooth_wm
    cfg["planner"]["smooth_weight"] = smooth_cem
    system = WorldModelSystem(cfg)
    planner = build_planner(cfg, system)
    planner.top_k = top_k
    return cfg, planner


def _obs(cfg):
    g = torch.Generator().manual_seed(7)
    return torch.randn(6, 8, cfg["encoder"]["enc_dim"], generator=g)


NAV = np.linspace(-1.0, 1.0, 11).astype(np.float32)


# ------------------------------------------------------------------ I1 / I2 / I3: planner agreement

@pytest.mark.parametrize("smooth_wm,smooth_cem", [(0.0, 0.0), (0.05, 0.02)])
def test_candidate_terms_reproduce_the_planner_top_k_costs(smooth_wm, smooth_cem):
    cfg, planner = _tiny_planner(smooth_wm, smooth_cem, top_k=6)
    _, info = planner.act(_obs(cfg), NAV)
    z = I.history_from_planner(planner)
    br = I.candidate_breakdown(planner, z, NAV, info["top_k_actions"])
    planner_totals = info["top_k_costs"].double().numpy()
    assert np.allclose(br["total"], planner_totals, rtol=0, atol=1e-4), (br["total"], planner_totals)
    # the four terms add up to the total (no hidden term); float32 arithmetic in the rollout bounds the gap at ~1e-7
    parts = br["collision"] + br["offroad"] + br["progress"] + br["smooth"]
    assert np.allclose(parts, br["total"], rtol=0, atol=1e-5)


def test_smoothing_terms_are_active_when_requested():
    cfg, planner = _tiny_planner(0.05, 0.02, top_k=4)
    _, info = planner.act(_obs(cfg), NAV)
    br = I.candidate_breakdown(planner, I.history_from_planner(planner), NAV, info["top_k_actions"])
    sq = (info["top_k_actions"][:, 1:] - info["top_k_actions"][:, :-1]).double().square().sum(dim=(1, 2)).numpy()
    assert np.allclose(br["smooth"], (0.05 + 0.02) * sq, atol=1e-9)
    assert float(np.max(br["smooth"])) > 0.0


def test_disabling_safety_removes_collision_and_offroad_terms():
    cfg, planner = _tiny_planner(0.0, 0.0, top_k=4)
    planner.cost.use_collision = False
    planner.cost.use_offroad = False
    _, info = planner.act(_obs(cfg), NAV)
    br = I.candidate_breakdown(planner, I.history_from_planner(planner), NAV, info["top_k_actions"])
    assert np.all(br["collision"] == 0.0) and np.all(br["offroad"] == 0.0)
    assert np.allclose(br["total"], br["progress"] + br["smooth"], atol=1e-12)
    assert np.allclose(br["total"], info["top_k_costs"].double().numpy(), atol=1e-4)


def test_imagined_occupancy_equals_the_planner_info():
    cfg, planner = _tiny_planner(0.0, 0.0, top_k=3)
    _, info = planner.act(_obs(cfg), NAV)
    cls, drv = I.imagined_occupancy(planner, I.history_from_planner(planner), NAV, info["best_plan"])
    assert cls.shape == (planner.cem.horizon, 60, 40) and cls.dtype == np.uint8
    assert np.array_equal(cls, info["imagined_occupancy"])
    assert np.allclose(drv, info["imagined_drivable"], atol=1e-6)
    assert set(np.unique(cls)).issubset({0, 1, 2})


def test_history_requires_an_act_first():
    _, planner = _tiny_planner()
    with pytest.raises(ValueError):
        I.history_from_planner(planner)


def test_quantized_probability_is_bounded_and_monotone():
    q = I.quantize_probability(np.array([-0.2, 0.0, 0.5, 1.0, 1.7]))
    assert q.dtype == np.uint8 and q.tolist() == [0, 0, 128, 255, 255]


# ------------------------------------------------------------------ I4: kinematic approximation

def test_zero_steer_drives_straight_along_plus_x():
    a = np.zeros((10, 2))
    out = I.kinematic_rollout(a, v0_mps=5.0, dt_s=0.2)
    assert np.allclose(out["xy"][:, 1], 0.0)
    assert np.allclose(out["heading"], 0.0)
    assert np.isclose(out["xy"][-1, 0], 5.0 * 0.2 * 10)


def test_positive_steer_turns_left_and_negative_turns_right():
    plus = I.kinematic_rollout(np.tile([0.5, 0.0], (10, 1)), v0_mps=5.0)
    minus = I.kinematic_rollout(np.tile([-0.5, 0.0], (10, 1)), v0_mps=5.0)
    assert plus["xy"][-1, 1] > 0.1 and plus["heading"][-1] > 0.0  # +Y is left (ORV ego convention)
    assert minus["xy"][-1, 1] < -0.1 and minus["heading"][-1] < 0.0
    assert np.isclose(plus["xy"][-1, 1], -minus["xy"][-1, 1])  # symmetric


def test_no_speed_and_no_throttle_means_no_motion():
    out = I.kinematic_rollout(np.tile([0.7, 0.0], (6, 1)), v0_mps=0.0)
    assert np.allclose(out["xy"], 0.0) and np.allclose(out["speed"], 0.0)


def test_speed_is_capped_and_never_negative():
    out = I.kinematic_rollout(np.tile([0.0, 1.0], (200, 1)), v0_mps=0.0, dt_s=0.2)
    assert float(out["speed"].max()) <= I.SPEED_CAP_MPS + 1e-9
    assert float(out["speed"].min()) >= 0.0
    brake = I.kinematic_rollout(np.tile([0.0, -1.0], (50, 1)), v0_mps=3.0, dt_s=0.2)
    assert float(brake["speed"].min()) >= 0.0


def test_batched_rollout_matches_single_rollouts():
    rng = np.random.default_rng(3)
    acts = rng.uniform(-1, 1, size=(4, 6, 2))
    batch = I.kinematic_rollout(acts, v0_mps=2.0)
    for k in range(4):
        single = I.kinematic_rollout(acts[k], v0_mps=2.0)
        assert np.allclose(batch["xy"][k], single["xy"])


# ------------------------------------------------------------------ I5: cited constants (MetaDrive source)

@pytest.mark.skipif(not METADRIVE.is_dir(), reason="MetaDrive not installed in .venv (constants cannot be cross-checked)")
def test_kinematic_constants_match_the_installed_metadrive_source():
    pg = (METADRIVE / "component" / "pg_space.py").read_text(encoding="utf-8").splitlines()
    vt = (METADRIVE / "component" / "vehicle" / "vehicle_type.py").read_text(encoding="utf-8").splitlines()
    assert "max_steering=ConstantSpace(40)" in pg[240], pg[240]          # pg_space.py:241
    assert "BoxSpace(750, 850)" in pg[238]                                 # pg_space.py:239
    assert "max_speed_km_h=ConstantSpace(80)" in pg[241]                   # pg_space.py:242
    assert "DEFAULT_VEHICLE = BASE_VEHICLE" in pg[243]                     # pg_space.py:244
    assert "MASS = 1100" in vt[18]                                         # vehicle_type.py:19
    assert "FRONT_WHEELBASE = 1.05234" in vt[20]                           # vehicle_type.py:21
    assert "REAR_WHEELBASE = 1.4166" in vt[21]                             # vehicle_type.py:22
    assert abs(I.WHEELBASE_M - (1.05234 + 1.4166)) < 1e-12
    assert I.MAX_STEER_DEG == 40.0
    assert abs(I.SPEED_CAP_MPS - 80.0 / 3.6) < 1e-12


def test_steering_sign_convention_is_cited_in_metadrive_source():
    if not METADRIVE.is_dir():
        pytest.skip("MetaDrive not installed")
    mc = (METADRIVE / "engine" / "core" / "manual_controller.py").read_text(encoding="utf-8").splitlines()
    # the left key increases steering (positive = left): manual_controller.py:86-88
    assert "elif left_key_pressed:" in mc[85]
    assert "self.steering += self.STEERING_INCREMENT" in mc[87]


# ------------------------------------------------------------------ I6: static content

def test_introspect_names_no_simulator_or_oracle_modules():
    src = (REPO / "src" / "openrealityview" / "worldmodel" / "introspect.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    mods = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods.append(node.module or "")
    for m in mods:
        assert not re.search(r"sim|oracle|synthetic|targets|server", m), m
    code_lines = [ln for ln in src.splitlines() if not ln.strip().startswith("#")]
    for token in ("targets/", "p6_step", "actors", "openrealityview.sim"):
        assert not any(token in ln for ln in code_lines), token
