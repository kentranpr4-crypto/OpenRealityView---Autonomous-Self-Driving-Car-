"""Policy isolation tests: the policy receives observation-derived inputs only (AST scan, stacking, untrained wiring)."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from openrealityview.closed_loop.policies import (
    ConstantPolicy,
    ExpertPolicy,
    ModelPolicy,
    PolicyInputs,
    RandomPolicy,
    build_policy,
    make_policy_inputs,
)
from openrealityview.geometry.calibration import REQUIRED_CAMERA_NAMES

REPO = Path(__file__).resolve().parents[1]
CLOSED_LOOP = REPO / "src" / "openrealityview" / "closed_loop"

#: Modules the closed-loop package must never import (oracle / label / target code paths; AGENTS.md rule 1).
FORBIDDEN_MODULE_PARTS = ("p6_oracle_loader", "oracle_loader", "oracle_schema", "synthetic", "targets")


def _imports_of(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mods = []
    names = []
    strings = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods.append("." * node.level + (node.module or ""))
            names += [a.name for a in node.names]
        elif isinstance(node, ast.Name):
            names.append(node.id)
        elif isinstance(node, ast.Attribute):
            names.append(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            strings.append(node.value)
    return mods, names, strings


@pytest.mark.parametrize("module", ["policies.py", "harness.py", "metrics.py", "config.py", "gpu_gate.py"])
def test_closed_loop_modules_never_import_oracle_or_label_code(module):
    mods, names, strings = _imports_of(CLOSED_LOOP / module)
    for m in mods:
        for bad in FORBIDDEN_MODULE_PARTS:
            assert bad not in m, f"{module} imports {m!r} (forbidden: {bad})"
    for n in names:
        assert n != "P6Supervision", f"{module} references P6Supervision"
    for s in strings:
        assert "targets/" not in s, f"{module} mentions a targets/ path"


def test_policies_module_has_no_simulator_or_supervision_dependency_at_all():
    mods, names, _ = _imports_of(CLOSED_LOOP / "policies.py")
    assert not any("sim" in m.split(".") for m in mods), mods
    assert "P6Supervision" not in names and "P6Observation" not in names
    text = (CLOSED_LOOP / "policies.py").read_text(encoding="utf-8")
    assert "targets/" not in text


def _obs(images, nav=None, frame_id=3):
    return SimpleNamespace(frame_id=frame_id, images=images,
                           nav=np.arange(11, dtype=np.float64) if nav is None else nav)


def test_stacking_follows_required_camera_order_regardless_of_dict_order():
    shuffled = list(REQUIRED_CAMERA_NAMES)[::-1]
    images = {n: np.full((5, 7, 3), i, np.uint8) for i, n in enumerate(REQUIRED_CAMERA_NAMES)}
    images_reordered = {n: images[n] for n in shuffled}
    inp = make_policy_inputs(_obs(images_reordered))
    assert inp.images.shape == (6, 3, 5, 7) and inp.images.dtype == np.uint8
    for i, name in enumerate(REQUIRED_CAMERA_NAMES):
        assert np.all(inp.images[i] == i), name  # HxWx3 -> 3xHxW and camera i in slot i
    assert inp.nav.dtype == np.float32 and inp.nav.shape == (11,)
    assert inp.frame_id == 3


def test_missing_camera_and_bad_dtype_are_rejected():
    images = {n: np.zeros((4, 4, 3), np.uint8) for n in REQUIRED_CAMERA_NAMES[:-1]}
    with pytest.raises(ValueError, match="no camera"):
        make_policy_inputs(_obs(images))
    bad = {n: np.zeros((4, 4, 3), np.float32) for n in REQUIRED_CAMERA_NAMES}
    with pytest.raises(ValueError, match="uint8"):
        make_policy_inputs(_obs(bad))


def test_physics_only_observation_gives_no_images():
    inp = make_policy_inputs(_obs({}))
    assert inp.images is None


def test_make_policy_inputs_reads_only_three_attributes():
    class Strict:
        frame_id = 0
        nav = np.zeros(11)

        def __init__(self):
            self.images = {n: np.zeros((2, 2, 3), np.uint8) for n in REQUIRED_CAMERA_NAMES}
            self.expert_action = np.ones(2)  # must never be read or forwarded
            self.crash_vehicle = True

        def __getattribute__(self, name):
            if name in ("supervision", "expert_action", "crash_vehicle"):
                raise AssertionError(f"read forbidden attribute {name}")
            return object.__getattribute__(self, name)

    inp = make_policy_inputs(Strict())
    assert set(vars(inp)) == {"frame_id", "images", "nav"}


def test_random_policy_is_deterministic_per_episode_and_in_range():
    a, b = RandomPolicy(seed=4), RandomPolicy(seed=4)
    a.reset(episode_seed=1000)
    b.reset(episode_seed=1000)
    seq_a = [a.act(None)[0] for _ in range(5)]
    seq_b = [b.act(None)[0] for _ in range(5)]
    assert all(np.array_equal(x, y) for x, y in zip(seq_a, seq_b))
    b.reset(episode_seed=1001)
    assert not np.array_equal(seq_a[0], b.act(None)[0])
    assert all(np.all(np.abs(x) <= 1.0) for x in seq_a)


def test_constant_policy_validates_its_action():
    p = ConstantPolicy((0.0, 0.2))
    act, _ = p.act(None)
    assert act.tolist() == [0.0, 0.2]
    with pytest.raises(ValueError):
        ConstantPolicy((0.0, 1.5))
    with pytest.raises(ValueError):
        ConstantPolicy((0.0,))


def test_expert_is_privileged_and_needs_a_bound_source():
    e = ExpertPolicy()
    assert e.privileged is True and e.name == "expert"
    with pytest.raises(RuntimeError, match="no privileged source"):
        e.act(None)
    e.bind_privileged(lambda: np.array([0.5, -0.5]))
    act, info = e.act(None)
    assert act.tolist() == [0.5, -0.5] and info == {}


def test_model_policy_gets_images_and_nav_and_compacts_info():
    seen = {}

    class Model:
        def reset(self):
            seen["reset"] = True

        def act(self, images, nav):
            seen["shapes"] = (images.shape, nav.shape)
            return np.array([0.1, -0.2], np.float32), {
                "best_cost": 2.5, "top_k_costs": np.array([1.0, 2.0]), "big": np.zeros(1000), "name": "x"}

    mp = ModelPolicy("wm", Model())
    mp.reset(episode_seed=3)
    act, info = mp.act(PolicyInputs(frame_id=0, images=np.zeros((6, 3, 4, 4), np.uint8),
                                    nav=np.zeros(11, np.float32)))
    assert seen["reset"] is True and seen["shapes"] == ((6, 3, 4, 4), (11,))
    assert act.dtype == np.float64 and np.allclose(act, [0.1, -0.2], atol=1e-6)
    assert info["best_cost"] == 2.5 and info["top_k_costs"] == [1.0, 2.0] and info["name"] == "x"
    assert "big" not in info  # large arrays are dropped from the record


def test_model_policy_refuses_to_run_without_images():
    mp = ModelPolicy("bc", SimpleNamespace(act=lambda i, n: (np.zeros(2), {})))
    with pytest.raises(ValueError, match="rendering"):
        mp.act(PolicyInputs(frame_id=0, images=None, nav=np.zeros(11, np.float32)))


def test_build_policy_non_model_kinds_and_checkpoint_guards(tmp_path):
    p, info = build_policy("random", checkpoint=None, random_seed=0)
    assert p.name == "random" and info["untrained"] is False
    with pytest.raises(FileNotFoundError):
        build_policy("bc", checkpoint=str(tmp_path / "missing.pt"), wm_config={})
    with pytest.raises(ValueError):
        build_policy("nope", checkpoint=None)


def _cpu_smoke_cfg():
    from openrealityview.worldmodel.trainer import load_config

    return load_config(str(REPO / "configs" / "p6_worldmodel.yaml"), "cpu_smoke")


def test_untrained_bc_and_wm_are_built_from_config_and_labelled_untrained():
    cfg = _cpu_smoke_cfg()
    images = np.random.default_rng(0).integers(0, 255, size=(6, 3, 144, 256), dtype=np.uint8)
    nav = np.linspace(-1.0, 1.0, 11, dtype=np.float32)
    for kind in ("bc", "wm"):
        policy, info = build_policy(kind, checkpoint="none", wm_config=cfg)
        assert info["untrained"] is True and info["checkpoint"] is None
        policy.reset(episode_seed=0)
        act, meta = policy.act(PolicyInputs(frame_id=0, images=images, nav=nav))
        assert act.shape == (2,) and np.all(np.isfinite(act))
        assert np.all(np.abs(act) <= 1.0 + 1e-6), kind
        assert isinstance(meta, dict)
    # the same call twice gives the same action (seeded model, deterministic CEM generator)
    p1, _ = build_policy("wm", checkpoint="none", wm_config=cfg)
    p2, _ = build_policy("wm", checkpoint="none", wm_config=cfg)
    a1, _ = p1.act(PolicyInputs(frame_id=0, images=images, nav=nav))
    a2, _ = p2.act(PolicyInputs(frame_id=0, images=images, nav=nav))
    assert np.allclose(a1, a2)


def test_wm_policy_info_is_json_friendly():
    import json

    cfg = _cpu_smoke_cfg()
    policy, _ = build_policy("wm", checkpoint="none", wm_config=cfg)
    images = np.zeros((6, 3, 144, 256), np.uint8)
    _, info = policy.act(PolicyInputs(frame_id=0, images=images, nav=np.zeros(11, np.float32)))
    assert "best_cost" in info and "top_k_costs" in info
    json.dumps(info)  # must serialise


def test_checkpoint_from_an_untrained_model_stays_labelled_untrained(tmp_path):
    """Integration with the world-model peer's checkpoint format (skipped if that module is absent)."""
    pytest.importorskip("openrealityview.worldmodel.checkpoint")
    import torch

    from openrealityview.worldmodel.checkpoint import save_checkpoint, state_sha256
    from openrealityview.worldmodel.encoders import build_encoder
    from openrealityview.worldmodel.trainer import WorldModelSystem

    cfg = _cpu_smoke_cfg()
    torch.manual_seed(0)
    enc = build_encoder("stub", out_dim=32, n_cams=6, grid=(2, 4), seed=0)
    spec = {"name": "stub", "kwargs": {"out_dim": 32, "n_cams": 6, "grid": [2, 4], "seed": 0},
            "enc_dim": 32, "grid": [2, 4], "cache_grid": [2, 4], "weights_sha256": state_sha256(enc)}
    path = save_checkpoint(tmp_path / "wm.pt", WorldModelSystem(cfg, enc), cfg,
                           {"mode": "wm", "encoder": spec, "label": "UNTRAINED_TEST"})
    policy, info = build_policy("wm", checkpoint=str(path), device="cpu")
    assert info["untrained"] is True and info["checkpoint_sha256"]
    images = np.zeros((6, 3, 144, 256), np.uint8)
    act, _ = policy.act(PolicyInputs(frame_id=0, images=images, nav=np.zeros(11, np.float32)))
    assert act.shape == (2,) and np.all(np.abs(act) <= 1.0 + 1e-6)
