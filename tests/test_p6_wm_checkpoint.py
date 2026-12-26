"""P6 world model: checkpoint save/load contract (load_policy), round trip vs the in-memory policy, rejection paths,
input validation, and episode repeatability. CPU only, cpu_eval profile, stub encoder, no downloads."""

from __future__ import annotations

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from openrealityview.worldmodel import (  # noqa: E402
    StubEncoder,
    WorldModelSystem,
    build_bc_policy,
    build_optimizer,
    build_planner,
    load_config,
    seed_everything,
    wm_train_step,
    bc_train_step,
)
from openrealityview.worldmodel.checkpoint import load_policy, plain, save_checkpoint, state_sha256  # noqa: E402
from openrealityview.worldmodel.tokens import PooledEncoder  # noqa: E402

CONFIG = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "configs", "p6_worldmodel.yaml"))
CAMS = 6


def _images(seed=0):
    return np.random.default_rng(seed).integers(0, 256, size=(CAMS, 3, 144, 256), dtype=np.uint8)


def _nav(seed=0):
    return np.random.default_rng(seed + 7).standard_normal(11).astype(np.float32)


def _enc_spec(enc: StubEncoder) -> dict:
    return {"name": "stub", "kwargs": {"out_dim": 32, "seed": 0, "grid": [2, 4]}, "enc_dim": 32, "grid": [2, 4],
            "cache_grid": [2, 4], "weights_sha256": state_sha256(enc)}


def _feat_batch(cfg, b=2, t=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"feats": torch.randn(b, t, CAMS, 4, cfg["encoder"]["enc_dim"], generator=g),  # pooled (model grid 2x2)
            "actions": torch.rand(b, t - 1, 2, generator=g) * 2 - 1, "nav": torch.randn(b, t, 11, generator=g),
            "collision": torch.zeros(b, t), "offroad": torch.zeros(b, t), "progress": torch.zeros(b, t),
            "occupancy": torch.zeros(b, t, 2, 240, 160, dtype=torch.uint8)}


def _wm_system(cfg, enc):
    seed_everything(0)
    system = WorldModelSystem(cfg, encoder=enc)  # encoder is wrapped into PooledEncoder (2x4 -> 2x2)
    opt = build_optimizer(system, lr=1e-3)
    for _ in range(2):
        wm_train_step(system, _feat_batch(cfg), opt, grad_clip=1.0)
    return system


def test_wm_checkpoint_round_trip_matches_the_in_memory_planner(tmp_path):
    cfg = load_config(CONFIG, "cpu_eval")
    enc = StubEncoder(out_dim=32, seed=0, grid=(2, 4))
    system = _wm_system(cfg, enc)
    meta = {"encoder": _enc_spec(enc), "profile": "cpu_eval", "label": "CPU_SMOKE_PLUMBING_ONLY", "step": 2,
            "seed": 0}
    path = save_checkpoint(tmp_path / "wm.pt", system, cfg, meta)
    assert path.exists() and not (tmp_path / "wm.pt.tmp").exists()

    mem = build_planner(cfg, system)  # in-memory policy: same trained system, same encoder object
    loaded = load_policy(path, device="cpu")
    assert loaded.mode == "wm" and loaded.label == "CPU_SMOKE_PLUMBING_ONLY"
    assert isinstance(loaded.module.encoder, PooledEncoder) and loaded.module.encoder.n_tokens == 4
    mem.reset()
    loaded.reset()
    for k in range(3):
        a_mem, _ = mem.act(_images(k), _nav(k))
        a_load, info = loaded.act(_images(k), _nav(k))
        assert a_load.dtype == np.float32 and a_load.shape == (2,)
        np.testing.assert_array_equal(a_mem, a_load)
        assert "best_cost" in info


def test_bc_checkpoint_round_trip_matches_the_in_memory_policy(tmp_path):
    cfg = load_config(CONFIG, "cpu_eval")
    enc = StubEncoder(out_dim=32, seed=0, grid=(2, 4))
    policy = build_bc_policy(cfg, encoder=PooledEncoder(enc, (2, 2)))
    opt = build_optimizer(policy, lr=1e-3)
    batch = _feat_batch(cfg)
    for _ in range(2):
        bc_train_step(policy, opt, dict(batch, actions=batch["actions"]), n_hist=1, chunk=1)
    path = save_checkpoint(tmp_path / "bc.pt", policy, cfg, {"encoder": _enc_spec(enc), "profile": "cpu_eval"})
    loaded = load_policy(path, device="cpu")
    assert loaded.mode == "bc"
    for k in range(2):
        a_mem, _ = policy.act(_images(k), _nav(k))
        a_load, _ = loaded.act(_images(k), _nav(k))
        np.testing.assert_array_equal(a_mem, a_load)
    loaded.reset()  # BC is memoryless; reset must be a harmless no-op


def test_episode_actions_are_repeatable_after_reset(tmp_path):
    cfg = load_config(CONFIG, "cpu_eval")
    enc = StubEncoder(out_dim=32, seed=0, grid=(2, 4))
    path = save_checkpoint(tmp_path / "wm.pt", _wm_system(cfg, enc), cfg, {"encoder": _enc_spec(enc),
                                                                           "profile": "cpu_eval"})
    pol = load_policy(path)
    runs = []
    for _ in range(2):
        pol.reset()
        runs.append([pol.act(_images(k), _nav(k))[0].tolist() for k in range(3)])
    assert runs[0] == runs[1]


def test_checkpoint_stores_only_plain_data_and_no_encoder_tensors(tmp_path):
    cfg = load_config(CONFIG, "cpu_eval")
    enc = StubEncoder(out_dim=32, seed=0, grid=(2, 4))
    path = save_checkpoint(tmp_path / "wm.pt", _wm_system(cfg, enc), cfg, {"encoder": _enc_spec(enc),
                                                                           "profile": "cpu_eval", "step": 2})
    payload = torch.load(path, map_location="cpu", weights_only=True)  # no pickled code needed
    assert payload["format"] == "orv-p6-checkpoint" and payload["mode"] == "wm"
    assert not any(k.startswith("encoder.") for k in payload["state_dict"])
    assert payload["encoder"]["name"] == "stub" and payload["meta"]["step"] == 2
    assert payload["cfg"]["encoder"]["cache_grid"] == [2, 4]


def test_save_rejects_non_plain_metadata_and_bad_encoder_specs(tmp_path):
    cfg = load_config(CONFIG, "cpu_eval")
    enc = StubEncoder(out_dim=32, seed=0, grid=(2, 4))
    system = WorldModelSystem(cfg)
    with pytest.raises(TypeError):
        save_checkpoint(tmp_path / "a.pt", system, cfg, {"encoder": _enc_spec(enc), "bad": object()})
    with pytest.raises(ValueError, match="encoder"):
        save_checkpoint(tmp_path / "b.pt", system, cfg, {"profile": "cpu_eval"})
    with pytest.raises(ValueError, match="cannot be rebuilt"):
        save_checkpoint(tmp_path / "c.pt", system, cfg, {"encoder": {"name": "scratch_cnn", "kwargs": {}}})
    with pytest.raises(TypeError):
        save_checkpoint(tmp_path / "d.pt", torch.nn.Linear(2, 2), cfg, {"encoder": _enc_spec(enc)})
    assert plain({"a": np.float32(1.5), "b": (1, 2), "c": None, "d": True}) == {"a": 1.5, "b": [1, 2], "c": None,
                                                                              "d": True}


def test_load_refuses_encoder_weights_that_differ_from_the_recorded_hash(tmp_path):
    cfg = load_config(CONFIG, "cpu_eval")
    enc = StubEncoder(out_dim=32, seed=0, grid=(2, 4))
    spec = _enc_spec(enc)
    spec["weights_sha256"] = "0" * 64
    path = save_checkpoint(tmp_path / "wm.pt", WorldModelSystem(cfg), cfg, {"encoder": spec, "profile": "cpu_eval"})
    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_policy(path)


def test_load_rejects_missing_and_foreign_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_policy(tmp_path / "nope.pt")
    foreign = tmp_path / "foreign.pt"
    torch.save({"format": "something-else", "format_version": 1}, foreign)
    with pytest.raises(ValueError, match="not a"):
        load_policy(foreign)


def test_act_validates_images_and_nav(tmp_path):
    cfg = load_config(CONFIG, "cpu_eval")
    enc = StubEncoder(out_dim=32, seed=0, grid=(2, 4))
    path = save_checkpoint(tmp_path / "wm.pt", WorldModelSystem(cfg), cfg, {"encoder": _enc_spec(enc),
                                                                           "profile": "cpu_eval"})
    pol = load_policy(path)
    with pytest.raises(ValueError, match="REQUIRED_CAMERA_NAMES"):
        pol.act(np.zeros((5, 3, 144, 256), np.uint8), _nav())
    with pytest.raises(TypeError, match="uint8"):
        pol.act(np.zeros((6, 3, 144, 256), np.float32), _nav())
    with pytest.raises(ValueError, match="nav"):
        pol.act(_images(), np.zeros(10, np.float32))
    with pytest.raises(ValueError, match="misses cameras"):
        pol.act({"front": np.zeros((144, 256, 3), np.uint8)}, _nav())
    # the camera-dict form is accepted and equals the stacked form
    names = ("front", "front_left", "front_right", "rear", "rear_left", "rear_right")
    imgs = _images(3)
    d = {n: np.ascontiguousarray(imgs[i].transpose(1, 2, 0)) for i, n in enumerate(names)}
    pol.reset()
    a_dict, _ = pol.act(d, _nav(3))
    pol.reset()
    a_arr, _ = pol.act(imgs, _nav(3))
    np.testing.assert_array_equal(a_dict, a_arr)
