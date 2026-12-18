"""P6 world model: token-grid pooling (cache 2x4 -> model 2x2 at load time) and the cpu_eval profile wiring."""

from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from openrealityview.worldmodel import (  # noqa: E402
    StubEncoder,
    WorldModelSystem,
    build_optimizer,
    load_config,
    wm_train_step,
)
from openrealityview.worldmodel.tokens import PooledEncoder, grid_tuple, pool_tokens  # noqa: E402

CONFIG = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "configs", "p6_worldmodel.yaml"))


def test_pool_2x4_to_2x2_is_mean_of_adjacent_column_pairs_in_row_major_order():
    # token k = row * 4 + col; value encodes (row, col) so the expected pooled tokens are easy to write down
    x = torch.zeros(1, 8, 3)
    for r in range(2):
        for c in range(4):
            x[0, r * 4 + c] = float(10 * r + c)
    y = pool_tokens(x, (2, 4), (2, 2))
    assert y.shape == (1, 4, 3)
    expect = [[0.5, 2.5], [10.5, 12.5]]  # (row 0: mean(0,1), mean(2,3)); (row 1: mean(10,11), mean(12,13))
    got = y[0, :, 0].reshape(2, 2).tolist()
    flat_got = [v for row in got for v in row]
    flat_expect = [v for row in expect for v in row]
    assert flat_got == pytest.approx(flat_expect)


def test_pool_matches_adaptive_avg_pool_and_is_identity_for_equal_grids():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(5, 8, 7, generator=g)
    y = pool_tokens(x, (2, 4), (2, 2))
    ref = F.adaptive_avg_pool2d(x.reshape(5, 2, 4, 7).permute(0, 3, 1, 2), (2, 2)).permute(0, 2, 3, 1)
    assert torch.allclose(y, ref.reshape(5, 4, 7), atol=1e-6)
    assert pool_tokens(x, (2, 4), (2, 4)) is x
    with pytest.raises(ValueError):
        pool_tokens(x, (2, 3), (2, 2))  # 8 tokens do not form a 2x3 grid


def test_grid_tuple_validates():
    assert grid_tuple([2, 4]) == (2, 4)
    with pytest.raises(ValueError):
        grid_tuple([2])
    with pytest.raises(ValueError):
        grid_tuple([0, 2])


def test_pooled_encoder_gives_model_grid_tokens_from_images():
    enc = StubEncoder(out_dim=16, seed=0, grid=(2, 4))
    pooled = PooledEncoder(enc, (2, 2))
    assert pooled.n_tokens == 4 and pooled.enc_dim == 16 and pooled.n_cams == 6
    images = torch.randint(0, 255, (2, 6, 3, 72, 128), dtype=torch.uint8)
    tok = pooled.encode(images)
    assert tuple(tok.shape) == (2, 6, 4, 16)
    assert torch.allclose(tok, pool_tokens(enc.encode(images), (2, 4), (2, 2)), atol=1e-6)
    assert not any(p.requires_grad for p in pooled.parameters())  # frozen stays frozen through the wrapper


def test_cpu_eval_profile_uses_pooled_tokens_and_two_layer_one_frame_history():
    cfg = load_config(CONFIG, "cpu_eval")
    assert cfg["encoder"]["grid"] == [2, 2] and cfg["encoder"]["cache_grid"] == [2, 4]
    assert cfg["world_model"]["n_layers"] == 2 and cfg["world_model"]["history"] == 1
    assert cfg["planner"]["population"] <= 128 and cfg["planner"]["iterations"] == 6
    enc = StubEncoder(out_dim=cfg["encoder"]["enc_dim"], seed=0, grid=(2, 4))
    system = WorldModelSystem(cfg, encoder=enc)  # cache grid 2x4 -> model grid 2x2 (wrapped)
    assert isinstance(system.encoder, PooledEncoder)
    assert system.wm.K == 4 and system.wm.S == 24 and system.heads.pool.pos.shape[0] == 24
    assert len(system.wm.predictor.layers) == 2


def test_pooled_system_trains_on_pooled_cached_features_and_rejects_wrong_cache_grid():
    cfg = load_config(CONFIG, "cpu_eval")
    feats = torch.randn(2, 3, 6, 4, cfg["encoder"]["enc_dim"], generator=torch.Generator().manual_seed(0))
    batch = {"feats": feats, "actions": torch.rand(2, 2, 2) * 2 - 1, "nav": torch.randn(2, 3, 11),
             "collision": torch.zeros(2, 3), "offroad": torch.zeros(2, 3), "progress": torch.zeros(2, 3),
             "occupancy": torch.zeros(2, 3, 2, 240, 160, dtype=torch.uint8)}
    system = WorldModelSystem(cfg)  # features cached: no encoder object
    out = wm_train_step(system, batch, build_optimizer(system, lr=1e-3), grad_clip=1.0)
    assert out["total"] == out["total"]  # finite (not NaN)
    bad = StubEncoder(out_dim=cfg["encoder"]["enc_dim"], seed=0, grid=(2, 2))  # wrong cache grid
    with pytest.raises(ValueError, match="cache_grid"):
        WorldModelSystem(cfg, encoder=bad)
