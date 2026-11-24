"""P26 CPU smoke: one forward/backward step of the LSS-BEV baseline on a tiny batch from the fixture.

Scope: tiny resolution (72x128 input, T=2; BEV grid as configured), batch 1 and 2, ONE optimizer-free step.
Not training. Labels: SYNTHETIC_FIXTURE, NEURAL_UNTRAINED.

Checks
  * inputs come from the loader (allow-list), targets/masks come from the loader's label path;
  * loss is finite; every parameter tensor receives a finite gradient; the parameters with an all-zero gradient
    are exactly the ones documented below (frozen / unsupervised), no others;
  * per-sample ego warp grids (B, T-1, R, C, 2): batch row i equals the single-sample run with its own grid;
  * runtime bound for one step on CPU (generous, shared machine).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]
FIXTURE_SCENE = REPO / "examples" / "fixture" / "scenes" / "scene_0000"
TRAIN_CFG = REPO / "configs" / "train_bev.yaml"

from openrealityview.models.lss_bev import LSSBEV  # noqa: E402
from openrealityview.training import baseline as BL  # noqa: E402
from openrealityview.training import data as D  # noqa: E402

#: Upper bound for ONE forward+loss+backward step at 72x128, T=2, B<=2 on the CPU (4 threads). Generous on purpose.
STEP_SECONDS_MAX = 60.0
#: Parameters whose gradient is exactly zero in the baseline loss. Heads 2.. (semantic K=8 and uncertainty) are not
#: supervised: the teacher has a 3-class occupancy and no uncertainty target. Entries are the head-conv row slices.
EXPECTED_ZERO_GRAD_PARAMS: set = set()


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


@pytest.fixture(scope="module")
def tiny_cfg():
    return D.tiny_config(yaml.safe_load(TRAIN_CFG.read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def source(tiny_cfg):
    if not FIXTURE_SCENE.is_dir():
        pytest.skip("fixture scene missing")
    return D.BevSceneSource(FIXTURE_SCENE, tiny_cfg)


def _to_torch(d):
    return {k: torch.as_tensor(v) for k, v in d.items()}


@pytest.mark.parametrize("indices", [[5], [5, 12]], ids=["B1", "B2"])
def test_one_cpu_forward_backward_step(source, tiny_cfg, indices):
    torch.set_num_threads(4)
    inputs, targets, masks = D.collate([source.sample(i) for i in indices])
    torch.manual_seed(0)
    model = LSSBEV.from_config(tiny_cfg).train()
    x = _to_torch(inputs)
    t0 = time.perf_counter()
    out = BL.model_forward(model, x)
    loss = BL.bev_loss(out, targets, masks)
    loss["total"].backward()
    elapsed = time.perf_counter() - t0

    assert torch.isfinite(loss["total"]), float(loss["total"].detach())
    assert all(torch.isfinite(v).all() for v in out.values())
    params = dict(model.named_parameters())
    missing = [n for n, p in params.items() if p.grad is None]
    assert missing == [], f"no gradient for {missing}"
    nonfinite = [n for n, p in params.items() if not torch.isfinite(p.grad).all()]
    assert nonfinite == [], f"non-finite gradient in {nonfinite}"
    zero = sorted(n for n, p in params.items() if float(p.grad.abs().sum()) == 0.0)
    assert set(zero) == EXPECTED_ZERO_GRAD_PARAMS, f"unexpected zero-gradient parameters: {zero}"
    assert elapsed < STEP_SECONDS_MAX, f"step took {elapsed:.1f} s (bound {STEP_SECONDS_MAX} s)"


def test_heads_row_gradients_match_supervision(source, tiny_cfg):
    """Rows 0 (drivable) and 1 (dynamic) of the 1x1 head get gradient; rows 2.. (semantic, uncertainty) do not."""
    inputs, targets, masks = D.collate([source.sample(5)])
    torch.manual_seed(0)
    model = LSSBEV.from_config(tiny_cfg).train()
    out = BL.model_forward(model, _to_torch(inputs))
    BL.bev_loss(out, targets, masks)["total"].backward()
    g = model.heads.weight.grad.abs().sum(dim=(1, 2, 3))
    assert float(g[0]) > 0 and float(g[1]) > 0
    assert float(g[2:].sum()) == 0.0


def test_per_sample_warp_grids_are_batch_independent(source, tiny_cfg):
    """Eval-mode batch of 2 with two DIFFERENT ego motions equals two single-sample runs."""
    samples = [source.sample(5), source.sample(12)]
    assert not np.allclose(samples[0].inputs["warp_grids"], samples[1].inputs["warp_grids"]), "fixture motions equal"
    inputs, _, _ = D.collate(samples)
    torch.manual_seed(0)
    model = LSSBEV.from_config(tiny_cfg).eval()
    with torch.no_grad():
        batch = BL.model_forward(model, _to_torch(inputs))
        for i, s in enumerate(samples):
            single_inputs, _, _ = D.collate([s])          # batch axis of 1, as in the batch run
            single = BL.model_forward(model, _to_torch(single_inputs))
            for k in batch:
                assert torch.allclose(batch[k][i:i + 1], single[k], atol=1e-5), (k, i)


def test_shared_warp_grids_still_accepted(source, tiny_cfg):
    """Backward compatibility: (T-1, R, C, 2) shared grids equal the same grids repeated per sample."""
    s = source.sample(5)
    torch.manual_seed(0)
    model = LSSBEV.from_config(tiny_cfg).eval()
    one, _, _ = D.collate([s])
    with torch.no_grad():
        shared = _to_torch(one)
        shared["warp_grids"] = shared["warp_grids"][0]            # (T-1, R, C, 2): shared by the batch
        rep = dict(shared)
        rep["images"] = torch.cat([shared["images"], shared["images"]])
        rep["warp_grids"] = torch.stack([shared["warp_grids"], shared["warp_grids"]])
        o_shared = BL.model_forward(model, shared)
        o_rep = BL.model_forward(model, rep)
    for k in o_shared:
        assert torch.allclose(o_rep[k][0:1], o_shared[k], atol=1e-5), k
        assert torch.allclose(o_rep[k][1:2], o_shared[k], atol=1e-5), k


def test_loss_on_fixed_batch_is_deterministic(source, tiny_cfg):
    inputs, targets, masks = D.collate([source.sample(5), source.sample(12)])
    vals = []
    for _ in range(2):
        torch.manual_seed(0)
        model = LSSBEV.from_config(tiny_cfg).train()
        loss = BL.bev_loss(BL.model_forward(model, _to_torch(inputs)), targets, masks)["total"]
        vals.append(float(loss.detach()))
    assert vals[0] == vals[1]
