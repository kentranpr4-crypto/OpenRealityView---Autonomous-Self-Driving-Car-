"""P6 world model: collapse diagnostics (embedding_stats) and parameter accounting."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from openrealityview.worldmodel.diagnostics import count_parameters, embedding_stats, parameter_table  # noqa: E402


def test_embedding_stats_separates_isotropic_collapsed_and_rank_one():
    g = torch.Generator().manual_seed(0)
    iso = embedding_stats(torch.randn(4096, 16, generator=g))
    const = embedding_stats(torch.ones(4096, 16))
    rank1 = embedding_stats(torch.randn(4096, 1, generator=g) @ torch.randn(1, 16, generator=g))
    assert iso["mean_std"] == pytest.approx(1.0, abs=0.05)
    assert iso["effective_rank"] > 13.0  # close to d = 16 for isotropic data
    assert const["mean_std"] == pytest.approx(0.0, abs=1e-12)
    assert const["effective_rank"] == 0.0
    assert rank1["effective_rank"] == pytest.approx(1.0, abs=1e-3)
    assert iso["n"] == 4096 and iso["dim"] == 16


def test_embedding_stats_flattens_leading_dims_and_rejects_one_sample():
    z = torch.randn(2, 3, 5, 8)
    st = embedding_stats(z)
    assert st["n"] == 30 and st["dim"] == 8
    with pytest.raises(ValueError):
        embedding_stats(torch.randn(1, 8))


def test_parameter_accounting_counts_frozen_parameters_separately():
    lin = torch.nn.Linear(4, 4)
    lin.weight.requires_grad_(False)
    assert count_parameters(lin) == 20
    assert count_parameters(lin, trainable_only=True) == 4
    table = parameter_table({"lin": lin})
    assert table == {"lin": {"total": 20, "trainable": 4}}
