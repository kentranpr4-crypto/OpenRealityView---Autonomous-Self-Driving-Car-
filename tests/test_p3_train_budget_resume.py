"""Cumulative budget across resume (S2) and best-checkpoint restore (S2). CPU only, mocked clock, no CUDA call.

The trainer's clock is injected (``P3Trainer.clock``), so "time spent" is controlled by the test.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

torch = pytest.importorskip("torch")

from openrealityview.training import p3_checkpoint as CK  # noqa: E402
from openrealityview.training import p3_trainer as T  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SMOKE_CFG = REPO / "configs" / "p3_cpu_smoke.yaml"


def _setup(tmp_path, name):
    cfg = yaml.safe_load(SMOKE_CFG.read_text(encoding="utf-8"))
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg, path


def _trainer(cfg, path, out, clock, **kw):
    s = T.parse_settings(cfg, mode="cpu_smoke", device="cpu", threads=4, max_steps=6)
    tr = T.P3Trainer(cfg=cfg, cfg_path=path, settings=s, out_dir=out, argv=["t"], evaluate=False, **kw)
    tr.clock = clock
    return tr


@pytest.mark.requires_p3_data
def test_elapsed_is_cumulative_across_a_resume_and_reduces_the_remaining_budget(tmp_path):
    cfg, path = _setup(tmp_path, "cfg")
    clk = {"t": 0.0}

    def hook(event, step, out):
        if event == "after_forward" and step == 2:
            clk["t"] += 50.0                  # 50 s per micro-batch of step 2 (accum 2): 100 s in process A
        return out

    a = _trainer(cfg, path, tmp_path / "A", lambda: clk["t"], hooks=hook, halt_after_step=3)
    first = a.run()
    ck = CK.load_checkpoint(first.last_checkpoint)
    assert ck["elapsed_s"] == pytest.approx(100.0)

    clk2 = {"t": 0.0}                         # process B starts a fresh clock
    b = _trainer(cfg, path, tmp_path / "B", lambda: clk2["t"], resume=Path(first.last_checkpoint))
    out = b.run()
    assert out.status == "COMPLETED" and out.global_step == 6
    assert b.elapsed_prior == pytest.approx(100.0)
    assert b._elapsed() == pytest.approx(100.0), "the restored time is added, not reset"
    # a 72 s (0.02 h) budget: fresh it would pass, cumulative it is already exceeded
    assert T.budget_decision(0.0, None, 0.02) is None
    assert T.budget_decision(b._elapsed(), None, 0.02) is not None


def test_gpu_checks_use_the_cumulative_elapsed_value(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda dev=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev=None: 0)
    tr = T.P3Trainer.__new__(T.P3Trainer)
    tr.dev = torch.device("cpu")
    tr.steps_log = [{}]
    tr.s = SimpleNamespace(max_vram_gb=None, max_wall_minutes=None, context_overhead_gb=0.0)
    tr.clock, tr._t0, tr.gpu_hours_cap = (lambda: 10.0), 10.0, 0.5
    tr.elapsed_prior = 0.6 * 3600.0           # 0.6 h spent in earlier processes; the cap is 0.5 h
    with pytest.raises(T.BudgetStop) as ei:
        tr._gpu_checks()
    assert ei.value.reason == "wall_or_gpu_hours"
    tr.elapsed_prior = 0.0                    # the same check in a fresh process passes
    tr.steps_log = [{}]
    tr._gpu_checks()


@pytest.mark.requires_p3_data
def test_best_checkpoint_path_and_metadata_are_restored_on_resume(tmp_path):
    cfg, path = _setup(tmp_path, "cfg2")
    s_tr = _trainer(cfg, path, tmp_path / "S", lambda: 0.0)
    s_tr._prepare()
    s_tr._build_objects()
    s_tr._select(0, {"primary_drv_iou_frame_mean": 0.3, "val_loss": 1.25})
    s_tr._save_last(1, 0)
    best, last = s_tr.best_path, s_tr.last_good
    assert best and Path(best).is_file()

    r_tr = _trainer(cfg, path, tmp_path / "R", lambda: 0.0)
    r_tr._prepare()
    r_tr._build_objects()
    r_tr._restore(Path(last))
    assert r_tr.best_path == best
    assert r_tr.best_value == pytest.approx(0.3)
    assert r_tr.best_epoch == 0
    assert r_tr.best_val_loss == pytest.approx(1.25)
    assert r_tr.bad_epochs == 0
