"""Deterministic resume (C4) and checkpoint correctness (C11c/d), CPU only, real P3 train scenes, tiny config.

Method: run A = 6 optimizer steps uninterrupted; run B = the same settings, halted after step 3 (checkpoint written);
run B2 = a NEW trainer object (new model, optimizer, scheduler and data objects) that loads B's checkpoint and runs
to step 6. The 6-step schedule crosses an epoch boundary (4 optimizer steps per epoch), and the halt is mid-epoch.
Comparison: every model tensor (parameters AND BatchNorm buffers) and every optimizer state tensor via torch.equal.
"""

from __future__ import annotations

import copy
import shutil
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")

from openrealityview.training import p3_checkpoint as CK  # noqa: E402
from openrealityview.training.p3_trainer import P3Trainer, parse_settings  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SMOKE_CFG = REPO / "configs" / "p3_cpu_smoke.yaml"


def _write_cfg(tmp_path: Path, name: str, edit=None) -> tuple:
    cfg = yaml.safe_load(SMOKE_CFG.read_text(encoding="utf-8"))
    if edit:
        edit(cfg)
    path = tmp_path / name
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg, path


def _trainer(cfg, path, out, *, max_steps=6, **kw) -> P3Trainer:
    s = parse_settings(cfg, mode="cpu_smoke", device="cpu", threads=4, max_steps=max_steps)
    return P3Trainer(cfg=cfg, cfg_path=path, settings=s, out_dir=out, argv=["test"], evaluate=False, **kw)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    base = tmp_path_factory.mktemp("p3_resume")
    cfg, path = _write_cfg(base, "cfg.yaml")
    a = _trainer(cfg, path, base / "A").run()
    b1 = _trainer(cfg, path, base / "B", halt_after_step=3).run()
    b2_tr = _trainer(cfg, path, base / "B2", resume=Path(b1.last_checkpoint))
    b2 = b2_tr.run()
    return {"base": base, "cfg": cfg, "path": path, "A": a, "B1": b1, "B2": b2, "B2_tr": b2_tr}


@pytest.mark.requires_p3_data
def test_halted_run_stops_at_step_three_mid_epoch(runs):
    assert runs["B1"].status == "HALTED_BY_TEST_HOOK" and runs["B1"].global_step == 3
    ck = CK.load_checkpoint(runs["B1"].last_checkpoint)
    assert ck["step"] == 3 and ck["epoch"] == 0 and ck["cursor"] == 6   # 4 items per epoch at accum 2 -> cursor 6 of 8


@pytest.mark.requires_p3_data
def test_resumed_model_state_is_bit_identical_to_uninterrupted(runs):
    sa = runs["A"].model.state_dict()
    sb = runs["B2"].model.state_dict()
    assert set(sa) == set(sb) and len(sa) > 0
    diff = [k for k in sa if not torch.equal(sa[k], sb[k])]
    assert diff == [], f"tensors differ: {diff[:5]}"


@pytest.mark.requires_p3_data
def test_resumed_optimizer_state_is_bit_identical(runs):
    oa = runs["A"].optimizer.state_dict()["state"]
    ob = runs["B2"].optimizer.state_dict()["state"]
    assert set(oa) == set(ob) and len(oa) > 0
    for i in oa:
        for k, v in oa[i].items():
            if torch.is_tensor(v):
                assert torch.equal(v, ob[i][k]), (i, k)
            else:
                assert v == ob[i][k], (i, k)


@pytest.mark.requires_p3_data
def test_resumed_scheduler_and_loss_log_match(runs):
    assert runs["A"].scheduler.state_dict()["last_epoch"] == runs["B2"].scheduler.state_dict()["last_epoch"] == 6
    la = [r["loss_total"] for r in runs["A"].steps_log]
    lb = [r["loss_total"] for r in runs["B2"].steps_log]
    assert la[3:] == lb, "post-resume per-step losses must equal the uninterrupted run"


@pytest.mark.requires_p3_data
def test_resume_from_a_different_config_is_refused(runs, tmp_path):
    def bump_lr(cfg):
        cfg["optimizer"]["lr"] = 2.0e-4
    cfg2, path2 = _write_cfg(tmp_path, "cfg_lr.yaml", bump_lr)
    tr = _trainer(cfg2, path2, tmp_path / "R", resume=Path(runs["B1"].last_checkpoint))
    with pytest.raises(CK.CheckpointMismatch) as ei:
        tr.run()
    assert any("config_sha256" in m for m in ei.value.mismatches)


@pytest.mark.requires_p3_data
def test_resume_from_a_different_config_runs_only_with_force_and_records_it(runs, tmp_path):
    def bump_lr(cfg):
        cfg["optimizer"]["lr"] = 2.0e-4
    cfg2, path2 = _write_cfg(tmp_path, "cfg_lr2.yaml", bump_lr)
    tr = _trainer(cfg2, path2, tmp_path / "F", resume=Path(runs["B1"].last_checkpoint), force_resume=True)
    out = tr.run()
    assert out.status == "COMPLETED" and out.global_step == 6
    assert tr.forced_mismatches and "config_sha256" in tr.forced_mismatches[0]


@pytest.mark.requires_p3_data
def test_resume_refuses_when_the_schedule_length_differs(runs, tmp_path):
    tr = _trainer(runs["cfg"], runs["path"], tmp_path / "S", max_steps=8,
                  resume=Path(runs["B1"].last_checkpoint))
    with pytest.raises(CK.CheckpointMismatch) as ei:
        tr.run()
    assert any("total_steps" in m for m in ei.value.mismatches)


@pytest.mark.requires_p3_data
def test_saved_checkpoint_round_trip_gives_identical_outputs(runs):
    """Save (end of run B2) -> load the FILE into a new model -> identical outputs on the same frame."""
    from openrealityview.models.lss_bev import LSSBEV
    from openrealityview.training.data import BevSceneSource, collate
    from openrealityview.training.p3_trainer import model_call

    live = runs["B2"].model.eval()
    ck = CK.load_checkpoint(runs["B2"].last_checkpoint)
    fresh = LSSBEV.from_config(runs["cfg"])
    fresh.load_state_dict(ck["model"])
    fresh.eval()
    src = BevSceneSource(REPO / "runs/p3g0/scenes/train/scenes/p3_train_4101", runs["cfg"])
    inputs, _, _ = collate([src.sample(3)])
    x = {k: torch.as_tensor(v) for k, v in inputs.items()}
    with torch.no_grad():
        o1 = model_call(live, x)
        o2 = model_call(fresh, x)
    assert set(o1) == set(o2)
    for k in o1:
        assert torch.equal(o1[k], o2[k]), k
    assert ck["step"] == 6 and ck["label"] == "CPU_SMOKE_PLUMBING_ONLY"


@pytest.mark.requires_p3_data
def test_corrupted_checkpoint_is_rejected(runs, tmp_path):
    src = Path(runs["B1"].last_checkpoint)
    bad = tmp_path / "bad.pt"
    shutil.copy(src, bad)
    shutil.copy(src.with_name(src.name + ".sha256.json"), bad.with_name(bad.name + ".sha256.json"))
    with bad.open("ab") as fh:
        fh.write(b"corruption")
    with pytest.raises(CK.CheckpointIntegrityError, match="sha256"):
        CK.load_checkpoint(bad)


@pytest.mark.requires_p3_data
def test_compatibility_check_refuses_dataset_and_code_mismatch_unless_forced(runs):
    ck = CK.load_checkpoint(runs["B1"].last_checkpoint)
    ok = CK.check_resume_compatibility(ck, config_sha256=ck["config_sha256"], dataset_hash=ck["dataset_hash"],
                                       code_tree_sha256=ck["code_tree_sha256"])
    assert ok == []
    with pytest.raises(CK.CheckpointMismatch):
        CK.check_resume_compatibility(ck, config_sha256=ck["config_sha256"], dataset_hash="0" * 64,
                                      code_tree_sha256=ck["code_tree_sha256"])
    with pytest.raises(CK.CheckpointMismatch):
        CK.check_resume_compatibility(ck, config_sha256=ck["config_sha256"], dataset_hash=ck["dataset_hash"],
                                      code_tree_sha256="1" * 64)
    forced = CK.check_resume_compatibility(ck, config_sha256="2" * 64, dataset_hash=ck["dataset_hash"],
                                           code_tree_sha256=ck["code_tree_sha256"], force=True)
    assert forced and "config_sha256" in forced[0]


def test_rng_state_round_trip():
    import random

    import numpy as np

    state = CK.capture_rng_state("cpu")
    a = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    CK.restore_rng_state(state, "cpu")
    b = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    assert a == b
    assert "torch_cuda_all" not in state, "no CUDA RNG state is captured on CPU"


@pytest.mark.requires_p3_data
def test_best_checkpoint_is_labelled_as_the_start_of_the_next_epoch(tmp_path):
    """best.pt holds end-of-epoch weights, so its position must be (epoch + 1, cursor 0), not the finished epoch."""
    cfg = yaml.safe_load(SMOKE_CFG.read_text(encoding="utf-8"))
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    s = parse_settings(cfg, mode="cpu_smoke", device="cpu", threads=4, max_steps=3)
    tr = P3Trainer(cfg=cfg, cfg_path=cfg_path, settings=s, out_dir=tmp_path / "o", argv=["t"], evaluate=False)
    tr._prepare()
    tr._build_objects()
    tr.global_step = 1
    tr._save_best(0)
    ck = CK.load_checkpoint(tr.best_path)
    assert ck["epoch"] == 1 and ck["cursor"] == 0
