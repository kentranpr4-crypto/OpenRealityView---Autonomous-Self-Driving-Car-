"""P6 training CLI, slice 2 behaviour on a synthetic dataset (no tiny-data reads, no GPU, no CUDA):
run labels and their guards, frame-0 rule and label balance in the manifest, auto BCE pos_weight, step-0 and per-eval
collapse gates, best-checkpoint selection, a single rolling periodic checkpoint, and resume of the selection state."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_p6_cache_support import random_feats, random_nav, write_cache, write_scene  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = REPO / "scripts" / "p6_train.py"

SMALL_CFG = """\
encoder: {name: ENC, enc_dim: 32, n_cams: 6, grid: [2, 4], cache_grid: [2, 4]}
world_model: {d: 32, n_layers: 1, n_heads: 2, history: 2, nav_dim: 11, action_dim: 2}
heads: {hidden: 32, nav_hidden: 8, n_queries: 2}
probe: {grid_hw: [60, 40], dq: 8, factor: 4}
train:
  H_train: 2
  batch_size: 4
  steps: 6
  eval_every: 2
  checkpoint_every: 2
  val_max_windows: 16
  collapse_warmup_frac: 0.5
  lr: 1.0e-3
bc: {hidden: 32, nav_hidden: 8, lr: 1.0e-3}
planner: {horizon: 2, population: 8, elites: 2, iterations: 1}
"""


def _load_script():
    spec = importlib.util.spec_from_file_location("p6_train_sel", TRAIN_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _true_stub_hash(cache: Path) -> None:
    """write_cache() records weights_sha256 = 0*64. A checkpoint built from this cache must rebuild the stub encoder
    and match the recorded hash, so write the real state hash of StubEncoder(out_dim=32, seed=0, grid=(2, 4))."""
    from openrealityview.worldmodel.checkpoint import state_sha256
    from openrealityview.worldmodel.encoders import StubEncoder

    mf = cache / "cache_manifest.json"
    m = json.loads(mf.read_text(encoding="utf-8"))
    m["encoder"]["weights_sha256"] = state_sha256(StubEncoder(out_dim=32, seed=0, grid=(2, 4)))
    mf.write_text(json.dumps(m, indent=2), encoding="utf-8")


def _rows(path: Path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture()
def world(tmp_path):
    """Two train scenes (12 frames) and one val scene (12 frames). Frame 0 of train A carries a crash label, so the
    frame-0 rule must remove it from the balance counts. Returns (config_path_for_stub, config_for_dinov2, cache, data,
    cache_dinov2)."""
    data = tmp_path / "data"
    rng = np.random.default_rng(0)

    def ex(n):
        return rng.uniform(-0.5, 0.5, size=(n, 2))

    ca = np.zeros(12, int)
    ca[0] = 1  # frame-0 crash: dropped by the frame-0 rule
    ca[5] = 1
    write_scene(data, "p6_train_a", "train", list(range(12)), executed=ex(12), expert=ex(12), crash_vehicle=ca,
                out_of_road=np.r_[0, 1, np.zeros(10, int)])
    write_scene(data, "p6_train_b", "train", list(range(12)), executed=ex(12), expert=ex(12))
    # val crash on frame 6 (mid-scene). A crash on the LAST frame is never labelled: its outcome describes a step to a
    # frame that is not in the scene, and no window reads it (correct by construction; see data.py).
    write_scene(data, "p6_val_c", "val", list(range(12)), executed=ex(12), expert=ex(12),
                crash_vehicle=np.r_[np.zeros(6, int), 1, np.zeros(5, int)])
    scenes = {
        "p6_train_a": dict(split="train", frame_ids=list(range(12)), feats=random_feats(12, 32, 1), nav=random_nav(12, 1)),
        "p6_train_b": dict(split="train", frame_ids=list(range(12)), feats=random_feats(12, 32, 2), nav=random_nav(12, 2)),
        "p6_val_c": dict(split="val", frame_ids=list(range(12)), feats=random_feats(12, 32, 3), nav=random_nav(12, 3)),
    }
    cache = write_cache(tmp_path / "cache", scenes)
    _true_stub_hash(cache)
    cache_d = write_cache(tmp_path / "cache_dinov2", scenes, encoder_name="dinov2")
    cfg_stub = tmp_path / "stub.yaml"
    cfg_stub.write_text(SMALL_CFG.replace("ENC", "stub"), encoding="utf-8")
    cfg_dino = tmp_path / "dino.yaml"
    cfg_dino.write_text(SMALL_CFG.replace("ENC", "dinov2"), encoding="utf-8")
    return cfg_stub, cfg_dino, cache, data, cache_d


def _argv(cfg, cache, data, out, mode="wm", *extra):
    return ["--config", str(cfg), "--cache", str(cache), "--data", str(data), "--mode", mode, "--out", str(out),
            "--device", "cpu", "--seed", "0", *extra]


def test_default_run_records_balance_pos_weight_frame0_and_a_single_periodic_checkpoint(tmp_path, world):
    cfg, _, cache, data, _ = world
    out = tmp_path / "run"
    mod = _load_script()
    assert mod.main(_argv(cfg, cache, data, out)) == 0
    man = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["label"] == "CPU_SMOKE_PLUMBING_ONLY" and man["status"] == "DONE"
    assert man["drop_first_frame"] is True and man["dropped_first_frames"]["train"] == {"p6_train_a": 0, "p6_train_b": 0}
    bal = man["label_balance"]
    assert bal["train"]["split"] == "train" and bal["val"]["split"] == "val"
    assert bal["train"]["collision"]["pos"] >= 1 and bal["val"]["collision"]["pos"] >= 1
    # the frame-0 crash of train A is not counted (frame 0 is dropped): exactly the crash at frame 5 is in the windows
    assert man["cost_pos_weight"]["mode"] == "auto"
    from openrealityview.worldmodel.data import suggested_pos_weight

    expect = suggested_pos_weight(bal["train"]["collision"]["pos"], bal["train"]["collision"]["neg"], cap=50.0)
    assert man["cost_pos_weight"]["collision"] == pytest.approx(expect)
    assert 1.0 <= man["cost_pos_weight"]["collision"] <= 50.0
    # best checkpoint and a single rolling periodic checkpoint (steps 2, 4, 6 were written; only 6 is kept)
    assert man["best_checkpoint"]["path"] == "checkpoints/best.pt" and man["best_checkpoint"]["step"] in (0, 2, 4, 6)
    periodic = sorted(p.name for p in (out / "checkpoints").glob("step_*.pt"))
    assert periodic == ["step_0000006.pt"]
    assert (out / "checkpoints" / "best.pt").is_file() and (out / "checkpoints" / "last.pt").is_file()


def test_step0_validation_and_collapse_gates_are_logged(tmp_path, world):
    cfg, _, cache, data, _ = world
    out = tmp_path / "gates"
    assert _load_script().main(_argv(cfg, cache, data, out)) == 0
    rows = _rows(out / "metrics.jsonl")
    val = [r for r in rows if r.get("phase") == "val"]
    assert [r["step"] for r in val] == [0, 2, 4, 6]
    g0 = val[0]["collapse_gates"]
    assert g0["step"] == 0 and g0["warmup_done"] is False and g0["z_mean_std_pass"] is None
    assert g0["effective_rank_init"] and g0["effective_rank_init"] > 0
    # warm-up = 0.5 * 6 = 3 steps: from step 4 on the gates are evaluated (True/False, not pending)
    assert val[2]["collapse_gates"]["warmup_done"] is True
    assert isinstance(val[2]["collapse_gates"]["z_mean_std_pass"], bool)
    assert isinstance(val[2]["collapse_gates"]["effective_rank_pass"], bool)
    assert all("val_total" in r and np.isfinite(r["val_total"]) for r in val)
    assert all(r["label"] == "CPU_SMOKE_PLUMBING_ONLY" for r in rows)


def test_best_checkpoint_follows_the_lowest_val_total(tmp_path, world):
    cfg, _, cache, data, _ = world
    out = tmp_path / "best"
    assert _load_script().main(_argv(cfg, cache, data, out)) == 0
    rows = _rows(out / "metrics.jsonl")
    val = [r for r in rows if r.get("phase") == "val"]
    best_val = min(val, key=lambda r: r["val_total"])
    man = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["best_checkpoint"]["step"] == best_val["step"]
    assert man["best_checkpoint"]["value"] == pytest.approx(best_val["val_total"])
    from openrealityview.worldmodel import load_policy

    pol = load_policy(out / "checkpoints" / "best.pt", device="cpu")
    assert pol.mode == "wm"


def test_bc_selection_uses_val_bc(tmp_path, world):
    cfg, _, cache, data, _ = world
    out = tmp_path / "bc"
    assert _load_script().main(_argv(cfg, cache, data, out, "bc")) == 0
    man = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["selection"]["key"] == "val_bc" and man["best_checkpoint"]["key"] == "val_bc"
    rows = _rows(out / "metrics.jsonl")
    assert all("collapse_gates" not in r for r in rows)  # collapse gates are a WM diagnostic


def test_cpu_trained_label_is_refused_for_the_stub_cache(tmp_path, world):
    cfg, _, cache, data, _ = world
    out = tmp_path / "refused"
    rc = _load_script().main(_argv(cfg, cache, data, out, "wm", "--run-label", "CPU_TRAINED",
                                   "--min-train-scenes", "1"))
    assert rc == 2 and not out.exists()


def test_cpu_trained_needs_enough_train_scenes(tmp_path, world):
    _, cfg, _, data, cache_d = world
    out = tmp_path / "few"
    rc = _load_script().main(_argv(cfg, cache_d, data, out, "wm", "--run-label", "CPU_TRAINED"))
    assert rc == 2 and not out.exists()  # 2 train scenes < default --min-train-scenes 100


def test_cpu_trained_label_is_written_when_allowed(tmp_path, world):
    _, cfg, _, data, cache_d = world
    out = tmp_path / "trained"
    rc = _load_script().main(_argv(cfg, cache_d, data, out, "wm", "--run-label", "CPU_TRAINED",
                                   "--min-train-scenes", "2"))
    assert rc == 0
    man = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["label"] == "CPU_TRAINED" and man["cache_encoder"]["name"] == "dinov2"
    assert all(r["label"] == "CPU_TRAINED" for r in _rows(out / "metrics.jsonl"))


def test_feasibility_bench_label_is_allowed_for_any_cache(tmp_path, world):
    cfg, _, cache, data, _ = world
    out = tmp_path / "bench"
    assert _load_script().main(_argv(cfg, cache, data, out, "wm", "--run-label", "CPU_FEASIBILITY_BENCH")) == 0
    assert json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))["label"] == "CPU_FEASIBILITY_BENCH"


def test_run_label_is_refused_for_cuda_before_any_gate_or_cuda_call(tmp_path, world, monkeypatch, capsys):
    cfg, _, cache, data, _ = world

    def _boom(*a, **k):  # pragma: no cover - must not run
        raise AssertionError("CUDA was touched")

    monkeypatch.setattr(torch.cuda, "is_available", _boom)
    out = tmp_path / "cuda"
    argv = _argv(cfg, cache, data, out, "wm", "--run-label", "CPU_TRAINED")
    argv[argv.index("--device") + 1] = "cuda"  # _argv() defaults to cpu; this test must request cuda
    rc = _load_script().main(argv)
    assert rc == 2 and not out.exists()
    assert "applies to CPU runs only" in capsys.readouterr().err


def test_resume_keeps_the_selection_state(tmp_path, world):
    cfg, _, cache, data, _ = world
    first = tmp_path / "first"
    mod = _load_script()
    assert mod.main(_argv(cfg, cache, data, first, "wm", "--max-steps", "4")) == 0
    second = tmp_path / "second"
    assert mod.main(_argv(cfg, cache, data, second, "wm", "--max-steps", "6",
                          "--resume", str(first / "checkpoints" / "last.pt"))) == 0
    ck = torch.load(second / "checkpoints" / "last.pt", map_location="cpu", weights_only=True)
    sel = ck["meta"]["selection"]
    assert sel["n_evals"] >= 3  # step 0, 2, 4 from the first run carried over, then 6 in the second
    assert ck["meta"]["collapse_init_erank"] is not None
    rows = _rows(second / "metrics.jsonl")
    assert [r["step"] for r in rows if r.get("phase") == "train"] == [5, 6]
    assert not any(r.get("phase") == "val" and r["step"] == 0 for r in rows)  # no second step-0 evaluation


def test_batch_size_override_is_applied_and_recorded(tmp_path, world):
    cfg, _, cache, data, _ = world
    out = tmp_path / "bs"
    assert _load_script().main(_argv(cfg, cache, data, out, "wm", "--batch-size", "3", "--max-steps", "2")) == 0
    man = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["batch_size"] == 3
    assert _load_script().main(_argv(tmp_path / "x_cfg", cache, data, tmp_path / "bs0", "wm", "--batch-size", "0")) == 2


def test_horizon_k_is_read_from_the_config_and_recorded_in_the_manifest(tmp_path, world):
    cfg, _, cache, data, _ = world
    out5 = tmp_path / "k5"
    assert _load_script().main(_argv(cfg, cache, data, out5)) == 0
    man5 = json.loads((out5 / "run_manifest.json").read_text(encoding="utf-8"))
    assert man5["cost_label_horizon_k"] == 5 and man5["label_balance"]["train"]["cost_label_horizon_k"] == 5
    cfg1 = tmp_path / "stub_k1.yaml"
    cfg1.write_text(SMALL_CFG.replace("ENC", "stub").replace("  H_train: 2\n", "  H_train: 2\n  cost_label_horizon_k: 1\n"),
                    encoding="utf-8")
    out1 = tmp_path / "k1"
    assert _load_script().main(_argv(cfg1, cache, data, out1)) == 0
    man1 = json.loads((out1 / "run_manifest.json").read_text(encoding="utf-8"))
    assert man1["cost_label_horizon_k"] == 1 and man1["label_balance"]["train"]["cost_label_horizon_k"] == 1
    assert man1["label_balance"]["train"]["collision"]["pos"] <= man5["label_balance"]["train"]["collision"]["pos"]


def test_terminal_only_flags_with_k1_are_reported_as_zero_positive_labels(tmp_path):
    """The collector's convention: the terminal flag is on the LAST row. With k = 1 the label cannot see it: the run
    records a warning (and still runs); with the default horizon the same data has positives."""
    data = tmp_path / "data"
    n = 12
    crash = np.zeros(n, int)
    crash[-1] = 1
    write_scene(data, "p6_train_a", "train", list(range(n)), executed=np.zeros((n, 2)), expert=np.zeros((n, 2)),
                crash_vehicle=crash)
    write_scene(data, "p6_train_b", "train", list(range(n)), executed=np.zeros((n, 2)), expert=np.zeros((n, 2)),
                crash_vehicle=crash)
    write_scene(data, "p6_val_c", "val", list(range(n)), executed=np.zeros((n, 2)), expert=np.zeros((n, 2)),
                crash_vehicle=crash)
    scenes = {sid: dict(split=sp, frame_ids=list(range(n)), feats=random_feats(n, 32, i), nav=random_nav(n, i))
              for i, (sid, sp) in enumerate([("p6_train_a", "train"), ("p6_train_b", "train"), ("p6_val_c", "val")])}
    cache = write_cache(tmp_path / "cache", scenes)
    _true_stub_hash(cache)
    cfg = tmp_path / "stub.yaml"
    cfg.write_text(SMALL_CFG.replace("ENC", "stub").replace("  H_train: 2\n", "  H_train: 2\n  cost_label_horizon_k: 1\n"),
                   encoding="utf-8")
    out = tmp_path / "k1_terminal"
    assert _load_script().main(_argv(cfg, cache, data, out)) == 0
    man = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["label_balance"]["train"]["collision"]["pos"] == 0
    assert any("0 positive collision" in w for w in man["label_warnings"])
    assert man["cost_pos_weight"]["collision"] == 1.0  # no positives: the auto weight falls back to 1 (not learned)
    # the same data with the default horizon (k = 5) has positives and no warning for collision
    cfg5 = tmp_path / "stub5.yaml"
    cfg5.write_text(SMALL_CFG.replace("ENC", "stub"), encoding="utf-8")
    out5 = tmp_path / "k5_terminal"
    assert _load_script().main(_argv(cfg5, cache, data, out5)) == 0
    man5 = json.loads((out5 / "run_manifest.json").read_text(encoding="utf-8"))
    assert man5["label_balance"]["train"]["collision"]["pos"] > 0
    assert not any("0 positive collision" in w for w in man5["label_warnings"])
