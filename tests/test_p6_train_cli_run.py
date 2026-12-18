"""P6 training CLI, CPU smoke runs (label CPU_SMOKE_PLUMBING_ONLY): wm and bc, run manifest, metrics, checkpoint loading
through load_policy, resume, --max-minutes stop, refusal to reuse a run directory, and split discipline (no held-out
scene is ever read for training). Uses the tiny dataset in runs/p6/data/tiny (skipped when absent) and a cache built
from it in tmp_path with the stub encoder. CPU only."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]
TINY = REPO / "runs" / "p6" / "data" / "tiny"
CONFIG = REPO / "configs" / "p6_worldmodel.yaml"
CACHE_SCRIPT = REPO / "scripts" / "p6_cache_features.py"
TRAIN_SCRIPT = REPO / "scripts" / "p6_train.py"

pytestmark = pytest.mark.skipif(not (TINY / "scenes").is_dir(), reason="runs/p6/data/tiny not present")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("p6cache") / "cache"
    rc = _load(CACHE_SCRIPT, "p6_cache_features").main(["--data", str(TINY), "--encoder", "stub", "--out", str(out)])
    assert rc == 0
    return out


def _train(argv):
    return _load(TRAIN_SCRIPT, "p6_train").main(argv)


def _base(cache, out, mode, *extra):
    return ["--config", str(CONFIG), "--profile", "cpu_eval", "--cache", str(cache), "--data", str(TINY),
            "--mode", mode, "--out", str(out), "--device", "cpu", "--seed", "0", *extra]


def test_wm_cpu_smoke_writes_labelled_metrics_manifest_and_a_loadable_checkpoint(tmp_path, cache_dir):
    from openrealityview.worldmodel import load_policy

    out = tmp_path / "wm"
    assert _train(_base(cache_dir, out, "wm", "--max-steps", "3")) == 0
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    train_rows = [r for r in rows if r["phase"] == "train"]
    val_rows = [r for r in rows if r["phase"] == "val"]
    assert [r["step"] for r in train_rows] == [1, 2, 3]
    assert all(r["label"] == "CPU_SMOKE_PLUMBING_ONLY" for r in rows)
    for key in ("pred", "sigreg", "total", "z_mean_std", "z_effective_rank"):
        assert key in train_rows[-1] and np.isfinite(train_rows[-1][key])
    # slice 2: frame 0 of each scene is dropped (drop_first_frame default). 60+12 train frames -> 59+11 usable rows and
    # 12 val frames -> 11 usable rows; window length 4 (history 1 + H 3) gives 56+8 train and 8 val windows.
    assert val_rows and val_rows[-1]["val_windows"] == 8 and "val_z_effective_rank" in val_rows[-1]

    man = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["status"] == "DONE" and man["label"] == "CPU_SMOKE_PLUMBING_ONLY" and man["device"] == "cpu"
    assert man["steps_completed"] == 3 and man["stop_reason"] == "max_steps" and man["seed"] == 0
    assert len(man["config_sha256"]) == 64 and len(man["cache_manifest_sha256"]) == 64
    assert man["git"]["commit"] and isinstance(man["git"]["dirty"], bool)
    assert man["versions"]["torch"] and man["train_windows"] == 64 and man["val_windows"] == 8
    assert all(s.startswith("p6_train") for s in man["train_scenes"])
    assert all(s.startswith("p6_val") for s in man["val_scenes"])  # no test_heldout scene read for training

    pol = load_policy(out / "checkpoints" / "last.pt", device="cpu")
    assert pol.mode == "wm" and pol.label == "CPU_SMOKE_PLUMBING_ONLY"


def test_bc_cpu_smoke_runs_and_its_checkpoint_loads(tmp_path, cache_dir):
    from openrealityview.datasets.p6_replay import P6ReplayLoader
    from openrealityview.geometry.calibration import REQUIRED_CAMERA_NAMES
    from openrealityview.worldmodel import load_policy

    out = tmp_path / "bc"
    assert _train(_base(cache_dir, out, "bc", "--max-steps", "3")) == 0
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(r.get("phase") == "val" and "val_bc" in r for r in rows)
    pol = load_policy(out / "checkpoints" / "last.pt", device="cpu")
    assert pol.mode == "bc"
    frame = P6ReplayLoader(TINY / "scenes" / "p6_val_01000")[3]
    obs = np.stack([np.asarray(frame.inference.images[c]).transpose(2, 0, 1) for c in REQUIRED_CAMERA_NAMES])
    action, _ = pol.act(obs.astype(np.uint8), frame.nav)
    assert action.shape == (2,) and action.dtype == np.float32 and np.all(np.abs(action) <= 1.0)


def test_resume_continues_the_step_count(tmp_path, cache_dir):
    first = tmp_path / "first"
    assert _train(_base(cache_dir, first, "wm", "--max-steps", "2")) == 0
    second = tmp_path / "second"
    assert _train(_base(cache_dir, second, "wm", "--max-steps", "4",
                        "--resume", str(first / "checkpoints" / "last.pt"))) == 0
    man = json.loads((second / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["start_step"] == 2 and man["steps_completed"] == 4
    rows = [json.loads(line) for line in (second / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["step"] for r in rows if r["phase"] == "train"] == [3, 4]


def test_max_minutes_zero_stops_cleanly_with_a_checkpoint(tmp_path, cache_dir):
    out = tmp_path / "stop"
    assert _train(_base(cache_dir, out, "wm", "--max-steps", "1000", "--max-minutes", "0")) == 0
    man = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["stop_reason"] == "max_minutes" and man["steps_completed"] == 0
    assert (out / "checkpoints" / "last.pt").is_file()


def test_existing_run_directory_is_not_reused(tmp_path, cache_dir):
    out = tmp_path / "reuse"
    assert _train(_base(cache_dir, out, "bc", "--max-steps", "1")) == 0
    assert _train(_base(cache_dir, out, "bc", "--max-steps", "1")) == 2


def test_cache_config_mismatch_is_refused(tmp_path, cache_dir):
    # default profile uses the dinov2 encoder (384-d): the stub cache must be refused before any training
    out = tmp_path / "mismatch"
    rc = _train(["--config", str(CONFIG), "--cache", str(cache_dir), "--data", str(TINY), "--mode", "wm",
                 "--out", str(out), "--device", "cpu"])
    assert rc == 2 and not out.exists()
