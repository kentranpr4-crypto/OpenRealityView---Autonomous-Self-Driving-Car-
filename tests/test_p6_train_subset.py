"""P6 data-scaling subsets: --train-subset picks nested, deterministic train scenes; val is unchanged."""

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
from test_p6_train_cli_selection import SMALL_CFG, _true_stub_hash  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
N_TRAIN = 10


@pytest.fixture()
def world(tmp_path):
    data = tmp_path / "data"
    rng = np.random.default_rng(0)
    scenes = {}
    names = [f"p6_train_{i:05d}" for i in range(N_TRAIN)] + ["p6_val_01000"]
    for k, sid in enumerate(names):
        split = "val" if "val" in sid else "train"
        write_scene(data, sid, split, list(range(8)), executed=rng.uniform(-0.5, 0.5, (8, 2)),
                    expert=rng.uniform(-0.5, 0.5, (8, 2)))
        scenes[sid] = dict(split=split, frame_ids=list(range(8)), feats=random_feats(8, 32, k), nav=random_nav(8, k))
    cache = write_cache(tmp_path / "cache", scenes)
    _true_stub_hash(cache)
    cfg = tmp_path / "stub.yaml"
    cfg.write_text(SMALL_CFG.replace("ENC", "stub"), encoding="utf-8")
    return cfg, cache, data


def _ds(cache, data, n, seed=0):
    from openrealityview.worldmodel.data import P6WindowDataset

    return P6WindowDataset(cache, data, "train", history=2, horizon=2, purpose="train", max_scenes=n, subset_seed=seed)


def test_subsets_are_nested_deterministic_and_not_the_first_ids(world):
    _, cache, data = world
    s3, s6, s10 = (set(_ds(cache, data, n).scene_ids) for n in (3, 6, 10))
    assert len(s3) == 3 and len(s6) == 6 and len(s10) == N_TRAIN
    assert s3 < s6 < s10
    assert set(_ds(cache, data, 3).scene_ids) == s3
    first_ids = {f"p6_train_{i:05d}" for i in range(3)}
    assert s3 != first_ids or set(_ds(cache, data, 3, seed=1).scene_ids) != first_ids


def test_subset_order_depends_on_the_seed(world):
    _, cache, data = world
    picks = {tuple(_ds(cache, data, 3, seed=s).scene_ids) for s in range(6)}
    assert len(picks) > 1


def test_cli_records_the_subset_and_refuses_bad_sizes(tmp_path, world):
    cfg, cache, data = world
    spec = importlib.util.spec_from_file_location("p6_train_subset_cli", REPO / "scripts" / "p6_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    base = ["--config", str(cfg), "--cache", str(cache), "--data", str(data), "--mode", "bc", "--device", "cpu",
            "--seed", "0", "--max-steps", "2"]
    out = tmp_path / "run"
    assert mod.main(base + ["--out", str(out), "--train-subset", "4"]) == 0
    man = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["train_subset"] == {"n": 4, "subset_seed": 0}
    assert len(man["train_scenes"]) == 4 and man["val_scenes"] == ["p6_val_01000"]
    assert set(man["train_scenes"]) == set(_ds(cache, data, 4).scene_ids)
    assert mod.main(base + ["--out", str(tmp_path / "too_many"), "--train-subset", str(N_TRAIN + 1)]) == mod.EXIT_RUNTIME
    assert mod.main(base + ["--out", str(tmp_path / "zero"), "--train-subset", "0"]) == mod.EXIT_RUNTIME


# ----------------------------------------------------------------------------- lambda_sigreg override (sweep + choice)
def _train_mod():
    spec = importlib.util.spec_from_file_location("p6_train_lambda_cli", REPO / "scripts" / "p6_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sigreg_cfg(tmp_path, cfg):
    text = cfg.read_text(encoding="utf-8").replace("history: 2,", "history: 2, target_mode: sigreg, lambda_sigreg: 0.01,")
    assert "target_mode: sigreg" in text
    out = tmp_path / "sigreg.yaml"
    out.write_text(text, encoding="utf-8")
    return out


def test_lambda_override_is_applied_recorded_and_saved_in_the_checkpoint(tmp_path, world):
    cfg, cache, data = world
    cfg = _sigreg_cfg(tmp_path, cfg)
    mod = _train_mod()
    base = ["--config", str(cfg), "--cache", str(cache), "--data", str(data), "--mode", "wm", "--device", "cpu",
            "--seed", "0", "--max-steps", "2"]
    out = tmp_path / "sweep"
    assert mod.main(base + ["--out", str(out), "--lambda-sigreg", "0.03"]) == 0
    man = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["lambda_sigreg_override"]["value"] == 0.03 and man["lambda_sigreg_override"]["config_value"] == 0.01
    from openrealityview.worldmodel.checkpoint import load_policy

    assert load_policy(out / "checkpoints" / "last.pt", device="cpu").cfg["world_model"]["lambda_sigreg"] == 0.03

    choice = tmp_path / "lambda_choice.json"
    choice.write_text(json.dumps({"lambda_sigreg": 0.1, "status": "SELECTED"}))
    out2 = tmp_path / "main"
    assert mod.main(base + ["--out", str(out2), "--lambda-from", str(choice)]) == 0
    ov = json.loads((out2 / "run_manifest.json").read_text(encoding="utf-8"))["lambda_sigreg_override"]
    assert ov["value"] == 0.1 and ov["status"] == "SELECTED" and ov["source"] == str(choice)

    pol = load_policy(out2 / "checkpoints" / "last.pt", device="cpu")
    assert pol.cfg["world_model"]["lambda_sigreg"] == 0.1


def test_lambda_override_is_refused_for_bc_non_sigreg_bad_values_and_bad_files(tmp_path, world):
    cfg, cache, data = world
    mod = _train_mod()
    base = ["--config", str(cfg), "--cache", str(cache), "--data", str(data), "--device", "cpu", "--seed", "0",
            "--max-steps", "2"]
    sig = _sigreg_cfg(tmp_path, cfg)
    assert mod.main(base + ["--mode", "bc", "--out", str(tmp_path / "a"), "--lambda-sigreg", "0.1"]) == mod.EXIT_USAGE
    frozen = tmp_path / "frozen.yaml"
    frozen.write_text(sig.read_text().replace("target_mode: sigreg", "target_mode: frozen"))
    b = ["--config", str(frozen)] + base[2:]
    assert mod.main(b + ["--mode", "wm", "--out", str(tmp_path / "b"), "--lambda-sigreg", "0.1"]) == mod.EXIT_USAGE
    s = ["--config", str(sig)] + base[2:]
    assert mod.main(s + ["--mode", "wm", "--out", str(tmp_path / "c"), "--lambda-sigreg", "0"]) == mod.EXIT_USAGE
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    assert mod.main(s + ["--mode", "wm", "--out", str(tmp_path / "d"), "--lambda-from", str(bad)]) == mod.EXIT_USAGE


# ----------------------------------------------------------------------------- DataLoader workers
def test_worker_processes_give_the_same_run_as_each_other_and_are_recorded(tmp_path, world):
    # Run the script as a program, as the plan does: spawned workers re-import the main script, which a module loaded
    # under a made-up name (importlib.util.spec_from_file_location) would not allow.
    import os
    import subprocess
    import sys

    cfg, cache, data = world
    mod = _train_mod()
    base = ["--config", str(cfg), "--cache", str(cache), "--data", str(data), "--mode", "bc", "--device", "cpu",
            "--seed", "0", "--max-steps", "4"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    runs = []
    for name in ("w2a", "w2b"):
        out = tmp_path / name
        r = subprocess.run([sys.executable, str(REPO / "scripts" / "p6_train.py"), *base, "--out", str(out),
                            "--num-workers", "2"], cwd=REPO, env=env, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        man = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
        assert man["num_workers"] == 2 and man["status"] == "DONE"
        runs.append([json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()])
    strip = lambda rows: [{k: v for k, v in r.items() if "wall" not in k and "time" not in k and k != "best_so_far"} for r in rows]
    assert strip(runs[0]) == strip(runs[1])
    assert mod.main(base + ["--out", str(tmp_path / "neg"), "--num-workers", "-1"]) == mod.EXIT_USAGE


def test_plan_training_stages_use_worker_processes():
    import yaml

    plan = yaml.safe_load((REPO / "release" / "p6" / "run_plan.yaml").read_text(encoding="utf-8"))
    for st in plan["stages"]:
        is_train = "scripts/p6_train.py" in st["argv"]
        assert ("--num-workers" in st["argv"]) == is_train, st["id"]


def test_worker_processes_are_spawned_not_forked():
    # Forked workers inherited a held lock and hung lam_sweep_0p01 on the GPU box (2026-12-20, FIXES.md mark 1).
    src = (REPO / "scripts" / "p6_train.py").read_text()
    assert 'loader_kw["multiprocessing_context"] = "spawn"' in src
    assert "train_src, val_src = _SpawnSafeDataset(train_ds), _SpawnSafeDataset(val_ds)" in src
