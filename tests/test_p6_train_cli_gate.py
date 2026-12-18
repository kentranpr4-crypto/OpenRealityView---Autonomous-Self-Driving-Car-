"""P6 training CLI: the GPU gate (scope "p6_train", config sha), refusal exit 3 without approval, and that a gate pass
still never reaches CUDA when none is available. No CUDA is used anywhere in this file."""

from __future__ import annotations

import hashlib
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
CONFIG = REPO / "configs" / "p6_worldmodel.yaml"
SCRIPT = REPO / "scripts" / "p6_train.py"
TOKEN = "t" * 24


def _load_script():
    spec = importlib.util.spec_from_file_location("p6_train", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _no_cuda(monkeypatch):
    def _boom(*a, **k):  # pragma: no cover - must not run
        raise AssertionError("CUDA was touched")

    for name in ("is_available", "device_count", "init", "current_device", "get_device_name"):
        monkeypatch.setattr(torch.cuda, name, _boom)


def _approval(path: Path, scope: str, config: Path = CONFIG) -> dict:
    rec = {"token": TOKEN, "scope": scope, "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
           "max_gpu_hours": 1.0}
    path.write_text(json.dumps(rec), encoding="utf-8")
    return rec


def _synthetic_cache_and_data(root: Path):
    write_scene(root / "data", "p6_train_a", "train", list(range(6)), executed=np.zeros((6, 2)),
                expert=np.zeros((6, 2)))
    write_scene(root / "data", "p6_val_b", "val", list(range(5)), executed=np.zeros((5, 2)),
                expert=np.zeros((5, 2)))
    cache = write_cache(root / "cache", {
        "p6_train_a": dict(split="train", frame_ids=list(range(6)), feats=random_feats(6), nav=random_nav(6)),
        "p6_val_b": dict(split="val", frame_ids=list(range(5)), feats=random_feats(5, seed=5), nav=random_nav(5)),
    })
    return root / "data", cache


def test_cuda_training_is_refused_with_exit_3_and_writes_nothing(tmp_path, monkeypatch, capsys):
    _no_cuda(monkeypatch)
    monkeypatch.delenv("ORV_GPU_APPROVAL_TOKEN", raising=False)
    monkeypatch.setenv("ORV_GPU_APPROVAL_FILE", str(tmp_path / "absent.json"))
    mod = _load_script()
    out = tmp_path / "run"
    rc = mod.main(["--config", str(CONFIG), "--profile", "cpu_eval", "--cache", str(tmp_path / "c"),
                   "--data", str(tmp_path / "d"), "--mode", "wm", "--out", str(out), "--device", "cuda",
                   "--max-steps", "2"])
    text = capsys.readouterr().out
    assert rc == 3
    assert "AWAITING_GPU_APPROVAL" in text and "CLI flag --i-have-gpu-approval is missing" in text
    assert not out.exists()


def test_approval_for_another_scope_does_not_unlock_training(tmp_path, monkeypatch, capsys):
    _no_cuda(monkeypatch)
    appr = tmp_path / "approval.json"
    _approval(appr, scope="p6_cache")
    monkeypatch.setenv("ORV_GPU_APPROVAL_FILE", str(appr))
    monkeypatch.setenv("ORV_GPU_APPROVAL_TOKEN", TOKEN)
    mod = _load_script()
    out = tmp_path / "run"
    rc = mod.main(["--config", str(CONFIG), "--cache", str(tmp_path / "c"), "--data", str(tmp_path / "d"),
                   "--mode", "wm", "--out", str(out), "--device", "cuda", "--i-have-gpu-approval"])
    assert rc == 3
    assert "approval scope is 'p6_cache', command needs 'p6_train'" in capsys.readouterr().out
    assert not out.exists()


def test_edited_config_invalidates_the_approval(tmp_path, monkeypatch, capsys):
    _no_cuda(monkeypatch)
    edited = tmp_path / "edited.yaml"
    edited.write_text(CONFIG.read_text(encoding="utf-8") + "\n# edited after approval\n", encoding="utf-8")
    appr = tmp_path / "approval.json"
    _approval(appr, scope="p6_train", config=CONFIG)  # approval was issued for the ORIGINAL config
    monkeypatch.setenv("ORV_GPU_APPROVAL_FILE", str(appr))
    monkeypatch.setenv("ORV_GPU_APPROVAL_TOKEN", TOKEN)
    mod = _load_script()
    rc = mod.main(["--config", str(edited), "--cache", str(tmp_path / "c"), "--data", str(tmp_path / "d"),
                   "--mode", "wm", "--out", str(tmp_path / "run"), "--device", "cuda", "--i-have-gpu-approval"])
    assert rc == 3
    assert "config_sha256 does not match" in capsys.readouterr().out


def test_gate_pass_still_stops_before_cuda_when_cuda_is_unavailable(tmp_path, monkeypatch, capsys):
    """Gate passes (scope p6_train, config sha, token, flag). CUDA is reported unavailable: exit 4, nothing written.
    The CPU device path is never used for a cuda request."""
    data, cache = _synthetic_cache_and_data(tmp_path)
    appr = tmp_path / "approval.json"
    _approval(appr, scope="p6_train")
    monkeypatch.setenv("ORV_GPU_APPROVAL_FILE", str(appr))
    monkeypatch.setenv("ORV_GPU_APPROVAL_TOKEN", TOKEN)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    mod = _load_script()
    out = tmp_path / "run"
    rc = mod.main(["--config", str(CONFIG), "--profile", "cpu_eval", "--cache", str(cache), "--data", str(data),
                   "--mode", "wm", "--out", str(out), "--device", "cuda", "--i-have-gpu-approval"])
    text = capsys.readouterr()
    assert rc == 4, text.err
    assert "gate: GPU_APPROVED_NOT_LAUNCHED" in text.out
    assert "CUDA is unavailable" in text.err
    assert not out.exists()
