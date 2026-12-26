"""P6 GPU box prerequisites: transformers is installed by a pinned stage, and the DINOv2 weights come from hf_cache.

Without these the cache stage fails on the box (release/requirements.lock has no transformers, and the encoder never
downloads weights). Found before the first rental, 2026-12-19.
"""

from __future__ import annotations

import importlib.metadata as md
import importlib.util
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
LOCK = REPO / "release" / "p6" / "requirements-p6.lock"


def _pins(path: Path) -> dict:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            name, ver = line.split("==")
            out[name.lower().replace("_", "-")] = ver
    return out


def _plan():
    return yaml.safe_load((REPO / "release" / "p6" / "run_plan.yaml").read_text(encoding="utf-8"))


def test_p6_lock_pins_transformers_and_matches_the_tested_venv():
    pins = _pins(LOCK)
    for need in ("transformers", "tokenizers", "safetensors", "huggingface-hub", "regex", "tqdm", "packaging"):
        assert need in pins, need
    for name, ver in pins.items():
        try:
            installed = md.version(name)
        except md.PackageNotFoundError:
            pytest.skip(f"{name} not installed in this venv")
        assert installed == ver, (name, installed, ver)
    assert "torch" not in pins


def test_p6_lock_is_shipped_and_installed_before_the_cache_stage():
    inc = (REPO / "release" / "p6" / "INCLUDE_P6.txt").read_text(encoding="utf-8")
    assert "release/p6/requirements-p6.lock => requirements-p6.lock" in inc
    stages = _plan()["stages"]
    order = [s["id"] for s in stages]
    deps = next(s for s in stages if s["id"] == "p6_deps")
    assert deps.get("enabled", True) is True
    assert deps["argv"][1:] == ["-m", "pip", "install", "--no-deps", "--disable-pip-version-check", "-r",
                                "requirements-p6.lock"]
    assert order.index("env_setup") < order.index("p6_deps") < order.index("cache_dinov2")


def test_cache_stage_reads_the_shipped_hf_cache():
    cache = next(s for s in _plan()["stages"] if s["id"] == "cache_dinov2")
    argv = cache["argv"]
    assert argv[argv.index("--hf-cache") + 1] == "{data}/../hf_cache"
    build = (REPO / "scripts" / "p6_build_p6all.sh").read_text(encoding="utf-8")
    assert "hf_cache.tar" in build and "models--facebook--dinov2-small" in build and "tar -chf" in build


def _cache_mod():
    spec = importlib.util.spec_from_file_location("p6_cache_hf", REPO / "scripts" / "p6_cache_features.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hf_cache_flag_refuses_a_missing_directory_and_sets_offline_mode(tmp_path, monkeypatch):
    mod = _cache_mod()
    data = tmp_path / "data"
    (data / "scenes").mkdir(parents=True)
    rc = mod.main(["--data", str(data), "--encoder", "stub", "--out", str(tmp_path / "c"),
                   "--hf-cache", str(tmp_path / "nope")])
    assert rc == mod.EXIT_USAGE
    hf = tmp_path / "hf_cache"
    hf.mkdir()
    for name in ("HF_HUB_CACHE", "HF_HUB_OFFLINE"):
        monkeypatch.setenv(name, "")  # so that monkeypatch also removes what the call sets; it leaked into later tests
        monkeypatch.delenv(name)
    mod.main(["--data", str(data), "--encoder", "stub", "--out", str(tmp_path / "c2"), "--hf-cache", str(hf)])
    import os

    assert os.environ["HF_HUB_CACHE"] == str(hf.resolve()) and os.environ["HF_HUB_OFFLINE"] == "1"
