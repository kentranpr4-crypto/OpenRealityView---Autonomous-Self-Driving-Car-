"""F1 (checkpoint loader) and F2 (data bytes vs DATA_LOCK). CPU only. Scratch copies only; the repo is never modified.

Crafted-pickle test: the payload would create a marker directory if it were ever unpickled. The marker must not exist.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import types
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")

from openrealityview.training import p3_checkpoint as CK  # noqa: E402
from openrealityview.training import p3_data as PD  # noqa: E402
from openrealityview.training import p3_trainer as T  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SMOKE_CFG = REPO / "configs" / "p3_cpu_smoke.yaml"
SCENE = REPO / "runs" / "p3g0" / "scenes" / "train" / "scenes" / "p3_train_4101"


class _Crafted:
    """Pickle payload: unpickling it calls os.mkdir(marker). A safe, observable side effect."""

    def __init__(self, marker: str):
        self.marker = marker

    def __reduce__(self):
        return (os.mkdir, (self.marker,))


def _crafted_file(tmp_path: Path, marker: Path, with_sidecar: bool) -> Path:
    raw = torch.serialization.pickle.dumps({"schema": CK.CKPT_SCHEMA, "x": _Crafted(str(marker))})
    f = tmp_path / "crafted.pt"
    f.write_bytes(raw)
    if with_sidecar:
        f.with_name(f.name + ".sha256.json").write_text(
            json.dumps({"sha256": hashlib.sha256(raw).hexdigest()}), encoding="utf-8")
    return f


def test_F1_crafted_pickle_without_a_sidecar_is_refused_before_deserialisation(tmp_path):
    marker = tmp_path / "PWNED"
    f = _crafted_file(tmp_path, marker, with_sidecar=False)
    with pytest.raises(CK.CheckpointIntegrityError, match="sidecar"):
        CK.load_checkpoint(f)
    assert not marker.exists(), "the crafted payload was executed"


def test_F1_crafted_pickle_with_a_matching_sidecar_is_refused_by_weights_only(tmp_path):
    """Even with a valid digest, weights_only=True refuses the arbitrary callable; the marker is never created."""
    marker = tmp_path / "PWNED2"
    f = _crafted_file(tmp_path, marker, with_sidecar=True)
    import pickle

    with pytest.raises(pickle.UnpicklingError, match="Weights only load failed"):
        CK.load_checkpoint(f)
    assert not marker.exists(), "the crafted payload was executed"


def test_F1_digest_mismatch_is_refused_before_deserialisation(tmp_path):
    marker = tmp_path / "PWNED3"
    f = _crafted_file(tmp_path, marker, with_sidecar=True)
    f.with_name(f.name + ".sha256.json").write_text(json.dumps({"sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(CK.CheckpointIntegrityError, match="sha256"):
        CK.load_checkpoint(f)
    assert not marker.exists()


@pytest.mark.requires_p3_data
def test_F1_cli_resume_from_a_crafted_checkpoint_exits_3_and_runs_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    marker = tmp_path / "PWNED4"
    crafted = _crafted_file(tmp_path, marker, with_sidecar=False)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(SMOKE_CFG.read_text(encoding="utf-8"), encoding="utf-8")
    args = types.SimpleNamespace(out=str(tmp_path / "run"), resume=str(crafted), max_steps=3, force_resume=True,
                                 device=None, gpu_approval=False, cpu_smoke=True)
    code = T.run_cli(cfg_path=cfg_path, args=args, argv=["t"])
    assert code == 3
    assert not marker.exists(), "the crafted checkpoint was deserialised"
    m = json.loads((tmp_path / "run" / "RUN_MANIFEST.json").read_text(encoding="utf-8"))
    assert m["exit_code"] == 3 and m["status"] == "REFUSED_RESUME"


def test_F1_rng_state_survives_the_weights_only_format(tmp_path):
    state = CK.capture_rng_state("cpu")
    buf = tmp_path / "rng.pt"
    torch.save({"rng": state}, buf)
    back = torch.load(buf, weights_only=True)["rng"]
    import random
    import numpy as np

    CK.restore_rng_state(back, "cpu")
    a = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    CK.restore_rng_state(state, "cpu")
    b = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    assert a == b


# ------------------------------------------------------------------ F2: bytes against DATA_LOCK

def _mini_lock(root: Path, scene: Path, lock: Path) -> None:
    lines = []
    for f in sorted(p for p in scene.rglob("*") if p.is_file()):
        rel = f.relative_to(root).as_posix()
        lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {rel}")
    lock.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.mark.requires_p3_data
def test_F2_a_bit_flipped_frame_is_refused_against_the_lock(tmp_path):
    root = tmp_path / "scenes"
    scene = root / "train" / "scenes" / "p3_train_4101"
    shutil.copytree(SCENE, scene)
    lock = tmp_path / "DATA_LOCK.sha256"
    _mini_lock(root, scene, lock)
    clean = PD.dataset_hash([scene], scenes_root=root, lock_path=lock, lock_record_path=None, require_lock=True)
    assert clean["n_verified"] == clean["n_files"] and clean["verified_against_lock"] is True

    jpg = scene / "frames" / "000003" / "rgb" / "front.jpg"
    data = bytearray(jpg.read_bytes())
    data[len(data) // 2] ^= 0x01                              # one flipped bit in the image bytes
    jpg.write_bytes(bytes(data))
    with pytest.raises(PD.DataIntegrityError, match="front.jpg"):
        PD.dataset_hash([scene], scenes_root=root, lock_path=lock, lock_record_path=None, require_lock=True)
    report = PD.dataset_hash([scene], scenes_root=root, lock_path=lock, lock_record_path=None, require_lock=False)
    assert report["n_verified"] == clean["n_verified"] - 1 and report["mismatches"]
    assert report["sha256"] != clean["sha256"], "the dataset hash follows the real bytes, not the lock"


def test_F2_a_missing_lock_cannot_verify_and_is_refused(tmp_path):
    scene = tmp_path / "scenes" / "s"
    scene.mkdir(parents=True)
    (scene / "a.txt").write_text("x", encoding="utf-8")
    with pytest.raises(PD.DataIntegrityError, match="missing"):
        PD.dataset_hash([scene], scenes_root=tmp_path / "scenes", lock_path=tmp_path / "none.sha256",
                        lock_record_path=None, require_lock=True)


def test_F2_an_unlocked_file_is_a_mismatch(tmp_path):
    root = tmp_path / "scenes"
    scene = root / "s"
    scene.mkdir(parents=True)
    (scene / "a.txt").write_text("x", encoding="utf-8")
    lock = tmp_path / "L.sha256"
    _mini_lock(root, scene, lock)
    (scene / "extra.txt").write_text("not in the lock", encoding="utf-8")
    with pytest.raises(PD.DataIntegrityError, match="not in DATA_LOCK"):
        PD.dataset_hash([scene], scenes_root=root, lock_path=lock, lock_record_path=None, require_lock=True)


def test_F2_the_real_p3_train_scene_verifies_against_the_data_lock():
    if not SCENE.is_dir():
        pytest.skip("P3 train scene not present")
    h = PD.dataset_hash([SCENE], require_lock=True)
    assert h["n_verified"] == 743 and h["verified_against_lock"] is True and h["n_unlocked"] == 0
