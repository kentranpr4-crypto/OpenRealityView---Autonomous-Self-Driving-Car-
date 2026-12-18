"""P3-G2 release-relative paths: p3_paths defaults equal the P3-G0 layout, dataset_dir_map translates scene dirs,
the manifest is pinned, holdout and p26_test stay refused. Only the manifest and symlinks to scenes are used."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
PILOT = REPO / "configs" / "p3_pilot.yaml"
FULL = REPO / "configs" / "p3_full.yaml"
SMOKE = REPO / "configs" / "p3_cpu_smoke.yaml"
MANIFEST = REPO / "runs" / "p3g0" / "splits" / "P3_SPLIT_MANIFEST.json"

pytest.importorskip("torch")

from openrealityview.datasets import p3_splits as S  # noqa: E402
from openrealityview.training import p3_trainer as T  # noqa: E402
from openrealityview.training import p3_data as D  # noqa: E402


def _cfg(p):
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def test_pilot_and_smoke_configs_resolve_to_the_legacy_repository_paths():
    for p in (PILOT, SMOKE):
        paths = T.p3_paths(_cfg(p), REPO)
        assert paths["scenes_root"] == REPO / "runs" / "p3g0" / "scenes"
        assert paths["lock"] == D.DEFAULT_LOCK
        assert paths["lock_record"] == D.DEFAULT_LOCK_RECORD
        assert paths["dir_map"] is None


def test_full_config_paths_resolve_against_an_explicit_root(tmp_path):
    paths = T.p3_paths(_cfg(FULL), tmp_path)
    assert paths["root"] == tmp_path
    assert paths["scenes_root"] == tmp_path / "data"
    assert paths["lock"] == tmp_path / "manifests" / "DATA_LOCK.sha256"
    assert paths["lock_record"] == tmp_path / "manifests" / "P3_DATA_LOCK_RECORD.json"
    assert paths["dir_map"] == {"runs/p3g0/scenes/train": "data/train", "runs/p3g0/scenes/val": "data/val"}


def test_absolute_release_paths_are_refused(tmp_path):
    cfg = _cfg(FULL)
    cfg["p3"]["scenes_root"] = "/etc"
    with pytest.raises(T.ConfigError):
        T.p3_paths(cfg, tmp_path)


def test_dataset_dir_map_translates_only_mapped_dirs(tmp_path):
    man = S.load_p3_manifest(MANIFEST)
    plain = S.split_scene_dirs(man, "p3_train", "train", root=tmp_path)
    assert plain[0] == tmp_path / "runs/p3g0/scenes/train/scenes" / plain[0].name
    mapped = S.split_scene_dirs(man, "p3_train", "train", root=tmp_path,
                                dataset_dir_map={"runs/p3g0/scenes/train": "data/train"})
    assert all(p.parts[-4:-2] == ("data", "train") or "data/train" in p.as_posix() for p in mapped)
    assert mapped[0] == tmp_path / "data/train/scenes" / plain[0].name
    unmapped_val = S.split_scene_dirs(man, "p3_val", "val", root=tmp_path,
                                      dataset_dir_map={"runs/p3g0/scenes/train": "data/train"})
    assert unmapped_val[0].as_posix().startswith((tmp_path / "runs/p3g0/scenes/val").as_posix())


def test_manifest_file_is_pinned_and_verified_by_its_sidecar():
    man = S.load_p3_manifest(MANIFEST)
    assert man["_manifest_sha256"] == "d2d1c3a2661827b2362a409e241a1afbc8c93a94b522227d78b740cf42ec23da"


@pytest.mark.parametrize("split,purpose", [("p3_holdout", "final_eval"), ("p3_holdout", "train"),
                                           ("p26_test", "train"), ("p3_holdout", "val"), ("p3_train", "final_eval")])
def test_holdout_and_p26_test_stay_refused_with_the_release_mapping(split, purpose, tmp_path):
    man = S.load_p3_manifest(MANIFEST)
    with pytest.raises(S.P3SplitError):
        S.split_scene_dirs(man, split, purpose, root=tmp_path,
                           dataset_dir_map={"runs/p3g0/scenes/train": "data/train"})
    with pytest.raises(S.P3SplitError):
        D.open_split(man, split, purpose, root=tmp_path, dataset_dir_map={"runs/p3g0/scenes/holdout": "data/holdout"})


def test_trainer_refuses_holdout_in_a_full_config(tmp_path):
    cfg = _cfg(FULL)
    cfg["p3"]["train_split"] = "p3_holdout"
    from openrealityview.training import p3_trainer as TT

    with pytest.raises(TT.ConfigError):
        TT.parse_settings(cfg, mode="gpu_full", device="cuda", threads=4)
