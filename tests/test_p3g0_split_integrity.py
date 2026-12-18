"""P3-G0 split integrity (A6, A7). Reads manifests, sidecars, the data lock and scene directories; reads NO holdout data.

Label: SYNTHETIC_BENCH. CPU only. Fast (the data-lock check hashes the generated files once).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from openrealityview.datasets import p3_splits as P3

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "runs" / "p3g0" / "splits" / "P3_SPLIT_MANIFEST.json"
SIDECAR = REPO / "runs" / "p3g0" / "splits" / "P3_SPLIT_MANIFEST.sha256"
LOCK = REPO / "runs" / "p3g0" / "scenes" / "DATA_LOCK.sha256"
LOCK_RECORD = REPO / "runs" / "p3g0" / "splits" / "P3_DATA_LOCK_RECORD.json"
FROZEN_SRC = REPO / "runs" / "p3g0" / "frozen" / "p3_gen" / "src"
HOLDOUT_DIR = REPO / "runs" / "p3g0" / "scenes" / "holdout"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture(scope="module")
def man():
    return P3.load_p3_manifest(MANIFEST)


def _harness():
    spec = importlib.util.spec_from_file_location("benchmark_p25", REPO / "scripts" / "benchmark_p25.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---- (a) manifest sha256 matches its sidecar -------------------------------------------------

def test_manifest_sha_matches_sidecar(man):
    pinned = SIDECAR.read_text(encoding="utf-8").split()[0]
    assert pinned == _sha(MANIFEST) == man["_manifest_sha256"]
    assert man["schema"] == "p3_split_manifest/1"


def test_tampered_manifest_is_refused(tmp_path, man):
    m = tmp_path / "P3_SPLIT_MANIFEST.json"
    shutil.copy(MANIFEST, m)
    shutil.copy(SIDECAR, tmp_path / "P3_SPLIT_MANIFEST.sha256")
    data = json.loads(m.read_text(encoding="utf-8"))
    data["splits"]["p3_holdout"]["allowed_purposes"] = ["train"]  # a silent policy edit must not load
    m.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(P3.P3SplitError, match="sha256 mismatch"):
        P3.load_p3_manifest(m)


def test_missing_sidecar_is_refused(tmp_path):
    m = tmp_path / "X.json"
    shutil.copy(MANIFEST, m)
    with pytest.raises(P3.P3SplitError, match="sidecar missing"):
        P3.load_p3_manifest(m)


def test_frozen_generator_hash_matches_manifest(man):
    h = _harness()
    assert h.code_tree_sha256(FROZEN_SRC) == man["frozen_generator"]["tree_sha256"]


@pytest.mark.requires_p3_data
def test_manifest_precedes_every_generated_file(man):
    """Acceptance 3: the manifest was written (UTC) before the first generated file existed."""
    created = man["created_utc"]
    gen_files = [p for split in ("train", "val") for p in (REPO / "runs" / "p3g0" / "scenes" / split).rglob("*") if p.is_file()]
    assert gen_files, "P3 train/val scenes must exist"
    import datetime as dt

    created_ts = dt.datetime.strptime(created, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()
    first = min(p.stat().st_mtime for p in gen_files)
    assert created_ts < first, f"manifest {created} is not before the first scene file"


# ---- (b) seeds and scene ids are disjoint across all groups --------------------------------

def test_seeds_and_scene_ids_disjoint_across_p3_and_previous_groups(man):
    groups = P3.check_disjoint(man)
    assert {"p3_train", "p3_val", "p3_holdout", "p26_tune", "p26_test", "p25_tune", "p25_eval", "fixture"} <= set(groups)
    fixture_seeds = groups["fixture"]["seeds"]
    assert fixture_seeds == [1234]


def test_global_disjointness_with_benchmark_harness(man):
    h = _harness()
    cfg3 = {"seed_split": {n: {"seeds": e["seeds"]} for n, e in man["splits"].items()},
            "scenes": {n: e["scenes"] for n, e in man["splits"].items()}}
    cfg26 = h.load_config(REPO / "configs" / "p26_bench.yaml")
    cfg25 = h.load_config(REPO / "configs" / "p25_bench.yaml")
    groups = h.check_global_disjoint({"p3": cfg3, "p26": cfg26, "p25": cfg25})
    assert len(groups) >= 9


def test_overlap_is_detected(man):
    bad = json.loads(json.dumps(man))
    bad.pop("_manifest_sha256", None)
    bad["splits"]["p3_val"]["seeds"] = [4101]  # collides with p3_train
    with pytest.raises(P3.P3SplitError, match="overlap"):
        P3.check_disjoint(bad)


# ---- policy: which purposes each split may serve ---------------------------------------------

@pytest.mark.parametrize("purpose", ["train", "val", "select", "tune", "audit", "generate"])
def test_holdout_refused_for_training_selection_and_tuning(man, purpose):
    with pytest.raises(P3.P3SplitError):
        P3.assert_split_allowed(man, "p3_holdout", purpose, token="anything")


def test_holdout_needs_the_final_eval_token(man):
    with pytest.raises(P3.P3SplitError, match="token"):
        P3.assert_split_allowed(man, "p3_holdout", "final_eval")
    with pytest.raises(P3.P3SplitError, match="token"):
        P3.assert_split_allowed(man, "p3_holdout", "final_eval", token="wrong")


def test_holdout_token_logic_with_a_known_test_token(man):
    """Mechanism test on an IN-MEMORY copy with a test token (the real token is not in the repository)."""
    m = json.loads(json.dumps(man))
    m["splits"]["p3_holdout"]["final_eval_token_sha256"] = P3.token_sha256("unit-test-token")
    P3.assert_split_allowed(m, "p3_holdout", "final_eval", token="unit-test-token")
    with pytest.raises(P3.P3SplitError):
        P3.assert_split_allowed(m, "p3_holdout", "final_eval", token="unit-test-tokem")


@pytest.mark.parametrize("purpose", ["train", "val", "select", "tune", "audit", "final_eval", "generate"])
def test_p26_test_is_refused_for_every_purpose(man, purpose):
    with pytest.raises(P3.P3SplitError):
        P3.assert_split_allowed(man, "p26_test", purpose, token="anything")


def test_p26_tune_is_audit_only(man):
    P3.assert_split_allowed(man, "p26_tune", "audit")
    for purpose in ("train", "val", "select", "tune"):
        with pytest.raises(P3.P3SplitError):
            P3.assert_split_allowed(man, "p26_tune", purpose)


def test_p3_train_and_val_are_not_interchangeable(man):
    P3.assert_split_allowed(man, "p3_train", "train")
    P3.assert_split_allowed(man, "p3_val", "select")
    with pytest.raises(P3.P3SplitError):
        P3.assert_split_allowed(man, "p3_train", "select")
    with pytest.raises(P3.P3SplitError):
        P3.assert_split_allowed(man, "p3_val", "train")


def test_unknown_split_and_purpose_are_refused(man):
    with pytest.raises(P3.P3SplitError, match="unknown split"):
        P3.assert_split_allowed(man, "p3_nope", "train")
    with pytest.raises(P3.P3SplitError, match="unknown purpose"):
        P3.assert_split_allowed(man, "p3_train", "peek")


# ---- (d) holdout does not exist on disk ------------------------------------------------------

def test_holdout_directory_is_absent_and_its_scenes_do_not_exist(man):
    assert not HOLDOUT_DIR.exists(), "holdout must not be generated in P3-G0"
    with pytest.raises(P3.P3SplitError):
        P3.split_scene_dirs(man, "p3_holdout", "final_eval", token=None, root=REPO)
    # with the mechanism's own token hash (in memory) the paths resolve, and none exist
    m = json.loads(json.dumps(man))
    m["splits"]["p3_holdout"]["final_eval_token_sha256"] = P3.token_sha256("unit-test-token")
    dirs = P3.split_scene_dirs(m, "p3_holdout", "final_eval", token="unit-test-token", root=REPO)
    assert len(dirs) == len(man["splits"]["p3_holdout"]["scenes"]) and not any(d.exists() for d in dirs)


@pytest.mark.requires_p3_data
def test_generated_train_val_contain_no_holdout_seed_or_id(man):
    hold_seeds = set(man["splits"]["p3_holdout"]["seeds"])
    hold_ids = {sc["scene_id"] for sc in man["splits"]["p3_holdout"]["scenes"]}
    for split in ("train", "val"):
        params = json.loads((REPO / "runs" / "p3g0" / "scenes" / split / "SCENE_PARAMS.json").read_text(encoding="utf-8"))
        assert not {int(sc["seed"]) for sc in params["scenes"]} & hold_seeds
        assert not {sc["scene_id"] for sc in params["scenes"]} & hold_ids


# ---- (c) generated train/val data match the data lock; (e) older manifests verify ----------

@pytest.mark.requires_p3_data
def test_generated_data_matches_data_lock():
    assert LOCK.is_file(), "DATA_LOCK missing"
    lines = [ln for ln in LOCK.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert lines
    root = LOCK.parent
    bad, seen = [], set()
    for ln in lines:
        digest, rel = ln.split("  ", 1)
        seen.add(rel)
        if not (root / rel).is_file() or _sha(root / rel) != digest:
            bad.append(rel)
    assert not bad, f"{len(bad)} files differ from DATA_LOCK, first: {bad[:3]}"
    on_disk = {p.relative_to(root).as_posix() for split in ("train", "val") for p in (root / split).rglob("*") if p.is_file()}
    assert on_disk == seen, f"files not in lock: {sorted(on_disk - seen)[:3]}; missing: {sorted(seen - on_disk)[:3]}"


def test_data_lock_record_pins_the_lock_file():
    rec = json.loads(LOCK_RECORD.read_text(encoding="utf-8"))
    assert rec["lock_sha256"] == _sha(LOCK)
    assert rec["manifest_sha256"] == _sha(MANIFEST)
    assert rec["generator_tree_sha256"] == json.loads(MANIFEST.read_text(encoding="utf-8"))["frozen_generator"]["tree_sha256"]


def test_p26_manifest_sidecar_still_verifies():
    p26 = REPO / "runs" / "p26" / "splits"
    pinned = (p26 / "SPLIT_MANIFEST.sha256").read_text(encoding="utf-8").split()[0]
    assert pinned == _sha(p26 / "SPLIT_MANIFEST.json")
