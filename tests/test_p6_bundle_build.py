"""P6 bundle build tests: manifest verifies, tampering is caught, no secret or runtime area ships, leaks are refused."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def _load_builder():
    spec = importlib.util.spec_from_file_location("build_p6_bundle", REPO / "scripts" / "build_p6_bundle.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


mod = _load_builder()


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("p6_bundle_out")
    report = mod.build(REPO, out, source_date_epoch=1767225600)
    return out, report


def test_build_writes_archive_external_sha_and_reports_optional_gaps(built):
    out, report = built
    archive = out / mod.ARCHIVE_NAME
    assert archive.is_file() and (out / mod.SHA_NAME).is_file()
    assert report["n_files"] >= 60
    sha_line = (out / mod.SHA_NAME).read_text(encoding="utf-8").split()
    assert sha_line[0] == report["archive_sha256"] and sha_line[1] == mod.ARCHIVE_NAME
    # the cache and train scripts are REQUIRED inputs now: a build without them fails, so none can be missing here
    assert report["missing_optional"] == []
    with tarfile.open(archive, "r:gz") as tf:
        names = set(tf.getnames())
    for script in ("scripts/p6_cache_features.py", "scripts/p6_train.py", "scripts/p6_closed_loop_eval.py",
                   "render_bench.py", "egl_selftest.py"):
        assert f"{mod.RELEASE_NAME}/{script}" in names, script


def test_the_cache_and_train_scripts_are_required_not_optional_in_the_include_list():
    rules = {r.src: r for r in mod.parse_include(REPO / "release" / "p6" / "INCLUDE_P6.txt")}
    for src in ("scripts/p6_cache_features.py", "scripts/p6_train.py", "release/p6/render_bench.py"):
        assert src in rules, src
        assert rules[src].optional is False, src
    assert (REPO / "scripts" / "p6_cache_features.py").is_file() and (REPO / "scripts" / "p6_train.py").is_file()


def test_archive_contains_no_runtime_area_no_local_dir_and_no_approval_names(built):
    out, _ = built
    with tarfile.open(out / mod.ARCHIVE_NAME, "r:gz") as tf:
        names = tf.getnames()
    assert names
    for n in names:
        assert "/.local/" not in f"/{n}" and "/.venv" not in f"/{n}", n
        assert "/runs/" not in f"/{n}" and "/approval/" not in f"/{n}", n
        assert "gpu_approval" not in n and not n.endswith(".token"), n
        assert "__pycache__" not in n and not n.endswith(".pyc"), n
    assert f"{mod.RELEASE_NAME}/run_p6.sh" in names
    assert f"{mod.RELEASE_NAME}/src/openrealityview/closed_loop/harness.py" in names
    assert f"{mod.RELEASE_NAME}/configs/p6_eval.yaml" in names
    assert f"{mod.RELEASE_NAME}/{mod.MANIFEST_NAME}" in names


def test_extracted_bundle_verifies_and_tampering_is_detected(built, tmp_path):
    out, _ = built
    dest = tmp_path / "x"
    dest.mkdir()
    subprocess.run(["tar", "-xzf", str(out / mod.ARCHIVE_NAME), "-C", str(dest)], check=True)
    bundle = dest / mod.RELEASE_NAME
    ok = subprocess.run(["bash", "verify_p6_bundle.sh"], cwd=str(bundle), capture_output=True, text=True, check=False)
    assert ok.returncode == 0, ok.stderr
    assert "P6 BUNDLE OK" in ok.stdout
    target = bundle / "configs" / "p6_eval.yaml"
    target.write_text(target.read_text(encoding="utf-8") + "# tampered\n", encoding="utf-8")
    bad = subprocess.run(["bash", "verify_p6_bundle.sh"], cwd=str(bundle), capture_output=True, text=True, check=False)
    assert bad.returncode == 20 and "configs/p6_eval.yaml" in bad.stderr


def test_unlisted_file_fails_verification_but_runtime_areas_do_not(built, tmp_path):
    out, _ = built
    dest = tmp_path / "y"
    dest.mkdir()
    subprocess.run(["tar", "-xzf", str(out / mod.ARCHIVE_NAME), "-C", str(dest)], check=True)
    bundle = dest / mod.RELEASE_NAME
    (bundle / "runs" / "p6").mkdir(parents=True)
    (bundle / "runs" / "p6" / "episode.json").write_text("{}", encoding="utf-8")
    (bundle / "approval").mkdir()
    (bundle / "approval" / "gpu_approval_p6_eval.json").write_text("{}", encoding="utf-8")
    ok = subprocess.run(["bash", "verify_p6_bundle.sh"], cwd=str(bundle), capture_output=True, text=True, check=False)
    assert ok.returncode == 0, ok.stderr
    (bundle / "stray.txt").write_text("not in the manifest", encoding="utf-8")
    bad = subprocess.run(["bash", "verify_p6_bundle.sh"], cwd=str(bundle), capture_output=True, text=True, check=False)
    assert bad.returncode == 20 and "stray.txt" in bad.stderr


def test_build_refuses_to_overwrite_an_existing_archive(built, tmp_path):
    out, _ = built
    again = tmp_path / "again"
    mod.build(REPO, again)
    with pytest.raises(mod.BuildError, match="never overwritten"):
        mod.build(REPO, again)


def _mini_repo(root: Path, *, leak_text: str = "") -> Path:
    (root / "release" / "p6").mkdir(parents=True)
    (root / "src").mkdir()
    (root / ".local").mkdir()
    shutil.copy(REPO / "release" / "EXCLUDE.txt", root / "release" / "EXCLUDE.txt")
    shutil.copy(REPO / "release" / "p6" / "EXCLUDE_P6.txt", root / "release" / "p6" / "EXCLUDE_P6.txt")
    (root / "release" / "p6" / "INCLUDE_P6.txt").write_text("src/ => src/\n", encoding="utf-8")
    (root / "src" / "module.py").write_text("X = 1\n" + leak_text + "\n", encoding="utf-8")
    (root / ".local" / "gpu_approval.json").write_text(
        '{"token": "SECRET-TOKEN-value-0123456789", "scope": "p6_eval"}', encoding="utf-8")
    return root


def test_a_token_value_inside_a_shipped_file_is_refused(tmp_path):
    repo = _mini_repo(tmp_path / "repo", leak_text="LEAK = 'SECRET-TOKEN-value-0123456789'")
    with pytest.raises(mod.BuildError, match="content refused"):
        mod.build(repo, tmp_path / "out")
    assert not (tmp_path / "out" / mod.ARCHIVE_NAME).exists()


def test_clean_mini_repo_builds_without_local_files_or_token(tmp_path):
    repo = _mini_repo(tmp_path / "repo2")
    report = mod.build(repo, tmp_path / "out2")
    assert report["archive"] and report["n_files"] == 1
    with tarfile.open(tmp_path / "out2" / mod.ARCHIVE_NAME, "r:gz") as tf:
        blob = b"".join(tf.extractfile(m).read() for m in tf.getmembers() if m.isfile())
    assert b"SECRET-TOKEN" not in blob
    assert not any(".local" in n for n in tarfile.open(tmp_path / "out2" / mod.ARCHIVE_NAME, "r:gz").getnames())


def test_refused_path_component_fails_the_build(tmp_path):
    repo = _mini_repo(tmp_path / "repo3")
    (repo / "src" / "approval").mkdir()
    (repo / "src" / "approval" / "x.py").write_text("Y = 2\n", encoding="utf-8")
    with pytest.raises(mod.BuildError, match="refused paths"):
        mod.build(repo, tmp_path / "out3")


def test_missing_required_input_is_an_error_and_optional_is_reported(tmp_path):
    repo = _mini_repo(tmp_path / "repo4")
    (repo / "release" / "p6" / "INCLUDE_P6.txt").write_text(
        "src/ => src/\n?src/not_there.py => not_there.py\n", encoding="utf-8")
    report = mod.build(repo, None, dry_run=True)
    assert report["missing_optional"] and "not_there" in report["missing_optional"][0]
    (repo / "release" / "p6" / "INCLUDE_P6.txt").write_text("src/nope.py => nope.py\n", encoding="utf-8")
    with pytest.raises(mod.BuildError, match="missing required input"):
        mod.build(repo, None, dry_run=True)


def test_main_dry_run_prints_the_stage_plan_and_budget_without_writing(capsys, tmp_path):
    rc = mod.main(["--dry-run", "--out", str(tmp_path / "never")])
    out = capsys.readouterr().out
    assert rc == 0
    assert "DRY RUN" in out and "budget sum" in out and "fits the effective cap: YES" in out
    # every stage is listed, enabled or not; no rated stage is enabled (eval is local, D1 = B), so no gate summary
    assert "render_bench" in out and "train_wm_seed1" in out and "train_bc_sub100" in out
    # behaviour, not file presence: with every required input present, no optional section is printed
    assert mod.build(REPO, None, dry_run=True)["missing_optional"] == []
    assert "OPTIONAL inputs missing" not in out
    assert not (tmp_path / "never").exists()


def test_dry_run_lists_an_optional_gap_only_when_an_optional_input_is_absent(capsys, tmp_path):
    """Behaviour of the printed report: an absent OPTIONAL input is listed; the plan and budget are still printed."""
    repo = _mini_repo(tmp_path / "repo5")
    shutil.copy(REPO / "release" / "p6" / "run_plan.yaml", repo / "release" / "p6" / "run_plan.yaml")
    (repo / "release" / "p6" / "INCLUDE_P6.txt").write_text(
        "src/ => src/\n?scripts/not_shipped_yet.py => scripts/not_shipped_yet.py\n", encoding="utf-8")
    rc = mod.main(["--repo", str(repo), "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "OPTIONAL inputs missing" in out and "not_shipped_yet" in out
    assert "budget sum" in out and "DRY RUN" in out
    assert not (repo / "runs").exists()
