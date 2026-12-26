"""P3-G2 build tests: scripts/build_release.py on small temporary trees (never the real 320 MB archive).

CPU only, offline. The planted "home path", "login name" and "holdout token" are synthetic strings created inside the
temporary trees. The real .local/p3_holdout_token.txt is never read: every test passes its own token file.
"""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import io
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BUILD_PY = REPO / "scripts" / "build_release.py"

HOME = str(Path.home())  # the planted "home path" is this machine's, computed here (never a literal in the source)
USER = __import__("getpass").getuser()

pytestmark = pytest.mark.skipif(not BUILD_PY.exists(), reason="build script is not part of the shipped archive")


@pytest.fixture(scope="module")
def B():
    spec = importlib.util.spec_from_file_location("build_release_under_test", BUILD_PY)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses need the module registered
    spec.loader.exec_module(mod)
    return mod


def _w(path: Path, data: bytes | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        data = data.encode("utf-8")
    path.write_bytes(data)


def _lock_line(path: Path, rel: str) -> str:
    return f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {rel}"


def make_tree(root: Path, *, include_extra: str = "", data_files: dict | None = None,
              lock_override: str | None = None) -> Path:
    """A miniature repo with the same layout rules as the real release (small files only)."""
    data_files = data_files if data_files is not None else {"train/a.txt": b"alpha\n", "train/sub/b.txt": b"beta\n"}
    _w(root / "release" / "train.sh", "#!/usr/bin/env bash\necho train\n")
    _w(root / "release" / "approval" / "APPROVAL_TEMPLATE.json", '{"token": "<X>"}\n')
    _w(root / "release" / "EXCLUDE.txt", "**/__pycache__/**\n**/*.pyc\n**/*holdout*\n")
    include = (
        "release/train.sh => train.sh\n"
        "release/approval/APPROVAL_TEMPLATE.json => approval/APPROVAL_TEMPLATE.json\n"
        "src/pkg/ => src/pkg/\n"
        "data/train/ => data/train/\n"
        "manifests/DATA_LOCK.sha256 => manifests/DATA_LOCK.sha256\n"
        + include_extra
    )
    _w(root / "release" / "INCLUDE.txt", include)
    _w(root / "src" / "pkg" / "__init__.py", "x = 1\n")
    _w(root / "src" / "pkg" / "__pycache__" / "m.cpython-310.pyc", b"\x00\x01")
    _w(root / "src" / "pkg" / "mod.py", "def f():\n    return 2\n")
    lock_lines = []
    for rel, data in data_files.items():
        _w(root / "data" / rel, data)
    # the lock is relative to the scenes root (data/): "train/a.txt" -> data/train/a.txt
    for rel in data_files:
        lock_lines.append(_lock_line(root / "data" / rel, rel))
    lock_text = "\n".join(lock_lines) + "\n"
    if lock_override is not None:
        lock_text = lock_override
    _w(root / "manifests" / "DATA_LOCK.sha256", lock_text)
    return root


def _build(B, repo: Path, out: Path, token_path: Path | None = None, **kw):
    """Miniature trees cannot carry the real pins; the pin rule itself is tested with check_pins and the default."""
    logs = []
    kw.setdefault("enforce_pins", False)
    res = B.build(repo, out, source_date_epoch=1767225600, token_path=token_path or (repo / ".local" / "none.txt"),
                  log=lambda *a: logs.append(" ".join(map(str, a))), **kw)
    return res, logs


def test_default_build_enforces_the_data_lock_pin(B, tmp_path):
    repo = make_tree(tmp_path / "repo")
    with pytest.raises(B.BuildError) as ei:
        B.build(repo, tmp_path / "dist", source_date_epoch=1767225600, token_path=tmp_path / "none.txt",
                log=lambda *a: None)
    assert "DATA_LOCK.sha256" in str(ei.value) and "pin" in str(ei.value)


def test_parse_include_and_exclude_rules(B, tmp_path):
    inc = tmp_path / "INCLUDE.txt"
    inc.write_text("# c\n\nrelease/a.sh => a.sh\nsrc/pkg/ => src/pkg/\n")
    rules = B.parse_include(inc)
    assert [(r.src, r.arc, r.is_dir) for r in rules] == [("release/a.sh", "a.sh", False), ("src/pkg", "src/pkg", True)]
    bad = tmp_path / "BAD.txt"
    bad.write_text("no arrow here\n")
    with pytest.raises(B.BuildError):
        B.parse_include(bad)
    bad2 = tmp_path / "BAD2.txt"
    bad2.write_text("src/pkg/ => src/pkg\n")
    with pytest.raises(B.BuildError):
        B.parse_include(bad2)


def test_excluded_patterns(B):
    pats = ["**/__pycache__/**", "**/*.pyc", "**/*holdout*"]
    assert B.excluded("src/pkg/__pycache__/m.pyc", pats)
    assert B.excluded("x/y.pyc", pats)
    assert B.excluded("data/train/p3_holdout_split.json", pats)
    assert not B.excluded("src/pkg/mod.py", pats)


@pytest.mark.parametrize("arc", [
    ".venv-release/bin/python", ".venv/lib/x.py", ".local/p3_holdout_token.txt", ".claude/slp/x.json",
    "CLAUDE.md", "docs/logs/a.log", "runs/p3g0/x.json", "src/pkg/__pycache__/m.pyc", "dist/x.tar.gz",
    "approval/gpu_approval.json", "config/checkpoints/best.pt", "ckpt/last.ckpt", "outputs/run/x.txt",
    "data/train/holdout/a.json", "examples/x.json", "x/.git/config", "tokens/a.token",
])
def test_hard_refusals(B, arc):
    assert B.refusal_reason(arc) is not None, arc


@pytest.mark.parametrize("arc", ["train.sh", "outputs/.keep", "approval/APPROVAL_TEMPLATE.json", "data/train/a.txt",
                                 "src/openrealityview/release/env_check.py"])
def test_allowed_paths(B, arc):
    assert B.refusal_reason(arc) is None, arc


def test_clean_tree_builds_deterministic_archive_and_manifest(B, tmp_path):
    repo = make_tree(tmp_path / "repo")
    out1 = tmp_path / "dist1"
    res1, _ = _build(B, repo, out1, token_path=tmp_path / "no_token.txt")
    out2 = tmp_path / "dist2"
    res2, _ = _build(B, repo, out2, token_path=tmp_path / "no_token.txt")
    assert res1["archive_sha256"] == res2["archive_sha256"], "archive must be reproducible for fixed inputs"
    sha_line = (out1 / B.SHA_NAME).read_text().strip()
    assert sha_line == f"{res1['archive_sha256']}  {B.ARCHIVE_NAME}"
    with tarfile.open(out1 / B.ARCHIVE_NAME, "r:gz") as tf:
        members = tf.getmembers()
        names = [m.name for m in members]
        assert all(m.uid == 0 and m.gid == 0 and m.uname == "" and m.gname == "" for m in members)
        assert all(m.mtime == 1767225600 for m in members)
        assert not any("__pycache__" in n or n.endswith(".pyc") for n in names)
        assert f"{B.RELEASE_NAME}/outputs/.keep" in names
        manifest = tf.extractfile(f"{B.RELEASE_NAME}/{B.MANIFEST_NAME}").read().decode()
    lines = [ln for ln in manifest.splitlines() if ln]
    listed = {ln.split("  ", 1)[1] for ln in lines}
    assert "data/train/a.txt" in listed and "train.sh" in listed and "outputs/.keep" in listed
    assert "RELEASE_MANIFEST.sha256" not in listed
    assert all(not p.startswith("/") and ".." not in p.split("/") for p in listed)


def test_archive_manifest_verifies_after_extraction(B, tmp_path):
    repo = make_tree(tmp_path / "repo")
    out = tmp_path / "dist"
    _build(B, repo, out, token_path=tmp_path / "none.txt")
    ex = tmp_path / "extract"
    ex.mkdir()
    with tarfile.open(out / B.ARCHIVE_NAME, "r:gz") as tf:
        tf.extractall(ex, filter="data") if sys.version_info >= (3, 12) else tf.extractall(ex)
    root = ex / B.RELEASE_NAME
    r = subprocess.run(["sha256sum", "-c", "--quiet", B.MANIFEST_NAME], cwd=root, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    r2 = subprocess.run(["sha256sum", "-c", B.SHA_NAME], cwd=out, capture_output=True, text=True)
    assert r2.returncode == 0 and "OK" in r2.stdout


def test_check_only_writes_nothing(B, tmp_path):
    repo = make_tree(tmp_path / "repo")
    out = tmp_path / "dist"
    res, _ = _build(B, repo, out, token_path=tmp_path / "none.txt", check_only=True)
    assert res["archive"] is None and not out.exists()


def test_planted_home_path_fails_and_names_only(B, tmp_path):
    repo = make_tree(tmp_path / "repo")
    planted = f"leak {HOME}/secret\n"
    _w(repo / "src" / "pkg" / "notes.py", planted)
    with pytest.raises(B.BuildError) as ei:
        _build(B, repo, tmp_path / "dist", token_path=tmp_path / "none.txt")
    msg = str(ei.value)
    assert "src/pkg/notes.py" in msg and "absolute home path" in msg
    assert f"{HOME}/secret" not in msg                  # content is never echoed


def test_planted_login_name_without_home_prefix_fails(B, tmp_path):
    repo = make_tree(tmp_path / "repo")
    _w(repo / "data" / "train" / "readme.txt", f"owner {USER}\n")
    _w(repo / "manifests" / "DATA_LOCK.sha256",
       "\n".join(_lock_line(repo / "data" / rel, rel) for rel in ["train/a.txt", "train/sub/b.txt", "train/readme.txt"]) + "\n")
    with pytest.raises(B.BuildError) as ei:
        _build(B, repo, tmp_path / "dist", token_path=tmp_path / "none.txt")
    assert "data/train/readme.txt: contains the login name" in str(ei.value)
    assert f"owner {USER}" not in str(ei.value)


def test_planted_holdout_token_fails_without_printing_it(B, tmp_path, capsys):
    secret = "HOLDOUT-TOKEN-" + "9f" * 12
    token_file = tmp_path / ".local" / "p3_holdout_token.txt"
    _w(token_file, secret + "\n")
    repo = make_tree(tmp_path / "repo")
    _w(repo / "src" / "pkg" / "leak.py", f"TOKEN = '{secret}'\n")
    with pytest.raises(B.BuildError) as ei:
        _build(B, repo, tmp_path / "dist", token_path=token_file)
    out = capsys.readouterr()
    assert "src/pkg/leak.py" in str(ei.value) and "holdout token" in str(ei.value)
    assert secret not in str(ei.value) and secret not in out.out and secret not in out.err


def test_token_file_too_short_refuses(B, tmp_path):
    token_file = tmp_path / "short.txt"
    _w(token_file, "abc\n")
    repo = make_tree(tmp_path / "repo")
    with pytest.raises(B.BuildError):
        _build(B, repo, tmp_path / "dist", token_path=token_file)


def test_local_or_approval_file_in_include_is_refused(B, tmp_path):
    repo = make_tree(tmp_path / "repo", include_extra="")
    _w(repo / ".local" / "p3_holdout_token.txt", "x" * 40)
    _w(repo / "approval" / "gpu_approval.json", '{"token": "%s"}' % ("y" * 40))
    inc = repo / "release" / "INCLUDE.txt"
    inc.write_text(inc.read_text() + ".local/p3_holdout_token.txt => extra/token.txt\n")
    with pytest.raises(B.BuildError) as ei:
        _build(B, repo, tmp_path / "dist", token_path=tmp_path / "none.txt")
    assert "refused paths" in str(ei.value) and ".local" in str(ei.value)
    inc.write_text((repo / "release" / "INCLUDE.txt").read_text().replace(
        ".local/p3_holdout_token.txt => extra/token.txt\n", "approval/gpu_approval.json => approval/gpu_approval.json\n"))
    with pytest.raises(B.BuildError) as ei2:
        _build(B, repo, tmp_path / "dist2", token_path=tmp_path / "none.txt")
    assert "gpu_approval" in str(ei2.value)


def test_missing_required_input_fails_unless_allow_missing(B, tmp_path):
    repo = make_tree(tmp_path / "repo", include_extra="runs/p3g2/data/PROVENANCE.json => manifests/PROVENANCE.json\n")
    with pytest.raises(B.BuildError) as ei:
        _build(B, repo, tmp_path / "dist", token_path=tmp_path / "none.txt")
    assert "missing input" in str(ei.value) and "PROVENANCE" in str(ei.value)
    res, logs = _build(B, repo, tmp_path / "dist2", token_path=tmp_path / "none.txt", allow_missing=True)
    assert any("allow-missing" in w for w in res["warnings"])


def test_data_lock_mismatch_and_unlisted_data_fail(B, tmp_path):
    repo = make_tree(tmp_path / "repo", lock_override="0" * 64 + "  train/a.txt\n" +
                     f"{'1' * 64}  train/sub/b.txt\n")
    with pytest.raises(B.BuildError) as ei:
        _build(B, repo, tmp_path / "dist", token_path=tmp_path / "none.txt")
    assert "does not verify against the lock" in str(ei.value)
    repo2 = make_tree(tmp_path / "repo2")
    _w(repo2 / "data" / "train" / "extra.txt", "not in the lock\n")
    with pytest.raises(B.BuildError) as ei2:
        _build(B, repo2, tmp_path / "dist2", token_path=tmp_path / "none.txt")
    assert "not in DATA_LOCK" in str(ei2.value)


def test_symlink_is_refused(B, tmp_path):
    repo = make_tree(tmp_path / "repo")
    target = tmp_path / "outside.txt"
    target.write_text("outside\n")
    os.symlink(target, repo / "src" / "pkg" / "link.py")
    with pytest.raises(B.BuildError) as ei:
        _build(B, repo, tmp_path / "dist", token_path=tmp_path / "none.txt")
    assert "symlink refused" in str(ei.value)


def test_free_space_guard_fails_before_writing(B, tmp_path, monkeypatch):
    repo = make_tree(tmp_path / "repo")

    class _Usage:
        free = 10

    monkeypatch.setattr(B.shutil, "disk_usage", lambda p: _Usage())
    out = tmp_path / "dist"
    with pytest.raises(B.BuildError) as ei:
        _build(B, repo, out, token_path=tmp_path / "none.txt")
    assert "free space" in str(ei.value)
    assert not (out / B.ARCHIVE_NAME).exists()


def test_pins_are_enforced_when_present(B, tmp_path):
    repo = make_tree(tmp_path / "repo")
    entries = {"manifests/P3_SPLIT_MANIFEST.json": B.Entry("manifests/P3_SPLIT_MANIFEST.json",
                                                            repo / "data" / "train" / "a.txt")}
    with pytest.raises(B.BuildError) as ei:
        B.check_pins(repo, entries)
    assert "split manifest" in str(ei.value)


def test_cli_fails_with_exit_1_on_refusal(B, tmp_path):
    repo = make_tree(tmp_path / "repo")
    _w(repo / "src" / "pkg" / "bad.py", f"{HOME}/x\n")
    r = subprocess.run([sys.executable, str(BUILD_PY), "--repo", str(repo), "--out", str(tmp_path / "d"),
                        "--token-file", str(tmp_path / "none.txt")], capture_output=True, text=True)
    assert r.returncode == 1
    assert "src/pkg/bad.py" in r.stderr and HOME not in r.stderr
