#!/usr/bin/env python3
"""Build dist/OpenRealityView_P3_FullTrain.tar.gz and its .sha256 (P3-G2 portable GPU training release).

Layout and inclusion rules: release/INCLUDE.txt and release/EXCLUDE.txt. Hard refusals (never shipped, the build fails
and lists the offenders by name): .venv*, .local/, .claude/, .git/, CLAUDE.md, AGENTS.md, SLP and docs/logs files,
gpu_approval.json, token files, checkpoints (*.pt, *.ckpt, *.pth), __pycache__, dist/, runs/ and examples/ paths that
were not mapped, symlinks, any holdout directory, and any file whose bytes contain the absolute home path, the login
name, or the holdout token value.

Streaming: the 320 MB dataset is read twice (hash and scan pass, then archive pass that re-hashes while writing and
compares with the manifest) and never copied to a staging directory. Archive entries are sorted, owner 0/0, mode
normalised, mtime = SOURCE_DATE_EPOCH, gzip mtime 0.

The build FAILS when a required input is missing (the P3-G2 peers' manifests/PROVENANCE.json and
manifests/geometric_reference/ are required for the final build). --allow-missing exists for tests and measurement
only: it prints a loud WARNING and the result is not a release.

Usage:  .venv/bin/python scripts/build_release.py --out dist            (make gpu-package)
        python3 scripts/build_release.py --out <scratch> --check-only   (verify without writing an archive)
"""

from __future__ import annotations

import argparse
import fnmatch
import gzip
import hashlib
import io
import os
import re
import shutil
import sys
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

RELEASE_NAME = "OpenRealityView_P3_FullTrain"
ARCHIVE_NAME = RELEASE_NAME + ".tar.gz"
SHA_NAME = ARCHIVE_NAME + ".sha256"
MANIFEST_NAME = "RELEASE_MANIFEST.sha256"
DEFAULT_SDE = 1767225600  # 2026-01-01T00:00:00Z when SOURCE_DATE_EPOCH is not set
TOKEN_REL = ".local/p3_holdout_token.txt"
MIN_TOKEN_LEN_FOR_SCAN = 8

# Pins (the same values as the trainer's config and the P3-G0 bundle; a change here is an approval change)
PIN_SPLIT_MANIFEST_SHA256 = "d2d1c3a2661827b2362a409e241a1afbc8c93a94b522227d78b740cf42ec23da"
PIN_DATA_LOCK_SHA256 = "4d96c25c5ff86ab3c09bf7892cf00a2b2efef1b60e1c7d40937d0a2366796d14"



def default_home_needles() -> List[str]:
    """The absolute home directory and the login name of the machine that builds the archive. Computed at run time so
    that no private path is written into tracked code."""
    import getpass

    needles = [str(Path.home())]
    try:
        user = getpass.getuser()
    except Exception:  # pragma: no cover - no login name in some containers
        user = ""
    if user:
        needles.append(user)
    return [n for n in needles if len(n) >= 4]

REFUSE_PATH_PARTS = {".venv", ".venv-release", ".local", ".claude", ".git", "__pycache__", "dist", ".pytest_cache",
                     "node_modules", "holdout", "history"}
REFUSE_PATH_PREFIXES = ("runs/", "examples/", "frontend/", "docs/logs/", "docs/SLP", ".claude/", ".local/",
                        "CLAUDE.md", "AGENTS.md", ".env")
REFUSE_NAME_GLOBS = ("gpu_approval.json", "*.pt", "*.ckpt", "*.pth", "*.token", "*holdout_token*", "*.partial",
                     "*.pyc", ".env", "CLAUDE.md", "AGENTS.md", "*.egg-info")
REFUSE_NAME_SUBSTRINGS = ("SLP_HOOK", "P3G0_SLP", "gpu_approval")

KEEP_FILES = {"outputs/.keep"}


class BuildError(Exception):
    pass


@dataclass(frozen=True)
class Entry:
    arc: str  # release-relative path, POSIX
    src: Path


@dataclass(frozen=True)
class IncludeRule:
    src: str
    arc: str
    is_dir: bool
    line_no: int


def parse_include(path: Path) -> List[IncludeRule]:
    rules: List[IncludeRule] = []
    for no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=>" not in line:
            raise BuildError(f"{path}:{no}: expected '<src> => <arc>'")
        src, arc = (x.strip() for x in line.split("=>", 1))
        is_dir = src.endswith("/")
        if arc.endswith("/") != is_dir:
            raise BuildError(f"{path}:{no}: a directory source needs a directory target ending in '/'")
        rules.append(IncludeRule(src.rstrip("/"), arc.rstrip("/"), is_dir, no))
    return rules


def load_exclude(path: Path) -> List[str]:
    if not path.exists():
        return []
    out = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            out.append(line)
    return out


def excluded(rel: str, patterns: Sequence[str]) -> bool:
    parts = rel.split("/")
    for pat in patterns:
        stripped = pat[3:] if pat.startswith("**/") else pat
        if fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(rel, stripped):
            return True
        for i in range(len(parts)):
            if fnmatch.fnmatch("/".join(parts[i:]), stripped):
                return True
    return False


def refusal_reason(arc: str, *, is_source: bool = False) -> Optional[str]:
    """Hard refusal by path. Applied to the archive path AND to the repository source path. For a source, the
    'runs/' prefix is allowed (the mapped dataset and split files live there); every other rule still applies."""
    if arc in KEEP_FILES and not is_source:
        return None
    parts = arc.split("/")
    base = parts[-1]
    if arc.startswith("outputs/") and not is_source:
        return "outputs/ (only outputs/.keep is shipped)"
    for p in parts:
        if p in REFUSE_PATH_PARTS or p.startswith(".venv"):
            return f"forbidden path component '{p}'"
    for pref in REFUSE_PATH_PREFIXES:
        if is_source and pref == "runs/":
            continue
        if arc == pref.rstrip("/") or arc.startswith(pref):
            return f"forbidden prefix '{pref}'"
    for g in REFUSE_NAME_GLOBS:
        if fnmatch.fnmatch(base, g):
            return f"forbidden file name pattern '{g}'"
    for s in REFUSE_NAME_SUBSTRINGS:
        if s in arc:
            return f"forbidden name substring '{s}'"
    return None


def collect(repo: Path, rules: List[IncludeRule], exclude: List[str], allow_missing: bool,
            warnings: List[str]) -> List[Entry]:
    entries: Dict[str, Entry] = {}
    for r in rules:
        src = repo / r.src
        if not src.exists():
            msg = f"missing input: {r.src} (INCLUDE.txt line {r.line_no})"
            if allow_missing:
                warnings.append("WARNING (allow-missing): " + msg)
                continue
            raise BuildError(msg)
        if r.is_dir:
            if not src.is_dir():
                raise BuildError(f"expected a directory: {r.src}")
            for dirpath, dirnames, filenames in os.walk(src, followlinks=False):
                dirnames.sort()
                for name in sorted(filenames):
                    full = Path(dirpath) / name
                    rel_src = full.relative_to(repo).as_posix()
                    rel_in = full.relative_to(src).as_posix()
                    arc = f"{r.arc}/{rel_in}"
                    if full.is_symlink():
                        raise BuildError(f"symlink refused: {rel_src}")
                    if excluded(rel_in, exclude) or excluded(arc, exclude):
                        continue
                    if arc in entries and entries[arc].src != full:
                        raise BuildError(f"two sources map to {arc}")
                    entries[arc] = Entry(arc, full)
        else:
            if src.is_symlink():
                raise BuildError(f"symlink refused: {r.src}")
            if not src.is_file():
                raise BuildError(f"not a file: {r.src}")
            if r.arc in entries and entries[r.arc].src != src:
                raise BuildError(f"two sources map to {r.arc}")
            entries[r.arc] = Entry(r.arc, src)
    return [entries[k] for k in sorted(entries)]


def _scan_stream(fh, needles: List[bytes], overlap: int) -> Tuple[str, Optional[bytes]]:
    """Returns (sha256 hex, first needle found or None). Reads the whole stream once."""
    h = hashlib.sha256()
    tail = b""
    hit: Optional[bytes] = None
    while True:
        chunk = fh.read(1 << 20)
        if not chunk:
            break
        h.update(chunk)
        if hit is None:
            buf = tail + chunk
            for n in needles:
                if n in buf:
                    hit = n
                    break
            tail = buf[-overlap:] if overlap > 0 else b""
    return h.hexdigest(), hit


def check_pins(repo: Path, entries: Dict[str, Entry]) -> None:
    """Pinned inputs must match the shipped bytes (config hash of the manifest, data lock, split manifest)."""
    def sha(arc: str) -> str:
        with entries[arc].src.open("rb") as fh:
            return _scan_stream(fh, [], 0)[0]

    if "manifests/P3_SPLIT_MANIFEST.json" in entries:
        got = sha("manifests/P3_SPLIT_MANIFEST.json")
        if got != PIN_SPLIT_MANIFEST_SHA256:
            raise BuildError(f"split manifest sha256 {got} != pin {PIN_SPLIT_MANIFEST_SHA256}")
    if "manifests/DATA_LOCK.sha256" in entries:
        got = sha("manifests/DATA_LOCK.sha256")
        if got != PIN_DATA_LOCK_SHA256:
            raise BuildError(f"DATA_LOCK.sha256 {got} != pin {PIN_DATA_LOCK_SHA256}")
    if "config/p3_full.yaml" in entries:
        import yaml

        cfg = yaml.safe_load(entries["config/p3_full.yaml"].src.read_text(encoding="utf-8")) or {}
        p3 = cfg.get("p3") or {}
        if p3.get("manifest_sha256") != PIN_SPLIT_MANIFEST_SHA256:
            raise BuildError("config/p3_full.yaml p3.manifest_sha256 is not the pinned split manifest hash")
        for key in ("manifest", "data_lock", "data_lock_record", "scenes_root"):
            val = str(p3.get(key, ""))
            if not val or val.startswith("/") or val.startswith("runs/") or ".." in val.split("/"):
                raise BuildError(f"config/p3_full.yaml p3.{key} must be a release-relative path, got {val!r}")
        for k, v in (p3.get("dataset_dir_map") or {}).items():
            if str(v).startswith("/") or ".." in str(v).split("/"):
                raise BuildError(f"config/p3_full.yaml dataset_dir_map value not release-relative: {v!r}")
    if "manifests/DATA_LOCK.sha256" in entries and "data/train/SCENE_PARAMS.json" not in entries:
        raise BuildError("data/train is missing from the archive plan")


def verify_data_lock(entries: Dict[str, Entry], hashes: Dict[str, str]) -> int:
    """Every DATA_LOCK line must match the hash of the shipped file under data/, and no data/ file may be unlisted."""
    lock = entries.get("manifests/DATA_LOCK.sha256")
    if lock is None:
        raise BuildError("manifests/DATA_LOCK.sha256 is not in the archive plan")
    listed: Dict[str, str] = {}
    for line in lock.src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sha, rel = line.split(None, 1)
        listed["data/" + rel.strip()] = sha
    mismatches = [a for a, s in listed.items() if a not in hashes or hashes[a] != s]
    data_files = {a for a in hashes if a.startswith("data/")}
    unlisted = sorted(data_files - set(listed))
    problems = []
    if mismatches:
        problems.append(f"{len(mismatches)} data file(s) differ from DATA_LOCK (first: {mismatches[:5]})")
    if unlisted:
        problems.append(f"{len(unlisted)} data file(s) not in DATA_LOCK (first: {unlisted[:5]})")
    if problems:
        raise BuildError("data does not verify against the lock: " + "; ".join(problems))
    return len(listed)


def build(repo: Path, out_dir: Path, *, allow_missing: bool = False, check_only: bool = False,
          source_date_epoch: Optional[int] = None, token_path: Optional[Path] = None,
          home_needles: Optional[Sequence[str]] = None, enforce_pins: bool = True, log=print) -> Dict[str, object]:
    """enforce_pins=False exists only for the unit tests (miniature trees cannot carry the real pins)."""
    repo = repo.resolve()
    sde = int(source_date_epoch if source_date_epoch is not None else os.environ.get("SOURCE_DATE_EPOCH", DEFAULT_SDE))
    warnings: List[str] = []
    rules = parse_include(repo / "release" / "INCLUDE.txt")
    exclude = load_exclude(repo / "release" / "EXCLUDE.txt")
    entries_list = collect(repo, rules, exclude, allow_missing, warnings)
    for w in warnings:
        log(w)
    entries = {e.arc: e for e in entries_list}

    offenders: List[str] = []
    for e in entries_list:
        reason = refusal_reason(e.arc)
        if reason:
            offenders.append(f"{e.arc}: {reason}")
        src_rel = e.src.relative_to(repo).as_posix()
        reason_src = refusal_reason(src_rel, is_source=True)
        if reason_src:
            offenders.append(f"{e.arc} <- {src_rel}: source {reason_src}")
    if offenders:
        raise BuildError("refused paths (not shipped):\n  " + "\n  ".join(offenders[:100]))

    # secret value: read in-process, never printed
    token: Optional[str] = None
    tpath = token_path if token_path is not None else repo / TOKEN_REL
    if tpath.exists():
        token = tpath.read_text(encoding="utf-8").strip()
        if len(token) < MIN_TOKEN_LEN_FOR_SCAN:
            raise BuildError("holdout token file is too short to scan reliably (refusing to build)")
    else:
        log(f"NOTE: no holdout token file at {TOKEN_REL}: token scan has nothing to compare (no token exists here)")

    homes = list(home_needles) if home_needles is not None else default_home_needles()
    needles = [n.encode() for n in homes]
    needles.append(str(repo).encode())
    if token:
        needles.append(token.encode())
    overlap = max(len(n) for n in needles) - 1

    # ---- pass 1: hash + scan every shipped file
    hashes: Dict[str, str] = {}
    sizes: Dict[str, int] = {}
    leaks: List[str] = []
    for arc, e in entries.items():
        with e.src.open("rb") as fh:
            digest, hit = _scan_stream(fh, needles, overlap)
        hashes[arc] = digest
        sizes[arc] = e.src.stat().st_size
        if hit is not None:
            if token and hit == token.encode():
                label = "the holdout token value"
            elif hit == str(repo).encode():
                label = "the repository absolute path"
            elif any(hit == h.encode() for h in homes if h != str(repo)) and hit != str(Path.home()).encode():
                label = "the login name"
            else:
                label = "an absolute home path"
            leaks.append(f"{arc}: contains {label}")
    if leaks:
        raise BuildError("content refused (file names only):\n  " + "\n  ".join(leaks[:100]))

    # ---- pins and data lock (on the shipped bytes)
    if enforce_pins:
        check_pins(repo, entries)
    n_lock = verify_data_lock(entries, hashes)
    log(f"data verified against DATA_LOCK: {n_lock} files")

    # ---- generated entries
    manifest_lines = [f"{hashes[a]}  {a}" for a in sorted(hashes)]
    manifest_lines.append(f"{hashlib.sha256(b'').hexdigest()}  outputs/.keep")
    manifest_text = "\n".join(manifest_lines) + "\n"
    manifest_bytes = manifest_text.encode("utf-8")
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    total_src = sum(sizes.values()) + len(manifest_bytes)
    n_files = len(entries) + 2  # + manifest + outputs/.keep

    log(f"shipped entries: {n_files} files (data: {sum(1 for a in entries if a.startswith('data/'))}, "
        f"source bytes: {total_src / 1e6:.1f} MB)")
    if check_only:
        log("CHECK ONLY: no archive written. All checks passed.")
        return {"files": n_files, "bytes": total_src, "manifest_sha256": manifest_sha, "archive": None,
                "warnings": warnings}

    out_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out_dir).free
    need = 2 * total_src
    if free < need:
        raise BuildError(f"free space {free / 1e9:.2f} GB < 2 x estimated archive {total_src / 1e9:.2f} GB")

    archive = out_dir / ARCHIVE_NAME
    partial = out_dir / (ARCHIVE_NAME + ".partial")
    if partial.exists():
        partial.unlink()
    with open(partial, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6) as gz:
            with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
                _add_dir(tf, RELEASE_NAME + "/", sde)
                for arc in sorted(list(entries) + ["outputs/.keep"]):
                    if arc == MANIFEST_NAME:
                        continue
                    if arc == "outputs/.keep":
                        _add_bytes(tf, f"{RELEASE_NAME}/outputs/.keep", b"", sde, 0o644)
                        continue
                    _add_file(tf, f"{RELEASE_NAME}/{arc}", entries[arc].src, hashes[arc], sde)
                _add_bytes(tf, f"{RELEASE_NAME}/{MANIFEST_NAME}", manifest_bytes, sde, 0o644)
    os.replace(partial, archive)
    archive_sha = _sha_file(archive)
    (out_dir / SHA_NAME).write_text(f"{archive_sha}  {ARCHIVE_NAME}\n", encoding="utf-8")
    log(f"archive: {archive} ({archive.stat().st_size / 1e6:.1f} MB)")
    log(f"sha256:  {archive_sha}  ({SHA_NAME} written)")
    return {"files": n_files, "bytes": archive.stat().st_size, "manifest_sha256": manifest_sha,
            "archive": str(archive), "archive_sha256": archive_sha, "warnings": warnings}


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _mode_for(arc: str) -> int:
    return 0o755 if arc.endswith(".sh") else 0o644


def _tinfo(name: str, size: int, sde: int, mode: int, is_dir: bool = False) -> tarfile.TarInfo:
    ti = tarfile.TarInfo(name)
    ti.size = size
    ti.mtime = sde
    ti.mode = 0o755 if is_dir else mode
    ti.uid = 0
    ti.gid = 0
    ti.uname = ""
    ti.gname = ""
    ti.type = tarfile.DIRTYPE if is_dir else tarfile.REGTYPE
    return ti


def _add_dir(tf: tarfile.TarFile, name: str, sde: int) -> None:
    tf.addfile(_tinfo(name, 0, sde, 0o755, is_dir=True))


def _add_bytes(tf: tarfile.TarFile, name: str, data: bytes, sde: int, mode: int) -> None:
    tf.addfile(_tinfo(name, len(data), sde, mode), io.BytesIO(data))


class _HashingFile:
    """Read-only file wrapper that hashes what tarfile copies (streaming; no staging copy)."""

    def __init__(self, fh):
        self._fh = fh
        self.h = hashlib.sha256()

    def read(self, n: int = -1) -> bytes:
        data = self._fh.read(n)
        self.h.update(data)
        return data


def _add_file(tf: tarfile.TarFile, name: str, src: Path, expect_sha: str, sde: int) -> None:
    size = src.stat().st_size
    with src.open("rb") as fh:
        wrapped = _HashingFile(fh)
        tf.addfile(_tinfo(name, size, sde, _mode_for(name)), wrapped)
    if wrapped.h.hexdigest() != expect_sha:
        raise BuildError(f"{src} changed while building (sha256 differs from the scan pass): refusing")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="build the P3-G2 GPU training release archive")
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--out", default="dist")
    ap.add_argument("--allow-missing", action="store_true",
                    help="TESTS/MEASUREMENT ONLY: skip missing inputs with a WARNING (the result is not a release)")
    ap.add_argument("--check-only", action="store_true", help="run every check, write no archive")
    ap.add_argument("--token-file", default=None, help="holdout token file (default: <repo>/.local/...)")
    args = ap.parse_args(argv)
    repo = Path(args.repo)
    out = Path(args.out)
    if not out.is_absolute():
        out = repo / out
    t0 = time.time()
    try:
        res = build(repo, out, allow_missing=args.allow_missing, check_only=args.check_only,
                    token_path=Path(args.token_file) if args.token_file else None)
    except BuildError as exc:
        print(f"BUILD FAILED: {exc}", file=sys.stderr)
        return 1
    if args.allow_missing:
        print("WARNING: --allow-missing was used. This output is NOT a release.", file=sys.stderr)
    print(f"done in {time.time() - t0:.1f} s; files={res['files']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
