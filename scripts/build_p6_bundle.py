#!/usr/bin/env python3
"""Build the P6 closed-loop GPU bundle ``OpenRealityView_P6_Closed.tar.gz`` (+ external ``.sha256``). Nothing is uploaded.

Layout and inclusion: ``release/p6/INCLUDE_P6.txt`` (``?`` marks an optional source) and the EXCLUDE lists. The bundle
root holds the entry points (run_p6.sh, verify_p6_bundle.sh, setup_p6_sim.sh, egl_selftest.py, approve_p6.py), the
run plan, the shared P3 setup helpers (lib.sh, setup_env.sh, verify_gpu.sh, requirements), ``src/openrealityview/``,
``scripts/`` and ``configs/``. The refusal rules and the streaming hash helpers come from ``scripts/build_release.py``
(the P3 builder, read-only; imported, not copied).

Hard refusals (the build fails and names the offenders): ``.local/``, ``.venv*``, ``.claude/``, ``.git/``, ``runs/``
content, ``approval/`` and any ``gpu_approval`` file name, token or key-like file, checkpoints, symlinks, and any file
whose bytes contain the absolute home path, the login name, or an approval token value read from ``.local/`` or
``approval/``. Content is never printed; only names are.

Usage::

    .venv/bin/python scripts/build_p6_bundle.py --dry-run          # include list, MISSING optionals, stage plan, budget
    .venv/bin/python scripts/build_p6_bundle.py --check-only       # every check, no archive
    .venv/bin/python scripts/build_p6_bundle.py --out runs/p6/bundle   # writes the archive, its sha256 and nothing else

Exit codes: 0 ok, 2 usage, 3 refused (a hard refusal), 4 missing required input.
"""

from __future__ import annotations

import argparse
import fnmatch
import gzip
import hashlib
import importlib.util
import io
import json
import os
import sys
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

REPO = Path(__file__).resolve().parents[1]
RELEASE_NAME = "OpenRealityView_P6_Closed"
ARCHIVE_NAME = RELEASE_NAME + ".tar.gz"
SHA_NAME = ARCHIVE_NAME + ".sha256"
MANIFEST_NAME = "RELEASE_MANIFEST.sha256"
DEFAULT_SDE = 1767225600  # 2026-01-01T00:00:00Z when SOURCE_DATE_EPOCH is unset
MIN_SECRET_LEN = 8
EXIT_OK, EXIT_USAGE, EXIT_REFUSED, EXIT_MISSING = 0, 2, 3, 4
#: Path parts and name patterns that never ship, on top of the P3 builder's rules.
EXTRA_REFUSE_PARTS = {".local", ".venv", ".venv-release", ".claude", ".git", "__pycache__", "approval", "runs", "dist"}
EXTRA_REFUSE_NAME_GLOBS = ("*gpu_approval*", "*.token", "*.key", "*.pem", "*.pt", "*.pth", "*.ckpt", "*.safetensors",
                           "*.partial", "*.pyc", "*.pyo")


class BuildError(Exception):
    pass


@dataclass(frozen=True)
class Rule:
    src: str
    arc: str
    is_dir: bool
    optional: bool
    line_no: int


def _load_p3_helpers():
    """Import the P3 builder's pure helpers (refusal rules, exclusion, home needles) without copying them."""
    spec = importlib.util.spec_from_file_location("_p3_build_release", REPO / "scripts" / "build_release.py")
    if spec is None or spec.loader is None:  # pragma: no cover
        raise BuildError("cannot load scripts/build_release.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses in the P3 file need their module registered before execution
    spec.loader.exec_module(mod)  # no side effects at import (main() is guarded)
    return mod


P3 = _load_p3_helpers()


def parse_include(path: Path) -> List[Rule]:
    rules: List[Rule] = []
    for no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        optional = line.startswith("?")
        if optional:
            line = line[1:].strip()
        if "=>" not in line:
            raise BuildError(f"{path}:{no}: expected '<src> => <arc>'")
        src, arc = (x.strip() for x in line.split("=>", 1))
        is_dir = src.endswith("/")
        if arc.endswith("/") != is_dir:
            raise BuildError(f"{path}:{no}: a directory source needs a directory target ending in '/'")
        rules.append(Rule(src.rstrip("/"), arc.rstrip("/"), is_dir, optional, no))
    return rules


def _exclude_patterns(repo: Path) -> List[str]:
    pats = P3.load_exclude(repo / "release" / "EXCLUDE.txt")
    pats += P3.load_exclude(repo / "release" / "p6" / "EXCLUDE_P6.txt")
    return pats


def _refusal(arc: str, *, is_source: bool = False) -> Optional[str]:
    reason = P3.refusal_reason(arc, is_source=is_source)
    if reason:
        return reason
    parts = arc.split("/")
    for p in parts:
        if p in EXTRA_REFUSE_PARTS:
            return f"forbidden path component '{p}'"
    for g in EXTRA_REFUSE_NAME_GLOBS:
        if fnmatch.fnmatch(parts[-1], g):
            return f"forbidden file name pattern '{g}'"
    return None


@dataclass
class Plan:
    entries: Dict[str, Path]  # arc -> source file
    missing_optional: List[str]
    refused: List[str]


def collect(repo: Path, rules: Sequence[Rule], exclude: Sequence[str]) -> Plan:
    entries: Dict[str, Path] = {}
    missing_opt: List[str] = []
    refused: List[str] = []
    for r in rules:
        src = repo / r.src
        if not src.exists():
            if r.optional:
                missing_opt.append(f"{r.src} => {r.arc} (INCLUDE_P6.txt line {r.line_no})")
                continue
            raise BuildError(f"missing required input: {r.src} (INCLUDE_P6.txt line {r.line_no})")
        if r.is_dir:
            if not src.is_dir():
                raise BuildError(f"expected a directory: {r.src}")
            for dirpath, dirnames, filenames in os.walk(src, followlinks=False):
                dirnames.sort()
                for name in sorted(filenames):
                    full = Path(dirpath) / name
                    rel_in = full.relative_to(src).as_posix()
                    arc = f"{r.arc}/{rel_in}"
                    if full.is_symlink():
                        raise BuildError(f"symlink refused: {full.relative_to(repo).as_posix()}")
                    if P3.excluded(rel_in, exclude) or P3.excluded(arc, exclude):
                        continue
                    why = _refusal(arc)
                    if why:
                        refused.append(f"{arc}: {why}")
                        continue
                    entries[arc] = full
        else:
            if src.is_symlink():
                raise BuildError(f"symlink refused: {r.src}")
            if not src.is_file():
                raise BuildError(f"not a file: {r.src}")
            why = _refusal(r.arc)
            if why:
                refused.append(f"{r.arc}: {why}")
                continue
            entries[r.arc] = src
    return Plan(entries=dict(sorted(entries.items())), missing_optional=missing_opt, refused=refused)


def _secret_values(repo: Path) -> List[str]:
    """Approval tokens that exist in the repo's local areas (values only used for the scan; never printed)."""
    vals: List[str] = []
    for base in (repo / ".local", repo / "approval"):
        if not base.is_dir():
            continue
        for p in base.rglob("*.json"):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(data, dict) and isinstance(data.get("token"), str) and len(data["token"]) >= MIN_SECRET_LEN:
                vals.append(data["token"])
    return vals


def scan_content(entries: Dict[str, Path], needles: Sequence[str]) -> List[str]:
    """Names (never content) of entries whose bytes contain any needle."""
    nb = [n.encode("utf-8") for n in needles if n and len(n) >= MIN_SECRET_LEN]
    if not nb:
        return []
    overlap = max(len(n) for n in nb) - 1
    offenders: List[str] = []
    for arc, src in entries.items():
        tail = b""
        hit = False
        with src.open("rb") as fh:
            while True:
                chunk = fh.read(1 << 20)
                if not chunk:
                    break
                buf = tail + chunk
                if any(n in buf for n in nb):
                    hit = True
                    break
                tail = buf[-overlap:] if overlap > 0 else b""
        if hit:
            offenders.append(f"{arc} (contains a forbidden value)")
    return offenders


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _tinfo(name: str, size: int, sde: int, mode: int, is_dir: bool = False) -> tarfile.TarInfo:
    ti = tarfile.TarInfo(name)
    ti.size = 0 if is_dir else size
    ti.mtime = sde
    ti.mode = mode
    ti.uid = ti.gid = 0
    ti.uname = ti.gname = ""
    ti.type = tarfile.DIRTYPE if is_dir else tarfile.REGTYPE
    return ti


def _mode_for(arc: str) -> int:
    if arc.endswith((".sh", ".py")) and arc.split("/")[-1] in ("run_p6.sh", "verify_p6_bundle.sh", "setup_p6_sim.sh",
                                                              "approve_p6.py", "egl_selftest.py", "setup_env.sh",
                                                              "verify_gpu.sh", "lib.sh"):
        return 0o755
    return 0o644


def build(repo: Path, out_dir: Optional[Path], *, check_only: bool = False, dry_run: bool = False,
          source_date_epoch: Optional[int] = None, extra_needles: Sequence[str] = ()) -> Dict[str, object]:
    repo = Path(repo).resolve()
    sde = int(source_date_epoch if source_date_epoch is not None else os.environ.get("SOURCE_DATE_EPOCH", DEFAULT_SDE))
    rules = parse_include(repo / "release" / "p6" / "INCLUDE_P6.txt")
    plan = collect(repo, rules, _exclude_patterns(repo))
    report: Dict[str, object] = {"n_files": len(plan.entries), "missing_optional": plan.missing_optional,
                                 "refused": plan.refused}
    if plan.refused:
        raise BuildError("refused paths (not shipped):\n  " + "\n  ".join(plan.refused[:100]))
    needles = [str(Path.home()), _login()] + list(_secret_values(repo)) + list(extra_needles)
    needles = [n for n in needles if n and len(n) >= 4]
    leaks = scan_content(plan.entries, needles)
    if leaks:
        raise BuildError("content refused (file names only):\n  " + "\n  ".join(leaks[:100]))
    hashes = {arc: _sha_file(src) for arc, src in plan.entries.items()}
    manifest_text = "\n".join(f"{hashes[a]}  {a}" for a in sorted(hashes)) + "\n"
    manifest_bytes = manifest_text.encode("utf-8")
    report.update({"manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                   "payload_bytes": sum(s.stat().st_size for s in plan.entries.values()),
                   "source_date_epoch": sde, "archive": None, "archive_sha256": None})
    if dry_run or check_only or out_dir is None:
        return report
    out_dir = Path(out_dir)
    if not out_dir.is_absolute():
        out_dir = repo / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / ARCHIVE_NAME
    tmp = out_dir / (ARCHIVE_NAME + ".partial")
    if archive.exists():
        raise BuildError(f"{archive} exists: move it aside (never overwritten)")
    with open(tmp, "wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
                tf.addfile(_tinfo(f"{RELEASE_NAME}/", 0, sde, 0o755, is_dir=True))
                tf.addfile(_tinfo(f"{RELEASE_NAME}/{MANIFEST_NAME}", len(manifest_bytes), sde, 0o644),
                           io.BytesIO(manifest_bytes))
                for arc, src in plan.entries.items():
                    size = src.stat().st_size
                    ti = _tinfo(f"{RELEASE_NAME}/{arc}", size, sde, _mode_for(arc))
                    with src.open("rb") as fh:
                        tf.addfile(ti, fh)
    os.replace(tmp, archive)
    archive_sha = _sha_file(archive)
    (out_dir / SHA_NAME).write_text(f"{archive_sha}  {ARCHIVE_NAME}\n", encoding="utf-8")
    report.update({"archive": str(archive), "archive_sha256": archive_sha, "sha_file": str(out_dir / SHA_NAME),
                   "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    verify_archive(archive, needles, expect_manifest_sha=report["manifest_sha256"])
    return report


def verify_archive(archive: Path, needles: Sequence[str], *, expect_manifest_sha: Optional[str] = None) -> None:
    """Re-read the archive: manifest entries match member bytes, no needle in any member, no approval-like names."""
    nb = [n.encode("utf-8") for n in needles if n and len(n) >= MIN_SECRET_LEN]
    with tarfile.open(str(archive), "r:gz") as tf:
        members = {m.name: m for m in tf.getmembers()}
        man = members.get(f"{RELEASE_NAME}/{MANIFEST_NAME}")
        if man is None:
            raise BuildError("archive has no manifest")
        manifest = tf.extractfile(man).read().decode("utf-8")
        if expect_manifest_sha and hashlib.sha256(manifest.encode("utf-8")).hexdigest() != expect_manifest_sha:
            raise BuildError("manifest in archive differs from the manifest computed for it")
        listed = {}
        for line in manifest.splitlines():
            digest, rel = line.split("  ", 1)
            listed[f"{RELEASE_NAME}/{rel}"] = digest
        for name, digest in listed.items():
            m = members.get(name)
            if m is None:
                raise BuildError(f"listed member missing from archive: {name}")
            h = hashlib.sha256()
            fh = tf.extractfile(m)
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
            if h.hexdigest() != digest:
                raise BuildError(f"member hash mismatch: {name}")
            if nb:
                fh = tf.extractfile(m)
                data = fh.read()
                if any(n in data for n in nb):
                    raise BuildError(f"archive member contains a forbidden value (name only): {name}")
        for name in members:
            if "gpu_approval" in name or "/approval/" in f"/{name}" or name.endswith(".token"):
                raise BuildError(f"archive contains an approval/token name: {name}")


def _login() -> str:
    import getpass

    try:
        return getpass.getuser()
    except Exception:  # pragma: no cover
        return ""


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, default=REPO)
    ap.add_argument("--out", type=Path, default=Path("runs/p6/bundle"))
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the include list, the stage plan and the budget")
    a = ap.parse_args(list(argv) if argv is not None else None)
    try:
        if a.dry_run:
            report = build(a.repo, None, dry_run=True)
            _print_dry_run(a.repo, report)
            return EXIT_OK
        report = build(a.repo, None if a.check_only else a.out, check_only=a.check_only)
    except BuildError as exc:
        msg = str(exc)
        print(f"BUILD REFUSED: {msg}", file=sys.stderr)
        return EXIT_MISSING if msg.startswith("missing required") else EXIT_REFUSED
    print(json.dumps({k: v for k, v in report.items() if k not in ("refused",)}, indent=2, sort_keys=True))
    return EXIT_OK


def _print_dry_run(repo: Path, report: Dict[str, object]) -> None:
    from openrealityview.closed_loop.stages import format_plan, load_plan  # noqa: WPS433 (import after sys.path)

    print("DRY RUN (no archive written; no GPU; no nvidia-smi)")
    print(f"included files: {report['n_files']}  payload bytes: {report['payload_bytes']}")
    print(f"manifest sha256 (would be): {report['manifest_sha256']}")
    if report["missing_optional"]:
        print("OPTIONAL inputs missing (not shipped; the stage that needs them will fail at run time):")
        for m in report["missing_optional"]:
            print(f"  - {m}")
    print("")
    plan = load_plan(repo / "release" / "p6" / "run_plan.yaml")
    print(format_plan(plan, cap_h=plan.cap_gpu_h, approvals={}))


if __name__ == "__main__":
    sys.path.insert(0, str(REPO / "src"))
    raise SystemExit(main())
