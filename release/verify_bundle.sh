#!/usr/bin/env bash
# verify_bundle.sh: integrity of the release tree against RELEASE_MANIFEST.sha256. Pure coreutils (no Python, no
# network). Run FIRST by train.sh, before any Python or training code.
#
# Trust root: the manifest is INSIDE the archive, so a tampered archive can carry a matching manifest. The real trust
# root is the external OpenRealityView_P3_FullTrain.tar.gz.sha256 that you check on the workstation BEFORE extraction:
#   sha256sum -c OpenRealityView_P3_FullTrain.tar.gz.sha256
#
# Checks: (1) manifest exists and has relative paths only; (2) every listed file matches its sha256; (3) no unlisted
# file exists in the tree (outputs/, .venv-release/, approval/ and bytecode caches are runtime areas and are excluded).
# Exit 0: verified. Exit 20: integrity failure (the message names the files; nothing is changed).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$ROOT" || exit 20
MANIFEST="RELEASE_MANIFEST.sha256"

if [ ! -f "$MANIFEST" ]; then
  echo "FAIL $MANIFEST missing: this is not a verified release tree" >&2
  exit 20
fi

# (1) well-formed, relative paths only (no absolute paths, no ..)
bad_lines="$(grep -Ev '^[0-9a-f]{64}  [^/].*$' "$MANIFEST" | grep -v '^$' || true)"
if [ -n "$bad_lines" ] || grep -Eq '  (.*/)?\.\./' "$MANIFEST"; then
  echo "FAIL $MANIFEST has malformed, absolute or parent-relative entries:" >&2
  printf '%s\n' "$bad_lines" | head -n 20 >&2
  exit 20
fi
if grep -Eq "  ${MANIFEST}\$" "$MANIFEST"; then
  echo "FAIL $MANIFEST lists itself" >&2
  exit 20
fi

# (2) every listed file
check_out="$(sha256sum -c --quiet "$MANIFEST" 2>&1)"
check_rc=$?
if [ "$check_rc" -ne 0 ]; then
  echo "FAIL sha256 mismatch or missing file (first lines):" >&2
  printf '%s\n' "$check_out" | head -n 20 >&2
  exit 20
fi
listed="$(awk '{print $2}' "$MANIFEST" | sort)"
n_listed="$(printf '%s\n' "$listed" | grep -c . || true)"

# (3) no unlisted files
unlisted="$(comm -23 \
  <(find . -type f \
      ! -path './outputs/*' ! -path './.venv-release/*' ! -path './approval/*' \
      ! -name "$MANIFEST" ! -path '*/__pycache__/*' ! -name '*.pyc' \
      | sed 's#^\./##' | sort) \
  <(printf '%s\n' "$listed" | sort))"
if [ -n "$unlisted" ]; then
  echo "FAIL unlisted files present (not in $MANIFEST):" >&2
  printf '%s\n' "$unlisted" | head -n 50 >&2
  exit 20
fi
echo "BUNDLE OK: $n_listed files match $MANIFEST; no unlisted files (outputs/, .venv-release/, approval/ excluded)."
exit 0
