#!/usr/bin/env bash
# verify_p6_bundle.sh: integrity of the P6 bundle tree against RELEASE_MANIFEST.sha256. Pure coreutils (no Python,
# no network, no GPU, no nvidia-smi). Run FIRST by run_p6.sh, before any Python code.
#
# Trust root: the manifest is INSIDE the archive, so a tampered archive can carry a matching manifest. The real trust
# root is the EXTERNAL OpenRealityView_P6_Closed.tar.gz.sha256, checked on the workstation BEFORE extraction:
#   sha256sum -c OpenRealityView_P6_Closed.tar.gz.sha256
#
# Checks: (1) manifest exists and has relative paths only; (2) every listed file matches its sha256; (3) no unlisted
# file exists in the tree. Runtime areas are excluded from (3): runs/p6/ (outputs, budget pool), approval/ (operator
# approvals), .venv-release/ (release virtualenv) and bytecode caches.
# Exit 0: verified. Exit 20: integrity failure (the message names the files; nothing is changed).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$ROOT" || exit 20
MANIFEST="RELEASE_MANIFEST.sha256"

if [ ! -f "$MANIFEST" ]; then
  echo "FAIL $MANIFEST missing: this is not a verified P6 bundle" >&2
  exit 20
fi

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

check_out="$(sha256sum -c --quiet "$MANIFEST" 2>&1)"
check_rc=$?
if [ "$check_rc" -ne 0 ]; then
  echo "FAIL sha256 mismatch or missing file (first lines):" >&2
  printf '%s\n' "$check_out" | head -n 20 >&2
  exit 20
fi
listed="$(awk '{print $2}' "$MANIFEST" | sort)"
n_listed="$(printf '%s\n' "$listed" | grep -c . || true)"

unlisted="$(comm -23 \
  <(find . -type f \
      ! -path './runs/p6/*' ! -path './.venv-release/*' ! -path './approval/*' \
      ! -name "$MANIFEST" ! -path '*/__pycache__/*' ! -name '*.pyc' \
      | sed 's#^\./##' | sort) \
  <(printf '%s\n' "$listed" | sort))"
if [ -n "$unlisted" ]; then
  echo "FAIL unlisted files present (not in $MANIFEST):" >&2
  printf '%s\n' "$unlisted" | head -n 50 >&2
  exit 20
fi
echo "P6 BUNDLE OK: $n_listed files match $MANIFEST; no unlisted files (runs/p6/, approval/, .venv-release/ excluded)."
exit 0
