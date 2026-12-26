#!/usr/bin/env bash
# verify_data.sh: data validation through the DATA module (openrealityview.release.data_verify, owned by the data
# step). It NEVER downloads anything and NEVER substitutes another dataset. Runs before any training; failure stops.
#
#   verify_data.sh --python <interpreter> --out <data_verify.json>
# Exit 0: verified. Exit 23: data failed or the module is missing. Exit 2: usage.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$ROOT" || exit 23
. "$ROOT/lib.sh"

PY=""; OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --python) PY="${2:?}"; shift 2 ;;
    --out) OUT="${2:?}"; shift 2 ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "usage: verify_data.sh --python PY --out FILE" >&2; exit 2 ;;
  esac
done
[ -n "$PY" ] && [ -n "$OUT" ] || { echo "usage: verify_data.sh --python PY --out FILE" >&2; exit 2; }
mkdir -p "$(dirname "$OUT")" || exit 23

if ! rel_py "$PY" -c 'import importlib.util, sys; sys.exit(0 if importlib.util.find_spec("openrealityview.release.data_verify") else 1)' 2>/dev/null; then
  fail_msg "data validation module openrealityview.release.data_verify is missing from this release. Nothing was run."
  exit 23
fi
rel_py "$PY" -m openrealityview.release.data_verify --root "$ROOT" --config config/p3_full.yaml --out "$OUT"
RC=$?
if [ "$RC" -ne 0 ]; then
  fail_msg "data verification FAILED (rc=$RC). Training is not started. See $OUT"
  exit 23
fi
log "DATA OK: $OUT"
exit 0
