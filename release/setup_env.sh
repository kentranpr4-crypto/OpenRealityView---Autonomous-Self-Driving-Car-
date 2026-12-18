#!/usr/bin/env bash
# setup_env.sh: the release virtualenv (.venv-release/, INSIDE the release directory). No sudo, never touches system
# Python packages, never deletes anything.
#
#   setup_env.sh --device cuda --preflight <preflight.json> [--run-dir DIR] [--wheelhouse DIR]
#   setup_env.sh --device cpu  [--run-dir DIR] [--wheelhouse DIR]              (developer CPU mode, +cpu wheel)
#   setup_env.sh --reuse-python PATH --device cuda|cpu [--run-dir DIR]        (DEVELOPER override; see below)
#   options: --with-tests (also installs requirements-test.lock)
#
# Steps: venv -> requirements.lock -> torch==2.14.1+<tag> (tags tried highest first, only those <= the driver's CUDA
# version) -> torch-check (import, pin, cuda build, device capability, arch coverage, tiny CUDA matmul) ->
# environment.json. Idempotent: an existing venv whose fingerprint marker matches is reused (the torch-check still runs).
#
# --reuse-python / ORV_DEV_PYTHON: DEVELOPER override for a machine that already has a working interpreter (for
# example, to test without network). It installs NOTHING and is labelled env_mode DEV_REUSED_ENV in environment.json.
# It is NOT the release environment and must never be used for a remote run.
#
# --wheelhouse DIR: installs with pip --no-index --find-links DIR (prepare DIR on a machine with network and disk;
# see docs/P3_REMOTE_GPU_RUNBOOK.md section 3). Without it, pip uses the network.
#
# Exit codes: 0 ok, 2 usage, 22 environment failed (no torch index worked, torch-check failed, no interpreter).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$ROOT" || exit 22
. "$ROOT/lib.sh"

DEVICE=""; PREFLIGHT=""; RUN_DIR=""; WHEELHOUSE=""; REUSE="${ORV_DEV_PYTHON:-}"; WITH_TESTS=0
while [ $# -gt 0 ]; do
  case "$1" in
    --device) DEVICE="${2:-}"; shift 2 ;;
    --preflight) PREFLIGHT="${2:-}"; shift 2 ;;
    --run-dir) RUN_DIR="${2:-}"; shift 2 ;;
    --wheelhouse) WHEELHOUSE="${2:-}"; shift 2 ;;
    --reuse-python) REUSE="${2:-}"; shift 2 ;;
    --with-tests) WITH_TESTS=1; shift ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "usage: setup_env.sh --device cuda|cpu [--preflight F] [--run-dir D] [--wheelhouse D] [--reuse-python P]" >&2; exit 2 ;;
  esac
done
case "$DEVICE" in cuda|cpu) ;; *) echo "usage: --device cuda|cpu is required" >&2; exit 2 ;; esac

ENVDIR="$ROOT/.venv-release"
LOGDIR="${RUN_DIR:-$ENVDIR}/logs"
[ -n "$RUN_DIR" ] && LOGDIR="$RUN_DIR/logs"
mkdir -p "$LOGDIR" "$ENVDIR" || exit 22
LOG="$LOGDIR/setup_env.log"
LOCK="$ROOT/requirements.lock"; TLOCK="$ROOT/requirements-test.lock"; TREQ="$ROOT/requirements-torch.txt"
[ -f "$LOCK" ] && [ -f "$TREQ" ] || { fail_msg "requirements.lock or requirements-torch.txt missing"; exit 22; }
TORCH_PIN="$(sed -n 's/^torch==\([0-9][^ #]*\).*/\1/p' "$TREQ" | head -n 1)"
[ -n "$TORCH_PIN" ] || { fail_msg "no torch== pin in requirements-torch.txt"; exit 22; }
LOCK_SHA="$(sha256sum "$LOCK" | cut -d' ' -f1)"
CPU_FLAG=""; [ "$DEVICE" = cpu ] && CPU_FLAG="--cpu"

env_record() { # $1 env_mode, $2 python, $3 tag, $4 url
  rel_py "$2" -m openrealityview.release.env_check env-record --out "$RUN_DIR_OR_ENV/environment.json" \
    --torch-check "$LOGDIR/torch_check.json" --env-mode "$1" --device "$DEVICE" --python "$2" \
    --python-version "$("$2" -c 'import platform; print(platform.python_version())' 2>/dev/null)" \
    --index-tag "${3:-}" --index-url "${4:-}" --wheelhouse "$WHEELHOUSE" --lock-sha256 "$LOCK_SHA" \
    >> "$LOG" 2>&1
}
RUN_DIR_OR_ENV="${RUN_DIR:-$ENVDIR}"
[ -n "$RUN_DIR" ] && mkdir -p "$RUN_DIR"

# ---------------------------------------------------------------- DEVELOPER override: reuse, install nothing
if [ -n "$REUSE" ]; then
  if [ ! -x "$REUSE" ]; then fail_msg "--reuse-python: not executable: $REUSE"; exit 22; fi
  if ! "$REUSE" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    fail_msg "--reuse-python: needs Python >= 3.10"; exit 22
  fi
  log "DEV_REUSED_ENV: developer override, using $REUSE (no install, not the release venv)" | tee -a "$LOG"
  rel_py "$REUSE" -m openrealityview.release.env_check torch-check --out "$LOGDIR/torch_check.json" \
    --expected-torch "$TORCH_PIN" $CPU_FLAG 2>&1 | tee -a "$LOG"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then fail_msg "torch-check failed for the reused interpreter (see $LOGDIR/torch_check.json)"; exit 22; fi
  env_record DEV_REUSED_ENV "$REUSE" "" ""
  printf '%s\n' "$REUSE" > "$ENVDIR/RUN_PYTHON"
  echo "$REUSE"
  exit 0
fi

# ---------------------------------------------------------------- release venv
BASE="$(find_base_python)"
if [ -z "$BASE" ]; then fail_msg "no python3 >= 3.10 found (set ORV_BASE_PYTHON). Nothing was installed."; exit 22; fi
VPY="$ENVDIR/bin/python"
if [ ! -x "$VPY" ]; then
  log "creating venv $ENVDIR with $BASE" | tee -a "$LOG"
  if ! "$BASE" -m venv "$ENVDIR" >> "$LOG" 2>&1; then
    fail_msg "python -m venv failed (the venv module may be missing on this host). No sudo is used: install it yourself or use --reuse-python. See $LOG"
    exit 22
  fi
fi
PYVER="$("$VPY" -c 'import platform; print(platform.python_version())' 2>/dev/null)"

# candidate indices, highest first
if [ "$DEVICE" = cpu ]; then
  CANDS="cpu	https://download.pytorch.org/whl/cpu	cpu"
else
  if [ -z "$PREFLIGHT" ] || [ ! -f "$PREFLIGHT" ]; then fail_msg "--device cuda needs --preflight <preflight.json> (run verify_gpu.sh first)"; exit 22; fi
  DRV_CUDA="$("$BASE" -c 'import json,sys; d=json.load(open(sys.argv[1])); print((d.get("cuda") or {}).get("driver_max_cuda") or "")' "$PREFLIGHT")"
  DRV_VER="$("$BASE" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(((d.get("gpu") or {}).get("driver_version")) or "")' "$PREFLIGHT")"
  if [ -z "$DRV_CUDA" ]; then fail_msg "preflight has no driver CUDA version: cannot choose a torch index"; exit 22; fi
  CANDS="$(rel_py "$BASE" -m openrealityview.release.env_check cuda-candidates --driver-cuda "$DRV_CUDA" --driver-version "$DRV_VER")"
  if [ -z "$CANDS" ]; then fail_msg "no torch index tag is <= driver CUDA $DRV_CUDA (driver $DRV_VER): driver too old for the pinned torch"; exit 22; fi
  log "driver CUDA $DRV_CUDA; candidate tags (highest first): $(printf '%s' "$CANDS" | cut -f1 | tr '\n' ' ')" | tee -a "$LOG"
fi

FINGERPRINT="lock=$LOCK_SHA torch=$TORCH_PIN device=$DEVICE python=$PYVER"
MARKER="$ENVDIR/ORV_ENV_OK"
PIPF="--disable-pip-version-check --no-input --progress-bar off"
PIPW=""; [ -n "$WHEELHOUSE" ] && PIPW="--no-index --find-links $WHEELHOUSE"
SELECTED_TAG=""; SELECTED_URL=""

if [ -f "$MARKER" ] && [ "$(sed -n 1p "$MARKER")" = "$FINGERPRINT" ]; then
  SELECTED_TAG="$(sed -n 2p "$MARKER")"; SELECTED_URL="$(sed -n 3p "$MARKER")"
  log "venv fingerprint matches; reusing $ENVDIR (tag $SELECTED_TAG). torch-check still runs." | tee -a "$LOG"
else
  log "installing requirements.lock into $ENVDIR" | tee -a "$LOG"
  # shellcheck disable=SC2086
  if ! "$VPY" -m pip install $PIPF $PIPW -r "$LOCK" >> "$LOG" 2>&1; then
    fail_msg "installing requirements.lock failed (no network? use --wheelhouse DIR). See $LOG"; exit 22
  fi
  if [ "$WITH_TESTS" = 1 ]; then
    # shellcheck disable=SC2086
    "$VPY" -m pip install $PIPF $PIPW -r "$TLOCK" >> "$LOG" 2>&1 || { fail_msg "installing requirements-test.lock failed"; exit 22; }
  fi
  OK=0
  while IFS=$'\t' read -r TAG URL _CUDA; do
    [ -n "$TAG" ] || continue
    log "trying torch==$TORCH_PIN+$TAG from $URL" | tee -a "$LOG"
    if [ -n "$WHEELHOUSE" ]; then
      # shellcheck disable=SC2086
      "$VPY" -m pip install $PIPF $PIPW "torch==$TORCH_PIN+$TAG" >> "$LOG" 2>&1 && OK=1
    else
      "$VPY" -m pip install $PIPF --index-url "$URL" --extra-index-url https://pypi.org/simple \
        "torch==$TORCH_PIN+$TAG" >> "$LOG" 2>&1 && OK=1
    fi
    if [ "$OK" = 1 ]; then SELECTED_TAG="$TAG"; SELECTED_URL="$URL"; log "installed torch==$TORCH_PIN+$TAG" | tee -a "$LOG"; break; fi
    log "tag $TAG: not installable here (UNVERIFIED availability; trying the next lower tag)" | tee -a "$LOG"
  done <<< "$CANDS"
  if [ "$OK" != 1 ]; then
    fail_msg "torch==$TORCH_PIN could not be installed from any candidate index. See $LOG. The index availability is UNVERIFIED until this step runs on the target."
    exit 22
  fi
  printf '%s\n%s\n%s\n' "$FINGERPRINT" "$SELECTED_TAG" "$SELECTED_URL" > "$MARKER"
fi

# ---------------------------------------------------------------- post-install verification (no training)
rel_py "$VPY" -m openrealityview.release.env_check torch-check --out "$LOGDIR/torch_check.json" \
  --expected-torch "$TORCH_PIN" $CPU_FLAG 2>&1 | tee -a "$LOG"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
  fail_msg "torch-check FAILED: the CUDA torch build does not run on this GPU/driver (see $LOGDIR/torch_check.json). Training NOT started."
  exit 22
fi
env_record RELEASE_VENV "$VPY" "$SELECTED_TAG" "$SELECTED_URL"
printf '%s\n' "$VPY" > "$ENVDIR/RUN_PYTHON"
log "ENV OK: $VPY (torch==$TORCH_PIN+${SELECTED_TAG:-?})"
echo "$VPY"
exit 0
