#!/usr/bin/env bash
# train.sh: ONE command for the P3 full GPU training release (OpenRealityView_P3_FullTrain).
#
#   bash train.sh --approve-gpu --mode full              fresh full run (asks for the approval phrase on a TTY)
#   bash train.sh --approve-gpu --mode full --resume     resume the most recent full run (refused if none)
#   bash train.sh --approve-gpu --mode cpu-mini --device cpu   CPU developer mode (CPU_MINI_DEV_ONLY); still gated
#   bash train.sh --approve-gpu --mode full --dry-run    print the plan and the approval state; nothing is created
#   bash train.sh --help                                 this text and the exit-code table
#
# RUN IT INSIDE tmux (recommended) OR DETACHED. An SSH drop sends SIGHUP to the login session: train.sh traps HUP and
# stops the stage the same way as SIGTERM (checkpoint at the next step boundary, exit 128+1 unless the stage finished).
#   tmux new -s p3          then, inside tmux:  bash train.sh --approve-gpu --mode full       (keeps the TTY for the phrase)
#   Detached, after the phrase was typed once in a TTY (approval/gpu_approval.json now exists; see README_REMOTE.md 2):
#     export ORV_GPU_APPROVAL_TOKEN="$(python3 -c 'import json;print(json.load(open("approval/gpu_approval.json"))["token"])')"
#     setsid nohup bash train.sh --approve-gpu --mode full --non-interactive > train_console.log 2>&1 < /dev/null &
#   The token is read from the file into this shell's environment; it is never printed. Without a TTY the launcher is
#   non-interactive anyway and needs both the file and ORV_GPU_APPROVAL_TOKEN (exit 3 otherwise).
#
# Options
#   --approve-gpu            required for EVERY mode: the trainer's gate covers cpu-mini too. Never bypasses the gate.
#   --mode full|cpu-mini     full = GPU training (default). cpu-mini = tiny CPU developer run.
#   --device cuda|cpu        default: cuda for full, cpu for cpu-mini.
#   --resume                 continue the most recent run of this mode (outputs/LATEST_<mode>). Never from zero.
#   --non-interactive        no prompts: needs approval/gpu_approval.json and ORV_GPU_APPROVAL_TOKEN (also automatic
#                            when stdin is not a terminal). Nothing is created for you.
#   --allow-busy-gpu "why"   the ONLY override for a busy GPU (another workload found by the preflight). The reason is
#                            written into preflight.json. Nothing is killed.
#   --wheelhouse DIR         install the release venv from local wheels (no network), see the runbook.
#   --reuse-python PATH      DEVELOPER override: use an existing interpreter, install nothing (DEV_REUSED_ENV).
#   --dry-run                verify the bundle, print the stage plan and the approval prerequisites. Exit 0.
#
# Stages (each logged under outputs/<run_id>/logs/ and summarized in launcher_summary.json)
#   0  verify_bundle.sh      sha256 of every shipped file, no Python (RUNS FIRST)
#   A  verify_gpu.sh         hardware preflight: OS/arch, driver, GPU model, VRAM, compute capability, driver CUDA,
#                            busy-GPU rule, RAM, disk, python                                   [full only]
#   B  setup_env.sh          release venv in .venv-release/, torch==2.14.1+<tag> from the official index, torch-check
#   C  verify_data.sh        data validation (openrealityview.release.data_verify); downloads nothing
#   D  approval              typed phrase -> approval/gpu_approval.json, then the trainer's gate   [all modes]
#   E  smoke                 4 optimizer steps, isolated dir (skipped on --resume if it already passed)
#   F  train                 full training (up to 10 epochs; resumable; cumulative budget)
#   G  evaluate              evaluation of best.pt on p3_val only (only if F passed)
#      monitor               own-process VRAM cap, outputs/<run_id>/logs/gpu_usage.csv         [full only]
#   R  results               outputs/<run_id>_results.tar.gz, secret-scanned before it is kept
#
# Exit codes
#   0      PASS: stages E, F, G passed and the results archive was written and scanned
#   2      usage error, or the run directory already exists
#   3      REFUSED: approval missing, declined or invalid; --approve-gpu missing; --resume with no previous run
#   4      trainer: evaluate not implemented (openrealityview.release.evaluate not importable); no GPU time charged
#   5      trainer: no CUDA device visible to torch
#   6      trainer: CUDA out of memory (OOM record; no automatic retry)
#   7      trainer: non-finite loss or gradient
#   8      trainer: BUDGET_EXHAUSTED (cumulative GPU-hour or wall cap; checkpoint kept; renewal needs a new approval)
#   9      trainer: smoke check FAILED (no training was run)
#   10     trainer: INTERRUPTED at a step boundary (a resumable checkpoint exists)
#   11     trainer: FORCED STOP after a second signal (the last checkpoint on disk is the resume point)
#   20     bundle integrity failed (manifest mismatch, unlisted file, or manifest missing)
#   21     hardware preflight failed (no GPU, busy GPU, driver too old, several GPUs, low disk). Also: the trainer found a
#          GPU whose name differs from the preflight's GPU (torch device 0 != preflighted GPU; nothing was trained)
#   22     environment failed (no python >= 3.10, venv or pip failure, no torch index, torch-check failed)
#   23     data verification failed, or the data module is missing
#   25     the GPU monitor could not start
#   26     results archive or secret scan failed (the archive is removed)
#   27     unclassified failure of a stage
#   128+N  stopped by signal N (TERM, INT or HUP): forwarded to the running stage, which checkpoints first
#   Codes 5-8 and 9-11 come from the trainer (p3_release_run). The launcher uses 20-27 for its own stages.
#
# Secrets: the approval token is read by approval.py inside the child process only and put into that child's
# environment. It is never printed, logged, written to a summary, or passed on a command line. Results archives are
# scanned for the token and for approval file names before they are kept.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$ROOT" || exit 2
# shellcheck source=lib.sh
. "$ROOT/lib.sh"

CONFIG="config/p3_full.yaml"
APPROVAL_FILE="approval/gpu_approval.json"
OUTROOT="outputs"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$ROOT/src"
export PYTHONUNBUFFERED=1

usage() { awk 'NR > 1 && /^set -uo/ { exit } NR > 1 && /^#/ { sub(/^# ?/, ""); print }' "$0"; }

APPROVE=0; MODE="full"; DEVICE=""; RESUME=0; NONINT=0; DRYRUN=0
BUSY_REASON=""; BUSY_GIVEN=0; WHEELHOUSE=""; REUSE="${ORV_DEV_PYTHON:-}"
while [ $# -gt 0 ]; do
  case "$1" in
    --approve-gpu) APPROVE=1; shift ;;
    --mode) MODE="${2:-}"; shift 2 ;;
    --mode=*) MODE="${1#*=}"; shift ;;
    --device) DEVICE="${2:-}"; shift 2 ;;
    --device=*) DEVICE="${1#*=}"; shift ;;
    --resume) RESUME=1; shift ;;
    --non-interactive) NONINT=1; shift ;;
    --dry-run) DRYRUN=1; shift ;;
    --allow-busy-gpu) BUSY_REASON="${2:-}"; BUSY_GIVEN=1; shift 2 ;;
    --wheelhouse) WHEELHOUSE="${2:-}"; shift 2 ;;
    --reuse-python) REUSE="${2:-}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "usage: bash train.sh [--approve-gpu] [--mode full|cpu-mini] [--device cuda|cpu] [--resume] [--non-interactive] [--dry-run] [--allow-busy-gpu REASON] [--wheelhouse DIR] [--reuse-python PATH] | --help" >&2; exit 2 ;;
  esac
done

case "$MODE" in full|cpu-mini) ;; *) echo "usage: --mode must be full or cpu-mini" >&2; exit 2 ;; esac
[ -n "$DEVICE" ] || { if [ "$MODE" = full ]; then DEVICE=cuda; else DEVICE=cpu; fi; }
case "$DEVICE" in cuda|cpu) ;; *) echo "usage: --device must be cuda or cpu" >&2; exit 2 ;; esac
if [ "$MODE" = full ] && [ "$DEVICE" != cuda ]; then echo "usage: --mode full runs on --device cuda" >&2; exit 2; fi
if [ "$MODE" = cpu-mini ] && [ "$DEVICE" != cpu ]; then echo "usage: --mode cpu-mini runs on --device cpu" >&2; exit 2; fi
if [ "$BUSY_GIVEN" = 1 ] && [ -z "$(printf '%s' "$BUSY_REASON" | tr -d '[:space:]')" ]; then
  echo "usage: --allow-busy-gpu needs a non-empty reason" >&2; exit 2
fi
GPU=0; [ "$MODE" = full ] && GPU=1

# ---------------------------------------------------------------- stage 0: bundle integrity (coreutils only, first)
log "STAGE 0 bundle integrity: verify_bundle.sh"
if ! bash "$ROOT/verify_bundle.sh"; then
  fail_msg "STAGE 0 FAILED: the release tree does not match RELEASE_MANIFEST.sha256. Nothing else was run. Re-download the archive and verify OpenRealityView_P3_FullTrain.tar.gz.sha256 first."
  exit 20
fi

approval_state() {
  local f="no" t="no"
  [ -f "$APPROVAL_FILE" ] && f="yes"
  [ -n "${ORV_GPU_APPROVAL_TOKEN:-}" ] && t="yes"
  echo "approval file $APPROVAL_FILE present: $f; ORV_GPU_APPROVAL_TOKEN set: $t (value never shown)"
}

if [ "$DRYRUN" = 1 ]; then
  echo "PLAN (dry run: nothing is created, no GPU is queried, no network):"
  echo "  0 verify_bundle.sh (done above)"
  [ "$GPU" = 1 ] && echo "  A verify_gpu.sh: read-only nvidia-smi preflight; refuses a busy GPU (--allow-busy-gpu overrides, logged)"
  echo "  B setup_env.sh: .venv-release/ + torch==2.14.1+<tag> from the driver's CUDA; torch-check; no training"
  echo "  C verify_data.sh: openrealityview.release.data_verify; downloads nothing"
  echo "  D approval: typed phrase (interactive) or file + ORV_GPU_APPROVAL_TOKEN (non-interactive); then the trainer's gate (all modes)"
  [ "$GPU" = 1 ] && echo "  monitor: own-process VRAM cap, logged to logs/gpu_usage.csv"
  echo "  E smoke | F train (--resume continues) | G evaluate (only if F passed)"
  echo "  R results: outputs/<run_id>_results.tar.gz, secret-scanned"
  echo "mode=$MODE device=$DEVICE resume=$RESUME non-interactive=$NONINT"
  echo "approval prerequisites now: $(approval_state)"
  exit 0
fi
if [ "$APPROVE" = 0 ]; then
  fail_msg "REFUSED (exit 3): --approve-gpu is required (the trainer's gate covers every mode, cpu-mini included). Nothing was started. Example: bash train.sh --approve-gpu --mode full"
  exit 3
fi

# ---------------------------------------------------------------- run directory (fresh or resumed)
POINTER="$OUTROOT/LATEST_$MODE"
mkdir -p "$OUTROOT" || exit 2
if [ "$RESUME" = 1 ]; then
  if [ ! -s "$POINTER" ]; then
    fail_msg "REFUSED (exit 3): --resume: no previous $MODE run is recorded ($POINTER). Refusing to start from zero. Run without --resume for a fresh run."
    exit 3
  fi
  RUN_ID="$(head -n 1 "$POINTER")"          # full: p3full_<UTC>; cpu-mini: <UTC>
  if [ "$MODE" = full ]; then RUN_DIR="$OUTROOT/$RUN_ID"; else RUN_DIR="$OUTROOT/cpu-mini_$RUN_ID"; fi
  if [ ! -d "$RUN_DIR" ]; then
    fail_msg "REFUSED (exit 3): --resume: the run recorded in $POINTER is missing: $RUN_DIR"
    exit 3
  fi
else
  TS="$(utc_stamp)"
  if [ "$MODE" = full ]; then RUN_ID="p3full_$TS"; RUN_DIR="$OUTROOT/$RUN_ID"; else RUN_ID="$TS"; RUN_DIR="$OUTROOT/cpu-mini_$TS"; fi
  if [ -e "$RUN_DIR" ]; then fail_msg "run directory already exists: $RUN_DIR (a run dir is never reused)"; exit 2; fi
  mkdir -p "$RUN_DIR/logs" || exit 2
  printf '%s\n' "$RUN_ID" > "$POINTER"
fi
RUN_DIR_NAME="$(basename "$RUN_DIR")"
STAGES="$RUN_DIR/logs/launcher_stages.tsv"
touch "$STAGES"

# Everything from here on is logged to logs/launcher.log as well as the terminal.
exec > >(tee -a "$RUN_DIR/logs/launcher.log") 2>&1

FINAL_RC=0
INTERRUPTED=""
FINISHED=0
CHILD=""
MON_PID=""

if [ "$RESUME" = 1 ]; then
  log "RESUMING run $RUN_ID ($RUN_DIR): the most recent $MODE run recorded in $POINTER"
else
  log "NEW run $RUN_ID ($RUN_DIR), mode=$MODE device=$DEVICE"
fi
log "release root: $ROOT (bundle verified)"

record_stage() { printf '%s\t%s\t%s\n' "$1" "$2" "$3" >> "$STAGES"; printf '%s\n' "$3" > "$RUN_DIR/logs/stage_$1.rc"; }

stop_monitor() {
  if [ -n "$MON_PID" ]; then kill -TERM "$MON_PID" 2>/dev/null; wait "$MON_PID" 2>/dev/null; MON_PID=""; fi
}

# ---------------------------------------------------------------- stage R + summary (runs on every exit after mkdir)
finish_run() {
  [ "$FINISHED" = 1 ] && return 0
  FINISHED=1
  stop_monitor
  trap - INT TERM HUP
  local archive="$OUTROOT/${RUN_DIR_NAME}_results.tar.gz" partial
  partial="$archive.partial"
  if [ -z "${PY_RUN:-}" ]; then
    log "STAGE R skipped: the run stopped before the environment stage; no results archive is produced"
    record_stage R_results SKIPPED 0
  else
  log "STAGE R results: $archive"
  rm -f "$partial"
  if tar -C "$OUTROOT" -czf "$partial" \
       --exclude='*gpu_approval*' --exclude='*.token' --exclude='*/data' --exclude='*/data/*' \
       --exclude='*/scenes' --exclude='*/scenes/*' "$RUN_DIR_NAME"; then
    local scan_ok=1
    "$PY_RUN_OR_BASE" -m openrealityview.release.approval scan --root "$RUN_DIR" --approval-file "$APPROVAL_FILE" \
      > "$RUN_DIR/logs/secret_scan_tree.txt" 2>&1 || scan_ok=0
    "$PY_RUN_OR_BASE" -m openrealityview.release.approval scan --archive "$partial" --approval-file "$APPROVAL_FILE" \
      > "$RUN_DIR/logs/secret_scan_archive.txt" 2>&1 || scan_ok=0
    if [ "$scan_ok" = 1 ]; then
      mv -f "$partial" "$archive"
      log "results archive: $archive ($(du -h "$archive" | cut -f1); sha256 $(sha256sum "$archive" | cut -d' ' -f1))"
      record_stage R_results PASS 0
    else
      rm -f "$partial" "$archive"
      fail_msg "SECRET SCAN FAILED: the results archive was removed (logs/secret_scan_*.txt lists names only)"
      record_stage R_results FAIL 26
      [ "$FINAL_RC" = 0 ] && FINAL_RC=26
    fi
  else
    rm -f "$partial"
    fail_msg "results archive could not be written"
    record_stage R_results FAIL 26
    [ "$FINAL_RC" = 0 ] && FINAL_RC=26
  fi
  fi

  if [ -n "$INTERRUPTED" ] && [ "$FINAL_RC" = 0 ]; then
    FINAL_RC=$((128 + $(kill -l "$INTERRUPTED" 2>/dev/null || echo 15)))
  fi
  local status
  if [ "$FINAL_RC" = 0 ]; then status=PASS; elif [ -n "$INTERRUPTED" ]; then status=INTERRUPTED; else status=FAIL; fi
  {
    printf '{\n  "schema": "orv.p3.launcher_summary.v1",\n  "status": "%s",\n  "exit_code": %s,\n' "$status" "$FINAL_RC"
    printf '  "mode": "%s",\n  "device": "%s",\n  "run_id": "%s",\n  "run_dir": "%s",\n' "$MODE" "$DEVICE" "$RUN_ID" "$RUN_DIR"
    printf '  "resumed": %s,\n' "$([ "$RESUME" = 1 ] && echo true || echo false)"
    if [ -f "$archive" ]; then printf '  "results_archive": "%s",\n' "$archive"; else printf '  "results_archive": null,\n'; fi
    printf '  "stages": [\n'
    awk -F'\t' 'BEGIN { first = 1 } { if (!first) printf ",\n"; first = 0; printf "    {\"stage\": \"%s\", \"status\": \"%s\", \"rc\": %s}", $1, $2, $3 } END { printf "\n" }' "$STAGES"
    printf '  ],\n  "utc": "%s"\n}\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  } > "$RUN_DIR/launcher_summary.json"
  echo
  echo "================ P3 FULL TRAIN SUMMARY ================"
  echo "status:            $status (exit $FINAL_RC)"
  echo "run id:            $RUN_ID   mode=$MODE device=$DEVICE resumed=$([ "$RESUME" = 1 ] && echo yes || echo no)"
  echo "run directory:     $RUN_DIR"
  echo "results archive:   $([ -f "$archive" ] && echo "$archive" || echo NONE)"
  echo "summary:           $RUN_DIR/launcher_summary.json"
  echo "stage table:       $STAGES"
  echo "exit codes:        bash train.sh --help"
  echo "======================================================="
  return 0
}

die_run() { # exit code, message: summary and archive are still written
  FINAL_RC="$1"; shift
  fail_msg "$*"
  finish_run
  exit "$FINAL_RC"
}

on_signal() { # name [forwarded signal]: HUP is forwarded as TERM (same graceful path: the stage checkpoints and exits)
  INTERRUPTED="$1"
  local fwd="${2:-$1}"
  log "signal $1 received: forwarding SIG$fwd to the running stage, which should checkpoint and exit"
  [ -n "$CHILD" ] && kill -"$fwd" "$CHILD" 2>/dev/null
  return 0
}
trap 'on_signal TERM' TERM
trap 'on_signal INT' INT
trap 'on_signal HUP TERM' HUP
trap 'finish_run' EXIT

# Until stage B has produced the run interpreter, summaries use the base interpreter (stdlib only).
PY_RUN=""
PY_RUN_OR_BASE="$(find_base_python)"
[ -n "$PY_RUN_OR_BASE" ] || PY_RUN_OR_BASE=python3

# ---------------------------------------------------------------- GPU-only early refusal (cheap; full check is stage D)
if [ "$GPU" = 1 ]; then
  if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then export CUDA_VISIBLE_DEVICES=0; fi
  # D5: CUDA numbers GPUs in the same order as nvidia-smi (PCI bus id). The preflight index is then the CUDA index.
  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  export CUBLAS_WORKSPACE_CONFIG=":4096:8"
fi
if [ "$NONINT" = 1 ] || [ ! -t 0 ]; then
  if [ ! -f "$APPROVAL_FILE" ] || [ -z "${ORV_GPU_APPROVAL_TOKEN:-}" ]; then
    record_stage D_approval FAIL 3
    echo "  approval file $APPROVAL_FILE present: $([ -f "$APPROVAL_FILE" ] && echo yes || echo no); ORV_GPU_APPROVAL_TOKEN set: $([ -n "${ORV_GPU_APPROVAL_TOKEN:-}" ] && echo yes || echo no) (value never shown)" >&2
    echo "  Create $APPROVAL_FILE from approval/APPROVAL_TEMPLATE.json (README_REMOTE.md section 5) and export ORV_GPU_APPROVAL_TOKEN." >&2
    die_run 3 "REFUSED (exit 3, non-interactive): approval prerequisites missing. Nothing was started."
  fi
fi

# ---------------------------------------------------------------- stage A: hardware preflight
PREFLIGHT="$RUN_DIR/preflight.json"
if [ "$GPU" = 1 ]; then
  log "STAGE A hardware preflight: verify_gpu.sh"
  VG_ARGS=(--out "$PREFLIGHT" --logs "$RUN_DIR/logs")
  [ "$BUSY_GIVEN" = 1 ] && VG_ARGS+=(--busy-override-reason "$BUSY_REASON")
  bash "$ROOT/verify_gpu.sh" "${VG_ARGS[@]}"; rc=$?
  if [ "$rc" = 0 ] && ! record_gpu_identity "$PREFLIGHT" "$CUDA_VISIBLE_DEVICES"; then
    record_stage A_preflight FAIL 21
    die_run 21 "STAGE A FAILED: the selected GPU (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES) is not in nvidia-smi's list. Nothing was started."
  fi
  if [ "$rc" = 0 ]; then
    record_stage A_preflight PASS 0
  else
    record_stage A_preflight FAIL "$rc"
    die_run 21 "STAGE A FAILED (hardware preflight). Nothing was installed or started. See $PREFLIGHT"
  fi
else
  record_stage A_preflight SKIPPED 0
  log "STAGE A skipped: cpu-mini developer mode (no GPU)"
fi

# ---------------------------------------------------------------- stage B: release venv and torch
log "STAGE B environment: setup_env.sh"
SETUP_ARGS=(--device "$DEVICE" --run-dir "$RUN_DIR")
[ "$GPU" = 1 ] && SETUP_ARGS+=(--preflight "$PREFLIGHT")
[ -n "$WHEELHOUSE" ] && SETUP_ARGS+=(--wheelhouse "$WHEELHOUSE")
[ -n "$REUSE" ] && SETUP_ARGS+=(--reuse-python "$REUSE")
bash "$ROOT/setup_env.sh" "${SETUP_ARGS[@]}"; rc=$?
if [ "$rc" != 0 ]; then
  record_stage B_setup_env FAIL "$rc"
  die_run 22 "STAGE B FAILED (environment). Training NOT started. See $RUN_DIR/logs/setup_env.log"
fi
record_stage B_setup_env PASS 0
PY_RUN="$(head -n 1 "$ROOT/.venv-release/RUN_PYTHON" 2>/dev/null)"
if [ -z "$PY_RUN" ] || [ ! -x "$PY_RUN" ]; then die_run 22 "STAGE B: no run interpreter recorded"; fi
PY_RUN_OR_BASE="$PY_RUN"
log "run interpreter: $PY_RUN; environment record: $RUN_DIR/environment.json"

# ---------------------------------------------------------------- stage C: data validation
log "STAGE C data validation: verify_data.sh"
bash "$ROOT/verify_data.sh" --python "$PY_RUN" --out "$RUN_DIR/data_verify.json"; rc=$?
if [ "$rc" != 0 ]; then
  record_stage C_verify_data FAIL "$rc"
  die_run 23 "STAGE C FAILED (data). Training NOT started. See $RUN_DIR/data_verify.json"
fi
record_stage C_verify_data PASS 0

# ---------------------------------------------------------------- stage D: approval (all modes; the trainer's gate decides)
if true; then
  GPU_NAME="none (cpu-mini developer run)"; GPU_MIB=""
  if [ "$GPU" = 1 ]; then
    GPU_NAME="$("$PY_RUN" -c 'import json,sys; d=json.load(open(sys.argv[1])); g=d.get("gpu") or {}; print(g.get("name") or "unknown")' "$PREFLIGHT" 2>/dev/null)"
    GPU_MIB="$("$PY_RUN" -c 'import json,sys; d=json.load(open(sys.argv[1])); g=d.get("gpu") or {}; v=g.get("vram_total_mib"); print(v if v else "")' "$PREFLIGHT" 2>/dev/null)"
  fi
  log "STAGE D approval (config $CONFIG)"
  if [ "$NONINT" = 1 ] || [ ! -t 0 ]; then
    if ! "$PY_RUN" -m openrealityview.release.approval non-interactive-check --config "$CONFIG" --approval-file "$APPROVAL_FILE"; then
      record_stage D_approval FAIL 3
      die_run 3 "STAGE D REFUSED (exit 3, non-interactive). Nothing was launched."
    fi
  else
    if ! "$PY_RUN" -m openrealityview.release.approval interactive --config "$CONFIG" --approval-file "$APPROVAL_FILE" \
          --run-id "$RUN_ID" --mode "$MODE" --gpu-name "$GPU_NAME" ${GPU_MIB:+--gpu-total-mib "$GPU_MIB"}; then
      record_stage D_approval FAIL 3
      die_run 3 "STAGE D REFUSED (exit 3). Nothing was launched."
    fi
  fi
  record_stage D_approval PASS 0
  log "effective GPU-hour cap: $("$PY_RUN" -m openrealityview.release.approval cap --config "$CONFIG" 2>/dev/null) h (min of approval and config)"
fi

# ---------------------------------------------------------------- stages E-G: trainer orchestrator
run_stage() { # name, cmd... : the command itself is the background job, so $! is the trainer's PID
  local name="$1"; shift
  local logf="$RUN_DIR/logs/$name.log"
  "$@" > >(tee -a "$logf") 2>&1 &
  CHILD=$!
  local rc=0
  while :; do
    wait "$CHILD"; rc=$?
    kill -0 "$CHILD" 2>/dev/null || break
  done
  CHILD=""
  return "$rc"
}

GPU_PF=(); [ "$GPU" = 1 ] && GPU_PF=(--preflight "$PREFLIGHT")   # trainer checks the torch device name (exit 21)
orch_cmd() { # sets ORCH_CMD for p3_release_run <stage> <args>; every stage goes through the approval exec wrapper
  ORCH_CMD=("$PY_RUN" -m openrealityview.release.approval exec --config "$CONFIG" --approval-file "$APPROVAL_FILE" --
    "$PY_RUN" -m openrealityview.training.p3_release_run "$@" --approve-gpu ${GPU_PF[@]+"${GPU_PF[@]}"})
}
COMMON=(--config "$CONFIG" --run-id "$RUN_ID" --device "$DEVICE" --mode "$MODE")

if [ "$GPU" = 1 ]; then
  CAP="$("$PY_RUN" -c 'import json,sys; from openrealityview.release.env_check import default_own_cap_mib as f; d=json.load(open(sys.argv[1])); print(f((d.get("gpu") or {}).get("vram_total_mib")) or "")' "$PREFLIGHT" 2>/dev/null)"
  log "STAGE M GPU monitor: own-process VRAM cap ${CAP:-unknown} MiB (92 % of total VRAM); logs/gpu_usage.csv"
  "$PY_RUN" -m openrealityview.release.gpu_monitor --root-pid $$ --csv "$RUN_DIR/logs/gpu_usage.csv" \
    --events "$RUN_DIR/logs/gpu_monitor_events.log" --interval "${ORV_MONITOR_INTERVAL:-5}" \
    ${CAP:+--own-cap-mib "$CAP"} > "$RUN_DIR/logs/gpu_monitor.stdout" 2>&1 &
  MON_PID=$!
  sleep 1
  if ! kill -0 "$MON_PID" 2>/dev/null; then
    MON_PID=""
    record_stage M_monitor FAIL 25
    die_run 25 "the GPU monitor could not start: see $RUN_DIR/logs/gpu_monitor.stdout"
  fi
  record_stage M_monitor PASS 0
fi

# E: smoke
if [ "$RESUME" = 1 ] && [ "$(cat "$RUN_DIR/logs/stage_E_smoke.rc" 2>/dev/null)" = 0 ]; then
  record_stage E_smoke SKIPPED 0; log "STAGE E smoke: already passed in this run, skipped"
elif [ -n "$INTERRUPTED" ]; then
  record_stage E_smoke SKIPPED 0
else
  log "STAGE E smoke (4 optimizer steps, isolated dir)"
  orch_cmd smoke "${COMMON[@]}"
  run_stage E_smoke "${ORCH_CMD[@]}"; rc=$?
  if [ "$rc" = 0 ]; then record_stage E_smoke PASS 0; else record_stage E_smoke FAIL "$rc"; FINAL_RC=$rc; fi
fi

# F: train
if [ "$FINAL_RC" = 0 ] && [ -z "$INTERRUPTED" ]; then
  log "STAGE F train (resume=$RESUME)"
  TRAIN_EXTRA=(); [ "$RESUME" = 1 ] && TRAIN_EXTRA=(--resume)
  orch_cmd train "${COMMON[@]}" "${TRAIN_EXTRA[@]}"
  run_stage F_train "${ORCH_CMD[@]}"; rc=$?
  if [ "$rc" = 0 ]; then record_stage F_train PASS 0; else record_stage F_train FAIL "$rc"; FINAL_RC=$rc; fi
  # Partial report after a trainer stop (OOM, non-finite, budget, interrupted, forced): no model inference, no GPU time,
  # no approval needed. The launcher's exit code is unchanged (Lead P3-G2 integration, Eval Peer request 1).
  case "$rc" in 6|7|8|10|11)
    REPORT_LABEL=$([ "$MODE" = full ] && echo GPU_FULL || echo CPU_MINI_DEV_ONLY)
    log "partial report (--report-only) after trainer exit $rc"
    "$PY_RUN" -m openrealityview.release.evaluate --run-dir "$RUN_DIR" --config "$CONFIG" --root "$ROOT" \
      --device "$DEVICE" --label "$REPORT_LABEL" --run-id "$RUN_ID" --report-only \
      > "$RUN_DIR/logs/report_only.stdout" 2>&1 || log "partial report failed (see logs/report_only.stdout)" ;;
  esac
else
  record_stage F_train SKIPPED 0
fi

# G: evaluate (only after a passed train)
if [ "$FINAL_RC" = 0 ] && [ -z "$INTERRUPTED" ]; then
  log "STAGE G evaluate (best.pt, p3_val only)"
  orch_cmd evaluate "${COMMON[@]}"
  run_stage G_evaluate "${ORCH_CMD[@]}"; rc=$?
  if [ "$rc" = 0 ]; then record_stage G_evaluate PASS 0; else record_stage G_evaluate FAIL "$rc"; FINAL_RC=$rc; fi
else
  record_stage G_evaluate SKIPPED 0
fi

finish_run
exit "$FINAL_RC"
