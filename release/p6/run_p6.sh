#!/usr/bin/env bash
# run_p6.sh: ONE entry point for the P6 closed-loop bundle (world-model slice). Read docs/P6_REMOTE_GPU_RUNBOOK.md first.
#
#   bash run_p6.sh --dry-run                         verify the bundle, print the stage plan, caps, budget sum and the
#                                                    approval state. Exit 0. NO GPU, NO nvidia-smi, nothing created.
#   bash run_p6.sh --approve                         typed phrase -> approval/gpu_approval_<scope>.json (one per scope)
#   bash run_p6.sh --run --run-id ID [--data-dir DIR]  run the plan (refused unless every scope is approved)
#   bash run_p6.sh --run --run-id ID --resume       same run id: finished stages are skipped; the pool is shared
#
# RUN IT INSIDE tmux (an SSH drop must not stop a running stage): tmux new -s p6, then the command above.
# Outputs: runs/p6/<ID>/ (logs/, stages_done.json, preflight.json, egl_selftest.json, eval outputs).
# Budget pool: runs/p6/budget/pool_<approval12>.json (cumulative per approval; a fresh run does NOT get a fresh pool).
#
# Exit codes: 0 complete; 2 usage; 3 refused (approval missing or refused, phrase mismatch, existing approval files);
#   8 budget refused, or the measured render rate (render_bench.json) does not fit a rated stage's cap (fail closed);
#   20 bundle integrity failed; 21 hardware preflight failed; 22 environment failed; 23 software renderer, simulator
#   without the hardware option, or a software-forced simulator (EGL self-test, render bench, eval);
#   24 a probe or the render bench itself failed; 124 a stage hit its timeout (resume with --resume).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$ROOT" || exit 22
. "$ROOT/lib.sh"

MODE=""; RUN_ID=""; DATA_DIR=""; RESUME=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) MODE=dry-run; shift ;;
    --approve) MODE=approve; shift ;;
    --run) MODE=run; shift ;;
    --run-id) RUN_ID="${2:?--run-id needs a value}"; shift 2 ;;
    --data-dir) DATA_DIR="${2:?--data-dir needs a path}"; shift 2 ;;
    --resume) RESUME=1; shift ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "usage: run_p6.sh --dry-run | --approve | --run --run-id ID [--data-dir DIR] [--resume]" >&2; exit 2 ;;
  esac
done
[ -n "$MODE" ] || { echo "usage: run_p6.sh --dry-run | --approve | --run --run-id ID" >&2; exit 2; }

# Stage 0 always runs first: integrity, no Python, no GPU.
bash "$ROOT/verify_p6_bundle.sh" || exit 20

BASE_PY="$(find_base_python)"
[ -n "$BASE_PY" ] || { fail_msg "no python3 >= 3.10 found (set ORV_BASE_PYTHON). Nothing was started."; exit 22; }
if ! "$BASE_PY" -c 'import yaml' 2>/dev/null; then
  fail_msg "PyYAML is missing from $BASE_PY. Install it in the base interpreter (outside this bundle), or set ORV_BASE_PYTHON to one that has it. Nothing was started."
  exit 22
fi

case "$MODE" in
  dry-run)
    rel_py "$BASE_PY" -m openrealityview.closed_loop.stages plan --plan "$ROOT/run_plan.yaml" --root "$ROOT" \
      --approval-dir "$ROOT/approval"
    exit $?
    ;;
  approve)
    rel_py "$BASE_PY" "$ROOT/approve_p6.py" --plan "$ROOT/run_plan.yaml"
    exit $?
    ;;
  run)
    [ -n "$RUN_ID" ] || { echo "usage: run_p6.sh --run --run-id ID" >&2; exit 2; }
    case "$RUN_ID" in *[!A-Za-z0-9_.-]*|"") echo "error: --run-id may contain only A-Za-z0-9_.- " >&2; exit 2 ;; esac
    RUN_DIR="$ROOT/runs/p6/$RUN_ID"
    if [ -d "$RUN_DIR" ] && [ "$RESUME" -ne 1 ]; then
      echo "error: $RUN_DIR exists: pass --resume to continue it, or choose a new --run-id" >&2
      exit 2
    fi
    ARGS=(--plan "$ROOT/run_plan.yaml" --root "$ROOT" --approval-dir "$ROOT/approval" --run-dir "$RUN_DIR")
    [ -n "$DATA_DIR" ] && ARGS+=(--data-dir "$DATA_DIR")
    # Tokens are read from the approval files INSIDE the runner and passed only to each stage's child environment.
    rel_py "$BASE_PY" -m openrealityview.closed_loop.stages run "${ARGS[@]}"
    exit $?
    ;;
esac
