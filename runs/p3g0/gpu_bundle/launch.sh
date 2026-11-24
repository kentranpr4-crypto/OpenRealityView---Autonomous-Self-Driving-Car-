#!/usr/bin/env bash
# launch.sh: THE single command for the P3 GPU pilot. The P3-G0 peer does NOT run it. It is for the user, after
# approval, on the target host (local RTX 3050 or a remote GPU host).
#
#   launch.sh --dry-run                       print the plan; run the no-GPU preflight; ask the gate; launch NOTHING
#   launch.sh                                 real launch: gate, token, full preflight, trainer, GPU monitor, logs
#   launch.sh --resume <old>/checkpoints/last.pt   resume into a NEW run dir (see OOM_RECOVERY.md)
#
# Exit codes of launch.sh: 0 ok (or dry run passed) | 2 preflight failed | 3 refused (gate or token rule) |
# any other code is the trainer's own exit code (5 no CUDA, 6 OOM, 7 non-finite, 8 budget stop; see OOM_RECOVERY.md).
#
# Never: no CUDA call from this script, no token printed, no config or hyper-parameter change, no retry with changed
# settings, no push. The trainer runs with the exact CLI below.
# NOTE (follow-up F2/F15): the trainer itself now verifies every data byte against DATA_LOCK.sha256 at run start
# (measured here: sha256sum -c of the lock, about 8.7 s for 320 MB). Resume requires the checkpoint sidecar
# (<checkpoint>.sha256.json; checked by the trainer, not here). Pilot checkpoints are written at epoch ends only.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$HERE/common.sh"
REPO="$(cd "$HERE/../../.." && pwd)"
cd "$REPO"

DRY=0
RESUME=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --resume) RESUME="${2:?--resume needs a checkpoint path}"; shift 2 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "usage: launch.sh [--dry-run] [--resume <checkpoint>]" >&2; exit 2 ;;
  esac
done

GPU_PY="${ORV_GPU_PY:-$DEFAULT_GPU_PY}"
PY_GATE="$GPU_PY"
[ -x "$PY_GATE" ] || PY_GATE="$REPO/.venv/bin/python"   # the gate needs only PyYAML; the repo .venv is read-only here
APPROVAL="${ORV_GPU_APPROVAL_FILE:-$REPO/$APPROVAL_REL}"
UTC="$(date -u +%Y%m%dT%H%M%SZ)"
RUN_DIR="$REPO/runs/p3_pilot_$UTC"

echo "== launch.sh $( [ "$DRY" = 1 ] && echo 'DRY RUN (nothing is launched)' || echo 'REAL LAUNCH' ) =="
echo "config:      $PIN_CONFIG_REL  (sha256 $PIN_CONFIG_SHA256)"
echo "approval:    $APPROVAL  (ORV_GPU_APPROVAL_FILE overrides)"
echo "gpu python:  $GPU_PY"
echo "run dir:     runs/p3_pilot_$UTC/   (new; outputs go only here)"
[ -n "$RESUME" ] && echo "resume from: $RESUME"
echo
echo "planned trainer command (exact):"
echo "  env CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=src \\"
echo "    $GPU_PY -m openrealityview.training.train_bev --config configs/p3_pilot.yaml \\"
echo "    --i-have-gpu-approval --device cuda --out runs/p3_pilot_$UTC${RESUME:+ --resume $RESUME}"
echo "monitor:     $HERE/monitor_gpu.py  --mem-cap-mib $MONITOR_MEM_CAP_MIB --interval 5"
echo

# ---------------------------------------------------------------- 0. dry run: no-GPU preflight first (reported, then gate)
PRE_DRY_RC=0
if [ "$DRY" = 1 ]; then
  ORV_GPU_PY="$GPU_PY" bash "$HERE/preflight.sh" --no-gpu || PRE_DRY_RC=$?
  echo
fi

# ---------------------------------------------------------------- 1. the gate (same rule as the trainer)
if [ ! -f "$APPROVAL" ]; then
  echo "GATE: approval file not found: $APPROVAL"
fi
GATE_RC=0
GATE_OUT="$(env PYTHONPATH="$REPO/src" "$PY_GATE" - "$APPROVAL" <<'PYEOF' 2>&1
import os, sys
from openrealityview.training.gate import check_gpu_approval
d = check_gpu_approval(scope="train_bev", config_path="configs/p3_pilot.yaml", flag_present=True,
                       approval_file=sys.argv[1])
print(d.as_text())
sys.exit(0 if d.approved else 3)
PYEOF
)" || GATE_RC=$?
echo "$GATE_OUT"
if [ "$GATE_RC" -ne 0 ]; then
  echo "REFUSED by the gate (exit 3). Nothing was launched."
  exit 3
fi

# ---------------------------------------------------------------- 2. bundle-side token rule (the gate alone accepts a
#                                                                  placeholder that is copied into the env var)
TOKEN_RC=0
"$PY_GATE" - <<'PYEOF' || TOKEN_RC=$?
import os, sys
t = os.environ.get("ORV_GPU_APPROVAL_TOKEN", "")
bad = ("<" in t) or ("USER_FILL" in t.upper()) or len(t) < 16
sys.exit(3 if bad else 0)
PYEOF
if [ "$TOKEN_RC" -ne 0 ]; then
  echo "REFUSED: ORV_GPU_APPROVAL_TOKEN is a placeholder, too short, or contains '<' (value not shown). Nothing was launched."
  exit 3
fi

# ---------------------------------------------------------------- 3. full preflight (dry run: no-GPU subset only)
PRE_RC=0
if [ "$DRY" = 1 ]; then
  PRE_RC=$PRE_DRY_RC                      # already run above (no-GPU subset)
else
  ORV_GPU_PY="$GPU_PY" bash "$HERE/preflight.sh" || PRE_RC=$?
fi
if [ "$PRE_RC" -ne 0 ]; then
  echo "PREFLIGHT FAILED (exit 2 for launch.sh). Nothing was launched."
  exit 2
fi

if [ "$DRY" = 1 ]; then
  echo
  echo "DRY RUN RESULT: gate APPROVED and no-GPU preflight PASSED. A real launch would start the trainer above."
  exit 0
fi

# ---------------------------------------------------------------- 4. real launch
if [ -e "$RUN_DIR" ]; then
  echo "refused: $RUN_DIR already exists (a run dir is never reused)"
  exit 2
fi
mkdir -p "$RUN_DIR"
{
  echo "utc: $UTC"
  echo "config_sha256: $PIN_CONFIG_SHA256"
  echo "approval_file_sha256: $(sha256sum "$APPROVAL" | cut -d' ' -f1)"
  echo "code_tree_sha256: $PIN_CODE_TREE_SHA256"
  echo "bundle_manifest: $BUNDLE_REL/BUNDLE_MANIFEST.sha256"
  echo "gpu_python: $GPU_PY"
  echo "resume_from: ${RESUME:-none}"
  echo "host: $(hostname)"
} > "$RUN_DIR/LAUNCH_RECORD.txt"

TRAIN_ARGS=(-m openrealityview.training.train_bev --config configs/p3_pilot.yaml --i-have-gpu-approval
            --device cuda --out "$RUN_DIR")
[ -n "$RESUME" ] && TRAIN_ARGS+=(--resume "$RESUME")
# CUDA_VISIBLE_DEVICES must NOT be empty (the trainer refuses with exit 5). The token is read from the environment by
# the trainer; it is not written anywhere by this script.
( exec env CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH="$REPO/src" PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$GPU_PY" "${TRAIN_ARGS[@]}" ) \
  > >(tee -a "$RUN_DIR/trainer_stdout.log") 2>&1 &
TPID=$!
echo "trainer pid $TPID started; logs: runs/p3_pilot_$UTC/trainer_stdout.log"

MON_PY="${ORV_MONITOR_PY:-python3}"
"$MON_PY" "$HERE/monitor_gpu.py" --pid "$TPID" --csv "$RUN_DIR/gpu_monitor.csv" \
  --events "$RUN_DIR/gpu_monitor_events.log" --interval 5 --mem-cap-mib "$MONITOR_MEM_CAP_MIB" \
  > "$RUN_DIR/monitor_stdout.log" 2>&1 &
MPID=$!

TRC=0
wait "$TPID" || TRC=$?
kill "$MPID" 2>/dev/null || true
wait "$MPID" 2>/dev/null || true
echo "$TRC" > "$RUN_DIR/LAUNCH_EXIT_CODE.txt"
echo "trainer exit code: $TRC (run dir runs/p3_pilot_$UTC/)"
exit "$TRC"
