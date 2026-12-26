#!/usr/bin/env bash
# Phase A: finish the closed-loop evaluation of p6run1 on this laptop (BC side, LAW, references, VN stress).
#
#   bash scripts/p6_phase_a_eval.sh          # start, or continue after a shutdown (finished episodes are skipped)
#   bash scripts/p6_phase_a_eval.sh status   # episodes done per group
#
# Two streams run in parallel on the RTX 3050 (policies) and the Intel iGPU (rendering), detached from the terminal,
# at the lowest CPU and I/O priority with THREADS (default 2) BLAS/OpenMP threads each: with the default thread counts
# a reference run alone took 5+ cores and the desktop froze (measured 2026-12-21, load average 24 on 16 cores).
# Each episode is written as soon as it ends and every call uses --resume, so a shutdown loses at most the episode in
# progress. Needs approval/local/gpu_approval_p6_eval.json (scripts/p6_local_eval_approve.py). Output: RUN/eval_local.
set -euo pipefail
cd "$(dirname "$0")/.."

RUN=${RUN:-runs/p6/p6run1_final/OpenRealityView_P6_Closed/runs/p6/p6run1}
EPISODES=${EPISODES:-100}
EVAL_DIR=$RUN/eval_local
THREADS=${THREADS:-2}
LOGDIR=$RUN/logs

if [ "${1:-}" = "status" ]; then
  for d in "$EVAL_DIR"/*/; do
    [ -d "$d/episodes" ] || continue
    printf '%-14s' "$(basename "$d")"
    for p in bc expert random constant; do
      n=$(find "$d/episodes" -name "*_${p}.json" 2>/dev/null | wc -l)
      [ "$n" -gt 0 ] && printf ' %s=%s' "$p" "$n"
    done
    echo
  done
  pgrep -f "p6_eval_local.sh $RUN" >/dev/null && echo "running" || echo "not running"
  exit 0
fi

if pgrep -f "p6_eval_local.sh $RUN" >/dev/null; then
  echo "already running (bash $0 status)"; exit 0
fi
mkdir -p "$LOGDIR"
stream() {  # $1 name, $2 groups, $3 device
  EVAL_DIR=$EVAL_DIR PAIR_POLICIES=bc DEVICE=$3 EVAL_GROUPS=$2 \
    OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS TORCH_NUM_THREADS=$THREADS \
    setsid nohup nice -n 19 ionice -c3 bash scripts/p6_eval_local.sh "$RUN" "$EPISODES" \
    > "$LOGDIR/phase_a_$1.out" 2>&1 < /dev/null &
  echo "started $1: $2 ($3)"
}
stream a "s0 s1 s2 law" cuda
stream b "vn sub300 sub100 refs" cuda   # refs (expert, random, constant) run on the CPU inside this stream
echo "progress: bash $0 status"
