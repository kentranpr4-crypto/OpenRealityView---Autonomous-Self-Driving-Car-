#!/usr/bin/env bash
# Collect p6v4 (world-model v2): MetaDrive episodes with deliberate maneuvers, 40 validation maps (seeds 4400-4439) and
# 400 training maps (4000-4399), rendered on the local Intel iGPU (configs/p6_metadrive_v4.yaml). Low priority; safe to stop and rerun (complete scenes
# are skipped). Chunks of 20 episodes, each a new process; stops when the target drive runs low.
#
#   bash scripts/p6_collect_p6v4.sh                      # from the repository root
#   OUT=/path/on/another/drive/p6v4 bash scripts/p6_collect_p6v4.sh
set -euo pipefail

OUT=${OUT:-runs/p6/data/p6v4}
LOGDIR=${LOGDIR:-runs/p6/v2}
MIN_FREE_GB=${MIN_FREE_GB:-4}
CHUNK=20
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p "$LOGDIR/summaries" "$OUT"
collect() {
  nice -n 15 .venv/bin/python scripts/p6_collect_metadrive.py --config configs/p6_metadrive_v4.yaml --out "$OUT" "$@" \
    >> "$LOGDIR/collect_p6v4.log" 2>&1
}
for ((s = 4400, i = 0; i < 22; i++, s = 4000 + (i - 2) * CHUNK)); do  # 2 validation chunks, then 20 training chunks
  split=$([ "$i" -lt 2 ] && echo val || echo train); [ "$i" -eq 1 ] && s=4420
  free=$(df -BG --output=avail "$(readlink -f "$OUT")" | tail -1 | tr -dc '0-9')
  if (( free < MIN_FREE_GB + 1 )); then
    echo "STOP: ${free} GB free on the target drive. Free space, then rerun to resume." >&2; exit 4
  fi
  echo "[$(date +%T)] $split seeds ${s}-$((s + CHUNK - 1)) (free ${free} GB)"
  [ "${DRY_RUN:-0}" = "1" ] && continue
  collect --render-backend hardware --hardware-egl-vendor mesa --require-renderer-regex Intel --resume --skip-manifest \
    --split "$split" --seed-start "$s" --episodes "$CHUNK" --summary-path "$LOGDIR/summaries/v4_${s}.json"
done
[ "${DRY_RUN:-0}" = "1" ] || collect --manifest-only
echo "[$(date +%T)] COLLECT_DONE"
