#!/usr/bin/env bash
# Collect the p6v3 train set: 800 MetaDrive episodes on train seeds 200-999, rendered on the local Intel iGPU.
#
# Action-noise mix, one sigma per 200-seed block (the pilot already wrote seeds 200-219 at sigma 0.2):
#   200-399 sigma 0.2 | 400-599 sigma 0.05 | 600-799 sigma 0.1 | 800-999 sigma 0.3
# Runs in chunks of 20 episodes. Before each chunk it checks free disk space and stops if fewer than
# MIN_FREE_GB + CHUNK_GB would remain. Safe to stop and rerun: the collector resumes complete scenes.
#
#   bash scripts/p6_collect_p6v3.sh            # from the repository root
set -euo pipefail

OUT=${OUT:-runs/p6/data/p6v3}
LOGDIR=${LOGDIR:-runs/p6/s3}
MIN_FREE_GB=${MIN_FREE_GB:-3}
CHUNK=20
CHUNK_GB=1   # measured 15.5 MB per episode (pilot), so 20 episodes are about 0.31 GB; 1 GB leaves margin

mkdir -p "$LOGDIR/summaries" "$LOGDIR/logs"

# OUT may be a symlink to another drive (p6v3 lives on an external volume): measure the drive it resolves to.
free_gb() { mkdir -p "$OUT"; df -BG --output=avail "$(readlink -f "$OUT")" | tail -1 | tr -dc '0-9'; }

collect_block() {  # $1 first seed, $2 last seed, $3 sigma
  local start=$1 last=$2 sigma=$3 s
  for ((s = start; s <= last; s += CHUNK)); do
    local free; free=$(free_gb)
    if (( free < MIN_FREE_GB + CHUNK_GB )); then
      echo "STOP: ${free} GB free, below ${MIN_FREE_GB}+${CHUNK_GB} GB. Free space, then rerun to resume." >&2
      exit 4
    fi
    echo "[$(date -u +%FT%TZ)] seeds ${s}-$((s + CHUNK - 1)) sigma ${sigma} (free ${free} GB)"
    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/p6_collect_metadrive.py --config configs/p6_metadrive.yaml \
      --render-backend hardware --hardware-egl-vendor mesa --require-renderer-regex Intel \
      --resume --skip-manifest --out "$OUT" --split train --seed-start "$s" --episodes "$CHUNK" \
      --noise-sigma "$sigma" --summary-path "$LOGDIR/summaries/train_${s}_s${sigma}.json" \
      >> "$LOGDIR/logs/collect_p6v3.log" 2>&1
  done
}

collect_block 200 399 0.2
collect_block 400 599 0.05
collect_block 600 799 0.1
collect_block 800 999 0.3

CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/p6_collect_metadrive.py --config configs/p6_metadrive.yaml \
  --manifest-only --out "$OUT" >> "$LOGDIR/logs/collect_p6v3.log" 2>&1
echo "[$(date -u +%FT%TZ)] COLLECT_DONE"
