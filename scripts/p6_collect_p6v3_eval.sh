#!/usr/bin/env bash
# Collect the p6v3 val and held-out splits under the same rules as the p6v3 train set (line termination off,
# Intel iGPU). p6v2's val and held-out scenes used MetaDrive's solid-line termination, so model selection uses these.
#
#   val          1000-1024 sigma 0.05 | 1025-1049 sigma 0.2   (50 maps; model selection, lambda tuning)
#   test_heldout 2000-2019 sigma 0.05                         (20 maps, traffic 0.2; offline probe metrics only -
#                                                              the closed-loop test runs the simulator on 2000-2099)
# Chunks of 10 episodes with the same disk guard as scripts/p6_collect_p6v3.sh; rerun to resume.
#
#   bash scripts/p6_collect_p6v3_eval.sh       # from the repository root
set -euo pipefail

OUT=${OUT:-runs/p6/data/p6v3}
LOGDIR=${LOGDIR:-runs/p6/s3}
MIN_FREE_GB=${MIN_FREE_GB:-3}
CHUNK=10
CHUNK_GB=1

mkdir -p "$LOGDIR/summaries" "$LOGDIR/logs"
free_gb() { mkdir -p "$OUT"; df -BG --output=avail "$(readlink -f "$OUT")" | tail -1 | tr -dc '0-9'; }

collect_block() {  # $1 split, $2 first seed, $3 last seed, $4 sigma
  local split=$1 start=$2 last=$3 sigma=$4 s
  for ((s = start; s <= last; s += CHUNK)); do
    local free; free=$(free_gb)
    if (( free < MIN_FREE_GB + CHUNK_GB )); then
      echo "STOP: ${free} GB free, below ${MIN_FREE_GB}+${CHUNK_GB} GB. Free space, then rerun to resume." >&2
      exit 4
    fi
    local n=$(( last - s + 1 < CHUNK ? last - s + 1 : CHUNK ))  # the last chunk stops at the block's last seed
    echo "[$(date -u +%FT%TZ)] ${split} seeds ${s}-$((s + n - 1)) sigma ${sigma} (free ${free} GB)"
    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/p6_collect_metadrive.py --config configs/p6_metadrive.yaml \
      --render-backend hardware --hardware-egl-vendor mesa --require-renderer-regex Intel \
      --resume --skip-manifest --out "$OUT" --split "$split" --seed-start "$s" --episodes "$n" \
      --noise-sigma "$sigma" --summary-path "$LOGDIR/summaries/${split}_${s}_s${sigma}.json" \
      >> "$LOGDIR/logs/collect_p6v3_eval.log" 2>&1
  done
}

collect_block val 1000 1024 0.05
collect_block val 1025 1049 0.2
collect_block test_heldout 2000 2019 0.05

# No second manifest pass over p6v3 here (about 25 min of hashing on the external drive): p6v3/manifest.json is the
# train-only manifest from scripts/p6_collect_p6v3.sh, and scripts/p6_build_p6all.sh writes the manifest of the
# combined training dataset p6all, which is the one that is validated, packed and uploaded.
echo "[$(date -u +%FT%TZ)] COLLECT_EVAL_DONE"
