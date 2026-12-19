#!/usr/bin/env bash
# Local closed-loop and offline evaluation of a finished P6 training run (rendering on the Intel iGPU, D1 = B).
#
#   bash scripts/p6_eval_local.sh RUN_DIR [EPISODES]
#
# RUN_DIR is the run directory copied back from the GPU box (runs/p6/<ID>/): train_*/ with run_manifest.json and
# checkpoints/, and cache_dinov2/. EPISODES defaults to 100 held-out map seeds (2000-2099). Order = priority:
#   1. H1 main pair (training seed 0: BC then WM, same seeds)    eval/s0
#   2. reference policies (expert, random, constant; physics only) eval/refs
#   3. H2 (same WM checkpoint, safety cost terms off)             eval/wm_nosafety_s0
#   3b. Vietnam-style stress test (approximation; split test_vn_stress, seeds 3000-3099): BC, WM, expert   eval/vn_s0
#   4. H1 seeds 1 and 2                                            eval/s1, eval/s2
#   5. data-scaling subsets (300, then 100 maps)                   eval/sub300, eval/sub100
#   5b. baselines: LAW-style (evaluated as BC) and TD-MPC2-style    eval/law_s0, eval/tdmpc_s0
#   6. H4 probe and offline metrics on val (CPU, cached features)  offline/
# Every closed-loop call uses --resume: rerun the script after a stop and finished episodes are skipped.
# Then: .venv/bin/python scripts/p6_report.py RUN_DIR
set -euo pipefail

RUN=${1:?usage: p6_eval_local.sh RUN_DIR [EPISODES]}
EPISODES=${2:-100}
DATA=${DATA:-runs/p6/data/p6all}
EVAL="$RUN/eval"
mkdir -p "$EVAL" "$RUN/logs"
LOG="$RUN/logs/eval_local.log"
RENDER=(--render-backend hardware --hardware-egl-vendor mesa --require-renderer-regex Intel)
# One evaluation planner for every WM variant: the cpu_eval CEM size (population 128, elites 16; measured about 0.37 s
# per act on this CPU) instead of the training default 256/32 (about twice as slow). Horizon and iterations unchanged.
WM_PLANNER=(--planner-override population=128 --planner-override elites=16)

ckpt() {  # best checkpoint of a training stage directory
  local dir="$RUN/$1"
  [ -f "$dir/run_manifest.json" ] || { echo "missing $dir/run_manifest.json" >&2; return 1; }
  .venv/bin/python -c 'import json,sys; m=json.load(open(sys.argv[1])); print(sys.argv[2] + "/" + m["best_checkpoint"]["path"])' \
    "$dir/run_manifest.json" "$dir"
}

closed_loop() {  # $1 out dir, $2 policy, then extra args
  local out=$1 policy=$2; shift 2
  echo "[$(date -u +%FT%TZ)] $policy -> $out $*" | tee -a "$LOG"
  CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/p6_closed_loop_eval.py --config "${EV_CONFIG:-configs/p6_eval.yaml}" \
    --policy "$policy" --split "${EV_SPLIT:-test_heldout}" --episodes "$EPISODES" --out "$out" --resume --no-store-steps \
    "$@" >> "$LOG" 2>&1
}

pair() {  # $1 eval subdir, $2 BC stage, $3 WM stage
  local out="$EVAL/$1" bc wm
  bc=$(ckpt "$2") && wm=$(ckpt "$3") || { echo "skip $1: checkpoints missing" | tee -a "$LOG"; return 0; }
  closed_loop "$out" bc --checkpoint "$bc" "${RENDER[@]}"
  closed_loop "$out" wm --checkpoint "$wm" "${WM_PLANNER[@]}" "${RENDER[@]}"
}

pair s0 train_bc_main train_wm_main
for p in expert random constant; do closed_loop "$EVAL/refs" "$p" --no-render; done
if wm=$(ckpt train_wm_main); then
  closed_loop "$EVAL/wm_nosafety_s0" wm --checkpoint "$wm" --planner-disable-safety "${WM_PLANNER[@]}" "${RENDER[@]}"
fi
if bc=$(ckpt train_bc_main) && wm=$(ckpt train_wm_main); then
  # Vietnam-style stress (sim/vn_stress.py): aggressive traffic and motorbike proxies, never seen in training
  EV_CONFIG=configs/p6_eval_vn.yaml EV_SPLIT=test_vn_stress closed_loop "$EVAL/vn_s0" bc --checkpoint "$bc" "${RENDER[@]}"
  EV_CONFIG=configs/p6_eval_vn.yaml EV_SPLIT=test_vn_stress closed_loop "$EVAL/vn_s0" wm --checkpoint "$wm" \
    "${WM_PLANNER[@]}" "${RENDER[@]}"
  EV_CONFIG=configs/p6_eval_vn.yaml EV_SPLIT=test_vn_stress closed_loop "$EVAL/vn_s0" expert --no-render
fi
pair s1 train_bc_seed1 train_wm_seed1
pair s2 train_bc_seed2 train_wm_seed2
pair sub300 train_bc_sub300 train_wm_sub300
pair sub100 train_bc_sub100 train_wm_sub100
if law=$(ckpt train_law_main); then
  closed_loop "$EVAL/law_s0" bc --checkpoint "$law" "${RENDER[@]}"   # LAW checkpoints are BC policies
fi
if tdmpc=$(ckpt train_tdmpc_main); then
  closed_loop "$EVAL/tdmpc_s0" wm --checkpoint "$tdmpc" "${WM_PLANNER[@]}" "${RENDER[@]}"
fi

if wm=$(ckpt train_wm_main); then
  bc=$(ckpt train_bc_main || true)
  echo "[$(date -u +%FT%TZ)] offline + probe (val)" | tee -a "$LOG"
  CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/p6_probe_eval.py --checkpoint "$wm" --cache "$RUN/cache_dinov2" \
    --data "$DATA" --split val --out "$RUN/offline/probe" >> "$LOG" 2>&1 || echo "probe eval failed (see $LOG)" | tee -a "$LOG"
  CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/p6_offline_eval.py --checkpoint "$wm" ${bc:+--bc "$bc"} \
    --cache "$RUN/cache_dinov2" --data "$DATA" --split val --out "$RUN/offline/offline" >> "$LOG" 2>&1 \
    || echo "offline eval failed (see $LOG)" | tee -a "$LOG"
fi
echo "[$(date -u +%FT%TZ)] EVAL_DONE" | tee -a "$LOG"
