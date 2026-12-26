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
#
# Options (environment):
#   DEVICE=cuda   run the learned policies (DINOv2 encoder + planner / BC) on this workstation's NVIDIA GPU with
#                 .venv-cuda; rendering stays on the Intel iGPU. Needs approval/local/gpu_approval_p6_eval.json from
#                 scripts/p6_local_eval_approve.py (typed phrase). Measured on the RTX 3050: WM act ~0.9 s, BC ~0.06 s
#                 (CPU: ~9 s and ~0.65 s).
#   EVAL_GROUPS="s0 refs ..."   run only these groups (default: all, in the order above), e.g. to run several in parallel:
#                 groups s0 refs nosafety vn s1 s2 sub300 sub100 law tdmpc offline
#   EPISODES_SECONDARY=N   episodes for sub300 sub100 law tdmpc (default EPISODES). H1, H2 and VN always use EPISODES,
#                 because H1 pools the three training seeds per map seed.
#   PAIR_POLICIES="bc"   learned policies run by the paired groups (s0 s1 s2 sub300 sub100 vn; default "bc wm"). The
#                 pre-registered WM stands still on every test seed (p6run1 REPORT.md), so its 100-episode runs only
#                 time out; "bc" finishes the BC side alone.
#   FRESH_ENV=0   reuse one simulator engine across episodes. Default 1 (--fresh-env-per-episode, as on the GPU box):
#                 a MetaDrive engine carries state between episodes, which makes an episode depend on the ones before.
#   EVAL_DIR=DIR  output directory (default RUN_DIR/eval), e.g. to keep local results apart from the box's.
#   CHUNK=N       new episodes per simulator process (default 25; bounds the per-process memory growth).
set -euo pipefail

RUN=${1:?usage: p6_eval_local.sh RUN_DIR [EPISODES]}
EPISODES=${2:-100}
EPISODES_SECONDARY=${EPISODES_SECONDARY:-$EPISODES}
DATA=${DATA:-runs/p6/data/p6all}
DEVICE=${DEVICE:-cpu}
EVAL_GROUPS=${EVAL_GROUPS:-s0 refs nosafety vn s1 s2 sub300 sub100 law tdmpc offline}
EVAL=${EVAL_DIR:-$RUN/eval}
PAIR_POLICIES=${PAIR_POLICIES:-bc wm}
CHUNK=${CHUNK:-25}
EPISODE_ENV=()
if [ "${FRESH_ENV:-1}" = "1" ]; then EPISODE_ENV=(--fresh-env-per-episode); fi
mkdir -p "$EVAL" "$RUN/logs"
LOG="$RUN/logs/eval_local_$(echo "$EVAL_GROUPS" | tr ' ' '_').log"
PY=.venv/bin/python
GPU_ARGS=()
CUDA_DEV=""
if [ "$DEVICE" = "cuda" ]; then
  APPROVAL=approval/local/gpu_approval_p6_eval.json
  [ -f "$APPROVAL" ] || { echo "DEVICE=cuda needs $APPROVAL (run .venv-cuda/bin/python scripts/p6_local_eval_approve.py)" >&2; exit 3; }
  PY=.venv-cuda/bin/python
  GPU_ARGS=(--device cuda --i-have-gpu-approval)
  CUDA_DEV=0
  export ORV_GPU_APPROVAL_FILE="$APPROVAL"
  ORV_GPU_APPROVAL_TOKEN="$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["token"])' "$APPROVAL")"
  export ORV_GPU_APPROVAL_TOKEN
elif [ "$DEVICE" != "cpu" ]; then
  echo "DEVICE must be cpu or cuda" >&2; exit 2
fi
RENDER=(--render-backend hardware --hardware-egl-vendor mesa --require-renderer-regex Intel)
# One evaluation planner for every WM variant: CEM population 128, elites 16 (training default 256/32 is about twice
# as slow; measured on the RTX 3050: 0.9 s vs 1.7 s per act). Horizon and iterations unchanged.
WM_PLANNER=(--planner-override population=128 --planner-override elites=16)

ckpt() {  # best checkpoint of a training stage directory
  local dir="$RUN/$1"
  [ -f "$dir/run_manifest.json" ] || { echo "missing $dir/run_manifest.json" >&2; return 1; }
  .venv/bin/python -c 'import json,sys; m=json.load(open(sys.argv[1])); print(sys.argv[2] + "/" + m["best_checkpoint"]["path"])' \
    "$dir/run_manifest.json" "$dir"
}

closed_loop() {  # $1 out dir, $2 policy, then extra args. Learned policies (bc, wm) use DEVICE; references use the CPU
  local out=$1 policy=$2; shift 2
  local dev=() cuda=""
  if [ "$policy" = "bc" ] || [ "$policy" = "wm" ]; then dev=("${GPU_ARGS[@]}"); cuda=$CUDA_DEV; fi
  echo "[$(date -u +%FT%TZ)] $policy -> $out $* ${dev[*]}" | tee -a "$LOG"
  # A fresh simulator engine per episode leaks memory inside one process (measured 2026-12-21: 3.9 GB at start,
  # 5.3 GB after 62 episodes, then an OOM kill with two streams), so each process runs at most CHUNK new episodes;
  # the next call resumes. The seed list is the first N seeds of the split, so the chunks add up to the same set.
  local total=${EV_EPISODES:-$EPISODES} n
  for ((n = CHUNK; n < total + CHUNK; n += CHUNK)); do
    ((n > total)) && n=$total
    CUDA_VISIBLE_DEVICES=$cuda $PY scripts/p6_closed_loop_eval.py --config "${EV_CONFIG:-configs/p6_eval.yaml}" \
      --policy "$policy" --split "${EV_SPLIT:-test_heldout}" --episodes "$n" --out "$out" \
      --resume --no-store-steps "${EPISODE_ENV[@]}" "${dev[@]}" "$@" >> "$LOG" 2>&1
  done
}

pair() {  # $1 eval subdir, $2 BC stage, $3 WM stage; only the policies in PAIR_POLICIES need a checkpoint
  local out="$EVAL/$1" bc="" wm=""
  if wants bc; then bc=$(ckpt "$2") || { echo "skip $1: $2 checkpoint missing" | tee -a "$LOG"; return 0; }; fi
  if wants wm; then wm=$(ckpt "$3") || { echo "skip $1: $3 checkpoint missing" | tee -a "$LOG"; return 0; }; fi
  if wants bc; then closed_loop "$out" bc --checkpoint "$bc" "${RENDER[@]}"; fi
  if wants wm; then closed_loop "$out" wm --checkpoint "$wm" "${WM_PLANNER[@]}" "${RENDER[@]}"; fi
}

wants() { [[ " $PAIR_POLICIES " == *" $1 "* ]]; }

g_s0() { pair s0 train_bc_main train_wm_main; }
g_refs() { local p; for p in expert random constant; do closed_loop "$EVAL/refs" "$p" --no-render; done; }
g_nosafety() {
  local wm
  if wm=$(ckpt train_wm_main); then
    closed_loop "$EVAL/wm_nosafety_s0" wm --checkpoint "$wm" --planner-disable-safety "${WM_PLANNER[@]}" "${RENDER[@]}"
  fi
}
g_vn() {  # Vietnam-style stress (sim/vn_stress.py): aggressive traffic and motorbike proxies, never seen in training
  local bc wm
  if bc=$(ckpt train_bc_main) && wm=$(ckpt train_wm_main); then
    if wants bc; then EV_SPLIT=test_vn_stress closed_loop "$EVAL/vn_s0" bc --checkpoint "$bc" "${RENDER[@]}"; fi
    if wants wm; then
      EV_SPLIT=test_vn_stress closed_loop "$EVAL/vn_s0" wm --checkpoint "$wm" "${WM_PLANNER[@]}" "${RENDER[@]}"
    fi
    EV_SPLIT=test_vn_stress closed_loop "$EVAL/vn_s0" expert --no-render
  fi
}
g_s1() { pair s1 train_bc_seed1 train_wm_seed1; }
g_s2() { pair s2 train_bc_seed2 train_wm_seed2; }
g_sub300() { EV_EPISODES=$EPISODES_SECONDARY pair sub300 train_bc_sub300 train_wm_sub300; }
g_sub100() { EV_EPISODES=$EPISODES_SECONDARY pair sub100 train_bc_sub100 train_wm_sub100; }
g_law() {
  local law
  if law=$(ckpt train_law_main); then  # LAW checkpoints are BC policies
    EV_EPISODES=$EPISODES_SECONDARY closed_loop "$EVAL/law_s0" bc --checkpoint "$law" "${RENDER[@]}"
  fi
}
g_tdmpc() {
  local td
  if td=$(ckpt train_tdmpc_main); then
    EV_EPISODES=$EPISODES_SECONDARY closed_loop "$EVAL/tdmpc_s0" wm --checkpoint "$td" "${WM_PLANNER[@]}" "${RENDER[@]}"
  fi
}
g_offline() {
  local wm bc
  if wm=$(ckpt train_wm_main); then
    bc=$(ckpt train_bc_main || true)
    echo "[$(date -u +%FT%TZ)] offline + probe (val)" | tee -a "$LOG"
    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/p6_probe_eval.py --checkpoint "$wm" --cache "$RUN/cache_dinov2" \
      --data "$DATA" --split val --out "$RUN/offline/probe" >> "$LOG" 2>&1 || echo "probe eval failed (see $LOG)" | tee -a "$LOG"
    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/p6_offline_eval.py --checkpoint "$wm" ${bc:+--bc "$bc"} \
      --cache "$RUN/cache_dinov2" --data "$DATA" --split val --out "$RUN/offline/offline" >> "$LOG" 2>&1 \
      || echo "offline eval failed (see $LOG)" | tee -a "$LOG"
  fi
}

for g in $EVAL_GROUPS; do
  if ! declare -F "g_$g" >/dev/null; then echo "unknown group $g" >&2; exit 2; fi
  "g_$g"
done
echo "[$(date -u +%FT%TZ)] EVAL_DONE" | tee -a "$LOG"
