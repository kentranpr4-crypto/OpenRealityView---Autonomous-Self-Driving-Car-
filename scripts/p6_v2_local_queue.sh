#!/usr/bin/env bash
# World model v2 on this workstation: every GPU step of docs/P6_V2_PLAN.md, one after another, in shifts.
#
#   bash scripts/p6_v2_local_queue.sh start 20:30     # work until 20:30, then stop cleanly; detached from the terminal, the
#                                                     # computer does not suspend meanwhile (no time: until all is done)
#   bash scripts/p6_v2_local_queue.sh status
#
# Safe to stop and rerun: finished steps are skipped, an interrupted training resumes from its latest checkpoint (one every
# 500 steps). Order: the ablation without the v4 data first (it needs nothing new), then the v4 features and the combined
# pack once the collection has finished, then the main runs. GPU time is written to runs/p6/v2/gpu_ledger.tsv and the
# approved max_gpu_hours of a scope is a hard limit. DRY_RUN=1 prints the training commands. Needs approval/local/gpu_approval_p6_{train,cache}.json
# (scripts/p6_local_eval_approve.py --train / --cache-features) and the external drive.
set -euo pipefail
cd "$(dirname "$0")/.."
P6=${P6:-"/media/dinh_tran/New Volume/OpenRealityView_p6"}
V4=${V4:-runs/p6/data/p6v4}
RUNS=${RUNS:-runs/p6/v2/runs}
UNTIL=${UNTIL:-}
WORKERS=${WORKERS:-3}
A=$P6/pack_p6all; B=$P6/pack_v2
# name profile mode seed pack
JOBS=(
  "abl_nov4_s0 gpu_v2 wm 0 A"
  "wm_v2_s0 gpu_v2 wm 0 B"
  "bc_v2_s0 gpu_main bc 0 B"
  "wm_v2_s1 gpu_v2 wm 1 B"
  "bc_v2_s1 gpu_main bc 1 B"
  "abl_noabsorb_s0 gpu_v2_noabsorb wm 0 B"
  "wm_v2_s2 gpu_v2 wm 2 B"
  "bc_v2_s2 gpu_main bc 2 B"
)
steps_done() {  # steps finished by a run, and its target
  .venv/bin/python - "$RUNS/$1" <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
try:
    m = json.loads((d / "run_manifest.json").read_text())
except (OSError, ValueError):
    print("0 20000"); sys.exit()
done = m.get("steps_completed") if m.get("status") == "DONE" else None
if done is None:
    done = max([int(p.stem.split("_")[1]) for p in (d / "checkpoints").glob("step_*.pt")] or [0])
print(done, m.get("target_steps", 20000))
PY
}
if [ "${1:-}" = "status" ]; then
  for j in "${JOBS[@]}"; do set -- $j; read -r d t <<< "$(steps_done "$1")"; printf '%-18s %6s / %s\n' "$1" "$d" "$t"; done
  [ -f "$P6/cache_v4/cache_manifest.json" ] && echo "v4 features: done" || echo "v4 features: not yet"
  [ -d "$B" ] && echo "combined pack: done" || echo "combined pack: not yet"
  tail -n 1 runs/p6/v2/collect_p6v4.out 2>/dev/null | sed 's/^/collection: /'
  tail -n 1 runs/p6/v2/queue.log 2>/dev/null | sed 's/^/queue: /'
  exit 0
fi
if [ "${1:-}" = "start" ]; then
  for s in p6_train p6_cache; do
    [ -f "approval/local/gpu_approval_$s.json" ] || { echo "approval/local/gpu_approval_$s.json is missing"; exit 3; }
  done
  UNTIL=${2:-} setsid nohup systemd-inhibit --what=sleep:idle --why="P6 v2 training" bash "$0" run \
    >> runs/p6/v2/queue.log 2>&1 < /dev/null &
  sleep 2; tail -n 3 runs/p6/v2/queue.log; echo "progress: bash $0 status    log: runs/p6/v2/queue.log"; exit 0
fi
exec 9> runs/p6/v2/queue.lock; flock -n 9 || { echo "the queue is already running"; exit 0; }
log() { echo "[$(date +%T)] $*"; }
END=""
if [ -n "$UNTIL" ]; then  # fixed once: a clock time already past means tomorrow
  END=$(date -d "$UNTIL" +%s); (( END <= $(date +%s) )) && END=$(date -d "tomorrow $UNTIL" +%s)
  log "shift until $(date -d "@$END" '+%F %T')"
fi
minutes_left() { [ -z "$END" ] && { echo 100000; return; }; echo $(( (END - $(date +%s)) / 60 )); }
LEDGER=runs/p6/v2/gpu_ledger.tsv
charge() { printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$(( $(date +%s) - $3 ))" >> "$LEDGER"; }  # scope job start seconds
cap_minutes_left() {  # approved minutes of a scope still unused under the current approval file
  .venv/bin/python - "$1" "$LEDGER" <<'PY'
import calendar, json, sys, time
from pathlib import Path
scope, ledger = sys.argv[1:]
a = json.load(open(f"approval/local/gpu_approval_{scope}.json"))
since = calendar.timegm(time.strptime(a["approved_at_utc"], "%Y-%m-%dT%H:%M:%SZ"))
rows = [r.split("\t") for r in Path(ledger).read_text().splitlines()] if Path(ledger).exists() else []
used = sum(int(r[3]) for r in rows if r[0] == scope and int(r[2]) >= since)
print(int(a["max_gpu_hours"] * 60 - used / 60))
PY
}
approve() {  # $1 scope: export the approval of one scope for the next command
  local f=approval/local/gpu_approval_$1.json
  [ -f "$f" ] || { log "STOP: $f is missing"; exit 3; }
  export ORV_GPU_APPROVAL_FILE=$f CUDA_VISIBLE_DEVICES=0
  ORV_GPU_APPROVAL_TOKEN=$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["token"])' "$f")
  export ORV_GPU_APPROVAL_TOKEN
}
v4_ready() { grep -q COLLECT_DONE runs/p6/v2/collect_p6v4.out 2>/dev/null && [ -f "$V4/manifest.json" ]; }
make_b() {  # features of the v4 scenes, then the combined pack
  [ -d "$B" ] && return 0
  if [ ! -f "$P6/cache_v4/cache_manifest.json" ]; then
    approve p6_cache; log "v4 features"; local t0 rc=0; t0=$(date +%s)
    timeout "$(cap_minutes_left p6_cache)m" .venv-cuda/bin/python scripts/p6_cache_features.py --config configs/p6_worldmodel.yaml --data "$V4" --encoder dinov2 \
      --out "$P6/cache_v4" --device cuda --i-have-gpu-approval --batch 8 --resume >> runs/p6/v2/cache_v4.log 2>&1 || rc=$?
    charge p6_cache cache_v4 "$t0"
    (( rc == 0 )) || { log "v4 features FAILED (exit $rc): $(tail -1 runs/p6/v2/cache_v4.log)"; exit 4; }
  fi
  log "combined pack"
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 .venv/bin/python scripts/p6_pack_training.py --out "$B" --procs 6 \
    --source "$P6/cache_v2/runs/p6/p6run1/cache_dinov2" "$P6/p6all" --source "$P6/cache_v4" "$V4" >> runs/p6/v2/pack_v2.log 2>&1
}
for j in "${JOBS[@]}"; do
  set -- $j; name=$1 profile=$2 mode=$3 seed=$4 pack=$A
  read -r d t <<< "$(steps_done "$name")"
  (( d >= t )) && { log "$name: done"; continue; }
  [ "$5" = B ] && pack=$B
  if [ "$5" = B ] && [ "${DRY_RUN:-0}" != 1 ]; then
    while [ ! -d "$B" ] && ! v4_ready; do
      (( $(minutes_left) < 10 )) && { log "shift over (waiting for the v4 collection)"; exit 0; }
      sleep 60
    done
    make_b
  fi
  left=$(( $(minutes_left) - 3 ))  # 3 min to finish the last evaluation and save
  (( left < 5 )) && { log "shift over"; exit 0; }
  approve p6_train
  cap=$(cap_minutes_left p6_train)
  (( cap < 5 )) && { log "STOP: the approved training hours are used up"; exit 3; }
  (( left > cap )) && left=$cap
  out=$RUNS/$name; args=()
  if (( d > 0 )); then
    ck=$(find "$out/checkpoints" \( -name 'step_*.pt' -o -name last.pt \) -printf '%T@ %p\n' | sort -rn | sed -n '1s/^[^ ]* //p')
    args=(--resume "$ck")
  fi
  if [ "${DRY_RUN:-0}" = 1 ]; then log "would run $name: $profile $mode seed $seed on $pack, $left min ${args[*]}"; continue; fi
  if (( d == 0 )) && [ -d "$out" ]; then mv "$out" "$out.failed_$(date +%s)"; fi
  mkdir -p "$RUNS"
  log "$name: from step $d of $t (up to $left min)"; t0=$(date +%s); rc=0
  OMP_NUM_THREADS=4 .venv-cuda/bin/python scripts/p6_train.py --config configs/p6_worldmodel.yaml --profile "$profile" \
    --mode "$mode" --seed "$seed" --cache "$pack" --data "$pack" --out "$out" --device cuda --i-have-gpu-approval \
    --num-workers "$WORKERS" --max-minutes "$left" "${args[@]}" >> "$RUNS/$name.log" 2>&1 || rc=$?
  charge p6_train "$name" "$t0"
  (( rc == 0 )) || { log "$name FAILED (exit $rc): $(tail -1 "$RUNS/$name.log")"; exit 4; }
  read -r d t <<< "$(steps_done "$name")"; log "$name: $d of $t"
done
log "QUEUE_DONE"
