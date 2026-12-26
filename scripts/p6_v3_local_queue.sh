#!/usr/bin/env bash
# World model v3 on this workstation (docs/P6_V3_PLAN.md, step 2), in shifts. With V=4 in front: v4 (docs/P6_V4_PLAN.md, step 2).
#
#   bash scripts/p6_v3_local_queue.sh start [HH:MM]   # features of p6v5, combined pack, wm_v3_s0, gate 1; then it stops
#   bash scripts/p6_v3_local_queue.sh rest [HH:MM]    # seeds 1 and 2 and BC; refused unless gate 1 of wm_v3_s0 passed
#   bash scripts/p6_v3_local_queue.sh status
#
# Detached from the terminal; the computer does not suspend meanwhile. Safe to stop and rerun: finished steps are skipped, and an
# interrupted training resumes from its latest checkpoint (one every 500 steps). GPU time goes to the ledger shared with v2; the approved
# hours of a scope are a hard limit. Needs approval/local/gpu_approval_p6_{train,cache}.json typed for the current
# configs/p6_worldmodel.yaml (scripts/p6_local_eval_approve.py), the external drive and the charger. DRY_RUN=1: print the GPU steps only.
set -euo pipefail
cd "$(dirname "$0")/.."
P6=${P6:-"/media/dinh_tran/New Volume/OpenRealityView_p6"}
V=${V:-3}; export V
case $V in  # NEW: the data this version adds, C its features; the pack holds it and everything before
  3) NEW=runs/p6/data/p6v5; C=$P6/cache_v5; EARLIER=() ;;
  4) NEW=runs/p6/data/p6v6; C=$P6/cache_v6; EARLIER=(--source "$P6/cache_v5" runs/p6/data/p6v5) ;;
  *) echo "V must be 3 or 4"; exit 2 ;;
esac
W=runs/p6/v$V; RUNS=$W/runs; LEDGER=runs/p6/v2/gpu_ledger.tsv; PACK=$P6/pack_v$V; GATE=$RUNS/wm_v${V}_s0/gate1.json
WORKERS=${WORKERS:-3}
FIRST=("wm_v${V}_s0 gpu_v3 wm 0")
REST=("wm_v${V}_s1 gpu_v3 wm 1" "wm_v${V}_s2 gpu_v3 wm 2" "bc_v${V}_s0 gpu_main bc 0" "bc_v${V}_s1 gpu_main bc 1" "bc_v${V}_s2 gpu_main bc 2")
PY=.venv/bin/python; GPY=.venv-cuda/bin/python

steps_done() {  # steps finished by a run, and its target
  $PY - "$RUNS/$1" <<'PY'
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
gate_passed() { [ -f "$GATE" ] && $PY -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["pass"])' "$GATE"; }
gate_state() { [ -f "$GATE" ] || { echo "not yet"; return; }; if gate_passed; then echo PASS; else echo FAIL; fi; }
log() { echo "[$(date +%T)] $*"; }
charge() { printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$(( $(date +%s) - $3 ))" >> "$LEDGER"; }  # scope job start seconds
cap_minutes_left() {  # approved minutes of a scope still unused under the current approval file
  $PY - "$1" "$LEDGER" <<'PY'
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
  ORV_GPU_APPROVAL_TOKEN=$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["token"])' "$f")
  export ORV_GPU_APPROVAL_TOKEN
}
preflight() {  # everything that can be known before the first GPU step
  local bad=0
  $GPY scripts/p6_local_eval_approve.py --train --check > /dev/null 2>&1 || { echo "NOT READY: no valid training approval for the current configs/p6_worldmodel.yaml"; bad=1; }
  if [ ! -f "$C/cache_manifest.json" ] && [ ! -d "$PACK" ]; then
    $GPY scripts/p6_local_eval_approve.py --cache-features --check > /dev/null 2>&1 || { echo "NOT READY: no valid feature approval for the current configs/p6_worldmodel.yaml"; bad=1; }
  fi
  [ -d "$P6/pack_v2" ] || { echo "NOT READY: the external drive is not mounted"; bad=1; }
  if [ ! -d "$PACK" ] && [ "$(df --output=avail -BG "$P6" 2>/dev/null | tail -1 | tr -dc 0-9)" -lt 15 ]; then echo "NOT READY: less than 15 GB free on the external drive"; bad=1; fi
  if [ "$V" = 4 ] && ! $PY -c 'import json,sys; sys.exit(json.load(open("runs/p6/v4/collect/step1.json"))["verdict"] != "PASS")' 2>/dev/null; then echo "NOT READY: step 1 of v4 has not passed"; bad=1; fi
  [ "$(cat /sys/class/power_supply/A*/online | head -1)" = 1 ] || { echo "NOT READY: the charger is off"; bad=1; }
  return $bad
}

case "${1:-}" in
  status)
    if [ -f "$C/cache_manifest.json" ]; then echo "${NEW##*/} features: done"; else echo "${NEW##*/} features: $(find "$C" -name '*.npz' 2>/dev/null | wc -l) of $(find "$NEW/scenes" -mindepth 1 -maxdepth 1 2>/dev/null | wc -l) scenes"; fi
    [ -d "$PACK" ] && echo "combined pack: done" || echo "combined pack: not yet"
    for j in "${FIRST[@]}" "${REST[@]}"; do read -r n _ <<< "$j"; read -r d t <<< "$(steps_done "$n")"; printf '%-10s %6s / %s\n' "$n" "$d" "$t"; done
    echo "gate 1: $(gate_state)"
    tail -n 1 $W/queue.log 2>/dev/null | sed 's/^/queue: /'
    exit 0 ;;
  start | rest)
    preflight || exit 3
    mkdir -p "$RUNS"
    UNTIL=${2:-} setsid nohup systemd-inhibit --what=sleep:idle --why="P6 v$V training" bash "$0" "run-$1" >> $W/queue.log 2>&1 < /dev/null &
    sleep 3; tail -n 3 $W/queue.log; echo "progress: bash $0 status    log: $W/queue.log"; exit 0 ;;
  run-start) JOBS=("${FIRST[@]}") ;;
  run-rest) JOBS=("${REST[@]}"); gate_passed || { log "STOP: gate 1 of wm_v${V}_s0 has not passed ($(gate_state))"; exit 3; } ;;
  *) sed -n '2,12p' "$0"; exit 2 ;;
esac

mkdir -p "$RUNS"
exec 9> $W/queue.lock; flock -n 9 || { echo "the queue is already running"; exit 0; }
END=""
if [ -n "${UNTIL:-}" ]; then  # fixed once: a clock time already past means tomorrow
  END=$(date -d "$UNTIL" +%s); (( END <= $(date +%s) )) && END=$(date -d "tomorrow $UNTIL" +%s)
  log "shift until $(date -d "@$END" '+%F %T')"
fi
minutes_left() { [ -z "$END" ] && { echo 100000; return; }; echo $(( (END - $(date +%s)) / 60 )); }
budget() {  # $1 scope: minutes for the next GPU step, or stop
  local left cap
  left=$(( $(minutes_left) - 3 )); (( left >= 5 )) || { log "shift over" >&2; return 1; }  # 3 min for the last evaluation and saving
  cap=$(cap_minutes_left "$1"); (( cap >= 5 )) || { log "STOP: the approved hours of $1 are used up" >&2; return 1; }
  echo $(( left < cap ? left : cap ))
}

if [ ! -d "$PACK" ]; then
  if [ ! -f "$C/cache_manifest.json" ]; then
    if [ "${DRY_RUN:-0}" = 1 ]; then log "would encode $NEW to $C"; else
      approve p6_cache; m=$(budget p6_cache) || exit 0
      log "${NEW##*/} features (up to $m min)"; t0=$(date +%s); rc=0
      timeout "${m}m" $GPY scripts/p6_cache_features.py --config configs/p6_worldmodel.yaml --data "$NEW" --encoder dinov2 --out "$C" \
        --device cuda --i-have-gpu-approval --batch 8 --resume >> $W/cache_${NEW##*/}.log 2>&1 || rc=$?
      charge p6_cache "cache_${NEW##*/}" "$t0"
      (( rc == 124 )) && { log "features stopped at the time limit; they resume"; exit 0; }
      (( rc == 0 )) || { log "features FAILED (exit $rc): $(tail -n 1 $W/cache_${NEW##*/}.log)"; exit 4; }
    fi
  fi
  if [ "${DRY_RUN:-0}" = 1 ]; then log "would write $PACK"; else
    log "combined pack"
    CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 $PY scripts/p6_pack_training.py --out "$PACK" --procs 6 --source "$P6/cache_v2/runs/p6/p6run1/cache_dinov2" "$P6/p6all" \
      --source "$P6/cache_v4" runs/p6/data/p6v4 "${EARLIER[@]}" --source "$C" "$NEW" >> $W/pack_v$V.log 2>&1 || { log "pack FAILED: $(tail -n 1 $W/pack_v$V.log)"; exit 4; }
  fi
fi
for j in "${JOBS[@]}"; do
  read -r name profile mode seed <<< "$j"
  read -r d t <<< "$(steps_done "$name")"
  (( d >= t )) && { log "$name: done"; continue; }
  out=$RUNS/$name; args=()
  if (( d > 0 )); then
    ck=$(find "$out/checkpoints" \( -name 'step_*.pt' -o -name last.pt \) -printf '%T@ %p\n' | sort -rn | sed -n '1s/^[^ ]* //p')
    args=(--resume "$ck")
  fi
  if [ "${DRY_RUN:-0}" = 1 ]; then log "would run $name: $profile $mode seed $seed on $PACK ${args[*]}"; continue; fi
  approve p6_train; m=$(budget p6_train) || exit 0
  if (( d == 0 )) && [ -d "$out" ]; then mv "$out" "$out.failed_$(date +%s)"; fi
  log "$name: from step $d of $t (up to $m min)"; t0=$(date +%s); rc=0
  OMP_NUM_THREADS=4 $GPY scripts/p6_train.py --config configs/p6_worldmodel.yaml --profile "$profile" --mode "$mode" --seed "$seed" --cache "$PACK" \
    --data "$PACK" --out "$out" --device cuda --i-have-gpu-approval --num-workers "$WORKERS" --max-minutes "$m" "${args[@]}" >> "$RUNS/$name.log" 2>&1 || rc=$?
  charge p6_train "$name" "$t0"
  (( rc == 0 )) || { log "$name FAILED (exit $rc): $(tail -n 1 "$RUNS/$name.log")"; exit 4; }
  read -r d t <<< "$(steps_done "$name")"; log "$name: $d of $t"
  (( d >= t )) || { log "shift over"; exit 0; }
done
for j in "${JOBS[@]}"; do  # gate 1 on the CPU; for seeds 1 and 2 it is only reported
  read -r name _ mode _ <<< "$j"
  [ "$mode" = wm ] && [ ! -f "$RUNS/$name/gate1.json" ] || continue
  if [ "${DRY_RUN:-0}" = 1 ]; then log "would score gate 1 of $name"; continue; fi
  rc=0; CUDA_VISIBLE_DEVICES='' $GPY "scripts/p6_v${V}_gate.py" --checkpoint "$RUNS/$name/checkpoints/best.pt" --pack "$PACK" --v2-pack "$P6/pack_v2" \
    --out "$RUNS/$name/gate1.json" > "$RUNS/$name/gate1.log" 2>&1 || rc=$?
  (( rc == 0 || rc == 5 )) || { log "gate 1 of $name could not be scored (exit $rc): $(tail -n 1 "$RUNS/$name/gate1.log")"; exit 4; }
  log "$name $(tail -n 1 "$RUNS/$name/gate1.log")"
done
log "QUEUE_DONE"
