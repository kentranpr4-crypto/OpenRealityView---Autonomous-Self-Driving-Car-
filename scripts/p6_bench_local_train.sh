#!/usr/bin/env bash
# Time world-model v2 training on THIS workstation's GPU, on real data (profile gpu_v2_bench: 200 steps, not a result).
#
#   bash scripts/p6_bench_local_train.sh            # GPU; needs approval/local/gpu_approval_p6_train.json, written by
#                                                   #   .venv-cuda/bin/python scripts/p6_local_eval_approve.py --train --max-gpu-hours 1
#   DEVICE=cpu STEPS=2 WORKERS=0 bash scripts/p6_bench_local_train.sh     # checks the data path without the GPU
#
# Each WORKERS setting (default "0 3") is one run of scripts/p6_train.py on SUBSET training scenes, capped at MAX_MIN
# minutes. A running p6v4 collection is paused (SIGSTOP) meanwhile and resumed on exit. Writes OUT/summary.json.
set -euo pipefail
cd "$(dirname "$0")/.."
P6=${P6:-"/media/dinh_tran/New Volume/OpenRealityView_p6"}
DATA=${DATA:-$P6/p6all}
CACHE=${CACHE:-$P6/cache_v2/runs/p6/p6run1/cache_dinov2}
OUT=${OUT:-runs/p6/v2/bench}
DEVICE=${DEVICE:-cuda}
WORKERS=${WORKERS:-0 3}
SUBSET=${SUBSET:-100}
STEPS=${STEPS:-200}
MAX_MIN=${MAX_MIN:-4}
for f in "$CACHE/cache_manifest.json" "$DATA/manifest.json"; do
  [ -f "$f" ] || { echo "missing $f (is the external drive mounted?)" >&2; exit 2; }
done
PY=.venv/bin/python; GPU=()
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=${OMP_NUM_THREADS:-6}
if [ "$DEVICE" = "cuda" ]; then
  A=approval/local/gpu_approval_p6_train.json
  [ -f "$A" ] || { echo "needs $A: run .venv-cuda/bin/python scripts/p6_local_eval_approve.py --train --max-gpu-hours 1" >&2; exit 3; }
  PY=.venv-cuda/bin/python; GPU=(--i-have-gpu-approval); export CUDA_VISIBLE_DEVICES=0 ORV_GPU_APPROVAL_FILE=$A
  ORV_GPU_APPROVAL_TOKEN=$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["token"])' "$A")
  export ORV_GPU_APPROVAL_TOKEN
fi
COLLECT=$(pgrep -f "p6_collect_metadrive.py --config configs/p6_metadrive_v4.yaml" || true)
SMI=""
cleanup() { [ -n "$SMI" ] && kill "$SMI" 2>/dev/null; [ -n "$COLLECT" ] && kill -CONT $COLLECT 2>/dev/null; true; }
trap cleanup EXIT
[ -n "$COLLECT" ] && kill -STOP $COLLECT && echo "paused the p6v4 collection"
mkdir -p "$OUT"
for w in $WORKERS; do
  run="$OUT/${DEVICE}_w${w}_$(date +%H%M%S)"
  if [ "$DEVICE" = "cuda" ]; then
    nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader,nounits -l 1 \
      > "$run.smi.csv" & SMI=$!
  fi
  echo "[$(date +%T)] $DEVICE workers=$w -> $run"
  $PY scripts/p6_train.py --config configs/p6_worldmodel.yaml --profile gpu_v2_bench --mode wm --cache "$CACHE" \
    --data "$DATA" --train-subset "$SUBSET" --num-workers "$w" --max-steps "$STEPS" --max-minutes "$MAX_MIN" \
    --device "$DEVICE" "${GPU[@]}" --out "$run" > "$run.log" 2>&1 || { tail -5 "$run.log" >&2; exit 4; }
  [ -n "$SMI" ] && { kill "$SMI" 2>/dev/null || true; SMI=""; }
done
.venv/bin/python - "$OUT" "$DEVICE" <<'PYEOF'
import csv, glob, json, statistics as st, sys
out, dev = sys.argv[1:]
res = []
for d in sorted(glob.glob(f"{out}/{dev}_w*/")):
    m = json.load(open(d + "run_manifest.json"))
    rows = [json.loads(x) for x in open(d + "metrics.jsonl")]
    train = {r["step"]: r["wall_s"] for r in rows if r["phase"] == "train"}
    val = {r["step"]: r["wall_s"] for r in rows if r["phase"] == "val"}
    skip = 20 if len(train) > 60 else 1  # start-up
    dt = [train[s] - train[s - 1] for s in train if s > skip and s - 1 in train and s - 1 not in val]
    ev = [val[s] - train[s] for s in val if s in train]
    r = dict(run=d, workers=m["num_workers"], steps=m["steps_completed"], batch=m["batch_size"], val_windows=m["val_windows"],
             step_s_mean=st.fmean(dt), step_s_median=st.median(dt), eval_s=st.fmean(ev) if ev else None)
    try:
        smi = [[float(x) for x in row] for row in csv.reader(open(d.rstrip("/") + ".smi.csv")) if len(row) == 4]
        busy = [x for x in smi if x[0] > 300]
        r.update(gpu_mem_mib_max=max(x[0] for x in smi), gpu_util_median=st.median(x[1] for x in busy),
                 gpu_temp_max=max(x[2] for x in smi), power_w_max=max(x[3] for x in smi))
    except (OSError, ValueError):
        pass
    if ev:  # gpu_v2: 20,000 steps, an evaluation of 1,024 windows every 500 steps
        r["gpu_v2_hours_estimate"] = (20000 * r["step_s_mean"] + 41 * r["eval_s"] * 1024 / m["val_windows"]) / 3600
    res.append(r)
json.dump(res, open(f"{out}/summary.json", "w"), indent=1)
for r in res:
    print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items() if k != "run"}))
PYEOF
