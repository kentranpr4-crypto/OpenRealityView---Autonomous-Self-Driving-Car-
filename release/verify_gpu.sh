#!/usr/bin/env bash
# verify_gpu.sh: hardware preflight on THIS host. Read-only: nvidia-smi queries and /proc reads. Starts no workload,
# never changes drivers or system packages, never kills or signals any process, needs no sudo.
#
#   verify_gpu.sh --out <preflight.json> [--logs DIR] [--busy-override-reason "REASON"]
#
# Writes preflight.json (decision + every check) and the raw nvidia-smi captures under --logs.
# Exit 0: PASS. Exit 21: FAIL (the message and preflight.json say which check). Exit 2: usage.
#
# VRAM is read from nvidia-smi memory.total (the GPU). The 64 GB quoted for a workstation is system RAM and is only
# recorded. A busy GPU is refused (memory.used > ORV_GPU_IDLE_MEM_MAX_MIB, utilization > ORV_GPU_IDLE_UTIL_MAX_PCT,
# or any compute process). The only override is --busy-override-reason, which is written into preflight.json.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$ROOT" || exit 21
. "$ROOT/lib.sh"

OUT=""; LOGS=""; REASON=""
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="${2:?--out needs a path}"; shift 2 ;;
    --logs) LOGS="${2:?--logs needs a dir}"; shift 2 ;;
    --busy-override-reason) REASON="${2:-}"; shift 2 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "usage: verify_gpu.sh --out FILE [--logs DIR] [--busy-override-reason REASON]" >&2; exit 2 ;;
  esac
done
[ -n "$OUT" ] || { echo "usage: verify_gpu.sh --out FILE" >&2; exit 2; }
[ -n "$LOGS" ] || LOGS="$(dirname "$OUT")/logs"
mkdir -p "$LOGS" "$(dirname "$OUT")" || exit 21

BASE_PY="$(find_base_python)"
if [ -z "$BASE_PY" ]; then
  fail_msg "no python3 >= 3.10 found on PATH (set ORV_BASE_PYTHON). Nothing was changed."
  exit 21
fi

GPU_CSV="$LOGS/nvidia_smi_gpu.csv"; APPS_CSV="$LOGS/nvidia_smi_apps.csv"; HDR="$LOGS/nvidia_smi_header.txt"
: > "$GPU_CSV"; : > "$APPS_CSV"; : > "$HDR"
if command -v nvidia-smi >/dev/null 2>&1; then
  if ! nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu,compute_cap \
        --format=csv,noheader,nounits > "$GPU_CSV" 2> "$LOGS/nvidia_smi_gpu.err"; then
    # older drivers do not know compute_cap: retry without it (capability then comes from the name table, WARN)
    nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu \
      --format=csv,noheader,nounits > "$GPU_CSV" 2>> "$LOGS/nvidia_smi_gpu.err" || : > "$GPU_CSV"
  fi
  nvidia-smi > "$HDR" 2>/dev/null || : > "$HDR"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits \
    > "$APPS_CSV" 2> "$LOGS/nvidia_smi_apps.err" || : > "$APPS_CSV"
else
  echo "nvidia-smi not found on PATH" > "$LOGS/nvidia_smi_gpu.err"
fi

DISK_KB="$(df -Pk "$ROOT" | awk 'NR==2 {print $4}')"
DISK_GB="$(LC_ALL=C awk -v k="${DISK_KB:-0}" 'BEGIN {printf "%.2f", k/1048576}')"
PYVER="$("$BASE_PY" -c 'import platform; print(platform.python_version())')"

rel_py "$BASE_PY" -m openrealityview.release.env_check preflight \
  --gpu-csv "$GPU_CSV" --apps-csv "$APPS_CSV" --header "$HDR" --meminfo /proc/meminfo \
  --os-name "$(uname -s)" --machine "$(uname -m)" --python-version "$PYVER" \
  --disk-free-gb "$DISK_GB" --visible-devices "${CUDA_VISIBLE_DEVICES:-}" \
  --busy-override-reason "$REASON" \
  --idle-mem-max-mib "${ORV_GPU_IDLE_MEM_MAX_MIB:-1024}" --idle-util-max-pct "${ORV_GPU_IDLE_UTIL_MAX_PCT:-20}" \
  --out "$OUT"
RC=$?
if [ "$RC" -ne 0 ]; then
  fail_msg "hardware preflight FAILED (see the FAIL lines above and $OUT). Nothing was installed or started."
  exit 21
fi
exit 0
