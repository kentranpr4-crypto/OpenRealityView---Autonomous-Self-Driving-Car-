#!/usr/bin/env bash
# monitor_gpu.sh: thin wrapper around monitor_gpu.py (read-only nvidia-smi queries; SIGTERM the trainer on a breach).
#   monitor_gpu.sh --pid <trainer pid> --csv <file> --events <file> [--interval 5] [--mem-cap-mib 3584]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_MON="${ORV_MONITOR_PY:-python3}"
exec "$PY_MON" "$HERE/monitor_gpu.py" "$@"
