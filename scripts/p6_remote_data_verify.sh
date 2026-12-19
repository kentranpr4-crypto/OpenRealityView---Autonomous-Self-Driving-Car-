#!/usr/bin/env bash
# data_verify stage on the GPU box: write manifest.json for the uploaded p6all (sha256 of every file; fast on the box's
# NVMe, slow on the workstation's external NTFS drive, which is why it runs here) and validate the dataset with
# scripts/check_p6_dataset.py (ORV checks + manifest hashes + split leakage + P6 checks). A FAIL stops the run before
# any GPU stage. An existing manifest.json is kept (and verified by the validator).
#
#   bash scripts/p6_remote_data_verify.sh DATA_DIR PYTHON      (run from the bundle root; the stage passes both)
set -euo pipefail
DATA=${1:?usage: p6_remote_data_verify.sh DATA_DIR PYTHON}
PY=${2:?usage: p6_remote_data_verify.sh DATA_DIR PYTHON}
[ -d "$DATA/scenes" ] || { echo "error: $DATA/scenes not found (extract p6all.tar; pass its p6all directory)" >&2; exit 2; }
if [ ! -f "$DATA/manifest.json" ]; then
  echo "[$(date -u +%FT%TZ)] writing $DATA/manifest.json"
  "$PY" - "$DATA" <<'PYEOF'
import sys
from pathlib import Path

sys.path.insert(0, "src")
from openrealityview.geometry.warp import BevGridSpec  # noqa: E402
from openrealityview.sim.writer import write_manifest  # noqa: E402

path = write_manifest(Path(sys.argv[1]), BevGridSpec.from_yaml(Path("configs/bev.yaml")))
print(f"manifest written: {path}")
PYEOF
fi
echo "[$(date -u +%FT%TZ)] validating $DATA"
"$PY" scripts/check_p6_dataset.py "$DATA"
echo "[$(date -u +%FT%TZ)] DATA_VERIFY_DONE"
