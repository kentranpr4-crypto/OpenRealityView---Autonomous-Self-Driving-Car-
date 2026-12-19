#!/usr/bin/env bash
# Build the combined training dataset p6all next to p6v3 (same drive), validate it, and pack it for upload.
#
#   p6all = p6v2 train scenes (seeds 0-199, copied) + every p6v3 scene (train 200-999, val, test_heldout; hard links)
#
# Real files, not symlinks: manifest.json hashes every file, and the manifest writer does not follow symlinked scene
# directories (a symlinked dataset gets a manifest with 0 files while both validators still pass). Hard links cost no
# space on the drive. p6v2's val and held-out scenes are left out: they used MetaDrive's solid-line termination.
#
#   bash scripts/p6_build_p6all.sh            # after scripts/p6_collect_p6v3.sh and scripts/p6_collect_p6v3_eval.sh
#   PACK=0 bash scripts/p6_build_p6all.sh     # skip the upload archive
set -euo pipefail

V2=${V2:-runs/p6/data/p6v2}
V3=$(readlink -f "${V3:-runs/p6/data/p6v3}")
ALL="$(dirname "$V3")/p6all"
LINK=${LINK:-runs/p6/data/p6all}
LOG=${LOG:-runs/p6/s3/logs/build_p6all.log}
PACK=${PACK:-1}

mkdir -p "$(dirname "$LOG")"
exec > >(tee -a "$LOG") 2>&1
echo "[$(date -u +%FT%TZ)] build $ALL"

# collection finished: the train manifest exists and the val / held-out collection wrote its done marker
[ -f "$V3/manifest.json" ] || { echo "error: $V3/manifest.json missing (train collection not finished)" >&2; exit 2; }
grep -q COLLECT_EVAL_DONE "${EVAL_LOG:-runs/p6/s3/run_eval.log}" 2>/dev/null \
  || { echo "error: val/held-out collection not finished (no COLLECT_EVAL_DONE)" >&2; exit 2; }
[ -e "$ALL" ] && { echo "error: $ALL exists; remove it first to rebuild" >&2; exit 2; }
mkdir -p "$ALL/scenes"

n2=0
for d in "$V2"/scenes/p6_train_*; do
  cp -a "$d" "$ALL/scenes/"
  n2=$((n2 + 1))
done
n3=0
for d in "$V3"/scenes/*; do
  cp -al "$d" "$ALL/scenes/"
  n3=$((n3 + 1))
done
echo "scenes: ${n2} from p6v2 (train), ${n3} from p6v3"
[ -L "$LINK" ] || ln -s "$ALL" "$LINK"

CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/p6_collect_metadrive.py --config configs/p6_metadrive.yaml \
  --manifest-only --out "$LINK"
CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/check_dataset.py "$LINK" --no-targets | tail -1
CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/check_p6_dataset.py "$LINK" | tail -1
CUDA_VISIBLE_DEVICES= .venv/bin/python - "$LINK" <<'EOF'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
m = json.loads((root / "manifest.json").read_text())
n_scenes = sum(1 for p in (root / "scenes").iterdir() if p.is_dir())
print(f"manifest: {m['file_count']} files, {m['total_bytes'] / 1e9:.2f} GB, {n_scenes} scenes")
if m["file_count"] < 10 * n_scenes:
    sys.exit("error: manifest lists too few files for the scene count (symlinked scenes?)")
EOF

if [ "$PACK" = "1" ]; then
  TAR="$(dirname "$ALL")/p6all.tar"
  echo "[$(date -u +%FT%TZ)] packing $TAR"
  tar -cf "$TAR" -C "$(dirname "$ALL")" p6all
  (cd "$(dirname "$TAR")" && sha256sum p6all.tar > p6all.tar.sha256)
  ls -l "$TAR"; cat "$TAR.sha256"
  # The pinned DINOv2-small snapshot for the GPU box's cache stage (--hf-cache {data}/../hf_cache): real files, no
  # symlinks; extract it next to p6all/ on the box. The code bundle refuses weight files by design.
  HF_SRC=${HF_SRC:-$HOME/.cache/huggingface/hub}
  HF_TAR="$(dirname "$ALL")/hf_cache.tar"
  tar -chf "$HF_TAR" -C "$HF_SRC" --exclude='*/blobs' --exclude='*/blobs/*' --exclude='*/.no_exist*' \
      --transform 's,^,hf_cache/,' models--facebook--dinov2-small
  (cd "$(dirname "$HF_TAR")" && sha256sum hf_cache.tar > hf_cache.tar.sha256)
  ls -l "$HF_TAR"; cat "$HF_TAR.sha256"
fi
echo "[$(date -u +%FT%TZ)] BUILD_DONE"
