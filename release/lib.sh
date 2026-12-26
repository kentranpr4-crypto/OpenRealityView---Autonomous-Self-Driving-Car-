#!/usr/bin/env bash
# lib.sh: shared helpers for the P3 release scripts. SOURCED, never executed. No secrets are handled here.
# Expects ROOT (release root) to be set by the caller.

log() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }
warn() { printf '%s WARN %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >&2; }
fail_msg() { printf '%s FAIL %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >&2; }

# Base interpreter for stdlib-only work (venv creation, env_check). ORV_BASE_PYTHON overrides. Prints the path, or
# nothing if no interpreter >= 3.10 is found. Never uses sudo or a system package manager.
find_base_python() {
  local cand
  if [ -n "${ORV_BASE_PYTHON:-}" ]; then
    cand="$ORV_BASE_PYTHON"
    if "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
      printf '%s\n' "$cand"
    fi
    return 0
  fi
  for cand in python3.12 python3.11 python3.10 python3; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
      command -v "$cand"
      return 0
    fi
  done
  return 0
}

# Run a stdlib-only release module with the release src on the path.
rel_py() { PYTHONNOUSERSITE=1 PYTHONPATH="$ROOT/src" "$@"; }

utc_stamp() { date -u +%Y%m%dT%H%M%SZ; }

# record_gpu_identity PREFLIGHT_JSON CUDA_INDEX  (P3-G2-FIX D5)
# Read-only nvidia-smi query of the row whose index equals the preflight-selected index (CUDA_DEVICE_ORDER=PCI_BUS_ID,
# so nvidia-smi index == CUDA index). Adds gpu.uuid, gpu.pci_bus_id and gpu.name_matches_nvidia_smi_row to
# preflight.json, and prints a loud WARNING when the GPU name does not contain "4090" (the target is an RTX 4090; the
# code is not 4090-specific, so this is a warning, never a refusal). Returns 1 when the row cannot be read.
record_gpu_identity() {
  local pf="$1" idx="$2" row base
  row="$(nvidia-smi --query-gpu=index,uuid,pci.bus_id,name --format=csv,noheader,nounits 2>/dev/null \
    | awk -F', ' -v i="$idx" '$1 == i {print; exit}')"
  [ -n "$row" ] || return 1
  base="$(find_base_python)"
  [ -n "$base" ] || base=python3
  "$base" - "$pf" "$row" <<'PY'
import json, sys
path, row = sys.argv[1], sys.argv[2]
parts = [p.strip() for p in row.split(",", 3)]
if len(parts) != 4:
    sys.exit(1)
index, uuid, pci, name = parts
with open(path, encoding="utf-8") as fh:
    data = json.load(fh)
gpu = data.setdefault("gpu", {})
recorded = gpu.get("name")
gpu["uuid"] = uuid
gpu["pci_bus_id"] = pci
gpu["identity_source"] = "nvidia-smi --query-gpu index,uuid,pci.bus_id,name at launch (CUDA_DEVICE_ORDER=PCI_BUS_ID)"
gpu["name_matches_nvidia_smi_row"] = (recorded == name)
is_4090 = "4090" in name
gpu["target_rtx_4090"] = is_4090
if not is_4090:
    warn = ("GPU name %r does not contain 4090. The release targets an RTX 4090 but is not 4090-specific: "
            "training proceeds on this GPU and the finding is recorded." % name)
    data.setdefault("warnings", []).append(warn)
    bar = "!" * 78
    print(bar)
    print("WARNING: " + warn)
    print(bar)
with open(path, "w", encoding="utf-8") as fh:
    json.dump(data, fh, indent=2, sort_keys=True)
    fh.write("\n")
print("GPU identity recorded in preflight.json: index %s, name %r, uuid %s" % (index, name, uuid))
PY
}
