#!/usr/bin/env bash
# preflight.sh: checks that must pass before the P3 GPU pilot. It starts NO training and runs NO workload.
#
#   preflight.sh             full check, on the TARGET host (GPU queries and torch.cuda.is_available are included)
#   preflight.sh --no-gpu    only the checks that need no GPU (used by launch.sh --dry-run on any machine)
#
# Exit 0: every check passed. Exit 1: at least one check failed (each failure is printed as FAIL).
# Read-only: nothing is written except what the checks read. The approval token is never printed.
# NOTE (follow-up F2/F15): the trainer itself now verifies every data byte against DATA_LOCK.sha256 at run start
# (measured here: sha256sum -c of the lock, about 8.7 s for 320 MB). Resume requires the checkpoint sidecar
# (<checkpoint>.sha256.json; checked by the trainer, not here). Pilot checkpoints are written at epoch ends only.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
# shellcheck source=common.sh
source "$HERE/common.sh"
cd "$REPO" || exit 1

NO_GPU=0
case "${1:-}" in
  --no-gpu) NO_GPU=1 ;;
  "") ;;
  *) echo "usage: preflight.sh [--no-gpu]"; exit 1 ;;
esac

FAILS=0
PASSES=0
pass() { PASSES=$((PASSES + 1)); echo "PASS  $*"; }
fail() { FAILS=$((FAILS + 1)); echo "FAIL  $*"; }
warn() { echo "WARN  $*"; }

echo "== P3-G0 GPU pilot preflight ($( [ "$NO_GPU" = 1 ] && echo 'no-GPU checks' || echo 'FULL, target host' )) =="
echo "repo: $REPO"
echo "utc:  $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "loadavg: $(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null)"

# ---------------------------------------------------------------- python and venv
PY="${ORV_GPU_PY:-$DEFAULT_GPU_PY}"
if [ ! -x "$PY" ]; then
  if [ "$NO_GPU" = 1 ] && [ -x "$REPO/.venv/bin/python" ]; then
    PY="$REPO/.venv/bin/python"
    warn "GPU venv not found at $DEFAULT_GPU_PY; using the repo .venv READ-ONLY for the no-GPU checks only"
  else
    fail "python not found: $PY (create the GPU venv as in REMOTE_RUNBOOK.md; never use the repo .venv for GPU)"
    PY=""
  fi
fi
if [ -n "$PY" ]; then
  VENV_REAL="$(readlink -f "$PY")"
  if [ "$VENV_REAL" = "$(readlink -f "$REPO/.venv/bin/python")" ] && [ "$NO_GPU" = 0 ]; then
    fail "GPU python is the repo .venv (CPU-only torch, and the rollback rule forbids touching it): use a separate venv"
  else
    pass "python: $PY"
  fi
fi

# ---------------------------------------------------------------- versions (torch base version, no CUDA call)
if [ -n "$PY" ]; then
  VERS_OUT="$("$PY" - "$NO_GPU" <<'PYEOF' 2>&1
import json, sys
no_gpu = sys.argv[1] == "1"
import importlib.metadata as md
res = {"python": sys.version.split()[0]}
for name in ("numpy", "opencv-python-headless", "pydantic", "PyYAML", "pillow", "torch"):
    try:
        res[name] = md.version(name)
    except Exception:
        res[name] = None
try:
    import torch
    res["torch_cuda_build"] = torch.version.cuda          # attribute read: no CUDA context is created
    res["torch_import"] = "ok"
    if not no_gpu:
        res["cuda_is_available"] = bool(torch.cuda.is_available())   # FULL mode only; initialises the driver
except Exception as exc:  # pragma: no cover - reported as a failure below
    res["torch_import"] = "error: " + type(exc).__name__
print(json.dumps(res, sort_keys=True))
PYEOF
)"
  VERS_JSON="$(printf '%s\n' "$VERS_OUT" | tail -n 1)"
  check_vers() {
    "$PY" - "$VERS_JSON" <<'PYEOF'
import json, sys
v = json.loads(sys.argv[1])
pins = {"python": "3.10.12", "numpy": "2.2.6", "opencv-python-headless": "5.1.0.95", "pydantic": "2.14.4",
        "PyYAML": "6.0.4", "pillow": "12.3.0"}
bad = []
for k, want in pins.items():
    if v.get(k) != want:
        bad.append(f"{k}={v.get(k)} (pin {want})")
base = (v.get("torch") or "").split("+")[0]
if base != "2.14.1":
    bad.append(f"torch={v.get('torch')} (pin base 2.14.1)")
if v.get("torch_import") != "ok":
    bad.append(f"torch import: {v.get('torch_import')}")
if "cuda_is_available" in v and not v["cuda_is_available"]:
    bad.append("torch.cuda.is_available() is False")
print("; ".join(bad) if bad else "OK")
PYEOF
  }
  RES="$(check_vers)"
  if [ "$RES" = "OK" ]; then
    pass "versions match the pins (python 3.10.12, torch base 2.14.1, numpy 2.2.6, opencv-headless 5.1.0.95, pydantic 2.14.4, PyYAML 6.0.4, pillow 12.3.0)"
  else
    fail "versions: $RES"
  fi
  if [ "$NO_GPU" = 0 ]; then
    CUDA_BUILD="$("$PY" -c 'import json,sys; print(json.loads(sys.argv[1]).get("torch_cuda_build"))' "$VERS_JSON")"
    if [ "$CUDA_BUILD" = "None" ] || [ -z "$CUDA_BUILD" ]; then
      fail "torch is a CPU build (torch.version.cuda is None); install the CUDA build listed in requirements-gpu.lock.txt"
    else
      pass "torch CUDA build reported: $CUDA_BUILD (the exact wheel is TO_VERIFY in requirements-gpu.lock.txt)"
    fi
  fi
fi

# ---------------------------------------------------------------- GPU (FULL mode only; read-only nvidia-smi queries)
if [ "$NO_GPU" = 0 ]; then
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    fail "nvidia-smi not found on this host"
  else
    NGPU="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l)"
    if [ "$NGPU" = "1" ]; then pass "exactly one GPU visible to nvidia-smi"; else fail "nvidia-smi lists $NGPU GPUs (need exactly 1)"; fi
    MEMUSED="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ')"
    if [ -n "$MEMUSED" ] && [ "$MEMUSED" -le "$GPU_MEM_IDLE_MAX_MIB" ] 2>/dev/null; then
      pass "GPU memory used before launch: ${MEMUSED} MiB (<= ${GPU_MEM_IDLE_MAX_MIB})"
    else
      fail "GPU memory used before launch: '${MEMUSED}' MiB (> ${GPU_MEM_IDLE_MAX_MIB} or unreadable): another workload may be running"
    fi
    APPS="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | grep -v -i 'no running processes' | grep -v '^[[:space:]]*$')"
    if [ -z "$APPS" ]; then
      pass "no compute process on the GPU (nvidia-smi --query-compute-apps is empty)"
    else
      fail "other compute process(es) on the GPU: $(printf '%s' "$APPS" | tr '\n' ';')"
    fi
  fi
  if [ -z "${CUDA_VISIBLE_DEVICES+x}" ] || [ "${CUDA_VISIBLE_DEVICES}" != "" ]; then
    pass "CUDA_VISIBLE_DEVICES is not empty (unset or set to the GPU index)"
  else
    fail "CUDA_VISIBLE_DEVICES is empty: the trainer would refuse (exit 5). Unset it or set it to 0."
  fi
fi

# ---------------------------------------------------------------- data, manifest, config, code
check_sha() {  # $1 label, $2 file, $3 pin
  local got
  got="$(sha256sum "$2" 2>/dev/null | cut -d' ' -f1)"
  if [ "$got" = "$3" ]; then pass "$1 sha256 matches pin"; else fail "$1 sha256 $got != pin $3 ($2)"; fi
}
check_sha "config $PIN_CONFIG_REL" "$REPO/$PIN_CONFIG_REL" "$PIN_CONFIG_SHA256"
check_sha "split manifest $PIN_SPLIT_MANIFEST_REL" "$REPO/$PIN_SPLIT_MANIFEST_REL" "$PIN_SPLIT_MANIFEST_SHA256"
check_sha "data lock $PIN_DATA_LOCK_REL" "$REPO/$PIN_DATA_LOCK_REL" "$PIN_DATA_LOCK_SHA256"
check_sha "data lock record $PIN_DATA_LOCK_RECORD_REL" "$REPO/$PIN_DATA_LOCK_RECORD_REL" "$PIN_DATA_LOCK_RECORD_SHA256"

if (cd "$REPO/runs/p3g0/scenes" && sha256sum -c DATA_LOCK.sha256 --quiet >/dev/null 2>&1); then
  pass "data verified against DATA_LOCK.sha256 (13,378 files; sha256sum -c)"
else
  fail "data does NOT verify against DATA_LOCK.sha256 (run: cd runs/p3g0/scenes && sha256sum -c DATA_LOCK.sha256)"
fi

if [ -e "$REPO/runs/p3g0/scenes/holdout" ]; then
  fail "holdout directory exists (runs/p3g0/scenes/holdout). The holdout must not exist before its single final evaluation."
else
  pass "holdout directory absent (runs/p3g0/scenes/holdout)"
fi

if [ -n "$PY" ]; then
  CODE_SHA="$("$PY" -c 'import sys; sys.path.insert(0, "src"); from openrealityview.training.p3_repro import code_tree_sha256; print(code_tree_sha256()["sha256"])' 2>/dev/null)"
  if [ "$CODE_SHA" = "$PIN_CODE_TREE_SHA256" ]; then
    pass "code tree (src/openrealityview, 61 files) matches the pin"
  else
    fail "code tree sha256 ${CODE_SHA:-<unavailable>} != pin $PIN_CODE_TREE_SHA256 (code changed since the pin: re-pin and re-approve)"
  fi
fi

if (cd "$REPO" && sha256sum -c --quiet "$BUNDLE_REL/BUNDLE_MANIFEST.sha256" >/dev/null 2>&1); then
  pass "bundle files match BUNDLE_MANIFEST.sha256"
else
  fail "bundle or pinned file changed since BUNDLE_MANIFEST.sha256 was written"
fi

# ---------------------------------------------------------------- approval file (content only; the token is never printed)
APPROVAL="${ORV_GPU_APPROVAL_FILE:-$REPO/$APPROVAL_REL}"   # same override as the gate
if [ -f "$APPROVAL" ]; then
  APPROVAL_CHECK="$("$PY" -c '
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
problems = []
if d.get("config_sha256") != sys.argv[2]:
    problems.append("config_sha256 differs from the current config")
if d.get("scope") != "train_bev":
    problems.append("scope is not train_bev")
try:
    if not float(d.get("max_gpu_hours", 0)) > 0:
        problems.append("max_gpu_hours must be > 0")
except (TypeError, ValueError):
    problems.append("max_gpu_hours not a number")
if len(str(d.get("token", ""))) < 16 or "<" in str(d.get("token", "")):
    problems.append("token missing, shorter than 16 characters, or a placeholder")
print("; ".join(problems) if problems else "OK")
' "$APPROVAL" "$PIN_CONFIG_SHA256" 2>&1)"
  if [ "$APPROVAL_CHECK" = "OK" ]; then
    pass "approval file $APPROVAL_REL: config hash, scope, hours and token shape are valid (token value not shown)"
  else
    fail "approval file $APPROVAL_REL: $APPROVAL_CHECK"
  fi
else
  if [ "$NO_GPU" = 1 ]; then
    warn "approval file $APPROVAL_REL absent (launch.sh gate will refuse; expected for a dry run)"
  else
    fail "approval file $APPROVAL_REL absent: a real launch needs the approval (docs/P3_GPU_APPROVAL.md section 6)"
  fi
fi

# ---------------------------------------------------------------- disk
FREE_KB="$(df -Pk "$REPO" | awk 'NR==2 {print $4}')"
FREE_GB="$(LC_ALL=C awk -v k="$FREE_KB" 'BEGIN {printf "%.1f", k/1048576}')"
if LC_ALL=C awk -v g="$FREE_GB" -v m="$MIN_FREE_GB" 'BEGIN {exit !(g >= m)}'; then
  pass "free disk ${FREE_GB} GB on the repo volume (>= ${MIN_FREE_GB} GB; run output ESTIMATE 7.3 MB)"
else
  fail "free disk ${FREE_GB} GB < ${MIN_FREE_GB} GB"
fi

echo "----"
if [ "$FAILS" -eq 0 ]; then
  echo "PREFLIGHT RESULT: PASS ($PASSES checks passed, 0 failed)"
  exit 0
fi
echo "PREFLIGHT RESULT: FAIL ($PASSES passed, $FAILS failed). Nothing was started."
exit 1
