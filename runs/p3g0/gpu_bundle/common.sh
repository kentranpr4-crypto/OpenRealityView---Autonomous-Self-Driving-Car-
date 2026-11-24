# common.sh: pinned values for the P3-G0 GPU pilot bundle. Sourced by preflight.sh and launch.sh. No side effects.
# Every hash here was computed on 2026-11-23 from the files named in the comment. If a pinned file changes, the
# pin changes, and the approval must be re-issued (docs/P3_GPU_APPROVAL.md section 6).

# Config and data pins (sha256)
PIN_CONFIG_REL="configs/p3_pilot.yaml"
PIN_CONFIG_SHA256="8f6e263e3954f34638826ff0b684571da773b3065723ba5fa9f81524da4e47ad"   # configs/p3_pilot.yaml
PIN_SPLIT_MANIFEST_REL="runs/p3g0/splits/P3_SPLIT_MANIFEST.json"
PIN_SPLIT_MANIFEST_SHA256="d2d1c3a2661827b2362a409e241a1afbc8c93a94b522227d78b740cf42ec23da"
PIN_DATA_LOCK_REL="runs/p3g0/scenes/DATA_LOCK.sha256"
PIN_DATA_LOCK_SHA256="4d96c25c5ff86ab3c09bf7892cf00a2b2efef1b60e1c7d40937d0a2366796d14"
PIN_DATA_LOCK_RECORD_REL="runs/p3g0/splits/P3_DATA_LOCK_RECORD.json"
PIN_DATA_LOCK_RECORD_SHA256="3aee087207a8ba4a8b60540fba1a9556a9ce2f8fcbf6cdeb32a686349a2c65d9"
PIN_CODE_TREE_SHA256="3238f5bd370f8d9346cad1b225779860d9c3d196dd061a9eb32dca9abaa53bb1"  # p3_repro.code_tree_sha256, 61 files; re-pinned after P3-G0 follow-up 2 (checkpoint sidecar, weights_only, data verify, masked-loss where, cpu-smoke CUDA guard)

# Software pins (from the repo .venv, read-only, 2026-11-23). torch CUDA build: TO_VERIFY (see requirements-gpu.lock.txt)
PIN_PYTHON="3.10.12"
PIN_TORCH_BASE="2.14.1"
PIN_NUMPY="2.2.6"
PIN_OPENCV_HEADLESS="5.1.0.95"
PIN_PYDANTIC="2.14.4"
PIN_PYYAML="6.0.4"
PIN_PILLOW="12.3.0"

# Operating limits (the config budget and the approval file set the real ones)
MIN_FREE_GB=2                     # ESTIMATE: run output is about 7.3 MB; 2 GB is a generous floor for logs and scratch
GPU_MEM_IDLE_MAX_MIB=200         # ASSUMPTION: an idle RTX 3050 showed 14 MiB used (docs/RUN_APPROVAL.md section 2)
MONITOR_MEM_CAP_MIB=3584         # 3.5 GiB, the config's max_vram_gb, applied to nvidia-smi memory.used (includes CUDA context)

# Paths
BUNDLE_REL="runs/p3g0/gpu_bundle"
APPROVAL_REL=".local/gpu_approval.json"
DEFAULT_GPU_PY="${HOME}/.venvs/orv-p3-gpu/bin/python"   # separate venv, never the repo .venv
