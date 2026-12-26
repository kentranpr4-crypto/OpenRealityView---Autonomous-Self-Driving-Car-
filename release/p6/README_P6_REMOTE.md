# OpenRealityView P6 closed-loop bundle (operator quick start)

Full runbook: `docs/P6_REMOTE_GPU_RUNBOOK.md` (read it before anything billed).

Status: DRAFT. Nothing in this bundle has been run on a rented GPU. Every GPU-hour cap in `run_plan.yaml` is an
ESTIMATE. The simulator has a `render_backend` option (`hardware` does not force llvmpipe), but it has NOT been run on a
hardware GL context. The stage `render_bench` measures the real six-camera rate on the box, and every rendered stage is
refused (exit 8) when its planned episodes x steps do not fit its cap at that measured rate.

1. Check the archive on your workstation, before extracting:
   `sha256sum -c OpenRealityView_P6_Closed.tar.gz.sha256`
2. Extract into an empty directory and enter it.
3. `bash run_p6.sh --dry-run`  (no GPU; prints the stage plan, caps, budget sum, rate gates and approval state)
4. Inside tmux: `bash run_p6.sh --approve`  (types the phrase; writes `approval/gpu_approval_<scope>.json`, mode 0600)
5. Inside tmux: `bash run_p6.sh --run --run-id <ID> [--data-dir DIR]`
6. After an interruption: `bash run_p6.sh --run --run-id <ID> --resume` (same run id; the budget pool is shared)

Stop conditions: any stage exit other than 0; `egl_selftest.json` with `hardware: false` (rendered stages refuse, exit
23); `render_bench.json` with `ok: false` (exit 23 or 24); a budget or rate-gate refusal (exit 8). Do not edit
`run_plan.yaml` or the configs on the box: that changes their sha256 and invalidates the approval.
