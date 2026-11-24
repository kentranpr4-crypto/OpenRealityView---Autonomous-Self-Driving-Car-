> **SANITIZED COPY, not the original.** Derived from `runs/p3g0/gpu_bundle/ROLLBACK.md` (sha256 0978cb4b6dc8f21d40c9ed86ba06629bf87e48b3276c26cbfb03ce40778bf393, 4684 bytes). The only changes: the absolute repo path prefix was replaced by `<repo>` and the home prefix by `<home>`. Nothing else was edited.
>
> The original is listed in `BUNDLE_MANIFEST.sha256`, so it must not be edited in place. See `docs/release/EXCLUDED_ARTIFACTS.md`.

# ROLLBACK for the P3 GPU pilot

Use this to undo everything the pilot could have created, and to show that nothing else changed. Commands run from the
repo root (`<repo>`). Never run a command here that deletes a path outside the list.

## 0. What the pilot can create (the complete list)

| item | where | created by |
|---|---|---|
| approval file | `.local/gpu_approval.json` (untracked) | the user, by hand (`APPROVAL_TEMPLATE.json` is only a template) |
| token | shell environment variable `ORV_GPU_APPROVAL_TOKEN` | the user (never written to a file by this bundle) |
| run outputs | `runs/p3_pilot_<UTC>/` (one dir per launch) | `launch.sh` and the trainer |
| GPU venv | `~/.venvs/orv-p3-gpu/` (or `$ORV_GPU_PY`'s venv) | the user, per `REMOTE_RUNBOOK.md` |
| remote copies | the remote host (data, code, approval copy, outputs) | the user, per `REMOTE_RUNBOOK.md` |
| monitor output | inside each run dir (`gpu_monitor.csv`, `gpu_monitor_events.log`, `MONITOR_STOP.json`) | `launch.sh` |

Nothing else is written by the pilot. In particular, the pilot never writes `runs/p3g0/scenes/`, `runs/p26/`,
`runs/p25/`, `docs/`, `configs/`, `src/`, `.venv/`, or `.local/` (other than the approval file you create).

## 1. Stop anything running

```bash
# find the trainer and monitor (both are launched by launch.sh)
pgrep -af "openrealityview.training.train_bev|monitor_gpu.py"
# stop them (SIGTERM first; the trainer has no signal handler, so it stops at once; no record is written)
pkill -TERM -f "openrealityview.training.train_bev --config configs/p3_pilot.yaml" || true
pkill -TERM -f "monitor_gpu.py" || true
```

Check that the GPU is free (read-only query; the pilot host only):

```bash
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
```

## 2. Revoke the approval (the gate then refuses again)

```bash
rm -f .local/gpu_approval.json
unset ORV_GPU_APPROVAL_TOKEN
runs/p3g0/gpu_bundle/launch.sh --dry-run; echo "exit=$?"     # expected: exit 3 (approval file not found)
```

Also delete any copy of the approval file on a remote host (section 6).

## 3. Remove the run directories of this pilot only

Copy what you want to keep first (for example `checkpoints/best.pt` with its sidecar, `RUN_MANIFEST.json`,
`gpu_monitor.csv`). Then:

```bash
ls -d runs/p3_pilot_*                 # review the list before deleting
rm -rf runs/p3_pilot_<UTC>            # one named run dir at a time, after review
```

Do not delete `runs/p3g0/scenes/`, `runs/p3g0/splits/`, `runs/p26/`, `runs/p25/` or `docs/`.

## 4. Verify that nothing else changed

```bash
# (a) bundle files and the pinned inputs (config, data lock, split manifest, code tree files) match their hashes
( cd "$(pwd)" && sha256sum -c runs/p3g0/gpu_bundle/BUNDLE_MANIFEST.sha256 )
# (b) the pinned config hash is the one in the approval template (current value 8f6e263e...)
sha256sum configs/p3_pilot.yaml
# (c) the repo .venv is untouched: its package list fingerprint (read-only) matches the P3-G0 value
.venv/bin/pip freeze 2>/dev/null | sha256sum      # expected f32b04707c79bd5fbd3cf2439b571e72500939e53abfd7fe4181d57fa5fce326
# (d) the data lock still verifies
( cd runs/p3g0/scenes && sha256sum -c DATA_LOCK.sha256 --quiet && echo "data lock OK" )
# (e) no holdout directory was created
test ! -e runs/p3g0/scenes/holdout && echo "holdout absent"
```

Expected: (a) every line OK (`FAILED` on a bundle file means it was edited: restore or re-issue the manifest with a
new review), (b) 8f6e263e..., (c) f32b0470..., (d) and (e) as printed. A mismatch on any line is a finding to report.

## 5. Discard the GPU venv (never the repo `.venv`)

```bash
VENV="$HOME/.venvs/orv-p3-gpu"
test "$(readlink -f "$VENV")" != "$(readlink -f .venv)" && test -d "$VENV" && rm -rf "$VENV" && echo "GPU venv removed"
```

## 6. Remote host (if used)

1. Delete the approval copy and the token: `rm -f <remote repo>/.local/gpu_approval.json`; the token lives only in
   the shell environment, so close that shell.
2. Copy back the run dir(s) first (`REMOTE_RUNBOOK.md` section 6), verify the copy (sha256 list), and only then delete
   the remote repo copy, the remote GPU venv and the remote outputs.
3. Stop or destroy the instance through the provider's own console or CLI, and confirm in that console that no
   instance, disk or snapshot is left running (the cost table in `P3_GPU_APPROVAL.md` assumes this step).

## 7. Final state check

After sections 1-6: the approval file is absent, the token is unset, no `runs/p3_pilot_*` directory is left that you have
not reviewed, the GPU venv is gone, the bundle manifest verifies, and the `.venv` fingerprint matches.
