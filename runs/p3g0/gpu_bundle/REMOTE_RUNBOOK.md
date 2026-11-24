# REMOTE runbook: P3 GPU pilot on a remote GPU host (preferred over the 4 GB laptop)

Status: PROCEDURE only. **No remote host has been chosen, rented or contacted.** The P3-G0 peer does not run any of
these steps. The user chooses the provider, the host and the price, and runs them. No credentials, tokens, keys or
account identifiers are written in this file or in the bundle. Placeholders are in `<ANGLE_BRACKETS>`.

Labels: the remote GPU speed and price are ASSUMPTIONS (`runs/p3g0/resource/pilot_derived_estimates.json`, `assumptions`);
verify both before use.

## 0. Preconditions (all must hold before step 1)

* Approval issued: `.local/gpu_approval.json` exists locally, with the config sha256 of the config you will run.
* The local tree passes `runs/p3g0/gpu_bundle/launch.sh --dry-run` (exit 0 when approved; exit 3 before approval).
* The local `BUNDLE_MANIFEST.sha256` verifies (`sha256sum -c runs/p3g0/gpu_bundle/BUNDLE_MANIFEST.sha256`).
* The provider's instance is created by you, with: Linux, one NVIDIA GPU, a driver that supports the CUDA build you pick
  (driver 595.99.02 is the laptop driver, shown for reference only), Python 3.10.12 available (or a way to install it).
* Budget: `max_gpu_hours` in the approval (0.5 proposed). Set an instance auto-stop of 45 minutes as a guard
  (ASSUMPTION: provider feature; verify it exists).

## 1. Choose the host and record it (not done)

Record: provider, GPU model, driver version, CUDA version, price per hour (from the provider's own page, dated), and the
billing unit (per second, per minute or per hour). Put the record in `docs/P3_GPU_APPROVAL.md` section 5 (the cost table)
before you approve. **Price figures in this bundle are ASSUMPTIONS, not quotes.**

## 2. Copy the code, configs, data and bundle (what to include and exclude)

Run from the local repo root. Include only what the pilot reads.

```bash
REMOTE="<user>@<host>"                      # provided by you; not stored in any file
RDIR="<remote repo dir>"                    # e.g. /home/<user>/OpenRealityView
ssh "$REMOTE" "mkdir -p $RDIR"
rsync -a --relative \
  configs/p3_pilot.yaml \
  src/openrealityview \
  runs/p3g0/scenes/DATA_LOCK.sha256 \
  runs/p3g0/scenes/train \
  runs/p3g0/scenes/val \
  runs/p3g0/splits/P3_SPLIT_MANIFEST.json runs/p3g0/splits/P3_SPLIT_MANIFEST.sha256 \
  runs/p3g0/splits/P3_DATA_LOCK_RECORD.json \
  runs/p3g0/gpu_bundle \
  "$REMOTE:$RDIR/"
```

Excluded on purpose: `.venv/` (repo venv), `.local/` (the approval and `p3_holdout_token.txt` stay local), every other
`runs/` path (including `runs/p26/`, `runs/p25/`, `runs/p3g0/cpu_smoke/`), `docs/`, `tests/`, `frontend/`, `scripts/`.
**`runs/p3g0/scenes/holdout` must not exist locally or remotely** (preflight checks it).

The approval file is copied separately, by you, through a channel you trust, only if the launch is to run remotely:

```bash
scp .local/gpu_approval.json "$REMOTE:$RDIR/.local/gpu_approval.json"    # the file contains the token: do not paste it anywhere
```

Remove it again after the run (ROLLBACK section 6). Never commit or paste it.

## 3. Create the GPU venv on the remote host (pins; TO_VERIFY items are approval items)

On the remote host, not in the repo `.venv`:

```bash
python3.10 --version                        # must print Python 3.10.12 (pin); otherwise install 3.10.12 first
python3.10 -m venv ~/.venvs/orv-p3-gpu
# edit a copy of requirements-gpu.lock.txt: resolve the TO_VERIFY lines (CUDA index and torch +cuXXX local version)
~/.venvs/orv-p3-gpu/bin/pip install -r "$RDIR/runs/p3g0/gpu_bundle/requirements-gpu.lock.txt"
```

Do not install until the TO_VERIFY lines are resolved and the download size is approved (P3_GPU_APPROVAL section 4).

## 4. Verify the copy and the pins on the remote host

```bash
cd "$RDIR"
sha256sum -c runs/p3g0/gpu_bundle/BUNDLE_MANIFEST.sha256        # bundle + pinned config, data lock, manifest, code files
( cd runs/p3g0/scenes && sha256sum -c DATA_LOCK.sha256 --quiet && echo "DATA LOCK OK" )   # the data on the remote
ORV_GPU_PY="$HOME/.venvs/orv-p3-gpu/bin/python" runs/p3g0/gpu_bundle/preflight.sh          # full preflight (GPU queries)
```

`preflight.sh` must print `PREFLIGHT RESULT: PASS` before step 5. It also checks the code-tree hash, the holdout
absence, the GPU is alone (no compute process), free disk, and the approval shape. It starts nothing.

## 5. Launch (one command), monitor, and watch

Data and resume checks in the trainer (follow-up F2, F15): at run start every data byte is verified against `DATA_LOCK.sha256` (measured on the lock here: about 8.7 s for 320 MB with `sha256sum -c`), so a corrupted remote copy stops the run before training. Pilot checkpoints are written at epoch ends only, so a preemption loses up to one epoch (51 optimizer steps). A resume (`launch.sh --resume <last.pt>`) requires `last.pt.sha256.json` next to the checkpoint; copy it with the checkpoint.


```bash
cd "$RDIR"
read -r -s -p "approval token: " ORV_GPU_APPROVAL_TOKEN && echo && export ORV_GPU_APPROVAL_TOKEN   # typed by you
export ORV_GPU_PY="$HOME/.venvs/orv-p3-gpu/bin/python"
runs/p3g0/gpu_bundle/launch.sh                  # gate, token rule, preflight, trainer, monitor, tee'd logs
```

`launch.sh` creates `runs/p3_pilot_<UTC>/` with `trainer_stdout.log`, `gpu_monitor.csv`, `gpu_monitor_events.log`,
`LAUNCH_RECORD.txt` and, at the end, `LAUNCH_EXIT_CODE.txt`. Watch the events log and `nvidia-smi` (read-only) during the
run. A monitor kill is described in `OOM_RECOVERY.md` section 6.

Do not start a second launch while the first is running. The monitor is not a substitute for watching the run.

## 6. Copy back, verify, and clean up

```bash
RUN="runs/p3_pilot_<UTC>"                        # the directory launch.sh printed
# on the remote host, make a hash list of the outputs
ssh "$REMOTE" "cd $RDIR && find $RUN -type f -exec sha256sum {} + | sort -k2" > "remote_${RUN##*/}.sha256"
# copy back to the local repo (outputs only)
rsync -a "$REMOTE:$RDIR/$RUN/" "$RUN/"
# verify the local copy against the remote list (both lists use repo-relative paths)
find "$RUN" -type f -exec sha256sum {} + | sort -k2 > "local_${RUN##*/}.sha256"
diff <(sort -k2 "remote_${RUN##*/}.sha256") <(sort -k2 "local_${RUN##*/}.sha256") && echo "COPY VERIFIED"
```

Then, on the remote host: remove the token from the shell, delete `.local/gpu_approval.json`, the remote run dir after
verification, `~/.venvs/orv-p3-gpu`, and the repo copy; then stop the instance (ROLLBACK section 6). Keep the local
copies of `runs/p3_pilot_*` as the record.

## 7. What to report back to the Lead

The run directory name, the trainer exit code, `RUN_MANIFEST.json` status and stop_reason, `OOM_RECORD.json` or
`FAILURE_RECORD.json` or `STOP_RECORD.json` if present, the measured wall time, the GPU name from `LAUNCH_RECORD.txt`,
and the `gpu_monitor.csv` peak `mem_used_mib`. No checkpoints are judged here: evaluation is a separate step under the
protocol.
