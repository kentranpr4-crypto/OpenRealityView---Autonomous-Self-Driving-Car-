# P6 remote GPU runbook (closed-loop bundle): operator steps

STATUS: DRAFT. Nothing here has been run on a rented GPU. No archive has been uploaded. Every GPU-hour cap is an ESTIMATE
(`release/p6/run_plan.yaml`) unless a render rate has been measured on the box (`render_bench.json`). Read section 0
before anything billed.

## 0. Stop first: known blockers (verified on the workstation)

1. **The hardware render path has never run.** The simulator now has a `render_backend` option (`P6EnvConfig`,
   `openrealityview.sim.gl_backend`): `software` forces Mesa llvmpipe (every P6 dataset so far), `hardware` sets no
   software-forcing variable. The hardware branch was NOT run on this host (the workstation's Intel iGPU and an NVIDIA
   box are both untested). Until it is measured, the rendered stages are unverified. **Owner: sim peer (P6-A2) for the
   path; the box needs a real run.**
2. **Hardware is proven per run, not assumed.** `egl_selftest` (stage `egl_selftest`, `--render-backend hardware`) exits
   23 on a software renderer, or when the simulator has no hardware option. `render_bench` (stage `render_bench`) renders
   the six cameras of the real env on held-out maps and exits 23 if the env reports llvmpipe/softpipe. The eval
   harness stops the run (exit 23) if an episode's renderer is software while `--render-backend hardware` was asked.
   Override only with a new approval and `allow_software_render: true` in the plan.
3. **Measured rate gate.** A rendered stage with a `rate_gate` (`eval_bc_test`, `eval_wm_test`, and `collect_*` if
   enabled) starts only if its planned work fits its cap at the rate `render_bench.json` measured:
   `minutes = episodes x (reset_s + max_steps x (1/steps_per_s + policy_ms/1000)) / 60 <= cap_min`. Otherwise exit 8,
   nothing started. A missing or non-hardware bench also refuses (fail closed).
4. **Dataset: two paths, by user decision.** (a) Upload a validated P6 dataset and run `data_verify`; or (b) enable the
   `collect_*` stages. Path (b) needs a collector that accepts `--render-backend` (`scripts/p6_collect_metadrive.py`
   does not yet; a sim/data-owner change). Collection under software GL is not affordable (section 6).
5. **Pending user decisions** (not made here): whether the rented box's GPU is usable by MetaDrive EGL; which encoder
   (`dinov2` or `vjepa2`) the project uses; the training step budget (the `--max-minutes` caps are upper bounds, because
   `train.steps` is the config default); the GPU profiles `gpu_main`, `abl_frozen`, `abl_none` are UNTUNED.

## 1. Verify the archive (workstation, before extraction)

```
sha256sum -c OpenRealityView_P6_Closed.tar.gz.sha256
```
The external `.sha256` is the trust root. The manifest inside the archive is only an integrity check.

## 2. Extract and check (on the box, in tmux)

```
mkdir -p ~/p6 && cd ~/p6 && tar -xzf OpenRealityView_P6_Closed.tar.gz --strip-components=1
bash verify_p6_bundle.sh                 # manifest: every shipped file, no unlisted files (exit 20 on failure)
bash run_p6.sh --dry-run                 # NO GPU, NO nvidia-smi: stage plan, caps, budget sum, rate gates, approval state
```
Expected dry-run tail: `budget sum ... = X GPU-h`, `plan fits the effective cap: YES`, then the rate-gate lines. The
approval lines read `MISSING` until step 3.

## 3. Approve (typed phrase, once per plan)

```
tmux new -s p6    # (or attach)
bash run_p6.sh --approve
```
Type exactly the phrase shown (`APPROVE <12 hex of run_plan sha256> GPU <cap>h`). This writes one file per scope,
`approval/gpu_approval_<scope>.json` (mode 0600, never overwritten), all with the same token. Each scope's file is bound
to the sha256 of its first enabled stage's config: `run_plan.yaml` (p6_setup), `configs/p6_eval.yaml` (p6_eval),
`configs/p6_worldmodel.yaml` (p6_cache, p6_train). Changing one of those files needs a NEW approval. Renewal = move the
old `approval/` files aside on purpose, then approve again.

**Known gap:** the gate does not bind `configs/p6_metadrive.yaml` (the simulator env and the seed splits used by the
eval) or the checkpoint files. They are covered only by the bundle manifest (step 2) and by the per-episode
`env_config_hash` in the outputs. Do not edit them on the box.

## 4. Run

```
bash run_p6.sh --run --run-id <ID> [--data-dir <DIR>]
```
Stages run in plan order: `verify_bundle`, `gpu_preflight` (verify_gpu.sh), `env_setup` (setup_env.sh, pinned torch),
`sim_setup` (MetaDrive `--no-deps`), `egl_selftest` (hardware request), `render_bench` (measures the six-camera rate),
`data_verify`, `cache_dinov2`, the four training stages, the reference evaluations (expert, random, constant: physics
only, CPU), then `eval_bc_test` and `eval_wm_test` (rendered, rate-gated).

Each stage runs as `timeout --kill-after=60s <cap>s <command>`. Before a stage starts, the runner:
* checks every scope's approval through the ORV gate (`openrealityview.training.gate`, unchanged);
* reserves cap + 1 min in the pool `runs/p6/budget/pool_<approval12>.json` (refuses if it does not fit: exit 8);
* refuses a rendered stage unless the EGL self-test reports hardware (exit 23);
* refuses a rate-gated stage unless `render_bench.json` (this run's directory) shows that its planned work fits its cap
  (exit 8).

Outputs: `runs/p6/<ID>/` (`logs/<stage>.log`, `stages_done.json`, `preflight.json`, `egl_selftest.json`,
`render_bench.json`, `eval_*/episodes/*.json`, `eval_*/summary.json`). Episode JSONs carry `render_backend`,
`gl_renderer` (what the GL context reported after the first reset) and `renderer_mismatch`.

Progress: each evaluation stage logs one line after every reset (`reset done in N s`) and one per control step
(`sim_ms`, `policy_ms`). A stall shows where it is: no reset line means the reset hangs; reset lines with no step
lines means the first step hangs. Stop and report rather than retry (see section 7).

## 5. Resume after an interruption

```
bash run_p6.sh --run --run-id <ID> --resume
```
Finished stages are skipped. Episodes that already have a JSON are skipped (same run key; the run key includes the
render backend). A stage that was running when the process died keeps its full reservation charged (CRASHED,
conservative). A fresh `--run-id` under the same approval uses the SAME pool: it does not get a fresh budget.

## 6. Budget rules

* The cap is `min(run_plan cap_gpu_h = 20.0, approval max_gpu_hours)`. Nothing can raise it.
* Billing is wall time of the rented instance. Stage caps cover stage wall time only. **Instance boot, uploads,
  downloads and idle time between stages are not in the pool. Budget them separately.**
* Every cap is labelled ESTIMATE:, UNMEASURED: or MEASURED: in `run_plan.yaml`; the loader refuses an unlabelled cap.
* **The rate gate.** The planned work of a rated stage is `episodes x max_steps` control steps (worst case: every
  episode runs to `max_steps`), plus one reset per episode, plus `policy_ms_per_step_est` per step (an ESTIMATE). The
  reset and step rates come from `render_bench.json`. Example, with the plan's numbers (`eval_bc_test`: 100 episodes,
  200 steps, 30 ms policy, cap 120 min; reset 20 s):

  | measured steps/s | minutes needed | result |
  |---|---|---|
  | 2 | about 210 | refused (exit 8) |
  | 3 | about 154 | refused (exit 8) |
  | 5 | about 110 | runs |

  These rows are arithmetic on hypothetical rates. No rate has been measured.
* The plan's total reserved budget is 565 min (9.42 GPU-h) of the 20 GPU-h cap, with collection disabled.
* The collection stages (`collect_*`) are disabled by default and rate-gated. Enable them only with hardware EGL, a
  collector that accepts `--render-backend`, and a measured rate. Under software GL, one 500-scene train collection is
  estimated at 100 to 280 GPU-h. Do not enable them otherwise.

## 7. Stop conditions (stop the run, do not retry blindly)

| Exit | Meaning | Action |
|---|---|---|
| 2 | usage, or a hardware render request the simulator cannot honour | read the message; nothing ran |
| 3 | approval missing, refused or phrase mismatch | run `--approve` again or fix the approval files; nothing ran |
| 8 | budget refused, pool locked, or the rate gate refused a stage | read the message; a lock means another runner may be alive: check `ps`, then remove the lock yourself. A rate-gate refusal means the box is too slow for that stage's cap: decide (new approval with a larger cap, or fewer episodes), do not retry |
| 20 | bundle integrity failed | re-extract from a verified archive |
| 21 | hardware preflight failed | fix the GPU/driver; do not use `--allow-busy-gpu` silently |
| 22 | environment failed | read `setup/setup_env.log`; index availability is UNVERIFIED |
| 23 | software renderer, simulator without the hardware option, or software-forced simulator | rendered stages cannot run; see section 0 |
| 24 | a probe or the render bench itself failed | read `render_bench.json` and the log; stop |
| 124 | a stage hit its timeout | inspect its log; `--resume` after deciding the cap is right |
| other | stage failure | read `logs/<stage>.log`; stop |

Also stop when: `nvidia-smi` shows a busy GPU before the run; the remaining pool is below the next stage's cap; any
rendered episode shows `error` in `summary.json` for most seeds (suspect the renderer, not the policy).

## 8. Collect outputs

On the box: `runs/p6/<ID>/` (the summaries, the per-episode JSONs, the logs). Copy it back over a secured channel. Before
copying, scan it for the approval token (`python3 -c` reading `approval/gpu_approval_*.json`, then grep for the value; do
NOT print the token). Do not copy `approval/` or `.local/`. Destroy the instance when done and record the instance id
and the hours billed in `runs/p6/` notes.

## 9. Not verified (honest list)

* No rented GPU was used. The hardware render path (`render_backend=hardware`) has not run on any GL context. NVIDIA
  EGL on the rented image is unverified.
* `setup_env.sh` torch index availability for `torch==2.14.1` is unverified (the P3 release recorded the same gap).
* The GPU-minute caps are estimates. The rendering rate on hardware EGL and the reset cost are unmeasured. `render_bench`
  is the first measurement and it runs only on the box.
* `gpu_main`, `abl_frozen`, `abl_none` are UNTUNED profiles (`configs/p6_worldmodel.yaml`). Their `lambda_sigreg` is from
  the CPU stub protocol. The step budget is the config default (1000 steps), so the `--max-minutes` caps are not the
  binding limit, and the ablation caps (25 min) differ from the main caps (60 min). Equal step counts are not guaranteed.
* The approval gate does not bind `configs/p6_metadrive.yaml` or the checkpoint files (section 3).
* The encoder choice (`dinov2`) is a default, not a decision.
* Every number in this runbook is from the workstation's software-GL measurements or is an estimate. No GPU-hour figure
  here is a measurement.
