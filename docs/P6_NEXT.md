# P6: where it stopped and how to continue (2026-12-18)

Branch `feat/p6-jepa-world-model`. Nothing is committed. The pre-existing uncommitted P3 edits on this branch are the user's work and were left alone.

## Verified state (re-checked on 2026-12-18)

| Item | State | Evidence |
|---|---|---|
| Dataset `runs/p6/data/p6v2` | 230 scenes (200 train, 20 val, 10 test_heldout), 2.6 GB on disk | `runs/p6/s2a/dataset_stats.json` |
| Renderer | Mesa Intel(R) Graphics (ADL GT2) for all 230 scenes, checked by `--require-renderer-regex Intel` | `dataset_stats.json` (`gl_renderer_counts`) |
| Validators | `check_dataset.py` PASS, `check_p6_dataset.py` PASS (0 errors, 0 warnings) | `runs/p6/s2a/logs/check_*_p6v2.log` |
| Leak tests on p6v2 | 32 passed | `runs/p6/s2a/logs/leak_tests.log` |
| Planted-leak self-check | A planted oracle import + target path in `worldmodel/planner.py` fails 4 tests in `test_p6_wm_no_oracle_leak.py`; the same plant in `closed_loop/policies.py` fails 2 tests in `test_p6_eval_policies.py`. Both files restored byte-identical (sha256 checked); clean reruns pass | this session |
| DINOv2-small feature cache | **Incomplete**: 57 of 230 scenes in `runs/p6/cache/dinov2_p6v2` (about 0.7 scene/min on CPU, 6 threads). No `cache_manifest.json` yet | directory listing |
| Cache resume | `scripts/p6_cache_features.py --resume` reuses finished per-scene `.npz` files (written atomically) | `tests/test_p6_cache_resume.py` (3 tests) |
| Reality View world-model tab | Works in the browser on the smoke trace; labels show `NEURAL_UNTRAINED` / `CPU_SMOKE_PLUMBING_ONLY` as intended. `scripts/run_demo.py --wm-trace <dir>` serves it | this session; `tests/test_p6_viz_*.py` + planner override: 81 passed; `npm run build` OK |
| Training | **NOT RUN** on real features. CPU training time per run is **not measured** yet | |
| GPU | Not used. Bundle not launched. The bundle plan (10.58 GPU-h) and the spec table (18.3 GPU-h) are **not yet reconciled** | `docs/P6_SPEC.md` section 7 |

## 2026-12-19 update

* Root cause of the weak expert: MetaDrive's `on_continuous_line_done` (episode ends on a solid-line touch). Turned off in `configs/p6_metadrive.yaml`; train seeds extended to 0-999.
* Pilot, p6v3, 20 episodes (seeds 200-219, sigma 0.2, Intel iGPU): 19 reached max_steps, 1 out_of_road, 0 collisions; 15.5 MB and about 25 s per episode (with the CPU cache job running at the same time).
* `scripts/p6_collect_p6v3.sh` collects the remaining 780 episodes with a disk guard. **Blocked on disk space**: it needs about 17 GB (data plus cache), and about 12.8 GB is free.

## Resume here (paused 2026-12-19 23:50; packing DONE, upload pending)

* Packed and verified on the external drive (22:46): `p6all.tar` 10.6 GB (sha256 a541ec16...), `hf_cache.tar` 88 MB
  (9baedaf5...); bundle `runs/p6/bundle/OpenRealityView_P6_Closed.tar.gz` (1abfcc43..., sha256 -c OK).
* Upload to vast.ai instance 66808258 (mainland China, 156.229.167.217:30367) was far too slow: ping ~226 ms, total
  upload ~1.8 Mbit/s over Wi-Fi (about 13-50 h for 10.6 GB); the host side has 3.5 Gbps, so the Vietnam -> mainland
  China route is the bottleneck. rsync stopped by the user's decision; resumable with the same `rsync -avP --partial`.
* Next time: rent in Singapore / Hong Kong / Japan / Taiwan (avoid mainland China), test the speed with a small file
  first, prefer wired LAN, and upload in parallel parts if one stream is slow. Remember to destroy the old instance.
* Remote monitoring: `/workspace/MONITOR.md` instructions + `claude --remote-control "p6-train-monitor"
  --permission-mode auto` in tmux + `/loop 30m ...` (see the chat of 2026-12-19).

## Earlier pause (2026-12-19 20:10)

* Data collection is COMPLETE: p6v3 = 800 train + 50 val + 20 held-out; `p6all/` on the external drive holds all
  1070 scenes (200 p6v2 train copied, 870 p6v3 hard-linked); no manifest yet (made on the GPU box by data_verify).
* Packing was stopped at 6.96 GB of about 9.5 GB: `p6all.tar.partial` is incomplete; tar cannot resume, so re-pack
  (about 45 min; the command removes the partial file first):

```bash
cd "/media/dinh_tran/New Volume/OpenRealityView_p6" && rm -f p6all.tar.partial && tar -cf p6all.tar.partial p6all && mv p6all.tar.partial p6all.tar && sha256sum p6all.tar > p6all.tar.sha256
```
```bash
cd "/media/dinh_tran/New Volume/OpenRealityView_p6" && tar -chf hf_cache.tar -C "$HOME/.cache/huggingface/hub" --exclude='*/blobs' --exclude='*/blobs/*' --exclude='*/.no_exist*' --transform 's,^,hf_cache/,' models--facebook--dinov2-small && sha256sum hf_cache.tar > hf_cache.tar.sha256
```
* The New Volume drive must be mounted at `/media/dinh_tran/New Volume` (runs/p6/data/p6v3 and p6all are symlinks).
* Then: rent the GPU, upload the bundle (`runs/p6/bundle/OpenRealityView_P6_Closed.tar.gz` + `.sha256`), `p6all.tar`,
  `hf_cache.tar` (+ `.sha256`), extract the two data tars into the same parent directory, `bash run_p6.sh --approve`,
  `bash run_p6.sh --run --run-id <ID> --data-dir <parent>/p6all` inside tmux.
* Local GPU eval: `.venv-cuda` is ready; approve once with `.venv-cuda/bin/python scripts/p6_local_eval_approve.py`.

## Pipeline from collection to report (prepared 2026-12-19)

Decisions: rendering, data collection and closed-loop eval run on the local Intel iGPU (D1 = B); feature caching and
training run on one rented vast.ai GPU (user decision 2026-12-19). GPU work needs the user's approval at launch.

| Step | Where | Command | State |
|---|---|---|---|
| 1. Train collection, 780 episodes (seeds 220-999) | local iGPU | `bash scripts/p6_collect_p6v3.sh` (running in the background; resumable) | RUNNING |
| 2. Val 1000-1049 + held-out 2000-2019, same rules | local iGPU | `scripts/p6_collect_p6v3_eval.sh`, started automatically after step 1 by `runs/p6/s3/chain_eval.sh` | WAITING |
| 3. Build p6all (p6v2 train + all p6v3), validate, pack `p6all.tar` + sha256 | local | `bash scripts/p6_build_p6all.sh` | READY (tested on tiny data) |
| 4. Upload bundle + `p6all.tar` to the GPU box, approve, run | vast.ai | `runs/p6/bundle/OpenRealityView_P6_Closed.tar.gz`; on the box: `bash run_p6.sh --approve`, then `bash run_p6.sh --run --run-id <ID> --data-dir <extracted p6all>` inside tmux | READY (dry run OK, 14.32 GPU-h of caps) |
| 5. Copy `runs/p6/<ID>/` back (checkpoints, metrics, `cache_dinov2/`) | local | rsync/scp | - |
| 6. Closed-loop + offline eval | local iGPU | `bash scripts/p6_eval_local.sh runs/p6/<ID>` (resumable) | READY (smoke-tested, 1 episode) |
| 7. Report (H1-H4, data-scaling table, references) | local | `.venv/bin/python scripts/p6_report.py runs/p6/<ID>` | READY (tested) |

The remote plan (`release/p6/run_plan.yaml`): verify, preflight, env setup, DINOv2 cache (resumable), a lambda_sigreg
sweep (0.003 / 0.01 / 0.03 / 0.1, 3000 steps each, 15 min caps) and `select_lambda` (collapse gate, then highest val
effective rank; written to `lambda_choice.json`, read by every SIGReg WM run via `--lambda-from`), then
12 training runs at profile gpu_main (equal steps): WM and BC for training seeds 0, 1, 2; the WM ablations frozen and
none; WM and BC on nested subsets of 100 and 300 maps (`--train-subset`). Sum of caps plus kill grace: 14.32 GPU-h,
inside the 20 GPU-h plan cap and the user's 24 h limit. Instance boot and data transfer are extra.

The remote `data_verify` stage is disabled: p6all is validated before packing and the archive has a sha256 (check it
on the box with `sha256sum -c p6all.tar.sha256` before extracting).

Local eval estimate: every WM variant uses one evaluation planner (CEM population 128, elites 16; about 0.37 s per act
on this CPU). Without other jobs, about 2.5 h per 100-episode WM eval and under 1 h per BC eval; with the collection
running at the same time, render steps took about 0.3-0.4 s instead of about 0.06 s. Full matrix (6 WM, 5 BC evals):
roughly 15-20 h, resumable.

Still to decide or measure: the real GPU training speed (steps are UNTUNED); whether the DINOv2 cache of p6v2 on CPU is still needed (the remote cache covers p6all; the CPU cache can
serve as a CPU-vs-GPU feature cross-check).

## Baselines in tonight's plan (added 2026-12-19)

* LAW-style (`--mode law`, `worldmodel/law.py`): BC plus an auxiliary next-latent prediction loss on BC's own projector
  (target detached). Only the BC policy is saved, so it is evaluated exactly like BC. Stage `train_law_main` (45 min cap).
* TD-MPC2-style (profile `abl_tdmpc`): stop-grad latent consistency with lambda 0 (no SIGReg), a value head trained by
  TD(0) on the logged windows (cost = the planner's per-state weights on the labels), and `gamma^H * V` as the planner's
  terminal term. Off by default (gpu_main's state_dict is unchanged). Stage `train_tdmpc_main` (60 min cap).
* Both run last on the GPU box, so the main results do not wait for them; `scripts/p6_eval_local.sh` evaluates them in
  eval/law_s0 and eval/tdmpc_s0, and `scripts/p6_report.py` pairs them with the seed-0 BC and WM (descriptive).
* Approximations, named "-style" everywhere: no Q-ensemble or policy prior in TD-MPC2-style, the value is that of the
  logged behaviour; LAW-style has no view-latent decoder.

## GPU box prerequisites (found and fixed 2026-12-19, before the first rental)

* `release/requirements.lock` has no `transformers`: the `p6_deps` stage installs `release/p6/requirements-p6.lock`
  (transformers 5.20.2 and its pinned closure, `--no-deps`).
* The DINOv2-small weights are not on the box and the encoder never downloads: `scripts/p6_build_p6all.sh` also writes
  `hf_cache.tar` (88 MB, sha256). Extract `p6all.tar` and `hf_cache.tar` into the SAME parent directory; the cache stage
  reads `--hf-cache {data}/../hf_cache` offline. Verified locally: identical weights and identical features.
* The torch CUDA install (`env_setup`) cannot be verified here: watch the first ~45 min (env setup, p6_deps, cache).

## Vietnam-style stress test (evaluation only, added 2026-12-19)

`sim/vn_stress.py`, split `test_vn_stress` (seeds 3000-3099) in `configs/p6_metadrive.yaml` (added after the
collection finished; never collected), run with the normal `configs/p6_eval.yaml`. Traffic density 0.3, aggressive IDM parameters (3 m jam distance, 0.6 s gap, lane changes
every 12 steps with a 4 m safety distance, faster varied speeds) and 8 scripted motorbike proxies (MetaDrive Cyclist:
physics box, bicycle mesh, 8-13 m/s, weaving, lane switches, cut-ins across the ego's lane 3-14 m ahead; they keep a
2.6 m lateral clearance alongside or behind the ego, so they cannot side-swipe or rear-end it). Contact with a proxy
counts as a collision. Never used for training data.

Calibration (PPO expert, physics only, 15 seeds): collisions 6/15 (2 with a proxy), 7.8 cut-ins per episode, against
5/15 in default traffic at density 0.2. Earlier settings gave 15/15 collisions, all from proxies that could not be
avoided (spawned behind the ego, or side-swiping it), and were rejected. Rendered on the Intel iGPU: the proxies appear
as riderless bicycles. Every result is labelled VN_STRESS_APPROXIMATION; it is not evidence about real Vietnamese
traffic. `scripts/p6_eval_local.sh` runs it after H2 (eval/vn_s0) and `scripts/p6_report.py` reports it descriptively.

## Risks seen in the data

* The expert is weak on held-out maps: mean route completion 0.33, and 6 of 10 episodes end out of road. H1 compares WM against BC, not against the expert, but a weak teacher limits BC.
* Collisions are rare: 35 collision frames in 29,183 train frames. The collision cost head has very few positives. Check class balance before trusting H2.
* The held-out split has only 10 episodes, so confidence intervals will be wide. Consider collecting more `test_heldout` seeds before the final eval.
