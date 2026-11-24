# P26-D reliability: backpressure flake, stress harness, latency bench, dashboard review

Owner: P26-D peer. Scope: `tests/test_server.py` (backpressure test only), new scripts, this directory, `docs/logs/p26_d_*`.
No change to `src/openrealityview/server/` (no real server defect was found, see Root cause).

## 1. Root cause

`test_backpressure_slow_consumer_drops_and_stays_bounded` drove the real playback loop for a fixed 1.5 s wall
window (`asyncio.wait_for(conn.serve(), timeout=1.5)`) and asserted `dropped_frame_events > 0`.

A frame drop is only possible after the producer has completed at least about 4 `session.frame_event` calls
inside that window (first call fills the lane, the sender takes one item only after its 0.2 s hello send, and
each further put beyond the bound is a counted drop). The producer's throughput is not controlled by the test:
its first call is a cold start (scene load, pipeline construction, first `process`) and every call runs in a
worker thread on a shared 16-thread host. When the producer completes fewer than about 4 calls in 1.5 s, the
connection is correctly bounded and correctly counted, and it simply has nothing to drop. The assertion then
reads `assert 0 > 0`, which is what the P25 log shows (`docs/logs/p25_lead_final_smoke.log`).

So the failure is a **test-timing dependence on producer progress**, not a server defect:

* Every failing run in the before-campaign failed only on A1 (`drops > 0`). The other four checks (counter
  consistency, lane bound, first send, connection cleanup) held in all 240 runs (0 violations).
* Every failing run had `producer_calls <= 8` (84 of 98 failures had exactly 1 call). Every passing run had
  `producer_calls >= 5` and `dropped >= 1`. Failure is a function of producer progress within the window.
* Injected first-call stalls (`producer_stall`, U(0, 1.6) s) reproduce it at 17/40 (42.5%). A stall of about
  1.4 s or more before the first frame event is enough to reach 0 drops within 1.5 s.
* In-process GIL convoy (`gil_hog`: one busy Python thread in the same process) starves the producer
  (first call about 1.7 s), 40/40 failures.
* Four external CPU burner processes (`cpu_burn`) alone did **not** reproduce it (0/40). OS-level CPU
  contention with 16 hardware threads is not the trigger; producer *progress* is.
* Consumer timing jitter (`consumer_jitter`) alone did not reproduce it (0/40). The consumer does not decide
  whether a drop happens inside the window, the producer does.
* A thread probe (investigation only, scratch plugin, not committed) showed no leftover threads in the
  test body during `tests/test_server.py` runs (isolated or whole module), so the GIL-convoy path is not
  what the module itself leaves behind. The P25 full-suite failure may have come from cold-start or host
  stall rather than from in-process threads. Not verified across all 400 tests.

Server code reviewed (`src/openrealityview/server/stream.py`, `session.py`): `Outbox._put` drops the oldest
item and counts it exactly once; `_emit_frame` counts each drop once and mirrors it to `WsCounters`;
`serve()` decrements `connections` in a `finally` that always runs; the sender exits cleanly on cancellation.
No race or leak was found, and no run in 240 contradicted these invariants.

Decision: **test-timing issue, fixed in the test** (determinized, same assertions). No server change, no
server regression test required.

## 2. Fix (test only)

`tests/test_server.py`:
* New helper `run_backpressure_scenario(*, send_delay_s=0.2, producer_stall_s=0.0, min_window_s=1.5,
  deadline_s=30.0)` drives the same `StreamConnection` with the same fakes. It ends when, after at least
  1.5 s, at least one drop and at least one send have been observed (or at 30 s). It then cancels the
  connection exactly as a disconnect would and returns the counters. `producer_stall_s` is a test/stress hook.
* The test asserts the same five things as before: `dropped > 0`, `session.ws.frame_events_dropped >= dropped`,
  `max lane <= 2`, `len(sent) >= 1`, `session.ws.connections == 0`. A run that never drops fails after 30 s with
  the counters in the message instead of hanging or passing silently.
* `Session` is imported at module level (the inner import was removed). No other tests changed.

Under a fast host the test still runs about 1.5 s. Under the GIL-convoy stress the observation can take 11-22 s
because the first drop arrives late; this is the cost of not assuming a fixed rate.

## 3. Stress evidence

Harness: `scripts/p26_stress_backpressure.py` (`--scenario legacy` = verbatim pre-fix body, `--scenario current` =
the fixed helper). Seeds are `base + 1000*block + i`. Each run records seed, perturbation plan, every counter,
producer call count, first-call latency, load average at start and end, and the failed assertion(s).

| perturbation | before (legacy) | after (current) |
|---|---|---|
| none (N=40 both) | 1/40 fail (2.5%) | 0/40 |
| consumer_jitter (send 0.2 s x U(0.5,1.5)) (N=40 both) | 0/40 | 0/40 |
| producer_stall (first frame_event stalls U(0,1.6) s) (N=40 both) | 17/40 fail (42.5%) | 0/40 |
| gil_hog (1 busy thread in-process) | 40/40 fail (N=40) | 0/20 (N=20) |
| cpu_burn (4 external bounded burner processes) (N=40 both) | 0/40 | 0/40 |
| combined (stall + jitter + gil_hog + 2 burners) | 40/40 fail (N=40) | 0/20 (N=20) |
| **total** | **98/240 (40.8%, Wilson95 34.8-47.2%)** | **0/200 (0%, Wilson95 0-1.9%)** |

Matched seeds (same 200 (perturbation, seed) pairs in both campaigns, from `matched_seed_comparison.json`):
before 58/200 (29%) fail, after 0/200.

Campaign wall time: before 470 s, after 1046 s. The after-campaign ran the two GIL-convoy blocks at N=20 (not
N=40) because one such run takes 11-22 s, and the full 40-run blocks would have pushed the campaign past
30 minutes. The seeds of those blocks are the first 20 of the before-campaign blocks, so the comparison above is
like-for-like. The after total is 17.4 min, slightly over the ~15 min guideline.

Other checks in the 200 after-runs: no exceptions, `max_lane_frame <= 2` in all, `connections == 0` in all.

Before-campaign raw: `runs/p26/reliability/stress_before.json`, log `docs/logs/p26_d_stress_before.log`.
After-campaign raw: `runs/p26/reliability/stress_after.json`, log `docs/logs/p26_d_stress_after.log`.

## 4. Repeated server tests

`tests/test_server.py` run 20 times in a loop (`runs/p26/reliability/server_tests_loop.sh`, log
`docs/logs/p26_d_server_tests_loop.log`): 20/20 `25 passed`, each 18-24 s, host load 3.5-8.0 during the loop.

## 5. Latency benchmark (validation only)

`scripts/p26_latency_bench.py` times `CameraGeometryPipeline.process` on the fixture scene with pre-loaded frames,
per-child interpreter with `PYTHONPATH=<variant src>`, ABAB order, thread env vars set before numpy import,
optional affinity, 1 Hz load and top-5 CPU sampler, and bootstrap CIs. Validation log:
`docs/logs/p26_d_latency_validation.log`, JSON `runs/p26/reliability/latency_validation.json`.

Validation run: R=2, warmup 5, n=30 timed calls per child, affinity 0-3, threads 1, baseline vs candidate(src).
Host: i7-12650H (10 physical, 16 logical), governor `powersave` (not changeable without root, recorded only),
scaling 2700-3176 MHz, intel_pstate active, turbo enabled, 15.3 GiB RAM, numpy 2.2.6, cv2 5.1.0.
Results: baseline p50 103.1 / 113.5 ms, candidate p50 146.3 / 118.7 ms. Load was heavy (Chrome and a Python
process at about 100% CPU, machine busy 11-32%), so the spread is ambient. The validation proves the mechanics
(package path check, affinity applied, load samples, JSON) and not a performance conclusion. Paired
candidate-minus-baseline p50 differences were 43.2 and 5.2 ms, so the bootstrap CI is not informative with
2 pairs.

Recommended final run (Lead, when the machine is idle: `/proc/loadavg` 1-min < ~1.5 and no heavy foreground job):
```
CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/p26_latency_bench.py run \
  --variant baseline=runs/baseline_p2/code/src --variant candidate=src \
  --scene-dir examples/fixture/scenes/scene_0000 \
  --repeats 10 --warmup 30 --frames 200 --threads 1 --cores 0-3 --boot-seed 2026 \
  --json runs/p26/reliability/latency_final.json --log docs/logs/p26_d_latency_final.log
```
About 7-8 minutes. Check that the load is quiet before starting, and read the per-run `machine_busy_pct` and the
`top CPU consumers` lines in the log to judge contamination. Without a performance governor the absolute numbers
are frequency-dependent. Trust the paired differences only together with the load record.

## 6. Dashboard (read-only review and tests)

Tests (`docs/logs/p26_d_dashboard_tests.log`): `PYTHONDONTWRITEBYTECODE=1 python3 -I -m pytest -q -p no:cacheprovider ~/.claude/slp/dashboard/tests`
-> **62 passed**, rc 0, 5.9 s. No cache or bytecode written into `~/.claude/slp`.

Browser check (`docs/logs/p26_d_dashboard_browser.log`): `PYTHONDONTWRITEBYTECODE=1 python3 -I ~/.claude/slp/dashboard/tests/browser_check.py`
with `/usr/bin/google-chrome` available -> **49 checks: 49 passed, 0 failed**, rc 0, no SKIP.

Security review (code read, plus live probe on a private port with `--demo`, port 8791, killed afterwards):
* Bind: hard-coded `BIND_HOST = "127.0.0.1"` with no CLI override; `ss -ltn` shows `127.0.0.1:8791` only.
* Methods: POST, PUT, DELETE, PATCH, OPTIONS and HEAD all return 405 (`_method_not_allowed`). No write method
  exists in the handler; a test checks this.
* Host header: a foreign host gets 403. Loopback names only.
* Path traversal: `/static/../server.py`, `/static/%2e%2e/server.py`, `/../server.py` and the double-dot variants
  all return 404. Static files are fixed-name whitelist entries joined to `STATIC_DIR`, so no traversal is
  reachable.
* Filesystem: all writes are in `demo_data.py`, into a `mkdtemp` demo tree. The only deletion is
  `_remove_demo_tree`, which needs `slp-dashboard-demo-*` directly under the temp dir. `find -newer` shows no
  dashboard file modified by the test runs.
* Subprocess: only `demo_data._dead_pid` runs `subprocess.Popen(["true"])` (fixed argv, no shell, demo mode only).
* DOM: `app.js` uses `textContent` for server data (the file header states this). No `innerHTML` with server data.
* Note (minor, not a security defect): discovery follows symlinks under `~/.claude/projects` (`os.path.isfile`,
  `os.listdir`). Only `*.jsonl` are read and displayed through redaction. A symlink pointing outside is read
  as a transcript. Consider `os.path.realpath` containment if the directory ever holds untrusted links.
* Note (minor, operational): a demo instance killed with SIGTERM (not Ctrl-C) leaves its
  `/tmp/slp-dashboard-demo-*` tree behind, because cleanup runs in `finally` on KeyboardInterrupt only. My
  probe left one such tree, which I removed (it was mine). No dashboard change was made.

No dashboard modification was made (not required; no real security defect found).

## 7. Exact commands and exit codes

| step | command | exit |
|---|---|---|
| before campaign | `CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/p26_stress_backpressure.py --scenario legacy --runs-per-block 40 --seed 2026 --perturb none,consumer_jitter,producer_stall,gil_hog,cpu_burn,combined --burners 4 --stall-max 1.6 --json runs/p26/reliability/stress_before.json --log docs/logs/p26_d_stress_before.log` | 0 |
| after campaign | `CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/p26_stress_backpressure.py --scenario current --runs-per-block 40 --runs-map gil_hog=20,combined=20 --seed 2026 --perturb none,consumer_jitter,producer_stall,gil_hog,cpu_burn,combined --burners 4 --stall-max 1.6 --json runs/p26/reliability/stress_after.json --log docs/logs/p26_d_stress_after.log` | 0 |
| server tests x20 | `runs/p26/reliability/server_tests_loop.sh` (loops `.venv/bin/python -m pytest -q tests/test_server.py` 20 times, logs to `docs/logs/p26_d_server_tests_loop.log`) | 0 |
| backpressure test alone | `.venv/bin/python -m pytest -q tests/test_server.py -k backpressure` | 0 |
| latency validation | `CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/p26_latency_bench.py run --repeats 2 --frames 30 --warmup 5 --variant baseline=runs/baseline_p2/code/src --variant candidate=src --cores 0-3 --json runs/p26/reliability/latency_validation.json --log docs/logs/p26_d_latency_validation.log` | 0 (second attempt; first crashed on a sampler attribute name, fixed) |
| dashboard tests | `PYTHONDONTWRITEBYTECODE=1 python3 -I -m pytest -q -p no:cacheprovider ~/.claude/slp/dashboard/tests` | 0 (62 passed) |
| dashboard browser | `PYTHONDONTWRITEBYTECODE=1 python3 -I ~/.claude/slp/dashboard/tests/browser_check.py` | 0 (49 passed) |

Harness note: the before-campaign ran with the harness before the `--runs-map` option and the `current` helper
call were added. The `legacy` scenario code path is unchanged, and it is a verbatim copy of the pre-fix body with the
same 1.5 s window and 0.2 s consumer delay.

## 8. Not verified / limitations

* The P25 full-suite failure itself was not re-observed; the mechanism reproduces the same `assert 0 > 0` symptom.
  Whether a cold start or host stall caused it in the field is inferred, not proven.
* Full suite (400 tests) not re-run in one process for the thread-probe check; `make smoke` was not run (others
  editing concurrently).
* The after-campaign's GIL-convoy blocks have N=20, not 40 (time budget, see section 3).
* Latency: no performance conclusion. Governor is `powersave` and the host is shared.
* No regression test was added for a server defect, because none was proven.
