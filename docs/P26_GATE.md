# P26 Gate (Lead, 2026-11-23)

Label: SYNTHETIC_BENCH. Details are in `docs/P26_REPORT.md`; metrics are in `docs/P26_METRICS.json`. Every status below comes from Lead-run commands on the integrated tree, unless it is marked "Peer".

| section | status | key evidence | verified by Lead |
|---|---|---|---|
| A. Simulation fidelity | **PASS** | Root cause traced (no wheels; oracle box floated at 0.3 m). Fixed in `datasets/synthetic.py`. 80 invariant tests; 26 fail on the old generator (`docs/logs/p26_a_invariants_BASELINE_regression.log`). The audit flags the legacy data. Residual far bias is a perception limitation (sill contact). | Smoke 545 passed (includes the invariant tests). Fidelity ablation numbers read from `runs/p26/bench/ablation/`. Tyre-column claim corrected. |
| B. Generalization evidence | **PASS** (evidence rebuilt). Improvement verdict: **UNSUPPORTED** | Manifest sha256 `f1c4d95a…` written before generation. Tune/val/test = 4/6/10 new scenes; historical labelled. Test evaluated once (ledger 1 line). p25cand = baseline on all non-latency metrics. Test dynamic recall@16 0.487 [0.233, 0.652] vs val 0.000. | Manifest hash checked; guard refusal tested (exit 1); final test run by the Lead; OOD and in-family subset re-analysis by the Lead. |
| C. P3 ML readiness | **PASS** | Loader with input/target separation; 31 leak tests (planted leaks caught: Peer log); 6 smoke tests; pre-registered overfit PASS (1.479 → 0.039). Gates refuse. Approval doc with blockers. | Smoke includes these tests. `make train-bev` exit 2. Overfit JSON verdict read. |
| D. Reliability | **PASS_WITH_LIMITATIONS** | Flake root-caused (timing, not a server bug); test made deterministic, assertions kept; stress 98/240 → 0/200 (Peer); latency benchmark with hardware and load metadata. | Lead stress: legacy 6/45 vs fixed 0/45. Lead latency run (10 runs × 200 frames). Dashboard 62 passed + browser 49/49. Limitation: the host was not quiet (foreign process, powersave governor). |
| E. SLP hook feasibility | **PASS** (feasibility; NOT wired) | Prototype + 52 tests; schema facts VERIFIED/UNVERIFIED table; settings diff proposed, not applied. | Lead re-ran 52 tests; settings.json sha256 unchanged `f53b8a63…`; no PermissionRequest entry; no real log dir. |
| **Overall** | **PASS_WITH_LIMITATIONS** | Synthetic only; few scenes; no perception improvement; dynamic detection unstable across scenes; latency on a shared host. | Final smoke `docs/logs/p26_lead_final_smoke.log`: 545 passed, 0 failed, 0 skipped, dataset PASS. Preserved artefacts: 7,123 of 7,123 hashes OK. |

## Next gate: P3 GPU training, AWAITING_APPROVAL (not started)

See `docs/P3_GPU_APPROVAL.md`. Approval alone is not enough. These blockers need work or a decision first:
* B1: a training loop does not exist.
* B2: torch is CPU-only. A CUDA wheel download is a separate approval item.
* B4: the held-out road family is insufficient.
* B5/B6: a pilot config must be created; its hash will change.
* B7: `docs/RUN_APPROVAL.md` is stale.

## Other approvals requested from the user

1. Install the PermissionRequest logging hook as proposed (`docs/SLP_HOOK_PROPOSAL.md` section 7), or not. This needs an edit to `~/.claude/settings.json`, which has not been made.
2. Optional: whether to add a per-actor `body_clearance_m` to the oracle schema. Today it is recorded only in `SCENE_PARAMS.json`.
