# P6 world model v2: run log

What happened during the local training of v2 (plan and gates: `docs/P6_V2_PLAN.md`). Newest entry last. Times are local.
The user asked on 2026-12-22 for a check every 30 minutes, failures to be fixed and training continued without asking,
and everything to be written down here. Changes to a gate, a model setting or the test split are not "fixes": they stop
the run and wait for the user.

## Shift 1, 2026-12-22, 11:42-20:30

* **11:42** Approvals typed by the user (training 20 h, feature caching 1 h). Queue started; first job `abl_nov4_s0` (profile
  `gpu_v2`, p6all only). The v4 collection runs at the same time (109 of 440 episodes).
