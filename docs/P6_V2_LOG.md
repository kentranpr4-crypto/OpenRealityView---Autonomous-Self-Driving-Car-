# P6 world model v2: run log

What happened during the local training of v2 (plan and gates: `docs/P6_V2_PLAN.md`). Newest entry last. Times are local.
The user asked on 2026-12-22 for a check every 30 minutes, failures to be fixed and training continued without asking,
and everything to be written down here. Changes to a gate, a model setting or the test split are not "fixes": they stop
the run and wait for the user.

## Shift 1, 2026-12-22, 11:42-20:30

* **11:42** Approvals typed by the user (training 20 h, feature caching 1 h). Queue started; first job `abl_nov4_s0` (profile
  `gpu_v2`, p6all only). The v4 collection runs at the same time (109 of 440 episodes).
* **12:58** v4 collection finished: 440 episodes (400 train, 40 validation), 53,602 frames, 4.3 GB; `check_p6_dataset.py` PASS.
  Train endings: 203 vehicle collisions (51%), 82 off-road (21%), 104 step limit, 11 arrived. Validation: 17 collisions,
  13 off-road, 10 step limit. p6all had 123 collision scenes in 1,000, so the training set now has about 326.
