# P3-G2 acceptance record (Lead verification on the integrated tree and the final archive, 2026-11-24)

Archive: `dist/OpenRealityView_P3_FullTrain.tar.gz`, 258,022,435 bytes, sha256
`23d2deb4b837a404625188eb70c01d31257bd85b715e93e9713e6908b8eb43a3`. All commands with `CUDA_VISIBLE_DEVICES=` (no GPU),
no network. Status values: PASS / FAIL / NOT_RUN.

| # | requirement | result | evidence |
|---|---|---|---|
| 1 | archive builds, checksum verifies | PASS | `make gpu-package`; `sha256sum -c ...sha256` OK |
| 2 | clean extraction, bundle verification first | PASS | fresh dir; `bash verify_bundle.sh` -> 13,493 files OK; tampered src/data byte -> exit 20 before Python (independent reviewer) |
| 3 | packaged data verified | PASS | stage C full mode: 9/9 checks; 13,378/13,378 lock entries; 12 train + 6 val scenes; no holdout; camera skew 0.000 ms; 32 s on CPU |
| 4 | shipped CPU tests in the extracted release | PASS | 201 passed, 3 skipped, 6 deselected, 0 failed (skips/deselections: repo-layout paths `runs/p3g0`, `runs/p3g2` absent in the release layout; the same checks run on the release layout through train.sh, rows 5-9) |
| 5 | cpu-mini end to end through `train.sh` | PASS | stages B C D E F G R PASS, exit 0; labelled CPU_MINI_DEV_ONLY; REPORT.md + 4 PNGs + CSVs + results archive |
| 6 | SIGTERM -> resumable checkpoint; `--resume` | PASS | exit 10, status INTERRUPTED, last.pt + sidecar; resume exit 0, steps 1..4 each once, smoke skipped (same fingerprint), ledger kept |
| 7 | budget expiry | PASS | ORV_DEV_BUDGET_CAP_S (cpu-mini only): exit 8 BUDGET_EXHAUSTED, checkpoint kept, partial report; resume at same cap refused |
| 8 | approval-wide budget | PASS | fresh run under the same approval after 29.9 s spent of a 20 s cap: exit 8 at start; resume also exit 8 |
| 9 | approval denied | PASS | no `--approve-gpu` -> 3; non-interactive without file -> 3; template as approval -> 3; wrong typed phrase (pty) -> 3, no file written; correct phrase -> file 0600, gate approved |
| 10 | no secrets / private paths in the archive | PASS | holdout token: 0 hits (compared in-process, not printed); `/home/`, username, email, `/tmp/claude`: 0 files; no .local, .claude, CLAUDE.md, *.pt, approval file |
| 11 | no token in outputs / results archives | PASS | 0 hits in run dirs, logs and both results archives |
| 12 | gate not weakened | PASS | gate.py sha256 unchanged (`ef37b47a...`); evaluate on CUDA now gated too |
| 13 | historical artifacts untouched | PASS | 39,082 pre-existing files under runs/ and examples/: sha256 identical before/after; new files only in runs/p3g2/ |
| 14 | repo test suite (working tree, with local data) | 1109 passed, 3 FAILED | the 3 failures: `tests/test_p3g0_gpu_bundle.py` code-tree/bundle pins of the superseded P3-G0 bundle (expected; its launch now refuses) |
| 15 | clean checkout (`git archive HEAD` + overlay of the uncommitted changes, no local data) | 1037 passed, 1 FAILED, 6 skipped, 64 deselected | failure: same P3-G0 code-tree pin; skips: pre-existing conditional "P3 train scene not present"; deselections listed with reasons by the `requires_p3_data` / `requires_local_artifacts` markers (`ORV_REQUIRE_P3_DATA=1` makes absence a failure) |
| 16 | GPU compatibility | NOT_RUN | only a real remote run verifies it |

Baseline before this work: clean checkout 28 failed / 14 errors / 807 passed / 6 skipped; working tree 859 passed.
