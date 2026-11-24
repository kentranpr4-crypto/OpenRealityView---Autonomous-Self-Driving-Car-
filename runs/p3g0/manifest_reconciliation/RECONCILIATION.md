# Manifest reconciliation: runs/baseline_p2/MANIFEST.sha256 vs 7 runs/p25 summaries (P3-G0, A5)

Label: SYNTHETIC_BENCH (bookkeeping; no new benchmark number). Written 2026-11-23 by P3-G0 (DATA peer).
Machine-readable evidence: `runs/p3g0/manifest_reconciliation/RECONCILIATION_EVIDENCE.json`.
Addendum manifest (sha256sum format, pins the current bytes of all 100 files the old manifest lists): `runs/p3g0/manifest_reconciliation/ADDENDUM.sha256`.
Verifier: `scripts/p3g0_reconcile_manifest.py verify` (PASS: old manifest 93 OK / 7 differ; addendum 0 mismatches).

The old manifest, the 7 files and `runs/baseline_p2/*` were NOT edited. This note only reads them.

## 1. Timestamps (local time is UTC+7; all times below are UTC)

| item | time (UTC) |
|---|---|
| `runs/baseline_p2/MANIFEST.sha256` written (13:28:11 local) | 2026-11-23 06:28:11 |
| the 7 summaries rewritten (13:29:14 to 13:29:32 local) | 06:29:14 to 06:29:32 (66 to 81 s after the manifest) |
| raw files `runs/p25/**/{fixture,tune,eval}.json` (13:14 to 13:24 local) | all written BEFORE the manifest, and all unchanged since (sha256 matches the manifest) |
| `runs/p26/PRESERVED_PRE_P26.sha256` (P2.6 start, 2026-11-23) | records the CURRENT hash of all 7 files, so they were not changed between P2.5 and P2.6 |

## 2. The 7 files

| file | old hash (manifest) | current hash | rewrite time (UTC) |
|---|---|---|---|
| runs/p25/baseline/eval_summary.json | 70988eee... | d69fa790... | 06:29:17 |
| runs/p25/baseline/fixture_summary.json | 9aa2d92c... | 9886a620... | 06:29:14 |
| runs/p25/baseline/tune_summary.json | 46f3b9c0... | 5fa6148a... | 06:29:15 |
| runs/p25/compare_baseline_vs_candidate/eval_summary.json | d8324d19... | 70dee24e... | 06:29:28 |
| runs/p25/compare_baseline_vs_candidate/fixture_summary.json | 5280562a... | 87241c1a... | 06:29:21 |
| runs/p25/compare_baseline_vs_candidate/tune_summary.json | b0d53ecd... | 6367ea8a... | 06:29:24 |
| runs/p25/sanity_baseline_vs_baseline/eval_summary.json | 65891c0d... | 04c98a87... | 06:29:32 |

Full 64-character hashes are in the evidence JSON.

## 3. What the rewrite was (evidence and limits)

* The 7 files are exactly the `*_summary.json` outputs of the `benchmark_p25.py run` and `analyze` steps listed in `docs/logs/p25_ac_*`. The raw `*.json` next to each one is unchanged. The rewrite is consistent with a re-analysis of the raw files, which the P2.5 log shows (`analyze` writes `<name>_summary.json`), run at 13:29 local.
* The current summaries still record `config_sha256 = 8e4e5c18...` (the pre-AC3 config) and code hashes of the 13:17 working tree (`e7a8bcac...` baseline, `e644f95c...` candidate). They contain 98 metrics and no signed-bias keys. So the rewrite did not switch them to the later config (`533ab95e...`).
* Re-analysis test (P3-G0, this session): `benchmark_p25.py analyze --raw <raw> --config configs/p25_bench.yaml` on all 7 raw files, written to a scratch directory. The current config is the only one available (the pre-AC3 config file is not in the baseline snapshot). Result: all 196 (single-variant) and 588 (two-variant) point / CI values of the 98 shared metrics reproduce exactly (0 numeric mismatches). The fresh analysis is structurally different: it adds an `available` flag to each variant and 18 bias metrics (116 in total). So the NUMBERS in the 7 files are reproducible from the raw files, but the BYTES of the pre-rewrite files cannot be recovered.
* Interpretation (labelled DESIGN/INFERENCE): the 13:29 rewrite was a re-analysis that produced the same numbers with the then-current analysis code, probably adding the schema fields described above. The old manifest (13:28) was therefore hashed before the rewrite.

## 4. Does any reported number depend on the 7 files?

* Numeric values: no. Every number in the seven files reproduces from the raw files (section 3).
* Documents that cite the paths: `docs/P25_REPORT.md`, `runs/p25/README.md`, `runs/baseline_p2/README.md`, and logs `docs/logs/p25_ac_*` and `p25_r*`. These cite the paths and results; their numbers are the same values.
* `runs/p26/*` benchmark numbers come from `runs/p25/compare_eval_postfix/eval_summary.json` and `runs/p26/bench/*`, NOT from the 7 files, so the P2.6 numbers are unaffected.

## 5. What cannot be determined

* The exact pre-rewrite bytes of the 7 files (no copy exists; the old hash appears nowhere else in the repository).
* Which command produced the 13:29 write (the logs do not record a command for it). The mtimes and the unchanged raw files are the only evidence.
* Whether the pre-rewrite summaries contained the same 98 metrics as the rewritten ones. The numeric comparison above only covers the current 98 keys.

## 6. Action taken

Nothing was edited. The old manifest is kept as is. The evidence JSON and the addendum manifest are new files under `runs/p3g0/manifest_reconciliation/`. Future users should verify the old manifest for the 93 unchanged files and the addendum for the current bytes of the 7 files.
