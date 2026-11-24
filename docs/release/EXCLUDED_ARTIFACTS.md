# Excluded artifacts: release manifest

Status: prepared for the first public commit of OpenRealityView (audit task T-orv-release-A, 2026-11-23). This file lists what is deliberately NOT in the public tree, with enough data to verify your local originals.

How to verify a local original: from the repository root run `sha256sum <path>` and compare with the table below. Paths are repository-relative. Bytes are exact file sizes.

Scope notes:
- `.local/` is excluded in full and is not listed here. Its contents are secrets or approval state and are never hashed or copied into this manifest.
- The include set (the file list that IS committed) is the repository tree itself (`git ls-files`). The curated `runs/` files are listed as negations in `.gitignore`.

## 1. Excluded path classes

| Class | Files | Size | Why excluded | Regeneration / how to rebuild |
|---|---:|---:|---|---|
| `.local/` | 1 | tiny | Holdout token and GPU approval state. Secrets; never published. | Not regenerable. The user issues approval per `docs/RUN_APPROVAL.md`. |
| `.env` (`.env.example` IS included) | 0 (absent) | 0 | Local environment overrides. | Copy `.env.example` to `.env` locally. |
| `.venv/` | 25057 | 1153.68 MB | Local virtualenv. | `make setup` (creates `.venv` and runs `pip install -e ".[server,dev]"`). |
| `frontend/node_modules/` | 2715 | 98.06 MB | npm dependencies. | `make setup-frontend`. |
| `frontend/dist/` | 3 | 0.56 MB | Build output. | `make frontend`. |
| `.pytest_cache/`, `__pycache__/`, `*.egg-info/` | 5 + pyc | 0.07 MB | Caches and build metadata (also in `.gitignore`). | Created by `make test` / `pip install -e`; `make clean` removes caches. |
| `.claude/`, root `CLAUDE.md` | 5 + 1 | 0.01 MB | Private Claude Code / SLP local state (personal tool configuration). | Not part of the project. Not regenerable from the repo. |
| `docs/logs/` | 351 | 2.14 MB | Historical session logs. 163 contain absolute private paths (or the username in another form), so they cannot be published as-is. Hashes are kept here (section 5). | Not regenerable; they are records of past runs. Sanitizing them in place would change every hash cited in `docs/*.md` and `runs/*`, so they are not rewritten. |
| `runs/p25/scenes/` | 5611 | 116.66 MB | Synthetic bench scenes (bulk). | `scripts/make_bench_scenes.py` (exists; not executed in this audit). |
| `runs/p26/scenes/` | 17465 | 424.22 MB | Synthetic bench scenes (bulk). | `scripts/make_bench_scenes.py` (exists; not executed in this audit). |
| `runs/p3g0/scenes/` except `DATA_LOCK.sha256` | 13378 | 292.61 MB | P3 training scenes (bulk). The DATA_LOCK hash list IS included because the GPU bundle pins it. | `scripts/p3g0_generate.py` (exists; needs the frozen generator; not executed here). |
| `runs/p3g0/cpu_smoke/` | 104 | 28.62 MB | CPU smoke run directories (timestamped outputs). | `make train-bev-cpu-smoke` (writes a new `runs/p3g0/cpu_smoke/run_<UTC>` each call). |
| `runs/p26/bench/` (raw and summary JSON) | 89 | 166.60 MB | Bulk benchmark outputs. The small files (README-level, KEY_METRICS.md, COMMANDS.txt, P26_METRICS_SOURCE.json, splits) ARE included. | `runs/p26/bench/COMMANDS.txt` lists the exact commands. They need excluded inputs (`runs/baseline_p2`, `runs/p26/scenes`), so not reproducible from the commit alone. |
| `runs/p26/sim_audit/` | 646 | 14.66 MB | Simulator-audit outputs. | `scripts/p26_sim_audit.py` (exists; not executed). |
| `runs/p25/` (other: baselines, compare_*, diagnostics, a_verify) | 794 | 167.04 MB | Analysis outputs; several contain absolute private paths. | See `runs/p25/README.md` (included). Inputs are excluded; not reproducible from the commit alone. |
| `runs/p26/` (other: dev, reliability, ml, PRESERVED) | 57 | 2.30 MB | Dev and stress/latency outputs with private paths; PRESERVED hash list excluded for size. | Per-file provenance in `runs/p26/README.md` (included). |
| `runs/p3g0/` (other: superseded, resource, PRESERVED, settings hash) | 7 | 3.90 MB | Superseded run, private-path resource JSON, a 3.8 MB preserved hash list, and a settings hash file. | See the explicit list in section 3. |
| `runs/baseline_p2/` | 90 | 1.00 MB | Frozen P2 code copy and artifacts (duplicates `src/` at an older state). | No regeneration. `tests/test_sim_invariants.py` documents an optional run against it (expected to fail without it). |
| `runs/evaluate/` | 2 | 0.00 MB | `make eval` output. | `make eval` (Makefile target; `make clean` removes this directory). |

Included in the commit despite the size: `examples/fixture/` (15 MB, 624 files). Its bytes are pinned by the fixture `manifest.json` and by 2,139 hash references under `runs/`. `make fixture` produces the same file set, but in an audit run 453 of the 624 files differed in bytes (JPEG, NPZ, and manifest timing fields), so do NOT regenerate the committed fixture unless you accept breaking those hashes.

## 2. Sanitized copies (in `docs/release/`)

A sanitized copy is the original with only these literal replacements applied: the absolute repo-path prefix becomes `<repo>` and the home-directory prefix becomes `<home>`. Nothing else is edited. Residual checks: no username string and no home-directory prefix remains in either copy.

| Original (repo-relative) | Original bytes | Original sha256 | Sanitized copy | Sanitized sha256 | Notes |
|---|---:|---|---|---|---|
| `docs/P26_METRICS.json` | 93601 | `026b7f2b61bf6e00214192eb289fd99dffaa5b4aa3a7eab1a41aae2306695890` | `docs/release/P26_METRICS.sanitized.json` | `86aff68edf0a3cbb59fee1b956a697e5b4bd79890d17d3825878c57d84ad0471` | 3 repo-path replacements. Pure JSON, still parses. Provenance is recorded here, not in the file (JSON has no header). The hash is cited by `runs/p3g0/PRESERVED_PRE_P3G0.sha256`, so that record refers to the excluded original. |
| `runs/p3g0/gpu_bundle/ROLLBACK.md` | 4684 | `0978cb4b6dc8f21d40c9ed86ba06629bf87e48b3276c26cbfb03ce40778bf393` | `docs/release/gpu_bundle_ROLLBACK.sanitized.md` | `240da260a2ef36470111c2d037d8ac2dc3357f2fb2924003423ceb36e6b20095` | 1 repo-path replacement, plus a header block naming the original and its sha256. The original is listed in `runs/p3g0/gpu_bundle/BUNDLE_MANIFEST.sha256`, so in-place sanitizing would break that manifest. |

## 3. Other excluded originals with private content or hash references (explicit)

| Path (repo-relative) | Bytes | sha256 | Reason |
|---|---:|---|---|
| `docs/P26_METRICS.json` | 93601 | `026b7f2b61bf6e00214192eb289fd99dffaa5b4aa3a7eab1a41aae2306695890` | Private paths in bench config block; sanitized copy in docs/release (P26_METRICS.sanitized.json); hash cited by runs/p3g0/PRESERVED_PRE_P3G0.sha256 |
| `runs/p3g0/gpu_bundle/ROLLBACK.md` | 4684 | `0978cb4b6dc8f21d40c9ed86ba06629bf87e48b3276c26cbfb03ce40778bf393` | Private path in one line; hash-bearing (listed in BUNDLE_MANIFEST.sha256). Excluded from the published tree; sanitized copy at docs/release/gpu_bundle_ROLLBACK.sanitized.md. The bundle manifest check therefore fails on a clean checkout for this one file. |
| `docs/SLP_HOOK_PROPOSAL.md` | 21430 | `89aa0bb9ced376a1b469c16057c6c665966cf312bc40ba486e1af1475c7de03f` | Private SLP tooling design (Claude Code settings/hook layout, hashes, personal paths). Recommend EXCLUDE, no sanitized copy |
| `docs/P3G0_SLP_RELIABILITY.md` | 22840 | `2256509a8c3074daaa2b89b348b3299fc1db0a94ff14e6236e84aab514b4f053` | Private SLP tooling report (Claude Code config and harness layout). Recommend EXCLUDE, no sanitized copy |
| `runs/p3g0/settings_sha_before.txt` | 198 | `1d877dc196667e8ce5a2837ca93b187cda0b03fc56659326b5c53685abf4efb8` | Hashes of private Claude Code settings files plus private path. Exclude |
| `runs/p25/P25_METRICS_SOURCE.json` | 373058 | `d611f0138d58a8ca0b3f9a8fedc26c314ba5c7225e3deb3600fa42e11bfe1000` | One private path (source of P25 metrics). Excluded pending sanitized copy decision |
| `runs/p26/TEST_RUN_LEDGER.jsonl` | 1054 | `6c4e758ba2e1f6afd5017c06934dbe8ae8036e3ae9d2f3505135a5d33ad19efe` | Private paths in recorded argv. Exclude |
| `runs/p3g0/resource/checkpoint_size.json` | 736 | `f6037c8c7638cb405dfe511439a6a03019ae96b1b977596bb84e16d9e3386d99` | Private scratch paths. Exclude |
| `runs/p3g0/resource/drive_summary.json` | 1986 | `b6df9b8c6626bb5f667990655d89478c1c68b3633295415108c72ea71fe4ef93` | Private path in captured warning output. Exclude |
| `runs/p3g0/PRESERVED_PRE_P3G0.sha256` | 3829186 | `f968b6fcb2834884ab0aeed1eda2c7b40f6449bb3d954f3d1814f067c0082bcd` | Hash-bearing (about 25.7k lines, 3.8 MB); cites docs/P26_METRICS.json and P25 hashes. Kept local, excluded for size |
| `runs/p26/PRESERVED_PRE_P26.sha256` | 1041849 | `acd625499fae0a1e977bc6e137635375f8678c86b2e4c6ba52c7237b84b07bf1` | Hash-bearing (about 1 MB). Kept local, excluded for size |

## 4. Other excluded files under `runs/` that contain private paths

251 files, 318.4 MB in total. Most are bulk JSON outputs whose recorded arguments or config blocks contain absolute paths. They are excluded with their whole directory class (section 1), and listed here so the originals can be verified.

| Path | Bytes | sha256 |
|---|---:|---|
| `runs/p25/baseline/_worker_json/eval/baseline__p25_eval_201.json` | 399154 | `dc59f52c12b6082617bfae40a305d87225a723b41cd8c866918fbc1a89aef7e7` |
| `runs/p25/baseline/_worker_json/eval/baseline__p25_eval_202.json` | 400226 | `0e4b968e9acb589aac07e0b5b6fe8a0b8a1d8dd62a41e5dd62ca1f3e0e41bc1f` |
| `runs/p25/baseline/_worker_json/eval/baseline__p25_eval_203.json` | 400693 | `b7cbe56ba9882b23895263d4837a45be1cd2060170ad7ee1aabe1b74cd32be1c` |
| `runs/p25/baseline/_worker_json/eval/baseline__p25_eval_204.json` | 398839 | `aa3acfedfc13584536322f68f53497465e7676e03c8c684ff446ebc7f3713e97` |
| `runs/p25/baseline/_worker_json/eval/baseline__p25_eval_205.json` | 399124 | `7119e89504f7a99127e719af732a4ecef1a63e4c9997a8d136d35e00b54e4c69` |
| `runs/p25/baseline/_worker_json/eval/baseline__p25_eval_206.json` | 399324 | `f549e2e643de9238a2c59c9090b894fc9de5f5510698868a75395b17074c9f89` |
| `runs/p25/baseline/_worker_json/fixture/baseline__scene_0000.json` | 400099 | `adbfcafab8d3b60457498b983fc3254041d0acc9216d1dec7f09b15ff7deb0c3` |
| `runs/p25/baseline/_worker_json/tune/baseline__p25_tune_101.json` | 398983 | `c3db32e59385a88dc8b36e3cdc6a8d672eb8ab529de57c1a86cdf27ce9a2f783` |
| `runs/p25/baseline/_worker_json/tune/baseline__p25_tune_102.json` | 399940 | `d22cca8d49817422d753a5e6f25bd026d306fe199a78f3c6ea7fc120383280f2` |
| `runs/p25/baseline/_worker_json/tune/baseline__p25_tune_103.json` | 399497 | `9eb91688f4143aefa36db7586f2313507efc4b88945c7a8258a84cc66ea738e8` |
| `runs/p25/baseline/eval.json` | 3342242 | `e434959bd476bef71238611a1e0b387c956e4f8b4baef4e01ab93f2e0af82d00` |
| `runs/p25/baseline/fixture.json` | 559605 | `40cec935f3e10f428c99d0d23c780df39b2e8437a392d183ebe31bf894a7d16d` |
| `runs/p25/baseline/tune.json` | 1671458 | `2d590ff5ec5a68dfd597279560ba07b54e5c543fe2404a99f1967b73ed37670e` |
| `runs/p25/compare_baseline_vs_candidate/_worker_json/eval/baseline__p25_eval_201.json` | 399157 | `42d70839450cec0918429a1d1c61af51ce361b84fb76be27bca778d708f8f139` |
| `runs/p25/compare_baseline_vs_candidate/_worker_json/eval/baseline__p25_eval_202.json` | 400230 | `d13f22172cacf2be4cd00e4cde0e6fedc127cdb8ba0c9384e6ea5cedaa93dc5e` |
| `runs/p25/compare_baseline_vs_candidate/_worker_json/eval/baseline__p25_eval_203.json` | 400687 | `67d8953b1646b9df25a2b9dbd907640d9efb23a09be702835b80a85b0620a03c` |
| `runs/p25/compare_baseline_vs_candidate/_worker_json/eval/baseline__p25_eval_204.json` | 398844 | `65a008f16ee4ee4abc60ccf7329327aae55aa61e2c661155d2731ec9fb9f9acd` |
| `runs/p25/compare_baseline_vs_candidate/_worker_json/eval/baseline__p25_eval_205.json` | 399120 | `07ac1e80c23728d2e9484a99baa33735fb2a139b13d1545491db0c6eea9d708d` |
| `runs/p25/compare_baseline_vs_candidate/_worker_json/eval/baseline__p25_eval_206.json` | 399330 | `b1bec3255f37738e960dbdaf36b8a79d0ab4ef18126772078ae78d1ca2e7724c` |
| `runs/p25/compare_baseline_vs_candidate/_worker_json/eval/candidate__p25_eval_201.json` | 399106 | `0c44f9b03f22295b4559b164855e8638d0464d2633f03141e38152d6662a9822` |
| `runs/p25/compare_baseline_vs_candidate/_worker_json/eval/candidate__p25_eval_202.json` | 400192 | `df62010a436502ada24ab05325006cbed78471ca36b32b870ff318a7ff3a7f30` |
| `runs/p25/compare_baseline_vs_candidate/_worker_json/eval/candidate__p25_eval_203.json` | 400645 | `8db9ef1c802119274a42ea2144003c75b6d2f0e8f88db9b762edf8d96f14c02e` |
| `runs/p25/compare_baseline_vs_candidate/_worker_json/eval/candidate__p25_eval_204.json` | 398793 | `6a9f376181e23818f1c616a15e9e126d414e7e0ac7cdeed759ebacb26e8f51dd` |
| `runs/p25/compare_baseline_vs_candidate/_worker_json/eval/candidate__p25_eval_205.json` | 399079 | `f2494a6ffaca20272246ad838aeb634b0deceb9fb8148553c924e027670bd2ca` |
| `runs/p25/compare_baseline_vs_candidate/_worker_json/eval/candidate__p25_eval_206.json` | 399292 | `4fbe167fc81ff475ec665c7eb3acb3da714b10064d3d83e26aa2fe08fd43212a` |
| `runs/p25/compare_baseline_vs_candidate/_worker_json/fixture/baseline__scene_0000.json` | 400098 | `8b64f4b10de67d6c41d576a195165f045a00290f82165b1c658b6a5f708bb03a` |
| `runs/p25/compare_baseline_vs_candidate/_worker_json/fixture/candidate__scene_0000.json` | 400060 | `8ab6f88ab1ee9c9e76b72072ce4d980d7b0609718d28e4c95abc6d5ea309137f` |
| `runs/p25/compare_baseline_vs_candidate/_worker_json/tune/baseline__p25_tune_101.json` | 398979 | `79d28e7736b56e308115d24fb3ef4192eac7f645aa961c9f15ef6e528114197c` |
| `runs/p25/compare_baseline_vs_candidate/_worker_json/tune/baseline__p25_tune_102.json` | 399937 | `8a744bf78b1ae06fa49be2176c4cb847996b6e46ae366c668cea88697b1ed9bf` |
| `runs/p25/compare_baseline_vs_candidate/_worker_json/tune/baseline__p25_tune_103.json` | 399493 | `eac0dc41936b46bff0b7938b11d129f9c1523dd11aed030dc53ad9a4be4e9909` |
| `runs/p25/compare_baseline_vs_candidate/_worker_json/tune/candidate__p25_tune_101.json` | 398936 | `4e991dcaa4e2af50bd603f481e30e020d5d30e33fa823d6a0e532ea6ec5be249` |
| `runs/p25/compare_baseline_vs_candidate/_worker_json/tune/candidate__p25_tune_102.json` | 399896 | `bf516a2fae19a1971359524c5c46060ace5a6ccb3f7a8579a8ad6ba332cc75c6` |
| `runs/p25/compare_baseline_vs_candidate/_worker_json/tune/candidate__p25_tune_103.json` | 399455 | `6ddc1e7ff20394b1d80ffd0f03ea267e5bda873675123df965f080406474d590` |
| `runs/p25/compare_baseline_vs_candidate/eval.json` | 6683300 | `7cd641637617857943010f6d2854a1df00cecbf578ebe378e04a86e1dee621bf` |
| `runs/p25/compare_baseline_vs_candidate/fixture.json` | 1118331 | `edb5b0a4d48dca6d1b0819ac58ba04e7e3fec3fd9ab2ed4c0d5642a4b20de56a` |
| `runs/p25/compare_baseline_vs_candidate/tune.json` | 3341899 | `806b1a27fba86277fb85cbc036e380c5e49747887998668253a1366d8e5aaf61` |
| `runs/p25/compare_eval_final/_worker_json/eval/baseline__p25_eval_201.json` | 843060 | `e3c180964b054ce8e8a38128af68db192c418222337f431fb83daa84b34ec189` |
| `runs/p25/compare_eval_final/_worker_json/eval/baseline__p25_eval_202.json` | 844461 | `60fc41f02cb84a3514dc465dbcce15c3832e2cbe2ac46427263b02a4ea4fd30e` |
| `runs/p25/compare_eval_final/_worker_json/eval/baseline__p25_eval_203.json` | 844569 | `fe44e9a78ffb2f9278f6eba9ede2564547061fd7056531927610506b5532bc80` |
| `runs/p25/compare_eval_final/_worker_json/eval/baseline__p25_eval_204.json` | 842679 | `1cf154b31b9f5abfad778a5e5bc1b9f550d3191c8e8330233c5da7be4f83d6e6` |
| `runs/p25/compare_eval_final/_worker_json/eval/baseline__p25_eval_205.json` | 843325 | `fa26c8f26b5a14919001b19733388858a329608cd4037a8bc97a7dae173646f6` |
| `runs/p25/compare_eval_final/_worker_json/eval/baseline__p25_eval_206.json` | 843882 | `2d6c72c85f72d5cc0970ac975a052e186372a8bcea9d0adf4e27be834e79fd52` |
| `runs/p25/compare_eval_final/_worker_json/eval/candidate__p25_eval_201.json` | 863075 | `5a8b8306515a3c33cbba643d4ca133e878e7406d1c3067d7ddd7ae2d3d812741` |
| `runs/p25/compare_eval_final/_worker_json/eval/candidate__p25_eval_202.json` | 864475 | `003dce18aa4b48ff7c5c54b6185de36e1dd7b09761cb1e25535562851cbaf90c` |
| `runs/p25/compare_eval_final/_worker_json/eval/candidate__p25_eval_203.json` | 864563 | `3e24169f1ee5fc921f365c72ded7da5af6edff8d01141961a0d81d4df52a94e0` |
| `runs/p25/compare_eval_final/_worker_json/eval/candidate__p25_eval_204.json` | 862658 | `ba77d175db2b51b803e847c1ce756df04573d630a66a19cb843718583eea596a` |
| `runs/p25/compare_eval_final/_worker_json/eval/candidate__p25_eval_205.json` | 863333 | `bfaae3dedd864ec668ea79501194c2388b77900b4f838ae2edf35b79633b6481` |
| `runs/p25/compare_eval_final/_worker_json/eval/candidate__p25_eval_206.json` | 863892 | `d88713cb75b70b702a63fa4ab2146095dd932f885ee645ab8abf45b44094bffa` |
| `runs/p25/compare_eval_final/_worker_json/eval/candidate_static_outside__p25_eval_201.json` | 863097 | `c0894e6a85e1b6ab29bc32562f91bd6a2f9bce0b31bf3f5ae1f5f756cfab82cb` |
| `runs/p25/compare_eval_final/_worker_json/eval/candidate_static_outside__p25_eval_202.json` | 864495 | `afda1ec3f993d89946d9b83b2a881f25ea0267256d758250b015e667df9c5eed` |
| `runs/p25/compare_eval_final/_worker_json/eval/candidate_static_outside__p25_eval_203.json` | 864574 | `d1c3fe31d260111ba3dffdad1d558837975f47b36a4cb5083ad57152d59e3433` |
| `runs/p25/compare_eval_final/_worker_json/eval/candidate_static_outside__p25_eval_204.json` | 862695 | `ec8e277ec78acf93a79cbe0cc86286149f1098b9f74d803274f455550a195381` |
| `runs/p25/compare_eval_final/_worker_json/eval/candidate_static_outside__p25_eval_205.json` | 863369 | `9ecad7fbe2bba1b56ddb59117e24b2b03955535dded068627f88b6d1b70d1ce7` |
| `runs/p25/compare_eval_final/_worker_json/eval/candidate_static_outside__p25_eval_206.json` | 863900 | `3825abac42c6fc1456ab7de5c52e1758297966b49fc5f5be1e41220cd1025091` |
| `runs/p25/compare_eval_final/eval.json` | 24158659 | `242ac15f4850e93c876a9e914b523b45e6d9ef702f9569666a14176ae6d95025` |
| `runs/p25/compare_eval_postfix/_worker_json/eval/baseline__p25_eval_201.json` | 843061 | `08105af2bf1cace7819f21ccf6e519e473aa106a7c20c34a546f7dbc151593e9` |
| `runs/p25/compare_eval_postfix/_worker_json/eval/baseline__p25_eval_202.json` | 844455 | `513390e832451066fb47a5e7792db35581f01f5e78dcccf683bf4109d65049e2` |
| `runs/p25/compare_eval_postfix/_worker_json/eval/baseline__p25_eval_203.json` | 844548 | `2ad4adae2b4aa2421106838d56f037a1c659b299e0c8a154eb9e3785f7647220` |
| `runs/p25/compare_eval_postfix/_worker_json/eval/baseline__p25_eval_204.json` | 842671 | `c912b65d2a9e8fad9e424943fece749050d6b0053c04db2e336dc7054a495a33` |
| `runs/p25/compare_eval_postfix/_worker_json/eval/baseline__p25_eval_205.json` | 843310 | `8ebc7a28ef7c39dcc45b07897b70115185a7bd2eed8fe35a7f3557f3793812b3` |
| `runs/p25/compare_eval_postfix/_worker_json/eval/baseline__p25_eval_206.json` | 843875 | `054a3e389bdc2c60fdad4a6ef55857a0c72031ed1d87f9b34f4ac613e2cc83cc` |
| `runs/p25/compare_eval_postfix/_worker_json/eval/candidate__p25_eval_201.json` | 862969 | `1c423d5bf5d669ef7c2e2d91a28f57c125c90de9730616134393069b73b8ae09` |
| `runs/p25/compare_eval_postfix/_worker_json/eval/candidate__p25_eval_202.json` | 864364 | `9616f716caf8415238882a3a1384e6960593abaf161087704abbad806305bab3` |
| `runs/p25/compare_eval_postfix/_worker_json/eval/candidate__p25_eval_203.json` | 864469 | `48014fa2388d442c5fb634a3b86c7f410c5faee8f861d8bd5c30b91cad3b449b` |
| `runs/p25/compare_eval_postfix/_worker_json/eval/candidate__p25_eval_204.json` | 862550 | `78cb5d01c1610d6282861c2e0f5d4ce00b361da49590f4911d5477d4a366037c` |
| `runs/p25/compare_eval_postfix/_worker_json/eval/candidate__p25_eval_205.json` | 863222 | `b79c27114d550e26d1664386391964d25827b86c5bdf71381c980cf32c0d6a69` |
| `runs/p25/compare_eval_postfix/_worker_json/eval/candidate__p25_eval_206.json` | 863777 | `0341a95ea2dc3bc0f78920b58e3fd9aa4538c42fffbc7e2d1d9a4c4fea45f8c1` |
| `runs/p25/compare_eval_postfix/eval.json` | 16042105 | `4e5cde3c0ea13b1e8f800eb320aff6456178d84fdfe72902aa1dccfea83eafca` |
| `runs/p25/compare_fixture_final/_worker_json/fixture/baseline__scene_0000.json` | 844215 | `32c9a63ff7c630f270cb4f37c614a70c52ff0c18b675ff0214367831fe639373` |
| `runs/p25/compare_fixture_final/_worker_json/fixture/candidate__scene_0000.json` | 864233 | `0fabcacc7c015b9262ba96363e49b9b32bac5be2a595623060e4cc1d9c2ff2a5` |
| `runs/p25/compare_fixture_final/_worker_json/fixture/candidate_static_outside__scene_0000.json` | 864269 | `99bd4c949dd880035686d7abcd2737f5ec3dfe1bc14a5a3a4f025526b41e0966` |
| `runs/p25/compare_fixture_final/fixture.json` | 4033006 | `452230802b4cb7b41d69534709e809888a059456107d5c803970e7c2a287407a` |
| `runs/p25/compare_tune_final/_worker_json/tune/baseline__p25_tune_101.json` | 842671 | `6a2c4d752a989bd04b513a3d02e7bcecd2b8ea12f734a98efb0d4a83d32351cf` |
| `runs/p25/compare_tune_final/_worker_json/tune/baseline__p25_tune_102.json` | 844543 | `0ce9b998710b9af09391476e4e42f3029211fb957b7e2cdb918ad1d7d9d1d4ae` |
| `runs/p25/compare_tune_final/_worker_json/tune/baseline__p25_tune_103.json` | 843115 | `49589e1f80b280c963a8ea74c7f148c12d51c8e10d0346923f488e22eafb8ff3` |
| `runs/p25/compare_tune_final/_worker_json/tune/candidate__p25_tune_101.json` | 862663 | `91557e573997970c0e70f1b6e9f12307a45de016bc39730150d6362a679b6af4` |
| `runs/p25/compare_tune_final/_worker_json/tune/candidate__p25_tune_102.json` | 864515 | `2c67275e33f53b72868f65a930b668d8691c5b4e20d84adb16787eb67ae20d67` |
| `runs/p25/compare_tune_final/_worker_json/tune/candidate__p25_tune_103.json` | 863089 | `4968fa207bcee50b79c729d14954f5e79b5c35905b3a33047ffe8a3987e2c5f6` |
| `runs/p25/compare_tune_final/_worker_json/tune/candidate_static_outside__p25_tune_101.json` | 862708 | `2eb17196c6aad66f4bc698c2741fc768481f98b801c34a9004201a450bda3988` |
| `runs/p25/compare_tune_final/_worker_json/tune/candidate_static_outside__p25_tune_102.json` | 864544 | `2e1c81bbc8dab1ee2991a6a3c396c0b0fb3467516e29d067fe0012b077be5f6f` |
| `runs/p25/compare_tune_final/_worker_json/tune/candidate_static_outside__p25_tune_103.json` | 863142 | `5c148a6ea3b6f06f70b2118a48dfc1b6ddd386d056d00162074ec646dd8f1459` |
| `runs/p25/compare_tune_final/tune.json` | 12078345 | `19ee07c4a42df885e748346183a23766f6053bda03d89a43c186e42efebbfd6f` |
| `runs/p25/diagnostics/diag_eval201.py` | 1427 | `008d6aa5c571203d4e0a90b25c8f46c3305c543652d7f7e2614dd9c187830ece` |
| `runs/p25/diagnostics/signed_bias.py` | 1426 | `de53b863bf5cbdd77de9f33abb22f00d25352012c9b6d5590e8348b776ae2efe` |
| `runs/p25/diagnostics_b/paired/fixture_final/_worker_json/fixture/baseline__scene_0000.json` | 400119 | `550373aba47ac2e810af869100c8602787a582c756d721ef50ecceffd019d755` |
| `runs/p25/diagnostics_b/paired/fixture_final/_worker_json/fixture/candidate__scene_0000.json` | 400065 | `633e89a59648ad04afdaed56c4f34cc44de6b070482823d28ba86072996d6305` |
| `runs/p25/diagnostics_b/paired/fixture_final/fixture.json` | 1118356 | `c1887112c47608c86cffe9ff8ddcb798737d14542b9b1af8831083dd01a63893` |
| `runs/p25/diagnostics_b/paired/tune/_worker_json/tune/baseline__p25_tune_101.json` | 398973 | `d4a0b8f1ec9ae6ae9105353359b16eb68b51ea9e6c9c5b333916f4223d5f0ab6` |
| `runs/p25/diagnostics_b/paired/tune/_worker_json/tune/baseline__p25_tune_102.json` | 399932 | `e71b58517772ddb268b5747e03b8ad8ee5e340c95ff342434a98d85be4cab803` |
| `runs/p25/diagnostics_b/paired/tune/_worker_json/tune/baseline__p25_tune_103.json` | 399477 | `2468e85beb8c89be8762695913db4b35395d4511843c71543eb4d76094207306` |
| `runs/p25/diagnostics_b/paired/tune/_worker_json/tune/candidate__p25_tune_101.json` | 398934 | `8fc057107a58baca51d9fb0d57d0ed5ca626fbc8323f43b322f849515be84792` |
| `runs/p25/diagnostics_b/paired/tune/_worker_json/tune/candidate__p25_tune_102.json` | 399897 | `2bb2016478b3cf8d4b032650a98d0b5d37f46f91fee64d6b377858b89564359a` |
| `runs/p25/diagnostics_b/paired/tune/_worker_json/tune/candidate__p25_tune_103.json` | 399464 | `3490f5ebf369e1e781a41035fc926a829e1932dd8e1faa3ac9958f1931fb2d36` |
| `runs/p25/diagnostics_b/paired/tune/tune.json` | 3341876 | `3d1e17bc1aaa5d90a6b0ce20f422be767964ba8e0876a24615fce5ac202decd9` |
| `runs/p25/diagnostics_b/paired/tune_final/_worker_json/tune/baseline__p25_tune_101.json` | 398979 | `bc0237b109bf70d30a03054affc541c7b6bda22169bb0f1b0ee7268097a3ee24` |
| `runs/p25/diagnostics_b/paired/tune_final/_worker_json/tune/baseline__p25_tune_102.json` | 399941 | `481e735087d1d6e90cf59351d6f1b96171c6d782f79691b986ea41ae7e40b572` |
| `runs/p25/diagnostics_b/paired/tune_final/_worker_json/tune/baseline__p25_tune_103.json` | 399491 | `b37becbcb763697b5a20e71811eb0013cd693ba05a6e876fcbc4d8f0c389eb49` |
| `runs/p25/diagnostics_b/paired/tune_final/_worker_json/tune/candidate__p25_tune_101.json` | 398936 | `6e5be52be2feed21caea9b43a304d9eca93fb7a52a753a31208aafe0d20cf468` |
| `runs/p25/diagnostics_b/paired/tune_final/_worker_json/tune/candidate__p25_tune_102.json` | 399889 | `5d809181eeb530a07a5194cab69f17423070527f2f69317fe4e4394acc08bb14` |
| `runs/p25/diagnostics_b/paired/tune_final/_worker_json/tune/candidate__p25_tune_103.json` | 399431 | `8ddfeb1c72cbfae0745e1e78b9ac2a6a806d5b78eb156088ed9ce8e2acc0eb1a` |
| `runs/p25/diagnostics_b/paired/tune_final/tune.json` | 3341866 | `3b3db37b940b531edcde5b47431800261b96d41114583d3e068958cac1d51687` |
| `runs/p25/diagnostics_b/paired/tune_v2/_worker_json/tune/baseline__p25_tune_101.json` | 398991 | `c7d0ba796c8a31d611dac06fe33f2b26be92850d68f54bde61dd1a510750b956` |
| `runs/p25/diagnostics_b/paired/tune_v2/_worker_json/tune/baseline__p25_tune_102.json` | 399931 | `1176f26428962f6643855db0814d2dde77e4cc659b95d1772e5b713d5501de37` |
| `runs/p25/diagnostics_b/paired/tune_v2/_worker_json/tune/baseline__p25_tune_103.json` | 399487 | `f880b819e9b5620940efd2cc93ebd42c939a1e2cf2d8776fd531252da7729c1c` |
| `runs/p25/diagnostics_b/paired/tune_v2/_worker_json/tune/candidate__p25_tune_101.json` | 398949 | `3cadc127f72793f6c1727e6c34451519af0533525da260da72e153b9722d82aa` |
| `runs/p25/diagnostics_b/paired/tune_v2/_worker_json/tune/candidate__p25_tune_102.json` | 399911 | `8e95d63f3935d2f70bdb13ec484b9e28720f06b9ed315f5746f791f3c5796e4f` |
| `runs/p25/diagnostics_b/paired/tune_v2/_worker_json/tune/candidate__p25_tune_103.json` | 399443 | `af2b66d6c46b0eb54a8152767f3bf39e865ddf732f14444b7dca5de90a697344` |
| `runs/p25/diagnostics_b/paired/tune_v2/tune.json` | 3341917 | `e84be2afcfd4b24619e64ea122808a35d7f0478b86be45e98f5c87a5f9abf2c3` |
| `runs/p25/sanity_baseline_vs_baseline/_worker_json/eval/baseline__p25_eval_201.json` | 399136 | `e6ab42ddf482596ed33c1c1195982aafcb8674c3e27f3c1e1984aab45fd58551` |
| `runs/p25/sanity_baseline_vs_baseline/_worker_json/eval/baseline__p25_eval_202.json` | 400232 | `6536fbc649a7b34d72e024a21e0c2394319eeedcd416095c2fe60366ec1de502` |
| `runs/p25/sanity_baseline_vs_baseline/_worker_json/eval/baseline__p25_eval_203.json` | 400672 | `37563a952637251e8ece917878445dda224c030169ddb97ce21268db1e07ad44` |
| `runs/p25/sanity_baseline_vs_baseline/_worker_json/eval/baseline__p25_eval_204.json` | 398836 | `a77d89d885144a4615d3dd64fc312da68e87e0f83cb1b0f763385f0d4d4aee53` |
| `runs/p25/sanity_baseline_vs_baseline/_worker_json/eval/baseline__p25_eval_205.json` | 399142 | `b08502f6706a281fdb6a22bdd4fcd72dfe09967be544dc057d23757ed2b9e854` |
| `runs/p25/sanity_baseline_vs_baseline/_worker_json/eval/baseline__p25_eval_206.json` | 399331 | `1e8754e4a053a90cc975338c0d540555dce153f7ea12174ffa0ed1c87641c07d` |
| `runs/p25/sanity_baseline_vs_baseline/_worker_json/eval/baseline_rerun__p25_eval_201.json` | 399136 | `e8719e51212d16d255e2b81d1b149b2e8b14f317704d220dbd5f2d6113b39e00` |
| `runs/p25/sanity_baseline_vs_baseline/_worker_json/eval/baseline_rerun__p25_eval_202.json` | 400223 | `98eea15233ec9510749033a5b7d4d0d0e35e673d8845648e9904dc4e4e5ec067` |
| `runs/p25/sanity_baseline_vs_baseline/_worker_json/eval/baseline_rerun__p25_eval_203.json` | 400689 | `97cba09c1399ebaf1a84119e075198a81f0c92a3f6631441462966f3fabd84ad` |
| `runs/p25/sanity_baseline_vs_baseline/_worker_json/eval/baseline_rerun__p25_eval_204.json` | 398844 | `50e93b8706d36f626b24d2759827e5a2e79b463e4f1376a576ab35ec58371981` |
| `runs/p25/sanity_baseline_vs_baseline/_worker_json/eval/baseline_rerun__p25_eval_205.json` | 399112 | `15514301296627e9919718c75d842c9bbeba7ea28d0b9444061984db2281c9f0` |
| `runs/p25/sanity_baseline_vs_baseline/_worker_json/eval/baseline_rerun__p25_eval_206.json` | 399316 | `fcf86fa455355185f8a9e974eb5ca9a6c2e79adae4442d24f950526ac8aa75f7` |
| `runs/p25/sanity_baseline_vs_baseline/eval.json` | 6683513 | `bc130cafa6438eb44822c2da97baa86823870f481299f83e61653632e4d63f57` |
| `runs/p25/scenes/eval/SCENE_PARAMS.json` | 2147 | `578db14c4f9ded3b1fb761bc748c30862256a06f13f86154d0b3658b041e119a` |
| `runs/p25/scenes/tune/SCENE_PARAMS.json` | 1190 | `c31f8ab0625193333bdb22c6078890aaacf76cf377487ebbe29703e7860fe92c` |
| `runs/p26/bench/ablation_fixedgen/_worker_json/p26_abl_fixedgen/baseline__p26_abl_3101.json` | 845810 | `1a8275bd3aaa6c92475d2de8d08c3b38478bab52a5246f3e4b0b65becd1848a6` |
| `runs/p26/bench/ablation_fixedgen/_worker_json/p26_abl_fixedgen/baseline__p26_abl_3102.json` | 844760 | `f269a3a25d0bf8095ab01202c96c36a832186143d389277d98dac5bf7d19eeee` |
| `runs/p26/bench/ablation_fixedgen/_worker_json/p26_abl_fixedgen/baseline__p26_abl_3103.json` | 844325 | `5e43623dc78021025e76ce4e85c98e83991f756f63fb18222a6a6072b73df2b5` |
| `runs/p26/bench/ablation_fixedgen/_worker_json/p26_abl_fixedgen/baseline__p26_abl_3104.json` | 845198 | `e35256943b029ec7dd9d8a68e3688823d6b104f154a0ce5dbdfa9328a1e62fc8` |
| `runs/p26/bench/ablation_fixedgen/p26_abl_fixedgen.json` | 5292999 | `0b183fdc50153f18ee1f1cc6b3396dcfa464c417f6a938761e7ad4ee7a6731b8` |
| `runs/p26/bench/ablation_legacygen/_worker_json/p26_abl_legacygen/baseline__p26_abl_3101.json` | 844697 | `b3f956c780086e8123f79a92a2015af2200dbb87cb7d43a2e08ffbf75734333d` |
| `runs/p26/bench/ablation_legacygen/_worker_json/p26_abl_legacygen/baseline__p26_abl_3102.json` | 843833 | `05da0c88606b39520a1813ec445da5e1fc7550573f5e979f2550e7e618e9a9a8` |
| `runs/p26/bench/ablation_legacygen/_worker_json/p26_abl_legacygen/baseline__p26_abl_3103.json` | 843651 | `7495d599d9977352758e704d4c26ba9549fc8ca339ccdf3925a1239e9a0d4432` |
| `runs/p26/bench/ablation_legacygen/_worker_json/p26_abl_legacygen/baseline__p26_abl_3104.json` | 844613 | `eb349f7cd3bdce561c817f420aef60ed446f45aec503748715661026fe92267c` |
| `runs/p26/bench/ablation_legacygen/p26_abl_legacygen.json` | 5290473 | `6e1c835dd071935540e67d92d73d75083a970dcde7dfaaf7688d5023679fdda7` |
| `runs/p26/bench/historical/_worker_json/eval/baseline__p25_eval_201.json` | 843031 | `347367324e163f3ea36d969fa671a5bf853f6aa82edc6580d0cf75dd72c71d87` |
| `runs/p26/bench/historical/_worker_json/eval/baseline__p25_eval_202.json` | 844432 | `d67a00f90492cbf31b14dabe699a2985e7463883518d8efd31d1f351320460d3` |
| `runs/p26/bench/historical/_worker_json/eval/baseline__p25_eval_203.json` | 844538 | `00d2f576d66ad1b32d813442d86c6c051072ee15ad38f43db9a802ea1f94a357` |
| `runs/p26/bench/historical/_worker_json/eval/baseline__p25_eval_204.json` | 842628 | `f3783aca3792335f8a21610832f918351110a2442a1eac42780bb454377bd66b` |
| `runs/p26/bench/historical/_worker_json/eval/baseline__p25_eval_205.json` | 843306 | `ab2d64068efb9315baf0b2f43b06eaa8b61a24214a9a9f193cf3a7d5c761a1d8` |
| `runs/p26/bench/historical/_worker_json/eval/baseline__p25_eval_206.json` | 843842 | `2aa99d837e062fcb0f1f595afab3f2161e14b6e2bebec2ad39d96a20ab055e7f` |
| `runs/p26/bench/historical/_worker_json/eval/candidate__p25_eval_201.json` | 863006 | `c82ab7aeddd86c791d3e9e16844820c75a6118ca1fdb5bf7e9a70fb6b4646906` |
| `runs/p26/bench/historical/_worker_json/eval/candidate__p25_eval_202.json` | 864395 | `fa40e8804350210328ed47c87b4c23b1a2066ef011d7626d6fc4a021695bd0aa` |
| `runs/p26/bench/historical/_worker_json/eval/candidate__p25_eval_203.json` | 864501 | `27019192873d20b3fe37bfcd38a4f0d6624ec72f6784cb21958859df786faaca` |
| `runs/p26/bench/historical/_worker_json/eval/candidate__p25_eval_204.json` | 862582 | `6ee47065fce0704b113f642cbbb94e449cded6af1fb851a57a005d52d39fef8e` |
| `runs/p26/bench/historical/_worker_json/eval/candidate__p25_eval_205.json` | 863247 | `02d32db5ca7c6e7ed5a3518e2321dc4d6e8d8f0679bff42a4597ca8505b50b1b` |
| `runs/p26/bench/historical/_worker_json/eval/candidate__p25_eval_206.json` | 863821 | `356038e67e986b98e684a6b5c218ccf583b68562dc05197fdcfaf6cb317c61b3` |
| `runs/p26/bench/historical/eval.json` | 16042162 | `a78804882ec52492d40914576b608fd6c0aef01f7fc8f6143c72416fe712df08` |
| `runs/p26/bench/test/_worker_json/p26_test/baseline__p26_test_3301.json` | 843465 | `360c0e93ff2efd4c82ddad69937fac72697ed44295be073436b2f7a0267d6594` |
| `runs/p26/bench/test/_worker_json/p26_test/baseline__p26_test_3302.json` | 842793 | `7253dec2824d8d7b15bff1b4b6e5d0b728e4c0811e6e0a70df50cd3468ec4a77` |
| `runs/p26/bench/test/_worker_json/p26_test/baseline__p26_test_3303.json` | 843817 | `4c08142970445884f8fff21e72b9471d56d36c8b98b0fc81d003addcc7683454` |
| `runs/p26/bench/test/_worker_json/p26_test/baseline__p26_test_3304.json` | 843740 | `ea296cdb97196a44442ea90cdc8ba1cb98cdfa2bab6700adf764eba3f55fb488` |
| `runs/p26/bench/test/_worker_json/p26_test/baseline__p26_test_3305.json` | 844816 | `711395d29df9391d01df748067644dad773d08298450f2631a8fb142c365cd62` |
| `runs/p26/bench/test/_worker_json/p26_test/baseline__p26_test_3306.json` | 846450 | `c7efb20a2007fd0ac15fd351e5498b422abeaa40a977fa83c55fb58abc95b0b2` |
| `runs/p26/bench/test/_worker_json/p26_test/baseline__p26_test_3307.json` | 841943 | `d33634e0b3ea7a15e3b074bdd63fd76922540c5a287f1a08b248cf22a743c3ad` |
| `runs/p26/bench/test/_worker_json/p26_test/baseline__p26_test_3308.json` | 845521 | `8860f593e1e774398d628fdc9cfd92b50a8678ed1bc10f6c0d1441637f7f1d6e` |
| `runs/p26/bench/test/_worker_json/p26_test/baseline__p26_test_3309.json` | 842398 | `f70eaa9c922d764732207faebb8969b4f3ab679fe7ceb20c01dd5dadce1740df` |
| `runs/p26/bench/test/_worker_json/p26_test/baseline__p26_test_3310.json` | 845741 | `a2f7fbf8332b9455690ef0243a3eacdca9ed22913db3867c272933a728c21cd1` |
| `runs/p26/bench/test/_worker_json/p26_test/p25cand__p26_test_3301.json` | 863404 | `ba9527bfddbe6e64073fc556a6000b4e2f223fd0d7c1f0d1361f59661f680e92` |
| `runs/p26/bench/test/_worker_json/p26_test/p25cand__p26_test_3302.json` | 862745 | `f0ada711e5d00ca203c329f070f2c5d5107346dafed7ed02c146c6f824e8dcef` |
| `runs/p26/bench/test/_worker_json/p26_test/p25cand__p26_test_3303.json` | 863769 | `1da2ff9fc6be0c839eb42cfceec57f9e3c155d1ff11dd6f56e5997dc5269f82f` |
| `runs/p26/bench/test/_worker_json/p26_test/p25cand__p26_test_3304.json` | 863686 | `67e45995a46eb29d5722c5d875ecc99f220575caf09fd202e535dd768a70af75` |
| `runs/p26/bench/test/_worker_json/p26_test/p25cand__p26_test_3305.json` | 864780 | `effde582e3843a3a2312d5f20b2b62b02d272dd759f6aa06b3c9bfe3b456e038` |
| `runs/p26/bench/test/_worker_json/p26_test/p25cand__p26_test_3306.json` | 866425 | `0c6327e8b36f5f3d435b3f4ccb02fc868769ac0a0dbed35888427b538a04ee76` |
| `runs/p26/bench/test/_worker_json/p26_test/p25cand__p26_test_3307.json` | 861890 | `59d455362e2e63bb0584b6ee5b80f11367a94e2de43a6078209685cc4764e297` |
| `runs/p26/bench/test/_worker_json/p26_test/p25cand__p26_test_3308.json` | 865504 | `77c1cf2359d38f0aca07be1a3ab08fdca99bc8f7576ec571829c099bdbf37aaa` |
| `runs/p26/bench/test/_worker_json/p26_test/p25cand__p26_test_3309.json` | 862356 | `458fa90ca3a2c88cc1dc95ce5b8ee1aa4b772431fa8efcb466e44d1778587549` |
| `runs/p26/bench/test/_worker_json/p26_test/p25cand__p26_test_3310.json` | 865723 | `de5362bc7f1bdc461a68bb6e3bfaba2c5aeddd6f9b1532bed746b5c10b4ed6f0` |
| `runs/p26/bench/test/p26_test.json` | 26756088 | `36759476554f8f672a64ac2dc3e2a9b548acb5b5f2ce3eb7fddeab85a4e06184` |
| `runs/p26/bench/test_subsets/in_family.json` | 13666931 | `469d5eecf06506b9f2030ccfca7fef62154e2bb80c38e3686fd1150aeac701dc` |
| `runs/p26/bench/test_subsets/ood_radius.json` | 3417786 | `5aa4133b36ce838dc49249ca73a91a6e66c2420bbe0f17bf3bbcda8195e5d28c` |
| `runs/p26/bench/tune/_worker_json/p26_tune/baseline__p26_tune_3101.json` | 844637 | `6f5db9861b3724de5bb6809e66be7f76d786cdde2f72996761ac134a87cc0303` |
| `runs/p26/bench/tune/_worker_json/p26_tune/baseline__p26_tune_3102.json` | 842260 | `22c18996c93b11e3f39aca3803f21295c1d7a6a7ea9202c2928ca0795c5f8e0f` |
| `runs/p26/bench/tune/_worker_json/p26_tune/baseline__p26_tune_3103.json` | 843847 | `13c4a37b05b96e5c42cd2f94881a82115bc27b9aa7a125b8fddfcc04e491566e` |
| `runs/p26/bench/tune/_worker_json/p26_tune/baseline__p26_tune_3104.json` | 843227 | `e7e9eea260a81e9253e71c06d101214b258ff1c752eea92a75f60952d5dfbcba` |
| `runs/p26/bench/tune/_worker_json/p26_tune/p25cand__p26_tune_3101.json` | 864579 | `6b168cc164e706161c180c6b283821939d9458f7616053e516de207887c83c83` |
| `runs/p26/bench/tune/_worker_json/p26_tune/p25cand__p26_tune_3102.json` | 862226 | `121f3d18d6a1e4bb985ec58d8b2136ad31685a2ac537726d45d84639489d37ed` |
| `runs/p26/bench/tune/_worker_json/p26_tune/p25cand__p26_tune_3103.json` | 863820 | `75d3795a1daa5043b0ee760377ad605dbfec1fcb8a018b4be8c041c103820dee` |
| `runs/p26/bench/tune/_worker_json/p26_tune/p25cand__p26_tune_3104.json` | 863188 | `46b842af4e6125c0350dd3975fbd62695ddedd9b7995b8fdc0bf7380f7839e3f` |
| `runs/p26/bench/tune/p26_tune.json` | 10692842 | `2e88c7e616e2ebf615cfd0a5fdf27a5e356767b672f28d32c62a1cf1941191e9` |
| `runs/p26/bench/tune_sanity/_worker_json/p26_tune/baseline__p26_tune_3101.json` | 844625 | `7b60ef0ba1295a8f3c93c2a6e55fb632832ddf251d339d945cfefcffaaa8a91e` |
| `runs/p26/bench/tune_sanity/_worker_json/p26_tune/baseline__p26_tune_3102.json` | 842261 | `c2b27dd7a933f8f8881b29b8122a6185619995c0458ba485507accae2c85f03c` |
| `runs/p26/bench/tune_sanity/_worker_json/p26_tune/baseline__p26_tune_3103.json` | 843848 | `07b381c12b55e2728e03d981d04ae14c21e9b0acad1f7870c0a672d28499c679` |
| `runs/p26/bench/tune_sanity/_worker_json/p26_tune/baseline__p26_tune_3104.json` | 843232 | `99cda83a420d0be8d203719e85dcce777fcd3b80101faa361e90537130444335` |
| `runs/p26/bench/tune_sanity/_worker_json/p26_tune/baseline_rerun__p26_tune_3101.json` | 844627 | `7516886f9733d53b5915edef3fd9ac3ed11507556f910a0be205a7c7a318f654` |
| `runs/p26/bench/tune_sanity/_worker_json/p26_tune/baseline_rerun__p26_tune_3102.json` | 842284 | `8dcbc3e5dee2b4dd717136d41e2f86ef6252ca445414a7af6531f6fac472837a` |
| `runs/p26/bench/tune_sanity/_worker_json/p26_tune/baseline_rerun__p26_tune_3103.json` | 843844 | `ebc4a7b9d37d1a2c1ab1da514a7b682d1b1d482c02ad1cca1c8079f69af56d03` |
| `runs/p26/bench/tune_sanity/_worker_json/p26_tune/baseline_rerun__p26_tune_3104.json` | 843228 | `3b722f0cc08e6eb5eb35ff7782eb49994e69352f48c1d9ae58be70a0d52d8624` |
| `runs/p26/bench/tune_sanity/p26_tune.json` | 10566915 | `e96e63b60a146df23c02c8e535e3567ddbb5c6c5bd0c0b40730fb9a70ccaca7f` |
| `runs/p26/bench/val/_worker_json/p26_val/baseline__p26_val_3201.json` | 843273 | `2a80fbd79a8f0169b61df6e15511cc738727e80e9ba6666cceaa4c4345b2233b` |
| `runs/p26/bench/val/_worker_json/p26_val/baseline__p26_val_3202.json` | 845131 | `6d56b966d2599cbec1076e616de1a34176ee870d3bca105b3f405f1595fe3cff` |
| `runs/p26/bench/val/_worker_json/p26_val/baseline__p26_val_3203.json` | 842502 | `0ab550fc7f97511f9e7aff97fdfb3c2bc896cd9e70f793b6b3eb8c3ce29eede0` |
| `runs/p26/bench/val/_worker_json/p26_val/baseline__p26_val_3204.json` | 844561 | `5a8075e08622b114f0f6c837493d1cfd10c86d8d4f401fa3e4c906be8fc59852` |
| `runs/p26/bench/val/_worker_json/p26_val/baseline__p26_val_3205.json` | 846632 | `61cc2d735d000ca1d80817e86ff43d06b35f94d12b335556bdb4119b348f7de0` |
| `runs/p26/bench/val/_worker_json/p26_val/baseline__p26_val_3206.json` | 842457 | `b62bddba505a32ae4665a521479ca95c76e9a216cff82ba18e6feaeb0db5848e` |
| `runs/p26/bench/val/_worker_json/p26_val/p25cand__p26_val_3201.json` | 863246 | `f7c50f80a0b07e3495a1ad6a5bf12dea3259c23e968662eae79213f8200e399a` |
| `runs/p26/bench/val/_worker_json/p26_val/p25cand__p26_val_3202.json` | 865026 | `9009837f618ccae80cd970c81cd2982e7dc29a3d0b409d5c122f66f39bc3fc7e` |
| `runs/p26/bench/val/_worker_json/p26_val/p25cand__p26_val_3203.json` | 862435 | `4c87660c30f51cd96c3ee419fdb90b4d7e54f7c70bdcab7c5321fb64a8975dbc` |
| `runs/p26/bench/val/_worker_json/p26_val/p25cand__p26_val_3204.json` | 864523 | `f435c9fe3b356a745309c7d0e472598aabf5c6291696c8b3ebbd78e2b4c10188` |
| `runs/p26/bench/val/_worker_json/p26_val/p25cand__p26_val_3205.json` | 866583 | `3b5057ee68259f6ef4d486b1c7cfd4a8498c4e745f201eed3adce79102c0b23a` |
| `runs/p26/bench/val/_worker_json/p26_val/p25cand__p26_val_3206.json` | 862354 | `db861304f4f599097b5009a7e73c098d30acb90eb8b10a7a8a0b23ab205ba542` |
| `runs/p26/bench/val/p26_val.json` | 16045645 | `8481c8d4bb2b2cf46c78fcefc3086a81c6dee9917e7ac35637632ba1c2297cd3` |
| `runs/p26/dev/diag_tune_p25cand.json` | 2356 | `5788887e5f281205edc42c862628a3922e455a6bdd6f30a46aebaff673196c32` |
| `runs/p26/dev/diag_under_tune.json` | 624 | `2692c7a92679fb7d78e771f4a7e64c30309ff88a40c4e3f907f08cfbed2d972d` |
| `runs/p26/reliability/latency_final.json` | 558688 | `a7f2577d14d997162c432dcec4ec93af287a987ae465ff704648e518389bd9a3` |
| `runs/p26/reliability/latency_final_worker/baseline_r0.json` | 2969 | `6fe48a1f6e47b9e3f01546451a31e6aa7027fd7e072c2a18ef2b03c0ceecde5a` |
| `runs/p26/reliability/latency_final_worker/baseline_r1.json` | 2968 | `ec9c2217012f41e9eb67bac2384d33c560589f996191fab77da4b19aa5f21e04` |
| `runs/p26/reliability/latency_final_worker/baseline_r2.json` | 2973 | `7436293b6c18902d5d774f4d4068d3028c10951c8bb7acea489fa33bdf55cd03` |
| `runs/p26/reliability/latency_final_worker/baseline_r3.json` | 2988 | `c7f75ebd05dff165eeb281218326e1ef35c215c4d08f384758fdd48704bfdb0b` |
| `runs/p26/reliability/latency_final_worker/baseline_r4.json` | 2972 | `ad1a34f93f9d5ffaacc54d32cf844017131b30b66c9385c3dab15a4016316d67` |
| `runs/p26/reliability/latency_final_worker/baseline_r5.json` | 2984 | `b4d9ce0c06e621fbcf8429149ad0a91c12007cd6f81de04bb44549fffbf6d49c` |
| `runs/p26/reliability/latency_final_worker/baseline_r6.json` | 2969 | `668eca884895c36df0e9d1b972f19a6293c71442fb0214af4c29f1a7210cb7bf` |
| `runs/p26/reliability/latency_final_worker/baseline_r7.json` | 2975 | `ff3f30d7b2d3682a3a6ab313730c497fa3c601c6b852b7c8374861202cbe7afd` |
| `runs/p26/reliability/latency_final_worker/baseline_r8.json` | 2982 | `421f2e5bc89003110e83feb5ccf04037313c8e6158861773353a47e3ba836798` |
| `runs/p26/reliability/latency_final_worker/baseline_r9.json` | 2968 | `41fef7039ec9dd17b0f61aba79d4e403ecb4901eef6dad681455116f3f52965c` |
| `runs/p26/reliability/latency_final_worker/candidate_r0.json` | 2932 | `0a183926709e0eea41ec451bcd10d67d097fc28d87788ac6c1bf396629bb7f2a` |
| `runs/p26/reliability/latency_final_worker/candidate_r1.json` | 2917 | `962f5c562e7375b758798604b3386f02524ff2bd09efcc2d30699d29488cb038` |
| `runs/p26/reliability/latency_final_worker/candidate_r2.json` | 2945 | `96ebb43ca0b02d07c7d1a2dc8f84cc6ef0a6ddb92bca1d3ca5cbb8f9c4201c5d` |
| `runs/p26/reliability/latency_final_worker/candidate_r3.json` | 2933 | `c93f520c6cc23eca8598d75121641557b6e91c35f172a90eecfde14fd8ecb3d0` |
| `runs/p26/reliability/latency_final_worker/candidate_r4.json` | 2936 | `c37d7bbc76207443d9b01a8314a7a6a1ecde5f4fb2c3decd357877b2b4bcf3ac` |
| `runs/p26/reliability/latency_final_worker/candidate_r5.json` | 2934 | `aaecd2bceaa2742b94acae03a191cbb215f448f975242e02b38996b6b567f93e` |
| `runs/p26/reliability/latency_final_worker/candidate_r6.json` | 2933 | `b20d422345c3f0aeb6e597420521f8667872faab84a4d8cf0ca02cbc7e2dbd59` |
| `runs/p26/reliability/latency_final_worker/candidate_r7.json` | 2948 | `34a9b904794dc1ae28c5c8d9cb4ad5678a09d1503d246b09f18adff92255e93b` |
| `runs/p26/reliability/latency_final_worker/candidate_r8.json` | 2939 | `ff921815da8530b17b35321e674119d957402479438c8ab9135e46bd140f44c1` |
| `runs/p26/reliability/latency_final_worker/candidate_r9.json` | 2931 | `f76f69486f8c04c1012e096c65e643753f5f9f0ebb50fb57c66bf8f0afb0955d` |
| `runs/p26/reliability/latency_validation.json` | 26125 | `535ef5603cdda4f24f01f6de8d7b0f0ed323f323ea28f77959ab74209f4483da` |
| `runs/p26/reliability/latency_validation_worker/baseline_r0.json` | 1300 | `00ceb463104f4ed827c0a2001181ec31cf84ffa20bf981144d406ff6a5efe405` |
| `runs/p26/reliability/latency_validation_worker/baseline_r1.json` | 1295 | `5e5dd0664d085dee24b731b4c6596436c6c0de3dd84dd840b5b400def836107a` |
| `runs/p26/reliability/latency_validation_worker/candidate_r0.json` | 1257 | `37f8c8fb0b6a0055acf71d736698be763c305d2299a3022ed3d4c5deebee7e09` |
| `runs/p26/reliability/latency_validation_worker/candidate_r1.json` | 1264 | `2c51699b0945f41ff11655c52845a3eaa62bd2adc6ee4d7f129289c607c4c208` |
| `runs/p26/reliability/lead_stress_current.json` | 23687 | `5d73fdbcf1e11b6dc8b3d96bb1c1b81fdf17cf77cf36eafffde3c531a5e64fac` |
| `runs/p26/reliability/lead_stress_legacy.json` | 24285 | `eab2d5d44bc848fd4b26b323dd390de070f7e5bb2735d40694f27bbceefb810b` |
| `runs/p26/reliability/server_tests_loop.sh` | 725 | `2a40674bd29ea28544b7813577c584bb0569752b46957823ddc7142bfb32b0ad` |
| `runs/p26/reliability/stress_after.json` | 102200 | `3bbb705f00c39b06afa28c3d37fe9311d591d8a0015798c524fd99de50089054` |
| `runs/p26/reliability/stress_before.json` | 128424 | `c1c48a78b713f1746c03267a5029471cb630a7b7589d2a79d457279ebaa443d8` |
| `runs/p26/scenes/ablation_fixedgen/SCENE_PARAMS.json` | 1848 | `2d078e443408e51ab26fa2a73b43fa8f8c0340852f51feeece78c1d7d8e5c5b2` |
| `runs/p26/scenes/ablation_legacygen/SCENE_PARAMS.json` | 1835 | `b95a35e0672bc1b0a37ea8170c32ba35ca5e343b80fd08ced933da89bb1cf2fc` |
| `runs/p26/scenes/rig_check_ablation_fixedgen.json` | 1231 | `af84d25ef5b7ff4888a2fa80b7d78857d14c7216d8eee735ba308269c9ee66de` |
| `runs/p26/scenes/rig_check_ablation_legacygen.json` | 1232 | `eacf8abec11628c58ad74c6427b0ff53a41f795c7e91ff8c5105047faa58f8c5` |
| `runs/p26/scenes/rig_check_test.json` | 2736 | `12f483e370860a0db53fdd4ffc82b9b9d64903f183eaae7ab9804a096b57fd1c` |
| `runs/p26/scenes/rig_check_tune.json` | 1218 | `4a7763fcacb9fefd20159b590732288411c612de0d05cac141f715886c986773` |
| `runs/p26/scenes/rig_check_val.json` | 1717 | `431e7686d17e464613ce92ef784b4172ca914153b2a67d08e9f990d3ecd40254` |
| `runs/p26/scenes/test/SCENE_PARAMS.json` | 63627 | `042c55475607709b85b692e86ae2e85bd072fde2109e30e1f72dd92f32edd2f7` |
| `runs/p26/scenes/tune/SCENE_PARAMS.json` | 25856 | `0daa9ac0acecba8388f67f28d5a8c4d3aa80766210108914d14e8ae467f50491` |
| `runs/p26/scenes/val/SCENE_PARAMS.json` | 38405 | `aa9fc0da10a4578c503ca14694822507649804b3012fa993fa06e80640c35255` |
| `runs/p3g0/cpu_smoke/run_20261123T132206Z/RUN_MANIFEST.json` | 3865 | `5732e80eaeb067eb1c6a980fea1d48dafc804853003a5894227828b46443baca` |
| `runs/p3g0/cpu_smoke/run_20261123T133324Z/RUN_MANIFEST.json` | 3796 | `0d215b3209fce0fac5adcec8ce188909f1824adcc113d41ced9eec4ec2176861` |
| `runs/p3g0/cpu_smoke/run_20261123T135911Z/RUN_MANIFEST.json` | 3796 | `0d7f63433bd761d477d3addd3d31dc0abbafa8b41f7fb1a8e3880a5c5c090c15` |
| `runs/p3g0/cpu_smoke/run_20261123T140722Z/RUN_MANIFEST.json` | 3796 | `1b7fede228a785fb45df3e3e0f2114e0d9728493afb4125e7ddf720a0b656858` |
| `runs/p3g0/cpu_smoke/run_20261123T142552Z/RUN_MANIFEST.json` | 3882 | `57eb23e06e918a069e7b44419209109f6809484fc5014d9b3d22b182f749f5d7` |
| `runs/p3g0/cpu_smoke/run_20261123T143355Z/RUN_MANIFEST.json` | 3882 | `6803020ebcec355c47abf2081531ff3e76862bd6e7463622f60d0d5bcad6b0d9` |
| `runs/p3g0/cpu_smoke/superseded/accidental_run_x_not_here/RUN_MANIFEST.json` | 3842 | `d20aca78adc211d604d0d06025b0f5248f28bc1c5779dbf71b2be6db082026f4` |
| `runs/p3g0/cpu_smoke/superseded/run_20261123T131247Z/RUN_MANIFEST.json` | 3865 | `18a761e6a6c59c578891ec177bd61b9107df7c5f92487d8f6cabe0c08d80a9b5` |

## 5. Excluded `docs/logs/` (351 files, historical)

`priv refs` is the count of lines or occurrences containing a private absolute path or username in that log. Such logs must not be published unmodified. They are kept here, unmodified, so the hashes cited in `docs/*.md` can be checked locally.

| File | Bytes | sha256 | priv refs |
|---|---:|---|---:|
| `docs/logs/p25_ac3_eval_final.log` | 6765 | `2e6e0b4fe540026604827e8a25a8f1b27838e85fbb995a92827461be4a4370bf` | 18 |
| `docs/logs/p25_ac3_fixture_final.log` | 4202 | `5468bd74ecf748f118d126e5510dfd7fe3fe5356870310c691b55f5a9810195b` | 3 |
| `docs/logs/p25_ac3_reanalysis.log` | 2346 | `166268870405e680668b4dbb406fd835ba9760d2b2e9271b90edf43fef9c3114` | 0 |
| `docs/logs/p25_ac3_tune_final.log` | 5216 | `9c6c327a6929bcd0bc32573cfe28e2d9357d1e834df77d3eee9381452cc4a7a8` | 9 |
| `docs/logs/p25_ac3_unit.log` | 99 | `a4919628177205c74721013f1bb22b6b32c891a20fcf300853330bcb15ba7fc0` | 0 |
| `docs/logs/p25_ac_a2_bench.log` | 44 | `ca82c30f3199029faa73e590f95e4ada642c70115dc68016b39a8545e9c36109` | 0 |
| `docs/logs/p25_ac_a2_bench_after_numpy_default.log` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | 0 |
| `docs/logs/p25_ac_a2_eval.log` | 657 | `3d5ef3927b3ec9127ad6e34e998709936a7bc1a6b16ffc937938e134c7d3d694` | 0 |
| `docs/logs/p25_ac_a2_eval_oracle_ablation.log` | 685 | `ad7674b7f5dc38b4feaa975bfcff81e4a9db6541842b30ec0a728337a1a38b87` | 0 |
| `docs/logs/p25_ac_a2_fixture_regen.log` | 934 | `8012d353add72933689f759fe8575ca129daebbfb89c93567b03312293ed96be` | 0 |
| `docs/logs/p25_ac_a2_make_collect.log` | 462 | `0405d06a1e5b181c55340ccdc6a963242032304bf2118db5e2729f22973ade6c` | 0 |
| `docs/logs/p25_ac_a2_test_perception_prints.log` | 828 | `249c95d9c811915e18e489b3c3567ff7f4944c3cd12e5891488cb620adc89475` | 0 |
| `docs/logs/p25_ac_a2_train_bev_dry_run.log` | 5171 | `f67a3cd46b876def34e63f904dd8ec9edf1cc2e0f315b53d498561c76a4ccb1d` | 2 |
| `docs/logs/p25_ac_a2_train_renderer_dry_run.log` | 5112 | `2f7dc394b8fe15e3a7e23c6c5944e866fe9458a16ed07ee77b8dcc946bb3422d` | 2 |
| `docs/logs/p25_ac_baseline_eval.log` | 7307 | `64e11dba06e92f023c2d6e60507f4d691eb3d7a5c8390ace06465357246f09d5` | 6 |
| `docs/logs/p25_ac_baseline_fixture.log` | 6411 | `c22e44b7b1ea34176b792957f5317730e01730090e4dc9d6045923c3df65b5ce` | 1 |
| `docs/logs/p25_ac_baseline_tune.log` | 6761 | `e9f40bb431500dce07d0610e788f2e599b9adb8f890e38bc1a49617341e7f6e4` | 3 |
| `docs/logs/p25_ac_check_dataset_fixture_a1.log` | 250 | `e0ce3bbe57bf06876808f1044c340a386f889c2cec1f730f3f0a1bd93f79ea93` | 0 |
| `docs/logs/p25_ac_check_dataset_scenes_eval.log` | 825 | `4977960454c6f1eb867babd2db0376555b7e55c3098f1e160ede5386564cd843` | 0 |
| `docs/logs/p25_ac_check_dataset_scenes_tune.log` | 486 | `6685dd6df71f21f1df265fe46541d1701413b54af46ccd9aa4a48d689e047241` | 0 |
| `docs/logs/p25_ac_compare_baseline_vs_candidate_eval.log` | 16425 | `11a2f1d5ce60580d82e161a786a7b6e04bc43a27a1ffb9e42ed779c928d27c23` | 12 |
| `docs/logs/p25_ac_compare_baseline_vs_candidate_fixture.log` | 14731 | `e6684cca657093d7c3a1291b6724188d6dd51fc9ad9e50d22ca61938622242a2` | 2 |
| `docs/logs/p25_ac_compare_baseline_vs_candidate_tune.log` | 15408 | `16e98900e1c5e623573e118a124e047f89c7c3f4c2e270d9271900264f1910ca` | 6 |
| `docs/logs/p25_ac_diag_eval201_tracks.log` | 7385 | `f4dc5360e07dfb68499a39d64f7cb4222edf47b5bfc7421d79fbe2d391b68aee` | 0 |
| `docs/logs/p25_ac_diag_signed_bias_fixture.log` | 388 | `76bdff62ee358b04231cf0da1d4cc9eedda96c2ef98f33aa3307fcafa6943ce8` | 0 |
| `docs/logs/p25_ac_pytest_a1_rawrun.log` | 33019 | `59079809e8f6fe6502ff099f3c71d64e2edb3e0065e0223011f69552e130b773` | 3 |
| `docs/logs/p25_ac_sanity_baseline_vs_baseline_eval.log` | 4720 | `d3db3ccaf68d1d44f49ce6aa057a1fcab3c427d87c90f0582fe6de7216074ccc` | 12 |
| `docs/logs/p25_ac_sanity_check.log` | 437 | `ec0f9b04b562f956aa86eb9475e626b16ca488f92e68d68ddb35af9e2e20093c` | 0 |
| `docs/logs/p25_ac_scenes_eval.log` | 1809 | `3222cfc41ca0a2128cdad2d4d8518fd39c78120be4eeb268288c7d3b0adfd3d4` | 2 |
| `docs/logs/p25_ac_scenes_tune.log` | 1137 | `123ea367d1b103851b22178a0c32a0808624878ab002a5ce7b5641ec881d0ae7` | 2 |
| `docs/logs/p25_ac_smoke_a1.log` | 6572 | `01c14daefb125ecac12d2f708f7525bc0482687888c522e6fbe71aceaf911c8e` | 0 |
| `docs/logs/p25_ac_smoke_final.log` | 1680 | `afa68074397ec4db2cf9494fc487fe02f7a165cda16377e51b8c0e5ec5775ea6` | 1 |
| `docs/logs/p25_ac_unit_tests.log` | 111 | `e6ebe3d84200cff78675cb14be068aa766a60561969f64a76e267a2f145a4d8b` | 0 |
| `docs/logs/p25_b2_baseline_geom.log` | 120 | `6b908b23f7aad0f9114707f9079e03cdf3e8229e4eca42d30a9258df6247e65c` | 0 |
| `docs/logs/p25_b2_diff.log` | 11127 | `0e92fb7e1b2b94c1846b72754315be1477860f2df811483049578bddab4d11e2` | 2 |
| `docs/logs/p25_b2_env.log` | 15 | `1f7ece38211aaaed8f2a688afdccc47c4830045a396bb830d654c54fc6f3ff1a` | 0 |
| `docs/logs/p25_b2_eol.log` | 1381 | `3cf5233d26bbe8826e71d4400a60cf8ddab1c467433de9ec14061e21d33986d0` | 2 |
| `docs/logs/p25_b2_grep.log` | 6938 | `53df9faae0e08d291cd5b31aa1052540008a19e090e08b0d387e1f1da805768e` | 0 |
| `docs/logs/p25_b2_ls.log` | 395 | `fb8de7a3677658b39301d81cb99f595942ba88a992d083c1ab8592dcf027e386` | 0 |
| `docs/logs/p25_b2_make.log` | 877 | `ef92b3ab32d7e9c49c06937fdc49bcd736bb8003002d137d7468d60eba816911` | 0 |
| `docs/logs/p25_b2_pipeline.diff` | 321 | `18c7a58e498a630ffab399de64e338d3c7cb42570c38c60d2c707d7c83dcb450` | 0 |
| `docs/logs/p25_b2_probe_after.log` | 136 | `fd849226e365af431e7d2b5966b9578535085f84828eaeffa6348fcb30ac3ff0` | 0 |
| `docs/logs/p25_b2_probe_before.log` | 150 | `4f1df373e7fa93f48e3489dcc495fc16f45901ea401bc270db42b1d9f9c07ab5` | 0 |
| `docs/logs/p25_b2_prov_timing.log` | 93 | `5d3881d41d31b99fc1f90cc20585869338405713390d97d9966ae1cf8aba7e60` | 0 |
| `docs/logs/p25_b2_sha_before.log` | 308 | `ecc8023312d1bddc8e784cc20127b9589ed9e76837291518df131e859c1f2590` | 0 |
| `docs/logs/p25_b2_smoke.log` | 1661 | `44f43fb8bfc9a9d54971bc311a37661b6409bc51773392b17adcc933b15ca4bb` | 1 |
| `docs/logs/p25_b2_test_after_fix.log` | 120 | `7a6e655774a3ffdbfb3bfc6220b746edb5cfd669fd00afdbd2d2f2141d408b33` | 0 |
| `docs/logs/p25_b2_test_before_fix.log` | 6583 | `005030fb3ada5583e3ddb2255d95e5858a5e84848ef3407cad63ec4c5ebfc5d6` | 0 |
| `docs/logs/p25_b2_timing_probe.log` | 112 | `acf48938d396ff5ffc5acb471f37aecaabf42d8139b66cd956da8f5ec86a4812` | 0 |
| `docs/logs/p25_b2_wc.log` | 186 | `9cf2463d830a77829cb7b30dedc816b04a261302393d9c9d8ef7ee76f3789052` | 0 |
| `docs/logs/p25_b_b2_depth_error.log` | 4001 | `54a69ccaffeb0750d31889b543c3c2e2e278cd7aea4e6ad7c6de214130bd968a` | 1 |
| `docs/logs/p25_b_b2b_bottom_band.log` | 6966 | `c4699c5ccaa9a9e33c976e05a7fed9cb4ea066b1cf6da595476f934e177af381` | 1 |
| `docs/logs/p25_b_b4_gate_attribution.log` | 3365 | `a8e5eb3f93fbed2b81ea528cdf9b5526343ac9c51e9e58d5c7c1a1dcfa0f9a9b` | 1 |
| `docs/logs/p25_b_b4b_fragmentation.log` | 811 | `19a07a1e14d9d8a061394be71eb7348d8c69544067f13f8dc0a037b80aeb80ca` | 1 |
| `docs/logs/p25_b_b4c_moving_gate.log` | 4384 | `9ebff58f7c0f7cb10e3c00488d42c1cb6c04c91bd931316710f01068c9440db2` | 0 |
| `docs/logs/p25_b_b5_ego_motion.log` | 370 | `cb4dd19d1ce754464d85f12e9ffe4c583a1d98c8da04b3c127dce9ec22c4858c` | 0 |
| `docs/logs/p25_b_b5b_warp_drift.log` | 285 | `5ca5f940db6399fccf5e2745716a34eee9e4c43d1f0bc1739ba4c67ba0ac08bd` | 0 |
| `docs/logs/p25_b_b5c_bilinear_proto.log` | 268 | `c3f6d1b83cff4b78903e5d7b72f4c5670bdbb4558d854a4f4c1571d0c2d1a4d5` | 0 |
| `docs/logs/p25_b_b6_masks.log` | 993 | `b9b30ee6ab3d3fb0789fc97bd9d26e14ed5d224023baf22ea573d3e4ac90c56d` | 0 |
| `docs/logs/p25_b_final_smoke.log` | 1669 | `565ea59d4443a395ca7eef929ced140dc59fc5bff700f67a0bed76e670cb7ee6` | 1 |
| `docs/logs/p25_b_harness_fixture_final.log` | 14718 | `4761c86512184bb6d372c0cacd1fb42a258ab1ed8fe0c82fbf4a6feb8b427fc8` | 2 |
| `docs/logs/p25_b_harness_tune.log` | 15258 | `2ea6927a4c96e73e787bb50b3a54015f87903d96ebd69b4418082bdcedfb61c5` | 6 |
| `docs/logs/p25_b_harness_tune_final.log` | 15391 | `7deb26567d7d5faceb30e83223efb3d0284904df2e96f006dcdfc8ee600035c5` | 6 |
| `docs/logs/p25_b_harness_tune_v2.log` | 15278 | `aebc66ec6813bcf994fb8510c50a4ecb9399c9a1b1a97b594a5f355c30d7430e` | 6 |
| `docs/logs/p25_b_post_smoke.log` | 1669 | `ef49734ed316f70e33f478944b7c0f4dfe3d0bffd76f58e54a4d126af3b56d7b` | 1 |
| `docs/logs/p25_b_pre_smoke.log` | 1679 | `013b9c88f1083c6712d1874f248c44674004221d9a0b6bf86ef0cb4f8a66c062` | 1 |
| `docs/logs/p25_e_cpu_latency.log` | 441 | `18292a608e1f5300365ac9ff66c84be311fe3b97dd534b5abb69189fd9f71158` | 0 |
| `docs/logs/p25_e_dryrun_train_bev.log` | 5074 | `4f8dad497e1dab18856d7914a3e7033b5c10200107116b26bf2ab7e5c14bf6e9` | 2 |
| `docs/logs/p25_e_dryrun_train_renderer.log` | 5011 | `9ab2758e06523851a40340984b4094a9231772487bb0bf22ded3ddbca985d949` | 2 |
| `docs/logs/p25_e_five_formerly_skipped.log` | 852 | `0cfd1c9dfec9664c1d2125e5250950b8e649e155512c14d02e5f84f07e75e337` | 2 |
| `docs/logs/p25_e_gate_exit_codes.log` | 2035 | `11228cdf5f33c299729b2ee06565e3595fc7d3affa485824c813d197ce8482e7` | 4 |
| `docs/logs/p25_e_install_torch_cpu.log` | 2356 | `12988d3568d72fcf650a506616ca69a9bf42389e9e2de8399aeefae14333b814` | 0 |
| `docs/logs/p25_e_load_before_timing.log` | 124 | `240112e7b42a37365b15841223b6913ffb447f787a5d0ebd6043aa4096ff734e` | 0 |
| `docs/logs/p25_e_make_smoke.log` | 1582 | `97067021a54798c7dd950e1df64f64292e65ab8d423f4193dfcf0f8a7cd1bb3d` | 1 |
| `docs/logs/p25_e_post_install_pip_list.log` | 1351 | `783c39e9cda8c82565ee92f39fcd3169b0a694f012aa2be8494ae57b995d9c81` | 1 |
| `docs/logs/p25_e_pre_install_pip_list.log` | 1110 | `0f4db3cf209814aa27901337248f6fbf83d4aad5627aca308ea552b5ab226993` | 1 |
| `docs/logs/p25_e_resize_convention.log` | 635 | `d2e45f5a435d121f719644a6b773a77669599606ef866ca5e702e67d9ad2b103` | 0 |
| `docs/logs/p25_e_shape_check.json` | 7628 | `087937325b5f0916352d0d1bad9bd14bc8b4984a74f0c05aceb5a91eb5115a0f` | 1 |
| `docs/logs/p25_e_shape_check.log` | 4088 | `861bcdb545d45230823f416d1ce31fe2b087cdc505bb123aadaf1e3deff92672` | 1 |
| `docs/logs/p25_lead_backpressure_rerun.log` | 145 | `9faa3c17b4a97bf0cd6b515fdff143154457e847c27aad2b5924fddab12e4f74` | 0 |
| `docs/logs/p25_lead_eval_postfix.log` | 4508 | `07d211de94b8f44b1878b7d247c0aa33653bff04f560412e10cd7459f47107c9` | 12 |
| `docs/logs/p25_lead_final_smoke.log` | 3699 | `33bbab9b6579b6cee1c330e18932a4fc43504fbfecb558f09dd7c0bb4d0e8620` | 2 |
| `docs/logs/p25_lead_final_smoke2.log` | 1672 | `5a8d26000b8040b28c21eb9f7d479eabc12684d6d6accc6f79a808d528733756` | 1 |
| `docs/logs/p25_lead_gate_bev.log` | 503 | `2de392a473e9982b626ab4da3da8a056e65a5fb0bb970a2cb7bca5aeba64362b` | 2 |
| `docs/logs/p25_lead_gate_rend.log` | 507 | `493ef69c7a08fbcb1a15dc3f4b1367e1d0f2a421c8978a3a0dfefd1b85976a96` | 2 |
| `docs/logs/p25_pre_smoke.log` | 1593 | `6079a643c96e02a153453682259abf1ddc421bc4dba33951c40b7698d22c87ae` | 1 |
| `docs/logs/p25_r2_checks_misc.log` | 10346 | `d55ec266e9cbf78f828900304f001fb97b48feec55ef6a4533b0135d80f36b1a` | 4 |
| `docs/logs/p25_r2_commands.log` | 2718 | `d25d5ad9f18e8a0a12a75acace9a48ea5cd1bb25fbb61ba2b32c27dffacec0ff` | 0 |
| `docs/logs/p25_r2_export_check.log` | 1022 | `fa2839c964c8d5bbea80e0ae852a8f273e0b8b3d6505cf32a6ab7cd73c5bfca3` | 1 |
| `docs/logs/p25_r2_export_source.log` | 100 | `60e7c4c2403ef5c1b8bbbd36797e974e272f17c4b4ea49e147ef044e8432569f` | 0 |
| `docs/logs/p25_r2_hashes_now.log` | 235 | `55b39d4c8b7ab9635f655192be54967669e8a3c6f8579681b16f4eb8ce46d0fc` | 0 |
| `docs/logs/p25_r2_key_metrics_extract.log` | 12389 | `348c9876c75647021239c6314bd881c6b201878ba04529b43592219c87bf6a35` | 0 |
| `docs/logs/p25_r2_metrics_build.log` | 485 | `738d58a8c43780d6efc33575cb4e88ab7f3d4f10f4098b1bb73d936daa9c8911` | 0 |
| `docs/logs/p25_r2_metrics_json_check.log` | 2158 | `9185e5ee11f4ab8bca531259e337bd3731c9d8a0026110d8d9935440f0ef3f71` | 0 |
| `docs/logs/p25_r2_postfix_vs_final.log` | 873 | `2b2b4231e4db483efd5f5c856663f685d0bd3c59ad7d2fe427f825b7e677f80a` | 0 |
| `docs/logs/p25_r2_protocol_source.log` | 6643 | `e7d28e179c9743528648ae13fe464dc144ba2dc2b2c657d75c175e3018e63742` | 9 |
| `docs/logs/p25_r2_tune_provenance.log` | 6450 | `79806401ede37132b0772ee10c1d9292dee6cb2a96d18b7a7be7925fcd1848c6` | 10 |
| `docs/logs/p25_r_build_metrics.log` | 1956 | `3d08d9c4ab9053b7c1955d7180d753560ccd589f4d0a7742bccbb9fd41710ddf` | 1 |
| `docs/logs/p25_r_cfg_check.log` | 5664 | `17b708cb400d9702b4dc6175ec5e446bff072adc9ac09b97f215481ffc81e2b0` | 0 |
| `docs/logs/p25_r_cmp_baseline_vs_final_eval.log` | 577 | `a942148cb149e901eb77cdfa5842f917885751cd320a4ba47616f1d1244c8730` | 0 |
| `docs/logs/p25_r_collect_all_tests.log` | 30214 | `42fa6140ec453af4fa37865f32c6700e70b63a42de52ef8ed098f997edbe6a00` | 1 |
| `docs/logs/p25_r_collect_benchmark_tests.log` | 1758 | `f6bb928bce976f640cd54abc544c73b7045995825820d010d4f1daf467e026cf` | 0 |
| `docs/logs/p25_r_collect_names.log` | 30214 | `43ab184f1c34f3bf908bf40be96b7198506505628dbecbb4f5421f62b3737717` | 1 |
| `docs/logs/p25_r_commands.log` | 1701 | `70a1b9ddae0c2b0052aa9c081134001f00dde05748cdc4972b17c341532e14bc` | 0 |
| `docs/logs/p25_r_contract_excerpt.log` | 865 | `5f7d0000adf01f12d5425976954c72384b067683157fd3810cb9505f5e5e2912` | 0 |
| `docs/logs/p25_r_count.log` | 3 | `2a62cf402cd3396aa00f55f892f4545f308f74d01c8caa0f2837b1982f821595` | 0 |
| `docs/logs/p25_r_dashboard_ls.log` | 58 | `463137e864d73f4f4aeb0380ea397e2e88b0e01cb3c50220acd990564d7191da` | 0 |
| `docs/logs/p25_r_defs.log` | 2770 | `e1f61bd8b80f64b8394b85b2a122428b8676e7949120fa5b53f7d49f67352aef` | 0 |
| `docs/logs/p25_r_defs2.log` | 3081 | `a6eaa0219747e78497f74e81b2d870386d4e05ddae044bad759ab56df39b5304` | 0 |
| `docs/logs/p25_r_ego_grep.log` | 7560 | `dee5be3a5f7ef91c3a0de6068bea87a16aaacc6af823937f7759412a684998a6` | 0 |
| `docs/logs/p25_r_eval_key_numbers.log` | 6336 | `9c5d0150f12ce18eb8e74147622672d24e20af67771d6f3a78a554314e4082ca` | 0 |
| `docs/logs/p25_r_export_source.log` | 77 | `b18b0bd93c2fe740852e6dbd5ef6305a1d3ffa24210efd27f611b3be555e973b` | 0 |
| `docs/logs/p25_r_generator_clearance.log` | 694 | `8eb73f661b960a5e8c8bec1bbfacb9dfd4085ec50cc8812bf6395be78ab99c41` | 0 |
| `docs/logs/p25_r_grep_depth_inferred_src.log` | 2127 | `119241e2e0e210e0c469673b45fa29d3f901168da1d9f7b9ceb6a041eda67238` | 0 |
| `docs/logs/p25_r_grep_inferred.log` | 667 | `0e662b8522c7a03602f3bf20df4b2d4cb5969993eb77fac9a6f7c2c785c1f1de` | 0 |
| `docs/logs/p25_r_grep_stixel.log` | 640 | `8abc6006a207aacf8c487ee8a7a33169aaf1e0a4b66d4ea20213408eb509b244` | 0 |
| `docs/logs/p25_r_grep_stixel2.log` | 651 | `9ee6bb3a78d51a240a087016a8042625da288bd6273a1a502181a289b4819a63` | 0 |
| `docs/logs/p25_r_hashes.log` | 1385 | `20631e9dabd82e503b6a8b1844a42b2f5f22cc922f7471c30aebf6b123c21d92` | 1 |
| `docs/logs/p25_r_heads.log` | 4086 | `615e8b3372a3de561add78f79c4a5352ac7b75aba815d09783b0af253e664f5e` | 3 |
| `docs/logs/p25_r_help_analyze.log` | 385 | `f4f9a49d55655de39ab597bf7ed133105dcea9ebb9162df0c5fbd52567ff9242` | 0 |
| `docs/logs/p25_r_help_export.log` | 487 | `4134d866423314887f6627cf4d3a54c5eb93a0f3ed2108d7b59cfde7d47f2e64` | 0 |
| `docs/logs/p25_r_inf_eval.log` | 4072 | `dfaa4979e088d4f9f84a0689fdcd3f5abaa2fb392b7e1781129fed2bacdd9ce7` | 0 |
| `docs/logs/p25_r_inf_recount.log` | 458 | `7db2b318a6ecbeda4080152af396609a5b652fd1d5418b1c19b2fe3c69613ab3` | 0 |
| `docs/logs/p25_r_json_check.log` | 1631 | `ebd8f97ca01f872bca2ecaf0e249d0c536ee86b16a1733f47f20cb549221772c` | 0 |
| `docs/logs/p25_r_keys.log` | 138 | `b12f0381a55a215c23f421ef015311dbe4adc3d4668f41e550256208a8b5e90b` | 0 |
| `docs/logs/p25_r_labels.log` | 860 | `d5b43ee159181840d8a7def51dae373bf87407d0a3547aacb8f60d3f4c4b75c6` | 0 |
| `docs/logs/p25_r_lift.log` | 1842 | `17813690adb89151d2b566320e959e40e5228eb611af56da6d73f549b9d85336` | 0 |
| `docs/logs/p25_r_ls2.log` | 4124 | `8abd012df29e29bff4e1a26d67059d467e33e0e697abb9c0527e0458b24c4671` | 0 |
| `docs/logs/p25_r_ls_final.log` | 1576 | `cef3d5cb5443fb003035baef36b5a9a91956313476f7b8409e6984c00d84379a` | 40 |
| `docs/logs/p25_r_makefile_smoke.log` | 384 | `16977b1fd9a7f143a551f12c5a9d5088f558e26f4430cf465ebe495822fbe97b` | 0 |
| `docs/logs/p25_r_nan_resamples.log` | 1006 | `0ff42cc667225aae5bb4d91fbaeba3e777a9902a51b6bdac898fae027c47f0f0` | 0 |
| `docs/logs/p25_r_newer_than_tune.log` | 1898 | `5ec4db6af8584725849768dd23b06d1dca008d8b9d6aa01cf79f04cb358f3274` | 0 |
| `docs/logs/p25_r_notcomp.log` | 1242 | `e78a616f8e14f8c3845cb14c6fb184aa754c41568da4ed382f59f0422dc5506e` | 0 |
| `docs/logs/p25_r_odometry_grep.log` | 392 | `f77a55016b9ff2c92d7563ef64b3cb1f6538200ab1f6eadb3dac7c8ccff57b1d` | 0 |
| `docs/logs/p25_r_prereg_check.log` | 305 | `e4c5315df909f920f9c40fa834e40d93c89158d891db429bae504b1190917468` | 0 |
| `docs/logs/p25_r_prior_smoke_counts.log` | 398 | `2c74f83388ea7ef8ad4a116dcb88781dedb96ced1e7aa154a2d1068acf921937` | 0 |
| `docs/logs/p25_r_raw_frame.log` | 19161 | `6930ad78149166d332627d117d32b620b35a5d45662b39838e2478a84133de1f` | 0 |
| `docs/logs/p25_r_raw_meta.log` | 4945 | `c61302f582753aa54954c2cbbe8d3d4a88f2018c335c21a8d0f73af11d0a1869` | 27 |
| `docs/logs/p25_r_raw_struct.log` | 347 | `9be8d9f70c509cce1497bd9a026d7a5ab0c63c1b39d9be407b4cf1e0a17042eb` | 0 |
| `docs/logs/p25_r_read_batch1.log` | 7926 | `fde6084c0f8da320b7ef3cf954f8aa91b2df392801b3872d0157fde68814e49e` | 0 |
| `docs/logs/p25_r_read_batch2.log` | 2983 | `c8388f16570181701b29b6bc1891857fa93afcaddd779af1ae05c28276588f82` | 1 |
| `docs/logs/p25_r_read_batch3.log` | 11869 | `9b03a399dbbf42c383838f90f47599ea553fd9fdd9d6ce5372e5bfb0581f56b5` | 1 |
| `docs/logs/p25_r_read_batch4.log` | 4240 | `d8c5cbddf24511830970da13db356af61bae3ca0e151a2347cc2ca8ad066507e` | 1 |
| `docs/logs/p25_r_reanalysis_eval.log` | 26419 | `d994339066418b541d75a6c3b3b9b41d44ab977ce7b5f0c608d5ea281ad3cbd8` | 1 |
| `docs/logs/p25_r_recount_oneliner.log` | 11 | `b38f427ca284045ac0d9bc235e1356da05206da294112c1722469476ab6349c2` | 0 |
| `docs/logs/p25_r_repro_inf_nan.log` | 301 | `d8d5ff3dc3c89efeb9b5da9cb0e4ca33d9c1865fcd064750d8c6e1d3af11c17e` | 0 |
| `docs/logs/p25_r_smoke_counts_view.log` | 398 | `9526a80806b4860d19ea428accdb5626b00096b2ce00ed517a9847fec41a7537` | 0 |
| `docs/logs/p25_r_smoke_final.log` | 1661 | `d62bf56e3a414b470e39c2d8fa5a09179ee765de6d55b813e5efbad7cc73259d` | 1 |
| `docs/logs/p25_r_smoke_wc.log` | 35 | `ec32e07374afee00bd9a18886519c4893c055b87707eef2f61a5822903f74a48` | 0 |
| `docs/logs/p25_r_src_struct.log` | 7559 | `82aa52fbdc85c79726c143acdf2dd9cad9b486cbef4e3433931313a7e17bc65e` | 1 |
| `docs/logs/p25_r_tests_newer.log` | 28 | `7da963ee13a989dd03cb570c9cb31d5de58647f4a374537a0f748620018593fe` | 0 |
| `docs/logs/p25_r_torch_count.log` | 142 | `52716441375bda493463d5a5ffa6aae625c12d61873d13216bf62948b3013274` | 0 |
| `docs/logs/p25_r_verdicts.log` | 8585 | `fa5cee34574fd992e2530c660e1358db6e5566c34b34afdfc8ca0887455a06ad` | 0 |
| `docs/logs/p26_a2_audit_varied_clearance.log` | 1831 | `20d8e39b1cded50be88081dd39d760bc24cff91694f55bf28405b65409c9c7db` | 2 |
| `docs/logs/p26_a2_default_digest_after.log` | 44412 | `9bd5ccb8794ca168d545076194807c08d69b9d98911fe36d351aa25e3080d1dd` | 1 |
| `docs/logs/p26_a2_default_digest_before.log` | 44825 | `7b76d7b8ac5b3b11dbe425619dcdd8d3b8e3468a2e36fe5ec6a7efbf5f515310` | 1 |
| `docs/logs/p26_a2_mask_bottom_bias_by_clearance.log` | 1551 | `03d77e7157d6682ce8153ba15f1fc7b6298c6b088e61378aadcf424465506979` | 0 |
| `docs/logs/p26_a2_mask_bottom_bias_varied_clearance.log` | 313 | `727d037f33e48ec3e0fbb1644388e68350f707cd6e32c71b36a81d02d7628c6f` | 0 |
| `docs/logs/p26_a2_targeted.log` | 341 | `480990b26ab9b87f7c527fdcf481fbbb0d195a7818cb294605c97813c9d84eea` | 0 |
| `docs/logs/p26_a_audit_baseline_regen_expect_fail.log` | 3075 | `043951f1e4acb4e2c755e8c1b1b94f82a8b635b3747425167dafba994383f4a6` | 2 |
| `docs/logs/p26_a_audit_legacy_fixture.log` | 2455 | `585d994d48825d2772509d9536f5cbdb639fbf1784cb684d6deedcf2b119ddc0` | 1 |
| `docs/logs/p26_a_audit_new_final.log` | 1218 | `4a4bd5092a40290725129d4f50501077f87bcd68d0b96adc21cebbd9fa695851` | 1 |
| `docs/logs/p26_a_audit_new_generated.log` | 1746 | `5cd25955cbbcda79cc5234549a575fef27d30eecfc2c1f45c0ceb08a69080b2a` | 2 |
| `docs/logs/p26_a_audit_varied_generated.log` | 1759 | `0353a25e29085151ab6f35aa31304fe9581c3de7ad82d03af5153085c46577dd` | 2 |
| `docs/logs/p26_a_default_vs_baseline_pixels.log` | 2304 | `1ed137ea85a32cf1536e338c951b104a2eb1fc35cad826ebc37eb67f9fdda6cf` | 0 |
| `docs/logs/p26_a_invariant_sample_counts_new.log` | 184 | `fd566f2332d58efeb6eac04c7648334cb6640f158cd0aa68ab99d1525ade9c2d` | 1 |
| `docs/logs/p26_a_invariants_BASELINE_regression.log` | 31942 | `6b908ec17089a66456ca46c1f17a4e86c5f2e040949b96e6455f7b20a67aca11` | 1 |
| `docs/logs/p26_a_invariants_new_generator.log` | 180 | `870d84aeb7cede4de56b170c5b97604aa2ac5cf20ec8fd2283258a458683df34` | 1 |
| `docs/logs/p26_a_mask_bottom_depth_bias.log` | 877 | `f9f59e0c01b6eb8fcfa4101ea6243a1976cec68652cf542cb774b33bd387e2ec` | 0 |
| `docs/logs/p26_a_pre_baseline_tests.log` | 296 | `4402038c19c50d9bb0c91108138918e888fb357b03910a016d7912d77ba7cb6d` | 1 |
| `docs/logs/p26_a_probe_baseline_geometry.log` | 989 | `0ab6383e071acacf2973c7d149f2f1fe0a81ed64ff4181c316dfcd98d2d3e65a` | 1 |
| `docs/logs/p26_a_probe_new_geometry.log` | 967 | `061dc9db471466a4c6a7287a78affabd3d16c0148c02045336029412a5dbb649` | 1 |
| `docs/logs/p26_a_synthetic_diff_vs_baseline.log` | 21042 | `ef5ed1995d21cc14a787e84f9b6b645532e9270d96967312eceb73606d62f00f` | 0 |
| `docs/logs/p26_a_targeted_tests_final.log` | 2549 | `5131edf95b8d07ecc6eede313f1416ebf46c8540ad319963edab74ea28998a1e` | 1 |
| `docs/logs/p26_a_targeted_tests_new_generator.log` | 2549 | `b4d52e149e336658baf73d13dddfb8c65e596c67cbecbf00a8e39732cfc611d2` | 1 |
| `docs/logs/p26_a_test_dataset_proposed_fix_check.log` | 69 | `bcc2bbaea1af0c68e23e76cfb6993944a7602e1bbb9ebeee0d78ca3622dcf4f5` | 0 |
| `docs/logs/p26_b2_diag_dyn_match_tune.log` | 3697 | `e62c4386f0300f21be1e7c98aa5aa3cd0f04074ea3fb43c84a9a46a6ea1013fe` | 0 |
| `docs/logs/p26_b2_diag_dyn_tune.log` | 1121 | `4fd78e66fe170025138f5423ad38c468953da53576008e89340045d1bd6e2111` | 0 |
| `docs/logs/p26_b2_diag_tune_p25cand.log` | 2357 | `5f45316fa01e07d8ab244d5eb1edde262eddcb5839ad189635582377a66a816c` | 1 |
| `docs/logs/p26_b2_diag_under_tune.log` | 625 | `fa4057ff7b39b6a6a63b94865d10e936cf94698742da579a3b2025dcefc92daf` | 1 |
| `docs/logs/p26_b2_dyn_diag_tune.log` | 1461 | `2307acc2c2b31747560519238e91ae0294f7de730ed0bb8ae772784d92a31758` | 0 |
| `docs/logs/p26_b2_gt_height_check.log` | 566 | `0f25beb3a95a580c3e6d876bcb7579b943a0fc195fa08b9bcbcd602a59478bed` | 0 |
| `docs/logs/p26_b2_perception.diff` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | 0 |
| `docs/logs/p26_b2_pre_hashes.log` | 788 | `3a6672fed4f282a09e6c773ba4a82b908d990f9782acc741c4ac765307f10d3b` | 0 |
| `docs/logs/p26_b2_tests.log` | 680 | `e4398fed9b6505741234dcfe7160bae3792169d22da63da8a68ba68c705f6317` | 1 |
| `docs/logs/p26_b2_tree_hash_post.log` | 79 | `82940db9d70f4a621864062895b1fd678afa7d2090db6c0cd1c9af21b538289e` | 0 |
| `docs/logs/p26_b2_tree_hash_pre.log` | 221 | `46e34392796777033796227fa4871d8fad32f46c6d47230e4117641eb3681a1b` | 0 |
| `docs/logs/p26_b2_veh_label_by_height.log` | 552 | `c4a386ec20086a7abea2d06880e38e5cc567714ad9b176c9edc41d39a426138d` | 0 |
| `docs/logs/p26_b_audit_ablation_fixedgen.log` | 1603 | `07d73b32cde1bba6e2154a56004f31ce26ba50233cd888e88846907f1f76d1e0` | 1 |
| `docs/logs/p26_b_audit_ablation_legacygen.log` | 3186 | `4ddc06c753ac61b2ff380c5b0bc48ccd2f5d13cd5318a254064b7d9d4570d098` | 1 |
| `docs/logs/p26_b_audit_test.log` | 3800 | `647d956c33549e0cd0486687e71d2cc6c1ed23b7a75e24554358a5a460c45326` | 1 |
| `docs/logs/p26_b_audit_tune.log` | 4692 | `897954dbb35d535d9825a0e5c26be820c04de7d98d17eb4df833daefe4603ecc` | 1 |
| `docs/logs/p26_b_audit_tune_tol.log` | 3059 | `5e52f97c9e7dce05b561657df47688201afb4559a3c3293c7bdffe4c50ee2d02` | 1 |
| `docs/logs/p26_b_audit_val.log` | 3283 | `75c4f769f406c9190d33c740d557ef95473621858700608ad282daf43a7ad1eb` | 1 |
| `docs/logs/p26_b_backcompat_compare.log` | 61 | `435c0ea83b1c78f1a480c153d420ae25624aa0d160a3ecfbd5b6a0cdca9e76ec` | 0 |
| `docs/logs/p26_b_bench_ablation_fixedgen.log` | 8149 | `874f08ae03411171cdcb103915e9325f7390a714732dfc12b7ca2abafbea414e` | 4 |
| `docs/logs/p26_b_bench_ablation_legacygen.log` | 8158 | `b0d63bc10c2f27cd45975d563162e69d9c44c80fd3d6d1ded569c4c99da254c4` | 4 |
| `docs/logs/p26_b_bench_chain.log` | 57039 | `13c58ee8038952808824364c2ee5d7ff68914ecd975057529a8b77b51df84ea5` | 32 |
| `docs/logs/p26_b_bench_tune.log` | 18537 | `5ce8d3652490fb0ff5d875374c13259fb7698b006787efedcde437e80d53695d` | 8 |
| `docs/logs/p26_b_check_dataset_ablation_fixedgen.log` | 624 | `6c0155c7686245a218bf1ae47664e3d79a30df56f121fc88d225481f12959194` | 0 |
| `docs/logs/p26_b_check_dataset_ablation_legacygen.log` | 626 | `20cc64df2ca9a6cef2480d594ba036e739ffa52c142b4c47a4c4c771e1b943a8` | 0 |
| `docs/logs/p26_b_check_dataset_test.log` | 1302 | `4bf6e2f338fc27b78fafee656e3c8d4020419372e510c31a0199391e975c3679` | 0 |
| `docs/logs/p26_b_check_dataset_tune.log` | 611 | `36dfaf1408f85074a2599cc0619af83ce49f43d9c7cb93096914e30f0b25d03b` | 0 |
| `docs/logs/p26_b_check_dataset_val.log` | 827 | `e774e8e479cec373607bd157e1944e626f49b06f5298c36399410a5918debc9f` | 0 |
| `docs/logs/p26_b_config_write.log` | 102 | `0a4c5f6f89cbfbcf00153c9e62dc21a6a54009e66efd8027568eb4d65ec5a86d` | 0 |
| `docs/logs/p26_b_data_ablation.log` | 6022 | `d69c240db9937feaa1fffe4e690331180c488c4762d7be886c90afa62c3f579f` | 0 |
| `docs/logs/p26_b_freeze_hashes_pre.log` | 259 | `8cef0b0eb871bb7481893b1084a7f53d29c5759a26a764f3dd777bf4c5dbbcf3` | 0 |
| `docs/logs/p26_b_gen_streamA.log` | 2961 | `35db3d8800ab35225a056545f233fee44ce12dae6604f53a667df368c7ac0ffb` | 2 |
| `docs/logs/p26_b_gen_streamB.log` | 3632 | `3c88fc3fa3c6a469890fbeea0662f046e0081a086c903f3f4d72d00520a01365` | 4 |
| `docs/logs/p26_b_gen_streamC.log` | 3214 | `a2c9f9bcb6d2244cb27aa798437c626fa1aa3ae205e47ba36794ef64b9fa196f` | 4 |
| `docs/logs/p26_b_historical_compare.log` | 1376 | `0c00e65f56e860e30a58e7490ab6c3b11a698765dffda71df6517d02aa151292` | 0 |
| `docs/logs/p26_b_manifest.log` | 1432 | `6eccc7d8b82c7a00f02f9438daa26128272c5578faf2adb9dfdbace97b6f0f7e` | 0 |
| `docs/logs/p26_b_manifest_verify.log` | 688 | `d01c9627c17b93e97ca1dac18a4dd6669c4437735df925db3a6bd19258ea766f` | 0 |
| `docs/logs/p26_b_manifest_write.log` | 150 | `9b7ca5140dee4814ddbc51e0b2c8d162b828ec54834de930df880c515d161ae7` | 0 |
| `docs/logs/p26_b_p25_regen_check.log` | 1047 | `e8a5b5ef55a92446bf87c8decb0ba0b870c30fdf428e31382889ec0e7aeaee79` | 5 |
| `docs/logs/p26_b_rig_check_ablation_fixedgen.log` | 502 | `6ea6a3876fa8f6cdfa28fbb3b948b38f93a6e309f21220bcbb358919e6461b51` | 1 |
| `docs/logs/p26_b_rig_check_ablation_legacygen.log` | 502 | `6ea6a3876fa8f6cdfa28fbb3b948b38f93a6e309f21220bcbb358919e6461b51` | 1 |
| `docs/logs/p26_b_rig_check_test.log` | 1031 | `555bb024da4ad1649224d9e9b4f8bccc17631e4410d7c9d1176fd34dc96b0f83` | 1 |
| `docs/logs/p26_b_rig_check_tune.log` | 502 | `899b33e15ed16217d52e6dce353392f73b11d0fbb77e8c8dedcd320bf072b46f` | 1 |
| `docs/logs/p26_b_rig_check_val.log` | 672 | `ee6651ee62048844ff62b3bbd3f1bbb2915409f35392d86afde1d6b675611ba5` | 1 |
| `docs/logs/p26_b_tests.log` | 5182 | `a3650bc26c72aff7b7ad8b9a6b63bc73fbb2f710d4c6d8691a98afe3603d5d45` | 2 |
| `docs/logs/p26_c_audit.log` | 2663 | `f8d0210c939f0ee89a29c9f896951f25ccd7b0c49d0121e2592e9342b61c262c` | 1 |
| `docs/logs/p26_c_cpu_measure.log` | 350 | `a29b87894da7fb6ff95aaabfebea28bd421d93afe69a8c7960e04033bd553ece` | 0 |
| `docs/logs/p26_c_fov_crosscheck.log` | 354 | `c72a3a8ab5563ff6b991fc30e4c76af736152679134e7b27c5af1041d25a03ae` | 0 |
| `docs/logs/p26_c_lift_alias_check.log` | 749 | `6230433383da51e9a973468d7b365cf4c65df34d2c6974c60d940fd69791895c` | 0 |
| `docs/logs/p26_c_make_train_bev.log` | 633 | `c5706b53e5ff907d27f51f9f63ccb3d9f257bccb53f019bd42f6575e950ddc12` | 2 |
| `docs/logs/p26_c_overfit.log` | 1439 | `b605583b3295e8f21408d7e042859f84fdcdf7f102865d52e96abd35276ef5c5` | 0 |
| `docs/logs/p26_c_overfit_register.log` | 167 | `a1e6edc6daa274c2f8eaae5573c2c75cfdd52ff4882134b027f6426f8881d36c` | 0 |
| `docs/logs/p26_c_overfit_v1_rerun.log` | 1439 | `6adf60cc1dddeef67b3feac8260e1b4bdf50d503291012cad155d9548f0ce6c9` | 0 |
| `docs/logs/p26_c_overfit_v2.log` | 1445 | `ad34221a2880c4ade9f29ddee1a0925a7a463b24ead674186cf9c829eb6d1a8d` | 0 |
| `docs/logs/p26_c_overfit_v2_register.log` | 170 | `10768122276885836df7c1c0c1d9d278aec2437c8bf4ec1ec4231ce3f0d15b37` | 0 |
| `docs/logs/p26_c_planted_leak_run.log` | 15297 | `35dc28ccf6d991be4f897e2347774aefe8361e7fecce7aaaeefc78e45a044bf7` | 1 |
| `docs/logs/p26_c_pytest.log` | 181 | `e112e6b8d79a1d74e2cc2f615c7d345cc4b9bb8d2ec6fbc9f341520e8c4a4edf` | 0 |
| `docs/logs/p26_c_train_bev_direct.log` | 503 | `2de392a473e9982b626ab4da3da8a056e65a5fb0bb970a2cb7bca5aeba64362b` | 2 |
| `docs/logs/p26_c_train_bev_dry_run.log` | 5171 | `f67a3cd46b876def34e63f904dd8ec9edf1cc2e0f315b53d498561c76a4ccb1d` | 2 |
| `docs/logs/p26_commands.log` | 3503 | `af53339b013efb10840f80305b723353803ba254070d9b4c340afb1c92291528` | 0 |
| `docs/logs/p26_d_dashboard_browser.log` | 3446 | `5c10ef9278dedbe9f6789f77c60b30f13b796cfcd2225cc8e6457195730382a5` | 0 |
| `docs/logs/p26_d_dashboard_tests.log` | 230 | `72ee3047c6df5fac0ac46b459cc2f0ab563161473d67b4262454e31de13c88d4` | 0 |
| `docs/logs/p26_d_latency_validation.log` | 6622 | `7605c45a4b50ff408e3fb906c6f274d0c5c06dd0080303f3926842a0b1c2564a` | 3 |
| `docs/logs/p26_d_server_tests_loop.log` | 1304 | `ac52721c361364b40763aa3f2303885ad9b3ac2b94e29fb199fcbc924dd0be4c` | 0 |
| `docs/logs/p26_d_stress_after.log` | 35414 | `ddb8b6bcdaeb2a40a28631d73130b77aa19e454d651c033769b50dc03fbb3d05` | 1 |
| `docs/logs/p26_d_stress_before.log` | 46445 | `506f04471a78e7a4afe1092dad4f84bde7f7dccc4381b7f3694583857a97950a` | 1 |
| `docs/logs/p26_e_hook_tests.log` | 3006 | `1b5f7b5aa3a7cd8b1ac177731e435b5c5c8fce8e870c2a1df500888229d194da` | 9 |
| `docs/logs/p26_lead_dashboard_browser.log` | 141 | `516969dae6b580ae03862f7d1f0e85dda8001f43970c56938b5ee938a8ea46f3` | 0 |
| `docs/logs/p26_lead_dashboard_tests.log` | 99 | `03b1147b179db68394175bfea8493c7dc9726f2ae0e8736b4d08d6083a264a1c` | 0 |
| `docs/logs/p26_lead_final_smoke.log` | 1900 | `2840b6227ae7783a15f62245b5981f2ae085421949b18e7904cd65d1c4ec5ef6` | 1 |
| `docs/logs/p26_lead_final_test.log` | 21825 | `f690c88fccd6bd692619df30c2190f57029f648ab04fafcea46eaee904334521` | 21 |
| `docs/logs/p26_lead_gate_bev.log` | 713 | `472249e5898058ab790b030f3a48e1c675e341751ef16a8d7e7720cc5d808c79` | 2 |
| `docs/logs/p26_lead_hook_tests.log` | 99 | `a4e3332ae8888dd6c79d8b72d1ce60e2de14c826925cf5befc191de715b962f7` | 0 |
| `docs/logs/p26_lead_latency_final.log` | 15241 | `3e12b093996a21b4d378c59e1b2cfa3c36f8bed64e80a60e9aad301114c80388` | 3 |
| `docs/logs/p26_lead_latency_final.stdout` | 15248 | `37465cf084cb0b356cf14e7ecd419b83066a80115d0cf8b54fc1571222fac73c` | 3 |
| `docs/logs/p26_lead_metrics_build.log` | 28 | `bad3637b2b6ab39fb5d1e55a32f96dd0775724b0e2f68bdb2b47fd95e0784444` | 0 |
| `docs/logs/p26_lead_mid_smoke.log` | 1900 | `3f8b385a67952d63b7261cee0298df11c29867c787e0cb1dffb053068c83cb69` | 1 |
| `docs/logs/p26_lead_pre_smoke.log` | 1669 | `abc2d90723100370e1e6775d835304bd0c3abab476f7fdf7075ac0b9cd55d809` | 1 |
| `docs/logs/p26_lead_settings_sha.log` | 104 | `a41f110bbd3e8f9845e31072a5f21ba5d691d3a92352137bf3788f1682da9f42` | 1 |
| `docs/logs/p26_lead_stress_current.log` | 8690 | `6371a9174b99972eb9a9b535da2ad768f582f5a51a4c747e99c15ab5a0c53f31` | 1 |
| `docs/logs/p26_lead_stress_legacy.log` | 9069 | `ff8c7c961f9be811a706756a82f313f962844897bd37b70d5fa59a12e5ff1f7e` | 1 |
| `docs/logs/p26_lead_test_guard_refusal.log` | 96 | `9250104aabb01213870c06478d00f0a299a7878c4ee90227040b322ab735df0f` | 0 |
| `docs/logs/p26_lead_test_key_metrics.log` | 2551 | `c84b2b226e744eba7cc74b2303352a6a8a13e7c20913a872bfef9358dd9a86a9` | 0 |
| `docs/logs/p26_lead_test_subset_in_family.log` | 16856 | `f40efc8a4571823648a9cba89a732812832ff310c9114ea25a1b2fc5bacbc5f9` | 0 |
| `docs/logs/p26_lead_test_subset_ood_radius.log` | 16813 | `2865bbc85d6c0c4d6a829537634235b782efbf1ef22398bb6619c0280f3d1cf0` | 0 |
| `docs/logs/p3g0_data_check_dataset_examples_fixture.log` | 250 | `e0ce3bbe57bf06876808f1044c340a386f889c2cec1f730f3f0a1bd93f79ea93` | 0 |
| `docs/logs/p3g0_data_check_dataset_runs_p25_scenes_eval.log` | 825 | `4977960454c6f1eb867babd2db0376555b7e55c3098f1e160ede5386564cd843` | 0 |
| `docs/logs/p3g0_data_check_dataset_runs_p25_scenes_tune.log` | 486 | `6685dd6df71f21f1df265fe46541d1701413b54af46ccd9aa4a48d689e047241` | 0 |
| `docs/logs/p3g0_data_check_dataset_runs_p26_scenes_test.log` | 1302 | `4bf6e2f338fc27b78fafee656e3c8d4020419372e510c31a0199391e975c3679` | 0 |
| `docs/logs/p3g0_data_check_dataset_runs_p26_scenes_tune.log` | 611 | `36dfaf1408f85074a2599cc0619af83ce49f43d9c7cb93096914e30f0b25d03b` | 0 |
| `docs/logs/p3g0_data_check_dataset_runs_p26_scenes_val.log` | 827 | `e774e8e479cec373607bd157e1944e626f49b06f5298c36399410a5918debc9f` | 0 |
| `docs/logs/p3g0_data_check_dataset_runs_p3g0_scenes_train.log` | 1534 | `15405583ee6c2da45ada0c50f12401a4b862e5a7729163483ee9a9f790859b4e` | 0 |
| `docs/logs/p3g0_data_check_dataset_runs_p3g0_scenes_val.log` | 815 | `0a9d8fb631d8810f37187186eb34239ff4c0b3416ae11a3eada74b1d8e7c0ba1` | 0 |
| `docs/logs/p3g0_data_finalize_train.log` | 1661 | `85dbdd39747b56493097ffc1001daeaf7979aad020fda21016bc608abf78030f` | 2 |
| `docs/logs/p3g0_data_finalize_val.log` | 940 | `2ab92e66f05337d9297a8cf65db95d9efbe48e87160823762f8b6e096249ac92` | 2 |
| `docs/logs/p3g0_data_gen_train_retry_shardA.log` | 599 | `fead2ff0a68a9c986c4f361d59519aca98b8269171cbed1308c2693ef72a911c` | 2 |
| `docs/logs/p3g0_data_gen_train_retry_shardB.log` | 597 | `a38f16f43cc6c870113e14498f935487de73b5ef23cbe0e05ed5f4d1a1ead589` | 2 |
| `docs/logs/p3g0_data_gen_train_shardA.log` | 967 | `c6d963cc1479d8963acab1a3db6e324c482ca2e3eee348831ab2b4eee1a567f1` | 2 |
| `docs/logs/p3g0_data_gen_train_shardB.log` | 967 | `39d2f0595d85dc7198f310c117336efa07e3d9de2981fe3b799997cc1738c1c7` | 2 |
| `docs/logs/p3g0_data_gen_val_shardA.log` | 584 | `f3368a444b01a0090d89498a1becf0427eec2920d3444d92e02299fce2fe7c4f` | 2 |
| `docs/logs/p3g0_data_gen_val_shardB.log` | 584 | `3f6edca09a62ad4e3f82def7f05d708a8788258fd9b10226a11fd4473c551ce7` | 2 |
| `docs/logs/p3g0_data_lock.log` | 219 | `846d1d8d30f2e726af82c2676463e875e74bc919e171560c3569a3585ad6ed54` | 0 |
| `docs/logs/p3g0_data_preserved_check.log` | 120 | `6fcc8bfa1826103201f755467d9f261b44678fb7e88083fb1e9a00166ee354d3` | 0 |
| `docs/logs/p3g0_data_pytest_full.log` | 1345 | `b886a829cea9591a30b599845e49c3629e99f567dcc8b0cab57a965c8e115eae` | 1 |
| `docs/logs/p3g0_data_pytest_without_p3g0_tests.log` | 1251 | `593b800020b4b6a693cde480c567916e854500050ba55c0988e3255209d51072` | 1 |
| `docs/logs/p3g0_data_sim_audit_train.log` | 4063 | `1153b2198c6e2166b85170715b8d6c7d30ed1607c89af927b487834dc17ee7d8` | 1 |
| `docs/logs/p3g0_data_sim_audit_val.log` | 3264 | `26e836962e41c5d0601e96c3b6a29bd8534aadc56a040bf2ade7ba376086fb9a` | 1 |
| `docs/logs/p3g0_data_wheel_audit_aggregate.log` | 1355 | `139ac9bfa62f7d4d85533421263ec9468c1c3646bd5e04d5c67249cfacedc7c7` | 0 |
| `docs/logs/p3g0_data_wheel_audit_scene_3101.log` | 1073 | `84d732ba7837e4efc075229b5d321f5652c2fa38be2272105d9c69247e1cf911` | 0 |
| `docs/logs/p3g0_data_wheel_audit_scene_3102.log` | 1073 | `4d8bac45f3e64483e993088134e202a8d31a4d88043204c4f6fa4cc91a6e230b` | 0 |
| `docs/logs/p3g0_data_wheel_audit_scene_3103.log` | 1073 | `97512ee6199e0c0405e87410071d1536e1193874b5abcf86e4e0dc97f09ddf7f` | 0 |
| `docs/logs/p3g0_data_wheel_audit_scene_3104.log` | 1073 | `d21baf467e404e6ee8c27543c7b05e739726fe88d428f6470d4668e204dbb574` | 0 |
| `docs/logs/p3g0_eval_convention_check.log` | 1291 | `6c117d272a4814aff7c54e83eced7008963467bb75a6a3588f29ca74e7e481de` | 0 |
| `docs/logs/p3g0_eval_fixture_edge_case.log` | 745 | `107f4845a10c32ef3a8fc607023ad9f89b6ad2feffe04602fcdd1f82d9fc019b` | 0 |
| `docs/logs/p3g0_eval_fixture_plumbing.log` | 932 | `33648dded0ddaa8a50c3d96c76b29fae66a2d61542ffb09529f35ab1776dab6f` | 0 |
| `docs/logs/p3g0_eval_mutation.log` | 506 | `19ce1358d137692bcfe1e4d1b6691d074556ae2594a170ba1769946a48bafc4f` | 0 |
| `docs/logs/p3g0_eval_pytest_full.log` | 1252 | `8b7b5c92fd753ada5fd9f363c8c548e20a7dceeeda9ee4a69be8d0b4a35a8e4e` | 1 |
| `docs/logs/p3g0_eval_pytest_p3_eval.log` | 99 | `5ba4d5e8317caadc8e1c1bb740c2cd9481f1ca04105fd1a0061bb20ef591b542` | 0 |
| `docs/logs/p3g0_gpu_bundle_manifest_hash.log` | 110 | `131d24a9e0eb6280e0b92db62b1db2aaab0b06eef8207010a60b01b23a44cd1d` | 0 |
| `docs/logs/p3g0_gpu_cpu_measure.log` | 1050 | `ece720f4d0a27148e1ee1f4289483acd853297296e3afac0b8864367ae41b81d` | 0 |
| `docs/logs/p3g0_gpu_data_lock_check.log` | 52 | `379a9af5f6ee71207907e71e815517c2f80bb7b18a9ac4f9ce24d10fce1501d2` | 0 |
| `docs/logs/p3g0_gpu_derive.log` | 406 | `6782f87ab9d5a9dce23f3af226a1926146dd1038ea1d45080f4f83cd33d12496` | 0 |
| `docs/logs/p3g0_gpu_dry_run.log` | 2735 | `9fc181382f4e61d7db3a644bb224b400ea431bbf3e808ee047da9aacdcd0a298` | 9 |
| `docs/logs/p3g0_gpu_dry_run_scratch_approval.log` | 2577 | `15a8a270a319773e89c70128847b4d85f18c6ab81922c80b70565ad4bdc6092e` | 7 |
| `docs/logs/p3g0_gpu_du.log` | 113 | `4b4d6ffaf33071c74892d53e7eef06e9eb0e7c29b5b98cf4e4852a2e49cc43e2` | 0 |
| `docs/logs/p3g0_gpu_history_hashes.log` | 423 | `3f0524aa5bc4a447009e94ecb0f9067d95a5d0bc26fd3d03579258765431a0d3` | 0 |
| `docs/logs/p3g0_gpu_nvidia_smi_query.log` | 97 | `e58c35c6653407ebd953f990d07b26304e42e35c79134124afa3b3b2b2481031` | 0 |
| `docs/logs/p3g0_gpu_pytest_full.log` | 2101 | `99d6873816ec7af284107a51fd5086c743596e604dc060e972d4e6cb6da1d157` | 2 |
| `docs/logs/p3g0_gpu_storage.log` | 116 | `0681e0acf40a685ee81299c52b2c14028e3b7a16c3421a572076fe2ebe01217e` | 0 |
| `docs/logs/p3g0_gpu_venv_freeze_hash.log` | 68 | `08d55eb936d75e74c8c90861618dda91d59fd66118680ad865c1835b24ee5233` | 0 |
| `docs/logs/p3g0_lead_final_smoke.log` | 2276 | `1dab60c5dab5d58a1e57b79428ec4eb15c9de4906be2dc0b61ff8e570a73ca8d` | 1 |
| `docs/logs/p3g0_lead_final_smoke2.log` | 2827 | `9d2d5b346ca37a3cf56e5e4071e9bb39fae5af0ffd56626fdd2309758a549e6b` | 2 |
| `docs/logs/p3g0_lead_gate_pilot.log` | 429 | `8b91c73b959c448f88aa8b899df8038fb66305272d7198e2da657e0126dcbd72` | 2 |
| `docs/logs/p3g0_lead_make_train_bev.log` | 701 | `62bc4dacc58d3d4f7a8cbe9258a167f26397dcb702278cc112c8699c098ea4cd` | 2 |
| `docs/logs/p3g0_lead_pre_smoke.log` | 1884 | `cb6770209f1f0ea1edac46fd3a7680d3bbedc768c3caa045ce4dc56d5d0ae738` | 1 |
| `docs/logs/p3g0_lead_slp_rollback.log` | 3726 | `f2306f8dd95238bfbf64694c50c7f6906e26968e3ae0b9cdd5db7912991b90bf` | 5 |
| `docs/logs/p3g0_lead_verify.log` | 9518 | `4ba6b2d7e94ccbcd6cd21c282456a5fb1b860a3629e6978a13efaab5665df25f` | 9 |
| `docs/logs/p3g0_lead_verify_final.log` | 5618 | `87a3338def0fd4c05df6510f7bf2865980dbedbc7ff80f6ab80b55642285ad57` | 11 |
| `docs/logs/p3g0_model_acceptance.log` | 181 | `3849adadf32c8f7754163b0ac8543dc4fbd0f133085afe0bd65255988d932c33` | 0 |
| `docs/logs/p3g0_model_audit_measure.log` | 1795 | `762bde1d9bda55e9c241abf954a0a90fe5cf9c60bcca6c0747c7e44bd23fde26` | 0 |
| `docs/logs/p3g0_model_bitcheck_vs_p26.log` | 889 | `62b9e5b6754ff0039cf802f402d0d36dbd1357001295221fd8cbaa2876dc1cbc` | 0 |
| `docs/logs/p3g0_model_full_suite.log` | 5389 | `a2c2ea8c01e6daee413bde1d21aea6cdf25fb115d7f9ab67b5eccf44e0863e72` | 6 |
| `docs/logs/p3g0_model_warp_probe.log` | 803 | `05fcdd2e1138d178fe218fb5167bfefd1fea55e4d77a9ac6f794733166de57e4` | 0 |
| `docs/logs/p3g0_review_evidence.log` | 7599 | `b873ef366ef9049a9f7f106706ae3a737770cfdf4f2c1877a66a9cce512d1eb0` | 0 |
| `docs/logs/p3g0_review_pytest.log` | 1499 | `d1db4ccd0c62a588b5b4bbbb34b4516ce7e102d1e35198f97a772d606a73a9e4` | 1 |
| `docs/logs/p3g0_slp_dashboard_browser.log` | 3509 | `7ed06fc38044ed4e5fd2e7185a370f67284cd8704410189752564098f9cf8dce` | 0 |
| `docs/logs/p3g0_slp_dashboard_live.log` | 680 | `96c1eb20e3e539dd58ebf58adf81885419f90002912c9282f99d7bd0e0d23106` | 0 |
| `docs/logs/p3g0_slp_dashboard_strace.log` | 800857 | `120aa51906e656f209a6faef9dc2b2db3b31ab85516f2965fb52427d31c86907` | 7522 |
| `docs/logs/p3g0_slp_dashboard_unit.log` | 9048 | `8f9ad6853c276f152485e6a76a4d7d124a1df6bceda5ab3c89ff6592eb9952be` | 24 |
| `docs/logs/p3g0_slp_harness_tests.log` | 16975 | `6bc5fddd5d8e52cffcceee5f3f571e25efd7303a8c7fcd732ca0bf36150e2f33` | 84 |
| `docs/logs/p3g0_slp_harness_tests_tmpdir_in_project.log` | 17752 | `80a1c249ff746ed7f6d7493ee653b12168d26c7a575c242fea0aa267ec689f19` | 87 |
| `docs/logs/p3g0_slp_hook_proto_tests.log` | 259 | `57a031cfced540954666ffe8694a4cbfcb5fe6dae397c96d277217a4246c6132` | 0 |
| `docs/logs/p3g0_slp_rollback_after.log` | 3553 | `347801a914535e1c0c2f7d881e0f1d17f3c4fd5941fc8ae63f4f803734ce4423` | 5 |
| `docs/logs/p3g0_slp_rollback_before.log` | 2011 | `883666eddd0b00266ca6e1dcbe052093d55d7f8a1f17cf46fdb74ad89336a25d` | 5 |
| `docs/logs/p3g0_slp_rollback_mutants.log` | 1541 | `2dd0a9c4b575bb588c1a6c496ed6a0d030cb7cee66fb362e669c5129d6c2a1f6` | 0 |
| `docs/logs/p3g0_train_cpu_smoke_dry_run.log` | 4681 | `cb4380f0db7a0db3345a6da3f630489191b733580fe71d242e779e64b2d0da97` | 2 |
| `docs/logs/p3g0_train_cpu_smoke_make.log` | 1329 | `dafd189057152df5f6e62c237cf27a79a937c75e95d4bbd25ad2557c3076d481` | 0 |
| `docs/logs/p3g0_train_cpu_smoke_make_es.log` | 1329 | `f8c4a8f8ec7dc6df02cca28c1727a3ca11458785028c16ae9f1ed445b358c6da` | 0 |
| `docs/logs/p3g0_train_cpu_smoke_make_final.log` | 1329 | `624d7f26409e26d08f631daff667a6220c051cb806632139584a74f27fc6bcac` | 0 |
| `docs/logs/p3g0_train_cpu_smoke_make_v2.log` | 1329 | `3a4753aeb1361ff6abe964f7dc1f7f31cd7604c6f8432e1150815f557f569775` | 0 |
| `docs/logs/p3g0_train_cpu_smoke_refused_on_pilot.log` | 73 | `16d8b44b549dc13b03205723b5b52d5978fe5b6145267657397ba6edbe595463` | 0 |
| `docs/logs/p3g0_train_criterion_register.log` | 150 | `588168f6ee7025ef3d9457322614ab8a0fe3c103a4671995e0cce3cf126ba2f6` | 1 |
| `docs/logs/p3g0_train_criterion_run.log` | 151 | `0c42f3f3c3a51873840ec33a7539497b3c946f8f94ed99d51e1a70f7fb2bea08` | 0 |
| `docs/logs/p3g0_train_criterion_run_final_code.log` | 151 | `79a7f55b3e2bfca1596905b9d845b079f6e4ec8fbc3aff9b99b504d533ab03e0` | 0 |
| `docs/logs/p3g0_train_criterion_run_final_code_v2.log` | 151 | `a1684f1bf40489d4b2ff4747124dac2def4924fb8efda092855f8b7db7281dfb` | 0 |
| `docs/logs/p3g0_train_gpu_mock_approval_exit5.log` | 147 | `c608e30ec0810c134510bd4dc73332a1a870c0b8179e9e4d8b641b6085fa8a93` | 0 |
| `docs/logs/p3g0_train_make_dry_run.log` | 1604 | `06e3525cc04cab3dedbbce7e2abd358fea2a0ee9c904634e3515525d5efcfb6f` | 1 |
| `docs/logs/p3g0_train_make_train_bev_refusal.log` | 701 | `7e7b0eeed3cc6b86de9af1054b24c2beea7a64723b919f229d6f5655d7e70b1e` | 2 |
| `docs/logs/p3g0_train_pilot_dry_run.log` | 4634 | `9e3d7104e8056175255d0ab9c61be7ad4b76e3765dd6875e2c2bade7d9307675` | 2 |
| `docs/logs/p3g0_train_planted_leak.log` | 865 | `9e37264593bff66fdf4f02484302953f8ef9d43ef5711d5067dbac86747262b1` | 1 |
| `docs/logs/p3g0_train_planted_leak_v2.log` | 1344 | `645a30654ff3a09e1acc27a6064272956435fed63ad7702dc8bb612dea816f1b` | 1 |
| `docs/logs/p3g0_train_pytest_full.log` | 1537 | `3d5fbb49bec297a9d67591286dd2c402d1d3ef883302c409cdfe64ef73d07a7e` | 1 |
| `docs/logs/p3g0_train_pytest_full_final.log` | 9461 | `7c24a8beb7ed4ca74408e587d1710662739a0f576b55d0033e3a0d66343dedab` | 11 |
| `docs/logs/p3g0_train_pytest_full_v2.log` | 8742 | `1ddf81560525d2ec37cdba1fef0b91d3ecbe534010df06f7e6c2317b4d90cbed` | 11 |
| `docs/logs/p3g0_train_pytest_resume_leak_failures.log` | 5881 | `1b58c1dae0e89afd7ffe0df6add197ae50bc836c06acae957993e156e9ffdb47` | 2 |
