# P6 methods: one folder per driving method

All three methods share the same frozen DINOv2-small token cache, dataset, cost labels, BC baseline, CEM planner,
checkpoint format and closed-loop evaluation (`openrealityview/worldmodel/`, `openrealityview/closed_loop/`). Each
folder holds what is specific to one method.

| Folder | Method | How it drives | Train | Evaluated in |
|---|---|---|---|---|
| [`jepa_sigreg/`](jepa_sigreg/) | **Main**: action-conditioned JEPA world model, SIGReg anti-collapse | CEM planning on imagined latents + cost heads | `--mode wm --profile gpu_main --lambda-from lambda_choice.json` | `eval/s0`, `eval/s1`, `eval/s2`, `eval/vn_s0`, `eval/wm_nosafety_s0`, `eval/sub*` |
| [`law_style/`](law_style/) | Baseline: BC + auxiliary latent world-model loss (LAW-style) | the BC policy, no planning | `--mode law --profile gpu_main` | `eval/law_s0` |
| [`tdmpc_style/`](tdmpc_style/) | Baseline: stop-grad latent consistency + TD value (TD-MPC2-style) | CEM planning + terminal value | `--mode wm --profile abl_tdmpc` | `eval/tdmpc_s0` |

Plain BC (`--mode bc`) is the reference baseline for all three. The two baselines are approximations of the published
methods, named "-style" in every report.
