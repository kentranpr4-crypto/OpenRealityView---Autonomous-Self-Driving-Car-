# Main method: JEPA world model + SIGReg + CEM planning

* **Latent**: frozen DINOv2-small tokens (6 cameras x 8 tokens x 384) -> trainable projector -> z (48 x 128).
* **World model**: 4-layer transformer predictor (d 128, 4 heads, history 2) conditioned on action and nav; predicts
  z(t+1) and rolls out H_train = 3 steps. Target = projector(next frame) **with** gradient (LeJEPA style).
* **Anti-collapse**: SIGReg (Epps-Pulley on 256 random 1-D projections of z, subsample <= 512 rows), weight lambda chosen
  by the sweep `lam_sweep_*` + `scripts/p6_select_lambda.py` (collapse gate, then highest effective rank).
* **Heads**: collision / off-road / progress (gradient into z); BEV occupancy probe (detached, visualisation and H4).
* **Planning**: CEM, horizon 10 (2 s), cost = collision + off-road - 0.5 progress, discounted by 0.95.
* **Code**: shared modules `worldmodel/model.py`, `worldmodel/losses.py` (SIGReg), `worldmodel/heads.py`,
  `worldmodel/planner.py`, `worldmodel/trainer.py`; re-exported by this package.
* **Config**: profile `gpu_main` (`configs/p6_worldmodel.yaml`). Ablations: `abl_frozen` (DINO-WM-style fixed
  projection), `abl_none` (no anti-collapse, negative control).
* **Hypotheses**: H1 (WM vs BC), H2 (safety cost), H3 (SIGReg vs none), H4 (probe vs prior); see `docs/P6_SPEC.md`.
