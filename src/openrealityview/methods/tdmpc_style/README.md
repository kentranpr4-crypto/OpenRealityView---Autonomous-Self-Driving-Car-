# Baseline: TD-MPC2-style (stop-grad latent consistency + value bootstrap)

* **Latent objective**: the shared world model with `stopgrad_target: true` and `lambda_sigreg: 0` (no SIGReg): the
  predictor matches a stop-grad target, as in TD-MPC2's latent consistency.
* **Value** (`value.py`): `ValueHead(z, nav)` = discounted planner cost of the states after this one, trained by TD(0) on
  the logged windows (`value_td_loss`): `V(z_r) ~ c_{r+1} + gamma * V(z_{r+1})` with a detached bootstrap.
* **Planning**: the shared CEM planner adds `w_value * gamma^H * V(z_H)` as the terminal term (looks beyond the 2 s
  horizon).
* **Config**: profile `abl_tdmpc` (`value.enabled: true`); off by default everywhere else (unchanged state_dict).
* **Question it answers**: does SIGReg anti-collapse beat stop-grad + value learning? Report row "TD-MPC2-style - WM".
* **Approximation**: no Q-ensemble, no policy prior, CEM instead of MPPI, and the value is that of the logged
  (noisy-expert) behaviour, not of the planner.
