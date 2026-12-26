"""TD-MPC2-style baseline (approximation): stop-grad latent consistency, TD value head, terminal value in planning.

Config profile: ``abl_tdmpc`` (configs/p6_worldmodel.yaml). Training stage: ``train_tdmpc_main`` (release/p6/run_plan.yaml).
See README.md in this folder.
"""

from .value import ValueHead, value_td_loss

PROFILE = "abl_tdmpc"
__all__ = ["PROFILE", "ValueHead", "value_td_loss"]
