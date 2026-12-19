"""Main method: action-conditioned JEPA world model with SIGReg (LeJEPA-style anti-collapse) and CEM planning.

The model, SIGReg loss and planner are the shared ``openrealityview.worldmodel`` modules (the two baselines reuse the
same encoder cache, dataset, cost heads and planner); this folder names the method's entry points and settings.
Config profile: ``gpu_main`` with lambda_sigreg from the sweep (``scripts/p6_select_lambda.py``). See README.md.
"""

from openrealityview.worldmodel.losses import SIGReg
from openrealityview.worldmodel.model import WorldModel
from openrealityview.worldmodel.planner import CEMPlanner, WorldModelCost, WorldModelPlanner
from openrealityview.worldmodel.trainer import WorldModelSystem, build_planner, wm_train_step

PROFILE = "gpu_main"
__all__ = ["CEMPlanner", "PROFILE", "SIGReg", "WorldModel", "WorldModelCost", "WorldModelPlanner", "WorldModelSystem",
           "build_planner", "wm_train_step"]
