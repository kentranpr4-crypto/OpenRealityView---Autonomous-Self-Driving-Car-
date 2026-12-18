"""P6 JEPA-style action-conditioned world model over the 6-camera token grid (CPU-side model code).

Inference path (encoders, model, heads, planner, bc, tokens, checkpoint) must not import simulator, oracle, or target
code; enforced by tests/test_p6_wm_no_oracle_leak.py. Training glue (trainer.py, losses.py) works on in-memory batch
dicts only. ``data.py`` (window dataset joining cached features with oracle targets) is training-side and is NOT
re-exported here: it is the single module allowed to import the P6 oracle loader.
"""

from .bc import BCPolicy
from .checkpoint import LoadedPolicy, load_policy, save_checkpoint, state_sha256
from .diagnostics import count_parameters, embedding_stats, parameter_table
from .encoders import (
    DinoV2Encoder,
    EncoderUnavailableError,
    ScratchCNNEncoder,
    StubEncoder,
    TokenEncoder,
    VJepa2Encoder,
    build_encoder,
)
from .heads import CostHeads, OccupancyProbe
from .losses import SIGReg, bc_loss, cost_losses, downsample_bev_targets, prediction_loss, probe_loss
from .model import TARGET_MODES, AttentionPool, TokenProjector, WorldModel, ema_update, fixed_projection
from .planner import CEMPlanner, PlanResult, WorldModelCost, WorldModelPlanner
from .tokens import PooledEncoder, pool_tokens
from .trainer import (
    DEFAULT_CONFIG,
    WorldModelSystem,
    bc_train_step,
    build_bc_policy,
    build_optimizer,
    build_planner,
    load_config,
    seed_everything,
    wm_train_step,
)

__all__ = [
    "BCPolicy", "CEMPlanner", "CostHeads", "DEFAULT_CONFIG", "DinoV2Encoder", "EncoderUnavailableError",
    "LoadedPolicy", "OccupancyProbe", "PlanResult", "PooledEncoder", "SIGReg", "ScratchCNNEncoder", "StubEncoder",
    "TARGET_MODES", "TokenEncoder", "TokenProjector", "VJepa2Encoder", "WorldModel", "WorldModelCost",
    "WorldModelPlanner", "WorldModelSystem", "load_policy", "pool_tokens", "save_checkpoint", "state_sha256",
    "AttentionPool", "bc_loss", "bc_train_step", "build_bc_policy", "build_encoder", "build_optimizer",
    "build_planner", "cost_losses", "count_parameters", "downsample_bev_targets", "ema_update", "embedding_stats",
    "fixed_projection", "load_config", "parameter_table", "prediction_loss", "probe_loss", "seed_everything",
    "wm_train_step",
]
