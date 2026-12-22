"""P6 policy checkpoints (world-model planner or BC baseline) and the closed-loop loading contract.

INFERENCE-SIDE module (no oracle or simulator imports; scanned by tests/test_p6_wm_no_oracle_leak.py).

File format (``torch.save`` of a plain dict, loaded with ``torch.load(weights_only=True)`` so no pickled code runs)::

    format, format_version (1), mode ("wm" | "bc"), cfg (plain dict), profile (str | None),
    encoder {name, kwargs, enc_dim, grid, cache_grid, weights_sha256 | None}, state_dict (model tensors, no encoder),
    meta (plain values: step, seed, label, config_sha256, cache_manifest_sha256, git, torch, ...), optimizer (optional)

Contract for the closed-loop harness::

    policy = load_policy(path, device="cpu")        # LoadedPolicy
    policy.reset()                                   # at episode start
    action, info = policy.act(obs, nav)              # obs: uint8 (6, 3, H, W) in REQUIRED_CAMERA_NAMES order
                                                     #      (or a dict camera -> (H, W, 3) uint8 RGB)
                                                     # nav: (11,) float32 -> action: np.float32 (2,) in [-1, 1]

The encoder is rebuilt by name from the checkpoint (stub: deterministic from kwargs; dinov2/vjepa2: local HF cache
only). Its weights are verified against ``weights_sha256`` when recorded. Token pooling from the cache grid to the model
grid (e.g. 2x4 -> 2x2) is applied exactly as in training (``PooledEncoder``).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import numpy as np
import torch
import torch.nn as nn

from ..geometry.calibration import REQUIRED_CAMERA_NAMES
from .bc import BCPolicy
from .encoders import build_encoder
from .tokens import PooledEncoder, grid_tuple
from .trainer import WorldModelSystem, build_bc_policy, build_planner

__all__ = [
    "CHECKPOINT_FORMAT",
    "CHECKPOINT_VERSION",
    "LoadedPolicy",
    "load_policy",
    "save_checkpoint",
    "state_sha256",
    "plain",
]

CHECKPOINT_FORMAT = "orv-p6-checkpoint"
CHECKPOINT_VERSION = 1
MODES = ("wm", "bc")
_NON_MODEL_PREFIXES = ("encoder.", "target_encoder.")
FRAME_SHAPE = (3, 144, 256)  # (C, H, W) of the ORV rig images; checked, not resized


def plain(obj: Any) -> Any:
    """Recursively convert to weights_only-safe builtins (dict/list/str/int/float/bool/None, tensors)."""
    if isinstance(obj, Mapping):  # int keys are kept (optimizer state is keyed by parameter index)
        return {(k if isinstance(k, (str, int)) and not isinstance(k, bool) else str(k)): plain(v)
                for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return [plain(v) for v in obj.tolist()]
    if isinstance(obj, Path):
        return str(obj)
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, str):  # also str subclasses such as torch.__version__ (TorchVersion)
        return str(obj)
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return float(obj)
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    raise TypeError(f"not serialisable without pickle: {type(obj).__name__}")


def state_sha256(module: nn.Module) -> str:
    """SHA-256 over the module's state_dict (sorted keys, raw little-endian bytes of each tensor, float32 view)."""
    h = hashlib.sha256()
    for key, tensor in sorted(module.state_dict().items()):
        t = tensor.detach().cpu().contiguous()
        h.update(key.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def save_checkpoint(path: Union[str, Path], obj: nn.Module, cfg: Mapping[str, Any], meta: Mapping[str, Any]) -> Path:
    """Atomically write a WorldModelSystem (mode "wm") or BCPolicy (mode "bc") checkpoint.

    ``meta`` must contain ``encoder`` = {name, kwargs, enc_dim, grid, cache_grid, weights_sha256}. Encoder tensors are
    never stored (they are rebuilt from the spec). ``meta["optimizer_state"]`` (optional) is stored for resume.
    """
    if isinstance(obj, WorldModelSystem):
        mode = "wm"
    elif isinstance(obj, BCPolicy):
        mode = "bc"
    else:
        raise TypeError(f"save_checkpoint expects WorldModelSystem or BCPolicy, got {type(obj).__name__}")
    enc = meta.get("encoder")
    if not isinstance(enc, Mapping) or "name" not in enc or "kwargs" not in enc:
        raise ValueError("meta['encoder'] must give name and kwargs (needed to rebuild the encoder at load time)")
    if str(enc["name"]).lower() in ("scratch_cnn", "scratch"):
        raise ValueError("trainable encoders cannot be rebuilt from a spec; checkpoint refused")
    state = {k: v.detach().cpu() for k, v in obj.state_dict().items() if not k.startswith(_NON_MODEL_PREFIXES)}
    rest = {k: v for k, v in meta.items() if k not in ("encoder", "optimizer_state")}
    payload = {
        "format": CHECKPOINT_FORMAT,
        "format_version": CHECKPOINT_VERSION,
        "mode": mode,
        "cfg": plain(cfg),
        "profile": plain(meta.get("profile")),
        "encoder": plain(enc),
        "state_dict": state,
        "meta": plain(rest),
    }
    if meta.get("optimizer_state") is not None:
        payload["optimizer"] = plain(meta["optimizer_state"])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def _build_encoder(spec: Mapping[str, Any], cfg: Mapping[str, Any], device: str) -> nn.Module:
    kwargs = dict(spec["kwargs"])
    if "grid" in kwargs:
        kwargs["grid"] = grid_tuple(kwargs["grid"])
    if "widths" in kwargs:
        kwargs["widths"] = tuple(int(w) for w in kwargs["widths"])
    enc = build_encoder(str(spec["name"]), **kwargs)
    if int(enc.enc_dim) != int(cfg["encoder"]["enc_dim"]):
        raise ValueError(f"encoder enc_dim {enc.enc_dim} != checkpoint cfg enc_dim {cfg['encoder']['enc_dim']}")
    expected = spec.get("weights_sha256")
    if expected is not None:
        got = state_sha256(enc)
        if got != expected:
            raise ValueError(f"encoder weights sha256 mismatch: checkpoint {expected[:12]} vs rebuilt {got[:12]}")
    return enc.to(device).eval()


class LoadedPolicy:
    """Uniform closed-loop interface over the WM planner and the BC baseline."""

    def __init__(self, mode: str, module: nn.Module, cfg: Mapping[str, Any], meta: Mapping[str, Any],
                 planner=None, device: str = "cpu") -> None:
        self.mode = mode
        self.module = module
        self.cfg = dict(cfg)
        self.meta = dict(meta)
        self.device = device
        self._planner = planner

    @property
    def label(self) -> str:
        return str(self.meta.get("label", "UNLABELED"))

    def reset(self) -> None:
        if self._planner is not None:
            self._planner.reset()

    def act(self, obs, nav) -> tuple:
        obs = _as_image_batch(obs)
        nav = np.asarray(nav, dtype=np.float32).reshape(-1)
        if nav.shape != (int(self.cfg["world_model"]["nav_dim"]),):
            raise ValueError(f"nav must have shape ({self.cfg['world_model']['nav_dim']},), got {nav.shape}")
        with torch.no_grad():
            if self._planner is not None:
                action, info = self._planner.act(obs, nav)
            else:
                action, info = self.module.act(obs, nav)
        action = np.asarray(action, dtype=np.float32).reshape(2)
        if not np.all(np.isfinite(action)):
            raise FloatingPointError("policy produced a non-finite action")
        return action, info


def _as_image_batch(obs) -> torch.Tensor:
    if isinstance(obs, Mapping):
        missing = [c for c in REQUIRED_CAMERA_NAMES if c not in obs]
        if missing:
            raise ValueError(f"observation misses cameras {missing}")
        obs = np.stack([np.transpose(np.asarray(obs[c]), (2, 0, 1)) for c in REQUIRED_CAMERA_NAMES])
    arr = np.asarray(obs) if not torch.is_tensor(obs) else obs.cpu().numpy()
    if arr.dtype != np.uint8:
        raise TypeError(f"images must be uint8, got {arr.dtype}")
    if arr.ndim != 4 or arr.shape[0] != len(REQUIRED_CAMERA_NAMES) or arr.shape[1] != FRAME_SHAPE[0]:
        raise ValueError(f"images must be (6, 3, H, W) in REQUIRED_CAMERA_NAMES order, got {arr.shape}")
    return torch.as_tensor(np.ascontiguousarray(arr))


#: CEM settings that may be changed at EVAL time without touching the trained weights (planner section only).
PLANNER_EVAL_KEYS = ("population", "elites", "iterations", "horizon", "init_std", "min_std", "seed", "top_k", "gamma",
                     "w_collision", "w_offroad", "w_progress", "disable_safety", "absorbing", "w_uncertainty",
                     "w_prior")


def load_policy(path: Union[str, Path], device: str = "cpu", planner_overrides: Optional[Mapping[str, Any]] = None
                ) -> LoadedPolicy:
    """Load a checkpoint written by ``save_checkpoint`` (scripts/p6_train.py) as a closed-loop policy.

    ``planner_overrides`` (optional, mode "wm" only) replaces keys of the checkpoint's ``planner`` section for this load
    (only the keys in PLANNER_EVAL_KEYS; anything else is refused). The weights and the architecture are unchanged, so
    the override is an evaluation setting; the effective values are recorded in ``LoadedPolicy.meta["planner_overrides"]``.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != CHECKPOINT_FORMAT or payload.get("format_version") != CHECKPOINT_VERSION:
        raise ValueError(f"{path}: not a {CHECKPOINT_FORMAT} v{CHECKPOINT_VERSION} checkpoint")
    mode = payload["mode"]
    if mode not in MODES:
        raise ValueError(f"{path}: unknown mode {mode!r}")
    cfg = payload["cfg"]
    applied = {}
    if planner_overrides:
        if mode != "wm":
            raise ValueError("planner_overrides apply to world-model checkpoints only")
        bad = sorted(set(planner_overrides) - set(PLANNER_EVAL_KEYS))
        if bad:
            raise ValueError(f"planner_overrides keys not allowed at eval time: {bad}")
        cfg = dict(cfg)
        cfg["planner"] = dict(cfg["planner"], **{k: planner_overrides[k] for k in planner_overrides})
        applied = {k: planner_overrides[k] for k in planner_overrides}
    grid = grid_tuple(cfg["encoder"]["grid"])
    encoder = _build_encoder(payload["encoder"], cfg, device)
    cache_grid = grid_tuple(payload["encoder"].get("cache_grid", cfg["encoder"].get("cache_grid", grid)))
    if cache_grid != grid:
        encoder = PooledEncoder(encoder, grid).to(device).eval()
    if mode == "wm":
        system = WorldModelSystem(cfg, encoder=None)
        system.load_state_dict(payload["state_dict"], strict=True)
        system.encoder = encoder  # attached after loading: encoder tensors are not part of the state_dict
        system.to(device).eval()
        planner = build_planner(cfg, system)
        module: nn.Module = system
    else:
        policy = build_bc_policy(cfg, encoder=None)
        policy.load_state_dict(payload["state_dict"], strict=True)
        policy.encoder = encoder  # attached after loading (encoder tensors are rebuilt from the spec)
        policy.to(device).eval()
        planner = None
        module = policy
    meta = dict(payload.get("meta", {}))
    meta["profile"] = payload.get("profile")
    meta["encoder"] = payload["encoder"]
    meta["planner_overrides"] = plain(applied)
    return LoadedPolicy(mode, module, cfg, meta, planner=planner, device=device)
