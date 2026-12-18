"""Policy adapters for the closed-loop harness. Inference-side code: no simulator, oracle or label imports.

What a policy receives
----------------------
Every policy's ``act`` takes ONE argument, :class:`PolicyInputs`, built by :func:`make_policy_inputs` from a control
step's observation. It holds the frame id, the six camera images stacked in ``REQUIRED_CAMERA_NAMES`` order
(uint8, ``(6, 3, H, W)``) and the navigation vector ``(11,)``. Nothing else. The supervision record of the step (expert
action, crash and off-road flags, route completion) is never given to a policy. ``tests/test_p6_eval_policies.py``
enforces this with an AST scan of this module and a spy policy.

The one exception is :class:`ExpertPolicy`. It is a PRIVILEGED reference (MetaDrive's built-in PPO expert reads
simulator state and LiDAR). It is labelled ``EXPERT_PRIVILEGED_REFERENCE`` everywhere and is never a camera-only
result. The harness binds its state source with :meth:`ExpertPolicy.bind_privileged`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from ..geometry.calibration import REQUIRED_CAMERA_NAMES

__all__ = [
    "POLICY_KINDS",
    "IMAGE_POLICIES",
    "PRIVILEGED_POLICIES",
    "PolicyInputs",
    "make_policy_inputs",
    "RandomPolicy",
    "ConstantPolicy",
    "ExpertPolicy",
    "ModelPolicy",
    "build_policy",
    "compact_info",
]

POLICY_KINDS = ("bc", "wm", "expert", "random", "constant")
IMAGE_POLICIES = ("bc", "wm")
PRIVILEGED_POLICIES = ("expert",)


@dataclass(frozen=True)
class PolicyInputs:
    """The only thing a policy sees. ``images`` is None when the env was built without rendering."""

    frame_id: int
    images: Optional[np.ndarray]  # (6, 3, H, W) uint8 in REQUIRED_CAMERA_NAMES order, or None
    nav: np.ndarray  # (NAV_DIM,) float32


def make_policy_inputs(observation: Any) -> PolicyInputs:
    """Build :class:`PolicyInputs` from an observation object (``frame_id``, ``images``, ``nav``). Nothing else is read.

    The function takes ONE argument and reads three attributes. It cannot reach a supervision record.
    """
    images_map = getattr(observation, "images", None) or {}
    images = None
    if images_map:
        stack = []
        for name in REQUIRED_CAMERA_NAMES:
            if name not in images_map:
                raise ValueError(f"observation has no camera {name!r}")
            arr = np.asarray(images_map[name])
            if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
                raise ValueError(f"camera {name!r} must be (H, W, 3) uint8, got {arr.shape} {arr.dtype}")
            stack.append(np.ascontiguousarray(arr.transpose(2, 0, 1)))
        images = np.stack(stack, axis=0)
    nav = np.asarray(observation.nav, dtype=np.float32).reshape(-1).copy()
    return PolicyInputs(frame_id=int(observation.frame_id), images=images, nav=nav)


def compact_info(info: Any, *, max_elems: int = 64) -> Dict[str, Any]:
    """JSON-friendly copy of a policy info dict: scalars kept, small tensors/arrays turned into lists, the rest dropped."""
    out: Dict[str, Any] = {}
    if not isinstance(info, dict):
        return out
    for key, val in info.items():
        if hasattr(val, "detach"):  # torch tensor, without importing torch here
            val = val.detach().cpu().numpy()
        if isinstance(val, np.ndarray):
            if val.size <= max_elems:
                out[str(key)] = val.astype(float).reshape(-1).tolist() if val.dtype.kind in "fiu" else None
            continue
        if isinstance(val, (bool, int, float, str)) or val is None:
            out[str(key)] = val
    return out


class _BasePolicy:
    name: str = "base"
    uses_images: bool = False
    privileged: bool = False

    def reset(self, episode_seed: Optional[int] = None) -> None:  # pragma: no cover - overridden where stateful
        return None

    def act(self, inputs: PolicyInputs) -> Tuple[np.ndarray, Dict[str, Any]]:  # pragma: no cover - abstract
        raise NotImplementedError


class RandomPolicy(_BasePolicy):
    """Uniform actions in [-1, 1]^2. Reseeded per episode from (seed, episode seed): deterministic."""

    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self._seed = int(seed)
        self._rng = np.random.default_rng([self._seed])

    def reset(self, episode_seed: Optional[int] = None) -> None:
        ep = 0 if episode_seed is None else int(episode_seed)
        self._rng = np.random.default_rng([self._seed, ep])

    def act(self, inputs: PolicyInputs) -> Tuple[np.ndarray, Dict[str, Any]]:
        return self._rng.uniform(-1.0, 1.0, size=2).astype(np.float64), {}


class ConstantPolicy(_BasePolicy):
    """Fixed action every step (a trivial baseline; e.g. [0, 0.2] = straight, gentle throttle)."""

    name = "constant"

    def __init__(self, action: Sequence[float] = (0.0, 0.2)) -> None:
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.shape != (2,) or np.any(np.abs(a) > 1.0):
            raise ValueError(f"constant action must be 2 values in [-1, 1], got {list(action)}")
        self._a = a

    def act(self, inputs: PolicyInputs) -> Tuple[np.ndarray, Dict[str, Any]]:
        return self._a.copy(), {}


class ExpertPolicy(_BasePolicy):
    """PRIVILEGED reference: MetaDrive's built-in expert on simulator state. Not camera-only, never a baseline result."""

    name = "expert"
    privileged = True

    def __init__(self) -> None:
        self._source: Optional[Callable[[], np.ndarray]] = None

    def bind_privileged(self, source: Callable[[], np.ndarray]) -> None:
        """Harness hook: ``source`` is ``env.expert_action`` (current simulator state). Ignores the inputs."""
        self._source = source

    def act(self, inputs: PolicyInputs) -> Tuple[np.ndarray, Dict[str, Any]]:
        if self._source is None:
            raise RuntimeError("ExpertPolicy has no privileged source bound (harness must call bind_privileged)")
        return np.asarray(self._source(), dtype=np.float64).reshape(2), {}


class ModelPolicy(_BasePolicy):
    """Wraps a model object exposing ``act(images, nav) -> (action, info)`` and optionally ``reset()``.

    ``BCPolicy.act`` and ``WorldModelPlanner.act`` both have this shape. The model sees images and nav only.
    """

    uses_images = True

    def __init__(self, name: str, model: Any) -> None:
        self.name = str(name)
        self._model = model

    def reset(self, episode_seed: Optional[int] = None) -> None:
        if hasattr(self._model, "reset"):
            self._model.reset()

    def act(self, inputs: PolicyInputs) -> Tuple[np.ndarray, Dict[str, Any]]:
        if inputs.images is None:
            raise ValueError(f"{self.name} needs camera images: run with rendering enabled")
        action, info = self._model.act(inputs.images, inputs.nav)
        return np.asarray(action, dtype=np.float64).reshape(2), compact_info(info)


def checkpoint_sha256(path: Optional[Path]) -> Optional[str]:
    if path is None:
        return None
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _untrained_model(kind: str, wm_config: Dict[str, Any]) -> Any:
    """Build an UNTRAINED model from the config (seeded). Labelled untrained by the harness, never 'predicted'."""
    import torch

    from ..worldmodel.encoders import build_encoder
    from ..worldmodel.trainer import WorldModelSystem, build_bc_policy, build_planner

    enc_cfg = wm_config["encoder"]
    if str(enc_cfg["name"]) != "stub":
        raise ValueError(f"untrained smoke models use the stub encoder only (config encoder.name={enc_cfg['name']!r})")
    torch.manual_seed(int(wm_config.get("seed", 0)))
    encoder = build_encoder("stub", out_dim=int(enc_cfg["enc_dim"]), n_cams=int(enc_cfg["n_cams"]),
                            grid=tuple(int(x) for x in enc_cfg["grid"]), seed=int(wm_config.get("seed", 0)))
    if kind == "bc":
        model = build_bc_policy(wm_config, encoder)
    elif kind == "wm":
        system = WorldModelSystem(wm_config, encoder)
        model = build_planner(wm_config, system)
    else:  # pragma: no cover - guarded by the caller
        raise ValueError(kind)
    if hasattr(model, "eval"):
        model.eval()
    return model


def _checkpoint_model(kind: str, path: Path, device: str, planner_overrides: Optional[Dict[str, Any]] = None) -> Any:
    try:
        from ..worldmodel import checkpoint as ckpt  # owned by the world-model peer; may not exist yet
    except ImportError as exc:
        raise RuntimeError(
            "openrealityview.worldmodel.checkpoint.load_policy is not available yet (the world-model peer adds it). "
            "Use --checkpoint none for an UNTRAINED plumbing smoke."
        ) from exc
    loader = getattr(ckpt, "load_policy", None)
    if loader is None:
        raise RuntimeError("openrealityview.worldmodel.checkpoint has no load_policy(path, device)")
    if planner_overrides:  # eval-time CEM settings (PLANNER_EVAL_KEYS); the weights are unchanged by the load
        model = loader(str(path), device=device, planner_overrides=dict(planner_overrides))
    else:
        model = loader(str(path), device=device)
    if hasattr(model, "eval"):
        model.eval()
    return model


def build_policy(kind: str, *, checkpoint: Optional[str], wm_config: Optional[Dict[str, Any]] = None,
                 device: str = "cpu", constant_action: Sequence[float] = (0.0, 0.2),
                 random_seed: int = 0, planner_overrides: Optional[Dict[str, Any]] = None
                 ) -> Tuple[_BasePolicy, Dict[str, Any]]:
    """Factory. Returns ``(policy, info)`` where info records checkpoint path/sha and whether the model is untrained.

    ``checkpoint`` is a path, or None/"none" for an UNTRAINED model built from ``wm_config`` (image policies only).
    ``planner_overrides`` (wm checkpoints only) are applied at load time; ``info["planner_overrides"]`` records the
    values the loader actually applied.
    """
    if kind not in POLICY_KINDS:
        raise ValueError(f"unknown policy {kind!r}; expected one of {POLICY_KINDS}")
    if planner_overrides and kind != "wm":
        raise ValueError("planner overrides apply to the wm policy only")
    if kind == "random":
        return RandomPolicy(seed=random_seed), {"checkpoint": None, "checkpoint_sha256": None, "untrained": False}
    if kind == "constant":
        return ConstantPolicy(constant_action), {"checkpoint": None, "checkpoint_sha256": None, "untrained": False}
    if kind == "expert":
        return ExpertPolicy(), {"checkpoint": None, "checkpoint_sha256": None, "untrained": False}
    ck = None if checkpoint in (None, "", "none", "None") else Path(checkpoint)
    if ck is None:
        if planner_overrides:
            raise ValueError("planner overrides need a trained checkpoint (--checkpoint PATH), not an untrained model")
        if wm_config is None:
            raise ValueError("an untrained model needs the world-model config")
        model = _untrained_model(kind, wm_config)
        return ModelPolicy(kind, model), {"checkpoint": None, "checkpoint_sha256": None, "untrained": True}
    if not ck.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ck}")
    model = _checkpoint_model(kind, ck, device, planner_overrides)
    # A checkpoint written from an untrained model says so in its own label (e.g. UNTRAINED_TEST): keep that visible.
    label = str(getattr(model, "label", "") or "")
    untrained = "UNTRAINED" in label.upper()
    applied = dict((getattr(model, "meta", None) or {}).get("planner_overrides") or {})
    return ModelPolicy(kind, model), {"checkpoint": str(ck), "checkpoint_sha256": checkpoint_sha256(ck),
                                      "untrained": untrained, "checkpoint_label": label or None,
                                      "planner_overrides": applied}

