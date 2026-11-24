"""NeuralRenderer: novel virtual-view synthesis from BEV features, WITHOUT torch in the default environment.

Status: NEURAL_UNTRAINED. Random weights (fixed seed) only. Output is NOT a learned rendering and carries
NO evidence about the true scene. The UI must display ``info["label"]``.

Contract
    render(bev_features, virtual_pose, visibility=None, prev_image=None) -> (image, info)
      bev_features : float32 (C, H, W) on the BEV grid of ``bev_features`` in configs/renderer.yaml (ego frame)
      virtual_pose : VirtualViewRequest, VirtualCameraPose + T_world_ego, or a mapping with the same keys
      visibility   : optional (H, W) BEV evidence mask (True/1 = observed). None => grid-inside assumed.
      prev_image   : optional (288, 512, 3) uint8 previous rendered view (caller chooses its pose)
      image        : uint8 (288, 512, 3) RGB
      info         : dict with mode, label, backend, weights, latency_ms, stage_ms, ...

    NOT ACCEPTED: any oracle or teacher input. There is no target_rgb, actors, depth-GT, semantic-GT,
    or teacher-image parameter, and passing one raises TypeError. Keyword ``six_view_features`` is the
    only extra input and is used ONLY by the torch U-Net backend (ignored by the numpy backend).

Backends
    numpy_random : tiny 3-layer conv decoder in NumPy, random He-normal weights (seed from config).
                   Used when torch is not importable. Measured latency is reported in info.
    torch_random : NovelViewUNet (models/novel_view_unet.py), He-normal random init seeded from config. Used only
                   when requested (backend: torch) or when backend is auto AND torch is importable. The default in
                   configs/renderer.yaml is numpy. Verified on CPU (tests/test_torch_models.py); still UNTRAINED.

Checkpoints
    NEURAL_PREDICTED is refused unless a checkpoint AND a sidecar ``<ckpt>.eval.json`` with held-out evaluation
    metadata (keys in configs/renderer.yaml) are loaded. No checkpoint exists, so loading fails clearly.

Ground projection (no oracle; flat-ground assumption, same as geometry/ipm.py)
    For each virtual pixel: ray d = R_ego_virtual @ unproject(uv, 1, K) ; origin = t_ego_virtual ;
    hit = origin + t * d at z = ground_z ; BEV cell = BevGridSpec.metric_to_index(hit).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import cv2
import numpy as np
import yaml

from ..datasets.schema import ViewMode
from ..geometry.frames import check_se3, invert
from ..geometry.projection import K_from_fov
from ..geometry.warp import BevGridSpec

__all__ = [
    "NeuralRenderer",
    "VirtualViewRequest",
    "CheckpointUnavailableError",
    "NEURAL_UNTRAINED_LABEL",
    "OUT_HW",
    "REPO_ROOT",
]

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "renderer.yaml"
OUT_H, OUT_W = 288, 512
OUT_HW = (OUT_H, OUT_W)
NEURAL_UNTRAINED_LABEL = (
    "NEURAL_UNTRAINED: random untrained weights. Not a learned renderer, not evidence of the scene. "
    "No checkpoint, no held-out evaluation."
)
_SIDECAR_KEYS_DEFAULT = ("heldout_split", "metrics", "train_run_id", "config_sha256", "evaluated_at")


class CheckpointUnavailableError(RuntimeError):
    """Raised when a checkpoint cannot be loaded, so NEURAL_PREDICTED can never be claimed by accident."""


@dataclass(frozen=True)
class VirtualViewRequest:
    """Virtual camera request. ``T_world_virtual`` maps virtual OPTICAL coords to world.

    ``T_world_ego`` is REQUIRED because the BEV features live in the ego frame: the renderer needs the
    ego-to-world pose to express the virtual camera in the BEV frame.
    """

    T_world_virtual: np.ndarray
    T_world_ego: np.ndarray
    K: np.ndarray
    width: int = OUT_W
    height: int = OUT_H

    def __post_init__(self) -> None:
        check_se3(self.T_world_virtual)
        check_se3(self.T_world_ego)
        K = np.asarray(self.K, dtype=float)
        if K.shape != (3, 3):
            raise ValueError("K must be 3x3")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width/height must be positive")

    @property
    def T_ego_virtual(self) -> np.ndarray:
        return invert(self.T_world_ego) @ np.asarray(self.T_world_virtual, dtype=float)

    @classmethod
    def from_virtual_camera_pose(cls, pose: Any, T_world_ego: np.ndarray) -> "VirtualViewRequest":
        """From ``datasets.schema.VirtualCameraPose`` (uses its width/height and fov_h_deg)."""
        K = K_from_fov(int(pose.width), int(pose.height), float(pose.fov_h_deg))
        return cls(T_world_virtual=pose.T_world_virtual.matrix(), T_world_ego=T_world_ego, K=K,
                   width=int(pose.width), height=int(pose.height))

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> "VirtualViewRequest":
        allowed = {"T_world_virtual", "T_world_ego", "K", "width", "height"}
        extra = set(m) - allowed
        if extra:
            raise TypeError(f"unsupported virtual_pose keys: {sorted(extra)}")
        return cls(T_world_virtual=np.asarray(m["T_world_virtual"], dtype=float),
                   T_world_ego=np.asarray(m["T_world_ego"], dtype=float),
                   K=np.asarray(m["K"], dtype=float),
                   width=int(m.get("width", OUT_W)), height=int(m.get("height", OUT_H)))


def _load_config(config: Union[None, str, Path, Mapping[str, Any]]) -> Dict[str, Any]:
    if config is None:
        config = DEFAULT_CONFIG
    if isinstance(config, Mapping):
        return dict(config)
    path = Path(config)
    if not path.is_absolute() and not path.exists():
        path = REPO_ROOT / path
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return data


def _torch_importable() -> bool:
    # find_spec does not import torch, so this stays cheap and side-effect free.
    return importlib.util.find_spec("torch") is not None


class _NumpyRandomDecoder:
    """Random-weight 3-layer conv decoder in NumPy. Shapes: in -> h1 -> h2 -> 3 (sigmoid)."""

    def __init__(self, in_channels: int, hidden: Tuple[int, int], seed: int):
        rng = np.random.default_rng(seed)
        h1, h2 = hidden
        self.in_channels = in_channels
        self.w1 = self._he(rng, (h1, in_channels, 3, 3))
        self.b1 = np.zeros(h1, dtype=np.float32)
        self.w2 = self._he(rng, (h2, h1, 3, 3))
        self.b2 = np.zeros(h2, dtype=np.float32)
        self.w3 = self._he(rng, (3, h2, 1, 1))
        self.b3 = np.zeros(3, dtype=np.float32)

    @staticmethod
    def _he(rng: np.random.Generator, shape: Tuple[int, ...]) -> np.ndarray:
        fan_in = int(np.prod(shape[1:]))
        return (rng.standard_normal(shape) * math.sqrt(2.0 / fan_in)).astype(np.float32)

    @property
    def num_params(self) -> int:
        return sum(a.size for a in (self.w1, self.b1, self.w2, self.b2, self.w3, self.b3))

    @staticmethod
    def _conv3x3(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        """x: (C, H, W) float32, w: (O, C, 3, 3). 'same' padding via im2col + BLAS matmul."""
        C, H, W = x.shape
        xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
        win = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(1, 2))  # (C, H, W, 3, 3)
        cols = win.transpose(1, 2, 0, 3, 4).reshape(H * W, C * 9)
        wm = w.reshape(w.shape[0], C * 9).T                                    # (C*9, O)
        out = cols @ wm + b
        return out.T.reshape(w.shape[0], H, W)

    @staticmethod
    def _conv1x1(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        """x: (C, H, W), w: (O, C, 1, 1) -> (O, H, W)."""
        O, C = w.shape[0], w.shape[1]
        return (w.reshape(O, C) @ x.reshape(C, -1) + b[:, None]).reshape(O, x.shape[1], x.shape[2])

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """x: (in_channels, h, w) float32 -> (3, h, w) in (0, 1)."""
        h = np.maximum(self._conv3x3(x, self.w1, self.b1), 0.0)
        h = np.maximum(self._conv3x3(h, self.w2, self.b2), 0.0)
        y = self._conv1x1(h, self.w3, self.b3)
        return 1.0 / (1.0 + np.exp(-y))


class NeuralRenderer:
    """NEURAL_UNTRAINED renderer. See the module docstring for the contract and labels."""

    def __init__(self, config: Union[None, str, Path, Mapping[str, Any]] = None, *,
                 bev_spec: Optional[BevGridSpec] = None, backend: Optional[str] = None,
                 checkpoint: Optional[Union[str, Path]] = None):
        self.cfg = _load_config(config)
        bf = self.cfg["bev_features"]
        self.bev_spec = bev_spec or BevGridSpec.from_dict(bf)
        self.bev_channels = int(bf["channels"])
        self.ground_z = float(self.cfg["ground_projection"]["ground_z_m"])
        self.internal_scale = float(self.cfg["ground_projection"]["internal_scale"])
        self.mode = ViewMode.NEURAL_UNTRAINED
        self.checkpoint_path: Optional[str] = None
        self.checkpoint_meta: Optional[Dict[str, Any]] = None

        requested = backend or self.cfg.get("backend", "auto")
        if requested not in ("auto", "numpy", "torch"):
            raise ValueError("backend must be auto | numpy | torch")
        if requested == "torch" and not _torch_importable():
            raise CheckpointUnavailableError("backend 'torch' requested but torch is not installed")
        use_torch = requested == "torch" or (requested == "auto" and _torch_importable())
        self.backend = "torch_random" if use_torch else "numpy_random"

        nf = self.cfg["numpy_fallback"]
        self._numpy = _NumpyRandomDecoder(self.bev_channels + 4, tuple(nf["hidden_channels"]), int(nf["seed"]))
        self._torch_model = None
        if use_torch:
            self._torch_model = self._build_torch_model()

        if checkpoint is None:
            checkpoint = self.cfg.get("checkpoint")
        if checkpoint:
            self.load_checkpoint(checkpoint)

    # ----------------------------------------------------------------------------------- checkpoints
    def load_checkpoint(self, path: Union[str, Path]) -> None:
        """Load a learned checkpoint or raise CheckpointUnavailableError. Mode changes only on success."""
        p = Path(path)
        if not p.exists():
            raise CheckpointUnavailableError(
                f"checkpoint not found: {p}. No learned checkpoint exists in this project; NEURAL_PREDICTED "
                "is unavailable. The renderer stays NEURAL_UNTRAINED."
            )
        side = Path(str(p) + ".eval.json")
        if not side.exists():
            raise CheckpointUnavailableError(
                f"checkpoint {p} has no held-out evaluation sidecar {side.name}; refusing NEURAL_PREDICTED."
            )
        try:
            meta = json.loads(side.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise CheckpointUnavailableError(f"sidecar {side} is not valid JSON") from exc
        required = tuple(self.cfg.get("checkpoint_sidecar_required_keys", _SIDECAR_KEYS_DEFAULT))
        missing = [k for k in required if k not in meta]
        if missing:
            raise CheckpointUnavailableError(f"sidecar {side} lacks held-out eval keys: {missing}")
        if not _torch_importable():
            raise CheckpointUnavailableError("torch is not installed; cannot load a torch checkpoint")
        if self._torch_model is None:
            self._torch_model = self._build_torch_model()
        import torch  # only reached when torch is installed; NOT verified in this environment

        state = torch.load(str(p), map_location="cpu")
        self._torch_model.load_state_dict(state["model"] if isinstance(state, dict) and "model" in state else state)
        self._torch_model.eval()
        self.backend = "torch_checkpoint"
        self.checkpoint_path = str(p)
        self.checkpoint_meta = meta
        self.mode = ViewMode.NEURAL_PREDICTED

    def _build_torch_model(self) -> Any:
        """Random-init U-Net on CPU. The init is SEEDED from config (``novel_view_unet.init_seed``) inside a forked
        RNG, so two renderers give identical output and the global torch RNG state is left untouched."""
        import torch

        from ..models.novel_view_unet import NovelViewUNet

        u = self.cfg["novel_view_unet"]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(u.get("init_seed", 0)))
            model = NovelViewUNet(
                in_bev_channels=int(u["in_bev_channels"]),
                in_prev_image_channels=int(u["in_prev_image_channels"]),
                in_visibility_channels=int(u["in_visibility_channels"]),
                pose_dim=int(u["pose_dim"]),
                six_view_dim=int(u["six_view_dim"]),
                view_code_dim=int(u["view_code_dim"]),
                base_width=int(u["base_width"]),
                gru_hidden=int(u["gru_hidden"]),
                out_channels=int(u["out_channels"]),
                init=str(u.get("init", "he_normal")),
            )
        model.eval()
        return model

    # ----------------------------------------------------------------------------------- projection
    def _ground_sample(self, bev: np.ndarray, vis: np.ndarray, req: VirtualViewRequest,
                       h: int, w: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample BEV features/visibility onto an (h, w) virtual image by ray-ground intersection."""
        K = np.asarray(req.K, dtype=float)
        sx, sy = w / req.width, h / req.height
        fx, fy = K[0, 0] * sx, K[1, 1] * sy
        cx, cy = (K[0, 2] + 0.5) * sx - 0.5, (K[1, 2] + 0.5) * sy - 0.5
        uu, vv = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
        dx = (uu.reshape(-1) - cx) / fx
        dy = (vv.reshape(-1) - cy) / fy
        dirs_c = np.stack([dx, dy, np.ones_like(dx)], axis=-1)
        T = req.T_ego_virtual
        dirs_e = dirs_c @ T[:3, :3].T
        origin = T[:3, 3]
        dz = dirs_e[:, 2]
        below = dz < -1e-6
        t = np.where(below, (self.ground_z - origin[2]) / np.where(below, dz, -1.0), -1.0)
        hit_ok = below & (t > 0)
        px = origin[0] + t * dirs_e[:, 0]
        py = origin[1] + t * dirs_e[:, 1]
        row, col, inside = self.bev_spec.metric_to_index(px, py)
        ok = hit_ok & inside
        rr = np.clip(row, 0, self.bev_spec.rows - 1)
        cc = np.clip(col, 0, self.bev_spec.cols - 1)
        feats = bev[:, rr, cc] * ok[None, :]                      # (C, h*w)
        vis_s = (vis[rr, cc] * ok).astype(np.float32)             # (h*w,)
        return (feats.reshape(-1, h, w).astype(np.float32),
                vis_s.reshape(h, w),
                ok.reshape(h, w))

    # ----------------------------------------------------------------------------------- render
    def render(self, bev_features: np.ndarray, virtual_pose: Any,
               visibility: Optional[np.ndarray] = None, prev_image: Optional[np.ndarray] = None,
               *, six_view_features: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        t_start = time.perf_counter()
        bev = np.asarray(bev_features)
        if bev.ndim != 3 or bev.shape[1:] != self.bev_spec.shape:
            raise ValueError(f"bev_features must be (C, {self.bev_spec.shape[0]}, {self.bev_spec.shape[1]}), got {bev.shape}")
        if bev.shape[0] != self.bev_channels:
            raise ValueError(f"bev_features has {bev.shape[0]} channels, config expects {self.bev_channels}")
        if bev.dtype != np.float32:
            bev = bev.astype(np.float32)
        if not np.all(np.isfinite(bev)):
            raise ValueError("bev_features contains non-finite values")

        if isinstance(virtual_pose, VirtualViewRequest):
            req = virtual_pose
        elif isinstance(virtual_pose, Mapping):
            req = VirtualViewRequest.from_mapping(virtual_pose)
        else:
            raise TypeError("virtual_pose must be VirtualViewRequest or a mapping with T_world_virtual, T_world_ego, K")
        if (req.width, req.height) != (OUT_W, OUT_H):
            raise ValueError(f"virtual view must be {OUT_W}x{OUT_H}, got {req.width}x{req.height}")

        if visibility is None:
            vis = np.ones(self.bev_spec.shape, dtype=np.float32)
            vis_source = "none_assumed_inside_grid"
        else:
            vis = np.asarray(visibility, dtype=np.float32)
            if vis.shape != self.bev_spec.shape:
                raise ValueError(f"visibility must have shape {self.bev_spec.shape}, got {vis.shape}")
            vis_source = "provided"

        prev_used = prev_image is not None
        if prev_image is not None:
            prev = np.asarray(prev_image)
            if prev.shape != (OUT_H, OUT_W, 3) or prev.dtype != np.uint8:
                raise ValueError("prev_image must be uint8 (288, 512, 3)")

        t_geo = time.perf_counter()
        h = max(8, int(round(OUT_H * self.internal_scale)))
        w = max(8, int(round(OUT_W * self.internal_scale)))
        if self._torch_model is None:
            feats, vis_s, ground_ok = self._ground_sample(bev, vis, req, h, w)
            prev_in = (cv2.resize(prev, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0).transpose(2, 0, 1) \
                if prev_used else np.zeros((3, h, w), np.float32)
            x = np.concatenate([feats, prev_in, vis_s[None]], axis=0).astype(np.float32)
            t_net = time.perf_counter()
            y = self._numpy(x)                                    # (3, h, w) in [0, 1]
            t_net_end = time.perf_counter()
            backend_label = "numpy_random"
            num_params = self._numpy.num_params
        else:  # torch path: CPU, verified by tests/test_torch_models.py (still NEURAL_UNTRAINED)
            import torch

            feats, vis_s, ground_ok = self._ground_sample(bev, vis, req, OUT_H, OUT_W)
            prev_t = (prev.astype(np.float32) / 255.0).transpose(2, 0, 1) if prev_used else np.zeros((3, OUT_H, OUT_W), np.float32)
            t_net = time.perf_counter()
            with torch.no_grad():
                pose = torch.from_numpy(_pose_code(req)).unsqueeze(0)
                six = torch.zeros(1, 6, int(self.cfg["novel_view_unet"]["six_view_dim"]))
                if six_view_features is not None:
                    six = torch.from_numpy(np.asarray(six_view_features, np.float32)).unsqueeze(0)
                rgb, _ = self._torch_model(
                    torch.from_numpy(feats).unsqueeze(0), torch.from_numpy(prev_t).unsqueeze(0),
                    torch.from_numpy(vis_s).unsqueeze(0).unsqueeze(0), pose, six, None)
            y = rgb[0].numpy()
            t_net_end = time.perf_counter()
            backend_label = self.backend  # torch_random or torch_checkpoint
            num_params = int(sum(p.numel() for p in self._torch_model.parameters()))

        up = np.transpose(y, (1, 2, 0)).astype(np.float32)
        if up.shape[:2] != (OUT_H, OUT_W):
            up = cv2.resize(up, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)
        img = np.clip(np.rint(up * 255.0), 0, 255).astype(np.uint8)
        t_end = time.perf_counter()
        info: Dict[str, Any] = {
            "mode": self.mode.value,
            "label": NEURAL_UNTRAINED_LABEL if self.mode == ViewMode.NEURAL_UNTRAINED else "NEURAL_PREDICTED",
            "backend": backend_label,
            "weights": "random_untrained" if self.mode == ViewMode.NEURAL_UNTRAINED else "checkpoint",
            "checkpoint": self.checkpoint_path,
            "latency_ms": (t_end - t_start) * 1e3,
            "stage_ms": {
                "ground_projection": (t_net - t_geo) * 1e3,
                "network": (t_net_end - t_net) * 1e3,
            },
            "output_hw": [OUT_H, OUT_W],
            "internal_hw": [h, w] if backend_label == "numpy_random" else [OUT_H, OUT_W],
            "bev_shape": [int(v) for v in bev.shape],
            "visibility_source": vis_source,
            "ground_hit_fraction": float(np.mean(ground_ok)),
            "prev_image_used": prev_used,
            "six_view_used": six_view_features is not None and backend_label != "numpy_random",
            "oracle_inputs": False,
            "num_params": int(num_params),
            "seed": int(self.cfg["numpy_fallback"]["seed"]),
        }
        return img, info


def _pose_code(req: VirtualViewRequest) -> np.ndarray:  # pragma: no cover - torch path only
    from ..models.novel_view_unet import pose_encoding

    return pose_encoding(req.T_ego_virtual, req.K, req.width, req.height)
