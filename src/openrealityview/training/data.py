"""P26 training data loader for the LSS-BEV baseline (CPU-side; no torch import, no GPU, no training loop).

Each sample is returned as THREE separate dictionaries that never share keys:

* ``inputs``  : exactly the arguments of ``models.lss_bev.LSSBEV.forward`` (``INPUT_KEYS``). Built ONLY from
                ``InferenceFrame`` objects returned by ``datasets.replay.ReplayInferenceLoader``: RGB images,
                rig calibration (for the lift index) and ego pose (for the temporal warp). Nothing else is read.
* ``targets`` : supervision labels (``TARGET_KEYS``) from ``OracleTargets`` via ``datasets.oracle_loader``.
                Used only inside the loss and offline metrics. Never passed to a model.
* ``masks``   : per-cell weighting (``MASK_KEYS``) derived from calibration only (which BEV cells any camera
                frustum can reach). Used only inside the loss. It is not a model input.

Confinement (checked by tests/test_p26_ml_leak.py): the oracle loader is referenced only by
``BevSceneSource._targets``; the input path methods (``sample_inputs``, ``_scatter_index``, ``_observable``, ``_observable_ground_fov``) name no
oracle object.

Label semantics (see docs/P26_DATA_AUDIT.md): the BEV teacher is ``occupancy.npz`` ``grid`` (2, rows, cols) in the
CURRENT ego frame: channel 0 = occupancy class {0 free, 1 static obstacle, 2 dynamic obstacle} (footprint only),
channel 1 = drivable mask. There is no visibility channel: every cell is labelled, including the few cells outside
every camera image (about 2 % of cells under the ground-FOV mask). The loss mask ``observable`` is calibration-derived.

Shapes (per sample, no batch axis): images (T, N, 3, H, W) float32 in [0, 1]; scatter_index (N, D, Hf, Wf) int64;
warp_grids (T-1, rows_s, cols_s, 2) float32; targets drivable/dynamic (rows, cols) float32, occupancy_class int64;
masks observable (rows, cols) bool.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple, Union

import cv2
import numpy as np

from ..datasets.oracle_loader import OracleTargetLoader
from ..datasets.replay import ReplayInferenceLoader
from ..geometry.frames import invert, transform_points
from ..geometry.warp import BevGridSpec, relative_ego_transform
from ..models.lss_bev import depth_bin_values, ego_warp_grid, lift_scatter_index
from ..models.p3_heads import depth_targets_to_bins

__all__ = [
    "INPUT_KEYS",
    "TARGET_KEYS",
    "MASK_KEYS",
    "OCCUPANCY_CLASSES",
    "TrainSample",
    "BevSceneSource",
    "tiny_config",
    "collate",
]

#: Model inputs. MUST equal the parameters of LSSBEV.forward (checked by the leak tests).
INPUT_KEYS = ("images", "scatter_index", "warp_grids")
#: Oracle-derived labels. Loss and offline metrics only.
TARGET_KEYS = ("drivable", "dynamic", "occupancy_class")
#: Calibration-derived weights. Loss only.
MASK_KEYS = ("observable",)

OCCUPANCY_CLASSES = {0: "free", 1: "static_obstacle", 2: "dynamic_obstacle"}

#: ground_fov (default): a BEV cell centre at ego z=0 projects inside >= 1 camera image with depth in [min_m, max_m].
#: lift_reachable (DIAGNOSTIC ONLY): cell is hit by a discrete LSS lift sample. Aliased: the 18x32 feature grid
#: and 1.2 m depth bins leave most in-view cells unsampled (docs/P26_DATA_AUDIT.md section 3.4). Used by overfit v1.
OBSERVABLE_MODES = ("ground_fov", "lift_reachable")


@dataclass
class TrainSample:
    """One training sample. The three dicts are validated against their allow-lists on construction."""

    inputs: Dict[str, np.ndarray]
    targets: Dict[str, np.ndarray]
    masks: Dict[str, np.ndarray]
    meta: Dict[str, Any]

    def __post_init__(self) -> None:
        if tuple(sorted(self.inputs)) != tuple(sorted(INPUT_KEYS)):
            raise ValueError(f"inputs keys {sorted(self.inputs)} != allow-list {sorted(INPUT_KEYS)}")
        if tuple(sorted(self.targets)) != tuple(sorted(TARGET_KEYS)):
            raise ValueError(f"targets keys {sorted(self.targets)} != allow-list {sorted(TARGET_KEYS)}")
        if tuple(sorted(self.masks)) != tuple(sorted(MASK_KEYS)):
            raise ValueError(f"masks keys {sorted(self.masks)} != allow-list {sorted(MASK_KEYS)}")


@dataclass(frozen=True)
class _CamGeom:
    """Attribute view of one camera with what ``lift_scatter_index`` reads (K, width, height, T_ego_cam)."""

    K: np.ndarray
    width: int
    height: int
    T_ego_cam: np.ndarray


def tiny_config(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """CPU smoke/overfit variant of configs/train_bev.yaml: 72x128 input and T=2 (BEV grid unchanged).

    Only ``data.image_hw`` and ``data.temporal_frames`` change; the model architecture and the BEV grid are the
    configured ones, so the same code path is exercised. Not a training configuration.
    """
    import copy

    out = copy.deepcopy(dict(cfg))
    out["data"] = dict(out["data"])
    out["data"]["image_hw"] = [72, 128]
    out["data"]["temporal_frames"] = 2
    return out


class BevSceneSource:
    """Builds :class:`TrainSample` objects for one scene directory.

    Args:
        scene_dir: ``<dataset>/scenes/<scene_id>``.
        cfg: parsed training config (``configs/train_bev.yaml`` or a derived variant such as :func:`tiny_config`).
    """

    def __init__(self, scene_dir: Union[str, Path], cfg: Mapping[str, Any], *, observable_mode: str = "ground_fov"):
        if observable_mode not in OBSERVABLE_MODES:
            raise ValueError(f"observable_mode must be one of {OBSERVABLE_MODES}")
        self.observable_mode = observable_mode
        self.scene_dir = Path(scene_dir)
        self.cfg = dict(cfg)
        data = self.cfg["data"]
        self.T = int(data["temporal_frames"])
        self.H, self.W = (int(v) for v in data["image_hw"])
        self.cams: List[str] = list(data["camera_names"])
        self.spec = BevGridSpec.from_dict(self.cfg["grid"])
        bev_stride = int(self.cfg["model"]["bev_stride"])
        self.state_spec = BevGridSpec(self.spec.x_min, self.spec.x_max, self.spec.y_min, self.spec.y_max,
                                      self.spec.resolution * bev_stride)
        m = self.cfg["model"]["depth"]
        self.depth_vals = depth_bin_values(float(m["min_m"]), float(m["max_m"]), int(m["num_bins"]))
        self.feat_hw = ((self.H + 7) // 8, (self.W + 7) // 8)
        # Inference side: frames come only from the replay loader (guarded against targets/ paths).
        self.reader = ReplayInferenceLoader(self.scene_dir)
        missing = [c for c in self.cams if c not in self.reader.rig.cameras]
        if missing:
            raise ValueError(f"config cameras {missing} not in the scene calibration")
        # Label side: the oracle reader is created lazily and used ONLY by _targets().
        self._labels = None
        self._scatter: Union[np.ndarray, None] = None
        self._obs_cache: Union[np.ndarray, None] = None

    # ------------------------------------------------------------------ index helpers

    def sample_indices(self) -> List[int]:
        """Frame indices that have a full history of T frames (index >= T-1)."""
        return list(range(self.T - 1, len(self.reader)))

    # ------------------------------------------------------------------ INPUT path (inference-side only)

    def _scatter_index(self) -> np.ndarray:
        if self._scatter is None:
            rig_view = {
                name: _CamGeom(K=cal.intrinsics.K(), width=cal.intrinsics.width, height=cal.intrinsics.height,
                               T_ego_cam=cal.T_ego_camera.matrix())
                for name, cal in self.reader.rig.cameras.items()
            }
            self._scatter = lift_scatter_index(rig_view, self.cams, self.spec, self.feat_hw, (self.H, self.W),
                                               self.depth_vals).astype(np.int64)
        return self._scatter

    def _observable(self) -> np.ndarray:
        """Calibration-only loss mask (rows, cols) bool, see OBSERVABLE_MODES."""
        if self._obs_cache is None:
            if self.observable_mode == "ground_fov":
                self._obs_cache = self._observable_ground_fov()
            else:
                scatter = self._scatter_index()
                n = self.spec.rows * self.spec.cols
                flag = np.zeros(n + 1, dtype=bool)
                flag[scatter.reshape(-1)] = True
                self._obs_cache = flag[:n].reshape(self.spec.rows, self.spec.cols)
        return self._obs_cache

    def _observable_ground_fov(self) -> np.ndarray:
        """Cell centres at ego z = 0 that lie inside >= 1 camera image at depth in [min_m, max_m] (flat ground,
        no occlusion). Uses only calibration and the depth range of the config."""
        m = self.cfg["model"]["depth"]
        d_min, d_max = float(m["min_m"]), float(m["max_m"])
        C = self.spec.centers()
        pts = np.concatenate([C, np.zeros(C.shape[:2] + (1,)), np.ones(C.shape[:2] + (1,))], axis=-1).reshape(-1, 4)
        seen = np.zeros(pts.shape[0], dtype=bool)
        for cal in self.reader.rig.cameras.values():
            p = (np.linalg.inv(cal.T_ego_camera.matrix()) @ pts.T).T[:, :3]
            z = p[:, 2]
            K = cal.intrinsics.K()
            with np.errstate(divide="ignore", invalid="ignore"):
                u = K[0, 0] * p[:, 0] / z + K[0, 2]
                v = K[1, 1] * p[:, 1] / z + K[1, 2]
            W, H = cal.intrinsics.width, cal.intrinsics.height
            seen |= (z > d_min) & (z <= d_max) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
        return seen.reshape(self.spec.rows, self.spec.cols)

    def sample_inputs(self, index: int) -> Dict[str, np.ndarray]:
        """Model inputs for the frame at ``index`` (history of T frames). Reads RGB and ego pose only."""
        frames = self.reader.history(index, self.T)
        if len(frames) != self.T:
            raise ValueError(f"index {index} has only {len(frames)} frames of history (need {self.T})")
        T, N, H, W = self.T, len(self.cams), self.H, self.W
        images = np.empty((T, N, 3, H, W), dtype=np.float32)
        for t, fr in enumerate(frames):
            for i, cam in enumerate(self.cams):
                im = cv2.resize(np.asarray(fr.images[cam]), (W, H), interpolation=cv2.INTER_AREA)
                images[t, i] = im.transpose(2, 0, 1).astype(np.float32) / 255.0
        poses = [fr.ego.T_world_ego.matrix() for fr in frames]
        rows_s, cols_s = self.state_spec.shape
        if T > 1:
            grids = np.stack([ego_warp_grid(self.state_spec, relative_ego_transform(poses[t], poses[t - 1]))
                              for t in range(1, T)]).astype(np.float32)
        else:
            grids = np.zeros((0, rows_s, cols_s, 2), dtype=np.float32)
        return {"images": images, "scatter_index": self._scatter_index(), "warp_grids": grids}

    # ------------------------------------------------------------------ TARGET path (oracle; loss only)

    def _targets(self, frame_id: int) -> Dict[str, np.ndarray]:
        if self._labels is None:
            self._labels = OracleTargetLoader(self.scene_dir)
        tg = self._labels.load(frame_id)
        occ = np.asarray(tg.occupancy)
        n = (2, self.spec.rows, self.spec.cols)
        if occ.shape != n:
            raise ValueError(f"frame {frame_id}: occupancy shape {occ.shape} != {n} (grid mismatch with config)")
        ext = self._labels.load_extent()
        want = np.array([self.spec.x_min, self.spec.x_max, self.spec.y_min, self.spec.y_max, self.spec.resolution])
        if not np.allclose(ext, want):
            raise ValueError(f"occupancy extent {ext.tolist()} != config grid {want.tolist()}")
        cls = occ[0].astype(np.int64)
        if not set(np.unique(cls).tolist()) <= set(OCCUPANCY_CLASSES):
            raise ValueError(f"frame {frame_id}: unexpected occupancy classes {np.unique(cls).tolist()}")
        return {
            "drivable": occ[1].astype(np.float32),
            "dynamic": (cls == 2).astype(np.float32),
            "occupancy_class": cls,
        }

    # ------------------------------------------------------------------ public

    def sample(self, index: int) -> TrainSample:
        """Full sample for the frame at ``index``. ``inputs``, ``targets`` and ``masks`` are built separately."""
        inputs = self.sample_inputs(index)
        frame_id = self.reader.frame_ids[index]
        targets = self._targets(frame_id)
        masks = {"observable": self._observable()}
        meta = {
            "scene_dir": str(self.scene_dir),
            "scene_id": self.reader.metadata.scene_id,
            "split": self.reader.metadata.split,
            "seed": int(self.reader.metadata.seed),
            "is_synthetic_fixture": bool(self.reader.metadata.is_synthetic_fixture),
            "frame_id": int(frame_id),
            "history_frame_ids": [int(f) for f in self.reader.frame_ids[index - self.T + 1: index + 1]],
            "label": "ORACLE_SUPERVISION_ON_SYNTHETIC_DATA",
        }
        return TrainSample(inputs=inputs, targets=targets, masks=masks, meta=meta)

    # ------------------------------------------------------------------ P3 auxiliary TARGETS (depth bins, actors)
    # Added for the P3 trainer (additive; the P26 methods above are unchanged). These methods read TARGET files
    # (targets/depth/*.npz, targets/actors.json) and must never be used to build model inputs. They are not in
    # INPUT_PATH_METHODS, and tests/test_p26_ml_leak.py checks that the input path names no oracle object.

    def frame_id(self, index: int) -> int:
        """Frame id of the sample at ``index`` (no file is opened)."""
        return int(self.reader.frame_ids[index])

    def p3_targets(self, index: int, *, depth: bool = False, actors: bool = False) -> Dict[str, Any]:
        """Supervision for the P3 optional heads and for offline evaluation. TARGET side only.

        depth=True : ``depth_bin`` (T, N, Hf, Wf) int64 and ``depth_valid`` (T, N, Hf, Wf) bool for the T history
                     frames (index-T+1 .. index), from ``targets/depth/<cam>.npz`` (native z-depth) on the feature
                     grid (models.p3_heads.depth_targets_to_bins). Invalid cells hold DEPTH_IGNORE_INDEX.
        actors=True: ``actors`` for the target frame: dicts with id, class_name, is_dynamic, center_ego (ego metres,
                     actor origin), extent (extent_m, x/y/z). The ego vehicle is included with its class name;
                     p3_eval excludes it by class.
        """
        out: Dict[str, Any] = {}
        T = self.T
        fids = self.reader.frame_ids[index - T + 1: index + 1]
        if depth:
            per_frame = []
            for fid in fids:
                per_cam = []
                for cam in self.cams:
                    p = self.scene_dir / "frames" / f"{int(fid):06d}" / "targets" / "depth" / f"{cam}.npz"
                    with np.load(io.BytesIO(p.read_bytes()), allow_pickle=False) as z:
                        per_cam.append(z["depth"].astype(np.float32))
                per_frame.append(np.stack(per_cam))
            bins, valid = depth_targets_to_bins(np.stack(per_frame), self.depth_vals, self.feat_hw)
            out["depth_bin"] = bins.astype(np.int64)
            out["depth_valid"] = valid.astype(bool)
        if actors:
            fid = self.frame_id(index)
            raw = json.loads((self.scene_dir / "frames" / f"{fid:06d}" / "targets" / "actors.json").read_bytes())
            T_we = self.reader._read_timestamp(fid).ego.T_world_ego.matrix()
            Tew = invert(T_we)
            rows = []
            for a in raw:
                pos = np.asarray(a["T_world_actor"]["T"], dtype=float)[:3, 3]
                c = transform_points(Tew, pos[None])[0]
                rows.append({
                    "id": int(a["actor_id"]),
                    "class_name": str(a["class_name"]),
                    "is_dynamic": bool(a["is_dynamic"]),
                    "center_ego": [float(v) for v in c],
                    "extent": [float(v) for v in a["extent_m"]],
                })
            out["actors"] = rows
        return out


def collate(samples: Sequence[TrainSample]) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Stack samples along a new batch axis. All samples must share one scene (one rig, one scatter index)."""
    if not samples:
        raise ValueError("empty batch")
    scatter = samples[0].inputs["scatter_index"]
    for s in samples[1:]:
        if not np.array_equal(s.inputs["scatter_index"], scatter):
            raise ValueError("a batch must come from one scene (scatter_index differs)")
    inputs = {
        "images": np.stack([s.inputs["images"] for s in samples]),
        "scatter_index": scatter,
        "warp_grids": np.stack([s.inputs["warp_grids"] for s in samples]),
    }
    targets = {k: np.stack([s.targets[k] for s in samples]) for k in TARGET_KEYS}
    masks = {k: np.stack([s.masks[k] for s in samples]) for k in MASK_KEYS}
    return inputs, targets, masks
