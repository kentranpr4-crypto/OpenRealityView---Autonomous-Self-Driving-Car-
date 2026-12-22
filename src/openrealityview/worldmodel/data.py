"""Training-side window dataset: cached camera features (inference side) joined with oracle targets (training side).

TRAINING-SIDE ONLY. This is the single ``worldmodel`` module that imports the P6 oracle loader; no inference module
(encoders, model, heads, planner, bc, checkpoint, tokens, trainer) may import it (tests/test_p6_wm_no_oracle_leak.py).

Inputs
------
* ``cache_dir``: written by ``scripts/p6_cache_features.py``. ``cache_manifest.json`` + ``<scene_id>.npz`` with
  ``feats`` float16 (T, 6, K_cache, D), ``nav`` float32 (T, 11), ``frame_ids`` int64 (T,), ``split`` (str).
* ``dataset_dir``: the P6 dataset root (``scenes/<scene_id>/...``). Targets come from ``p6_oracle_loader``:
  ``executed_action``, ``expert_action``, ``crash_vehicle``, ``crash_object``, ``out_of_road``, ``progress_m`` and
  ``occupancy.npz``. The cache never contains targets.

Time alignment (decided here, tested in tests/test_p6_cache_windows.py)
-----------------------------------------------------------------------
Scene rows are consecutive frames r = 0..N-1 (frame ids contiguous within a window). A window starting at row ``s``
with length W = history + horizon holds rows r = s .. s+W-1, indexed by j = 0..W-1 (row r = s + j).

* state j = observation at row s+j (features, nav) and the BEV occupancy at that row (both "state before the step").
* ``actions[j]`` (j = 0..W-2) = ``executed_action`` of row s+j. It moves state j -> state j+1 (WM input).
* ``expert_actions[j]`` (j = 0..W-2) = ``expert_action`` of row s+j (BC label for state j).
* Outcome flags of row r describe the step r -> r+1 (``sim/types.py``). A cost label belongs to the PREDICTED state
  q (a scene row; q = s+j). The step that PRODUCES state q goes from row q-1 to row q, so its outcome is row q-1.

  Horizon cost labels (slice 3, ``train.cost_label_horizon_k``, default k = 5 control steps = 1 s)::

      collision[q] = 1  iff  crash_vehicle|crash_object is set on some outcome row o, q-1 <= o <= q+k-2
      offroad[q]   = 1  iff  out_of_road is set on some outcome row o,               q-1 <= o <= q+k-2

  i.e. a terminal event happens within the next k steps, the step that produces state q being the first of them (the
  steps producing states q .. q+k-1). Outcome rows outside the scene (o < 0 or o > N-1) are ignored. With k = 1 the label
  is exactly the step into state q, ``collision[q] = crash[q-1]``: the slice-2 definition, reproduced by
  :func:`horizon_event_labels` (tests/test_p6_cache_windows.py checks the identity).
  ``progress[j] = progress_m of row s+j-1`` (metres travelled during the step that produced state j) is unchanged.
  ``outcome_valid[j]`` is False only when row s+j-1 does not exist (first row of the scene); the model only reads
  labels at j >= history >= 1, so the invalid entries are never used by training.

  WHY k > 1: the collector writes every terminal flag on the LAST row of its episode (measured on runs/p6/data/p6v2:
  35/35 collision and 72/72 off-road train episodes). That row's outcome is a step to a frame that is not in the
  scene, so with k = 1 no window can read it and the collision / off-road labels have zero positives. With k > 1 the
  k-1 states before each terminal event are labelled positive.
* The rollout targets are states h..W-1 (h = history), matching ``WorldModelSystem.compute`` (which reads
  ``collision[:, h:]`` etc. against ``z_roll``).

Terminal-absorbing windows (v2, ``terminal_absorbing=True``, default off = the p6run1 windows)
---------------------------------------------------------------------------------------------
An episode that ends in a collision or off the road stops at its last row N-1, so the state the incident produces (row
N) is never recorded, and a window can show an incident only in its last k-1 rollout steps. With absorbing windows a
window of such a scene may start as late as row N-h: its rows >= N repeat the last frame as ABSORBED states. For state
q >= N the label of the incident type is 1, progress is progress_m of row N-1 at q = N and 0 afterwards, and

* ``state_valid[j]`` is False: the latent-prediction, SIGReg and probe losses skip it (no real observation exists);
* ``actions[j]`` of the transition N-1 -> N is the executed action that caused the incident; later ones are uniform in
  [-1, 1], drawn from a generator seeded by (scene id, start row): after an incident no action changes the outcome;
* ``expert_valid[j]`` is False (there is no expert label for an absorbed state).

Scenes that end by the step limit or at the destination have no absorbed rows. Off-by-one check: the state at q = N gets
the label of outcome row N-1, exactly the k = 1 label of the step into q.

Training packs: ``cache_dir`` may be a pack (scripts/p6_pack_training.py: features and targets of one or more datasets in
a few arrays). It is memory-mapped, so nothing is loaded up front; worker processes reopen the files. Items equal those of
the unpacked dataset except that ``occupancy`` is (W, 2, 60, 40): class and drivable target already on the probe grid.

Split rules: only scenes whose cache entry AND scene metadata say ``split`` are loaded. ``test_heldout`` is refused
unless ``purpose="eval"`` (explicit error, :class:`HeldoutSplitError`).

Frame-0 rule (slice 2, ``drop_first_frame=True`` default): the first accepted row of every scene (frame 0 in every
dataset written so far) is removed before windowing. Its observation is not reproducible across identical simulator
runs on llvmpipe (P6_SPEC section 3), so it never enters a training window. Removing it also makes the outcome of the
new first row invalid (``outcome_valid`` False), which the cost losses already ignore at j < history.

Label balance (slice 2, counts the HORIZON labels since slice 3): :meth:`P6WindowDataset.label_balance` counts the positive
and negative collision / offroad labels at the positions the training objective reads (j >= history), per split;
:func:`suggested_pos_weight` turns the train counts into a BCE ``pos_weight`` (neg / pos, capped).
:func:`window_label_counts` is the same count as a pure function of the scene flags (no features, no cache), so the
balance can be reported for a dataset before any feature cache exists.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from ..datasets.p6_oracle_loader import load_occupancy, load_step_targets  # TRAINING-SIDE ONLY (see module doc)
from ..datasets.p6_schema import NAV_DIM, P6_SPLITS
from .cache_format import CACHE_FORMAT, CACHE_MANIFEST_NAME, read_cache_manifest, sha256_file
from .tokens import grid_tuple, pool_tokens

__all__ = [
    "suggested_pos_weight",
    "incident_sampling_weights",
    "CACHE_MANIFEST_NAME",
    "CACHE_FORMAT",
    "DEFAULT_COST_LABEL_HORIZON_K",
    "HeldoutSplitError",
    "P6WindowDataset",
    "build_window",
    "contiguous_window_starts",
    "horizon_event_labels",
    "window_label_counts",
    "read_cache_manifest",
    "sha256_file",
]

OCC_SHAPE = (2, 240, 160)
PACK_FORMAT = "orv-p6-training-pack-1"
PACK_JSON = "pack.json"
PACK_FACTOR = 4  # BEV reduction stored in a pack; must equal probe.factor of the model config
#: Control steps of the horizon cost labels (``train.cost_label_horizon_k``). 5 control steps = 1 s at dt 0.2 s.
DEFAULT_COST_LABEL_HORIZON_K = 5


class HeldoutSplitError(ValueError):
    """Raised when the held-out split is requested for anything other than evaluation."""


def contiguous_window_starts(frame_ids: Sequence[int], length: int) -> List[int]:
    """Row indices s such that frame_ids[s .. s+length-1] are consecutive integers."""
    fid = np.asarray(frame_ids, dtype=np.int64)
    out = []
    for s in range(0, fid.shape[0] - length + 1):
        if np.all(np.diff(fid[s:s + length]) == 1):
            out.append(s)
    return out


def suggested_pos_weight(pos: int, neg: int, cap: float = 50.0) -> float:
    """BCE pos_weight = neg / pos, clipped to [1, cap]. With no positives the weight is 1 (nothing to up-weight).

    ``pos`` / ``neg`` are counts of the HORIZON labels at the positions the objective reads (P6WindowDataset.label_balance).
    With no positive the weight silently stays 1: the training CLI records a label warning in that case."""
    if cap < 1.0:
        raise ValueError("cap must be >= 1")
    if pos <= 0 or neg <= 0:
        return 1.0
    return float(min(max(neg / pos, 1.0), cap))


def horizon_event_labels(flag: np.ndarray, state_rows: np.ndarray, k: int) -> np.ndarray:
    """Horizon label of predicted states (see the module docstring).

    ``flag``: (N,) bool outcome flags of one scene (row o = outcome of the step o -> o+1). ``state_rows``: integer scene
    rows q of the predicted states, any shape. Returns a bool array of ``state_rows``' shape: True iff the flag is set on
    some outcome row o with q-1 <= o <= q+k-2 and 0 <= o <= N-1. With k = 1 this is ``flag[q-1]`` (0 when q-1 < 0).
    """
    if int(k) < 1:
        raise ValueError("cost_label_horizon_k must be >= 1")
    flag = np.asarray(flag, dtype=bool)
    n = flag.shape[0]
    q = np.asarray(state_rows, dtype=np.int64)
    offs = np.arange(int(k), dtype=np.int64) - 1  # q-1 .. q+k-2
    outcome = q[..., None] + offs
    valid = (outcome >= 0) & (outcome < n)
    hit = flag[np.clip(outcome, 0, max(n - 1, 0))] & valid
    return hit.any(axis=-1)


def incident_sampling_weights(is_incident: np.ndarray, frac: float) -> np.ndarray:
    """Per-window sampling weights: incident windows get total probability ``frac``, the others 1 - frac (each group
    uniform). ``is_incident``: (W,) bool. Returns weights that sum to 1. Both groups must be non-empty."""
    is_incident = np.asarray(is_incident, dtype=bool)
    n_pos, n = int(is_incident.sum()), int(is_incident.size)
    if not 0.0 < float(frac) < 1.0:
        raise ValueError("incident_sample_frac must be in (0, 1)")
    if n_pos == 0 or n_pos == n:
        raise ValueError(f"incident sampling needs both kinds of windows ({n_pos} incident of {n})")
    return np.where(is_incident, float(frac) / n_pos, (1.0 - float(frac)) / (n - n_pos))


def window_label_counts(scenes: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]], *, history: int, length: int,
                        k: int) -> Dict[str, object]:
    """Positive / negative counts of the horizon cost labels at the positions the objective reads.

    ``scenes``: one ``(starts, crash, offroad)`` triple per scene: ``starts`` = window start rows (int, the scene rows
    after the frame-0 rule), ``crash`` / ``offroad`` = (N,) bool outcome flags of the same rows. A window of ``length``
    rows contributes the labels of its states j = history .. length-1 (the rows s+j). Counts are over (window, state)
    pairs, i.e. what the loss sees (overlapping windows count again).
    """
    h, length = int(history), int(length)
    pos = {"collision": 0, "offroad": 0}
    tot = 0
    for starts, crash, offroad in scenes:
        starts = np.asarray(starts, dtype=np.int64)
        if starts.size == 0:
            continue
        rows = starts[:, None] + np.arange(h, length, dtype=np.int64)[None, :]
        pos["collision"] += int(horizon_event_labels(crash, rows, k).sum())
        pos["offroad"] += int(horizon_event_labels(offroad, rows, k).sum())
        tot += int(rows.size)
    out: Dict[str, object] = {"label_positions": tot, "cost_label_horizon_k": int(k)}
    for key in ("collision", "offroad"):
        neg = tot - pos[key]
        out[key] = {"pos": pos[key], "neg": neg, "pos_frac": (pos[key] / tot) if tot else None}
    return out


def build_window(*, start: int, length: int, feats: np.ndarray, nav: np.ndarray, executed: np.ndarray,
                 expert: np.ndarray, crash: np.ndarray, offroad: np.ndarray, progress: np.ndarray,
                 occupancy_row: Callable[[int], np.ndarray], cost_label_horizon_k: int) -> Dict[str, np.ndarray]:
    """Pure alignment of one window (see module docstring). Scene-level arrays are indexed by scene row.

    feats (N, 6, K, D), nav (N, 11), executed/expert (N, 2), crash/offroad (N,) bool, progress (N,) float.
    ``occupancy_row(r)`` returns the (2, 240, 160) uint8 grid of scene row r (called only for rows in the window).
    ``cost_label_horizon_k``: horizon of the collision / offroad labels (required: no silent default).
    """
    if start < 0 or start + length > feats.shape[0]:
        raise IndexError(f"window [{start}, {start + length}) outside {feats.shape[0]} rows")
    rows = np.arange(start, start + length)
    prev = rows - 1
    outcome_valid = prev >= 0
    prev_c = np.clip(prev, 0, None)
    out = {
        "feats": np.asarray(feats[rows], dtype=np.float32),
        "nav": nav[rows].astype(np.float32),
        "actions": executed[rows[:-1]].astype(np.float32),
        "expert_actions": expert[rows[:-1]].astype(np.float32),
        "collision": horizon_event_labels(crash, rows, cost_label_horizon_k).astype(np.float32),
        "offroad": horizon_event_labels(offroad, rows, cost_label_horizon_k).astype(np.float32),
        "progress": np.where(outcome_valid, progress[prev_c], 0.0).astype(np.float32),
        "outcome_valid": outcome_valid,
        "occupancy": np.stack([np.asarray(occupancy_row(int(r)), dtype=np.uint8) for r in rows]),
    }
    return out


def build_absorbing_window(*, start: int, length: int, scene_key: int, **scene) -> Dict[str, np.ndarray]:
    """:func:`build_window` for a scene that ended in an incident, with rows >= N absorbed (module docstring).

    Takes build_window's scene arrays; ``scene_key`` seeds the actions after the incident. Adds ``state_valid`` (W,) and
    ``expert_valid`` (W-1,). A window that needs no absorbed row equals build_window's (plus the two all-True masks).
    """
    n = scene["feats"].shape[0]
    n_abs = max(0, start + length - n)
    if start < 0 or start >= n:
        raise IndexError(f"window start {start} outside {n} rows")
    if n_abs and not (scene["crash"][-1] or scene["offroad"][-1]):
        raise ValueError("absorbed rows need a scene that ended in a collision or off the road")

    def pad(a: np.ndarray, value=None) -> np.ndarray:
        tail = a[start:]
        if not n_abs:
            return tail[:length]
        fill = np.repeat(a[-1:], n_abs, axis=0) if value is None else np.full((n_abs, *a.shape[1:]), value, a.dtype)
        return np.concatenate([tail, fill], axis=0)

    # build_window on the real rows only, then extend every key
    real = length - n_abs
    crash, offroad, progress = scene["crash"], scene["offroad"], scene["progress"]
    k = scene["cost_label_horizon_k"]
    rows = np.arange(start, start + length)
    col = horizon_event_labels(crash, rows, k) | ((rows >= n) & bool(crash[-1]))
    off = horizon_event_labels(offroad, rows, k) | ((rows >= n) & bool(offroad[-1]))
    prev = rows - 1
    prog = np.where((prev >= 0) & (prev < n), progress[np.clip(prev, 0, n - 1)], 0.0)
    actions = pad(scene["executed"], 0.0)[:length - 1].astype(np.float32)
    n_after = max(0, start + length - 1 - n)  # transitions that start in an absorbed row
    if n_after:
        rng = np.random.default_rng([int(scene_key), int(start)])
        actions = np.concatenate([actions[:length - 1 - n_after], rng.uniform(-1.0, 1.0, (n_after, 2))]).astype(np.float32)
    occ = [np.asarray(scene["occupancy_row"](int(r)), dtype=np.uint8) for r in rows[:real]]
    return {
        "feats": np.asarray(pad(scene["feats"]), dtype=np.float32),
        "nav": pad(scene["nav"]).astype(np.float32),
        "actions": actions,
        "expert_actions": pad(scene["expert"], 0.0)[:length - 1].astype(np.float32),
        "collision": col.astype(np.float32),
        "offroad": off.astype(np.float32),
        "progress": prog.astype(np.float32),
        "outcome_valid": prev >= 0,
        "occupancy": np.stack(occ + [occ[-1]] * n_abs),
        "state_valid": rows < n,
        "expert_valid": rows[:-1] < n,
    }


@dataclass
class _Scene:
    scene_id: str
    split: str
    frame_ids: np.ndarray  # (N,) int64
    feats: np.ndarray  # (N, 6, K, D) float16, already pooled to the model grid
    nav: np.ndarray  # (N, 11) float32
    executed: np.ndarray  # (N, 2) float32  [oracle]
    expert: np.ndarray  # (N, 2) float32  [oracle]
    crash: np.ndarray  # (N,) bool       crash_vehicle or crash_object  [oracle]
    offroad: np.ndarray  # (N,) bool      [oracle]
    progress: np.ndarray  # (N,) float32   [oracle]
    scene_dir: Path
    dropped_frame_id: Optional[int] = None  # first accepted frame, removed by drop_first_frame
    pack_rows: Optional[Tuple[int, int]] = None  # rows of this scene in the pack arrays
    occ: Optional[np.ndarray] = None  # (N, 2, 60, 40) uint8 view into the pack  [oracle]


def scene_subset_key(scene_id: str, subset_seed: int) -> str:
    """Deterministic order of scenes for nested subsets (sha256 of ``"<seed>:<scene_id>"``)."""
    return hashlib.sha256(f"{int(subset_seed)}:{scene_id}".encode("utf-8")).hexdigest()


class P6WindowDataset(Dataset):
    """Windows of ``history + horizon`` consecutive frames within one scene; items are dicts of tensors.

    Keys: feats (W,6,K,D) f32, nav (W,11), actions (W-1,2) [executed], expert_actions (W-1,2), collision/offroad/
    progress (W,) f32 (predicted-state labels), outcome_valid (W,) bool, occupancy (W,2,240,160) uint8,
    scene_index () int64, start_row () int64. See the module docstring for the alignment.
    """

    def __init__(self, cache_dir: Union[str, Path], dataset_dir: Union[str, Path], split: str, *, history: int,
                 horizon: int, k_grid: Tuple[int, int] = (2, 4), purpose: str = "train",
                 expected_enc_dim: Optional[int] = None, max_scenes: Optional[int] = None,
                 subset_seed: Optional[int] = None,
                 drop_first_frame: bool = True,
                 cost_label_horizon_k: int = DEFAULT_COST_LABEL_HORIZON_K,
                 terminal_absorbing: bool = False) -> None:
        if split not in P6_SPLITS:
            raise ValueError(f"split must be one of {P6_SPLITS}, got {split!r}")
        if split == "test_heldout" and purpose != "eval":
            raise HeldoutSplitError("refusing to load the test_heldout split for purpose "
                                    f"{purpose!r}: the held-out split is reserved for closed-loop evaluation")
        if purpose not in ("train", "eval"):
            raise ValueError("purpose must be 'train' or 'eval'")
        if history < 1 or horizon < 1:
            raise ValueError("history and horizon must be >= 1")
        if int(cost_label_horizon_k) < 1:
            raise ValueError("cost_label_horizon_k must be >= 1")
        self.split = split
        self.purpose = purpose
        self.history = int(history)
        self.horizon = int(horizon)
        self.length = self.history + self.horizon
        self.k_grid = grid_tuple(k_grid)
        self.drop_first_frame = bool(drop_first_frame)
        self.cost_label_horizon_k = int(cost_label_horizon_k)
        self.terminal_absorbing = bool(terminal_absorbing)
        self.dataset_dir = Path(dataset_dir)
        self.cache_dir = Path(cache_dir)

        manifest = read_cache_manifest(self.cache_dir)
        self.cache_manifest = manifest
        cache_grid = grid_tuple(manifest["k_grid"])
        if manifest["dtype"] != "float16":
            raise ValueError(f"cache dtype {manifest['dtype']} unsupported by the loader (expected float16)")
        if expected_enc_dim is not None and int(manifest["enc_dim"]) != int(expected_enc_dim):
            raise ValueError(f"cache enc_dim {manifest['enc_dim']} != expected {expected_enc_dim}")
        self._check_dataset_manifest(manifest)
        self.cache_grid = cache_grid
        self.pack: Optional[dict] = None
        if (self.cache_dir / PACK_JSON).is_file():
            self.pack = json.loads((self.cache_dir / PACK_JSON).read_text(encoding="utf-8"))
            if self.pack.get("format") != PACK_FORMAT:
                raise ValueError(f"unknown training pack format {self.pack.get('format')!r}")
            if self.k_grid != cache_grid:
                raise ValueError("a training pack cannot be pooled to another token grid at load time")
            with np.load(self.cache_dir / "steps.npz", allow_pickle=False) as z:
                self._pack_steps = {k: z[k] for k in z.files}

        scenes_meta = sorted((s for s in manifest["scenes"].items() if s[1]["split"] == split), key=lambda kv: kv[0])
        if max_scenes is not None:
            if subset_seed is not None:
                # Nested random subsets for the data-scaling curve: one fixed order per seed, so the first 100 scenes
                # are contained in the first 300, which are contained in the first 1000 (independent of scene ids,
                # so every noise block is represented in proportion).
                scenes_meta = sorted(scenes_meta, key=lambda kv: scene_subset_key(kv[0], int(subset_seed)))
            scenes_meta = sorted(scenes_meta[: int(max_scenes)], key=lambda kv: kv[0])
        if self.pack is not None:
            self._scenes: List[_Scene] = [self._pack_scene(sid) for sid, _ in scenes_meta]
            del self._pack_steps
            self._attach_pack()
        else:
            self._scenes = [self._load_scene(sid, meta) for sid, meta in scenes_meta]
        self._index: List[Tuple[int, int]] = []
        for si, sc in enumerate(self._scenes):
            for s in self._window_starts(sc):
                self._index.append((si, s))
        self.dropped_first_frames: Dict[str, int] = {
            sc.scene_id: sc.dropped_frame_id for sc in self._scenes if sc.dropped_frame_id is not None}
        if not self._index:
            raise ValueError(f"no windows of length {self.length} in split {split!r} "
                             f"({len(self._scenes)} scenes)")

    def _window_starts(self, sc: _Scene) -> List[int]:
        starts = contiguous_window_starts(sc.frame_ids, self.length)
        n = sc.frame_ids.shape[0]
        if self.terminal_absorbing and n >= self.history and bool(sc.crash[-1] or sc.offroad[-1]):
            # starts whose window runs past the last row; its history frames must still be real and consecutive
            starts += [s for s in range(max(0, n - self.length + 1), n - self.history + 1)
                       if np.all(np.diff(sc.frame_ids[s:]) == 1)]
        return starts

    # ------------------------------------------------------------------ training pack
    def _pack_scene(self, scene_id: str) -> _Scene:
        rec, z = self.pack["scenes"][scene_id], self._pack_steps
        if rec["split"] != self.split:
            raise ValueError(f"scene {scene_id}: pack split {rec['split']!r} != requested {self.split!r}")
        a, b = int(rec["start"]), int(rec["stop"])
        dropped = None
        if self.drop_first_frame and b - a > 1:
            if np.any(np.diff(z["frame_ids"][a:b]) != 1):
                raise ValueError(f"{scene_id}: frame ids are not contiguous; cannot apply the frame-0 rule safely")
            dropped = int(z["frame_ids"][a])
            a += 1
        part = {k: v[a:b].copy() for k, v in z.items()}
        return _Scene(scene_id=scene_id, split=self.split, frame_ids=part["frame_ids"], feats=None, nav=part["nav"],
                      executed=part["executed"], expert=part["expert"], crash=part["crash"], offroad=part["offroad"],
                      progress=part["progress"], scene_dir=self.cache_dir, dropped_frame_id=dropped, pack_rows=(a, b))

    def _attach_pack(self) -> None:
        feats = np.load(self.cache_dir / "feats.npy", mmap_mode="r")
        occ = np.load(self.cache_dir / "occ.npy", mmap_mode="r")
        for sc in self._scenes:
            a, b = sc.pack_rows
            sc.feats, sc.occ = feats[a:b], occ[a:b]

    def __getstate__(self) -> dict:
        """For worker processes: a pack is reopened there (pickling a memory map would copy all of it)."""
        state = dict(self.__dict__)
        if self.pack is not None:
            state["_scenes"] = [dataclasses.replace(sc, feats=None, occ=None) for sc in self._scenes]
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        if self.pack is not None:
            self._attach_pack()

    # ------------------------------------------------------------------ loading
    def _check_dataset_manifest(self, manifest: dict) -> None:
        recorded = manifest.get("dataset_manifest_sha256")
        path = self.dataset_dir / "manifest.json"
        if recorded is None:
            return
        if not path.exists():
            raise ValueError(f"cache was built against a dataset manifest but {path} is missing")
        current = sha256_file(path)
        if current != recorded:
            raise ValueError(f"dataset manifest sha256 changed since the cache was built ({recorded[:12]} -> "
                             f"{current[:12]}); rebuild the cache")

    def _load_scene(self, scene_id: str, meta: dict) -> _Scene:
        scene_dir = self.dataset_dir / "scenes" / scene_id
        meta_path = scene_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"scene metadata missing: {meta_path}")
        scene_split = json.loads(meta_path.read_text(encoding="utf-8")).get("split")
        if scene_split != self.split:
            raise ValueError(f"scene {scene_id}: metadata split {scene_split!r} != requested {self.split!r}")
        with np.load(self.cache_dir / meta["file"], allow_pickle=False) as z:
            feats_raw = np.asarray(z["feats"])
            nav = np.asarray(z["nav"], dtype=np.float32)
            frame_ids = np.asarray(z["frame_ids"], dtype=np.int64)
        if feats_raw.ndim != 4 or feats_raw.shape[1] != 6 or feats_raw.shape[2] != self.cache_grid[0] * self.cache_grid[1]:
            raise ValueError(f"{scene_id}: cached feats shape {feats_raw.shape} does not match cache grid")
        if nav.shape != (feats_raw.shape[0], NAV_DIM):
            raise ValueError(f"{scene_id}: nav shape {nav.shape}")
        dropped = None
        if self.drop_first_frame and frame_ids.shape[0] > 1:
            if np.any(np.diff(frame_ids) != 1):
                raise ValueError(f"{scene_id}: frame ids are not contiguous; cannot apply the frame-0 rule safely")
            dropped = int(frame_ids[0])
            feats_raw, nav, frame_ids = feats_raw[1:], nav[1:], frame_ids[1:]
        feats = torch.as_tensor(feats_raw.astype(np.float32))
        if self.k_grid != self.cache_grid:
            feats = pool_tokens(feats, self.cache_grid, self.k_grid)  # load-time pooling (per camera)
        feats16 = feats.to(torch.float16).numpy()

        executed, expert, crash, offroad, progress = [], [], [], [], []
        for fid in frame_ids.tolist():
            rec = load_step_targets(scene_dir, int(fid))  # ORACLE (training side)
            executed.append(rec.executed_action)
            expert.append(rec.expert_action)
            crash.append(bool(rec.crash_vehicle or rec.crash_object))
            offroad.append(bool(rec.out_of_road))
            progress.append(rec.progress_m)
        return _Scene(
            scene_id=scene_id, split=self.split, frame_ids=frame_ids, feats=feats16, nav=nav,
            executed=np.asarray(executed, dtype=np.float32), expert=np.asarray(expert, dtype=np.float32),
            crash=np.asarray(crash, dtype=bool), offroad=np.asarray(offroad, dtype=bool),
            progress=np.asarray(progress, dtype=np.float32), scene_dir=scene_dir, dropped_frame_id=dropped,
        )

    # ------------------------------------------------------------------ label balance (training split reporting)
    def label_balance(self) -> dict:
        """Counts of positive / negative cost labels at the positions the objective reads (window j >= history).

        A window contributes the horizon labels of its states j = history .. length-1 (scene rows start + j), computed
        from the scene's outcome flags with ``cost_label_horizon_k`` (see the module docstring and
        :func:`window_label_counts`). Counts are over WINDOWS (what the loss sees), so they are not scene-row counts.
        ``pos_weight`` is the value the trainer uses when the config asks for "auto".
        """
        by_scene: Dict[int, List[int]] = {}
        for si, s in self._index:
            by_scene.setdefault(si, []).append(s)
        scenes = [(by_scene.get(si, []), sc.crash, sc.offroad) for si, sc in enumerate(self._scenes)]
        if self.terminal_absorbing:  # the absorbed states: extend the flags by the horizon (an incident stays set)
            scenes = [(st, *(np.concatenate([f, np.repeat(f[-1:], self.length)]) for f in (c, o))) for st, c, o in scenes]
        counts = window_label_counts(scenes, history=self.history, length=self.length, k=self.cost_label_horizon_k)
        out = {"split": self.split, "windows": len(self._index), **counts,
               "history": self.history, "horizon": self.horizon, "drop_first_frame": self.drop_first_frame,
               "dropped_first_frames": dict(self.dropped_first_frames)}
        return out

    def incident_windows(self) -> np.ndarray:
        """(len(self),) bool: windows with a positive collision or off-road label at a position the objective reads."""
        out = np.zeros(len(self._index), dtype=bool)
        for i, (si, s) in enumerate(self._index):
            sc = self._scenes[si]
            n = sc.frame_ids.shape[0]
            if s + self.length + self.cost_label_horizon_k <= n:  # incident flags sit on the last row of an episode
                if not (sc.crash[s:s + self.length + self.cost_label_horizon_k].any()
                        or sc.offroad[s:s + self.length + self.cost_label_horizon_k].any()):
                    continue
            rows = np.arange(s + self.history, s + self.length)
            for flag in (sc.crash, sc.offroad):
                out[i] |= bool((horizon_event_labels(flag, rows, self.cost_label_horizon_k)
                                | ((rows >= n) & bool(flag[-1]))).any())
        return out

    # ------------------------------------------------------------------ API
    def __len__(self) -> int:
        return len(self._index)

    @property
    def scene_ids(self) -> List[str]:
        return [sc.scene_id for sc in self._scenes]

    def windows_per_scene(self) -> Dict[str, int]:
        out = {sc.scene_id: 0 for sc in self._scenes}
        for si, _ in self._index:
            out[self._scenes[si].scene_id] += 1
        return out

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        si, s = self._index[int(i)]
        sc = self._scenes[si]
        scene = dict(
            feats=sc.feats, nav=sc.nav, executed=sc.executed,
            expert=sc.expert, crash=sc.crash, offroad=sc.offroad, progress=sc.progress,
            occupancy_row=((lambda r: sc.occ[r]) if sc.occ is not None else
                           (lambda r: load_occupancy(sc.scene_dir, int(sc.frame_ids[r]))[0])),
            cost_label_horizon_k=self.cost_label_horizon_k,
        )
        if self.terminal_absorbing:
            key = int.from_bytes(hashlib.sha256(sc.scene_id.encode("utf-8")).digest()[:4], "little")
            arrays = build_absorbing_window(start=s, length=self.length, scene_key=key, **scene)
        else:
            arrays = build_window(start=s, length=self.length, **scene)
        out = {k: torch.as_tensor(v) for k, v in arrays.items()}
        out["scene_index"] = torch.tensor(si, dtype=torch.long)
        out["start_row"] = torch.tensor(s, dtype=torch.long)
        return out
