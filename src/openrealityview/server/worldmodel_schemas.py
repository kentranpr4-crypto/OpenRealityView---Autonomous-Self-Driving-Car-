"""Shared contract for the P6 world-model trace (written by scripts/p6_make_wm_trace.py, served by worldmodel_routes).

Pure constants and small helpers: no torch, no simulator, no oracle module. Imported by the trace builder and by the
server router, so both sides agree on the labels and the binary layout.

Labels (AGENTS.md rule 3: never present NEURAL_UNTRAINED output as predicted; never present ORACLE_DEBUG data as
camera-only):

* ``view_mode`` is ``NEURAL_PREDICTED`` only when the checkpoint label is one of TRAINED_CHECKPOINT_LABELS. Every other
  label, including CPU_SMOKE_PLUMBING_ONLY and GPU_RUN_APPROVED (what scripts/p6_train.py writes on the GPU box), is
  ``NEURAL_UNTRAINED``. GPU_RUN_APPROVED only says the run was started under approval; ``effective_checkpoint_label``
  promotes it to GPU_TRAINED when the run's ``run_manifest.json`` shows a finished run (status DONE, every target step,
  a pretrained encoder, at least MIN_TRAINED_SCENES train scenes).
* ``render_mode`` is always ``OPEN_LOOP_REPLAY``: the planner sees recorded observations, its actions are not executed.
* ``trajectory_model`` is always ``KINEMATIC_APPROX`` for drawn trajectories.
* ``data_label`` is ``SIMULATOR_METADRIVE`` for P6 scenes. There is no oracle input: the trace is built from the
  inference loader only, which refuses ``targets/``.

Occupancy binary (``GET /api/v1/wm/frames/{i}/occupancy.bin``), little-endian::

    0-3    magic b"ORVO"
    4-5    u16 format version (1)
    6-7    u16 header bytes (32)
    8-9    u16 H (horizon steps)
    10-11  u16 rows (front -> back, row 0 = front edge, +X)
    12-13  u16 cols (left -> right, col 0 = left edge, +Y)
    14     u8  number of occupancy classes (3)
    15     u8  reserved (0)
    16-19  f32 cell size in metres
    20-23  f32 control step dt in seconds
    24-31  reserved (0)
    body   u8 class[H*rows*cols]          (0 free, 1 static, 2 dynamic), C order (H, rows, cols)
           u8 drivable_q[H*rows*cols]     round(255 * P(drivable)), C order (H, rows, cols)
"""

from __future__ import annotations

import struct
from typing import Optional, Tuple

__all__ = [
    "WM_TRACE_FORMAT",
    "API_VERSION_WM",
    "VIEW_MODE_UNTRAINED",
    "VIEW_MODE_PREDICTED",
    "TRAINED_CHECKPOINT_LABELS",
    "GPU_RUN_LABEL",
    "GPU_TRAINED_LABEL",
    "MIN_TRAINED_SCENES",
    "RENDER_MODE",
    "TRAJECTORY_MODEL",
    "DATA_LABEL",
    "ORACLE_INPUT_NOTE",
    "CLASS_NAMES",
    "OCC_MAGIC",
    "OCC_VERSION",
    "OCC_HEADER_BYTES",
    "OCC_HEADER_FMT",
    "TRACE_JSON",
    "frame_stem",
    "effective_checkpoint_label",
    "view_mode_for_label",
    "pack_occupancy_header",
    "unpack_occupancy_header",
]

WM_TRACE_FORMAT = "orv-p6-wm-trace-1"
API_VERSION_WM = "1.0"

VIEW_MODE_UNTRAINED = "NEURAL_UNTRAINED"
VIEW_MODE_PREDICTED = "NEURAL_PREDICTED"
#: checkpoint labels that state the model was trained. Anything else is NEURAL_UNTRAINED.
TRAINED_CHECKPOINT_LABELS = ("CPU_TRAINED", "GPU_TRAINED")
GPU_RUN_LABEL = "GPU_RUN_APPROVED"
GPU_TRAINED_LABEL = "GPU_TRAINED"
#: same guard as CPU_TRAINED in scripts/p6_train.py (DEFAULT_MIN_TRAIN_SCENES)
MIN_TRAINED_SCENES = 100

RENDER_MODE = "OPEN_LOOP_REPLAY"
TRAJECTORY_MODEL = "KINEMATIC_APPROX"
DATA_LABEL = "SIMULATOR_METADRIVE"
ORACLE_INPUT_NOTE = "NONE: built from the inference loader only (targets/ refused, recorded actions not read)"

CLASS_NAMES = ("free", "static", "dynamic")

TRACE_JSON = "trace.json"

OCC_MAGIC = b"ORVO"
OCC_VERSION = 1
OCC_HEADER_BYTES = 32
#: struct layout of the first 24 bytes; bytes 24-31 are reserved zeros (total 32).
OCC_HEADER_FMT = "<4sHHHHHBBff8x"


def frame_stem(index: int) -> str:
    """File stem for per-frame trace files: ``frames/000123``. The index must be a non-negative int."""
    if not isinstance(index, int) or isinstance(index, bool) or index < 0:
        raise ValueError(f"frame index must be a non-negative int, got {index!r}")
    return f"frames/{index:06d}"


def effective_checkpoint_label(checkpoint_label: str, run_manifest: Optional[dict]) -> Tuple[str, str]:
    """(label, reason). GPU_RUN_APPROVED becomes GPU_TRAINED only when ``run_manifest`` (the run_manifest.json of the
    training run that wrote the checkpoint) shows a finished run; every other label is returned unchanged."""
    if checkpoint_label != GPU_RUN_LABEL:
        return checkpoint_label, "label unchanged"
    if not isinstance(run_manifest, dict):
        return checkpoint_label, "no run_manifest.json next to the checkpoint"
    if run_manifest.get("label") != GPU_RUN_LABEL:
        return checkpoint_label, f"run_manifest label {run_manifest.get('label')!r} differs from the checkpoint"
    if run_manifest.get("status") != "DONE":
        return checkpoint_label, f"run status {run_manifest.get('status')!r} is not DONE"
    done, target = run_manifest.get("steps_completed"), run_manifest.get("target_steps")
    if not isinstance(done, int) or not isinstance(target, int) or target <= 0 or done < target:
        return checkpoint_label, f"run stopped at step {done} of {target}"
    enc = run_manifest.get("cache_encoder")
    enc_name = str(enc.get("name", "")) if isinstance(enc, dict) else ""
    if not enc_name or enc_name.lower() == "stub":
        return checkpoint_label, f"cache encoder {enc_name!r} is not a pretrained encoder"
    n_train = len(run_manifest.get("train_scenes") or [])
    if n_train < MIN_TRAINED_SCENES:
        return checkpoint_label, f"{n_train} train scenes < {MIN_TRAINED_SCENES}"
    return GPU_TRAINED_LABEL, (f"finished GPU run: {done}/{target} steps, encoder {enc_name}, {n_train} train scenes")


def view_mode_for_label(checkpoint_label: str) -> Tuple[str, str]:
    """(view_mode, reason). NEURAL_PREDICTED only for an explicitly trained checkpoint label."""
    if checkpoint_label in TRAINED_CHECKPOINT_LABELS:
        return VIEW_MODE_PREDICTED, f"checkpoint label {checkpoint_label!r} states a trained model"
    return VIEW_MODE_UNTRAINED, (
        f"checkpoint label {checkpoint_label!r} does not state a trained model "
        f"(accepted for NEURAL_PREDICTED: {', '.join(TRAINED_CHECKPOINT_LABELS)})"
    )


def pack_occupancy_header(horizon: int, rows: int, cols: int, cell_m: float, dt_s: float) -> bytes:
    for name, v in (("horizon", horizon), ("rows", rows), ("cols", cols)):
        if not (0 < int(v) < 65536):
            raise ValueError(f"{name} out of range for the occupancy header: {v}")
    head = struct.pack(OCC_HEADER_FMT, OCC_MAGIC, OCC_VERSION, OCC_HEADER_BYTES, int(horizon), int(rows), int(cols),
                       len(CLASS_NAMES), 0, float(cell_m), float(dt_s))
    assert len(head) == OCC_HEADER_BYTES
    return head


def unpack_occupancy_header(buf: bytes) -> dict:
    if len(buf) < OCC_HEADER_BYTES:
        raise ValueError("occupancy buffer shorter than its header")
    magic, version, hdr, horizon, rows, cols, n_cls, _res, cell_m, dt_s = struct.unpack_from(OCC_HEADER_FMT, buf, 0)
    if magic != OCC_MAGIC or version != OCC_VERSION or hdr != OCC_HEADER_BYTES:
        raise ValueError("not an ORVO v1 occupancy buffer")
    return {"horizon": horizon, "rows": rows, "cols": cols, "classes": n_cls, "cell_m": cell_m, "dt_s": dt_s}
