#!/usr/bin/env python
"""P3-G2 camera-geometry reference on the p3_val scored frames (CPU, inference-only candidate).

Reference = the P25 CAMERA_GEOMETRY candidate (``CameraGeometryPipeline`` with its default configuration, no
ablation override). Protocol section 3.2 / 5.2 (docs/P3_TRAINING_PROTOCOL.md) and the P3-G0 open item 4.

Two phases (oracle isolation, as in scripts/benchmark_p25.py):
  1. INFERENCE: for every scene, ``ReplayInferenceLoader`` -> ``CameraGeometryPipeline.process`` on ALL frames, in
     order (the pipeline is causal and stateful, so frames 0..2 are run as history but not scored). Only RGB,
     calibration and ego pose are read. No oracle file is opened in this phase.
  2. SCORING: the oracle targets (occupancy, actors) are loaded through ``training.data.BevSceneSource``, the same
     code path the trainer uses, and every frame with frame_index >= T-1 = 3 is scored with
     ``training.p3_eval.frame_metrics`` / ``aggregate``.

Masks written (identical definitions to the trainer):
  * eval_cells = candidate visibility & ~unknown (protocol 5.2; P25 ``benchmark_p25.py`` line 754)
  * observable = ground-FOV loss mask of ``BevSceneSource`` (calibration only)

Split guard: the split is opened with ``training.p3_data.open_split(manifest, "p3_val", "val")``, which calls
``datasets.p3_splits.assert_split_allowed``. p3_holdout and p26_test are never opened by this script.

Usage (from the repo root, no GPU)::

    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 .venv/bin/python scripts/p3g2_geometric_reference.py \
        --out runs/p3g2/geometric_reference
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from openrealityview.datasets.p3_splits import load_p3_manifest  # noqa: E402
from openrealityview.datasets.replay import ReplayInferenceLoader  # noqa: E402
from openrealityview.geometry import BevGridSpec  # noqa: E402
from openrealityview.perception.pipeline import CameraGeometryPipeline  # noqa: E402
from openrealityview.release.reference import (  # noqa: E402
    REFERENCE_SCHEMA,
    T_HISTORY,
    gt_digest,
    json_safe,
    mask_digest,
)
from openrealityview.training.data import BevSceneSource  # noqa: E402
from openrealityview.training.p3_data import VAL_SPLIT, open_split  # noqa: E402
from openrealityview.training.p3_eval import aggregate, frame_metrics  # noqa: E402

DEFAULT_MANIFEST = REPO / "runs" / "p3g0" / "splits" / "P3_SPLIT_MANIFEST.json"
DEFAULT_OUT = REPO / "runs" / "p3g2" / "geometric_reference"
DEFAULT_CONFIG = REPO / "configs" / "p3_pilot.yaml"
DEFAULT_BEV = REPO / "configs" / "bev.yaml"

#: Files whose content determines the reference numbers (hashed into REFERENCE_METRICS.json).
CODE_GLOBS = [
    "src/openrealityview/perception/*.py",
    "src/openrealityview/geometry/*.py",
    "src/openrealityview/datasets/replay.py",
    "src/openrealityview/datasets/schema.py",
    "src/openrealityview/datasets/oracle_loader.py",
    "src/openrealityview/datasets/p3_splits.py",
    "src/openrealityview/training/data.py",
    "src/openrealityview/training/p3_data.py",
    "src/openrealityview/training/p3_eval.py",
    "src/openrealityview/training/p3_repro.py",
    "src/openrealityview/training/baseline.py",
    "src/openrealityview/training/metrics.py",
    "src/openrealityview/models/lss_bev.py",
    "src/openrealityview/models/p3_heads.py",
    "src/openrealityview/release/reference.py",
    "scripts/p3g2_geometric_reference.py",
    "configs/p3_pilot.yaml",
    "configs/bev.yaml",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def code_hashes() -> dict:
    files = sorted({p for g in CODE_GLOBS for p in REPO.glob(g) if p.is_file() and "__pycache__" not in p.parts})
    rel = {str(p.relative_to(REPO)): _sha256_file(p) for p in files}
    tree = hashlib.sha256("".join(f"{v}  {k}\n" for k, v in sorted(rel.items())).encode()).hexdigest()
    return {"tree_sha256": tree, "files": rel}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--bev-config", default=str(DEFAULT_BEV))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--max-scenes", type=int, default=None,
                    help="development only; a partial run is labelled partial in REFERENCE_METRICS.json")
    a = ap.parse_args(argv)

    if os.environ.get("P25_PIPELINE_CONFIG_JSON"):
        print("refusing: P25_PIPELINE_CONFIG_JSON is set; the reference must be the default candidate", file=sys.stderr)
        return 2

    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    T = int(cfg["data"]["temporal_frames"])
    if T != T_HISTORY:
        raise SystemExit(f"config T={T} != reference T_HISTORY={T_HISTORY}")
    bev_spec = BevGridSpec.from_yaml(a.bev_config)
    if BevGridSpec.from_dict(cfg["grid"]) != bev_spec:
        raise SystemExit("configs/bev.yaml grid differs from the pilot config grid")
    grid_dict = {"x_min": bev_spec.x_min, "x_max": bev_spec.x_max, "y_min": bev_spec.y_min,
                 "y_max": bev_spec.y_max, "resolution": bev_spec.resolution}

    manifest = load_p3_manifest(a.manifest)
    scene_dirs = open_split(manifest, *VAL_SPLIT)          # policy: purpose 'val' on p3_val only
    if a.max_scenes is not None:
        scene_dirs = scene_dirs[: a.max_scenes]
    print(f"p3_val scenes: {[d.name for d in scene_dirs]}", flush=True)

    # ------------------------------------------------------------------ phase 1: inference only (no oracle)
    t_inf0 = time.perf_counter()
    inference: dict = {}
    latencies = []
    for scene in scene_dirs:
        loader = ReplayInferenceLoader(scene)
        pipe = CameraGeometryPipeline.from_frame_rig(loader[0], bev_spec, config=None)
        res = []
        for i in range(len(loader)):
            t0 = time.perf_counter()
            out = pipe.process(loader[i])
            latencies.append((time.perf_counter() - t0) * 1000.0)
            if str(out.mode) != "CAMERA_GEOMETRY" or "ORACLE" in str(out.depth_source).upper():
                raise RuntimeError(f"non-camera-only output in {scene.name}: mode={out.mode}")
            vis = np.asarray(out.bev["visibility"], dtype=bool)
            unk = np.asarray(out.bev["unknown"], dtype=bool)
            res.append({"frame_id": int(out.frame_id),
                        "drivable": np.asarray(out.bev["drivable"], dtype=np.float32),
                        "dynamic": np.asarray(out.bev["dynamic_occupancy"], dtype=np.float32),
                        "eval_cells": vis & ~unk})
        inference[scene.name] = res
        print(f"  inference {scene.name}: {len(res)} frames", flush=True)
    t_inf = time.perf_counter() - t_inf0

    # ------------------------------------------------------------------ phase 2: scoring (oracle used here only)
    t_sc0 = time.perf_counter()
    entries = []   # (sort key, row, eval_cells, observable)
    for scene in scene_dirs:
        src = BevSceneSource(scene, cfg)
        obs = np.asarray(src._observable(), dtype=bool)
        scene_id = src.reader.metadata.scene_id
        split = src.reader.metadata.split
        for idx in src.sample_indices():                    # reader indices T-1 .. n-1 (3..19 for 20 frames)
            fid = src.frame_id(idx)
            res = inference[scene.name][idx]
            if res["frame_id"] != fid:
                raise RuntimeError(f"frame id mismatch in {scene.name}: {res['frame_id']} != {fid}")
            tg = src._targets(fid)                          # oracle: scoring only
            actors = src.p3_targets(idx, actors=True)["actors"]
            pred = {"drivable_prob": res["drivable"], "dynamic_prob": res["dynamic"]}
            target = {"drivable": tg["drivable"], "dynamic": tg["dynamic"], "actors": actors}
            masks = {"observable": obs, "eval_cells": res["eval_cells"]}
            meta = {"scene_id": scene_id, "frame_index": int(fid), "split": split, "bev_spec": grid_dict,
                    "temporal_frames": T}
            row = frame_metrics(pred, target, masks, meta)
            row["mask_digest"] = mask_digest(res["eval_cells"], obs)
            row["gt_digest"] = gt_digest(tg["drivable"], tg["dynamic"], actors)
            row["model"] = "CAMERA_GEOMETRY"
            entries.append(((scene_id, int(fid)), row, res["eval_cells"], obs))
    entries.sort(key=lambda e: e[0])
    rows = [e[1] for e in entries]
    eval_stack = np.stack([e[2] for e in entries]).astype(bool)
    obs_stack = np.stack([e[3] for e in entries]).astype(bool)
    agg = aggregate(rows)
    t_sc = time.perf_counter() - t_sc0

    # ------------------------------------------------------------------ write artifacts
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "per_frame.json"
    masks_path = out_dir / "masks.npz"
    _write_json(rows_path, rows)
    scene_ids = np.array([e[0][0] for e in entries])
    frame_idx = np.array([e[0][1] for e in entries], dtype=np.int64)
    np.savez_compressed(masks_path, eval_cells=eval_stack, observable=obs_stack, scene_id=scene_ids,
                        frame_index=frame_idx)

    grid_shape = list(np.asarray(eval_stack.shape[1:]))
    cdh = code_hashes()
    artifact_sha = {"per_frame.json": _sha256_file(rows_path), "masks.npz": _sha256_file(masks_path)}
    metrics = {
        "schema": REFERENCE_SCHEMA,
        "label": "CAMERA_GEOMETRY_REFERENCE_P3_VAL",
        "reference_name": "P25 CAMERA_GEOMETRY candidate (CameraGeometryPipeline, default configuration)",
        "split": "p3_val",
        "purpose": "val",
        "partial_run": a.max_scenes is not None,
        "scenes": [d.name for d in scene_dirs],
        "n_scenes": len(scene_dirs),
        "n_frames": len(rows),
        "frames_per_scene": {d.name: int(sum(1 for e in entries if e[0][0] == d.name)) for d in scene_dirs},
        "frame_rule": f"frame_index >= T-1 = {T - 1} (T = {T}); all frames are run causally from frame 0",
        "bev_spec": grid_dict,
        "output_grid": {"rows": grid_shape[0], "cols": grid_shape[1],
                        "note": "reference grid = learned-model output grid (LSS-BEV heads are bilinearly "
                                "upsampled x2 from 120x80 to 240x160 inside forward); no resampling is applied"},
        "prob_threshold": 0.5,
        "eval_cells_definition": "visibility & ~unknown of the candidate (protocol 5.2; P25 benchmark line 754)",
        "observable_definition": "ground-FOV mask of training.data.BevSceneSource (calibration only, z in (1, 60] m)",
        "mask_digest_definition": "sha256 of shape + packbits(eval_cells) + packbits(observable)",
        "gt_digest_definition": "sha256 of uint8 drivable, uint8 dynamic and canonical JSON of the actors",
        "depth": {"status": "NOT_COMPUTED", "reason": "the reference predicts image pixels, the learned depth head "
                  "predicts feature cells; no common grid is defined yet (protocol 4.2 / P3-G0 open item 3)"},
        "dynamic_reference": "dynamic_occupancy of the tracker output (footprint cells, 0/1)",
        "primary": agg["primary"],
        "pooled": agg["pooled"],
        "frame_mean": agg["frame_mean"],
        "per_scene": agg["per_scene"],
        "by_distance": agg["by_distance"],
        "by_size": agg["by_size"],
        "by_depth_group": agg["by_depth_group"],
        "not_finite": agg["not_finite"],
        "runtime": {"cpu_only": True, "inference_s": round(t_inf, 3), "scoring_s": round(t_sc, 3),
                    "pipeline_latency_ms_mean": round(float(np.mean(latencies)), 2),
                    "pipeline_latency_ms_max": round(float(np.max(latencies)), 2),
                    "n_pipeline_calls": len(latencies),
                    "python": platform.python_version(),
                    "load_avg_1min_at_start": round(os.getloadavg()[0], 2)},
        "code": cdh,
        "artifact_sha256": artifact_sha,
        "command": "CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 .venv/bin/python scripts/p3g2_geometric_reference.py "
                   f"--out {a.out}" + (f" --max-scenes {a.max_scenes}" if a.max_scenes is not None else ""),
    }
    _write_json(out_dir / "REFERENCE_METRICS.json", metrics)
    _write_readme(out_dir, metrics, rows)
    print(f"wrote {out_dir}: {len(rows)} frames; primary drv_iou_frame_mean = "
          f"{agg['primary']['drv_iou_frame_mean']:.4f}", flush=True)
    return 0


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(json_safe(obj), indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _write_readme(out_dir: Path, m: dict, rows: list) -> None:
    p = m["primary"]["drv_iou_frame_mean"]
    lines = [
        "# P3-G2 camera-geometry reference on p3_val",
        "",
        "Label: CAMERA_GEOMETRY_REFERENCE_P3_VAL. Synthetic data (PROCEDURAL_SYNTHETIC_OPENREALITYVIEW). This is an",
        "inference-only camera pipeline, not a learned model. No learned-model result is implied.",
        "",
        "## Reproduce",
        "",
        "```",
        "CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 .venv/bin/python scripts/p3g2_geometric_reference.py \\",
        "    --out runs/p3g2/geometric_reference",
        "```",
        "",
        "Phase 1 runs the candidate causally on every frame of each p3_val scene (RGB, calibration, ego pose only).",
        "Phase 2 loads the oracle occupancy and actors for SCORING only and scores frames 3..19 with",
        "`training.p3_eval.frame_metrics` / `aggregate` (the same functions as the trainer).",
        "",
        "## Frames and masks",
        "",
        f"* {m['n_scenes']} scenes x 17 scored frames = {m['n_frames']} frames (`frame_index >= 3`, T = 4).",
        "* `eval_cells` (in `masks.npz`): candidate `visibility & ~unknown` (protocol 5.2). It is the only scoring mask",
        "  for the drivable and dynamic metrics; it is not intersected with `observable` (protocol 5.2).",
        "* `observable`: the ground-FOV loss mask (calibration only). Stored for the record and for the mask digest.",
        "* Grid: 240 x 160 at 0.25 m, the same as the learned model output. No resampling.",
        "* Depth: NOT_COMPUTED for the reference (see REFERENCE_METRICS.json).",
        "",
        "## Headline (frame mean, protocol primary endpoint)",
        "",
        f"* drv_iou_frame_mean = {p:.4f}" if p == p else "* drv_iou_frame_mean = NaN",
        f"* drv_iou_pooled = {m['pooled']['drv_iou_pooled']}",
        f"* dyn_iou_frame_mean = {m['frame_mean']['dyn_iou_frame_mean']}",
        f"* det16_recall = {m['pooled']['det16_recall']}, det16_precision = {m['pooled']['det16_precision']}",
        f"* eval_cells per frame: min {int(min(r['eval_cells'] for r in rows))}, max {int(max(r['eval_cells'] for r in rows))}",
        "",
        "## Files",
        "",
        "* `REFERENCE_METRICS.json`: schema, aggregates, artifact sha256, code tree hash, runtime (CPU).",
        "* `per_frame.json`: one row per frame (`frame_metrics` output, NaN as null), `mask_digest`, `gt_digest`.",
        "* `masks.npz`: `eval_cells`, `observable` (N, 240, 160) bool; `scene_id`, `frame_index` aligned with rows.",
        "",
        f"Code tree sha256: `{m['code']['tree_sha256']}`",
        "",
    ]
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
