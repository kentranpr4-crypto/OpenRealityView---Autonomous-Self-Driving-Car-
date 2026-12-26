# P3-G2 camera-geometry reference on p3_val

Label: CAMERA_GEOMETRY_REFERENCE_P3_VAL. Synthetic data (PROCEDURAL_SYNTHETIC_OPENREALITYVIEW). This is an
inference-only camera pipeline, not a learned model. No learned-model result is implied.

## Reproduce

```
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 .venv/bin/python scripts/p3g2_geometric_reference.py \
    --out runs/p3g2/geometric_reference
```

Phase 1 runs the candidate causally on every frame of each p3_val scene (RGB, calibration, ego pose only).
Phase 2 loads the oracle occupancy and actors for SCORING only and scores frames 3..19 with
`training.p3_eval.frame_metrics` / `aggregate` (the same functions as the trainer).

## Frames and masks

* 6 scenes x 17 scored frames = 102 frames (`frame_index >= 3`, T = 4).
* `eval_cells` (in `masks.npz`): candidate `visibility & ~unknown` (protocol 5.2). It is the only scoring mask
  for the drivable and dynamic metrics; it is not intersected with `observable` (protocol 5.2).
* `observable`: the ground-FOV loss mask (calibration only). Stored for the record and for the mask digest.
* Grid: 240 x 160 at 0.25 m, the same as the learned model output. No resampling.
* Depth: NOT_COMPUTED for the reference (see REFERENCE_METRICS.json).

## Headline (frame mean, protocol primary endpoint)

* drv_iou_frame_mean = 0.8511
* drv_iou_pooled = 0.844182254811208
* dyn_iou_frame_mean = 0.014824188914768196
* det16_recall = 0.8235294117647058, det16_precision = 0.07179487179487179
* eval_cells per frame: min 29284, max 34802

## Files

* `REFERENCE_METRICS.json`: schema, aggregates, artifact sha256, code tree hash, runtime (CPU).
* `per_frame.json`: one row per frame (`frame_metrics` output, NaN as null), `mask_digest`, `gt_digest`.
* `masks.npz`: `eval_cells`, `observable` (N, 240, 160) bool; `scene_id`, `frame_index` aligned with rows.

Code tree sha256: `bc8dfea43e1abba6f9174fa3f08400ad216f1637a0a007e47575c1a124cc1b5b`
