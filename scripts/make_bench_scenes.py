#!/usr/bin/env python
"""Generate the fixed-seed P25 benchmark scenes (SYNTHETIC_BENCH) with the existing generator.

Usage (repo root)::

    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/make_bench_scenes.py --split tune \
        --src runs/baseline_p2/code/src --out runs/p25/scenes/tune
    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/make_bench_scenes.py --split eval \
        --src runs/baseline_p2/code/src --out runs/p25/scenes/eval

``--src`` pins the generator source tree. The default is the frozen P2 baseline snapshot, so that the scenes
are a fixed artefact that does not change when perception code changes. The generator itself
(src/openrealityview/datasets/synthetic.py) is only read, never edited.

Each split is written as its own dataset root (``<out>/scenes/<scene_id>`` + ``manifest.json``) and validated
with the same validator as ``scripts/check_dataset.py``. Per-scene parameters are recorded in
``<out>/SCENE_PARAMS.json`` (the scene schema is ``extra=forbid`` and cannot carry them).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SRC = REPO / "runs" / "baseline_p2" / "code" / "src"


def _early_src(argv) -> None:
    """Put the requested source tree first on sys.path BEFORE importing openrealityview."""
    src = DEFAULT_SRC
    for i, a in enumerate(argv):
        if a == "--src" and i + 1 < len(argv):
            src = Path(argv[i + 1]).resolve()
    sys.path.insert(0, str(src))


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    _early_src(argv)
    import yaml  # noqa: E402

    from openrealityview.datasets.export import DatasetWriter, write_scene_from_simulator  # noqa: E402
    from openrealityview.datasets.synthetic import SyntheticConfig, SyntheticSimulator, make_rig  # noqa: E402
    from openrealityview.datasets.validate import validate_target  # noqa: E402
    from openrealityview.geometry import BevGridSpec  # noqa: E402

    import openrealityview  # noqa: E402

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True,
                    help="split name from the config's scenes map (P25: tune, eval; P26-B: p26_tune, ...)")
    ap.add_argument("--config", default=str(REPO / "configs" / "p25_bench.yaml"))
    ap.add_argument("--out", required=True, help="dataset root for this split, e.g. runs/p25/scenes/tune")
    ap.add_argument("--src", default=str(DEFAULT_SRC), help="src root of the generator (default: frozen baseline)")
    ap.add_argument("--only", default="", help="comma-separated scene ids (default: all of the split)")
    ap.add_argument("--no-validate", action="store_true")
    args = ap.parse_args(argv)

    cfg_path = Path(args.config)
    spec = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    gen = spec["scene_generation"]
    base_cfg = SyntheticConfig.from_yaml(REPO / spec["shared_inputs"]["synthetic_defaults"])
    rig = make_rig(REPO / spec["shared_inputs"]["rig"])
    bev = BevGridSpec.from_yaml(REPO / spec["shared_inputs"]["bev"])

    if args.split not in spec["scenes"]:
        print(f"split {args.split!r} not in {cfg_path} (has {sorted(spec['scenes'])})", file=sys.stderr)
        return 2
    scenes = spec["scenes"][args.split]
    # P26-B: per-split variation switch (splits_meta.<split>.variation). Absent = off, so P25 output is unchanged.
    meta = (spec.get("splits_meta") or {}).get(args.split, {})
    variation_on = bool(meta.get("variation", False))
    variation_kwargs = {}
    if variation_on:
        if not hasattr(SyntheticConfig, "vehicle_scale_range"):
            raise SystemExit("variation requested but the generator in --src has no variation fields (legacy generator)")
        for key, val in (spec.get("variation") or {}).items():
            variation_kwargs[key] = tuple(float(x) for x in val) if isinstance(val, list) else float(val)
    wanted = {s for s in args.only.split(",") if s}
    if wanted:
        scenes = [s for s in scenes if s["scene_id"] in wanted]
    if not scenes:
        print("no scenes selected", file=sys.stderr)
        return 2

    out = Path(args.out)
    dataset_prefix = spec.get("dataset_name_prefix", "p25")
    dataset_name = f"{dataset_prefix}_{args.split}" if dataset_prefix else args.split
    writer = DatasetWriter(out, dataset_name, bev, jpeg_quality=base_cfg.jpeg_quality)
    params_rec = {"split": args.split, "generator_src": str(Path(args.src).resolve()),
                  "generator_package": openrealityview.__file__, "variation_enabled": variation_on,
                  "variation_config": variation_kwargs, "scenes": []}
    print(f"[make_bench_scenes] split={args.split} src={Path(args.src).resolve()} out={out} "
          f"n_scenes={len(scenes)} variation={variation_on} package={openrealityview.__file__}", flush=True)
    t_all = time.perf_counter()
    for sc in scenes:
        if sc["seed"] not in spec["seed_split"][args.split]["seeds"]:
            raise SystemExit(f"{sc['scene_id']}: seed {sc['seed']} not in seed_split[{args.split}]")
        town = "synthetic_straight" if sc["road_radius_m"] is None else f"synthetic_arc_r{int(sc['road_radius_m'])}"
        cfg = replace(
            base_cfg,
            seed=int(sc["seed"]),
            n_frames=int(gen["n_frames"]),
            dt_s=float(gen["dt_s"]),
            road_radius_m=(None if sc["road_radius_m"] is None else float(sc["road_radius_m"])),
            ego_v0_mps=float(sc["ego_v0_mps"]),
            weather=str(sc["weather"]),
            lighting=str(gen["lighting"]),
            noise_std=float(gen["noise_std"]),
            town=town,
            **variation_kwargs,
        )
        sim = SyntheticSimulator(cfg, rig=rig, bev=bev)
        vrec = sim.variation_record() if variation_on else None
        stats = write_scene_from_simulator(writer, sim, sc["scene_id"], args.split)
        rec = dict(sc)
        rec.update({"town": town, "n_frames": stats.n_frames, "lighting": cfg.lighting,
                    "gen_seconds": round(stats.seconds, 2), "per_frame_s": round(stats.per_frame_s, 3),
                    "label": spec.get("label", "SYNTHETIC_BENCH"), "variation_record": vrec})
        params_rec["scenes"].append(rec)
        print(f"[make_bench_scenes] {sc['scene_id']} seed={sc['seed']} radius={sc['road_radius_m']} "
              f"v0={sc['ego_v0_mps']} weather={sc['weather']} frames={stats.n_frames} "
              f"time={stats.seconds:.1f}s ({stats.per_frame_s:.2f}s/frame)", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    (out / "SCENE_PARAMS.json").write_text(json.dumps(params_rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest = writer.finalize()
    print(f"[make_bench_scenes] manifest={manifest} total_time={time.perf_counter() - t_all:.1f}s", flush=True)
    if not args.no_validate:
        rep = validate_target(out)
        print(rep.to_text())
        if not rep.ok:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
