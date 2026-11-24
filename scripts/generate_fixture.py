#!/usr/bin/env python3
"""Generate the SYNTHETIC_FIXTURE dataset (20 frames, six cameras, teacher views) without CARLA or a GPU.

Usage (from the repo root):
    .venv/bin/python scripts/generate_fixture.py
    .venv/bin/python scripts/generate_fixture.py --out examples/fixture --frames 20 --seed 1234

The output is a SYNTHETIC ILLUSTRATION (is_synthetic_fixture=true). It is not real perception evidence.
Generation is deterministic: the same arguments produce byte-identical files and the same manifest.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
try:
    import openrealityview  # noqa: F401
except ImportError:  # running from a checkout without `pip install -e .`
    sys.path.insert(0, str(REPO / "src"))

from openrealityview.datasets.export import DatasetWriter, write_scene_from_simulator  # noqa: E402
from openrealityview.datasets.synthetic import (  # noqa: E402
    SyntheticConfig,
    SyntheticSimulator,
    default_paths,
    make_rig,
)
from openrealityview.datasets.validate import validate_target  # noqa: E402
from openrealityview.geometry import BevGridSpec  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    paths = default_paths()
    p.add_argument("--out", default=str(REPO / "examples" / "fixture"), help="dataset directory to write")
    p.add_argument("--dataset-name", default="fixture")
    p.add_argument("--scene-id", default="scene_0000")
    p.add_argument("--split", default="val")
    p.add_argument("--config", default=str(paths["synthetic"]))
    p.add_argument("--rig", default=str(paths["rig"]))
    p.add_argument("--bev", default=str(paths["bev"]))
    p.add_argument("--frames", type=int, default=None, help="override number of frames")
    p.add_argument("--seed", type=int, default=None, help="override seed")
    p.add_argument("--lighting", choices=["day", "night"], default=None)
    p.add_argument("--weather", choices=["clear", "rain"], default=None)
    p.add_argument("--no-validate", action="store_true", help="skip the post-write validation")
    args = p.parse_args(argv)

    t_all = time.perf_counter()
    cfg = SyntheticConfig.from_yaml(args.config)
    overrides = {}
    if args.frames is not None:
        overrides["n_frames"] = args.frames
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.lighting is not None:
        overrides["lighting"] = args.lighting
    if args.weather is not None:
        overrides["weather"] = args.weather
    if overrides:
        cfg = replace(cfg, **overrides)

    rig = make_rig(args.rig)
    bev = BevGridSpec.from_yaml(args.bev)
    sim = SyntheticSimulator(cfg, rig=rig, bev=bev)
    out = Path(args.out)
    print(f"[generate] label=SYNTHETIC_FIXTURE dataset={args.dataset_name} scene={args.scene_id} split={args.split} "
          f"frames={cfg.n_frames} seed={cfg.seed} lighting={cfg.lighting} weather={cfg.weather} "
          f"rig={rig.name} cams={len(rig)} size={rig['front'].width}x{rig['front'].height}")
    writer = DatasetWriter(out, args.dataset_name, bev, jpeg_quality=cfg.jpeg_quality)

    def progress(fid, n):
        print(f"  frame {fid + 1:2d}/{n}", flush=True)

    stats = write_scene_from_simulator(writer, sim, args.scene_id, args.split, progress=progress)
    manifest = writer.finalize()
    total = time.perf_counter() - t_all
    print(f"[generate] wrote {stats.n_frames} frames in {stats.seconds:.1f} s "
          f"({stats.per_frame_s:.2f} s/frame); total incl. manifest {total:.1f} s")
    print(f"[generate] manifest: {manifest}")

    if not args.no_validate:
        rep = validate_target(out)
        print(rep.to_text())
        if not rep.ok:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
