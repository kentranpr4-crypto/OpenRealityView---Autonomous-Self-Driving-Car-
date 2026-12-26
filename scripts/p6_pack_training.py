#!/usr/bin/env python3
"""Pack feature caches and their oracle targets into a few large arrays that training reads straight from disk.

Why: P6WindowDataset loads every cached feature into memory (about 37 KB per frame, 8.5 GB with the v4 data) and opens one
occupancy file per frame of a batch. A pack is memory-mapped instead, so a laptop with 15 GB of RAM can train on all of
it. The training items are the same; the BEV targets are stored on the probe grid (losses.downsample_bev_targets, the
reduction the trainer applies anyway).

TRAINING-SIDE ONLY: a pack contains oracle targets. It is not a feature cache for inference.

    .venv/bin/python scripts/p6_pack_training.py --out PACK --source CACHE_DIR DATA_DIR [--source CACHE2 DATA2]
    scripts/p6_train.py --cache PACK --data PACK ...

Writes to PACK.partial and renames it when complete. The held-out split is never packed.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
SPLITS = ("train", "val")


def scene_targets(job):
    """Step targets and probe-grid BEV targets of one scene, in frame order."""
    import torch

    from openrealityview.datasets.p6_oracle_loader import load_occupancy, load_step_targets
    from openrealityview.worldmodel.data import PACK_FACTOR
    from openrealityview.worldmodel.losses import downsample_bev_targets

    torch.set_num_threads(1)
    sid, scene_dir, split, frame_ids = job
    meta = json.loads((Path(scene_dir) / "metadata.json").read_text(encoding="utf-8"))
    if meta.get("split") != split:
        raise ValueError(f"{sid}: metadata split {meta.get('split')!r} != cache split {split!r}")
    recs = [load_step_targets(scene_dir, f) for f in frame_ids]
    occ = torch.from_numpy(np.stack([load_occupancy(scene_dir, f)[0] for f in frame_ids]))
    cls, drv = downsample_bev_targets(occ, factor=PACK_FACTOR)
    return sid, {
        "executed": np.array([r.executed_action for r in recs], dtype=np.float32),
        "expert": np.array([r.expert_action for r in recs], dtype=np.float32),
        "crash": np.array([bool(r.crash_vehicle or r.crash_object) for r in recs]),
        "offroad": np.array([bool(r.out_of_road) for r in recs]),
        "progress": np.array([r.progress_m for r in recs], dtype=np.float32),
    }, np.stack([cls.numpy(), drv.numpy()], axis=1).astype(np.uint8)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--source", nargs=2, action="append", required=True, metavar=("CACHE", "DATA"), type=Path)
    ap.add_argument("--procs", type=int, default=6)
    args = ap.parse_args(argv)
    from openrealityview.worldmodel.cache_format import CACHE_MANIFEST_NAME, read_cache_manifest, sha256_file
    from openrealityview.worldmodel.data import PACK_FACTOR, PACK_FORMAT, PACK_JSON

    if args.out.exists():
        print(f"error: {args.out} exists", file=sys.stderr)
        return 2
    t0 = time.time()
    merged, sources, plan = None, [], []  # plan: (sid, cache file, scene dir, meta, source index)
    for k, (cache, data) in enumerate(args.source):
        m = read_cache_manifest(cache)
        recorded = m.get("dataset_manifest_sha256")
        if recorded is not None and sha256_file(data / "manifest.json") != recorded:
            print(f"error: {data}/manifest.json is not the dataset {cache} was built from", file=sys.stderr)
            return 2
        if merged is None:
            merged = {**m, "scenes": {}, "dataset_manifest_sha256": None, "command": None, "timing": None}
        for key in ("k_grid", "dtype", "enc_dim"):
            if m[key] != merged[key]:
                print(f"error: {cache}: {key} {m[key]} != {merged[key]}", file=sys.stderr)
                return 2
        if m["encoder"].get("weights_sha256") != merged["encoder"].get("weights_sha256"):
            print(f"error: {cache} was encoded with other weights", file=sys.stderr)
            return 2
        sources.append({"cache": str(cache), "data": str(data), "dataset_manifest_sha256": recorded,
                        "cache_manifest_sha256": sha256_file(cache / CACHE_MANIFEST_NAME)})
        for sid, meta in sorted(m["scenes"].items()):
            if meta["split"] not in SPLITS:
                continue
            if sid in merged["scenes"]:
                print(f"error: scene {sid} is in two sources", file=sys.stderr)
                return 2
            merged["scenes"][sid] = meta
            plan.append((sid, cache / meta["file"], data / "scenes" / sid, meta, k))
    n = sum(p[3]["n_frames"] for p in plan)
    tmp = args.out.with_name(args.out.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)  # an interrupted run of this script
    tmp.mkdir(parents=True)
    shape = (6, int(merged["k_grid"][0]) * int(merged["k_grid"][1]), int(merged["enc_dim"]))
    feats = np.lib.format.open_memmap(tmp / "feats.npy", mode="w+", dtype=np.float16, shape=(n, *shape))
    nav, fids, where, jobs, at = np.zeros((n, 11), np.float32), np.zeros(n, np.int64), {}, [], 0
    for sid, file, scene_dir, meta, k in plan:
        with np.load(file, allow_pickle=False) as z:
            f = z["frame_ids"]
            feats[at:at + len(f)] = z["feats"]
            nav[at:at + len(f)], fids[at:at + len(f)] = z["nav"], f
        where[sid] = {"split": meta["split"], "start": at, "stop": at + len(f), "source": k}
        jobs.append((sid, str(scene_dir), meta["split"], f.tolist()))
        at += len(f)
    assert at == n
    feats.flush()
    del feats
    print(f"features of {len(plan)} scenes, {n} frames: {time.time() - t0:.0f} s", flush=True)
    steps, occ = None, None
    with mp.get_context("spawn").Pool(args.procs) as pool:
        for i, (sid, s, o) in enumerate(pool.imap_unordered(scene_targets, jobs, chunksize=4)):
            if steps is None:
                steps = {key: np.zeros((n, *v.shape[1:]), v.dtype) for key, v in s.items()}
                occ = np.lib.format.open_memmap(tmp / "occ.npy", mode="w+", dtype=np.uint8, shape=(n, *o.shape[1:]))
            sl = slice(where[sid]["start"], where[sid]["stop"])
            for key, v in s.items():
                steps[key][sl] = v
            occ[sl] = o
            if (i + 1) % 200 == 0:
                print(f"targets {i + 1}/{len(jobs)} scenes: {time.time() - t0:.0f} s", flush=True)
    occ.flush()
    np.savez(tmp / "steps.npz", nav=nav, frame_ids=fids, **steps)
    merged["pack"] = {"note": "training pack: contains oracle targets; never an inference input"}
    (tmp / CACHE_MANIFEST_NAME).write_text(json.dumps(merged, indent=1), encoding="utf-8")
    (tmp / PACK_JSON).write_text(json.dumps({
        "format": PACK_FORMAT, "contains_oracle_targets": True, "frames": n, "bev_factor": PACK_FACTOR,
        "bev_shape": list(occ.shape[1:]), "sources": sources, "scenes": where}, indent=1), encoding="utf-8")
    tmp.rename(args.out)
    print(f"wrote {args.out}: {len(plan)} scenes, {n} frames in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
