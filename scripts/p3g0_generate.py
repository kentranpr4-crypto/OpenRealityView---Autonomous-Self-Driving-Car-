#!/usr/bin/env python
"""P3-G0 scene generation wrapper: generate / finalize / lock. SYNTHETIC_BENCH.

Subcommands (repo root; CUDA_VISIBLE_DEVICES= .venv/bin/python ...)::

    scripts/p3g0_generate.py generate --split p3_train [--only ids] [--out-root runs/p3g0/scenes]
    scripts/p3g0_generate.py generate --split p3_val   [--only ids]
    scripts/p3g0_generate.py finalize --split p3_train      # SCENE_PARAMS.json + manifest.json (after all shards)
    scripts/p3g0_generate.py finalize --split p3_val
    scripts/p3g0_generate.py lock                           # runs/p3g0/scenes/DATA_LOCK.sha256 + splits/P3_DATA_LOCK_RECORD.json

Rules enforced here:
    * The manifest is verified first (sidecar sha256, frozen tree sha256, input config hashes). No verification, no run.
    * The generator imported is the FROZEN copy (runs/p3g0/frozen/p3_gen/src), checked against the manifest.
    * Every scene is generated only if ``p3_splits.assert_split_allowed(..., purpose="generate")`` passes. The holdout
      (p3_holdout) is refused: it allows only ``final_eval`` with the token. It is not generated in P3-G0.
    * Scenes are written in parallel shards (each process writes its own scene directories); the dataset manifest and
      SCENE_PARAMS.json are written only by ``finalize``, after all shards finished.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FROZEN_SRC = REPO / "runs" / "p3g0" / "frozen" / "p3_gen" / "src"
MANIFEST_PATH = REPO / "runs" / "p3g0" / "splits" / "P3_SPLIT_MANIFEST.json"
SCENES_ROOT = REPO / "runs" / "p3g0" / "scenes"
LOCK_PATH = SCENES_ROOT / "DATA_LOCK.sha256"
LOCK_RECORD = REPO / "runs" / "p3g0" / "splits" / "P3_DATA_LOCK_RECORD.json"
GEN_SPLITS = {"p3_train": "train", "p3_val": "val"}


def _early_frozen_src() -> None:
    """Put the frozen generator first on sys.path BEFORE importing openrealityview."""
    sys.path.insert(0, str(FROZEN_SRC))


def _harness():
    spec = importlib.util.spec_from_file_location("benchmark_p25", REPO / "scripts" / "benchmark_p25.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verified_manifest(p3):
    man = p3.load_p3_manifest(MANIFEST_PATH)
    h = _harness()
    tree = h.code_tree_sha256(FROZEN_SRC)
    if tree != man["frozen_generator"]["tree_sha256"]:
        raise SystemExit(f"frozen generator tree {tree} != manifest {man['frozen_generator']['tree_sha256']}")
    for rel, digest in man["inputs"].items():
        if _sha(REPO / rel) != digest:
            raise SystemExit(f"input {rel} changed since the manifest was written")
    return man


def cmd_generate(a) -> int:
    _early_frozen_src()
    import yaml  # noqa: E402

    import openrealityview  # noqa: E402
    from openrealityview.datasets import p3_splits as P3  # noqa: E402
    from openrealityview.datasets.export import DatasetWriter, write_scene_from_simulator  # noqa: E402
    from openrealityview.datasets.synthetic import SyntheticConfig, SyntheticSimulator, make_rig  # noqa: E402
    from openrealityview.geometry import BevGridSpec  # noqa: E402

    pkg = Path(openrealityview.__file__).resolve()
    if FROZEN_SRC.resolve() not in pkg.parents:
        raise SystemExit(f"openrealityview imported from {pkg}, expected under {FROZEN_SRC}")

    man = _verified_manifest(P3)
    if a.split == "p3_holdout":
        raise SystemExit("REFUSED: p3_holdout is not generated in P3-G0 (final-evaluation guard, see the manifest)")
    P3.assert_split_allowed(man, a.split, purpose="generate")  # raises for any split without 'generate'
    if a.split not in GEN_SPLITS:
        raise SystemExit(f"unknown generation split {a.split}")
    entry = man["splits"][a.split]
    wanted = {s for s in a.only.split(",") if s}
    scenes = [sc for sc in entry["scenes"] if not wanted or sc["scene_id"] in wanted]
    if wanted and len(scenes) != len(wanted):
        raise SystemExit(f"unknown scene ids in --only: {sorted(wanted - {s['scene_id'] for s in scenes})}")
    if not scenes:
        raise SystemExit("no scenes selected")

    base = SyntheticConfig.from_yaml(REPO / "configs" / "synthetic.yaml")
    rig = make_rig(REPO / "configs" / "cameras_6.yaml")
    bev = BevGridSpec.from_yaml(REPO / "configs" / "bev.yaml")
    variation = {k: (tuple(float(x) for x in v) if isinstance(v, list) else float(v))
                 for k, v in man["variation_ranges"].items()}
    sg = man["scene_generation"]
    out_root = Path(a.out_root) / GEN_SPLITS[a.split]
    out_root.mkdir(parents=True, exist_ok=True)
    params_dir = out_root / "_scene_params"
    params_dir.mkdir(exist_ok=True)
    writer = DatasetWriter(out_root, a.split, bev, jpeg_quality=base.jpeg_quality)
    print(f"[p3g0_generate] split={a.split} shard={a.only or 'all'} n={len(scenes)} src={pkg} out={out_root}", flush=True)
    t_all = time.perf_counter()
    for sc in scenes:
        cfg = replace(
            base,
            seed=int(sc["seed"]),
            n_frames=int(sg["n_frames"]),
            dt_s=float(sg["dt_s"]),
            road_radius_m=(None if sc["road_radius_m"] is None else float(sc["road_radius_m"])),
            ego_v0_mps=float(sc["ego_v0_mps"]),
            weather=str(sc["weather"]),
            lighting=str(sg["lighting"]),
            noise_std=float(sg["noise_std"]),
            town=str(sc["town"]),
            export_part_geometry=bool(sg["export_part_geometry"]),
            **variation,
        )
        sim = SyntheticSimulator(cfg, rig=rig, bev=bev)
        vrec = sim.variation_record()
        stats = write_scene_from_simulator(writer, sim, sc["scene_id"], a.split)
        rec = dict(sc)
        rec.update({"n_frames": stats.n_frames, "gen_seconds": round(stats.seconds, 2),
                    "per_frame_s": round(stats.per_frame_s, 3), "lighting": cfg.lighting,
                    "export_part_geometry": cfg.export_part_geometry, "variation_record": vrec,
                    "label": "SYNTHETIC_BENCH"})
        (params_dir / f"{sc['scene_id']}.json").write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[p3g0_generate] {sc['scene_id']} seed={sc['seed']} radius={sc['road_radius_m']} v0={sc['ego_v0_mps']} "
              f"weather={sc['weather']} frames={stats.n_frames} time={stats.seconds:.1f}s "
              f"({stats.per_frame_s:.2f}s/frame)", flush=True)
    print(f"[p3g0_generate] shard done in {time.perf_counter() - t_all:.1f}s", flush=True)
    return 0


def cmd_finalize(a) -> int:
    _early_frozen_src()
    from openrealityview.datasets import p3_splits as P3  # noqa: E402
    from openrealityview.datasets.export import DatasetWriter  # noqa: E402
    from openrealityview.datasets.validate import validate_target  # noqa: E402
    from openrealityview.geometry import BevGridSpec  # noqa: E402

    man = _verified_manifest(P3)
    entry = man["splits"][a.split]
    out_root = SCENES_ROOT / GEN_SPLITS[a.split]
    params_dir = out_root / "_scene_params"
    recs = []
    for sc in entry["scenes"]:
        p = params_dir / f"{sc['scene_id']}.json"
        if not p.is_file():
            raise SystemExit(f"missing scene record {p}: a shard did not finish")
        recs.append(json.loads(p.read_text(encoding="utf-8")))
    have = sorted(p.name for p in (out_root / "scenes").iterdir() if p.is_dir())
    want = sorted(sc["scene_id"] for sc in entry["scenes"])
    if have != want:
        raise SystemExit(f"scene directories {have} != manifest {want}")
    params = {"split": a.split, "label": "SYNTHETIC_BENCH", "manifest_sha256": man["_manifest_sha256"],
              "generator_tree_sha256": man["frozen_generator"]["tree_sha256"],
              "generator_src": man["frozen_generator"]["src"], "scenes": recs}
    (out_root / "SCENE_PARAMS.json").write_text(json.dumps(params, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for p in params_dir.iterdir():
        p.unlink()
    params_dir.rmdir()
    bev = BevGridSpec.from_yaml(REPO / "configs" / "bev.yaml")
    writer = DatasetWriter(out_root, a.split, bev)
    manifest = writer.finalize()
    print(f"[p3g0_generate] finalized {manifest}", flush=True)
    rep = validate_target(out_root)
    print(rep.to_text(), flush=True)
    return 0 if rep.ok else 1


def cmd_lock(_a) -> int:
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    rows = []
    totals = {}
    for split in GEN_SPLITS:
        root = SCENES_ROOT / GEN_SPLITS[split]
        files = sorted(p for p in root.rglob("*") if p.is_file())
        total = 0
        for p in files:
            rel = p.relative_to(SCENES_ROOT).as_posix()
            rows.append(f"{_sha(p)}  {rel}")
            total += p.stat().st_size
        totals[split] = {"files": len(files), "bytes": total}
    LOCK_PATH.write_text("\n".join(rows) + "\n", encoding="utf-8")
    lock_sha = _sha(LOCK_PATH)
    rec = {
        "schema": "p3_data_lock/1",
        "label": "SYNTHETIC_BENCH",
        "lock_file": LOCK_PATH.relative_to(REPO).as_posix(),
        "lock_sha256": lock_sha,
        "lock_lines": len(rows),
        "per_split": totals,
        "manifest_file": MANIFEST_PATH.relative_to(REPO).as_posix(),
        "manifest_sha256": man["_manifest_sha256"] if "_manifest_sha256" in man else _sha(MANIFEST_PATH),
        "generator_tree_sha256": man["frozen_generator"]["tree_sha256"],
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "covers": "every file under runs/p3g0/scenes/train and runs/p3g0/scenes/val (manifest.json and SCENE_PARAMS.json included)",
    }
    LOCK_RECORD.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"lock={LOCK_PATH.relative_to(REPO)} lines={len(rows)} sha256={lock_sha}")
    print(json.dumps(totals, sort_keys=True))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--split", required=True)
    g.add_argument("--only", default="", help="comma-separated scene ids (one shard)")
    g.add_argument("--out-root", default=str(SCENES_ROOT))
    g.set_defaults(func=cmd_generate)
    f = sub.add_parser("finalize")
    f.add_argument("--split", required=True)
    f.set_defaults(func=cmd_finalize)
    sub.add_parser("lock").set_defaults(func=cmd_lock)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
