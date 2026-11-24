#!/usr/bin/env python
"""P26-B split manifest: write once (before any generation or tuning), verify forever after.

Subcommands (repo root, CUDA_VISIBLE_DEVICES= .venv/bin/python ...)::

    scripts/p26_b_manifest.py write         # runs/p26/splits/SPLIT_MANIFEST.json + .sha256 (refuses to overwrite)
    scripts/p26_b_manifest.py write-config  # configs/p26_bench.yaml generated from the manifest (refuses to overwrite)
    scripts/p26_b_manifest.py verify        # sidecar hash, config == manifest, global seed/scene disjointness

Design (ENGINEERING_DECISIONS of the Lead, package P26-B):
    * Seeds are explicit. Per-scene parameters (road radius, ego v0, weather) are drawn from a numpy
      Generator seeded with ``MANIFEST_SEED`` and one independent stream per split (``[MANIFEST_SEED, k]``),
      so adding or changing one split cannot move the draws of another.
    * The same distribution is used for tune, val and test. Two test scenes (3309, 3310) get an out-of-family
      road radius (220 m, 450 m) and are labelled ``test_ood_radius``; they are reported separately as well as pooled.
    * The fidelity ablation reuses the tune seeds and parameters with variation OFF, once per generator.
      It is data only (no tuning); the seed overlap with p26_tune is declared, not accidental.

The manifest is never edited after writing. A change means a new file (v2) with a reason; v1 stays.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
MANIFEST_DIR = REPO / "runs" / "p26" / "splits"
MANIFEST_PATH = MANIFEST_DIR / "SPLIT_MANIFEST.json"
SIDECAR_PATH = MANIFEST_DIR / "SPLIT_MANIFEST.sha256"
CONFIG_PATH = REPO / "configs" / "p26_bench.yaml"
P25_CONFIG_PATH = REPO / "configs" / "p25_bench.yaml"
BASELINE_SRC = REPO / "runs" / "baseline_p2" / "code" / "src"
FROZEN_SRC = REPO / "runs" / "p26" / "frozen" / "p25_candidate" / "src"

MANIFEST_SEED = 2611
ROAD_RADII = [None, 150.0, 300.0, 600.0]
P_RAIN = 0.2
EGO_V0_RANGE = (8.0, 13.0)
OOD_RADII = {3309: 220.0, 3310: 450.0}          # test scenes labelled test_ood_radius

VARIATION = {
    "vehicle_scale_range": [0.85, 1.20],
    "vehicle_s_jitter_m": 8.0,
    "vehicle_lateral_jitter_m": 0.5,
    "sun_azimuth_jitter_deg": 25.0,
    "ambient_scale_range": [0.7, 1.3],
    "diffuse_scale_range": [0.7, 1.3],
    "rig_rotation_jitter_deg": 2.0,
    "rig_translation_jitter_m": 0.05,
    "vehicle_clearance_range_m": [0.12, 0.30],
}

# (split name, role, dataset dir under runs/p26/scenes, seeds)
SPLITS = [
    ("p26_tune", "tuning", "tune", [3101, 3102, 3103, 3104]),
    ("p26_val", "validation", "val", [3201, 3202, 3203, 3204, 3205, 3206]),
    ("p26_test", "test_untouched", "test", [3301, 3302, 3303, 3304, 3305, 3306, 3307, 3308, 3309, 3310]),
]
ABLATION = [("p26_abl_legacygen", "ablation_legacygen", "legacy"), ("p26_abl_fixedgen", "ablation_fixedgen", "fixed")]

RULES = [
    "p26_tune: may be used for development; its numbers may be looked at.",
    "p26_val: model / threshold SELECTION only. No threshold may be changed after looking at p26_test.",
    "p26_test: UNTOUCHED. No perception inference and no benchmark run on it before the final step. Data validation "
    "(check_dataset, p26_sim_audit) is allowed. It is evaluated once, by the Lead, for frozen candidate(s), with "
    "scripts/benchmark_p25.py run --split p26_test --final-test --freeze-record <json>; every such invocation is "
    "appended to runs/p26/TEST_RUN_LEDGER.jsonl.",
    "p26_abl_*: data-only fidelity ablation (variation off, legacy vs fixed generator). Same seeds as p26_tune by design; "
    "it is not used for tuning.",
    "historical (runs/p25/scenes/eval, seeds 201-206): HISTORICAL_LEGACY_GENERATOR. Not pristine, not a test set.",
    "Seed and scene id disjointness is enforced across every split, the historical splits and the fixture "
    "(benchmark_p25.check_global_disjoint).",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _harness():
    """The benchmark module (tree hash helper, disjointness check). Loaded by path, no side effects."""
    spec = importlib.util.spec_from_file_location("benchmark_p25", REPO / "scripts" / "benchmark_p25.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def draw_scene_params():
    """Deterministic per-scene parameters. Returns {split: [scene dict]} and the ablation scene list."""
    out = {}
    for k, (split, _role, _dir, seeds) in enumerate(SPLITS):
        rng = np.random.default_rng([MANIFEST_SEED, k])
        scenes = []
        for seed in seeds:
            radius = ROAD_RADII[int(rng.integers(0, len(ROAD_RADII)))]
            v0 = round(float(rng.uniform(*EGO_V0_RANGE)), 1)
            weather = "rain" if float(rng.uniform()) < P_RAIN else "clear"
            group = {"p26_tune": "tune", "p26_val": "val"}.get(split, "test_in_family")
            entry = {"scene_id": f"{split}_{seed}", "seed": seed, "road_radius_m": radius,
                     "ego_v0_mps": v0, "weather": weather, "group": group, "drawn_road_radius_m": radius}
            if split == "p26_test" and seed in OOD_RADII:
                entry["road_radius_m"] = OOD_RADII[seed]
                entry["group"] = "test_ood_radius"
            scenes.append(entry)
        out[split] = scenes
    abl = []
    for sc in out["p26_tune"]:
        a = {k: v for k, v in sc.items() if k != "drawn_road_radius_m"}
        a["scene_id"] = f"p26_abl_{sc['seed']}"
        a["group"] = "ablation_pair"
        abl.append(a)
    return out, abl


def _scene_yaml(sc: dict) -> str:
    r = "null" if sc["road_radius_m"] is None else repr(float(sc["road_radius_m"]))
    return (f"    - {{scene_id: {sc['scene_id']}, seed: {sc['seed']}, road_radius_m: {r}, "
            f"ego_v0_mps: {sc['ego_v0_mps']}, weather: {sc['weather']}, group: {sc['group']}}}")


def build_manifest() -> dict:
    h = _harness()
    splits, abl = draw_scene_params()
    created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    man = {
        "schema": "p26_split_manifest/1",
        "version": "v1",
        "package": "P26-B",
        "label": "SYNTHETIC_BENCH (P26 generator-fixed scenes; variation on unless stated)",
        "created_utc": created,
        "manifest_seed": MANIFEST_SEED,
        "draw_procedure": ("per split k: numpy default_rng([manifest_seed, k]); per scene in seed order: "
                           "road radius = ROAD_RADII[integers(0,4)], ego v0 = round(uniform(8,13),1), "
                           "weather = rain if uniform() < 0.2 else clear; lighting day. "
                           "test seeds 3309/3310 override the radius (220/450 m) after the draw."),
        "rules": RULES,
        "order_of_operations": [
            "1 this manifest (v1) is written and its sha256 is pinned in SPLIT_MANIFEST.sha256",
            "2 configs/p26_bench.yaml is generated from this manifest (write-config)",
            "3 scenes are generated (make_bench_scenes) and validated (check_dataset, p26_sim_audit)",
            "4 p26_tune and p26_val benchmarks (no p26_test run in this package)",
            "5 p26_test: data validation only; final evaluation is the Lead's, once",
        ],
        "splits": {},
        "ablation": {"pairs": [], "scenes": abl, "variation": False},
        "historical_and_fixture": {
            "p25_eval": {"label": "HISTORICAL_LEGACY_GENERATOR", "seeds": [201, 202, 203, 204, 205, 206],
                         "dir": "runs/p25/scenes/eval", "note": "not pristine (used in P2.5 development reporting)"},
            "p25_tune": {"label": "LEGACY_TUNE", "seeds": [101, 102, 103], "dir": "runs/p25/scenes/tune"},
            "fixture": {"label": "SYNTHETIC_FIXTURE_LEGACY", "seeds": [1234], "dir": "examples/fixture"},
        },
        "variation_ranges": VARIATION,
        "variation_bounds_source": "src/openrealityview/datasets/synthetic.py SyntheticConfig.VARIATION_BOUNDS",
        "generator": {
            "fixed": {"src": str(FROZEN_SRC.relative_to(REPO)), "tree_sha256": h.code_tree_sha256(FROZEN_SRC),
                      "note": "frozen copy of the working tree src (datasets/synthetic.py with P26-A2 fixes)"},
            "legacy": {"src": str(BASELINE_SRC.relative_to(REPO)), "tree_sha256": h.code_tree_sha256(BASELINE_SRC),
                       "note": "frozen P2 baseline generator (wheels missing, floating boxes)"},
        },
        "variants": {
            "baseline": {"src": str(BASELINE_SRC.relative_to(REPO)), "tree_sha256": h.code_tree_sha256(BASELINE_SRC)},
            "p25cand": {"src": str(FROZEN_SRC.relative_to(REPO)), "tree_sha256": h.code_tree_sha256(FROZEN_SRC),
                        "note": "frozen copy of working-tree src at manifest time (see freeze_hashes log)"},
        },
        "n_frames": 20, "dt_s": 0.1, "noise_std": 2.0, "lighting": "day",
    }
    for split, role, ddir, seeds in SPLITS:
        man["splits"][split] = {
            "role": role, "dataset_dir": f"runs/p26/scenes/{ddir}", "n_scenes": len(splits[split]),
            "seeds": seeds, "scenes": splits[split],
            "variation": True,
        }
    man["ablation"]["pairs"] = [{"split": s, "dataset_dir": f"runs/p26/scenes/{d}", "generator": g}
                                for s, d, g in ABLATION]
    return man


def write_sidecar(manifest_path: Path, sidecar: Path) -> str:
    digest = sha256_file(manifest_path)
    sidecar.write_text(f"{digest}  {manifest_path.name}\n", encoding="utf-8")
    return digest


def cmd_write(_a) -> int:
    if MANIFEST_PATH.exists() or SIDECAR_PATH.exists():
        print("REFUSED: manifest already exists. Never edit it; write a v2 file with a reason instead.")
        return 2
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    man = build_manifest()
    MANIFEST_PATH.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    digest = write_sidecar(MANIFEST_PATH, SIDECAR_PATH)
    print(f"manifest={MANIFEST_PATH.relative_to(REPO)} created_utc={man['created_utc']} sha256={digest}")
    return 0


def _config_text(man: dict) -> str:
    p25_text = P25_CONFIG_PATH.read_text(encoding="utf-8")
    marker = "# ---------------------------------------------------------------- metric definitions"
    if marker not in p25_text:
        raise SystemExit("metric section marker not found in configs/p25_bench.yaml")
    shared = p25_text[p25_text.index(marker):]          # copied verbatim: metric, bootstrap, latency definitions
    lines = [
        "# P26-B benchmark configuration (scripts/benchmark_p25.py, scripts/make_bench_scenes.py).",
        "#",
        "# LABEL: SYNTHETIC_BENCH (P26 scenes: generator fixed for wheels and road contact; per-scene variation on unless",
        "# stated). Procedural data, not real-world evidence. Compare variants with each other (paired).",
        "#",
        "# GENERATED FROM runs/p26/splits/SPLIT_MANIFEST.json by scripts/p26_b_manifest.py write-config. Do not edit by",
        "# hand: change the manifest (v2) and regenerate. The manifest sha256 is in runs/p26/splits/SPLIT_MANIFEST.sha256.",
        "#",
        "# The METRIC, BOOTSTRAP and LATENCY sections below are copied verbatim from configs/p25_bench.yaml so the numbers",
        "# are comparable to P25. The harness checks that they are identical (tests/test_benchmark_p26.py).",
        "",
        "schema: p26_bench/0.1",
        "label: SYNTHETIC_BENCH",
        f"manifest: {{path: runs/p26/splits/SPLIT_MANIFEST.json, version: {man['version']}, "
        f"created_utc: {man['created_utc']}}}",
        "",
        "shared_inputs:            # read-only inputs, identical for every variant",
        "  rig: configs/cameras_6.yaml",
        "  bev: configs/bev.yaml",
        "  synthetic_defaults: configs/synthetic.yaml",
        "",
        "scene_generation:",
        f"  n_frames: {man['n_frames']}            # 20 consecutive frames per scene",
        f"  dt_s: {man['dt_s']}",
        f"  lighting: {man['lighting']}           # day only (night not generated; see P25 report)",
        f"  noise_std: {man['noise_std']}         # generator default",
        "",
        "dataset_name_prefix: \"\"      # dataset names are the split names (p26_tune, ...)",
        "",
        "variation:               # SyntheticConfig variation fields (P26-A); applied to splits with variation: true",
    ]
    for k, v in man["variation_ranges"].items():
        lines.append(f"  {k}: {json.dumps(v)}")
    lines += ["", "split_dirs:               # scene dataset roots: runs/p26/scenes/<dir>/scenes/<scene_id>"]
    for split, role, ddir, _ in SPLITS:
        lines.append(f"  {split}: {ddir}")
    for split, ddir, gen in ABLATION:
        lines.append(f"  {split}: {ddir}")
    lines += ["", "splits_meta:"]
    for split, role, ddir, _ in SPLITS:
        lines.append(f"  {split}: {{role: {role}, variation: true}}")
    for split, ddir, gen in ABLATION:
        lines.append(f"  {split}: {{role: data_ablation, variation: false, generator: {gen}}}")
    lines += ["", "seed_split:             # disjointness is checked by benchmark_p25.check_seed_split / check_global_disjoint",
              "  p26_tune: {seeds: [3101, 3102, 3103, 3104]}",
              "  p26_val: {seeds: [3201, 3202, 3203, 3204, 3205, 3206]}",
              "  p26_test: {seeds: [3301, 3302, 3303, 3304, 3305, 3306, 3307, 3308, 3309, 3310]}",
              "  p26_abl_legacygen: {seeds: [3101, 3102, 3103, 3104], paired_with: p26_abl_fixedgen, "
              "shares_seeds_with: [p26_tune]}",
              "  p26_abl_fixedgen: {seeds: [3101, 3102, 3103, 3104], paired_with: p26_abl_legacygen, "
              "shares_seeds_with: [p26_tune]}",
              "",
              "# Splits that the harness refuses to run without --final-test and a matching --freeze-record",
              "final_test_splits: [p26_test]",
              "",
              "scenes:"]
    for split, role, ddir, _ in SPLITS:
        lines.append(f"  {split}:")
        lines += [_scene_yaml(sc) for sc in man["splits"][split]["scenes"]]
    for split, ddir, gen in ABLATION:
        lines.append(f"  {split}:")
        lines += [_scene_yaml(sc) for sc in man["ablation"]["scenes"]]
    lines += ["", shared]
    if not shared.endswith("\n"):
        lines.append("")
    return "\n".join(lines)


def cmd_write_config(_a) -> int:
    if CONFIG_PATH.exists():
        print("REFUSED: configs/p26_bench.yaml exists")
        return 2
    if not MANIFEST_PATH.exists():
        print("REFUSED: manifest missing")
        return 2
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    CONFIG_PATH.write_text(_config_text(man), encoding="utf-8")
    print(f"config={CONFIG_PATH.relative_to(REPO)} sha256={sha256_file(CONFIG_PATH)}")
    return 0


def cmd_verify(_a) -> int:
    ok = True
    if not MANIFEST_PATH.exists() or not SIDECAR_PATH.exists():
        print("FAIL: manifest or sidecar missing")
        return 1
    pinned = SIDECAR_PATH.read_text(encoding="utf-8").split()[0]
    actual = sha256_file(MANIFEST_PATH)
    print(f"manifest sha256 pinned={pinned} actual={actual} match={pinned == actual}")
    ok &= pinned == actual
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    h = _harness()
    cfg = h.load_config(CONFIG_PATH)
    p25 = h.load_config(P25_CONFIG_PATH)
    print(f"config sha256={cfg['_sha256']}")
    print(f"p25 config sha256={p25['_sha256']}")
    # config scenes must equal the manifest scenes (ids, seeds, radius, v0, weather)
    def key(sc):
        return (sc["scene_id"], int(sc["seed"]), sc["road_radius_m"], float(sc["ego_v0_mps"]), sc["weather"])
    for split in [s for s, *_ in SPLITS]:
        a = sorted(key(s) for s in man["splits"][split]["scenes"])
        b = sorted(key(s) for s in cfg["scenes"][split])
        same = a == b
        ok &= same
        print(f"config == manifest {split}: {same} ({len(b)} scenes)")
    for split, _d, _g in ABLATION:
        a = sorted(key(s) for s in man["ablation"]["scenes"])
        b = sorted(key(s) for s in cfg["scenes"][split])
        ok &= a == b
        print(f"config == manifest {split}: {a == b}")
    try:
        groups = h.check_global_disjoint({"p26": cfg, "p25": p25})
        print(f"disjointness: OK ({len(groups)} seed groups)")
    except ValueError as exc:
        ok = False
        print(f"disjointness: FAIL {exc}")
    print("VERDICT", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("write").set_defaults(func=cmd_write)
    sub.add_parser("write-config").set_defaults(func=cmd_write_config)
    sub.add_parser("verify").set_defaults(func=cmd_verify)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
