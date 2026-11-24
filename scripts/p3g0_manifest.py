#!/usr/bin/env python
"""P3-G0 split manifest: freeze the generator, write the manifest ONCE (before any P3 scene exists), verify it.

Label: SYNTHETIC_BENCH. Subcommands (repo root; CUDA_VISIBLE_DEVICES= .venv/bin/python ...)::

    scripts/p3g0_manifest.py freeze   # copy the working src/openrealityview tree to runs/p3g0/frozen/p3_gen/src
    scripts/p3g0_manifest.py write    # runs/p3g0/splits/P3_SPLIT_MANIFEST.json + .sha256 (refuses to overwrite)
    scripts/p3g0_manifest.py verify   # sidecar hash, frozen tree hash, inputs, seed/scene disjointness, holdout absent

Design (P3-G0 Lead directive; DESIGN_ASSUMPTIONs are labelled in the manifest and in docs/P3_DATASET_MANIFEST.md):
    * Per split k: numpy default_rng([MANIFEST_SEED, k]); per scene in seed order: road radius, ego v0, weather,
      exactly as the P2.6 manifest (p26_b_manifest.py). The holdout overrides the radius to HOLDOUT_RADIUS_M.
    * p3_train and p3_val are generated now (runs/p3g0/scenes). p3_holdout is NOT generated: its parameters are recorded
      here, and its directory must not exist (verify checks this).
    * Previous groups (P26, P25, fixture) are recorded with their seeds and scene ids so the disjointness check covers
      every seed group in the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import secrets
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))  # for openrealityview.datasets.p3_splits (stdlib-only module)

from openrealityview.datasets import p3_splits as P3  # noqa: E402

MANIFEST_DIR = REPO / "runs" / "p3g0" / "splits"
MANIFEST_PATH = MANIFEST_DIR / "P3_SPLIT_MANIFEST.json"
SIDECAR_PATH = MANIFEST_DIR / "P3_SPLIT_MANIFEST.sha256"
FROZEN_DIR = REPO / "runs" / "p3g0" / "frozen" / "p3_gen"
FROZEN_SRC = FROZEN_DIR / "src"
FREEZE_RECORD = FROZEN_DIR / "FREEZE.json"
SCENES_ROOT = REPO / "runs" / "p3g0" / "scenes"
INPUT_CONFIGS = ["configs/synthetic.yaml", "configs/cameras_6.yaml", "configs/bev.yaml"]
P26_CONFIG = REPO / "configs" / "p26_bench.yaml"
P25_CONFIG = REPO / "configs" / "p25_bench.yaml"
P26_MANIFEST = REPO / "runs" / "p26" / "splits" / "SPLIT_MANIFEST.json"
# Untracked, gitignored local token file (see docs/P3_G0_REPORT.md A6). Never commit it.
DEFAULT_TOKEN_FILE = REPO / ".local" / "p3_holdout_token.txt"

MANIFEST_SEED = 4771
ROAD_RADII = [None, 150.0, 300.0, 600.0]
HOLDOUT_RADIUS_M = 100.0
P_RAIN = 0.2
EGO_V0_RANGE = (8.0, 13.0)
N_FRAMES = 20
DT_S = 0.1
LIGHTING = "day"
NOISE_STD = 2.0
# Same variation ranges as P2.6 (p26_b_manifest.VARIATION), so the P3 data is comparable to P26 data.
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

# name, role, dataset dir (under runs/p3g0/scenes), seeds, allowed purposes, label, generate?, token?
P3_SPLITS = [
    ("p3_train", "training", "train", list(range(4101, 4113)), ["generate", "train", "tune"],
     "P3_TRAIN (new seeds, generator = frozen p3_gen, export_part_geometry on)", True, False),
    ("p3_val", "validation_selection", "val", list(range(4201, 4207)), ["generate", "val", "select"],
     "P3_VAL (new seeds; model/threshold selection for P3 only)", True, False),
    ("p3_holdout", "final_eval_only", "holdout", list(range(4301, 4307)), ["final_eval"],
     "P3_HOLDOUT_UNSEEN_FAMILY (NOT GENERATED; final evaluation only, token required)", False, True),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _harness():
    """benchmark_p25 helpers (tree hash, same algorithm as P2.6). Loaded by path, no side effects."""
    spec = importlib.util.spec_from_file_location("benchmark_p25", REPO / "scripts" / "benchmark_p25.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _copy_src(src: Path, dst: Path) -> None:
    """Copy the openrealityview package (no bytecode, no egg-info)."""
    def _ignore(_dir, names):
        return [n for n in names if n in ("__pycache__",) or n.endswith(".pyc") or n.endswith(".egg-info")]
    shutil.copytree(src / "openrealityview", dst / "openrealityview", ignore=_ignore)


def cmd_freeze(_a) -> int:
    if FROZEN_SRC.exists():
        print(f"REFUSED: frozen copy exists at {FROZEN_SRC.relative_to(REPO)}")
        return 2
    h = _harness()
    FROZEN_SRC.mkdir(parents=True)
    _copy_src(REPO / "src", FROZEN_SRC)
    digest = h.code_tree_sha256(FROZEN_SRC)
    rec = {
        "schema": "p3_freeze/1",
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": "src/openrealityview (working tree)",
        "dst": str(FROZEN_SRC.relative_to(REPO)),
        "tree_sha256": digest,
        "reason": "P3-G0: generator with optional part geometry (export_part_geometry) for P3 train/val data",
        "file_count": sum(1 for _ in (FROZEN_SRC / "openrealityview").rglob("*.py")),
    }
    FREEZE_RECORD.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(f"frozen={rec['dst']} tree_sha256={digest} files={rec['file_count']}")
    return 0


def _draw(split_k: int, seeds, override_radius=None):
    rng = np.random.default_rng([MANIFEST_SEED, split_k])
    scenes = []
    for seed in seeds:
        radius = ROAD_RADII[int(rng.integers(0, len(ROAD_RADII)))]
        v0 = round(float(rng.uniform(*EGO_V0_RANGE)), 1)
        weather = "rain" if float(rng.uniform()) < P_RAIN else "clear"
        entry = {
            "scene_id": f"{'p3_holdout' if override_radius else 'p3'}_{seed}",
            "seed": seed,
            "road_radius_m": radius,
            "ego_v0_mps": v0,
            "weather": weather,
            "drawn_road_radius_m": radius,
        }
        if override_radius is not None:
            entry["road_radius_m"] = override_radius
        scenes.append(entry)
    return scenes


def _previous_groups() -> dict:
    p26 = json.loads(P26_MANIFEST.read_text(encoding="utf-8"))
    p26_splits = p26["splits"]
    p25 = P25_CONFIG.read_text(encoding="utf-8")
    import yaml

    p25_cfg = yaml.safe_load(p25)

    def scenes_of(entries):
        return [{"scene_id": e["scene_id"], "seed": int(e["seed"])} for e in entries]

    out = {
        "p26_tune": {
            "label": "P26_TUNE_DEVELOPMENT (P2.6 tuning and B2 diagnostics; looked at)",
            "pristine": False, "dataset_dir": "runs/p26/scenes/tune", "allowed_purposes": ["audit"],
            "seeds": p26_splits["p26_tune"]["seeds"], "scenes": scenes_of(p26_splits["p26_tune"]["scenes"]),
        },
        "p26_val": {
            "label": "P26_VAL_LOOKED_AT (P2.6 benchmark reported on it; not P3 selection data)",
            "pristine": False, "dataset_dir": "runs/p26/scenes/val", "allowed_purposes": [],
            "seeds": p26_splits["p26_val"]["seeds"], "scenes": scenes_of(p26_splits["p26_val"]["scenes"]),
        },
        "p26_test": {
            "label": "NOT_PRISTINE: P26_TEST_EVALUATED_ONCE (P2.6 single final evaluation, Lead)",
            "pristine": False, "dataset_dir": "runs/p26/scenes/test", "allowed_purposes": [],
            "seeds": p26_splits["p26_test"]["seeds"], "scenes": scenes_of(p26_splits["p26_test"]["scenes"]),
        },
        "p26_abl_legacygen": {
            "label": "P26_ABLATION_DATA_ONLY (legacy generator, variation off; shares tune seeds by design)",
            "pristine": False, "dataset_dir": "runs/p26/scenes/ablation_legacygen", "allowed_purposes": [],
            "shares_seeds_with": ["p26_tune"], "paired_with": ["p26_abl_fixedgen"],
            "seeds": p26_splits["p26_tune"]["seeds"],
            "scenes": [{"scene_id": f"p26_abl_{s}", "seed": s} for s in p26_splits["p26_tune"]["seeds"]],
        },
        "p26_abl_fixedgen": {
            "label": "P26_ABLATION_DATA_ONLY (fixed generator, variation off; shares tune seeds by design)",
            "pristine": False, "dataset_dir": "runs/p26/scenes/ablation_fixedgen", "allowed_purposes": [],
            "shares_seeds_with": ["p26_tune"], "paired_with": ["p26_abl_legacygen"],
            "seeds": p26_splits["p26_tune"]["seeds"],
            "scenes": [{"scene_id": f"p26_abl_{s}", "seed": s} for s in p26_splits["p26_tune"]["seeds"]],
        },
    }
    p25_seed = p25_cfg["seed_split"]
    for name, label, dname, allowed in (
        ("p25_tune", "LEGACY_GENERATOR_TUNE (pre-P26: vehicles float, no wheels)", "tune", []),
        ("p25_eval", "HISTORICAL_LEGACY_GENERATOR (P2.5 evaluation, not pristine)", "eval", []),
    ):
        ents = p25_cfg["scenes"][dname]
        out[name] = {
            "label": label, "pristine": False, "dataset_dir": f"runs/p25/scenes/{dname}", "allowed_purposes": allowed,
            "seeds": [int(s) for s in p25_seed[dname]["seeds"]] if dname in p25_seed else [int(e["seed"]) for e in ents],
            "scenes": scenes_of(ents),
        }
    out["fixture"] = {
        "label": "SYNTHETIC_FIXTURE_LEGACY (legacy generator; not for P3 training or evaluation claims)",
        "pristine": False, "dataset_dir": "examples/fixture", "allowed_purposes": [],
        "seeds": [1234], "scenes": [{"scene_id": "scene_0000", "seed": 1234}],
    }
    return out


def build_manifest(token_file: Path) -> dict:
    h = _harness()
    if not FROZEN_SRC.exists():
        raise SystemExit("frozen generator missing: run `freeze` first")
    frozen_sha = h.code_tree_sha256(FROZEN_SRC)
    rec = json.loads(FREEZE_RECORD.read_text(encoding="utf-8"))
    if rec["tree_sha256"] != frozen_sha:
        raise SystemExit("frozen tree hash differs from FREEZE.json")
    if not token_file.exists():
        token_file.parent.mkdir(parents=True, exist_ok=True)
        token_file.write_text(secrets.token_urlsafe(24) + "\n", encoding="utf-8")
    token = token_file.read_text(encoding="utf-8").strip()

    created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    splits = {}
    for k, (name, role, ddir, seeds, allowed, label, gen, tok) in enumerate(P3_SPLITS):
        override = HOLDOUT_RADIUS_M if name == "p3_holdout" else None
        scenes = _draw(k, seeds, override)
        for sc in scenes:
            sc["scene_id"] = f"{name}_{sc['seed']}"
            sc["group"] = {"p3_train": "train", "p3_val": "val", "p3_holdout": "holdout_family"}[name]
            sc["town"] = "synthetic_straight" if sc["road_radius_m"] is None else f"synthetic_arc_r{int(sc['road_radius_m'])}"
        entry = {
            "label": label, "role": role, "pristine": True, "allowed_purposes": allowed,
            "dataset_dir": f"runs/p3g0/scenes/{ddir}", "generated_at_manifest_time": gen,
            "n_scenes": len(scenes), "seeds": seeds, "scenes": scenes, "variation": True,
        }
        if tok:
            entry["requires_token"] = True
            entry["final_eval_token_sha256"] = P3.token_sha256(token)
            entry["not_generated_reason"] = (
                "Holdout is recorded, not generated, in P3-G0. It is generated later, deterministically, with the "
                "generation command below, under the final-evaluation guard (P3 splits API, token). Its directory must not "
                "exist until then."
            )
            entry["family"] = HOLDOUT_FAMILY
        splits[name] = entry

    prev = _previous_groups()
    man = {
        "schema": P3.MANIFEST_SCHEMA,
        "version": "v1",
        "package": "P3-G0",
        "supersedes_unused_draft": {
            "file": "runs/p3g0/splits/superseded/P3_SPLIT_MANIFEST.draft1_rejected.json",
            "sha256": "7c52907dd0741b1ad2f0dfa6a4aa5192d6c9be48a8127a7fcf5742c7c86ad7e3",
            "created_utc": "2026-11-23T11:01:54Z",
            "frozen_copy": "runs/p3g0/frozen/p3_gen_draft1_superseded (tree a83cdd3d...)",
            "reason": ("Rejected by its own verifier before any generation: the ablation pair p26_abl_legacygen / "
                       "p26_abl_fixedgen shares seeds and scene ids and was not declared (paired_with). Nothing was generated "
                       "from the draft. Re-issued unchanged in every other field, with paired_with declared, and with the "
                       "generator re-frozen after the p3_splits.check_disjoint fix."),
        },
        "label": "SYNTHETIC_BENCH (procedural data; not real-world evidence)",
        "created_utc": created,
        "manifest_seed": MANIFEST_SEED,
        "draw_procedure": (
            "per split k (p3_train k=0, p3_val k=1, p3_holdout k=2): numpy default_rng([manifest_seed, k]); per scene in "
            "seed order: road radius = ROAD_RADII[integers(0,4)], ego v0 = round(uniform(8,13),1), weather = rain if "
            "uniform() < 0.2 else clear. p3_holdout overrides the radius to HOLDOUT_RADIUS_M after the draw. "
            "Lighting day, n_frames 20, dt 0.1 s, noise 2.0 (generator defaults)."
        ),
        "rules": [
            "p3_train: training data (and tune, if declared). It is generated now.",
            "p3_val: validation and model/threshold selection for P3 only. Not used for the P3 holdout claim.",
            "p3_holdout: UNSEEN FAMILY, NOT GENERATED here. Final evaluation only, once per frozen candidate, behind the "
            "final_eval token (p3_splits.assert_split_allowed). Never read by train/val/select/tune code.",
            "p26_test: NOT_PRISTINE (P26_TEST_EVALUATED_ONCE). Not usable through this API for any purpose.",
            "p26_tune: development data. Usable for data-only audits (purpose audit), not for P3 training or selection.",
            "p26_val: P26 benchmark already reported on it. Not used for P3 selection.",
            "Legacy groups (fixture, p25_tune, p25_eval): LEGACY generator (floating vehicles). Not for P3 training or claims.",
            "Seed and scene id disjointness is checked across every group by p3_splits.check_disjoint and by the tests.",
        ],
        "order_of_operations": [
            "1 freeze the generator (scripts/p3g0_manifest.py freeze) and record the tree sha256",
            "2 write this manifest and its sha256 sidecar (scripts/p3g0_manifest.py write)",
            "3 generate p3_train and p3_val from the frozen generator (scripts/p3g0_generate.py), then finalize and lock",
            "4 validate (check_dataset, p26_sim_audit with the P26 rig tolerances) and write DATA_LOCK",
            "5 p3_holdout: NOT generated. Generated only later, under the final-evaluation guard",
        ],
        "frozen_generator": {
            "src": str(FROZEN_SRC.relative_to(REPO)),
            "tree_sha256": frozen_sha,
            "freeze_record": str(FREEZE_RECORD.relative_to(REPO)),
            "note": "Copy of src/openrealityview at freeze time. Includes the P3-G0 optional part geometry (opt-in).",
        },
        "inputs": {p: sha256_file(REPO / p) for p in INPUT_CONFIGS},
        "scene_generation": {
            "n_frames": N_FRAMES, "dt_s": DT_S, "lighting": LIGHTING, "noise_std": NOISE_STD,
            "export_part_geometry": True, "jpeg_quality": "configs/synthetic.yaml render.jpeg_quality",
        },
        "variation_ranges": VARIATION,
        "variation_bounds_source": "src/openrealityview/datasets/synthetic.py SyntheticConfig.VARIATION_BOUNDS",
        "splits": splits,
        "previous_groups": prev,
        "generation_commands": {
            "p3_train": ".venv/bin/python scripts/p3g0_generate.py generate --split p3_train --workers 2",
            "p3_val": ".venv/bin/python scripts/p3g0_generate.py generate --split p3_val --workers 2",
            "finalize_lock": ".venv/bin/python scripts/p3g0_generate.py finalize && .venv/bin/python scripts/p3g0_generate.py lock",
            "holdout_later": ".venv/bin/python scripts/p3g0_generate.py generate --split p3_holdout --final-eval-token-file <file>",
        },
        "holdout_policy": {
            "requires_token": True,
            "token_storage": "The token is NOT in the repository. Only its sha256 (in splits.p3_holdout.final_eval_token_sha256) "
                             "is. The token was written to a file outside the repository at manifest time.",
            "note": "Procedural guard against accidental use. It is not an authentication mechanism.",
        },
    }
    return man


HOLDOUT_FAMILY = {
    "axis": "road curvature (tight left arc)",
    "definition": "road radius fixed to 100 m; all other draws as the train/val distribution (ego v0 8-13 m/s, rain p=0.2, "
                  "variation on, day)",
    "why_different": "train/val radii are {straight, 150, 300, 600} m; P2.6 test used {220, 450} m (already evaluated). "
                     "100 m is outside every radius used before and lies below the smallest train/val radius.",
    "feasibility": "SyntheticConfig accepts any radius > 0 (RoadGeometry, synthetic.py); buildings and poles are placed in "
                   "road coordinates, so they follow the arc. NOT verified by rendering here (holdout must not be looked "
                   "at before the final evaluation). The P2.6 building-deviation bound (<= 0.15 m) was measured at R = 300 m "
                   "only.",
    "limits": "Single axis (curvature only), left arcs only (the generator cannot draw a right curve without a source "
              "change). Day only. Traffic and buildings are the same generator. Rain is cosmetic. Six scenes only, so "
              "family-level CIs will be wide. The curve is an extrapolation below the train/val radius band.",
}


def write_sidecar(manifest_path: Path, sidecar: Path) -> str:
    digest = sha256_file(manifest_path)
    sidecar.write_text(f"{digest}  {manifest_path.name}\n", encoding="utf-8")
    return digest


def cmd_write(a) -> int:
    if MANIFEST_PATH.exists() or SIDECAR_PATH.exists():
        print("REFUSED: manifest already exists. Never edit it; write a v2 file with a reason instead.")
        return 2
    if any((SCENES_ROOT / d).exists() for d in ("train", "val", "holdout")):
        print("REFUSED: a P3 scene directory already exists; the manifest must precede generation.")
        return 2
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    man = build_manifest(Path(a.token_file))
    MANIFEST_PATH.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    digest = write_sidecar(MANIFEST_PATH, SIDECAR_PATH)
    print(f"manifest={MANIFEST_PATH.relative_to(REPO)} created_utc={man['created_utc']} sha256={digest}")
    return 0


def cmd_verify(a) -> int:
    ok = True
    try:
        man = P3.load_p3_manifest(MANIFEST_PATH)
        print(f"sidecar + manifest sha256 OK: {man['_manifest_sha256']}")
    except P3.P3SplitError as exc:
        print(f"FAIL: {exc}")
        return 1
    h = _harness()
    fsha = h.code_tree_sha256(FROZEN_SRC) if FROZEN_SRC.exists() else None
    ok &= fsha == man["frozen_generator"]["tree_sha256"]
    print(f"frozen tree sha256 matches manifest: {fsha == man['frozen_generator']['tree_sha256']}")
    for p, digest in man["inputs"].items():
        same = sha256_file(REPO / p) == digest
        ok &= same
        print(f"input {p} unchanged: {same}")
    groups = P3.check_disjoint(man)
    print(f"seed/scene disjointness: OK ({len(groups)} groups)")
    try:
        cfg26 = h.load_config(P26_CONFIG)
        cfg25 = h.load_config(P25_CONFIG)
        cfg3 = {
            "seed_split": {n: {"seeds": e["seeds"]} for n, e in man["splits"].items()},
            "scenes": {n: e["scenes"] for n, e in man["splits"].items()},
        }
        h.check_global_disjoint({"p3": cfg3, "p26": cfg26, "p25": cfg25})
        print("benchmark_p25.check_global_disjoint over P3, P26 and P25 configs: OK")
    except ValueError as exc:
        ok = False
        print(f"global disjointness FAIL: {exc}")
    hold = REPO / man["splits"]["p3_holdout"]["dataset_dir"]
    absent = not hold.exists()
    ok &= absent
    print(f"holdout directory absent (not generated): {absent}")
    print("VERDICT", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze").set_defaults(func=cmd_freeze)
    w = sub.add_parser("write")
    w.add_argument("--token-file", default=str(DEFAULT_TOKEN_FILE),
                   help="file OUTSIDE the repository that holds the holdout token (created if absent)")
    w.set_defaults(func=cmd_write)
    sub.add_parser("verify").set_defaults(func=cmd_verify)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
