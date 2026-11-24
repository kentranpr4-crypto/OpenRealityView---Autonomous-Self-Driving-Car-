#!/usr/bin/env python
"""P25 fixed-seed benchmark for the CAMERA_GEOMETRY pipeline: paired, variant-by-subprocess, oracle only for scoring.

Subcommands::

    # run variants (each in its own subprocess with PYTHONPATH=<variant src>), then analyse
    .venv/bin/python scripts/benchmark_p25.py run --split eval --out runs/p25/cmp_eval \
        --variant baseline=runs/baseline_p2/code/src --variant candidate=src

    # re-analyse an existing raw file (no pipeline run)
    .venv/bin/python scripts/benchmark_p25.py analyze --raw runs/p25/cmp_eval/eval.json

    # check the seed split and that every scene of a split exists with the configured seed
    .venv/bin/python scripts/benchmark_p25.py check-split

    # P25-AC3: labelled ablation (override applied ONLY to the named variant; recorded in the raw JSON)
    .venv/bin/python scripts/benchmark_p25.py run --split eval --out runs/p25/ablation_eval_static_outside \
        --variant baseline=runs/baseline_p2/code/src --variant candidate=src \
        --variant candidate_static_outside=src \
        --variant-config 'candidate_static_outside={"static_outside_vel_range": true}'

    # P25-AC3: re-analysis reproducibility, and the compact source file
    .venv/bin/python scripts/benchmark_p25.py compare-summaries --old OLD_summary.json --new NEW_summary.json
    .venv/bin/python scripts/benchmark_p25.py export-source --summary eval=... --raw eval=... --out runs/p25/P25_METRICS_SOURCE.json

Inference / evaluation separation (per scene worker)
    1. INFERENCE: ``ReplayInferenceLoader`` -> ``CameraGeometryPipeline.process`` for all frames. The oracle
       loader is not touched in this step.
    2. EVALUATION (scoring only): ``OracleTargetLoader`` is loaded AFTER all ``process`` calls. Its data is
       compared with the stored outputs and never fed back into the pipeline.
    Each worker verifies that the imported ``openrealityview`` package lives under the requested variant
    src root and records the package path, so a wrong PYTHONPATH fails loudly.

Metric definitions (all reported per split; per-frame sums are stored in the raw JSON)
    depth        : AbsRel = mean |d - z|/z and RMSE (m) over pixels with finite prediction and oracle depth
                   0 < z <= 50 m; by class group (ground / obstacle / vehicle), by GT-depth bin, by camera.
                   coverage = predicted / oracle-valid pixels (pixels without prediction are not in AbsRel).
    dynamic      : precision = dynamic tracks within 4 m of an oracle MOVING vehicle / all dynamic tracks (the
                   same definition as scripts/evaluate.py). recall(R) = moving vehicles in the BEV region with
                   range <= R that have a dynamic track within 4 m (evaluate.py: R = 16; R = 25 is reported
                   because 16 m is the pipeline's own velocity-validity range and is not method-independent).
    tracking     : one-to-one Hungarian matching per frame on ego-frame centre distance, gate 4 m, inside the
                   BEV region and range R. MOTA = 1 - (FN + FP + IDSW) / GT (CLEAR MOT). IDSW: the GT id's matched
                   hypothesis changes (last-match memory). Frag: a GT that was matched at t-1 and is present
                   but unmatched at t. IDF1: global 1-to-1 identity assignment (Hungarian on co-occurrence
                   counts within the gate) per scene, summed over scenes.
    BEV          : per layer (drivable, static, dynamic) pixel precision/recall/IoU on OBSERVED cells
                   (visibility & ~unknown), as in evaluate.py. IoU is also given as mean of per-frame IoU.
    coverage     : BEV cells split into A observed-now & known, B observed-now & no persistent state,
                   C remembered (not visible now, known), D unknown. Virtual-view hit fraction at fixed chase
                   poses (observed points only; the baseline exposes no inferred/generated mask).
    temporal     : static-occupancy flip rate between consecutive frames after ego-motion warping (cells
                   observed in both frames); the same for oracle static occupancy as a floor; mean |dv| of
                   world-frame velocity of dynamic tracks matched by track id between consecutive frames.
    latency      : process() wall time per frame (first frame of each scene excluded). ADVISORY only.

Statistics
    Two-stage cluster bootstrap: resample scenes with replacement, then frames within each drawn scene
    (2000 resamples, fixed seed). The SAME resample indices are applied to every variant (paired). Per metric:
    point estimate, 95% percentile CI, and for every non-reference variant the paired difference
    (variant - reference) with CI and a verdict: IMPROVED / WORSE / NO_SIGNIFICANT_CHANGE according to the
    metric's direction (CI excludes zero or not). Latency verdicts are ADVISORY.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO / "configs" / "p25_bench.yaml"
DEFAULT_SCENES = REPO / "runs" / "p25" / "scenes"
FIXTURE_SCENE = REPO / "examples" / "fixture" / "scenes" / "scene_0000"
BEV_CONFIG = REPO / "configs" / "bev.yaml"
RAW_SCHEMA = "p25_raw/0.1"
SUMMARY_SCHEMA = "p25_summary/0.1"
BIG = 1e6
CLASS_NAME_VEHICLE = "vehicle"
# P26-B additions (test-split guard, manifest). Used only when a config lists final_test_splits.
P26_MANIFEST = REPO / "runs" / "p26" / "splits" / "SPLIT_MANIFEST.json"
P26_SIDECAR = REPO / "runs" / "p26" / "splits" / "SPLIT_MANIFEST.sha256"
P26_LEDGER = REPO / "runs" / "p26" / "TEST_RUN_LEDGER.jsonl"
FINAL_TEST_TOKEN_ENV = "P26_FINAL_TEST_TOKEN"
FREEZE_SCHEMA = "p26_freeze/0.1"


# =============================================================================================== config
def load_config(path) -> dict:
    import yaml

    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["_path"] = str(path)
    cfg["_sha256"] = sha256_file(path)
    return cfg


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_tree_sha256(src: Path) -> str:
    """Hash of every .py file of the openrealityview package under ``src`` (order-independent of the FS)."""
    root = Path(src) / "openrealityview"
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        h.update(str(p.relative_to(src)).encode("utf-8"))
        h.update(sha256_file(p).encode("ascii"))
    return h.hexdigest()


def _as_list(x) -> list:
    if x is None:
        return []
    return [x] if isinstance(x, str) else list(x)


def _declared_pairs(split: dict) -> tuple:
    """(shares, pairs) declared in ``seed_split``: shares = seed overlap allowed, pairs = same scene ids allowed.

    Both are symmetric frozensets of split names. P26-B uses them for the data-only fidelity ablation, which reuses
    the tune seeds (``shares_seeds_with``) and the same scene ids in its two generator copies (``paired_with``).
    """
    shares, pairs = set(), set()
    for name, v in split.items():
        for other in _as_list((v or {}).get("shares_seeds_with")):
            shares.add(frozenset((name, other)))
        for other in _as_list((v or {}).get("paired_with")):
            pairs.add(frozenset((name, other)))
    return shares, pairs


def check_seed_split(cfg: dict) -> dict:
    """Seeds and scene ids must be disjoint across all splits of a config (declared exceptions aside).

    Returns the split -> seeds map. For the P25 config the splits are fixture / tune / eval, exactly as before.
    """
    split = cfg["seed_split"]
    seeds = {k: [int(s) for s in (v.get("seeds") or [])] for k, v in split.items()}
    if "fixture" in split and "seeds" not in split["fixture"]:
        raise ValueError("seed_split.fixture must list seeds")
    shares, pairs = _declared_pairs(split)
    names = list(seeds)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = set(seeds[a]) & set(seeds[b])
            if both and frozenset((a, b)) not in shares and frozenset((a, b)) not in pairs:
                raise ValueError(f"seed split overlap between {a} and {b}: {sorted(both)}")
    for pair in shares:
        a, b = sorted(pair)
        if not set(seeds[a]) <= set(seeds[b]) and not set(seeds[b]) <= set(seeds[a]):
            raise ValueError(f"declared seed share {a}/{b} is not a subset relation")
    partners: dict = {}
    for pair in pairs:
        a, b = sorted(pair)
        partners.setdefault(a, set()).add(b)
        partners.setdefault(b, set()).add(a)
    seen: dict = {}
    for sp in cfg["scenes"]:
        if sp not in seeds:
            raise ValueError(f"split {sp} has scenes but no seed_split entry")
        for sc in cfg["scenes"][sp]:
            sid = sc["scene_id"]
            if sid in seen and (seen[sid] == sp or seen[sid] not in partners.get(sp, set())):
                raise ValueError(f"scene id {sid} listed twice")
            seen.setdefault(sid, sp)
            if int(sc["seed"]) not in seeds[sp]:
                raise ValueError(f"{sid}: seed {sc['seed']} not in seed_split[{sp}]")
    for pair in pairs:
        a, b = sorted(pair)
        if a in cfg["scenes"] and b in cfg["scenes"]:
            if sorted(s["scene_id"] for s in cfg["scenes"][a]) != sorted(s["scene_id"] for s in cfg["scenes"][b]):
                raise ValueError(f"paired splits {a}/{b} do not list the same scene ids")
    for sc in (split.get("fixture") or {}).get("scene_ids", []):
        if sc in seen:
            raise ValueError(f"fixture scene {sc} also listed in a generated split")
    return seeds


def split_dataset_dir(cfg: dict, split: str) -> str:
    """Directory name of a split's dataset root under the scenes root (default: the split name)."""
    return str(cfg.get("split_dirs", {}).get(split, split))


def check_global_disjoint(named_cfgs: dict) -> dict:
    """Seeds and scene ids must be disjoint across every split of every config given (P26-B).

    Within one config the declared exceptions of :func:`check_seed_split` apply (shares: seeds may overlap; pairs:
    scene ids may repeat). Across configs there are no exceptions. Returns {"config:split": {"seeds", "ids"}}.
    """
    groups: dict = {}
    decl: dict = {}
    for cname, cfg in named_cfgs.items():
        seeds = check_seed_split(cfg)
        decl[cname] = _declared_pairs(cfg["seed_split"])
        for sp, sl in seeds.items():
            if sp == "fixture":
                ids = list((cfg["seed_split"].get("fixture") or {}).get("scene_ids", []))
            else:
                ids = [sc["scene_id"] for sc in cfg.get("scenes", {}).get(sp, [])]
            groups[f"{cname}:{sp}"] = {"cfg": cname, "split": sp, "seeds": set(sl), "ids": set(ids)}
    labels = list(groups)
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            ga, gb = groups[a], groups[b]
            same = ga["cfg"] == gb["cfg"]
            shares, pairs = decl.get(ga["cfg"], (set(), set())) if same else (set(), set())
            key = frozenset((ga["split"], gb["split"]))
            if not (same and (key in shares or key in pairs)) and (ga["seeds"] & gb["seeds"]):
                raise ValueError(f"seed overlap between {a} and {b}: {sorted(ga['seeds'] & gb['seeds'])}")
            if not (same and key in pairs) and (ga["ids"] & gb["ids"]):
                raise ValueError(f"scene id overlap between {a} and {b}: {sorted(ga['ids'] & gb['ids'])}")
    return groups


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def final_test_authorise(split: str, cfg: dict, variants, freeze_path, argv, ledger_path: Path,
                         manifest_path: Path = P26_MANIFEST, sidecar_path: Path = P26_SIDECAR) -> str:
    """Gate for a split listed in ``final_test_splits`` (P26-B). Returns the authorisation token or raises SystemExit.

    Every invocation that passes ``--final-test`` appends one line to ``ledger_path`` before anything runs, with
    status STARTED or REFUSED (the refusal reasons are recorded). Requirements:
      * ``freeze_path`` exists and is a JSON object with schema ``p26_freeze/0.1``, the same split name, the config
        sha256 of ``cfg``, and the manifest sha256 pinned in ``sidecar_path`` (which must match the manifest file);
      * its ``candidates`` map has exactly the variant names passed, and each ``tree_sha256`` equals the hash of the
        ``src`` tree passed for that name (``code_tree_sha256``).
    """
    reasons: list = []
    freeze: dict = {}
    fp = Path(freeze_path) if freeze_path else None
    if fp is None or not fp.is_file():
        reasons.append("freeze record missing")
    else:
        try:
            freeze = json.loads(fp.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            reasons.append(f"freeze record is not JSON ({exc})")
    if freeze:
        if freeze.get("schema") != FREEZE_SCHEMA:
            reasons.append(f"freeze schema {freeze.get('schema')!r} != {FREEZE_SCHEMA}")
        if freeze.get("split") != split:
            reasons.append(f"freeze split {freeze.get('split')!r} != {split!r}")
        if freeze.get("config_sha256") != cfg["_sha256"]:
            reasons.append("freeze config_sha256 does not match the config")
        if not Path(manifest_path).is_file() or not Path(sidecar_path).is_file():
            reasons.append("manifest or its sha256 sidecar missing")
        else:
            pinned = Path(sidecar_path).read_text(encoding="utf-8").split()[0]
            actual = sha256_file(manifest_path)
            if pinned != actual:
                reasons.append(f"manifest sha256 differs from the pinned sidecar ({actual} != {pinned})")
            if freeze.get("manifest_sha256") != actual:
                reasons.append("freeze manifest_sha256 does not match the manifest")
        cands = freeze.get("candidates", {})
        names = [n for n, _ in variants]
        if sorted(cands) != sorted(names):
            reasons.append(f"freeze candidates {sorted(cands)} != variants {sorted(names)}")
        for name, src in variants:
            want = (cands.get(name) or {}).get("tree_sha256")
            got = code_tree_sha256(src)
            if want != got:
                reasons.append(f"variant {name}: tree_sha256 {got} != freeze {want}")
    entry = {
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "split": split, "argv": list(argv),
        "config_sha256": cfg["_sha256"], "freeze_record": str(freeze_path),
        "freeze_record_sha256": (sha256_file(fp) if fp is not None and fp.is_file() else None),
        "variants": {n: {"src": str(s), "tree_sha256": code_tree_sha256(s)} for n, s in variants},
        "status": "REFUSED" if reasons else "STARTED", "reasons": reasons,
    }
    line = json.dumps(entry, sort_keys=True)
    ledger_path = Path(ledger_path)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_path, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    if reasons:
        raise SystemExit("REFUSED (final test, logged to ledger): " + "; ".join(reasons))
    return sha256_text(line)


def scene_list(cfg: dict, split: str, scenes_root: Path):
    """[(scene_id, scene_dir, seed)] for a split. Fixture scene is 'fixture'; generated scenes under scenes_root."""
    if split == "fixture":
        return [("scene_0000", FIXTURE_SCENE, 1234)]
    out = []
    for sc in cfg["scenes"][split]:
        d = Path(scenes_root) / split_dataset_dir(cfg, split) / "scenes" / sc["scene_id"]
        if not (d / "metadata.json").is_file():
            raise FileNotFoundError(f"{d}: scene missing (run scripts/make_bench_scenes.py --split {split})")
        meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
        if int(meta["seed"]) != int(sc["seed"]) or meta["split"] != split:
            raise ValueError(f"{d}: metadata seed/split {meta['seed']}/{meta['split']} != config {sc['seed']}/{split}")
        out.append((sc["scene_id"], d, int(sc["seed"])))
    return out


# =============================================================================================== pure metric helpers
def hungarian(cost) -> list:
    """Minimum-cost assignment for a rectangular cost matrix (Kuhn-Munkres, potentials form). Returns (i, j) pairs."""
    C = np.asarray(cost, dtype=float)
    if C.ndim != 2 or C.size == 0:
        return []
    n, m = C.shape
    transposed = False
    if n > m:
        C = C.T
        n, m = m, n
        transposed = True
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=int)
    way = np.zeros(m + 1, dtype=int)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = C[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    pairs = [(int(p[j]) - 1, j - 1) for j in range(1, m + 1) if p[j] != 0]
    if transposed:
        pairs = [(c, r) for (r, c) in pairs]
    return sorted(pairs)


def match_frame(gt_xy, hyp_xy, gate: float):
    """One-to-one gated matching on 2-D centre distance. Returns (pairs [(i, j)], distance matrix D)."""
    g = np.asarray(gt_xy, dtype=float).reshape(-1, 2)
    h = np.asarray(hyp_xy, dtype=float).reshape(-1, 2)
    if len(g) == 0 or len(h) == 0:
        return [], np.zeros((len(g), len(h)))
    D = np.hypot(g[:, None, 0] - h[None, :, 0], g[:, None, 1] - h[None, :, 1])
    C = np.where(D <= gate, D, BIG)
    pairs = [(i, j) for (i, j) in hungarian(C) if D[i, j] <= gate]
    return pairs, D


def idf1_from_cooc(cooc: Counter, n_gt: float, n_hyp: float):
    """Global identity assignment. ``cooc``: Counter {(gt_id, hyp_id): frames within gate}.

    Returns (IDTP, IDFP, IDFN). n_gt / n_hyp are total detections (sums over frames).
    """
    if not cooc:
        return 0.0, float(n_hyp), float(n_gt)
    gids = sorted({g for g, _ in cooc})
    hids = sorted({h for _, h in cooc})
    gi = {g: i for i, g in enumerate(gids)}
    hi = {h: j for j, h in enumerate(hids)}
    M = np.zeros((len(gids), len(hids)))
    for (g, h), c in cooc.items():
        M[gi[g], hi[h]] += c
    idtp = float(sum(M[i, j] for i, j in hungarian(-M)))
    return idtp, float(n_hyp) - idtp, float(n_gt) - idtp


class TrackScorer:
    """Per-range CLEAR-MOT state, one instance per evaluation range. Call :meth:`update` once per frame, in order.

    * matching: one-to-one Hungarian on ego-frame centre distance, gate ``gate`` metres;
    * IDSW: a GT id matched to a hypothesis id different from its last matched hypothesis (memory survives gaps);
    * Frag: a GT id matched at t-1 that is still present at t but unmatched at t (tracked -> untracked);
    * cooc: all (GT id, hyp id) pairs within the gate in this frame (input to IDF1).
    """

    def __init__(self, gate: float):
        self.gate = float(gate)
        self.last_hyp: dict = {}
        self.prev_matched: set = set()

    def update(self, gids, gxy, hids, hxy) -> dict:
        gids = [int(g) for g in gids]
        hids = [int(h) for h in hids]
        pairs, D = match_frame(gxy, hxy, self.gate)
        matched = {gids[i] for i, _ in pairs}
        idsw = 0
        for i, j in pairs:
            g, h = gids[i], hids[j]
            if g in self.last_hyp and self.last_hyp[g] != h:
                idsw += 1
            self.last_hyp[g] = h
        frag = sum(1 for g in gids if g in self.prev_matched and g not in matched)
        self.prev_matched = matched
        cooc = []
        if D.size:
            for i in range(len(gids)):
                for j in range(len(hids)):
                    if D[i, j] <= self.gate:
                        cooc.append((gids[i], hids[j]))
        return {"ngt": len(gids), "nhyp": len(hids), "tp": len(pairs), "fn": len(gids) - len(pairs),
                "fp": len(hids) - len(pairs), "idsw": idsw, "frag": frag, "cooc": cooc,
                "matches": [(gids[i], hids[j]) for i, j in pairs]}


def bev_counts(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray):
    p = np.asarray(pred, dtype=bool) & valid
    g = np.asarray(gt, dtype=bool) & valid
    tp = int(np.count_nonzero(p & g))
    fp = int(np.count_nonzero(p & ~g))
    fn = int(np.count_nonzero(~p & g))
    return tp, fp, fn


def ratio(num: float, den: float) -> float:
    return float(num) / float(den) if den not in (0, 0.0) and np.isfinite(den) else float("nan")


def depth_sums(pred_by_cam: dict, ref_by_cam: dict, sem_by_cam: dict, depth_cfg: dict) -> tuple:
    """Additive depth sums per (group, camera, bin) plus per-group pixel AbsRel arrays for the frame median.

    Keys: ``depth|<group>|<cam|ALL>|<bin|ALL>|<n_gt|n_pred|ar|se>``. AbsRel and squared error use predicted
    pixels only; ``n_gt`` counts all oracle-valid pixels so coverage = n_pred / n_gt.
    """
    groups = depth_cfg["classes"]
    edges = [float(x) for x in depth_cfg["bins_m"]]
    lim = float(depth_cfg["range_limit_m"])
    nb = len(edges) - 1
    sums: dict = {}
    per_group_ar = {g: [] for g in groups}

    def add(g, cam, b, n_gt, n_pred, ar, se):
        for key, val in (("n_gt", n_gt), ("n_pred", n_pred), ("ar", ar), ("se", se)):
            k = f"depth|{g}|{cam}|{b}|{key}"
            sums[k] = sums.get(k, 0.0) + float(val)

    for cam, pred in pred_by_cam.items():
        ref = np.asarray(ref_by_cam[cam], dtype=np.float64)
        pr = np.asarray(pred, dtype=np.float64)
        sem = np.asarray(sem_by_cam[cam])
        ok = np.isfinite(ref) & (ref > 0) & (ref <= lim)
        predicted = np.isfinite(pr)
        for g, classes in groups.items():
            mg = ok & np.isin(sem, list(classes))
            for b in range(nb):
                lo, hi = edges[b], edges[b + 1]
                mb = mg & (ref >= lo) & ((ref < hi) if b < nb - 1 else (ref <= hi))
                n_gt = int(mb.sum())
                mp = mb & predicted
                n_pred = int(mp.sum())
                if n_pred:
                    err = pr[mp] - ref[mp]
                    ar = float(np.sum(np.abs(err) / ref[mp]))
                    se = float(np.sum(err * err))
                else:
                    ar = se = 0.0
                add(g, cam, b, n_gt, n_pred, ar, se)
                add(g, "ALL", b, n_gt, n_pred, ar, se)
                add(g, cam, "ALL", n_gt, n_pred, ar, se)
                add(g, "ALL", "ALL", n_gt, n_pred, ar, se)
            mp_all = mg & predicted
            if mp_all.any():
                per_group_ar[g].append(np.abs(pr[mp_all] - ref[mp_all]) / ref[mp_all])
    medians = {}
    for g in groups:
        medians[g] = float(np.median(np.concatenate(per_group_ar[g]))) if per_group_ar[g] else float("nan")
    return sums, medians


MASK_KEYS_CAND = ("observed", "occluded", "generated", "unknown")
VIEW_MASK_KEYS = (("m_obs", "observed_mask"), ("m_occ", "occluded_mask"),
                  ("m_gen", "generated_mask"), ("m_unk", "unknown_mask"))


def signed_hist_sums(pred_by_cam: dict, ref_by_cam: dict, sem_by_cam: dict, depth_cfg: dict, sb_cfg: dict) -> dict:
    """Additive histogram of the signed vehicle relative error (d - z) / z (P25-AC3). Pure function.

    Pixel selection is the same as :func:`depth_sums` (finite prediction and oracle depth, 0 < z <= range_limit_m,
    vehicle class). Keys ``sb|veh|<bin|ALL>|h<k>`` hold pixel counts of relative-error bin k. Every key is written
    for every frame (zeros included) so that the additive bootstrap never meets a missing key.
    """
    veh = [int(x) for x in depth_cfg["classes"]["vehicle"]]
    edges = [float(x) for x in depth_cfg["bins_m"]]
    lim = float(depth_cfg["range_limit_m"])
    lo_r, hi_r = (float(x) for x in sb_cfg["range_rel"])
    step = float(sb_cfg["bin_step"])
    K = int(round((hi_r - lo_r) / step))
    nb = len(edges) - 1
    counts = np.zeros((nb + 1, K), dtype=np.int64)      # row nb = ALL distance bins
    for cam, pred in pred_by_cam.items():
        ref = np.asarray(ref_by_cam[cam], dtype=np.float64)
        pr = np.asarray(pred, dtype=np.float64)
        sem = np.asarray(sem_by_cam[cam])
        ok = np.isfinite(ref) & (ref > 0) & (ref <= lim) & np.isfinite(pr) & np.isin(sem, veh)
        if not ok.any():
            continue
        z = ref[ok]
        rel = (pr[ok] - z) / z
        k = np.clip(np.floor((rel - lo_r) / step).astype(np.int64), 0, K - 1)
        for b in range(nb):
            lo, hi = edges[b], edges[b + 1]
            m = (z >= lo) & ((z < hi) if b < nb - 1 else (z <= hi))
            if m.any():
                np.add.at(counts[b], k[m], 1)
        np.add.at(counts[nb], k, 1)
    out = {}
    for b in range(nb + 1):
        tag = str(b) if b < nb else "ALL"
        for j in range(K):
            out[f"sb|veh|{tag}|h{j}"] = float(counts[b, j])
    return out


def hist_median(counts, lo_r: float, step: float) -> float:
    """Median of a histogram (counts per bin starting at lo_r with width step), linearly interpolated in the bin."""
    h = np.asarray(counts, dtype=float)
    if h.size == 0 or not np.all(np.isfinite(h)):
        return float("nan")
    n = float(h.sum())
    if n <= 0:
        return float("nan")
    c = np.cumsum(h)
    half = n / 2.0
    j = int(np.searchsorted(c, half, side="left"))
    prev = float(c[j - 1]) if j > 0 else 0.0
    frac = (half - prev) / float(h[j])
    return float(lo_r + (j + frac) * step)


def candidate_mask_sums(masks, visible=None) -> dict:
    """Additive counts of the BEV masks (candidate only). Empty dict when the producer has no masks (baseline).

    ``cov|m|bad`` counts cells that are not in exactly one mask (must be 0). ``cov|m|obs_not_vis`` counts
    observed cells outside ``visible`` (must be 0).
    """
    if not masks or any(k not in masks for k in MASK_KEYS_CAND):
        return {}
    arr = {k: np.asarray(masks[k], dtype=bool) for k in MASK_KEYS_CAND}
    total = sum(arr[k].astype(np.int64) for k in MASK_KEYS_CAND)
    out = {"cov|m|cells": float(arr["observed"].size), "cov|m|bad": float(np.count_nonzero(total != 1))}
    for k in MASK_KEYS_CAND:
        out[f"cov|m|{k}"] = float(np.count_nonzero(arr[k]))
    if visible is not None:
        out["cov|m|obs_not_vis"] = float(np.count_nonzero(arr["observed"] & ~np.asarray(visible, dtype=bool)))
    return out


def candidate_view_sums(res, pose_name: str) -> dict:
    """Additive pixel counts of the view masks at one virtual pose (candidate only). Empty for the baseline view."""
    if getattr(res, "observed_mask", None) is None:
        return {}
    arr = {nm: np.asarray(getattr(res, attr), dtype=bool) for nm, attr in VIEW_MASK_KEYS}
    total = sum(a.astype(np.int64) for a in arr.values())
    out = {f"vir|{pose_name}|{nm}": float(np.count_nonzero(a)) for nm, a in arr.items()}
    out[f"vir|{pose_name}|mbad"] = float(np.count_nonzero(total != 1))
    dinf = getattr(res, "depth_inferred_mask", None)
    if dinf is not None:
        out[f"vir|{pose_name}|inf"] = float(np.count_nonzero(np.asarray(dinf, dtype=bool)))
    return out


def depth_provenance_sums(out) -> dict:
    """Pixel counts of the stixel depth-provenance flag (candidate only). Empty when the output has none."""
    dinf = getattr(out, "depth_inferred", None)
    if not dinf:
        return {}
    n_pred = n_inf = n_bad = 0
    for cam, d in out.depth.items():
        pr = np.isfinite(np.asarray(d, dtype=np.float64))
        inf = np.asarray(dinf[cam], dtype=bool)
        n_pred += int(np.count_nonzero(pr))
        n_inf += int(np.count_nonzero(pr & inf))
        n_bad += int(np.count_nonzero(inf & ~pr))       # flag set where depth is NaN (must be 0)
    res = {"dep|pred_px": float(n_pred), "dep|inf_px": float(n_inf), "dep|inf_on_nan": float(n_bad)}
    pinf = getattr(getattr(out, "points", None), "depth_inferred", None)
    if pinf is not None:
        p = np.asarray(pinf, dtype=bool).reshape(-1)
        res["pts|n"] = float(p.size)
        res["pts|inf"] = float(np.count_nonzero(p))
    return res


class _Sums(dict):
    """Summed additive keys. A key that is absent or NaN yields NaN (never a silent zero)."""

    def __missing__(self, key):
        return float("nan")


def _cluster_bootstrap_rows(scene_rows, n_resamples: int, seed: int):
    """Yield, per resample, a list with one row-index array per drawn scene (scene draw, then frame draw)."""
    rng = np.random.default_rng(seed)
    S = len(scene_rows)
    for _ in range(n_resamples):
        picks = rng.integers(0, S, S)
        groups = []
        for s in picks:
            rows = scene_rows[int(s)]
            groups.append(rows[rng.integers(0, len(rows), len(rows))])
        yield groups


def verdict_for(direction: str, lo: float, hi: float, point_diff: float) -> str:
    if direction == "advisory":
        return "ADVISORY"
    if direction == "none":
        return "REPORT_ONLY"
    if not (np.isfinite(lo) and np.isfinite(hi) and np.isfinite(point_diff)):
        return "NOT_COMPUTABLE"
    if lo > 0:
        return "IMPROVED" if direction == "higher" else "WORSE"
    if hi < 0:
        return "WORSE" if direction == "higher" else "IMPROVED"
    return "NO_SIGNIFICANT_CHANGE"


def percentile_ci(x, level: float):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan")
    a = (1.0 - level) / 2.0 * 100.0
    return float(np.percentile(x, a)), float(np.percentile(x, 100.0 - a))


# =============================================================================================== worker
def _safe_set_src(src: Path) -> None:
    sys.path.insert(0, str(src))


def worker_main(a) -> int:
    """Run one variant on one scene. Writes per-frame records to --out-json."""
    src = Path(a.src).resolve()
    _safe_set_src(src)
    import openrealityview  # noqa: E402  (after the variant src is first on sys.path)

    pkg = Path(openrealityview.__file__).resolve()
    if src not in pkg.parents:
        print(f"WORKER_ERROR: openrealityview imported from {pkg}, expected under {src}", file=sys.stderr)
        return 3

    from openrealityview.datasets.replay import ReplayInferenceLoader  # noqa: E402
    from openrealityview.geometry import BevGridSpec  # noqa: E402
    from openrealityview.perception.pipeline import CameraGeometryPipeline  # noqa: E402

    cfg = load_config(a.config)
    if a.split in cfg.get("final_test_splits", []) and not os.environ.get(FINAL_TEST_TOKEN_ENV):
        # P26-B: a final-test split is only processed from cmd_run after the guard wrote its ledger line
        print(f"WORKER_ERROR: split {a.split} is a final-test split; use run --final-test --freeze-record", file=sys.stderr)
        return 5
    scene_dir = Path(a.scene_dir)
    load_before = os.getloadavg()
    loader = ReplayInferenceLoader(scene_dir)
    spec = BevGridSpec.from_yaml(BEV_CONFIG)
    n = len(loader)
    # Harness-side ablation override (P25-AC3): a JSON dict passed as the pipeline config. Set only for the variant
    # named by --variant-config in `run`; the effective values are recorded below, so a no-op override is visible.
    override_json = os.environ.get("P25_PIPELINE_CONFIG_JSON", "")
    pipe_cfg = json.loads(override_json) if override_json else None
    pipe = CameraGeometryPipeline.from_frame_rig(loader[0], spec, config=pipe_cfg)
    tcode = getattr(getattr(pipe, "tracker", None), "cfg", {}) or {}
    tracker_flags = {k: tcode.get(k, "NOT_IN_CODE") for k in
                     ("static_outside_vel_range", "dynamic_layer_confirmed_only", "vel_source")}

    # ---------------- 1. INFERENCE (no oracle access in this block)
    outs, lat_ms = [], []
    for i in range(n):
        fr = loader[i]
        t0 = time.perf_counter()
        out = pipe.process(fr)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        if str(out.mode) != "CAMERA_GEOMETRY" or "ORACLE" in str(out.depth_source).upper():
            print(f"WORKER_ERROR: non-camera-only output mode={out.mode} depth_source={out.depth_source}", file=sys.stderr)
            return 4
        outs.append(out)
    load_after_inf = os.getloadavg()

    # ---------------- 2. EVALUATION (oracle used ONLY for scoring; pipeline not called again)
    from openrealityview.datasets.oracle_loader import OracleTargetLoader  # noqa: E402
    from openrealityview.geometry.frames import invert, transform_points  # noqa: E402
    from openrealityview.geometry.warp import relative_ego_transform, warp_bev  # noqa: E402
    from openrealityview.rendering.geometry_view import render_geometry_view  # noqa: E402
    from openrealityview.rendering.virtual_camera import VirtualCameraParams  # noqa: E402

    oracle = OracleTargetLoader(scene_dir)
    dcfg, tcfg, vcfg, tmp_cfg = cfg["dynamic"], cfg["tracking"], cfg["coverage_virtual_views"], cfg["temporal"]
    ranges = [float(r) for r in tcfg["ranges_m"]]
    rkey = {r: f"{int(r)}" for r in ranges}
    region_x = tuple(float(x) for x in dcfg["region_x_m"])
    region_y = tuple(float(y) for y in dcfg["region_y_m"])
    match_r = float(dcfg["match_radius_m"])
    gate = float(tcfg["gate_m"])
    static_thr = float(tmp_cfg["static_threshold"])
    poses = vcfg["poses"]

    frames_out = []
    scorers = {r: TrackScorer(gate) for r in ranges}
    prev_v = {}
    prev_out = None
    prev_gt_static = None
    errors: dict = {}

    def guard(name, fn, *args):
        try:
            return fn(*args)
        except Exception as exc:  # recorded; analysis marks affected metrics NOT_COMPUTABLE
            errors.setdefault(name, []).append(f"{type(exc).__name__}: {str(exc)[:200]}")
            return None

    for i, out in enumerate(outs):
        t = oracle.load(out.frame_id)
        rec = {"frame_id": int(out.frame_id), "latency_ms": float(lat_ms[i]), "sums": {}, "median": {},
               "iou": {}, "cooc": {}}
        S = rec["sums"]
        S["n_frames"] = 1.0
        # temporal keys exist for every frame; they are 0 when there is no previous frame (by design, not missing)
        for k_ in ("tmp|sflip|n", "tmp|sflip|x", "tmp|gflip|n", "tmp|gflip|x"):
            S[k_] = 0.0
        T_we = np.asarray(out.T_world_ego, dtype=float)
        Tew = invert(T_we)
        observed = np.asarray(out.bev["visibility"], dtype=bool) & ~np.asarray(out.bev["unknown"], dtype=bool)

        # --- depth
        def _depth():
            sums, med = depth_sums({c: out.depth[c] for c in out.depth}, {c: t.depth[c] for c in out.depth},
                                   {c: t.semantic[c] for c in out.depth}, cfg["depth"])
            S.update(sums)
            rec["median"].update(med)
        guard("depth", _depth)

        # --- vehicle signed relative depth error histogram (both variants; P25-AC3)
        def _signed():
            S.update(signed_hist_sums({c: out.depth[c] for c in out.depth}, {c: t.depth[c] for c in out.depth},
                                      {c: t.semantic[c] for c in out.depth}, cfg["depth"], cfg["signed_bias"]))
        guard("signed_bias", _signed)

        # --- dynamic detection and tracking
        def _dynamic():
            movers = []
            for a_ in t.actors:
                if a_.class_name != CLASS_NAME_VEHICLE or not a_.is_dynamic:
                    continue
                p = transform_points(Tew, a_.T_world_actor.matrix()[:3, 3][None])[0][:2]
                movers.append((int(a_.actor_id), np.asarray(p, dtype=float)))
            dyn = [(int(tr.track_id), np.asarray(tr.center_ego[:2], dtype=float), tr)
                   for tr in out.tracks if tr.is_dynamic]
            mover_xy = [m[1] for m in movers]
            tp = fp = 0
            for _, xy, _tr in dyn:
                d = min([float(np.hypot(*(xy - m))) for m in mover_xy], default=np.inf)
                if d <= match_r:
                    tp += 1
                else:
                    fp += 1
            S["dyn|tp"] = float(tp)
            S["dyn|fp"] = float(fp)
            dyn_xy = [d[1] for d in dyn]
            for r in ranges:
                rk = rkey[r]
                G = [(gid, xy) for gid, xy in movers
                     if region_x[0] <= xy[0] <= region_x[1] and region_y[0] <= xy[1] <= region_y[1]
                     and float(np.hypot(*xy)) <= r]
                H = [(tid, xy) for tid, xy, _ in dyn
                     if region_x[0] <= xy[0] <= region_x[1] and region_y[0] <= xy[1] <= region_y[1]
                     and float(np.hypot(*xy)) <= r]
                S[f"dyn|gt|{rk}"] = float(len(G))
                S[f"dyn|hit|{rk}"] = float(sum(
                    any(float(np.hypot(*(xy - d))) <= match_r for d in dyn_xy) for _, xy in G))
                res = scorers[r].update([g_[0] for g_ in G], [xy for _, xy in G],
                                        [h_[0] for h_ in H], [xy for _, xy in H])
                S[f"trk|{rk}|ngt"] = float(res["ngt"])
                S[f"trk|{rk}|nhyp"] = float(res["nhyp"])
                S[f"trk|{rk}|tp"] = float(res["tp"])
                S[f"trk|{rk}|fn"] = float(res["fn"])
                S[f"trk|{rk}|fp"] = float(res["fp"])
                S[f"trk|{rk}|idsw"] = float(res["idsw"])
                S[f"trk|{rk}|frag"] = float(res["frag"])
                rec["cooc"][rk] = [[int(g_id), int(h_id)] for g_id, h_id in res["cooc"]]
        guard("dynamic", _dynamic)

        # --- BEV occupancy vs oracle on observed cells, coverage split, temporal (static flip, GT floor)
        occ = np.asarray(t.occupancy)
        gt_static = occ[0] == 1

        def _bev():
            layers = {
                "drivable": (np.asarray(out.bev["drivable"]) > 0.5, occ[1] == 1),
                "static": (np.asarray(out.bev["static_occupancy"]) > 0.5, gt_static),
                "dynamic": (np.asarray(out.bev["dynamic_occupancy"]) > 0, occ[0] == 2),
            }
            for name, (p, g) in layers.items():
                tp, fp, fn = bev_counts(p, g, observed)
                S[f"bev|{name}|tp"] = float(tp)
                S[f"bev|{name}|fp"] = float(fp)
                S[f"bev|{name}|fn"] = float(fn)
                union = tp + fp + fn
                rec["iou"][name] = float(tp / union) if union else float("nan")
        guard("bev", _bev)

        def _coverage():
            vis = np.asarray(out.bev["visibility"], dtype=bool)
            unk = np.asarray(out.bev["unknown"], dtype=bool)
            S["cov|cells"] = float(vis.size)
            S["cov|A"] = float(np.count_nonzero(vis & ~unk))
            S["cov|B"] = float(np.count_nonzero(vis & unk))
            S["cov|C"] = float(np.count_nonzero(~vis & ~unk))
            S["cov|D"] = float(np.count_nonzero(~vis & unk))
        guard("coverage", _coverage)

        # --- candidate-only: BEV mask counts and depth provenance (absent keys = NOT_AVAILABLE_IN_BASELINE)
        def _cand_masks():
            S.update(candidate_mask_sums(getattr(out, "masks", None), visible=out.bev["visibility"]))
            S.update(depth_provenance_sums(out))
        guard("cand_masks", _cand_masks)

        def _virtual():
            for pz in poses:
                params = VirtualCameraParams(yaw_deg=float(pz["yaw_deg"]), pitch_deg=float(pz["pitch_deg"]),
                                             height_m=float(pz["height_m"]),
                                             follow_distance_m=float(pz["follow_distance_m"]),
                                             fov_h_deg=float(vcfg["fov_h_deg"]), width=int(vcfg["width"]),
                                             height=int(vcfg["height"]))
                res = render_geometry_view(out, params, radius=1)
                hit = np.asarray(res.hit_mask, dtype=bool)
                S[f"vir|{pz['name']}|hit"] = float(np.count_nonzero(hit))
                S[f"vir|{pz['name']}|n"] = float(hit.size)
                S.update(candidate_view_sums(res, pz["name"]))
        guard("virtual", _virtual)

        def _temporal():
            cur_static = np.asarray(out.bev["static_occupancy"]) > static_thr
            cur_obs = observed
            if prev_out is not None:
                T_rel = relative_ego_transform(T_we, np.asarray(prev_out.T_world_ego, dtype=float))
                prev_obs = np.asarray(prev_out.bev["visibility"], dtype=bool) & ~np.asarray(prev_out.bev["unknown"], dtype=bool)
                prev_pred = np.asarray(prev_out.bev["static_occupancy"]) > static_thr
                w_pred, ok = warp_bev(prev_pred.astype(np.float32), spec, T_rel, valid=prev_obs, mode="nearest",
                                      fill_value=0.0)
                valid = np.asarray(ok, dtype=bool) & cur_obs
                flips = (w_pred > 0.5) != cur_static
                S["tmp|sflip|n"] = float(np.count_nonzero(valid))
                S["tmp|sflip|x"] = float(np.count_nonzero(flips & valid))
                w_gt, ok_g = warp_bev(prev_gt_static.astype(np.float32), spec, T_rel, valid=prev_obs,
                                      mode="nearest", fill_value=0.0)
                valid_g = np.asarray(ok_g, dtype=bool) & cur_obs
                flips_g = (w_gt > 0.5) != gt_static
                S["tmp|gflip|n"] = float(np.count_nonzero(valid_g))
                S["tmp|gflip|x"] = float(np.count_nonzero(flips_g & valid_g))
            # velocity jitter: world-frame velocity of dynamic tracks matched by id to the previous frame
            R = T_we[:2, :2]
            cur_v = {}
            for tr in out.tracks:
                if tr.is_dynamic:
                    cur_v[int(tr.track_id)] = R @ np.asarray(tr.velocity_ego, dtype=float)
            dv = [float(np.hypot(*(cur_v[k] - prev_v[k]))) for k in cur_v if k in prev_v]
            S["tmp|vel|n"] = float(len(dv))
            S["tmp|vel|x"] = float(np.sum(dv)) if dv else 0.0
            prev_v.clear()
            prev_v.update(cur_v)
        guard("temporal", _temporal)

        rec["errors_frame"] = {}
        frames_out.append(rec)
        prev_out = out
        prev_gt_static = gt_static

    payload = {
        "variant_src": str(src),
        "pipeline_config_override": pipe_cfg,
        "tracker_flags": tracker_flags,
        "package_file": str(pkg),
        "scene_id": a.scene_id,
        "split": a.split,
        "scene_dir": str(scene_dir),
        "n_frames": n,
        "frames": frames_out,
        "errors": errors,
        "latency_ms": lat_ms,
        "loadavg": {"before_worker": load_before, "after_inference": load_after_inf, "after_eval": os.getloadavg()},
        "env": {"python": platform.python_version(), "numpy": np.__version__,
                "machine": platform.machine(), "cpu_count": os.cpu_count(),
                "torch_importable": __import__("importlib").util.find_spec("torch") is not None},
    }
    Path(a.out_json).write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    if errors:
        print(f"WORKER_WARN: {len(errors)} metric group(s) raised; see errors in JSON", file=sys.stderr)
    return 0


# =============================================================================================== orchestrator
def parse_variants(items):
    out = []
    for it in items:
        if "=" not in it:
            raise SystemExit(f"--variant must be NAME=SRC_ROOT, got {it!r}")
        name, src = it.split("=", 1)
        src = Path(src)
        if not src.is_absolute():
            src = (REPO / src) if not src.exists() else src.resolve()
        src = src.resolve()
        if not (src / "openrealityview" / "__init__.py").is_file():
            raise SystemExit(f"variant {name}: {src} has no openrealityview package")
        out.append((name, src))
    names = [n for n, _ in out]
    if len(set(names)) != len(names):
        raise SystemExit("duplicate variant names")
    return out


def run_split(cfg: dict, split: str, variants, scenes_root: Path, out_dir: Path, pyexe: str,
              overrides: dict | None = None, final_token: str | None = None) -> dict:
    """Run every variant on every scene of ``split`` (scene-major, variants interleaved). ``overrides``: {variant
    name: pipeline-config dict} for labelled ablations (never applied to a variant that is not named).
    ``final_token``: set only by cmd_run after the final-test guard accepted the invocation (P26-B)."""
    overrides = dict(overrides or {})
    check_seed_split(cfg)
    scenes = scene_list(cfg, split, scenes_root)
    raw = {
        "schema": RAW_SCHEMA,
        "split": split,
        "config": {"path": cfg["_path"], "sha256": cfg["_sha256"]},
        "bootstrap": cfg["bootstrap"],
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": {"platform": platform.platform(), "cpu_count": os.cpu_count(), "loadavg_start": os.getloadavg()},
        "scene_order": [s[0] for s in scenes],
        "variants": {},
    }
    unknown = set(overrides) - {n for n, _ in variants}
    if unknown:
        raise SystemExit(f"--variant-config names not in --variant: {sorted(unknown)}")
    for name, src in variants:
        raw["variants"][name] = {"src": str(src), "code_sha256": code_tree_sha256(src), "scenes": {},
                                 "pipeline_config_override": overrides.get(name)}
    tmp_dir = out_dir / "_worker_json" / split
    tmp_dir.mkdir(parents=True, exist_ok=True)
    # scene-major interleaving: for each scene, every variant runs in turn (contention is shared)
    for sid, sdir, seed in scenes:
        for name, src in variants:
            out_json = tmp_dir / f"{name}__{sid}.json"
            cmd = [pyexe, str(Path(__file__).resolve()), "worker", "--src", str(src), "--scene-dir", str(sdir),
                   "--scene-id", sid, "--split", split, "--config", cfg["_path"], "--out-json", str(out_json)]
            env = dict(os.environ, PYTHONPATH=str(src), CUDA_VISIBLE_DEVICES="", PYTHONHASHSEED="0")
            env.pop("P25_PIPELINE_CONFIG_JSON", None)            # never inherit an override by accident
            env.pop(FINAL_TEST_TOKEN_ENV, None)
            if final_token and split in cfg.get("final_test_splits", []):
                env[FINAL_TEST_TOKEN_ENV] = final_token
            if overrides.get(name) is not None:
                env["P25_PIPELINE_CONFIG_JSON"] = json.dumps(overrides[name], sort_keys=True)
            t0 = time.perf_counter()
            res = subprocess.run(cmd, env=env, cwd=str(REPO), capture_output=True, text=True)
            dt = time.perf_counter() - t0
            if res.returncode != 0:
                raise SystemExit(f"worker failed: variant={name} scene={sid} rc={res.returncode}\n{res.stderr[-3000:]}")
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            payload["worker_wall_s"] = round(dt, 2)
            raw["variants"][name]["scenes"][sid] = payload
            print(f"[run] split={split} scene={sid} variant={name} frames={payload['n_frames']} "
                  f"wall={dt:.1f}s package={payload['package_file']} loadavg={os.getloadavg()[0]:.2f}", flush=True)
    raw["host"]["loadavg_end"] = os.getloadavg()
    return raw


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8")


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


# ---------------------------------------------------------------- analysis
def build_table(raw: dict):
    """Flatten the raw JSON into aligned arrays. Row = (scene, frame). Identical keys required across variants."""
    variants = list(raw["variants"].keys())
    ref_scenes = raw["variants"][variants[0]]["scenes"]
    keys = []
    scene_of_row = []
    for sid in raw["scene_order"]:
        for fr in ref_scenes[sid]["frames"]:
            keys.append((sid, fr["frame_id"]))
            scene_of_row.append(sid)
    scene_names = list(raw["scene_order"])
    scene_rows = [np.array([i for i, s in enumerate(scene_of_row) if s == sid]) for sid in scene_names]

    add_keys = set()
    for v in variants:
        for sid in scene_names:
            for fr in raw["variants"][v]["scenes"][sid]["frames"]:
                add_keys.update(fr["sums"].keys())
    add_keys = sorted(add_keys)
    kidx = {k: j for j, k in enumerate(add_keys)}
    T = {"variants": variants, "keys": keys, "scene_names": scene_names, "scene_rows": scene_rows,
         "add_keys": add_keys, "A": {}, "median": {}, "iou": {}, "lat": {}, "cooc": {}, "errors": {}}
    for v in variants:   # paired design: every variant must have exactly the same frames in the same order
        for sid in scene_names:
            ids_v = [fr["frame_id"] for fr in raw["variants"][v]["scenes"][sid]["frames"]]
            ids_ref = [fr["frame_id"] for fr in ref_scenes[sid]["frames"]]
            if ids_v != ids_ref:
                raise ValueError(f"variant {v} scene {sid}: frame ids {ids_v} != reference {ids_ref}")
    for v in variants:
        A = np.full((len(keys), len(add_keys)), np.nan)
        med = np.full((len(keys), 3), np.nan)
        iou = {"drivable": np.full(len(keys), np.nan), "static": np.full(len(keys), np.nan),
               "dynamic": np.full(len(keys), np.nan)}
        lat = np.full(len(keys), np.nan)
        cooc = []
        r_i = 0
        for sid in scene_names:
            sc = raw["variants"][v]["scenes"][sid]
            T["errors"].setdefault(v, {})[sid] = sc.get("errors", {})
            for j, fr in enumerate(sc["frames"]):
                row = np.full(len(add_keys), np.nan)
                for k, val in fr["sums"].items():
                    row[kidx[k]] = val
                A[r_i] = row
                gmed = fr.get("median", {})
                for gi, g in enumerate(("ground", "obstacle", "vehicle")):
                    med[r_i, gi] = gmed.get(g, np.nan) if gmed.get(g) is not None else np.nan
                for ln in iou:
                    val = fr.get("iou", {}).get(ln)
                    iou[ln][r_i] = np.nan if val is None else val
                lat[r_i] = fr["latency_ms"] if j > 0 else np.nan   # first frame of a scene excluded (warm-up)
                cooc.append(fr.get("cooc", {}))
                r_i += 1
        T["A"][v] = A
        T["median"][v] = med
        T["iou"][v] = iou
        T["lat"][v] = lat
        T["cooc"][v] = cooc
    return T


def metric_specs(cfg: dict):
    """List of metric specs. kind: add (fn of summed sums dict), frame_median, frame_iou, latency, fps, idf1."""
    specs = []
    groups = list(cfg["depth"]["classes"].keys())
    nb = len(cfg["depth"]["bins_m"]) - 1
    cams = list(cfg["_cams"])
    ranges = [int(r) for r in cfg["tracking"]["ranges_m"]]
    poses = [p["name"] for p in cfg["coverage_virtual_views"]["poses"]]

    def dsum(g, cam, b, f):
        return lambda S: S.get(f"depth|{g}|{cam}|{b}|{f}", float("nan"))

    def add(id_, direction, fn, kind="add", primary=False, note="", needs=None):
        # needs: raw keys that must exist for a variant to have this metric (candidate-only metrics -> else
        # NOT_AVAILABLE_IN_BASELINE). Absent keys are NaN in the table, so the value is NaN as well.
        specs.append({"id": id_, "direction": direction, "kind": kind, "fn": fn, "primary": primary, "note": note,
                      "needs": list(needs or [])})

    for g in groups:
        add(f"depth.absrel.{g}", "lower",
            (lambda g: lambda S: ratio(S[f"depth|{g}|ALL|ALL|ar"], S[f"depth|{g}|ALL|ALL|n_pred"]))(g), primary=True,
            note="pooled mean |d-z|/z over predicted pixels, 0<z<=50 m")
        add(f"depth.rmse_m.{g}", "lower",
            (lambda g: lambda S: float(np.sqrt(ratio(S[f"depth|{g}|ALL|ALL|se"], S[f"depth|{g}|ALL|ALL|n_pred"])))
             )(g), primary=True, note="pooled RMSE (m) over predicted pixels")
        add(f"depth.coverage.{g}", "higher",
            (lambda g: lambda S: ratio(S[f"depth|{g}|ALL|ALL|n_pred"], S[f"depth|{g}|ALL|ALL|n_gt"]))(g),
            note="predicted / oracle-valid pixels")
        for b in range(nb):
            add(f"depth.absrel.{g}.bin{b}", "lower",
                (lambda g, b: lambda S: ratio(S[f"depth|{g}|ALL|{b}|ar"], S[f"depth|{g}|ALL|{b}|n_pred"]))(g, b))
            add(f"depth.rmse_m.{g}.bin{b}", "lower",
                (lambda g, b: lambda S: float(np.sqrt(ratio(S[f"depth|{g}|ALL|{b}|se"], S[f"depth|{g}|ALL|{b}|n_pred"]))))(g, b))
        for c in cams:
            add(f"depth.absrel.{g}.cam_{c}", "lower",
                (lambda g, c: lambda S: ratio(S[f"depth|{g}|{c}|ALL|ar"], S[f"depth|{g}|{c}|ALL|n_pred"]))(g, c))
        add(f"depth.absrel_frame_median.{g}", "lower", None, kind="frame_median",
            note="mean over frames of per-frame median AbsRel (evaluate.py-style median)")
    add("dyn.precision", "higher",
        lambda S: ratio(S["dyn|tp"], S["dyn|tp"] + S["dyn|fp"]), primary=True,
        note="dynamic tracks within 4 m of moving oracle vehicle / all dynamic tracks (evaluate.py definition)")
    add("dyn.false_per_frame", "lower", lambda S: ratio(S["dyn|fp"], S["n_frames"]))
    for r in ranges:
        add(f"dyn.recall.r{r}", "higher",
            (lambda r: lambda S: ratio(S[f"dyn|hit|{r}"], S[f"dyn|gt|{r}"]))(r), primary=(r == 16),
            note="evaluate.py definition (any dynamic track within 4 m); range-limited")
    for r in ranges:
        add(f"trk.mota.r{r}", "higher",
            (lambda r: lambda S: 1.0 - ratio(S[f"trk|{r}|fn"] + S[f"trk|{r}|fp"] + S[f"trk|{r}|idsw"],
                                             S[f"trk|{r}|ngt"]))(r), primary=(r == 16))
        add(f"trk.det_recall_matched.r{r}", "higher",
            (lambda r: lambda S: ratio(S[f"trk|{r}|tp"], S[f"trk|{r}|ngt"]))(r))
        add(f"trk.idsw_per_100gt.r{r}", "lower",
            (lambda r: lambda S: 100.0 * ratio(S[f"trk|{r}|idsw"], S[f"trk|{r}|ngt"]))(r))
        add(f"trk.frag_per_100gt.r{r}", "lower",
            (lambda r: lambda S: 100.0 * ratio(S[f"trk|{r}|frag"], S[f"trk|{r}|ngt"]))(r))
        add(f"trk.fp_per_frame.r{r}", "lower",
            (lambda r: lambda S: ratio(S[f"trk|{r}|fp"], S["n_frames"]))(r))
        add(f"trk.idf1.r{r}", "higher", None, kind="idf1", primary=(r == 16))
    for ln in ("drivable", "static", "dynamic"):
        add(f"bev.{ln}.precision", "higher",
            (lambda ln: lambda S: ratio(S[f"bev|{ln}|tp"], S[f"bev|{ln}|tp"] + S[f"bev|{ln}|fp"]))(ln))
        add(f"bev.{ln}.recall", "higher",
            (lambda ln: lambda S: ratio(S[f"bev|{ln}|tp"], S[f"bev|{ln}|tp"] + S[f"bev|{ln}|fn"]))(ln))
        add(f"bev.{ln}.iou_pooled", "higher",
            (lambda ln: lambda S: ratio(S[f"bev|{ln}|tp"], S[f"bev|{ln}|tp"] + S[f"bev|{ln}|fp"] + S[f"bev|{ln}|fn"]))(ln),
            primary=(ln != "dynamic"))
        add(f"bev.{ln}.iou_frame_mean", "higher", None, kind="frame_iou", note="evaluate.py definition (mean per-frame IoU)")
    add("cov.A_observed_known", "none", lambda S: ratio(S["cov|A"], S["cov|cells"]), note="visible now and known")
    add("cov.B_observed_no_state", "none", lambda S: ratio(S["cov|B"], S["cov|cells"]), note="visible now, no persistent state")
    add("cov.C_remembered", "none", lambda S: ratio(S["cov|C"], S["cov|cells"]), note="not visible now, remembered")
    add("cov.D_unknown", "lower", lambda S: ratio(S["cov|D"], S["cov|cells"]), primary=True)
    # Coverage, not quality: a higher hit fraction means more pixels are observed, not that the view is more correct
    # (holes are unobserved, not empty). Report only; no improvement verdict is drawn from it.
    add("vir.hit_fraction.all", "none",
        lambda S: ratio(sum(S[f"vir|{p}|hit"] for p in poses), sum(S[f"vir|{p}|n"] for p in poses)),
        note="observed (current-frame point) pixel fraction at fixed chase poses; coverage only, REPORT_ONLY")
    for p in poses:
        add(f"vir.hit_fraction.{p}", "none", (lambda p: lambda S: ratio(S[f"vir|{p}|hit"], S[f"vir|{p}|n"]))(p),
            note="coverage only, REPORT_ONLY")
    # ---- candidate-only metrics (P25-AC3). Baseline: keys absent -> NOT_AVAILABLE_IN_BASELINE. All REPORT_ONLY.
    cn = ["cov|m|cells", "cov|m|observed", "cov|m|occluded", "cov|m|generated", "cov|m|unknown"]
    for k_, lab in (("observed", "observed_now"), ("occluded", "occluded_now"),
                    ("generated", "generated_now"), ("unknown", "unknown_now")):
        add(f"cov.{lab}", "none",
            (lambda k_: lambda S: ratio(S[f"cov|m|{k_}"], S["cov|m|cells"]))(k_),
            needs=cn, note="BEV mask mean (candidate masks, exclusive); NOT bev['unknown']")
    add("cov.mask_violation_cells", "none", lambda S: ratio(S["cov|m|bad"], S["cov|m|cells"]), needs=cn,
        note="fraction of cells in != 1 mask; must be 0 (self-check)")
    vn = [f"vir|{p}|m_obs" for p in poses]
    for k_, lab in (("m_obs", "observed_fraction"), ("m_occ", "occluded_fraction"),
                    ("m_gen", "generated_fraction"), ("m_unk", "unknown_fraction")):
        add(f"vir.{lab}", "none",
            (lambda k_: lambda S: ratio(sum(S[f"vir|{p}|{k_}"] for p in poses),
                                        sum(S[f"vir|{p}|n"] for p in poses)))(k_),
            needs=vn, note="pooled over fixed chase poses; view mask pixel fraction (candidate); REPORT_ONLY")
    add("vir.inferred_fraction", "none",
        lambda S: ratio(sum(S[f"vir|{p}|inf"] for p in poses), sum(S[f"vir|{p}|hit"] for p in poses)),
        needs=[f"vir|{poses[0]}|inf"] if poses else [],
        note="= mean(depth_inferred_mask)/mean(observed_mask) pooled over poses (inferred hit pixels / hit pixels); REPORT_ONLY")
    add("vir.mask_violation_pixels", "none",
        lambda S: ratio(sum(S[f"vir|{p}|mbad"] for p in poses), sum(S[f"vir|{p}|n"] for p in poses)),
        needs=vn, note="fraction of view pixels in != 1 mask; must be 0 (self-check)")
    add("depth.inferred_pixel_fraction", "none",
        lambda S: ratio(S["dep|inf_px"], S["dep|pred_px"]), needs=["dep|inf_px"],
        note="predicted pixels flagged as vertical-surface (stixel) extension; REPORT_ONLY")
    add("depth.inferred_on_nan_px", "none", lambda S: S["dep|inf_on_nan"], needs=["dep|inf_on_nan"],
        note="flag set where depth is NaN (must be 0); count over all frames")
    add("depth.inferred_point_fraction", "none", lambda S: ratio(S["pts|inf"], S["pts|n"]), needs=["pts|inf"],
        note="lifted points flagged as stixel extension; REPORT_ONLY")
    # signed vehicle relative depth error (d - z) / z: median per GT-depth bin, both variants, REPORT_ONLY
    sb = cfg["signed_bias"]
    lo_r, hi_r = (float(x) for x in sb["range_rel"])
    step = float(sb["bin_step"])
    K = int(round((hi_r - lo_r) / step))
    for b in list(range(nb)) + ["ALL"]:
        tag = str(b) if b != "ALL" else "ALL"
        keys = [f"sb|veh|{tag}|h{j}" for j in range(K)]
        add(f"bias.vehicle_signed_median.{'bin' + str(b) if b != 'ALL' else 'ALL'}", "none",
            (lambda keys: lambda S: hist_median([S[k_] for k_ in keys], lo_r, step))(keys),
            needs=[keys[0]],
            note=("median of (d-z)/z over vehicle pixels, GT depth in bin "
                  + (f"[{cfg['depth']['bins_m'][b]}, {cfg['depth']['bins_m'][b + 1]}) m" if b != "ALL" else "0-50 m")
                  + "; histogram median (interpolated); REPORT_ONLY, no preferred direction"))
    add("tmp.static_flip_rate", "lower", lambda S: ratio(S["tmp|sflip|x"], S["tmp|sflip|n"]), primary=True,
        note="flip rate of static occupancy between consecutive ego-compensated frames")
    add("tmp.gt_static_flip_rate", "none", lambda S: ratio(S["tmp|gflip|x"], S["tmp|gflip|n"]),
        note="same cells for oracle static occupancy (floor / reference)")
    add("tmp.vel_jitter_mps", "lower", lambda S: ratio(S["tmp|vel|x"], S["tmp|vel|n"]),
        note="mean |dv| of world velocity of dynamic tracks matched by id between consecutive frames")
    add("lat.p50_ms", "advisory", None, kind="latency", note="process() wall time, first frame per scene excluded")
    add("lat.p95_ms", "advisory", None, kind="latency_p95")
    add("lat.fps", "advisory", None, kind="fps")
    return specs


def evaluate_spec(spec, T, v, rows_list, S_dict):
    kind = spec["kind"]
    if kind == "add":
        return spec["fn"](S_dict)
    rows = np.concatenate(rows_list) if rows_list else np.array([], dtype=int)
    if kind == "frame_median":
        g = spec["id"].split(".")[-1]
        gi = ("ground", "obstacle", "vehicle").index(g)
        vals = T["median"][v][rows, gi]
        return float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")
    if kind == "frame_iou":
        ln = spec["id"].split(".")[1]
        vals = T["iou"][v][ln][rows]
        return float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")
    if kind == "latency":
        vals = T["lat"][v][rows]
        return float(np.nanpercentile(vals, 50)) if np.isfinite(vals).any() else float("nan")
    if kind == "latency_p95":
        vals = T["lat"][v][rows]
        return float(np.nanpercentile(vals, 95)) if np.isfinite(vals).any() else float("nan")
    if kind == "fps":
        vals = T["lat"][v][rows]
        ok = vals[np.isfinite(vals)]
        return float(1000.0 * ok.size / ok.sum()) if ok.size and ok.sum() > 0 else float("nan")
    if kind == "idf1":
        r = spec["id"].split(".r")[-1]
        A = T["A"][v]
        kidx = {k: j for j, k in enumerate(T["add_keys"])}
        k_ngt, k_nhyp = kidx.get(f"trk|{r}|ngt"), kidx.get(f"trk|{r}|nhyp")
        if k_ngt is None or k_nhyp is None:
            return float("nan")
        idtp = idfp = idfn = 0.0
        for grp in rows_list:           # one group per drawn scene (its frames, with duplicates)
            cooc = Counter()
            ngt = nhyp = 0.0
            for row in grp:
                for g_id, h_id in T["cooc"][v][row].get(r, []):
                    cooc[(g_id, h_id)] += 1
                ngt += A[row, k_ngt]
                nhyp += A[row, k_nhyp]
            a_, b_, c_ = idf1_from_cooc(cooc, ngt, nhyp)
            idtp += a_
            idfp += b_
            idfn += c_
        den = 2 * idtp + idfp + idfn
        return float(2 * idtp / den) if den > 0 else float("nan")
    if kind == "na":
        return float("nan")
    raise ValueError(kind)


def analyse(raw: dict, cfg: dict, ref: str | None = None, n_resamples: int | None = None) -> dict:
    T = build_table(raw)
    variants = T["variants"]
    ref = ref or variants[0]
    if ref not in variants:
        raise SystemExit(f"reference variant {ref} not in {variants}")
    cfg = dict(cfg)
    cfg["_cams"] = _cams_from_raw(raw)
    specs = metric_specs(cfg)
    # Additive sums per replicate: compute S dict once per (replicate, variant).
    add_keys = T["add_keys"]
    B = int(n_resamples or cfg["bootstrap"]["n_resamples"])
    level = float(cfg["bootstrap"]["ci"])
    seed = int(cfg["bootstrap"]["seed"])
    groups_iter = _cluster_bootstrap_rows(T["scene_rows"], B, seed)
    point_groups = [rows for rows in T["scene_rows"]]

    def sums_dict(v, rows):
        s = np.nansum(T["A"][v][rows], axis=0)
        # keys missing from a frame are NaN -> propagate as NaN so affected metrics are flagged, not silently zeroed
        miss = np.isnan(T["A"][v][rows]).any(axis=0)
        s = np.where(miss, np.nan, s)
        return _Sums(zip(add_keys, s))

    def compute_all(groups):
        rows = np.concatenate(groups)
        out = {}
        for v in variants:
            Sd = sums_dict(v, rows)
            out[v] = {sp["id"]: evaluate_spec(sp, T, v, groups, Sd) for sp in specs}
        return out

    point = compute_all(point_groups)
    boot = {sp["id"]: np.full((B, len(variants)), np.nan) for sp in specs}
    for b, groups in enumerate(groups_iter):
        vals = compute_all(groups)
        for sp in specs:
            for vi, v in enumerate(variants):
                boot[sp["id"]][b, vi] = vals[v][sp["id"]]

    summary = {
        "schema": SUMMARY_SCHEMA,
        "split": raw["split"],
        "reference": ref,
        "variants": variants,
        "n_scenes": len(T["scene_names"]),
        "scene_ids": T["scene_names"],
        "n_frames": len(T["keys"]),
        "bootstrap": {"n_resamples": B, "seed": seed, "ci": level,
                      "scheme": cfg["bootstrap"]["scheme"], "paired": True},
        "config_sha256": raw["config"]["sha256"],
        "code_sha256": {v: raw["variants"][v]["code_sha256"] for v in variants},
        "metrics": {},
    }
    present = {v: _keys_present(raw, v) for v in variants}
    for sp in specs:
        mid = sp["id"]
        avail = {v: all(k in present[v] for k in sp.get("needs", [])) for v in variants}
        entry = {"direction": sp["direction"], "primary": sp["primary"], "note": sp["note"],
                 "per_variant": {}, "paired_vs_reference": {}}
        for vi, v in enumerate(variants):
            col = boot[mid][:, vi]
            lo, hi = percentile_ci(col, level)
            entry["per_variant"][v] = {"point": point[v][mid], "ci95": [lo, hi], "available": avail[v],
                                       "n_nan_resamples": int(np.count_nonzero(~np.isfinite(col)))}
        for vi, v in enumerate(variants):
            if v == ref:
                continue
            diff_boot = boot[mid][:, vi] - boot[mid][:, variants.index(ref)]
            d_point = point[v][mid] - point[ref][mid]
            lo, hi = percentile_ci(diff_boot, level)
            if sp["kind"] == "na" or not avail[ref]:
                verdict = "NOT_AVAILABLE_IN_BASELINE"
                d_point, lo, hi = float("nan"), float("nan"), float("nan")
            elif not avail[v]:
                verdict = "NOT_AVAILABLE_IN_VARIANT"
                d_point, lo, hi = float("nan"), float("nan"), float("nan")
            else:
                verdict = verdict_for(sp["direction"], lo, hi, d_point)
            entry["paired_vs_reference"][v] = {
                "point_diff": d_point, "ci95": [lo, hi],
                "exact_zero_point_diff": bool(d_point == 0.0),
                "verdict": verdict,
            }
        summary["metrics"][mid] = entry
    return summary


def _keys_present(raw: dict, v: str) -> set:
    """Union of additive keys present in any frame of variant ``v`` (a key absent in a variant = not available)."""
    keys = set()
    for sc in raw["variants"][v]["scenes"].values():
        for fr in sc["frames"]:
            keys.update(fr["sums"].keys())
    return keys


def _cams_from_raw(raw: dict):
    v = next(iter(raw["variants"].values()))
    sid = raw["scene_order"][0]
    fr = v["scenes"][sid]["frames"][0]
    return sorted({k.split("|")[2] for k in fr["sums"] if k.startswith("depth|")} - {"ALL"})


def print_table(summary: dict, which: str = "primary") -> None:
    ref = summary["reference"]
    print(f"\nsplit={summary['split']} scenes={summary['n_scenes']} frames={summary['n_frames']} "
          f"resamples={summary['bootstrap']['n_resamples']} reference={ref}")
    others = [v for v in summary["variants"] if v != ref]
    head = f"{'metric':38s} {'dir':7s}" + "".join(f"{v:>14s}" for v in summary["variants"])
    for o in others:
        head += f"  {'d(' + o + '-' + ref + ')':>22s} {'CI95':>22s}  verdict"
    print(head)
    for mid, e in summary["metrics"].items():
        if which == "primary" and not e["primary"]:
            continue
        row = f"{mid:38s} {e['direction']:7s}"
        for v in summary["variants"]:
            p = e["per_variant"][v]["point"]
            row += f"{p:14.4f}" if np.isfinite(p) else f"{'nan':>14s}"
        for o in others:
            pd = e["paired_vs_reference"][o]
            lo, hi = pd["ci95"]
            row += f"  {pd['point_diff']:22.5f} [{lo:9.5f},{hi:9.5f}]  {pd['verdict']}"
        print(row)


# =============================================================================================== CLI
def parse_overrides(items) -> dict:
    """--variant-config NAME=JSON (repeatable): pipeline-config override for one variant (labelled ablation)."""
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--variant-config must be NAME=JSON, got {it!r}")
        name, js = it.split("=", 1)
        try:
            val = json.loads(js)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"--variant-config {name}: invalid JSON ({exc})")
        if not isinstance(val, dict):
            raise SystemExit(f"--variant-config {name}: JSON must be an object")
        out[name] = val
    return out


def _allowed_splits(cfg: dict) -> set:
    return {"fixture"} | set(cfg["scenes"])


def cmd_run(a) -> int:
    cfg = load_config(a.config)
    if a.split not in _allowed_splits(cfg):
        raise SystemExit(f"--split {a.split!r} not in this config ({sorted(_allowed_splits(cfg))})")
    if Path(cfg["_path"]).resolve() != DEFAULT_CONFIG.resolve():
        check_global_disjoint({"p26": cfg, "p25": load_config(DEFAULT_CONFIG)})     # P26-B: all splits, all configs
    variants = parse_variants(a.variant)
    overrides = parse_overrides(getattr(a, "variant_config", None))
    scenes_root = Path(a.scenes_root)
    out_dir = Path(a.out)
    final_token = None
    if a.split in cfg.get("final_test_splits", []):
        # P26-B test guard: needs --final-test and a freeze record matching the variants, the config and the manifest.
        # Refusals without --final-test are not logged (nothing was attempted); every attempt with it is.
        if not a.final_test:
            raise SystemExit(f"REFUSED: split {a.split} is a final-test split; it needs --final-test and --freeze-record")
        final_token = final_test_authorise(a.split, cfg, variants, a.freeze_record, sys.argv, P26_LEDGER)
        print(f"[run] final-test authorised for {a.split} (ledger line appended to {P26_LEDGER})", flush=True)
    splits = [a.split]
    for split in splits:
        raw = run_split(cfg, split, variants, scenes_root, out_dir, sys.executable, overrides=overrides,
                        final_token=final_token)
        if final_token:
            raw["final_test"] = {"split": split, "freeze_record": str(a.freeze_record), "ledger_token_sha256": final_token}
        raw_path = out_dir / f"{split}.json"
        write_json(raw_path, raw)
        print(f"[run] raw written: {raw_path}")
        cfg2 = dict(cfg)
        summary = analyse(raw, cfg2, ref=a.reference, n_resamples=a.n_resamples)
        spath = out_dir / f"{split}_summary.json"
        write_json(spath, summary)
        print(f"[run] summary written: {spath}")
        print_table(summary, which="all" if a.all_metrics else "primary")
    return 0


def cmd_analyze(a) -> int:
    cfg = load_config(a.config)
    raw = json.loads(Path(a.raw).read_text(encoding="utf-8"))
    summary = analyse(raw, cfg, ref=a.reference, n_resamples=a.n_resamples)
    spath = Path(a.out) if a.out else Path(a.raw).with_name(f"{raw['split']}_summary.json")
    write_json(spath, summary)
    print(f"[analyze] summary written: {spath}")
    print_table(summary, which="all" if a.all_metrics else "primary")
    return 0


def _same(x, y, tol: float = 1e-12) -> bool:
    if x is None or y is None:
        return x is None and y is None
    fx, fy = float(x), float(y)
    if not np.isfinite(fx) or not np.isfinite(fy):
        return (not np.isfinite(fx)) and (not np.isfinite(fy))
    return abs(fx - fy) <= tol


def cmd_compare_summaries(a) -> int:
    """Check that two summaries agree on every metric id of the OLD summary (re-analysis reproducibility)."""
    old = json.loads(Path(a.old).read_text(encoding="utf-8"))
    new = json.loads(Path(a.new).read_text(encoding="utf-8"))
    mismatches, n_checked = [], 0
    for mid, e in old["metrics"].items():
        if mid not in new["metrics"]:
            mismatches.append((mid, "missing in new summary"))
            continue
        ne = new["metrics"][mid]
        for v, pv in e["per_variant"].items():
            n_checked += 1
            if not _same(pv["point"], ne["per_variant"][v]["point"]):
                mismatches.append((mid, f"{v}.point {pv['point']} != {ne['per_variant'][v]['point']}"))
            for i in (0, 1):
                if not _same(pv["ci95"][i], ne["per_variant"][v]["ci95"][i]):
                    mismatches.append((mid, f"{v}.ci95[{i}]"))
        for v, pd in e["paired_vs_reference"].items():
            n_checked += 1
            nd = ne["paired_vs_reference"][v]
            if not _same(pd["point_diff"], nd["point_diff"]):
                mismatches.append((mid, f"{v}.point_diff {pd['point_diff']} != {nd['point_diff']}"))
            if pd["verdict"] != nd["verdict"]:
                mismatches.append((mid, f"{v}.verdict {pd['verdict']} != {nd['verdict']}"))
    print(f"[compare] metrics in old={len(old['metrics'])} checked_values={n_checked} mismatches={len(mismatches)}")
    for m in mismatches[:50]:
        print("  MISMATCH", m)
    return 0 if not mismatches else 1


def _r(x, nd: int = 6):
    x = float(x)
    return None if not np.isfinite(x) else round(x, nd)


def cmd_export_source(a) -> int:
    """Compact P25_METRICS_SOURCE.json: per split and per ablation, every metric with baseline / candidate / diff."""
    cfg = load_config(a.config)
    seeds = check_seed_split(cfg)
    raws = {}
    for item in a.raw or []:
        name, path = item.split("=", 1)
        raws[name] = json.loads(Path(path).read_text(encoding="utf-8"))
    commands = [ln.rstrip("\n") for ln in Path(a.commands).read_text(encoding="utf-8").splitlines()] if a.commands else []
    doc = {"schema": "p25_metrics_source/0.1", "label": "SYNTHETIC_BENCH",
           "config": {"path": cfg["_path"], "sha256": cfg["_sha256"]},
           "bootstrap": cfg["bootstrap"], "seed_split": seeds, "commands": commands, "blocks": {}}
    for item in a.summary:
        name, path = item.split("=", 1)
        s = json.loads(Path(path).read_text(encoding="utf-8"))
        rw = raws.get(name)
        block = {
            "split": s["split"], "scene_ids": s["scene_ids"], "n_frames": s["n_frames"],
            "reference": s["reference"], "variants": s["variants"],
            "code_sha256": s["code_sha256"], "config_sha256": s["config_sha256"],
            "override": ({v: (rw["variants"][v].get("pipeline_config_override") if rw else None)
                          for v in s["variants"]}),
            "bootstrap": s["bootstrap"],
            "metrics": {},
        }
        if rw is not None:
            block["host"] = rw.get("host")
            block["env"] = {v: next(iter(rw["variants"][v]["scenes"].values()))["env"] for v in s["variants"]}
            block["worker_loadavg"] = {
                sid: {v: rw["variants"][v]["scenes"][sid]["loadavg"] for v in s["variants"]}
                for sid in s["scene_ids"]}
        ref = s["reference"]
        for mid, e in s["metrics"].items():
            row = {"dir": e["direction"], "primary": e["primary"], "note": e["note"]}
            for v in s["variants"]:
                pv = e["per_variant"][v]
                row[v] = {"pt": _r(pv["point"]), "ci": [_r(pv["ci95"][0]), _r(pv["ci95"][1])],
                          "available": pv.get("available", True)}
            for o in s["variants"]:
                if o == ref:
                    continue
                pd = e["paired_vs_reference"][o]
                row[f"{o}-{ref}"] = {"diff": _r(pd["point_diff"]), "ci": [_r(pd["ci95"][0]), _r(pd["ci95"][1])],
                                     "verdict": pd["verdict"]}
            block["metrics"][mid] = row
        doc["blocks"][name] = block
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, sort_keys=False) + "\n", encoding="utf-8")
    print(f"[export] {out} blocks={list(doc['blocks'])}")
    return 0


def cmd_check_split(a) -> int:
    cfg = load_config(a.config)
    seeds = check_seed_split(cfg)
    print(json.dumps({"seeds": seeds, "config_sha256": cfg["_sha256"]}, indent=2))
    if Path(cfg["_path"]).resolve() != DEFAULT_CONFIG.resolve():
        groups = check_global_disjoint({"p26": cfg, "p25": load_config(DEFAULT_CONFIG)})
        print(f"global disjointness OK over {len(groups)} split groups (p26 config + p25 config)")
    for split in [s for s in cfg["scenes"]]:
        for sid, d, seed in scene_list(cfg, split, Path(a.scenes_root)):
            print(f"ok {split} {sid} seed={seed} dir={d}")
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "worker":
        wp = argparse.ArgumentParser()
        wp.add_argument("worker")
        wp.add_argument("--src", required=True)
        wp.add_argument("--scene-dir", required=True)
        wp.add_argument("--scene-id", required=True)
        wp.add_argument("--split", required=True)
        wp.add_argument("--config", required=True)
        wp.add_argument("--out-json", required=True)
        return worker_main(wp.parse_args(argv))

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run variants on a split and analyse (paired)")
    r.add_argument("--variant", action="append", required=True, help="NAME=SRC_ROOT (repeatable)")
    r.add_argument("--split", required=True,
                   help="split name from the config (P25: fixture/tune/eval; P26-B: p26_tune/p26_val/p26_test/...)")
    r.add_argument("--out", required=True)
    r.add_argument("--config", default=str(DEFAULT_CONFIG))
    r.add_argument("--scenes-root", default=str(DEFAULT_SCENES))
    r.add_argument("--reference", default=None, help="reference variant (default: first)")
    r.add_argument("--n-resamples", type=int, default=None)
    r.add_argument("--all-metrics", action="store_true")
    r.add_argument("--variant-config", action="append", default=[],
                   help="NAME=JSON pipeline-config override for ONE variant (labelled ablation; repeatable)")
    r.add_argument("--final-test", action="store_true",
                   help="P26-B: required for a final-test split (e.g. p26_test); the invocation is logged in the ledger")
    r.add_argument("--freeze-record", default=None,
                   help="P26-B: JSON listing the variant names and tree hashes allowed on the final-test split")
    r.set_defaults(func=cmd_run)

    cmp_ = sub.add_parser("compare-summaries", help="check that a new summary reproduces every metric of an old one")
    cmp_.add_argument("--old", required=True)
    cmp_.add_argument("--new", required=True)
    cmp_.set_defaults(func=cmd_compare_summaries)

    ex = sub.add_parser("export-source", help="write the compact P25_METRICS_SOURCE.json")
    ex.add_argument("--summary", action="append", required=True, help="NAME=summary.json (repeatable)")
    ex.add_argument("--raw", action="append", default=[], help="NAME=raw.json for env / loadavg / overrides")
    ex.add_argument("--commands", default="", help="text file with the exact commands (one per line)")
    ex.add_argument("--out", required=True)
    ex.add_argument("--config", default=str(DEFAULT_CONFIG))
    ex.set_defaults(func=cmd_export_source)

    an = sub.add_parser("analyze", help="re-analyse a raw JSON written by 'run'")
    an.add_argument("--raw", required=True)
    an.add_argument("--out", default="")
    an.add_argument("--config", default=str(DEFAULT_CONFIG))
    an.add_argument("--reference", default=None)
    an.add_argument("--n-resamples", type=int, default=None)
    an.add_argument("--all-metrics", action="store_true")
    an.set_defaults(func=cmd_analyze)

    cs = sub.add_parser("check-split", help="verify seed split and scene metadata")
    cs.add_argument("--config", default=str(DEFAULT_CONFIG))
    cs.add_argument("--scenes-root", default=str(DEFAULT_SCENES))
    cs.set_defaults(func=cmd_check_split)

    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
