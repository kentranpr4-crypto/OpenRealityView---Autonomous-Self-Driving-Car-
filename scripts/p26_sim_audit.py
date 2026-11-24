#!/usr/bin/env python
"""P26 simulation audit: validate a generated dataset root against its OWN oracle files, on disk.

Checks every scene, every frame and all rig cameras (the six cameras of the calibration), using only the
dataset files: ``scenes/<id>/calibration.json`` (stored rig), ``frames/<k>/timestamp.json`` (ego pose), and
``frames/<k>/targets/*`` (actors, depth, semantic, instance). It reads the rig YAML only to compare the stored
extrinsics with the nominal mount.

Checks (name -> what it means)
  oracle_bbox_bottom_on_road      vehicle/ego/static actor: centre z - extent_z/2 == 0 (road), actor upright
  dimension_plausible             vehicle full extent within the plausible passenger-car ranges
  ground_depth_on_road_plane      ground-labelled pixels back-project to |z| <= tol (GT depth + stored K + stored pose)
  ground_depth_matches_ray_plane  GT depth == analytic ray/plane depth (within float16 storage precision)
  sky_no_depth                    unlabelled sky pixels carry no depth
  vehicle_px_inside_oracle_box    vehicle-labelled pixels back-project inside their actor's oracle box
  segmentation_inside_projection  instance pixels lie inside the projected oracle box (+2 px)
  vehicle_semantics_match_ids     semantic == vehicle  <=>  instance is a vehicle/ego actor id
  tyre_contact_pixels_present     at least one vehicle-labelled pixel lies below the body sill (z < 0.15 m) per scene
  extrinsics_orthonormal_rh       R^T R = I, det = +1, optical x_right x y_down = z_forward, per camera
  extrinsics_match_rig_yaml       stored extrinsics vs configs/cameras_6.yaml (exact by default; see --rig-tol-*)
  ego_left_is_road_plus           ego +Y is road +d (left) and the ego drives in the right-hand lane (d = -1.75)

Usage (repo root; CPU only)::

    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/p26_sim_audit.py --root runs/p26/sim_audit/new
    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/p26_sim_audit.py --root examples/fixture        # legacy, expect FAIL
    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/p26_sim_audit.py --generate-to runs/p26/sim_audit/new \
        --scenes 1 --frames 5                                                    # export then audit
    add --variation to --generate-to to export a varied scene (vehicle scale/position, lighting, rig jitter)
    add --clearance-range LO HI to --generate-to to draw a per-vehicle body clearance (e.g. 0.12 0.30)

Exit status: 0 = all checks pass, 1 = at least one violation, 2 = usage/load error.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]

# ---- tolerances (documented in docs/P26_SIM_FIDELITY.md) -------------------
TOL_BOTTOM_M = 1e-6          # oracle floats are exact JSON doubles
TOL_GROUND_Z_M = 0.01        # depth stored as float16: error <= 0.03 m at 120 m, * H/d -> < 1 mm on the road
TOL_DEPTH_ABS_M = 0.01       # GT depth vs analytic ray/plane depth
TOL_DEPTH_REL = 0.002
TOL_BOX_M = 0.02             # vehicle pixels vs oracle box: base tolerance (m)
TOL_BOX_REL = 0.002          # + relative part (float16 depth storage, ~1e-3 of range)
SEG_PAD_PX = 2
TYRE_Z_M = 0.15              # a vehicle pixel below this height is tyre/road-contact territory
DIM_RANGE = {"length": (3.8, 5.6), "width": (1.6, 2.2), "height": (1.3, 2.0)}
GROUND_LABELS = (1, 2, 3, 7, 8)  # road, lane, sidewalk, terrain, curb (synthetic.SEM_*)
SEM_VEHICLE = 6
VEHICLE_CLASSES = ("vehicle", "ego_vehicle")
STATIC_CLASSES = ("building", "pole")
MAX_MSG = 12                 # violation messages kept per check


class Audit:
    def __init__(self) -> None:
        self.n = defaultdict(int)        # samples per check
        self.bad = defaultdict(int)      # violating samples per check
        self.worst = defaultdict(float)  # worst value per check (for the report)
        self.msgs = defaultdict(list)

    def sample(self, check: str, n: int = 1) -> None:
        self.n[check] += int(n)

    def fail(self, check: str, msg: str, n: int = 1) -> None:
        self.bad[check] += int(n)
        if len(self.msgs[check]) < MAX_MSG:
            self.msgs[check].append(msg)

    def track(self, check: str, value: float) -> None:
        if not math.isfinite(value):
            value = float("inf")
        self.worst[check] = max(self.worst[check], float(value))

    @property
    def ok(self) -> bool:
        return not any(self.bad.values())


def _project(P_world, Twc, K):
    Pc = (np.c_[P_world, np.ones(len(P_world))] @ np.linalg.inv(Twc).T)[:, :3]
    z = Pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.stack([K[0, 0] * Pc[:, 0] / z + K[0, 2], K[1, 1] * Pc[:, 1] / z + K[1, 2]], axis=-1)
    return uv, z


def _backproject(uv, depth, K, Twc):
    x = (uv[:, 0] - K[0, 2]) / K[0, 0] * depth
    y = (uv[:, 1] - K[1, 2]) / K[1, 1] * depth
    pc = np.stack([x, y, depth, np.ones_like(depth)], axis=-1)
    return (pc @ Twc.T)[:, :3]


def _rot_angle_deg(R1, R2):
    c = (np.trace(R1.T @ R2) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _load_nominal_rig(rig_yaml: Path):
    from openrealityview.geometry.calibration import load_rig

    return load_rig(rig_yaml)


def _road_radius(town: str):
    if town.startswith("synthetic_straight"):
        return None
    m = re.search(r"_r(\d+(?:\.\d+)?)", town)
    return float(m.group(1)) if m else 300.0


def audit_scene(scene_dir: Path, audit: Audit, rig_yaml: Path, rig_tol_m: float, rig_tol_deg: float,
                max_depth_m: float, frames_limit=None) -> dict:
    from openrealityview.datasets.oracle_loader import OracleTargetLoader
    from openrealityview.datasets.replay import ReplayInferenceLoader
    from openrealityview.datasets.schema import SceneMetadata

    meta = SceneMetadata.model_validate_json((scene_dir / "metadata.json").read_text(encoding="utf-8"))
    rloader = ReplayInferenceLoader(scene_dir)
    oloader = OracleTargetLoader(scene_dir)
    fids = oloader.frame_ids()
    if frames_limit is not None:
        fids = fids[:frames_limit]
    nominal = _load_nominal_rig(rig_yaml)
    tag = scene_dir.name
    road_R = _road_radius(meta.town)
    from openrealityview.datasets.synthetic import RoadGeometry
    road = RoadGeometry(road_R)

    # ---- extrinsics (per scene; the stored rig is the same for every frame) ----
    inf0 = rloader[0] if len(rloader) else None
    if inf0 is not None:
        for name, cam in inf0.rig.cameras.items():
            T = cam.T_ego_camera.matrix()
            R, t = T[:3, :3], T[:3, 3]
            audit.sample("extrinsics_orthonormal_rh")
            ortho = float(np.max(np.abs(R.T @ R - np.eye(3))))
            audit.track("extrinsics_orthonormal_rh", ortho)
            if ortho > 1e-9 or abs(np.linalg.det(R) - 1.0) > 1e-9:
                audit.fail("extrinsics_orthonormal_rh", f"{tag} {name}: not a proper rotation (orth {ortho:.2e})")
            if not np.allclose(np.cross(R[:, 0], R[:, 1]), R[:, 2], atol=1e-9):
                audit.fail("extrinsics_orthonormal_rh", f"{tag} {name}: optical frame not right-handed")
            if name not in nominal:
                audit.fail("extrinsics_match_rig_yaml", f"{tag} {name}: camera not in {rig_yaml.name}")
                continue
            T0 = nominal[name].T_ego_cam
            dt = float(np.max(np.abs(t - T0[:3, 3])))
            da = _rot_angle_deg(T0[:3, :3], R)
            audit.sample("extrinsics_match_rig_yaml")
            audit.track("extrinsics_match_rig_yaml", dt / max(rig_tol_m, 1e-12) if rig_tol_m > 0 else dt)
            if dt > rig_tol_m or da > rig_tol_deg:
                audit.fail("extrinsics_match_rig_yaml",
                           f"{tag} {name}: translation off by {dt:.4f} m, rotation by {da:.4f} deg "
                           f"(tol {rig_tol_m} m / {rig_tol_deg} deg)")

    info = {"scene": tag, "frames": len(fids), "cameras": len(rloader.rig.cameras), "town": meta.town,
            "vehicle_px_below_sill": 0, "vehicle_px_total": 0}
    for fi in fids:
        inf = rloader.frame_by_id(fi)
        ora = oloader.load(fi)
        T_we = inf.ego.T_world_ego.matrix()
        veh_ids = [a.actor_id for a in ora.actors if a.class_name in VEHICLE_CLASSES]
        tag_f = f"{tag} frame {fi}"

        # ---- oracle actors ----
        for a in ora.actors:
            T = a.T_world_actor.matrix()
            if a.class_name in VEHICLE_CLASSES + STATIC_CLASSES:
                audit.sample("oracle_bbox_bottom_on_road")
                bottom = T[2, 3] - a.extent_m[2] / 2.0
                audit.track("oracle_bbox_bottom_on_road", abs(bottom))
                if abs(bottom) > TOL_BOTTOM_M:
                    audit.fail("oracle_bbox_bottom_on_road",
                               f"{tag_f} {a.class_name} {a.actor_id}: bbox bottom z={bottom:.4f} (road is 0)")
                upright = abs(T[2, 2] - 1.0) < 1e-9 and abs(T[2, 0]) < 1e-9 and abs(T[2, 1]) < 1e-9
                audit.sample("oracle_bbox_bottom_on_road")
                if not upright:
                    audit.fail("oracle_bbox_bottom_on_road", f"{tag_f} {a.class_name} {a.actor_id}: not upright")
            if a.class_name in VEHICLE_CLASSES:
                L, W, H = a.extent_m
                audit.sample("dimension_plausible")
                for val, key in ((L, "length"), (W, "width"), (H, "height")):
                    lo, hi = DIM_RANGE[key]
                    audit.track("dimension_plausible", 0.0 if lo <= val <= hi else 1.0)
                if not (DIM_RANGE["length"][0] <= L <= DIM_RANGE["length"][1]
                        and DIM_RANGE["width"][0] <= W <= DIM_RANGE["width"][1]
                        and DIM_RANGE["height"][0] <= H <= DIM_RANGE["height"][1]):
                    audit.fail("dimension_plausible", f"{tag_f} actor {a.actor_id}: extent {a.extent_m}")

        # ---- ego handedness (once per frame) ----
        audit.sample("ego_left_is_road_plus")
        R_e = T_we[:3, :3]
        p0 = T_we[:2, 3]
        p1 = p0 + R_e[:2, 1]
        _, d0 = road.to_road(p0[0], p0[1])
        _, d1 = road.to_road(p1[0], p1[1])
        if float(d1 - d0) <= 0.9:
            audit.fail("ego_left_is_road_plus", f"{tag_f}: ego +Y is not road +d")
        if abs(float(d0) - (-1.75)) > 0.2:
            audit.fail("ego_left_is_road_plus", f"{tag_f}: ego lateral d={float(d0):.2f} (expected right lane -1.75)")

        # ---- per-camera pixel checks ----
        for name, cam in inf.rig.cameras.items():
            K = cam.intrinsics.K()
            Twc = T_we @ cam.T_ego_camera.matrix()
            sem, ins = ora.semantic[name], ora.instance[name]
            dep = ora.depth[name].astype(float)
            H, W = sem.shape
            vv, uu = np.mgrid[0:H, 0:W]
            uu = uu.astype(float)
            vv = vv.astype(float)

            # sky has no depth
            sky = (sem == 0) & (ins == 0)
            audit.sample("sky_no_depth", int(sky.sum()))
            n_bad = int(np.sum(np.isfinite(dep[sky])))
            if n_bad:
                audit.fail("sky_no_depth", f"{tag_f} {name}: {n_bad} sky px with depth", n_bad)

            # ground: back-projection and ray/plane depth
            dc = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)], -1)
            dw = dc @ Twc[:3, :3].T
            with np.errstate(divide="ignore", invalid="ignore"):
                t_plane = np.where(dw[..., 2] < -1e-9, -Twc[2, 3] / dw[..., 2], np.nan)
            ground = np.isin(sem, GROUND_LABELS) & (ins == 0)
            fin = ground & np.isfinite(dep)
            audit.sample("ground_depth_on_road_plane", int(fin.sum()))
            if fin.any():
                P = _backproject(np.stack([uu[fin], vv[fin]], -1), dep[fin], K, Twc)
                zmax = float(np.max(np.abs(P[:, 2])))
                audit.track("ground_depth_on_road_plane", zmax / TOL_GROUND_Z_M)
                nbad = int(np.sum(np.abs(P[:, 2]) > TOL_GROUND_Z_M))
                if nbad:
                    audit.fail("ground_depth_on_road_plane",
                               f"{tag_f} {name}: {nbad} ground px back-project to |z| > {TOL_GROUND_Z_M} m "
                               f"(max {zmax:.3f} m)", nbad)
                err = np.abs(dep[fin] - t_plane[fin])
                audit.sample("ground_depth_matches_ray_plane", int(fin.sum()))
                audit.track("ground_depth_matches_ray_plane", float(np.max(err / (TOL_DEPTH_ABS_M + TOL_DEPTH_REL * t_plane[fin]))))
                nbad = int(np.sum(err > TOL_DEPTH_ABS_M + TOL_DEPTH_REL * t_plane[fin]))
                if nbad:
                    audit.fail("ground_depth_matches_ray_plane",
                               f"{tag_f} {name}: {nbad} ground px depth != ray/plane depth (max err {err.max():.3f} m)",
                               nbad)
            nan_ground = ground & ~np.isfinite(dep)
            if nan_ground.any():
                bad = int(np.sum(~(t_plane[nan_ground] > max_depth_m - 0.2)))
                audit.sample("ground_depth_matches_ray_plane", int(nan_ground.sum()))
                if bad:
                    audit.fail("ground_depth_matches_ray_plane",
                               f"{tag_f} {name}: {bad} ground px without depth inside max_depth", bad)

            # vehicle pixels: inside oracle box, segmentation vs projection, semantics vs ids
            vmask = np.isin(sem, [SEM_VEHICLE])
            audit.sample("vehicle_semantics_match_ids", int(vmask.sum() + np.isin(ins, veh_ids).sum()))
            mism = int(np.sum(vmask != np.isin(ins, veh_ids)))
            if mism:
                audit.fail("vehicle_semantics_match_ids", f"{tag_f} {name}: {mism} px semantic/instance mismatch", mism)
            tyre_px = vmask & np.isfinite(dep)
            if tyre_px.any():
                vs, us = np.nonzero(tyre_px)
                Pv = _backproject(np.stack([us, vs], -1).astype(float), dep[vs, us], K, Twc)
                info["vehicle_px_total"] += int(tyre_px.sum())
                info["vehicle_px_below_sill"] += int(np.sum(Pv[:, 2] < TYRE_Z_M))
            for a in ora.actors:
                if a.class_name != "vehicle":
                    continue  # the ego body is not rendered in its own rig cameras
                Ta = a.T_world_actor.matrix()
                half = np.asarray(a.extent_m) / 2.0
                m = (ins == a.actor_id) & np.isfinite(dep)
                if m.any():
                    vs, us = np.nonzero(m)
                    P = _backproject(np.stack([us, vs], -1).astype(float), dep[vs, us], K, Twc)
                    local = (np.c_[P, np.ones(len(P))] @ np.linalg.inv(Ta).T)[:, :3]
                    excess = np.max(np.abs(local) - half, axis=1)
                    tol_px = TOL_BOX_M + TOL_BOX_REL * dep[vs, us]  # float16 depth: error grows with range
                    audit.sample("vehicle_px_inside_oracle_box", len(P))
                    audit.track("vehicle_px_inside_oracle_box", float(np.max(excess / tol_px)))
                    nbad = int(np.sum(excess > tol_px))
                    if nbad:
                        audit.fail("vehicle_px_inside_oracle_box",
                                   f"{tag_f} {name} actor {a.actor_id}: {nbad} px outside oracle box "
                                   f"(max {float(np.max(excess)):.3f} m)", nbad)
                corners = (np.c_[np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
                                 * half[None, :], np.ones(8)] @ Ta.T)[:, :3]
                uv, z = _project(corners, Twc, K)
                if np.all(z > 0.1) and m.any():
                    ii = ins == a.actor_id
                    vs, us = np.nonzero(ii)
                    u0, u1 = uv[:, 0].min() - SEG_PAD_PX, uv[:, 0].max() + SEG_PAD_PX
                    v0, v1 = uv[:, 1].min() - SEG_PAD_PX, uv[:, 1].max() + SEG_PAD_PX
                    out = ~((us >= u0) & (us <= u1) & (vs >= v0) & (vs <= v1))
                    audit.sample("segmentation_inside_projection", int(ii.sum()))
                    if out.any():
                        audit.fail("segmentation_inside_projection",
                                   f"{tag_f} {name} actor {a.actor_id}: {int(out.sum())} px outside projected box",
                                   int(out.sum()))

    # per-scene tyre presence (a vehicle must show its tyres below the sill in at least one view)
    audit.sample("tyre_contact_pixels_present")
    if info["vehicle_px_below_sill"] == 0:
        audit.fail("tyre_contact_pixels_present",
                   f"{tag}: no vehicle pixel below {TYRE_Z_M} m in {len(fids)} frames (no wheels visible)")
    info["vehicle_px_below_sill_fraction"] = (
        info["vehicle_px_below_sill"] / info["vehicle_px_total"] if info["vehicle_px_total"] else 0.0)
    return info


def _find_scenes(root: Path):
    if (root / "metadata.json").is_file():
        return [root]
    scenes_dir = root / "scenes"
    if not scenes_dir.is_dir():
        raise SystemExit(f"no scenes/ under {root}")
    return sorted(p for p in scenes_dir.iterdir() if (p / "metadata.json").is_file())


def generate(out: Path, n_scenes: int, n_frames: int, seed: int, variation: bool, log, clearance_range=None) -> None:
    from openrealityview.datasets.export import DatasetWriter, write_scene_from_simulator
    from openrealityview.datasets.synthetic import SyntheticConfig, SyntheticSimulator, default_paths, make_rig
    from openrealityview.datasets.validate import validate_target
    from openrealityview.geometry import BevGridSpec
    import openrealityview

    paths = default_paths()
    base = SyntheticConfig.from_yaml(paths["synthetic"])
    rig = make_rig(paths["rig"])
    bev = BevGridSpec.from_yaml(paths["bev"])
    var = dict(
        vehicle_scale_range=(0.9, 1.1), vehicle_s_jitter_m=3.0, vehicle_lateral_jitter_m=0.5,
        sun_azimuth_jitter_deg=10.0, ambient_scale_range=(0.8, 1.2), diffuse_scale_range=(0.8, 1.2),
        rig_rotation_jitter_deg=2.0, rig_translation_jitter_m=0.05,
    ) if variation else {}
    if clearance_range is not None:
        var["vehicle_clearance_range_m"] = (float(clearance_range[0]), float(clearance_range[1]))
    writer = DatasetWriter(out, "p26_sim_audit", bev, jpeg_quality=base.jpeg_quality)
    log(f"[generate] package={openrealityview.__file__} out={out} scenes={n_scenes} frames={n_frames} "
        f"variation={variation} clearance_range={var.get('vehicle_clearance_range_m')}")
    records = []
    for k in range(n_scenes):
        cfg = replace(base, seed=seed + k, n_frames=n_frames, **var)
        sim = SyntheticSimulator(cfg, rig=rig, bev=bev)
        stats = write_scene_from_simulator(writer, sim, f"scene_{k:04d}", "val")
        records.append({"scene_id": f"scene_{k:04d}", "seed": cfg.seed, "n_frames": stats.n_frames,
                        "variation": sim.variation_record() if hasattr(sim, "variation_record") else None})
        log(f"[generate] scene_{k:04d} seed={cfg.seed} frames={stats.n_frames} "
            f"{stats.per_frame_s:.2f}s/frame")
    (out / "P26_GENERATION.json").write_text(json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest = writer.finalize()
    rep = validate_target(out)
    log(rep.to_text())
    log(f"[generate] manifest={manifest} validate_ok={rep.ok}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help="dataset root (contains scenes/) or a single scene directory")
    ap.add_argument("--generate-to", help="export a fresh dataset here with the CURRENT generator, then audit it")
    ap.add_argument("--scenes", type=int, default=1)
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--variation", action="store_true", help="with --generate-to: enable the P26 variation params")
    ap.add_argument("--clearance-range", nargs=2, type=float, metavar=("LO", "HI"), default=None,
                    help="with --generate-to: per-vehicle body clearance range (m), e.g. 0.12 0.30")
    ap.add_argument("--rig-yaml", default=str(REPO / "configs" / "cameras_6.yaml"))
    ap.add_argument("--rig-tol-m", type=float, default=1e-6, help="allowed extrinsic translation deviation vs YAML")
    ap.add_argument("--rig-tol-deg", type=float, default=1e-6, help="allowed extrinsic rotation deviation vs YAML")
    ap.add_argument("--max-depth-m", type=float, default=120.0)
    ap.add_argument("--frames-limit", type=int, default=None, help="audit only the first N frames per scene")
    ap.add_argument("--json", help="also write the summary as JSON to this path")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    if args.generate_to:
        out = Path(args.generate_to)
        generate(out, args.scenes, args.frames, args.seed, args.variation, print, args.clearance_range)
        root = out
    elif args.root:
        root = Path(args.root)
    else:
        ap.error("give --root or --generate-to")
        return 2
    try:
        scenes = _find_scenes(root)
    except SystemExit as exc:
        print(f"[p26_sim_audit] ERROR {exc}", file=sys.stderr)
        return 2
    if not scenes:
        print(f"[p26_sim_audit] ERROR no scenes under {root}", file=sys.stderr)
        return 2

    import openrealityview

    print(f"[p26_sim_audit] root={root} package={openrealityview.__file__} scenes={len(scenes)}", flush=True)
    audit = Audit()
    infos = []
    for sc in scenes:
        try:
            info = audit_scene(sc, audit, Path(args.rig_yaml), args.rig_tol_m, args.rig_tol_deg,
                               args.max_depth_m, args.frames_limit)
        except Exception as exc:  # load failure is a usage/data error, not a physics result
            print(f"[p26_sim_audit] ERROR scene {sc}: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        infos.append(info)
        print(f"[p26_sim_audit] scene {info['scene']}: frames={info['frames']} cameras={info['cameras']} "
              f"town={info['town']} vehicle_px={info['vehicle_px_total']} "
              f"below_sill={info['vehicle_px_below_sill']} ({100 * info['vehicle_px_below_sill_fraction']:.2f}%)",
              flush=True)

    print("")
    print(f"{'check':34s} {'samples':>10s} {'violations':>11s}  status  worst")
    for name in sorted(set(list(audit.n) + list(audit.bad) + list(audit.worst))):
        status = "FAIL" if audit.bad.get(name, 0) else ("PASS" if audit.n.get(name, 0) else "NOT_RUN")
        worst = audit.worst.get(name)
        print(f"{name:34s} {audit.n.get(name, 0):>10d} {audit.bad.get(name, 0):>11d}  {status:6s}  "
              f"{'' if worst is None else f'{worst:.4g}'}")
    for name, msgs in audit.msgs.items():
        for m in msgs:
            print(f"  [{name}] {m}")
    verdict = "PASS" if audit.ok else "FAIL"
    print(f"\n[p26_sim_audit] VERDICT {verdict}  scenes={len(scenes)}  elapsed={time.perf_counter() - t0:.1f}s")
    if args.json:
        Path(args.json).write_text(json.dumps({
            "root": str(root), "verdict": verdict, "scenes": infos,
            "checks": {k: {"samples": audit.n.get(k, 0), "violations": audit.bad.get(k, 0),
                           "worst": audit.worst.get(k)} for k in sorted(set(list(audit.n) + list(audit.bad)))},
        }, indent=2) + "\n", encoding="utf-8")
    return 0 if audit.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
