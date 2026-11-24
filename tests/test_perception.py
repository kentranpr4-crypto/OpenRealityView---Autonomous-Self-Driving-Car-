"""Perception (CAMERA_GEOMETRY) tests.

Unit tests (always run):
  * output contract (layer names, shapes, dtypes, depth semantics, causal bookkeeping);
  * stixel depth semantics (contact depth, gap bridging, sky stop);
  * ground-plane landmark round trip: pixel -> ground point -> pixel error < 1 px (AC04);
  * ORACLE depth ablation is labelled ORACLE_DEBUG / ORACLE_DEPTH_ABLATION.

Evaluation tests (use the fixture's oracle files ONLY to measure the camera-only output; the oracle is
never fed into the pipeline):
  * estimated depth vs oracle depth on ground and obstacle pixels;
  * drivable BEV IoU vs the oracle drivable channel;
  * parked vehicles accumulate static occupancy, moving vehicles do not;
  * dynamic tracks and their velocity sign against the oracle moving actors;
  * process() latency (reported, loosely asserted).

Thresholds are set from the measured values (see the printed numbers) with margin.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from openrealityview.geometry import BevGridSpec, load_rig
from openrealityview.geometry.frames import invert, transform_points
from openrealityview.geometry.ipm import ground_points_from_pixels
from openrealityview.geometry.projection import pixel_grid, project
from openrealityview.perception.contracts import BEV_LAYERS, CONTRACT_VERSION
from openrealityview.perception.depth import stixel_depth, stixel_runs
from openrealityview.perception.segmentation import LABEL_OBSTACLE, LABEL_OTHER_GROUND, LABEL_ROAD, LABEL_SKY, LABEL_UNKNOWN

REPO = Path(__file__).resolve().parents[1]
FIXTURE_SCENE = REPO / "examples" / "fixture" / "scenes" / "scene_0000"
SPEC = BevGridSpec.from_yaml(REPO / "configs" / "bev.yaml")

GROUND_CLASSES = (1, 2, 3, 7, 8)     # road, lane, sidewalk, terrain, curb (oracle semantic ids)
OBSTACLE_CLASSES = (4, 5, 6)         # building, pole, vehicle
SEMANTIC_NAME = {4: "building", 5: "pole", 6: "vehicle"}


# ---------------------------------------------------------------- shared fixture run (module scope)

@pytest.fixture(scope="module")
def fixture_run():
    """Run the camera-only pipeline over the first 16 fixture frames once (module scope)."""
    if not FIXTURE_SCENE.is_dir():
        pytest.skip("fixture scene missing")
    from openrealityview.datasets.replay import ReplayInferenceLoader
    from openrealityview.perception.pipeline import CameraGeometryPipeline

    loader = ReplayInferenceLoader(FIXTURE_SCENE)
    pipe = CameraGeometryPipeline.from_frame_rig(loader[0], SPEC)
    outs, lat = [], []
    for i in range(16):
        t0 = time.perf_counter()
        outs.append(pipe.process(loader[i]))
        lat.append((time.perf_counter() - t0) * 1000.0)
    return {"outs": outs, "lat": lat, "loader": loader}


def _semantic(frame_id: int, cam: str) -> np.ndarray:
    import cv2
    return cv2.imread(str(FIXTURE_SCENE / "frames" / f"{frame_id:06d}" / "targets" / "semantic" / f"{cam}.png"),
                      cv2.IMREAD_UNCHANGED)


def _oracle_depth(frame_id: int, cam: str) -> np.ndarray:
    return np.load(FIXTURE_SCENE / "frames" / f"{frame_id:06d}" / "targets" / "depth" / f"{cam}.npz")["depth"].astype(np.float32)


def _actors(frame_id: int):
    return json.loads((FIXTURE_SCENE / "frames" / f"{frame_id:06d}" / "targets" / "actors.json").read_text())


def _footprint(centre_world, T_we, ext=(4.6, 1.9)):
    pe = transform_points(invert(T_we), np.asarray(centre_world, float)[None])[0]
    C = SPEC.centers()
    return (np.abs(C[..., 0] - pe[0]) <= ext[0] / 2) & (np.abs(C[..., 1] - pe[1]) <= ext[1] / 2)


# ---------------------------------------------------------------- unit: contract

def test_output_contract_shapes_and_semantics(fixture_run):
    o = fixture_run["outs"][3]
    H, W = SPEC.shape
    assert o.contract_version == CONTRACT_VERSION
    assert o.mode == "CAMERA_GEOMETRY"
    assert o.depth_source == "ground_contact_estimator"
    assert set(o.bev.keys()) == set(BEV_LAYERS.keys())
    for k, v in o.bev.items():
        assert v.shape == (H, W), k
    assert o.bev["visibility"].dtype == bool and o.bev["unknown"].dtype == bool
    assert o.bev["source_cameras"].dtype == np.uint8
    for k in ("drivable", "static_occupancy", "dynamic_occupancy", "confidence"):
        assert o.bev[k].dtype == np.float32
        assert np.all((o.bev[k] >= 0) & (o.bev[k] <= 1)), k
    # unknown is exactly "age is infinite"; never observed cells carry no evidence
    assert np.array_equal(o.bev["unknown"], ~np.isfinite(o.bev["age_ms"]))
    assert np.all(o.bev["static_occupancy"][o.bev["unknown"]] == 0)
    for cam, d in o.depth.items():
        assert d.shape == (360, 640) and d.dtype == np.float32
        fin = np.isfinite(d)
        assert np.all(d[fin] > 0)
    pts = o.points
    assert pts.points_ego.shape[0] == pts.colors.shape[0] == pts.kind.shape[0] > 0
    assert set(np.unique(pts.kind)) <= {0, 1, 2}
    assert np.all(np.isfinite(pts.points_ego))
    assert "FLAT_ROAD_ASSUMPTION" in " ".join(o.notes)


def test_stixel_contact_depth_and_gap_bridging():
    """Synthetic label map: a 3-column obstacle standing on ground at a known depth."""
    H, W = 60, 8
    labels = np.full((H, W), LABEL_UNKNOWN, np.uint8)
    labels[:, :] = LABEL_OTHER_GROUND
    gd = np.full((H, W), 12.0, np.float32)          # ground depth 12 m everywhere below
    gd[:40, :] = 30.0                                # far-away ground above row 40 (must not be used)
    # column 3: obstacle rows 20..44 with a 4-row window gap at rows 30..33 (must be bridged)
    labels[20:45, 3] = LABEL_OBSTACLE
    labels[30:34, 3] = LABEL_UNKNOWN
    # column 5: obstacle rows 25..44 then sky above row 25 (stop at sky, depth only inside)
    labels[25:45, 5] = LABEL_OBSTACLE
    labels[:25, 5] = LABEL_SKY
    depth = stixel_depth(labels, gd, max_range_m=50.0)
    assert np.all(depth[20:45, 3] == 12.0)          # contact is the bottom obstacle pixel (row 44, depth 12)
    assert np.all(depth[25:45, 5] == 12.0)
    assert np.all(np.isnan(depth[:25, 5]))           # sky is unknown
    run, contact = stixel_runs(labels, gd)
    assert run[20:45, 3].all() and not run[:20, 3].any()
    assert contact[3] == 12.0


def test_stixel_run_stops_at_long_non_obstacle_stretch():
    H, W = 40, 2
    labels = np.full((H, W), LABEL_ROAD, np.uint8)
    labels[10:30, 0] = LABEL_OBSTACLE
    labels[0:10, 0] = LABEL_ROAD           # 10 rows of road above the object: longer than the gap limit
    gd = np.full((H, W), 8.0, np.float32)
    run, _ = stixel_runs(labels, gd, max_gap_rows=4)
    assert run[10:30, 0].all() and not run[:10, 0].any()


def test_ground_landmark_round_trip_below_one_pixel():
    """AC04: a ground pixel lifted to the flat-road plane and projected back lands on the same pixel."""
    rig = load_rig(REPO / "configs" / "cameras_6.yaml")
    worst = 0.0
    for cam in rig:
        uv = pixel_grid(cam.width, cam.height).reshape(-1, 2)
        sel = uv[::997]
        hits = ground_points_from_pixels(sel, cam.K, cam.T_ego_cam, ground_z=0.0, min_range_m=1.0, max_range_m=50.0)
        ok = hits.valid
        assert ok.sum() > 10
        pc = transform_points(invert(cam.T_ego_cam), hits.points[ok])
        back = project(pc, cam.K, image_size=(cam.width, cam.height))
        err = np.linalg.norm(back.uv - sel[ok], axis=1)
        worst = max(worst, float(err.max()))
    assert worst < 1.0, worst


def test_oracle_ablation_is_labelled_and_reproduces_oracle_depth(fixture_run):
    from openrealityview.perception.oracle_ablation import OracleDepthEstimator
    from openrealityview.perception.pipeline import CameraGeometryPipeline

    loader = fixture_run["loader"]
    est = OracleDepthEstimator(scene_dir=FIXTURE_SCENE)
    pipe = CameraGeometryPipeline.from_frame_rig(loader[0], SPEC, depth_estimator=est)
    assert pipe.mode == "ORACLE_DEBUG"
    o = pipe.process(loader[1])
    assert o.mode == "ORACLE_DEBUG"
    assert o.depth_source == "ORACLE_DEPTH_ABLATION"
    assert any("ORACLE_DEBUG" in n for n in o.notes)
    d = o.depth["front"]
    ref = _oracle_depth(1, "front")
    both = np.isfinite(d) & np.isfinite(ref)
    assert both.sum() > 1000
    assert np.allclose(d[both], ref[both], rtol=1e-3)


# ---------------------------------------------------------------- evaluation (oracle, measurement only)

def test_depth_quality_against_oracle_on_fixture(fixture_run):
    outs = fixture_run["outs"][:6]
    g_err, o_err = [], []
    per_class = {c: [] for c in OBSTACLE_CLASSES}
    for o in outs:
        ref_all = {cam: _oracle_depth(o.frame_id, cam) for cam in o.depth}
        for cam, d in o.depth.items():
            sem = _semantic(o.frame_id, cam)
            ref = ref_all[cam]
            ok = np.isfinite(ref) & (ref <= 50.0) & np.isfinite(d)
            g = ok & np.isin(sem, GROUND_CLASSES)
            ob = ok & np.isin(sem, OBSTACLE_CLASSES)
            g_err.append(np.abs(d[g] - ref[g]) / ref[g])
            o_err.append(np.abs(d[ob] - ref[ob]) / ref[ob])
            for c in OBSTACLE_CLASSES:
                m = ok & (sem == c)
                if m.any():
                    per_class[c].append(np.abs(d[m] - ref[m]) / ref[m])
    g_err = np.concatenate(g_err)
    o_err = np.concatenate(o_err)
    g_med, o_med = float(np.median(g_err)), float(np.median(o_err))
    print(f"\nDEPTH_ABSREL ground median={g_med:.4f} (n={g_err.size}); obstacle median={o_med:.4f} (n={o_err.size})")
    for c, v in per_class.items():
        if v:
            print(f"  {SEMANTIC_NAME[c]:9s} median={float(np.median(np.concatenate(v))):.4f}")
    assert g_med < 0.10, g_med
    assert o_med < 0.35, o_med


def test_bev_drivable_iou_against_oracle_on_fixture(fixture_run):
    from openrealityview.training.metrics import bev_iou

    ious = []
    for o in fixture_run["outs"][:6]:
        from openrealityview.datasets.oracle_loader import OracleTargetLoader
        occ = OracleTargetLoader(FIXTURE_SCENE).load(o.frame_id).occupancy
        drv_or = occ[1].astype(bool)
        known = ~o.bev["unknown"] & o.bev["visibility"]
        pred = o.bev["drivable"] > 0.5
        ious.append(bev_iou(pred, drv_or, valid=known))
    miou = float(np.nanmean(ious))
    print(f"\nBEV_DRIVABLE_IOU (observed cells, frames 0-5) mean={miou:.3f} per-frame={[round(x, 3) for x in ious]}")
    assert miou > 0.6, miou


def test_parked_vehicle_accumulates_static_and_moving_vehicles_do_not(fixture_run):
    outs = fixture_run["outs"]
    parked_max, moving_hi = [], []
    for o in outs[7:13]:
        for a in _actors(o.frame_id):
            if a["class_name"] != "vehicle":
                continue
            pw = np.array(a["T_world_actor"]["T"])[:3, 3]
            m = _footprint(pw, o.T_world_ego)
            if not m.any():
                continue
            st = o.bev["static_occupancy"][m]
            if a["is_dynamic"]:
                moving_hi.append(float(np.mean(st > 0.5)))
            else:
                parked_max.append(float(st.max()))
    print(f"\nSTATIC_EVIDENCE parked-vehicle footprint max median={np.median(parked_max):.3f} (n={len(parked_max)}); "
          f"moving-vehicle footprint fraction >0.5 median={np.median(moving_hi) if moving_hi else float('nan'):.3f} (n={len(moving_hi)})")
    assert len(parked_max) >= 3
    assert float(np.median(parked_max)) > 0.5
    assert float(np.mean(moving_hi)) < 0.05 if moving_hi else True


def test_moving_vehicle_past_positions_leave_no_static_trail(fixture_run):
    """Ghost test on the fixture: the static map at a moving vehicle's previous footprints stays low."""
    outs = fixture_run["outs"]
    worst_fracs = []
    for k in range(6, 12):
        o = outs[k]
        T_now = o.T_world_ego
        for j in range(max(0, k - 3), k):
            for a in _actors(outs[j].frame_id):
                if a["class_name"] != "vehicle" or not a["is_dynamic"]:
                    continue
                pw = np.array(a["T_world_actor"]["T"])[:3, 3]
                m = _footprint(pw, T_now)
                if not m.any():
                    continue
                # keep only past footprints that are not covered by the vehicle's current footprint
                cur = [b for b in _actors(o.frame_id) if b["class_name"] == "vehicle" and b["is_dynamic"]]
                if any(np.linalg.norm(np.array(b["T_world_actor"]["T"])[:3, 3] - pw) < 1.0 for b in cur):
                    continue
                worst_fracs.append(float(np.mean(o.bev["static_occupancy"][m] > 0.5)))
    print(f"\nGHOST_FRACTION past moving-vehicle footprints with static>0.5: median={np.median(worst_fracs) if worst_fracs else float('nan'):.3f} (n={len(worst_fracs)})")
    assert len(worst_fracs) > 0
    assert float(np.median(worst_fracs)) < 0.05


def _actor_xy_ego(actor, T_we):
    pw = np.array(actor["T_world_actor"]["T"])[:3, 3]
    return transform_points(invert(T_we), pw[None])[0][:2]


def test_dynamic_track_precision_recall_and_static_structures(fixture_run):
    """Evaluation only (oracle actors): dynamic-track precision/recall and false dynamic tracks per frame.

    precision: dynamic tracks within 4 m (ego frame) of an oracle MOVING vehicle centre;
    recall: moving vehicles within the 16 m velocity-validity range that have a dynamic track within 4 m;
    static: no dynamic track may sit on an oracle building / pole / parked vehicle.
    """
    outs = fixture_run["outs"]
    TP = FP = 0
    fp_per_frame = []
    mov_tot = mov_hit = 0
    mov_tot_25 = mov_hit_25 = 0
    static_hits = static_tot = 0
    for o in outs:
        acts = _actors(o.frame_id)
        T_we = o.T_world_ego
        dyn = [t for t in o.tracks if t.is_dynamic]
        movers, statics = [], []
        for a in acts:
            if a["class_name"] == "vehicle" and a["is_dynamic"]:
                movers.append(_actor_xy_ego(a, T_we))
            elif a["class_name"] in ("building", "pole", "vehicle"):
                statics.append(_actor_xy_ego(a, T_we))
        fp = 0
        for t in dyn:
            c = np.array(t.center_ego[:2])
            d = min([np.linalg.norm(c - m) for m in movers], default=np.inf)
            if d <= 4.0:
                TP += 1
            else:
                FP += 1
                fp += 1
        fp_per_frame.append(fp)
        for m in movers:
            r = float(np.hypot(*m))
            if abs(m[0]) <= 30 and abs(m[1]) <= 20 and r <= 16.0:
                mov_tot += 1
                mov_hit += int(any(np.linalg.norm(np.array(t.center_ego[:2]) - m) <= 4.0 for t in dyn))
            if abs(m[0]) <= 30 and abs(m[1]) <= 20 and r <= 25.0:
                mov_tot_25 += 1
                mov_hit_25 += int(any(np.linalg.norm(np.array(t.center_ego[:2]) - m) <= 4.0 for t in dyn))
        for s_xy in statics:
            static_tot += 1
            static_hits += int(any(np.linalg.norm(np.array(t.center_ego[:2]) - s_xy) <= 4.0 for t in dyn))
    precision = TP / max(TP + FP, 1)
    fp_med = float(np.median(fp_per_frame))
    recall = mov_hit / max(mov_tot, 1)
    print(f"\nDYNAMIC_TRACKS precision={precision:.3f} (TP={TP}, FP={FP}); false dynamic per frame median={fp_med:.1f} "
          f"max={max(fp_per_frame)}; recall<=16m={recall:.3f} ({mov_hit}/{mov_tot}); recall<=25m={mov_hit_25 / max(mov_tot_25, 1):.3f} "
          f"({mov_hit_25}/{mov_tot_25}); static structures flagged dynamic={static_hits}/{static_tot}")
    assert precision >= 0.6, precision
    assert fp_med <= 3, fp_med
    assert static_hits == 0, static_hits
    # at least one real moving vehicle is detected inside the validity range
    assert mov_hit >= 1


def test_dynamic_track_velocity_sign_is_consistent_with_actors(fixture_run):
    outs = fixture_run["outs"]
    agree = []
    for i in range(1, len(outs) - 1):
        o = outs[i]
        Tew = invert(o.T_world_ego)
        prev = [a for a in _actors(i - 1) if a["class_name"] == "vehicle"]
        nxt = [a for a in _actors(i + 1) if a["class_name"] == "vehicle"]
        for a in _actors(i):
            if a["class_name"] != "vehicle" or not a["is_dynamic"] or not prev or not nxt:
                continue
            pw = np.array(a["T_world_actor"]["T"])[:3, 3]
            pp = min(prev, key=lambda b: np.linalg.norm(np.array(b["T_world_actor"]["T"])[:3, 3] - pw))
            pn = min(nxt, key=lambda b: np.linalg.norm(np.array(b["T_world_actor"]["T"])[:3, 3] - pw))
            v_w = (np.array(pn["T_world_actor"]["T"])[:3, 3] - np.array(pp["T_world_actor"]["T"])[:3, 3]) / 0.2
            v_e = Tew[:2, :2] @ v_w[:2]
            if np.hypot(*v_e) < 3.0:
                continue
            pe = transform_points(Tew, pw[None])[0]
            for t in o.tracks:
                if t.is_dynamic and np.hypot(t.center_ego[0] - pe[0], t.center_ego[1] - pe[1]) < 4.0:
                    agree.append(np.sign(t.velocity_ego[0]) == np.sign(v_e[0]))
                    break
    rate = float(np.mean(agree)) if agree else float("nan")
    print(f"\nTRACK_VELOCITY_SIGN agreement={rate:.2f} over {len(agree)} matched pairs")
    assert len(agree) >= 2
    assert rate >= 0.6


def test_process_latency_is_measured(fixture_run):
    lat = np.asarray(fixture_run["lat"][2:])
    p50, p95 = float(np.percentile(lat, 50)), float(np.percentile(lat, 95))
    print(f"\nPROCESS_LATENCY_MS (6 cameras 640x360, CPU) p50={p50:.1f} p95={p95:.1f} n={lat.size}")
    assert p95 < 1500.0
