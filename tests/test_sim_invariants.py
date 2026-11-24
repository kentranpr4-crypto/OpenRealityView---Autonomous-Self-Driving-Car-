"""P26 simulation-fidelity invariants, run on a short LIVE simulation of the current generator.

Scope: ``openrealityview.datasets.synthetic`` (the simulator). Runs 3 seeds x 3 frames at 320 x 180 (rig scaled
by 0.5, teacher views 128 x 72), CPU only. Total runtime is kept well under a minute.

Geometry invariants (grounding, bbox bottom, extent, wheels, contact) are EXPECTED TO FAIL on the frozen P2
generator (floating body at z = 0.3 m, no wheels, oracle bottom 0.3 m). Demonstrate with::

    PYTHONPATH=runs/baseline_p2/code/src .venv/bin/python -m pytest -q tests/test_sim_invariants.py

Ground-truth consistency (depth vs ray/plane, segmentation vs projection, extrinsic handedness) is also
checked on the old generator; those tests should pass there.

Conventions under test (see docs/P26_SIM_FIDELITY.md): ego/world X forward, Y left, Z up; cameras OpenCV
optical; actor frame origin = box centre, oracle extent = full size; road z = 0.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import yaml

import openrealityview.datasets.synthetic as S
from openrealityview.geometry.frames import invert, rot_z

REPO = Path(__file__).resolve().parents[1]
RIG_YAML = S.default_paths()["rig"]
print(f"[test_sim_invariants] generator under test: {S.__file__}")  # visible with pytest -s / -rA
SEEDS = (1234, 7, 99)
N_FRAMES = 3
GROUND_LABELS = (S.SEM_ROAD, S.SEM_LANE, S.SEM_SIDEWALK, S.SEM_TERRAIN, S.SEM_CURB)
VEHICLE_ACTOR_CLASSES = ("vehicle", "ego_vehicle")
CAMS = ("front", "front_left", "front_right", "rear", "rear_left", "rear_right")
VARIED = dict(
    vehicle_scale_range=(0.9, 1.1),
    vehicle_s_jitter_m=3.0,
    vehicle_lateral_jitter_m=0.5,
    sun_azimuth_jitter_deg=10.0,
    ambient_scale_range=(0.8, 1.2),
    diffuse_scale_range=(0.8, 1.2),
    rig_rotation_jitter_deg=2.0,
    rig_translation_jitter_m=0.05,
)


# ---------------------------------------------------------------------------
# live simulation helpers
# ---------------------------------------------------------------------------


def _rig():
    return S.make_rig(RIG_YAML, scale=0.5)  # 320 x 180


def _cfg(seed: int, n: int = N_FRAMES, **overrides) -> "S.SyntheticConfig":
    base = dict(n_frames=n, seed=seed, teacher_views=2, teacher_width=128, teacher_height=72)
    base.update(overrides)
    return S.SyntheticConfig(**base)


@lru_cache(maxsize=32)
def _run(seed: int, overrides: tuple = ()):
    """Render N_FRAMES frames. Returns (sim, [(inf, ora), ...]). Cached per (seed, overrides)."""
    cfg = _cfg(seed, **dict(overrides))
    sim = S.SyntheticSimulator(cfg, rig=_rig())
    frames = [sim.render(f) for f in range(cfg.n_frames)]
    return sim, frames


def _Twc(inf, name):
    """World <- camera (optical) transform from the STORED calibration (what a consumer would use)."""
    cam = inf.rig.cameras[name]
    return inf.timestamp.ego.T_world_ego.matrix() @ cam.T_ego_camera.matrix(), cam.intrinsics.K()


def _backproject(uv, depth, K, Twc):
    """Pixel centres ``uv`` (n, 2) with z-depth ``depth`` (n,) -> world points (n, 3)."""
    x = (uv[:, 0] - K[0, 2]) / K[0, 0] * depth
    y = (uv[:, 1] - K[1, 2]) / K[1, 1] * depth
    pc = np.stack([x, y, depth, np.ones_like(depth)], axis=-1)
    return (pc @ Twc.T)[:, :3]


def _project(P_world, Twc, K):
    """World points -> (uv (n,2), z_cam (n,))."""
    Pc = (np.c_[P_world, np.ones(len(P_world))] @ invert(Twc).T)[:, :3]
    z = Pc[:, 2]
    uv = np.stack([K[0, 0] * Pc[:, 0] / z + K[0, 2], K[1, 1] * Pc[:, 1] / z + K[1, 2]], axis=-1)
    return uv, z


def _vehicle_actors(ora):
    return [a for a in ora.actors if a.class_name in VEHICLE_ACTOR_CLASSES]


def _prim_corners(centres, yaws, halves):
    """World corners (n*8, 3) of oriented boxes (yaw about z)."""
    signs = np.array([[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)])
    out = []
    for c, yaw, h in zip(centres, yaws, halves):
        out.append(c[None, :] + (signs * h[None, :]) @ rot_z(float(yaw)).T)
    return np.concatenate(out, axis=0) if out else np.zeros((0, 3))


def _prims_of(base, instance_id):
    idx = np.flatnonzero(base.instance == instance_id)
    return base.centres[idx], base.yaws[idx], base.halves[idx], base.style[idx], base.semantic[idx]


# ---------------------------------------------------------------------------
# 1. grounding and extent (geometry of the rendered primitives and the oracle)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_oracle_bbox_bottom_is_road(seed):
    """Every vehicle/ego oracle box is upright and its bottom is exactly the road (z = 0)."""
    _, frames = _run(seed)
    for inf, ora in frames:
        vehicles = _vehicle_actors(ora)
        assert len(vehicles) == 7, "expected ego + 6 vehicles"
        for a in vehicles:
            T = a.T_world_actor.matrix()
            bottom = T[2, 3] - a.extent_m[2] / 2.0
            assert abs(bottom) <= 1e-6, f"frame {inf.frame_id} actor {a.actor_id}: bbox bottom z={bottom:.6f}"
            assert np.allclose(T[2, :2], 0.0, atol=1e-9) and abs(T[2, 2] - 1.0) < 1e-9, "actor not upright"


@pytest.mark.parametrize("seed", SEEDS)
def test_static_actors_sit_on_road(seed):
    _, frames = _run(seed)
    for inf, ora in frames:
        for a in ora.actors:
            if a.class_name in ("building", "pole"):
                bottom = a.T_world_actor.matrix()[2, 3] - a.extent_m[2] / 2.0
                assert abs(bottom) <= 1e-6, f"{a.class_name} {a.actor_id} bottom {bottom}"


@pytest.mark.parametrize("seed", SEEDS)
def test_rendered_primitives_touch_road_and_match_oracle_extent(seed):
    """Lowest rendered point of every vehicle is z = 0; the union of its primitives equals the oracle box."""
    sim, frames = _run(seed)
    for f, (inf, ora) in enumerate(frames):
        st = sim._frame_state(f)
        base = st["base"]
        by_id = {a.actor_id: a for a in _vehicle_actors(ora)}
        for aid, a in by_id.items():
            if aid == S.EGO_ACTOR_ID:
                prims = st["ego_prims"]
                pc, py, ph, _, _ = _prims_of(prims, aid)
            else:
                pc, py, ph, _, _ = _prims_of(base, aid)
            assert len(pc) > 0, f"actor {aid} has no rendered primitives"
            corners = _prim_corners(pc, py, ph)
            assert abs(corners[:, 2].min()) <= 1e-6, f"actor {aid}: lowest rendered point z={corners[:, 2].min():.6f}"
            T = a.T_world_actor.matrix()
            local = (np.c_[corners, np.ones(len(corners))] @ invert(T).T)[:, :3]
            half = np.asarray(a.extent_m) / 2.0
            assert np.allclose(local.min(axis=0), -half, atol=1e-6), f"actor {aid} min {local.min(axis=0)} vs -{half}"
            assert np.allclose(local.max(axis=0), half, atol=1e-6), f"actor {aid} max {local.max(axis=0)} vs {half}"


@pytest.mark.parametrize("seed", SEEDS)
def test_each_vehicle_has_four_road_contact_wheels(seed):
    """Structure: body (style 2), cabin (style 3), four wheels (style 0), all SEM_VEHICLE with the actor id."""
    sim, frames = _run(seed)
    for f in range(len(frames)):
        st = sim._frame_state(f)
        for aid in range(2, 2 + 6):  # movers + parked, ids 2..7
            pc, py, ph, sty, sem = _prims_of(st["base"], aid)
            assert sorted(sty.tolist()) == [0, 0, 0, 0, 2, 3], f"actor {aid}: styles {sorted(sty.tolist())}"
            assert np.all(sem == S.SEM_VEHICLE), f"actor {aid}: wheel/body not SEM_VEHICLE"
            wheels = sty == 0
            contact = pc[wheels][:, 2] - ph[wheels][:, 2]  # bottom of each wheel box
            assert np.allclose(contact, 0.0, atol=1e-6), f"actor {aid}: wheel bottoms {contact}"
            sill = pc[sty == 2][:, 2] - ph[sty == 2][:, 2]  # body bottom = body clearance above the road
            assert np.allclose(sill, S.BODY_CLEARANCE_M, atol=1e-6), f"actor {aid}: body sill {sill}"
        ego_pc, _, _, ego_sty, _ = _prims_of(st["ego_prims"], S.EGO_ACTOR_ID)
        assert int(np.sum(ego_sty == 0)) == 4, "ego must have four wheels"


def test_ego_rear_axle_is_ego_origin():
    """Ego frame: origin = ground point below the rear axle, so rear wheel centres sit at ego x = 0."""
    sim, _ = _run(SEEDS[0])
    st = sim._frame_state(0)
    pc, _, _, sty, _ = _prims_of(st["ego_prims"], S.EGO_ACTOR_ID)
    assert hasattr(S, "WHEELBASE_M"), "generator has no wheelbase constant (no wheels modelled)"
    T_we = st["T_we"]
    local = (np.c_[pc[sty == 0], np.ones(int(np.sum(sty == 0)))] @ invert(T_we).T)[:, :3]
    xs = np.unique(np.round(local[:, 0], 6))
    assert np.allclose(xs, [0.0, S.WHEELBASE_M], atol=1e-6), xs


# ---------------------------------------------------------------------------
# 2. dimension plausibility
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_vehicle_dimensions_plausible(seed):
    _, frames = _run(seed)
    for inf, ora in frames:
        for a in _vehicle_actors(ora):
            L, W, H = a.extent_m
            assert 3.8 <= L <= 5.6, f"length {L}"
            assert 1.6 <= W <= 2.2, f"width {W}"
            assert 1.3 <= H <= 2.0, f"height {H}"


def test_default_extent_constant_is_the_documented_bbox():
    assert tuple(S.VEHICLE_EXTENT_M) == (4.6, 1.9, 1.6)
    assert S.CAR_CENTRE_Z_M == pytest.approx(S.VEHICLE_EXTENT_M[2] / 2.0)


# ---------------------------------------------------------------------------
# 3. ground-truth depth vs ray/plane reprojection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_ground_depth_reprojects_to_road_plane(seed):
    """Ground-labelled pixels back-project to z = 0 and their GT depth equals the analytic ray-plane depth."""
    sim, frames = _run(seed)
    max_depth = sim.cfg.max_depth_m
    n_ground = 0
    for inf, ora in frames:
        for name in CAMS:
            Twc, K = _Twc(inf, name)
            sem, ins = ora.semantic[name], ora.instance[name]
            dep = ora.depth[name].astype(float)
            H, W = sem.shape
            vv, uu = np.mgrid[0:H, 0:W]
            # analytic ray-plane depth (renderer convention: ray parameter == z-depth)
            dc = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu, dtype=float)], -1)
            dw = dc @ Twc[:3, :3].T
            with np.errstate(divide="ignore", invalid="ignore"):
                t_plane = np.where(dw[..., 2] < -1e-9, -Twc[2, 3] / dw[..., 2], np.nan)
            ground = np.isin(sem, GROUND_LABELS) & (ins == 0)
            fin = ground & np.isfinite(dep)
            n_ground += int(fin.sum())
            if fin.any():
                P = _backproject(np.stack([uu[fin], vv[fin]], -1).astype(float), dep[fin], K, Twc)
                assert np.max(np.abs(P[:, 2])) < 1e-3, f"{name}: ground back-projects to z up to {np.max(np.abs(P[:, 2]))}"
                err = np.abs(dep[fin] - t_plane[fin])
                assert np.all(err <= 2e-3 * t_plane[fin] + 1e-3), f"{name}: GT depth vs ray-plane max err {err.max()}"
            # labelled ground without a valid depth must be beyond the depth cut-off
            nan_ground = ground & ~np.isfinite(dep)
            assert np.all(t_plane[nan_ground] > max_depth - 1e-3), f"{name}: ground pixel with NaN depth inside range"
            # sky: no surface, no depth
            sky = (sem == S.SEM_UNLABELED) & (ins == 0)
            assert not np.any(np.isfinite(dep[sky])), f"{name}: sky pixel has a finite depth"
    assert n_ground > 1000, "test did not exercise enough ground pixels"


@pytest.mark.parametrize("seed", SEEDS)
def test_vehicle_pixels_back_project_inside_oracle_box(seed):
    """Every vehicle-labelled pixel (instance = actor id) back-projects inside that actor's oracle box."""
    _, frames = _run(seed)
    total = 0
    for inf, ora in frames:
        for a in _vehicle_actors(ora):
            if a.actor_id == S.EGO_ACTOR_ID:
                continue
            Ti = invert(a.T_world_actor.matrix())
            half = np.asarray(a.extent_m) / 2.0
            for name in CAMS:
                Twc, K = _Twc(inf, name)
                m = (ora.instance[name] == a.actor_id) & np.isfinite(ora.depth[name])
                if not m.any():
                    continue
                vs, us = np.nonzero(m)
                P = _backproject(np.stack([us, vs], -1).astype(float), ora.depth[name][vs, us].astype(float), K, Twc)
                local = (np.c_[P, np.ones(len(P))] @ Ti.T)[:, :3]
                inside = np.all(np.abs(local) <= half + 0.02, axis=1)
                assert inside.all(), f"frame {inf.frame_id} actor {a.actor_id} {name}: {np.sum(~inside)} px outside box"
                total += int(m.sum())
    assert total > 200, f"only {total} vehicle pixels checked"


# ---------------------------------------------------------------------------
# 4. segmentation vs projection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_segmentation_matches_projection(seed):
    """Instance pixels lie inside the projected oracle box; vehicle semantics <=> vehicle instance ids."""
    _, frames = _run(seed)
    checked = 0
    for inf, ora in frames:
        veh_ids = [a.actor_id for a in _vehicle_actors(ora)]
        for name in CAMS:
            sem, ins = ora.semantic[name], ora.instance[name]
            assert np.array_equal(sem == S.SEM_VEHICLE, np.isin(ins, veh_ids)), f"{name}: vehicle semantics != instances"
            Twc, K = _Twc(inf, name)
            for a in _vehicle_actors(ora):
                if a.actor_id == S.EGO_ACTOR_ID:
                    continue
                L, W, H = a.extent_m
                sg = np.array([[sx * L / 2, sy * W / 2, sz * H / 2] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
                corners = (np.c_[sg, np.ones(8)] @ a.T_world_actor.matrix().T)[:, :3]
                uv, z = _project(corners, Twc, K)
                if np.any(z < 0.1):
                    continue  # straddles or behind the image plane
                m = ins == a.actor_id
                if not m.any():
                    continue
                vs, us = np.nonzero(m)
                u0, u1 = uv[:, 0].min() - 2, uv[:, 0].max() + 2
                v0, v1 = uv[:, 1].min() - 2, uv[:, 1].max() + 2
                inside = (us >= u0) & (us <= u1) & (vs >= v0) & (vs <= v1)
                assert inside.all(), f"{name} actor {a.actor_id}: {np.sum(~inside)} instance px outside projected box"
                checked += int(m.sum())
    assert checked > 200


@pytest.mark.parametrize("seed", SEEDS)
def test_wheel_contact_is_visible_road_when_resolvable(seed):
    """Project each wheel's road-contact point. Where the visible surface at that pixel is at the contact depth,
    the pixel must be road/curb/sidewalk-like or the vehicle itself, and the back-projected surface must lie
    within one pixel footprint of z = 0 (the P2.5 symptom: the vehicle bottom should be the tyre contact)."""
    sim, frames = _run(seed)
    samples = 0
    for f, (inf, ora) in enumerate(frames):
        base = sim._frame_state(f)["base"]
        for name in CAMS:
            Twc, K = _Twc(inf, name)
            sem, dep = ora.semantic[name], ora.depth[name].astype(float)
            H, W = sem.shape
            for aid in range(2, 8):
                pc, _, ph, sty, _ = _prims_of(base, aid)
                wheels = sty == 0
                pts = pc[wheels] - np.array([0.0, 0.0, 1.0]) * ph[wheels][:, 2:3]  # bottom centre of each wheel
                if len(pts) == 0:
                    continue
                uv, zc = _project(pts, Twc, K)
                for (u, v), d in zip(uv, zc):
                    ui, vi = int(round(u)), int(round(v))
                    if d <= 0.5 or not (0 <= ui < W and 0 <= vi < H) or not np.isfinite(dep[vi, ui]):
                        continue
                    if abs(dep[vi, ui] - d) > max(0.03, 0.02 * d):
                        continue  # contact point hidden behind something nearer
                    samples += 1
                    lab = int(sem[vi, ui])
                    assert lab == S.SEM_VEHICLE or lab in GROUND_LABELS, f"{name}: contact pixel label {lab}"
                    zb = _backproject(np.array([[ui, vi]], float), np.array([dep[vi, ui]]), K, Twc)[0, 2]
                    assert abs(zb) <= max(0.02, 2.0 * d / K[1, 1]), f"{name} actor {aid}: visible contact at z={zb:.3f}"
    assert samples >= 3, f"only {samples} visible wheel-contact samples; test not exercised"


# ---------------------------------------------------------------------------
# 5. six-camera extrinsics, handedness and config agreement
# ---------------------------------------------------------------------------


def _yaml_rig():
    data = yaml.safe_load(RIG_YAML.read_text(encoding="utf-8"))
    return {c["name"]: c for c in data["cameras"]}


@pytest.mark.parametrize("seed", SEEDS[:1])
def test_six_camera_extrinsics(seed):
    _, frames = _run(seed)
    inf, _ = frames[0]
    yaml_cams = _yaml_rig()
    assert set(inf.rig.cameras.keys()) == set(CAMS) == set(yaml_cams.keys())
    for name in CAMS:
        T = inf.rig.cameras[name].T_ego_camera.matrix()
        R, t = T[:3, :3], T[:3, 3]
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-9), f"{name}: rotation not orthonormal"
        assert abs(np.linalg.det(R) - 1.0) < 1e-9, f"{name}: det != +1"
        x_r, y_d, z_f = R[:, 0], R[:, 1], R[:, 2]
        assert np.allclose(np.cross(x_r, y_d), z_f, atol=1e-9), f"{name}: optical frame is not right-handed"
        m = yaml_cams[name]["mount"]
        assert np.allclose(t, m["xyz"], atol=1e-9), f"{name}: position {t} != yaml {m['xyz']}"
        assert 0.3 <= t[2] <= 4.0, f"{name}: mount height {t[2]}"
        yaw, pitch = math.radians(m["yaw_deg"]), math.radians(m["pitch_deg"])
        assert abs(z_f[2] + math.sin(pitch)) < 1e-9, f"{name}: optical axis elevation != -sin(pitch) (pitch>0 is down)"
        assert np.allclose(z_f[:2] / np.linalg.norm(z_f[:2]), [math.cos(yaw), math.sin(yaw)], atol=1e-9), name
        # image right is the right-hand side of the viewer: (sin yaw, -cos yaw) for a roll-free mount
        assert np.allclose(x_r[:2], [math.sin(yaw), -math.cos(yaw)], atol=1e-9), f"{name}: image-right not right-hand"
    # Ego/world frame handedness: left (+Y) is +d on the road (d is positive to the left)
    road = S.RoadGeometry(S.SyntheticConfig().road_radius_m)
    for inf, _ in frames:
        T_we = inf.timestamp.ego.T_world_ego.matrix()
        R = T_we[:3, :3]
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-9) and abs(np.linalg.det(R) - 1.0) < 1e-9
        p0 = T_we[:2, 3]
        p1 = p0 + R[:2, 1] * 1.0
        _, d0 = road.to_road(p0[0], p0[1])
        _, d1 = road.to_road(p1[0], p1[1])
        assert float(d1 - d0) > 0.9, "ego left is not road +d"
        assert abs(float(d0) - (-1.75)) < 1e-6, "ego should drive in the right-hand lane (d = -1.75 m)"


# ---------------------------------------------------------------------------
# 6. variation parameters (P26 section B): defaults, determinism, ranges, calibration == rendering
# ---------------------------------------------------------------------------


def test_defaults_are_unvaried_and_calibration_is_yaml_rig():
    sim, frames = _run(SEEDS[0])
    rec = sim.variation_record()
    assert all(v["scale_lwh"] == [1.0, 1.0, 1.0] for v in rec["vehicles"])
    assert all(v["s0_m"] == pytest.approx(sim._vehicles[i].s0) for i, v in enumerate(rec["vehicles"]))
    assert rec["lighting"]["sun_dir"] is None and rec["lighting"]["ambient_scale"] == 1.0
    assert rec["rig_jitter"] == {}
    yaml_cams = _yaml_rig()
    inf, _ = frames[0]
    for name in CAMS:
        m = yaml_cams[name]["mount"]
        T = inf.rig.cameras[name].T_ego_camera.matrix()
        assert np.allclose(T[:3, 3], m["xyz"], atol=1e-12)


def test_config_from_yaml_and_dict_defaults():
    cfg = S.SyntheticConfig.from_yaml(S.default_paths()["synthetic"])
    base = S.SyntheticConfig()
    for f in ("vehicle_scale_range", "vehicle_s_jitter_m", "vehicle_lateral_jitter_m", "sun_azimuth_jitter_deg",
              "ambient_scale_range", "diffuse_scale_range", "rig_rotation_jitter_deg", "rig_translation_jitter_m"):
        assert getattr(cfg, f) == getattr(base, f), f
    d = S.SyntheticConfig.from_dict({"variation": {"vehicle_scale_range": [0.9, 1.1], "rig_translation_jitter_m": 0.02}})
    assert d.vehicle_scale_range == (0.9, 1.1) and d.rig_translation_jitter_m == 0.02


@pytest.mark.parametrize(
    "bad",
    [
        dict(vehicle_scale_range=(1.3, 1.0)),
        dict(vehicle_scale_range=(0.5, 1.0)),
        dict(vehicle_lateral_jitter_m=2.0),
        dict(rig_rotation_jitter_deg=10.0),
        dict(rig_translation_jitter_m=-0.01),
        dict(ambient_scale_range=(float("nan"), 1.0)),
    ],
)
def test_variation_bounds_are_enforced(bad):
    with pytest.raises(ValueError):
        S.SyntheticConfig(**bad)


def test_variation_is_deterministic_for_a_seed():
    a_sim, a_frames = _run(SEEDS[1], tuple(sorted(VARIED.items())))
    cfg = _cfg(SEEDS[1], **VARIED)
    b_sim = S.SyntheticSimulator(cfg, rig=_rig())
    assert a_sim.variation_record() == b_sim.variation_record()
    b_inf, b_ora = b_sim.render(0)
    a_inf, a_ora = a_frames[0]
    for name in CAMS:
        assert np.array_equal(a_inf.images[name], b_inf.images[name])
        assert np.array_equal(a_ora.instance[name], b_ora.instance[name])
        assert np.array_equal(a_ora.depth[name], b_ora.depth[name], equal_nan=True)


def test_variation_ranges_respected_and_recorded():
    base_sim, _ = _run(SEEDS[1])
    var_sim, frames = _run(SEEDS[1], tuple(sorted(VARIED.items())))
    rec = var_sim.variation_record()
    lo, hi = VARIED["vehicle_scale_range"]
    for nominal, v, sp in zip(base_sim._vehicles, rec["vehicles"], var_sim._vehicles):
        assert all(lo <= s <= hi for s in v["scale_lwh"]), v["scale_lwh"]
        assert abs(sp.s0 - nominal.s0) <= VARIED["vehicle_s_jitter_m"] + 1e-12
        lim = min(VARIED["vehicle_lateral_jitter_m"], S._LANE_SLACK_M if nominal.dynamic else S._PARKED_SLACK_M)
        assert abs(sp.d - nominal.d) <= lim + 1e-12
    for inf, ora in frames:
        for a in _vehicle_actors(ora):
            if a.actor_id == S.EGO_ACTOR_ID:
                continue
            sp = next(s for s in var_sim._vehicles if s.actor_id == a.actor_id)
            assert np.allclose(a.extent_m, np.array(S.VEHICLE_EXTENT_M) * np.array(sp.scale), atol=1e-9)
            assert abs(a.T_world_actor.matrix()[2, 3] - a.extent_m[2] / 2.0) <= 1e-6  # grounded under scaling
    assert abs(rec["lighting"]["sun_azimuth_deg"]) <= VARIED["sun_azimuth_jitter_deg"]
    assert VARIED["ambient_scale_range"][0] <= rec["lighting"]["ambient_scale"] <= VARIED["ambient_scale_range"][1]
    assert VARIED["diffuse_scale_range"][0] <= rec["lighting"]["diffuse_scale"] <= VARIED["diffuse_scale_range"][1]
    for name in CAMS:
        j = rec["rig_jitter"][name]
        assert all(abs(v) <= VARIED["rig_rotation_jitter_deg"] for v in j["ypr_deg"])
        assert all(abs(v) <= VARIED["rig_translation_jitter_m"] for v in j["xyz_m"])


def test_stored_calibration_equals_rendering_rig():
    """The calibration written to the dataset is the rig the images were rendered with (rig jitter on)."""
    sim, frames = _run(SEEDS[1], tuple(sorted(VARIED.items())))
    inf, _ = frames[0]
    nominal = _rig()
    any_moved = False
    for cam in sim.rig:
        stored = inf.rig.cameras[cam.name].T_ego_camera.matrix()
        assert np.array_equal(stored, cam.T_ego_cam), f"{cam.name}: stored calibration != rendering rig"
        if not np.allclose(stored, nominal[cam.name].T_ego_cam, atol=1e-9):
            any_moved = True
    assert any_moved, "rig jitter had no effect"


def test_invariants_hold_on_a_varied_scene():
    """The geometric/consistency invariants above must also hold with every variation switched on."""
    sim, frames = _run(SEEDS[1], tuple(sorted(VARIED.items())))
    for f, (inf, ora) in enumerate(frames):
        for a in _vehicle_actors(ora):
            assert abs(a.T_world_actor.matrix()[2, 3] - a.extent_m[2] / 2.0) <= 1e-6
        for name in CAMS:
            Twc, K = _Twc(inf, name)
            ground = np.isin(ora.semantic[name], GROUND_LABELS) & (ora.instance[name] == 0) & np.isfinite(ora.depth[name])
            if ground.any():
                vs, us = np.nonzero(ground)
                P = _backproject(np.stack([us, vs], -1).astype(float), ora.depth[name][vs, us].astype(float), K, Twc)
                assert np.max(np.abs(P[:, 2])) < 1e-3, f"varied frame {f} {name}: ground z {np.max(np.abs(P[:, 2]))}"


# ---------------------------------------------------------------------------
# 7. per-vehicle body clearance (P26-A2): contact, extent, wheel/sill order, range, determinism, streams, identity
# ---------------------------------------------------------------------------

CLEAR_RANGE = (0.12, 0.30)
CLEAR_ONLY = (("vehicle_clearance_range_m", CLEAR_RANGE),)
CLEAR_WITH_VARIATION = tuple(sorted({**VARIED, "vehicle_clearance_range_m": CLEAR_RANGE}.items()))
CLEAR_CASES = pytest.mark.parametrize("overrides", [CLEAR_ONLY, CLEAR_WITH_VARIATION], ids=["clear", "clear+varied"])


def _spec(sim, actor_id):
    return next(s for s in sim._vehicles if s.actor_id == actor_id)


def _sill_of(sim, actor_id):
    """Body clearance of an actor: the drawn value for moving/parked vehicles, the default for the ego."""
    return S.BODY_CLEARANCE_M if actor_id == S.EGO_ACTOR_ID else _spec(sim, actor_id).clearance_m


def _vehicle_prims(sim, f, actor_id):
    st = sim._frame_state(f)
    src = st["ego_prims"] if actor_id == S.EGO_ACTOR_ID else st["base"]
    return _prims_of(src, actor_id)  # centres, yaws, halves, style, semantic


@CLEAR_CASES
@pytest.mark.parametrize("seed", SEEDS)
def test_clearance_contact_bbox_bottom_and_sill(seed, overrides):
    """Wheels touch the road, the oracle bottom is the road, and the body sill sits at the drawn clearance."""
    sim, frames = _run(seed, overrides)
    for f, (inf, ora) in enumerate(frames):
        for a in _vehicle_actors(ora):
            bottom = a.T_world_actor.matrix()[2, 3] - a.extent_m[2] / 2.0
            assert abs(bottom) <= 1e-6, f"frame {f} actor {a.actor_id}: bbox bottom {bottom}"
            pc, _, ph, sty, _ = _vehicle_prims(sim, f, a.actor_id)
            wheel_bottom = pc[sty == 0][:, 2] - ph[sty == 0][:, 2]
            assert len(wheel_bottom) == 4
            assert np.allclose(wheel_bottom, 0.0, atol=1e-6), f"actor {a.actor_id}: wheel bottoms {wheel_bottom}"
            sill = pc[sty == 2][:, 2] - ph[sty == 2][:, 2]
            assert np.allclose(sill, _sill_of(sim, a.actor_id), atol=1e-6), f"actor {a.actor_id}: sill {sill}"


@CLEAR_CASES
@pytest.mark.parametrize("seed", SEEDS)
def test_clearance_extent_is_union_of_primitives(seed, overrides):
    """The oracle box equals the union of the rendered boxes (body, cabin, wheels) for every vehicle and the ego."""
    sim, frames = _run(seed, overrides)
    for f, (inf, ora) in enumerate(frames):
        for a in _vehicle_actors(ora):
            pc, py, ph, _, _ = _vehicle_prims(sim, f, a.actor_id)
            corners = _prim_corners(pc, py, ph)
            T = a.T_world_actor.matrix()
            local = (np.c_[corners, np.ones(len(corners))] @ invert(T).T)[:, :3]
            half = np.asarray(a.extent_m) / 2.0
            assert np.allclose(local.min(axis=0), -half, atol=1e-6), f"actor {a.actor_id} min {local.min(axis=0)}"
            assert np.allclose(local.max(axis=0), half, atol=1e-6), f"actor {a.actor_id} max {local.max(axis=0)}"
            assert abs(corners[:, 2].min()) <= 1e-6, f"actor {a.actor_id}: lowest rendered point {corners[:, 2].min()}"


@CLEAR_CASES
@pytest.mark.parametrize("seed", SEEDS)
def test_clearance_wheels_reach_above_sill(seed, overrides):
    """Wheel tops (2 * radius * scale) are above the body sill, so the sill is supported by the wheels."""
    sim, frames = _run(seed, overrides)
    for f in range(len(frames)):
        for a in _vehicle_actors(frames[f][1]):
            pc, _, ph, sty, _ = _vehicle_prims(sim, f, a.actor_id)
            wheel_top = float(np.max(pc[sty == 0][:, 2] + ph[sty == 0][:, 2]))
            sill = float(np.max(pc[sty == 2][:, 2] - ph[sty == 2][:, 2]))
            assert wheel_top >= sill, f"actor {a.actor_id}: wheel top {wheel_top} below sill {sill}"
            roof = float(np.max(pc[:, 2] + ph[:, 2]))
            assert roof <= a.extent_m[2] + 1e-6, f"actor {a.actor_id}: primitives above the bbox top"


@pytest.mark.parametrize("seed", SEEDS)
def test_clearance_values_in_range_and_recorded(seed):
    sim, _ = _run(seed, CLEAR_WITH_VARIATION)
    rec = sim.variation_record()
    lo, hi = CLEAR_RANGE
    vals = [sp.clearance_m for sp in sim._vehicles]
    assert all(lo <= v <= hi for v in vals), vals
    assert len(set(vals)) == len(vals), "per-vehicle draws should differ"
    assert rec["config"]["vehicle_clearance_range_m"] == list(CLEAR_RANGE)
    for v, sp in zip(rec["vehicles"], sim._vehicles):
        assert v["clearance_m"] == pytest.approx(sp.clearance_m, abs=0.0)


@pytest.mark.parametrize("seed", SEEDS)
def test_clearance_is_deterministic_for_a_seed(seed):
    a_sim, a_frames = _run(seed, CLEAR_WITH_VARIATION)
    b_sim = S.SyntheticSimulator(_cfg(seed, **dict(CLEAR_WITH_VARIATION)), rig=_rig())
    assert a_sim.variation_record() == b_sim.variation_record()
    b_inf, b_ora = b_sim.render(0)
    a_inf, a_ora = a_frames[0]
    for name in CAMS:
        assert np.array_equal(a_inf.images[name], b_inf.images[name])
        assert np.array_equal(a_ora.instance[name], b_ora.instance[name])
        assert np.array_equal(a_ora.depth[name], b_ora.depth[name], equal_nan=True)


@pytest.mark.parametrize("seed", SEEDS)
def test_clearance_does_not_change_other_streams(seed):
    """Enabling the clearance range leaves every other drawn value (lighting, rig, vehicle s0/d/scale, poses) unchanged."""
    base_sim, base_frames = _run(seed, tuple(sorted(VARIED.items())))
    clr_sim, clr_frames = _run(seed, CLEAR_WITH_VARIATION)
    rb, rc = base_sim.variation_record(), clr_sim.variation_record()
    assert rb["lighting"] == rc["lighting"]
    assert rb["rig_jitter"] == rc["rig_jitter"]
    for k in rb["config"]:
        if k != "vehicle_clearance_range_m":
            assert rb["config"][k] == rc["config"][k], k
    for vb, vc in zip(rb["vehicles"], rc["vehicles"]):
        for k in ("actor_id", "name", "s0_m", "d_m", "scale_lwh", "extent_m"):
            assert vb[k] == vc[k], (k, vb["name"])
    for (ib, ob), (ic, oc) in zip(base_frames, clr_frames):
        assert np.array_equal(ib.timestamp.ego.T_world_ego.matrix(), ic.timestamp.ego.T_world_ego.matrix())
        for name in CAMS:
            assert np.array_equal(ib.rig.cameras[name].T_ego_camera.matrix(), ic.rig.cameras[name].T_ego_camera.matrix())
        for a, b in zip(_vehicle_actors(ob), _vehicle_actors(oc)):
            assert a.actor_id == b.actor_id
            assert np.array_equal(a.T_world_actor.matrix(), b.T_world_actor.matrix()), "vehicle box centre moved"


@pytest.mark.parametrize("seed", SEEDS)
def test_vehicle_stream_is_reproduced_without_clearance_draws(seed):
    """Stream [seed, 3] (per vehicle: 3 scale draws, s jitter, lateral jitter) is re-derived here from the config.

    Comparing two runs that both consume a draw cannot detect a clearance draw taken from stream [seed, 3]
    (mutation check, see docs/P26_SIM_FIDELITY.md). Re-deriving the sequence can: an extra draw shifts every value.
    """
    sim, _ = _run(seed, CLEAR_WITH_VARIATION)
    nominal, _ = _run(seed)
    rng = np.random.default_rng([seed, 3])
    lo, hi = VARIED["vehicle_scale_range"]
    for nom, sp in zip(nominal._vehicles, sim._vehicles):
        scale = tuple(float(rng.uniform(lo, hi)) for _ in range(3))
        ds = float(rng.uniform(-VARIED["vehicle_s_jitter_m"], VARIED["vehicle_s_jitter_m"]))
        lim = min(VARIED["vehicle_lateral_jitter_m"], S._LANE_SLACK_M if nom.dynamic else S._PARKED_SLACK_M)
        dd = float(rng.uniform(-lim, lim))
        assert sp.scale == scale, (sp.name, sp.scale, scale)
        assert sp.s0 == nom.s0 + ds, sp.name
        assert sp.d == nom.d + dd, sp.name


@pytest.mark.parametrize("seed", SEEDS[:1])
def test_clearance_alone_leaves_default_geometry_positions_unchanged(seed):
    """Clearance-only run: same s0, d and scale as the default scene (the clearance draws use their own stream)."""
    d_sim, _ = _run(seed)
    c_sim, _ = _run(seed, CLEAR_ONLY)
    for a, b in zip(d_sim._vehicles, c_sim._vehicles):
        assert (a.s0, a.d, a.scale) == (b.s0, b.d, b.scale), a.name
        assert a.clearance_m == S.BODY_CLEARANCE_M
        assert S.CLEARANCE_BOUNDS_M[0] <= b.clearance_m <= S.CLEARANCE_BOUNDS_M[1]


@pytest.mark.parametrize(
    "bad",
    [
        dict(vehicle_clearance_range_m=(0.05, 0.30)),
        dict(vehicle_clearance_range_m=(0.30, 0.50)),
        dict(vehicle_clearance_range_m=(0.30, 0.20)),
        dict(vehicle_clearance_range_m=(float("nan"), 0.30)),
    ],
)
def test_clearance_bounds_are_enforced(bad):
    with pytest.raises(ValueError):
        S.SyntheticConfig(**bad)


def test_clearance_config_parsing_and_default():
    from dataclasses import replace

    assert S.SyntheticConfig().vehicle_clearance_range_m == (S.BODY_CLEARANCE_M, S.BODY_CLEARANCE_M)
    cfg = S.SyntheticConfig.from_yaml(S.default_paths()["synthetic"])
    assert cfg.vehicle_clearance_range_m == (S.BODY_CLEARANCE_M, S.BODY_CLEARANCE_M)
    d = S.SyntheticConfig.from_dict({"variation": {"vehicle_clearance_range_m": [0.12, 0.30]}})
    assert d.vehicle_clearance_range_m == (0.12, 0.30)
    r = replace(S.SyntheticConfig(), vehicle_clearance_range_m=[0.15, 0.25])  # list is normalised to a tuple
    assert r.vehicle_clearance_range_m == (0.15, 0.25)


def _digest(arr) -> str:
    """Same hash as the pre-change log (docs/logs/p26_a2_default_digest_before.log)."""
    import hashlib

    a = np.ascontiguousarray(arr)
    return hashlib.sha256(a.tobytes() + str(a.dtype).encode() + str(a.shape).encode()).hexdigest()[:16]


# Digests of the default (unvaried) output of the generator BEFORE the clearance field was added (seed 1234,
# frame 0, the test-size rig and teacher views). Any change to the default render changes these.
PRE_CHANGE_DIGESTS = {
    "front_rgb": "e99b59476b7a7af0",
    "front_depth": "94da03441eeb3e5c",
    "front_sem": "ee3d858cccfd786c",
    "front_ins": "7c915b537dfac619",
    "tv00_rgb": "3d5e8676bfd40d5e",
    "occupancy": "289127e267f95c55",
    "ego_T": "af7784f50562d4a7",
    "actor2_T": "2e07daa3547d157a",
}


@pytest.mark.parametrize("overrides", [(), (("vehicle_clearance_range_m", (0.3, 0.3)),)], ids=["default", "explicit-0.3"])
def test_default_output_is_byte_identical_to_pre_change_generator(overrides):
    _, frames = _run(1234, overrides)
    inf, ora = frames[0]
    got = {
        "front_rgb": _digest(inf.images["front"]),
        "front_depth": _digest(ora.depth["front"]),
        "front_sem": _digest(ora.semantic["front"]),
        "front_ins": _digest(ora.instance["front"]),
        "tv00_rgb": _digest(ora.virtual_rgb["tv00"]),
        "occupancy": _digest(ora.occupancy),
        "ego_T": _digest(next(a for a in ora.actors if a.actor_id == S.EGO_ACTOR_ID).T_world_actor.matrix()),
        "actor2_T": _digest(next(a for a in ora.actors if a.actor_id == 2).T_world_actor.matrix()),
    }
    assert got == PRE_CHANGE_DIGESTS
