"""P6 MetaDrive adapter tests (need metadrive-simulator; skipped cleanly without it).

Fast tests (no rendering): expert performance, API guards. Slow tests (rendering on software GL, ~10 s per
six-camera step on this host): env contract, projection check, determinism, end-to-end collection.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("metadrive")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from openrealityview.datasets.p6_schema import NAV_DIM  # noqa: E402
from openrealityview.sim.conventions import project_pinhole  # noqa: E402
from openrealityview.sim.metadrive_env import P6MetaDriveEnv  # noqa: E402


def _episode_stats(env: P6MetaDriveEnv, seed: int, noise: float, max_steps: int):
    """Run the expert (with optional Gaussian noise) on one map; return (terminal, route_completion, steps)."""
    rng = np.random.default_rng(seed)
    obs = env.reset(seed)
    info, done, n = {}, False, 0
    while not done and n < max_steps:
        a = env.expert_action()
        if noise > 0:
            a = np.clip(a + rng.normal(0.0, noise, 2), -1.0, 1.0)
        _, sup, done, info = env.step(a)
        n += 1
    return info.get("terminal_reason"), float(info.get("route_completion", 0.0)), n


@pytest.mark.slow
def test_expert_drives_without_and_with_action_noise():
    """Measured on this env: noise-free seeds 0,1,2 -> arrive, crash_vehicle, arrive. sigma 0.1 is harsher."""
    env = P6MetaDriveEnv({"render": False, "max_steps": 300, "settle_steps": 60})
    try:
        clean = [_episode_stats(env, s, 0.0, 300) for s in (0, 1, 2)]
        noisy = [_episode_stats(env, s, 0.1, 300) for s in (0, 1, 2, 3)]
    finally:
        env.close()
    arrived_clean = sum(1 for t, _, _ in clean if t == "arrive_dest")
    arrived_noisy = sum(1 for t, _, _ in noisy if t == "arrive_dest")
    print("clean", clean, "noisy", noisy)
    assert arrived_clean >= 2, clean
    assert arrived_noisy >= 1, noisy
    assert max(rc for _, rc, _ in clean) > 0.95


def test_reset_guard_and_action_guard_without_rendering():
    env = P6MetaDriveEnv({"render": False, "max_steps": 5, "settle_steps": 5})
    try:
        with pytest.raises(ValueError):
            env.reset(-1)
        env.reset(0)
        with pytest.raises(ValueError):
            env.step(np.array([2.0, 0.0]))  # outside [-1, 1]
        with pytest.raises(ValueError):
            env.step(np.array([0.0, np.nan]))
        for _ in range(5):
            obs, sup, done, info = env.step(np.array([0.0, 0.1]))
        assert done and info["terminal_reason"] == "max_steps"
        with pytest.raises(RuntimeError):
            env.step(np.array([0.0, 0.1]))  # episode finished
    finally:
        env.close()


def test_no_rendering_observation_has_nav_and_ego_but_no_images():
    env = P6MetaDriveEnv({"render": False, "max_steps": 3, "settle_steps": 60})
    try:
        obs = env.reset(0)
        assert obs.images == {}
        assert obs.nav.shape == (NAV_DIM,) and np.all(np.isfinite(obs.nav))
        T = obs.ego.T_world_ego.matrix()
        assert np.allclose(T[2, 3], 0.0, atol=0.05)  # wheels on the road at z = 0
        assert env.dt == pytest.approx(0.2)
    finally:
        env.close()


@pytest.mark.slow
def test_env_contract_images_nav_supervision_and_no_shared_memory():
    env = P6MetaDriveEnv({"max_steps": 4, "settle_steps": 20})
    try:
        obs = env.reset(0)
        assert set(obs.images) == set(env.camera_names) and len(obs.images) == 6
        for name, img in obs.images.items():
            assert img.shape == (144, 256, 3) and img.dtype == np.uint8, name
        assert obs.nav.shape == (NAV_DIM,) and obs.nav.dtype == np.float32
        obs2, sup, done, info = env.step(np.array([0.0, 0.2]))
        assert obs2.frame_id == 1 and sup.frame_id == 0 and obs2.sim_time_s == pytest.approx(0.2)
        assert sup.occupancy.shape == (2, 240, 160) and sup.occupancy.dtype == np.uint8
        assert set(np.unique(sup.occupancy[0]).tolist()) <= {0, 1, 2}
        assert set(np.unique(sup.occupancy[1]).tolist()) <= {0, 1}
        assert np.all(np.abs(sup.expert_action) <= 1.0) and np.all(np.abs(sup.executed_action) <= 1.0)
        assert np.array_equal(sup.executed_action, np.array([0.0, 0.2]))
        assert 0.0 <= sup.route_completion <= 1.0
        # observation and supervision never share memory
        obs_arrays = [obs2.nav, obs2.ego.T_world_ego.matrix()] + list(obs2.images.values())
        sup_arrays = [sup.occupancy, sup.executed_action, sup.expert_action]
        for a in obs_arrays:
            for b in sup_arrays:
                assert not np.shares_memory(a, b)
        # the observation holds no reference to supervision
        assert all(v is not sup for v in vars(obs2).values())
        assert all(not isinstance(v, np.ndarray) or not np.shares_memory(v, sup.occupancy)
                   for v in vars(obs2).values())
    finally:
        env.close()


def _backend_cfg(**extra) -> dict:
    """Env config for the rendering tests. The backend under test comes from the environment (default: software).

    ``P6_TEST_RENDER_BACKEND`` = software | hardware, ``P6_TEST_HW_EGL_VENDOR`` = mesa | default,
    ``P6_TEST_RENDERER_REGEX`` (e.g. Intel). One MetaDrive engine per process: run a hardware variant alone, e.g.
    ``P6_TEST_RENDER_BACKEND=hardware P6_TEST_HW_EGL_VENDOR=mesa P6_TEST_RENDERER_REGEX=Intel pytest -k projection``.
    """
    cfg = {"max_steps": 3, "settle_steps": 60, **extra}
    backend = os.environ.get("P6_TEST_RENDER_BACKEND")
    if backend:
        cfg["render_backend"] = backend
    vendor = os.environ.get("P6_TEST_HW_EGL_VENDOR")
    if vendor:
        cfg["hardware_egl_vendor"] = vendor
    regex = os.environ.get("P6_TEST_RENDERER_REGEX")
    if regex:
        cfg["require_renderer_regex"] = regex
    return cfg


def test_nav_speed_is_the_planar_ego_speed_not_the_3d_norm():
    """p6-0.2: nav[-1] = norm of the ego-frame (vx, vy). Physics only (no rendering)."""
    from openrealityview.sim.conventions import ego_planar_speed

    env = P6MetaDriveEnv({"render": False, "max_steps": 40, "settle_steps": 60})
    try:
        obs = env.reset(0)
        v = np.asarray(obs.ego.velocity_ego_mps)
        assert obs.nav[-1] == pytest.approx(ego_planar_speed(v), abs=1e-5)
        assert obs.nav[-1] <= float(np.linalg.norm(v)) + 1e-6  # planar never exceeds the 3-D norm
        for _ in range(15):  # accelerate, so that the speed is clearly non-zero
            obs, sup, done, info = env.step(np.array([0.0, 1.0]))
        v = np.asarray(obs.ego.velocity_ego_mps)
        assert obs.nav[-1] > 1.0
        assert obs.nav[-1] == pytest.approx(math.hypot(v[0], v[1]), abs=1e-5)
        assert "t_md_step_s" in info and info["t_md_step_s"] >= 0.0 and info["t_observe_s"] >= 0.0
    finally:
        env.close()


def _project_targets(env: P6MetaDriveEnv, obs, cam_names, min_ego_z=0.6, max_ego_z=1.8):
    """Place a flat red card at known ego points (face-on to each camera) and compare its pixel centroid."""
    from panda3d.core import CardMaker, NodePath

    T_we = obs.ego.T_world_ego.matrix()
    eng = env._md.engine
    results = []
    for cam in cam_names:
        cal = env.rig[cam]
        K, T_ec = cal.K, cal.T_ego_cam
        fwd = T_we[:3, :3] @ T_ec[:3, 2]
        yaw_cam = math.degrees(math.atan2(fwd[1], fwd[0]))
        for fu, fv in [(0.0, 0.0), (0.45, -0.25), (-0.45, 0.2), (0.3, 0.1), (-0.2, -0.3)]:
            for d in (7.0, 9.0):
                p_opt = np.array([fu * d * (cal.width / 2) / K[0, 0], fv * d * (cal.height / 2) / K[1, 1], d])
                p_ego = (T_ec @ np.append(p_opt, 1.0))[:3]
                if not (min_ego_z <= p_ego[2] <= max_ego_z):
                    continue  # keep the card above the road (ground occlusion would clip it)
                p_world = (T_we @ np.append(p_ego, 1.0))[:3]
                cm = CardMaker("p6_probe_card")
                cm.setFrame(-0.8, 0.8, -0.8, 0.8)
                card = NodePath(cm.generate())
                card.reparentTo(eng.render)
                card.setPos(*[float(x) for x in p_world])
                card.setH(yaw_cam + 90.0)
                card.setTwoSided(True)
                card.setShaderOff()
                card.setColorScale(1.0, 0.0, 0.0, 1.0)
                eng.task_manager.step()
                img = np.array(eng.get_sensor(env._sensor_names[cam]).perceive(to_float=False), dtype=np.uint8)[..., ::-1]
                mask = (img[..., 0] > 150) & (img[..., 1] < 110) & (img[..., 2] < 110)
                card.removeNode()
                uv_pred, _ = project_pinhole(K, p_opt.reshape(1, 3))
                if mask.sum() < 20:
                    continue
                vs, us = np.nonzero(mask)
                results.append((cam, float(us.mean() - uv_pred[0, 0]), float(vs.mean() - uv_pred[0, 1]), int(mask.sum())))
    return results


@pytest.mark.slow
def test_projection_check_known_world_point_lands_on_rendered_object():
    """ORV calibration + MetaDrive ego pose project a known 3D point onto the rendered card (pixel error <= 1 px).

    Runs on the backend selected by ``P6_TEST_RENDER_BACKEND`` (default software); see :func:`_backend_cfg`.
    """
    env = P6MetaDriveEnv(_backend_cfg())
    try:
        obs = env.reset(0)
        res = _project_targets(env, obs, ["front", "front_left", "rear"])
        renderer = env.gl_renderer
    finally:
        env.close()
    print(f"projection renderer={renderer!r} backend={os.environ.get('P6_TEST_RENDER_BACKEND', 'software')}")
    print("projection residuals (cam, du, dv, n_red):", res)
    assert len(res) >= 3, res
    errs = np.array([[du, dv] for _, du, dv, _ in res])
    assert np.max(np.abs(errs)) <= 1.0, res
    assert np.mean(np.abs(errs)) <= 0.5, res


@pytest.mark.slow
def test_reset_is_deterministic_for_the_same_map_seed():
    env = P6MetaDriveEnv({"max_steps": 3, "settle_steps": 20})
    try:
        o1 = env.reset(0)
        s1 = env.step(np.array([0.0, 0.3]))
        o2 = env.reset(0)
        s2 = env.step(np.array([0.0, 0.3]))
    finally:
        env.close()
    assert np.allclose(o1.nav, o2.nav)
    assert np.allclose(o1.ego.T_world_ego.matrix(), o2.ego.T_world_ego.matrix())
    assert np.allclose(s1[1].expert_action, s2[1].expert_action)
    assert np.allclose(s1[0].ego.T_world_ego.matrix(), s2[0].ego.T_world_ego.matrix())


@pytest.mark.slow
def test_end_to_end_collect_validate_and_replay_without_targets(tmp_path: Path):
    from openrealityview.datasets.p6_replay import P6ReplayLoader
    from openrealityview.datasets.replay import ReplayInferenceLoader  # noqa: F401 (inference loader exists)

    out = tmp_path / "e2e"
    child_env = {k: v for k, v in os.environ.items() if k != "PYTHONUTF8"}  # see sim/metadrive_env.py
    res = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "p6_collect_metadrive.py"), "--split", "train", "--episodes", "1",
         "--max-steps", "2", "--out", str(out)],
        capture_output=True, text=True, timeout=1200, env=child_env,
    )
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    chk = subprocess.run([sys.executable, str(REPO / "scripts" / "check_p6_dataset.py"), str(out)],
                         capture_output=True, text=True, timeout=600, env=child_env)
    assert chk.returncode == 0, chk.stdout
    scene = next((out / "scenes").iterdir())
    loader = P6ReplayLoader(scene)
    assert len(loader) == 2
    f0 = loader[0]
    assert f0.nav.shape == (NAV_DIM,)
    # remove the oracle directories and check the inference output is unchanged
    import shutil

    clone = tmp_path / "no_targets_scene"
    shutil.copytree(scene, clone)
    for t in clone.rglob("targets"):
        shutil.rmtree(t)
    loader2 = P6ReplayLoader(clone)
    for i in range(len(loader)):
        a, b = loader[i], loader2[i]
        assert np.array_equal(a.nav, b.nav)
        for cam in a.inference.images:
            assert np.array_equal(a.inference.images[cam], b.inference.images[cam]), cam
    meta = json.loads((scene / "metadata.json").read_text())
    assert meta["is_synthetic_fixture"] is False and "openrealityview.sim.metadrive" in meta["generator"]


@pytest.mark.slow
def test_hardware_provenance_and_image_sanity_when_requested():
    """Opt-in (P6_TEST_RENDER_BACKEND=hardware): the renderer is the requested one and the six images are not black.

    Skipped unless the hardware backend is requested, so the default slow run stays on software GL.
    """
    if os.environ.get("P6_TEST_RENDER_BACKEND") != "hardware":
        pytest.skip("set P6_TEST_RENDER_BACKEND=hardware to run the hardware provenance test")
    env = P6MetaDriveEnv(_backend_cfg(max_steps=2))
    try:
        obs = env.reset(0)
        assert env.renderer_mismatch is False, env.gl_renderer
        assert env.gl_renderer and "llvmpipe" not in env.gl_renderer.lower()
        means = {name: float(img.mean()) for name, img in obs.images.items()}
        assert len(means) == 6 and all(20.0 < m < 240.0 for m in means.values()), means
        assert all(float(img.std()) > 5.0 for img in obs.images.values())
    finally:
        env.close()

