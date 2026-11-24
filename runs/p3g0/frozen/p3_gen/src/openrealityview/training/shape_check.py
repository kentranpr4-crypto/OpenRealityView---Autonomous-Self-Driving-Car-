"""P3 CPU dry-run: build the LSS-BEV and the novel-view U-Net from the configs and push ONE batch through them.

    .venv/bin/python -m openrealityview.training.shape_check
    .venv/bin/python -m openrealityview.training.shape_check --scene examples/fixture/scenes/scene_0000 --index 3

What it does (CPU only; CUDA_VISIBLE_DEVICES is forced to empty before torch is imported)
    * camera-only inputs: RGB frames through ``datasets.replay.ReplayInferenceLoader`` (rgb, calibration, ego pose);
    * calibration from ``configs/cameras_6.yaml`` (the fixture's calibration.json is compared with it);
    * geometry: ``lift_scatter_index`` (frustum -> BEV cells) and ``ego_warp_grid`` (temporal warp), from the configs;
    * ONE forward pass in train mode (batch-norm statistics as in training), then ONE backward of a synthetic scalar
      (sum of the outputs). There is NO loss, NO optimizer, NO target, NO checkpoint write, NO training loop;
    * the novel-view U-Net is driven through the public ``NeuralRenderer.render`` path with the LSS state as BEV features.

Labels: the whole run is a SHAPE and WIRING check. Its numbers are NOT predictions. Output is NEURAL_UNTRAINED.
Exit codes: 0 all checks passed | 1 a check failed | 2 usage error or torch missing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TRAIN_CFG = REPO_ROOT / "configs" / "train_bev.yaml"
DEFAULT_RENDER_CFG = REPO_ROOT / "configs" / "renderer.yaml"
DEFAULT_RIG = REPO_ROOT / "configs" / "cameras_6.yaml"
DEFAULT_SCENE = REPO_ROOT / "examples" / "fixture" / "scenes" / "scene_0000"

EXIT_OK, EXIT_FAILED, EXIT_USAGE = 0, 1, 2


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return data


class _Check:
    """Collects named pass/fail checks so one failure does not hide the others."""

    def __init__(self) -> None:
        self.rows: List[Dict[str, Any]] = []

    def expect(self, name: str, got: Any, want: Any) -> None:
        ok = tuple(got) == tuple(want) if isinstance(want, (tuple, list)) else got == want
        self.rows.append({"check": name, "got": list(got) if isinstance(got, tuple) else got,
                          "want": list(want) if isinstance(want, tuple) else want, "ok": bool(ok)})

    def true(self, name: str, cond: bool, detail: str = "") -> None:
        self.rows.append({"check": name, "got": detail, "want": True, "ok": bool(cond)})

    @property
    def all_ok(self) -> bool:
        return all(r["ok"] for r in self.rows)


def _frames_to_tensor(frames: Sequence[Any], camera_names: Sequence[str], hw: Sequence[int]) -> np.ndarray:
    """(T, N, 3, h, w) float32 in [0, 1]. Area resampling 640x360 -> 256x144 (exact 0.4 scale)."""
    import cv2

    h, w = int(hw[0]), int(hw[1])
    out = np.zeros((len(frames), len(camera_names), 3, h, w), dtype=np.float32)
    for t, fr in enumerate(frames):
        for i, cam in enumerate(camera_names):
            img = np.asarray(fr.images[cam])
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            out[t, i] = img.transpose(2, 0, 1).astype(np.float32) / 255.0
    return out


def _unique_saved_bytes(store: Dict[int, int]) -> int:
    return int(sum(store.values()))


def run(train_cfg_path: Path = DEFAULT_TRAIN_CFG, render_cfg_path: Path = DEFAULT_RENDER_CFG,
        rig_path: Path = DEFAULT_RIG, scene_dir: Path = DEFAULT_SCENE, index: Optional[int] = None,
        latency_iters: int = 3) -> Dict[str, Any]:
    """Run every check. Raises ImportError if torch is missing. Returns a report dict (see ``main``).

    The CLI (``main``) hides CUDA before torch is imported. Library callers (tests) run under the same CPU-only
    contract: every model and tensor here is created on the CPU, and no ``.cuda()`` call exists in this module."""
    import torch

    from ..datasets.replay import ReplayInferenceLoader
    from ..geometry import load_rig
    from ..geometry.projection import K_from_fov, chase_camera_pose
    from ..geometry.warp import BevGridSpec, relative_ego_transform
    from ..models.lss_bev import LSSBEV, depth_bin_values, ego_warp_grid, lift_scatter_index
    from ..models.novel_view_unet import NovelViewUNet
    from ..rendering.neural_renderer import NeuralRenderer, VirtualViewRequest
    from ..training.budget import lss_bev_budget, novel_view_unet_budget

    torch.manual_seed(0)
    chk = _Check()
    tcfg = _load_yaml(train_cfg_path)
    rcfg = _load_yaml(render_cfg_path)
    rig = load_rig(rig_path)
    cams: List[str] = list(tcfg["data"]["camera_names"])
    T = int(tcfg["data"]["temporal_frames"])
    H, W = (int(v) for v in tcfg["data"]["image_hw"])
    spec = BevGridSpec.from_dict(tcfg["grid"])
    state_spec = BevGridSpec(spec.x_min, spec.x_max, spec.y_min, spec.y_max,
                             spec.resolution * int(tcfg["model"]["bev_stride"]))
    depth_vals = depth_bin_values(float(tcfg["model"]["depth"]["min_m"]),
                                  float(tcfg["model"]["depth"]["max_m"]),
                                  int(tcfg["model"]["depth"]["num_bins"]))

    # ---------------------------------------------------------------- camera-only data (no targets read)
    loader = ReplayInferenceLoader(scene_dir)
    if index is None:
        index = T - 1
    frames = loader.history(index, T)
    chk.expect("history length equals temporal_frames", len(frames), T)
    chk.expect("camera names in fixture equal config", tuple(loader.camera_names), tuple(cams))
    # fixture calibration (per scene) versus the YAML rig used for the lift
    max_k_err, max_T_err = 0.0, 0.0
    for name in cams:
        fx = loader.rig.cameras[name].intrinsics
        K_scene = np.array([[fx.fx, 0, fx.cx], [0, fx.fy, fx.cy], [0, 0, 1.0]])
        max_k_err = max(max_k_err, float(np.abs(K_scene - rig[name].K).max()))
        max_T_err = max(max_T_err, float(np.abs(loader.rig.cameras[name].T_ego_camera.matrix() - rig[name].T_ego_cam).max()))
    chk.true("fixture calibration equals configs/cameras_6.yaml (K, T_ego_cam)",
             max_k_err < 1e-6 and max_T_err < 1e-6, f"max |dK|={max_k_err:.2e}, max |dT|={max_T_err:.2e}")

    img_np = _frames_to_tensor(frames, cams, (H, W))                  # (T, N, 3, H, W)
    images = torch.from_numpy(img_np).unsqueeze(0)                    # (1, T, N, 3, H, W)

    poses = [fr.timestamp.ego.T_world_ego.matrix() for fr in frames]
    grids = np.stack([ego_warp_grid(state_spec, relative_ego_transform(poses[t], poses[t - 1]))
                      for t in range(1, T)]).astype(np.float32)        # (T-1, R_s, C_s, 2)
    warp_grids = torch.from_numpy(grids)

    # ---------------------------------------------------------------- LSS-BEV
    model = LSSBEV.from_config(tcfg)
    model.train()
    Hf, Wf = model.feat_hw
    C, D = model.context_channels, model.depth_bins
    scatter = lift_scatter_index(rig, cams, spec, (Hf, Wf), (H, W), depth_vals)
    idx = torch.from_numpy(scatter)
    chk.expect("scatter index shape (N, D, Hf, Wf)", tuple(scatter.shape), (len(cams), D, Hf, Wf))
    chk.expect("feature map Hf x Wf equals ceil(input / 8)", (Hf, Wf), ((H + 7) // 8, (W + 7) // 8))

    shapes: Dict[str, Any] = {}
    hooks = []
    hooked: Dict[str, Any] = {}
    for name in ("bev_enc", "gru", "heads"):
        mod = getattr(model, name)
        hooks.append(mod.register_forward_hook(
            lambda m, i, o, n=name: hooked.__setitem__(n, tuple(o.shape))))

    lift = model.lift(images)
    shapes["images (B,T,N,3,H,W)"] = tuple(images.shape)
    shapes["features (B*T*N, C+D, Hf, Wf)"] = tuple(lift["features"].shape)
    shapes["depth_prob (B*T*N, D, Hf, Wf)"] = tuple(lift["depth_prob"].shape)
    shapes["frustum (B,T,N,C,D,Hf,Wf)"] = tuple(lift["frustum"].shape)
    chk.expect("features shape", tuple(lift["features"].shape), (T * len(cams), C + D, Hf, Wf))
    chk.expect("frustum shape", tuple(lift["frustum"].shape), (1, T, len(cams), C, D, Hf, Wf))
    depth_sum = lift["depth_prob"].detach().sum(dim=1)
    chk.true("depth distribution sums to 1 over bins", bool(torch.allclose(depth_sum, torch.ones_like(depth_sum), atol=1e-5)),
             f"max |sum-1| = {float((depth_sum - 1).abs().max()):.2e}")

    bev0 = model.splat(lift["frustum"][:, 0], idx)
    shapes["splat BEV per frame (B,C,R,Cc) @0.25m"] = tuple(bev0.shape)
    chk.expect("BEV splat shape equals configs/bev.yaml grid", tuple(bev0.shape), (1, C, spec.rows, spec.cols))
    chk.expect("BEV grid rows x cols is 240 x 160 at 0.25 m", (spec.rows, spec.cols), (240, 160))

    # full forward with a saved-tensor counter (measures what autograd keeps for backward; fp32, B=1)
    from torch.autograd.graph import saved_tensors_hooks

    saved: Dict[int, int] = {}

    def _pack(t: Any) -> Any:
        try:
            saved[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
        except Exception:  # pragma: no cover - non-storage tensors
            pass
        return t

    with saved_tensors_hooks(_pack, lambda t: t):
        out = model(images, idx, warp_grids)
    for h in hooks:
        h.remove()
    shapes["BEV encoder out (B,bev_c,R_s,C_s)"] = hooked["bev_enc"]
    shapes["ConvGRU hidden (B,gru,R_s,C_s)"] = hooked["gru"]
    shapes["heads at state grid (B,11,R_s,C_s)"] = hooked["heads"]
    chk.expect("BEV encoder output at 0.5 m", hooked["bev_enc"], (1, tcfg["model"]["bev_channels"],
                                                                  spec.rows // 2, spec.cols // 2))
    chk.expect("ConvGRU hidden at 0.5 m", hooked["gru"], (1, tcfg["model"]["gru_hidden"],
                                                          spec.rows // 2, spec.cols // 2))
    K_sem = int(tcfg["model"]["heads"]["semantic_occupancy_classes"])
    shapes["output drivable (B,1,R,C) @0.25m"] = tuple(out["drivable"].shape)
    shapes["output semantic (B,K,R,C) @0.25m"] = tuple(out["semantic"].shape)
    chk.expect("output drivable", tuple(out["drivable"].shape), (1, 1, spec.rows, spec.cols))
    chk.expect("output dynamic", tuple(out["dynamic"].shape), (1, 1, spec.rows, spec.cols))
    chk.expect("output semantic", tuple(out["semantic"].shape), (1, K_sem, spec.rows, spec.cols))
    chk.expect("output uncertainty", tuple(out["uncertainty"].shape), (1, 1, spec.rows, spec.cols))
    finite_out = all(bool(torch.isfinite(v).all()) for v in out.values())
    chk.true("forward outputs finite", finite_out)

    # one backward of a synthetic scalar (NOT a loss; no targets; no optimizer step)
    synth = sum(v.mean() for v in out.values())
    synth.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    n_params = sum(p.numel() for p in model.parameters())
    chk.true("every parameter received a gradient", len(grads) == len(list(model.parameters())),
             f"{len(grads)} of {len(list(model.parameters()))}")
    chk.true("all gradients finite", all(bool(torch.isfinite(g).all()) for g in grads))
    model.zero_grad(set_to_none=True)

    analytic = lss_bev_budget(tcfg)
    chk.expect("LSS torch param count equals analytic budget (budget.py)", n_params, analytic.params)
    chk.true("all LSS parameters are on CPU", all(p.device.type == "cpu" for p in model.parameters()))
    lss_saved_bytes = _unique_saved_bytes(saved)

    # latency (eval, no grad, B=1, configured T and resolution); few iterations, p50 reported
    model.eval()
    lat = []
    with torch.no_grad():
        model(images, idx, warp_grids)  # warm-up
        for _ in range(latency_iters):
            t0 = time.perf_counter()
            model(images, idx, warp_grids)
            lat.append((time.perf_counter() - t0) * 1e3)
    lss_lat_p50 = float(np.percentile(lat, 50))

    # ---------------------------------------------------------------- novel-view U-Net via the public renderer
    renderer = NeuralRenderer(rcfg, backend="torch")
    with torch.no_grad():
        model.eval()
        # hidden state after the last frame: re-run the recurrence once to capture it (cheap at B=1)
        ff = model.lift(images)["frustum"]
        h_state = None
        for t in range(T):
            x_t = model.bev_enc(model.splat(ff[:, t], idx))
            if h_state is None:
                h_state = x_t.new_zeros(x_t.shape[0], model.gru_hidden, x_t.shape[2], x_t.shape[3])
            else:
                g = warp_grids[t - 1].unsqueeze(0).expand(1, -1, -1, -1)
                h_state = torch.nn.functional.grid_sample(h_state, g, mode="bilinear",
                                                          padding_mode="zeros", align_corners=False)
            h_state = model.gru(x_t, h_state)
        state_np = h_state[0].numpy().astype(np.float32)
    chk.expect("LSS state as renderer BEV features (C, R, C) at 0.5 m", tuple(state_np.shape),
               (rcfg["bev_features"]["channels"], *renderer.bev_spec.shape))

    ego_now = poses[-1]
    K = K_from_fov(int(rcfg["output"]["width"]), int(rcfg["output"]["height"]), float(rcfg["output"]["fov_h_deg_default"]))
    T_wv = chase_camera_pose(ego_now, yaw_deg=0.0, pitch_deg=35.0,
                             height_m=float(rcfg["output"]["camera_height_m_default"]), follow_distance_m=12.0)
    req = VirtualViewRequest(T_world_virtual=T_wv, T_world_ego=ego_now, K=K,
                             width=int(rcfg["output"]["width"]), height=int(rcfg["output"]["height"]))
    t0 = time.perf_counter()
    img, info = renderer.render(state_np, req, visibility=None)
    render_ms = (time.perf_counter() - t0) * 1e3
    chk.expect("renderer output image shape (288, 512, 3)", tuple(img.shape), (288, 512, 3))
    chk.expect("renderer output dtype uint8", str(img.dtype), "uint8")
    chk.expect("renderer backend is torch_random", info["backend"], "torch_random")
    chk.true("renderer label is NEURAL_UNTRAINED", info["mode"] == "NEURAL_UNTRAINED" and "NEURAL_UNTRAINED" in info["label"])
    chk.expect("renderer weights label", info["weights"], "random_untrained")
    unet_params = int(info["num_params"])
    chk.expect("U-Net torch param count equals analytic budget", unet_params,
               novel_view_unet_budget(rcfg).params)
    unet_lat = []
    shapes["U-Net input bev_virtual (C,288,512)"] = (rcfg["bev_features"]["channels"], 288, 512)
    shapes["U-Net output rgb (B,3,288,512) in [0,1]"] = (1, 3, 288, 512)

    # U-Net saved-activation bytes at the configured output size (B=1, train mode)
    unet = NovelViewUNet(**{k: rcfg["novel_view_unet"][k] for k in (
        "in_bev_channels", "in_prev_image_channels", "in_visibility_channels", "pose_dim", "six_view_dim",
        "view_code_dim", "base_width", "gru_hidden", "out_channels")}, init="he_normal")
    unet.train()
    usaved: Dict[int, int] = {}

    def _pack_u(t: Any) -> Any:
        try:
            usaved[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
        except Exception:  # pragma: no cover
            pass
        return t

    with saved_tensors_hooks(_pack_u, lambda t: t):
        rgb, st = unet(torch.zeros(1, rcfg["novel_view_unet"]["in_bev_channels"], 288, 512),
                       torch.zeros(1, 3, 288, 512), torch.zeros(1, 1, 288, 512),
                       torch.zeros(1, rcfg["novel_view_unet"]["pose_dim"]),
                       torch.zeros(1, 6, rcfg["novel_view_unet"]["six_view_dim"]), None)
    rgb.sum().backward()
    chk.expect("U-Net rgb shape", tuple(rgb.shape), (1, 3, 288, 512))
    chk.expect("U-Net recurrent state shape (B,gru,H/8,W/8)", tuple(st.shape),
               (1, rcfg["novel_view_unet"]["gru_hidden"], 36, 64))
    unet_saved_bytes = _unique_saved_bytes(usaved)

    with torch.no_grad():
        unet.eval()
        unet(torch.zeros(1, 32, 288, 512), torch.zeros(1, 3, 288, 512), torch.zeros(1, 1, 288, 512),
             torch.zeros(1, 16), torch.zeros(1, 6, 64), None)
        for _ in range(latency_iters):
            t0 = time.perf_counter()
            unet(torch.zeros(1, 32, 288, 512), torch.zeros(1, 3, 288, 512), torch.zeros(1, 1, 288, 512),
                 torch.zeros(1, 16), torch.zeros(1, 6, 64), None)
            unet_lat.append((time.perf_counter() - t0) * 1e3)
    unet_lat_p50 = float(np.percentile(unet_lat, 50))

    return {
        "label": "SHAPE_AND_WIRING_CHECK on SYNTHETIC_FIXTURE; NEURAL_UNTRAINED outputs; NOT a prediction",
        "torch_version": torch.__version__,
        "device": "cpu",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch_threads": int(torch.get_num_threads()),
        "scene": str(scene_dir),
        "frame_index": int(index),
        "frame_ids": [int(f.frame_id) for f in frames],
        "calibration_max_abs_err": {"K": max_k_err, "T_ego_cam": max_T_err},
        "shapes": {k: list(v) if isinstance(v, tuple) else v for k, v in shapes.items()},
        "lss_params": n_params,
        "lss_params_analytic": analytic.params,
        "unet_params": unet_params,
        "lss_saved_bytes_fp32_B1": lss_saved_bytes,
        "lss_saved_bytes_analytic_fp32_B1": int(analytic.saved_elems_per_sample * 4),
        "unet_saved_bytes_fp32_B1": unet_saved_bytes,
        "lss_forward_cpu_ms_p50_eval": lss_lat_p50,
        "lss_forward_cpu_ms_all": [round(x, 2) for x in lat],
        "unet_forward_cpu_ms_p50_eval": unet_lat_p50,
        "unet_forward_cpu_ms_all": [round(x, 2) for x in unet_lat],
        "renderer_end_to_end_ms": render_ms,
        "checks": chk.rows,
        "all_checks_passed": chk.all_ok,
    }


def _print_report(rep: Dict[str, Any]) -> None:
    print("== P3 shape check (CPU, no optimizer, no targets) ==")
    print(rep["label"])
    print(f"torch {rep['torch_version']} | device {rep['device']} | CUDA_VISIBLE_DEVICES='{rep['cuda_visible_devices']}' "
          f"| torch threads {rep['torch_threads']}")
    print(f"scene {rep['scene']} frames {rep['frame_ids']} (index {rep['frame_index']})")
    print(f"fixture calibration vs cameras_6.yaml: max |dK| {rep['calibration_max_abs_err']['K']:.2e}, "
          f"max |dT_ego_cam| {rep['calibration_max_abs_err']['T_ego_cam']:.2e}")
    print("-- shapes")
    for k, v in rep["shapes"].items():
        print(f"   {k:<48} {v}")
    print("-- checks")
    for r in rep["checks"]:
        mark = "PASS" if r["ok"] else "FAIL"
        print(f"   [{mark}] {r['check']}  got={r['got']}  want={r['want']}")
    print(f"-- params: LSS {rep['lss_params']:,} (analytic {rep['lss_params_analytic']:,}); U-Net {rep['unet_params']:,}")
    print(f"-- saved-for-backward bytes, fp32, B=1: LSS measured {rep['lss_saved_bytes_fp32_B1']/1e6:.1f} MB "
          f"(budget analytic {rep['lss_saved_bytes_analytic_fp32_B1']/1e6:.1f} MB); "
          f"U-Net measured {rep['unet_saved_bytes_fp32_B1']/1e6:.1f} MB")
    print(f"-- CPU latency, eval, B=1 (p50 of {len(rep['lss_forward_cpu_ms_all'])} iters, shared machine): "
          f"LSS {rep['lss_forward_cpu_ms_p50_eval']:.0f} ms, U-Net 288x512 {rep['unet_forward_cpu_ms_p50_eval']:.0f} ms; "
          f"renderer end-to-end (incl. ground sampling) {rep['renderer_end_to_end_ms']:.0f} ms")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="openrealityview.training.shape_check",
                                     description="CPU-only P3 shape dry-run (one batch, no optimizer, no targets).")
    parser.add_argument("--config", default=str(DEFAULT_TRAIN_CFG))
    parser.add_argument("--renderer-config", default=str(DEFAULT_RENDER_CFG))
    parser.add_argument("--rig", default=str(DEFAULT_RIG))
    parser.add_argument("--scene", default=str(DEFAULT_SCENE))
    parser.add_argument("--index", type=int, default=None, help="frame index of the current frame (default T-1)")
    parser.add_argument("--json", default=None, help="also write the report as JSON to this path")
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return EXIT_USAGE if exc.code not in (0, None) else 0
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        import torch  # noqa: F401
    except ImportError:
        print("error: torch is not installed in this environment (see docs/logs/p25_e_install_torch_cpu.log).")
        return EXIT_USAGE
    try:
        rep = run(Path(args.config), Path(args.renderer_config), Path(args.rig), Path(args.scene),
                  args.index)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"error: {exc}")
        return EXIT_USAGE
    _print_report(rep)
    if args.json:
        Path(args.json).write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    print(f"RESULT: {'PASS' if rep['all_checks_passed'] else 'FAIL'}")
    return EXIT_OK if rep["all_checks_passed"] else EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
