"""Analytic budgets for the GATED learned pipeline: parameters, MACs, activations, VRAM, storage, GPU-hours.

Everything here is pure Python arithmetic. It does NOT import torch, does NOT touch a GPU and does NOT
launch anything, so `--dry-run` can run on any machine.

Labelling
    Parameter and MAC counts are EXACT for the architecture as written in ``models/`` (each layer is
    listed below and mirrored in the torch code; a torch-gated test cross-checks the totals when torch
    is installed). Activation memory, VRAM, storage, throughput and GPU-hours are ESTIMATES with the
    formulas and assumptions printed by :func:`format_report`. They are NOT measurements.

Architecture mirror (see models/lss_bev.py and models/novel_view_unet.py)
    Conv2d(bias=False)+BatchNorm2d : params = cin*cout*k*k + 2*cout
    Conv2d(bias=True)              : params = cin*cout*k*k + cout
    ConvGRU (3 gates, k x k)       : params = 3 * ((cin + h) * h * k*k + h)
    Linear                         : params = cin*cout + cout
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "LayerCount",
    "ModelBudget",
    "lss_bev_budget",
    "novel_view_unet_budget",
    "numpy_fallback_param_count",
    "vram_gb",
    "storage_gb",
    "gpu_hours",
    "build_report",
    "format_report",
    "DATASET_PLANS",
    "ADAM_STATE_BYTES_PER_PARAM",
    "NEURAL_SCALE_1B_PARAMS",
    "MEASURED_CPU_SAVED_BYTES_FP32_B1",
]

#: fp32 weight + fp32 grad + Adam m + Adam v = 4 * 4 bytes per parameter (AMP keeps fp32 master weights).
ADAM_STATE_BYTES_PER_PARAM = 16
#: Planning constant: a "~1B-parameter" model named in the spec.
NEURAL_SCALE_1B_PARAMS = 1_000_000_000
#: Fit threshold: an estimate must leave margin on the 4 GB laptop GPU (the desktop also draws VRAM).
FIT_TARGET_GB = 3.5

#: MEASURED on this CPU (torch 2.14.1+cpu, fp32, B=1, one training-mode forward): bytes of unique tensor storage kept
#: for backward (torch saved_tensors_hooks). Source: docs/logs/p25_e_shape_check.json, produced by
#: training/shape_check.py. This is NOT a GPU measurement: fp16 autocast on the RTX 3050 is not measured.
MEASURED_CPU_SAVED_BYTES_FP32_B1 = {
    "lss_bev_small": 345_161_600,
    "novel_view_unet": 231_652_608,
}

#: Planning-only dataset sizes (ASSUMPTIONS, not collected data). scenes x frames per scene.
DATASET_PLANS: Dict[str, Tuple[int, int]] = {
    "pilot_20_scenes": (20, 100),
    "medium_100_scenes": (100, 200),
}


@dataclass(frozen=True)
class LayerCount:
    """One layer: parameters (counted once), MACs and saved activation elements PER UNIT.

    ``mult`` is how many units of this layer run per training sample (e.g. 6 cameras x T frames).
    """

    name: str
    params: int
    macs: int
    saved: int
    mult: int = 1


@dataclass
class ModelBudget:
    name: str
    layers: List[LayerCount] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def params(self) -> int:
        return sum(l.params for l in self.layers)

    @property
    def macs_per_sample(self) -> int:
        return sum(l.macs * l.mult for l in self.layers)

    @property
    def saved_elems_per_sample(self) -> int:
        return sum(l.saved * l.mult for l in self.layers)

    @property
    def fwd_gflops_per_sample(self) -> float:
        return 2.0 * self.macs_per_sample / 1e9

    @property
    def train_gflops_per_sample(self) -> float:
        # forward + backward ~= 3x forward (standard approximation, ESTIMATE)
        return 3.0 * self.fwd_gflops_per_sample

    def grouped_params(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for l in self.layers:
            key = l.name.split(".")[0]
            out[key] = out.get(key, 0) + l.params
        return out


# ---------------------------------------------------------------------------------------------
# layer helpers
# ---------------------------------------------------------------------------------------------

def _conv(name: str, cin: int, cout: int, k: int, h: int, w: int, *, stride: int = 1,
          bn: bool = True, bias: bool = False, mult: int = 1) -> LayerCount:
    """Conv2d (+ optional BatchNorm). ``h, w`` are OUTPUT spatial dims."""
    params = cin * cout * k * k + (cout if bias else 0) + (2 * cout if bn else 0)
    macs = cin * cout * k * k * h * w
    h_in, w_in = h * stride, w * stride
    saved = (3 if bn else 2) * cout * h * w + cin * h_in * w_in  # conv out, bn out, relu out, input
    return LayerCount(name, params, macs, saved, mult)


def _gru(name: str, cin: int, hid: int, k: int, h: int, w: int, mult: int = 1) -> LayerCount:
    params = 3 * ((cin + hid) * hid * k * k + hid)
    macs = 3 * (cin + hid) * hid * k * k * h * w
    saved = 8 * hid * h * w + (cin + hid) * h * w
    return LayerCount(name, params, macs, saved, mult)


def _linear(name: str, cin: int, cout: int, mult: int = 1) -> LayerCount:
    return LayerCount(name, cin * cout + cout, cin * cout, cout, mult)


def _out_hw(h: int, w: int, stride: int) -> Tuple[int, int]:
    """Output size of a k=3, pad=1 conv with the given stride (ceil division)."""
    return (h + stride - 1) // stride, (w + stride - 1) // stride


def _need(cfg: Mapping[str, Any], *keys: str) -> Any:
    cur: Any = cfg
    for k in keys:
        if not isinstance(cur, Mapping) or k not in cur:
            raise KeyError(f"config is missing key {'.'.join(keys)!r}")
        cur = cur[k]
    return cur


# ---------------------------------------------------------------------------------------------
# LSS-BEV (models/lss_bev.py)
# ---------------------------------------------------------------------------------------------

def lss_bev_budget(train_cfg: Mapping[str, Any]) -> ModelBudget:
    """Analytic budget of the LSS-BEV model built from ``configs/train_bev.yaml``."""
    from ..geometry.warp import BevGridSpec  # numpy-only import

    grid = BevGridSpec.from_dict(_need(train_cfg, "grid"))
    H, W = [int(v) for v in _need(train_cfg, "data", "image_hw")]
    T = int(_need(train_cfg, "data", "temporal_frames"))
    N = len(_need(train_cfg, "data", "camera_names"))
    chans = [int(c) for c in _need(train_cfg, "model", "backbone", "channels")]
    if len(chans) != 4:
        raise ValueError("model.backbone.channels must have 4 entries (stem, b1, b2, b3)")
    c1, c2, c3, c4 = chans
    D = int(_need(train_cfg, "model", "depth", "num_bins"))
    C = int(_need(train_cfg, "model", "context_channels"))
    bev_c = int(_need(train_cfg, "model", "bev_channels"))
    hid = int(_need(train_cfg, "model", "gru_hidden"))
    bev_stride = int(_need(train_cfg, "model", "bev_stride"))
    K = int(_need(train_cfg, "model", "heads", "semantic_occupancy_classes"))
    head_out = int(_need(train_cfg, "model", "heads", "drivable")) + \
        int(_need(train_cfg, "model", "heads", "dynamic_occupancy")) + K + \
        int(_need(train_cfg, "model", "heads", "uncertainty"))

    b = ModelBudget(name="lss_bev_small")
    # --- image backbone, shared across cameras, run for N cameras x T frames
    h1, w1 = _out_hw(H, W, 2)
    h2, w2 = _out_hw(h1, w1, 2)
    h3, w3 = _out_hw(h2, w2, 2)
    b.layers += [
        _conv("backbone.stem", 3, c1, 3, h1, w1, stride=2, mult=N * T),
        _conv("backbone.block1", c1, c2, 3, h2, w2, stride=2, mult=N * T),
        _conv("backbone.block2", c2, c3, 3, h3, w3, stride=2, mult=N * T),
        _conv("backbone.block3", c3, c4, 3, h3, w3, stride=1, mult=N * T),
        _conv("backbone.neck_1x1", c4, C + D, 1, h3, w3, bn=False, bias=True, mult=N * T),
    ]
    # --- lift + splat: outer product depth-prob x context, then scatter-add into BEV (no params)
    frustum = N * D * C * h3 * w3
    b.layers.append(LayerCount("lift_splat.frustum_outer_and_scatter", 0, 2 * frustum, 2 * frustum, mult=T))
    # --- BEV encoder on the splatted grid (stride bev_stride) -> temporal state grid
    rows, cols = grid.rows, grid.cols
    sh, sw = _out_hw(rows, cols, bev_stride)
    b.layers.append(_conv("bev_encoder.conv_s2", C, bev_c, 3, sh, sw, stride=bev_stride, mult=T))
    # --- ConvGRU temporal fusion at the state grid (ego-warped hidden state)
    b.layers.append(_gru("temporal.convgru", bev_c, hid, 3, sh, sw, mult=T))
    # --- heads (1x1) at the state grid; bilinear x2 upsampling to the grid is parameter-free
    b.layers.append(LayerCount("heads.1x1", hid * head_out + head_out,
                               hid * head_out * sh * sw, head_out * sh * sw, mult=1))
    b.notes.append(f"BEV grid {rows}x{cols} @ {grid.resolution} m; temporal state {sh}x{sw} "
                   f"@ {grid.resolution * bev_stride} m; feature map {h3}x{w3} per camera; "
                   f"depth bins D={D}; context C={C}.")
    return b


# ---------------------------------------------------------------------------------------------
# Novel-view U-Net (models/novel_view_unet.py)
# ---------------------------------------------------------------------------------------------

def novel_view_unet_budget(renderer_cfg: Mapping[str, Any], out_hw: Tuple[int, int] = (288, 512),
                           n_cams: int = 6) -> ModelBudget:
    """Analytic budget of the conditional recurrent novel-view U-Net (one rendered view per step)."""
    u = _need(renderer_cfg, "novel_view_unet")
    bev_c = int(u["in_bev_channels"])
    prev_c = int(u["in_prev_image_channels"])
    vis_c = int(u["in_visibility_channels"])
    pose_dim = int(u["pose_dim"])
    six = int(u["six_view_dim"])
    vdim = int(u["view_code_dim"])
    w = int(u["base_width"])
    gh = int(u["gru_hidden"])
    out_c = int(u["out_channels"])
    H, W = out_hw
    in_c = bev_c + prev_c + vis_c

    e0 = (H, W)
    e1 = _out_hw(*e0, 2)
    e2 = _out_hw(*e1, 2)
    e3 = _out_hw(*e2, 2)
    bh, bw = e3
    c0, c1, c2, c3 = w, 2 * w, 4 * w, 8 * w

    def double_conv(name: str, cin: int, cout: int, hw: Tuple[int, int]) -> List[LayerCount]:
        h, ww = hw
        return [_conv(f"{name}.conv1", cin, cout, 3, h, ww, bn=True),
                _conv(f"{name}.conv2", cout, cout, 3, h, ww, bn=True)]

    b = ModelBudget(name="novel_view_unet")
    # conditioning MLPs (pose and six-view code), applied once per rendered view
    b.layers += [
        _linear("cond.pose_mlp1", pose_dim, vdim),
        _linear("cond.pose_mlp2", vdim, vdim),
        _linear("cond.six_view_proj", n_cams * six, vdim),
        _linear("cond.bottleneck_inject", vdim, c3),
    ]
    # encoder
    b.layers += double_conv("enc0", in_c, c0, e0)
    b.layers += double_conv("enc1", c0, c1, e1)
    b.layers += double_conv("enc2", c1, c2, e2)
    b.layers += double_conv("enc3", c2, c3, e3)
    # recurrent bottleneck: ConvGRU(hidden=gh) + 1x1 fuse back to c3 channels (residual)
    b.layers.append(_gru("recurrent.convgru", c3, gh, 3, bh, bw))
    b.layers.append(_conv("recurrent.fuse_1x1", gh, c3, 1, bh, bw, bn=False, bias=True))
    # decoder: bilinear upsample (no params), concat skip, DoubleConv
    b.layers += double_conv("dec2", c3 + c2, c2, e2)
    b.layers += double_conv("dec1", c2 + c1, c1, e1)
    b.layers += double_conv("dec0", c1 + c0, c0, e0)
    b.layers.append(_conv("out.conv_1x1", c0, out_c, 1, H, W, bn=False, bias=True))
    b.notes.append(f"output {H}x{W}; encoder widths {c0},{c1},{c2},{c3}; bottleneck {bh}x{bw}; "
                   f"input channels {in_c} = bev {bev_c} + prev {prev_c} + visibility {vis_c}.")
    return b


def numpy_fallback_param_count(renderer_cfg: Mapping[str, Any]) -> int:
    """Parameter count of the NumPy random-weight fallback (rendering/neural_renderer.py)."""
    nf = _need(renderer_cfg, "numpy_fallback")
    bev_c = int(_need(renderer_cfg, "bev_features", "channels"))
    cin = bev_c + int(nf["extra_input_channels"])
    h1, h2 = [int(v) for v in nf["hidden_channels"]]
    return (cin * h1 * 9 + h1) + (h1 * h2 * 9 + h2) + (h2 * 3 + 3)


# ---------------------------------------------------------------------------------------------
# resource estimates (ESTIMATES)
# ---------------------------------------------------------------------------------------------

def vram_gb(params: int, saved_elems_per_sample: int, batch: int, act_bytes: int,
            context_overhead_gb: float) -> float:
    """ESTIMATE: CUDA context overhead + (weights, grads, Adam states) + saved activations.

    Uses 1 GB = 1e9 bytes. Ignores cuDNN workspace beyond ``context_overhead_gb`` and fragmentation.
    """
    states = params * ADAM_STATE_BYTES_PER_PARAM
    acts = saved_elems_per_sample * batch * act_bytes
    return context_overhead_gb + (states + acts) / 1e9


def storage_gb(scenes: int, frames_per_scene: int, n_cams: int, jpg_kb_cam: float,
               teacher_views: int = 0, jpg_kb_teacher: float = 0.0,
               depth_fp16_kb_per_cam: float = 0.0) -> float:
    """ESTIMATE of on-disk size of a dataset (1 GB = 1e9 bytes). JPEG sizes are ASSUMPTIONS, not measured."""
    per_frame_kb = n_cams * (jpg_kb_cam + depth_fp16_kb_per_cam) + teacher_views * jpg_kb_teacher
    return scenes * frames_per_scene * per_frame_kb / 1e6


def gpu_hours(samples_total: float, train_gflops_per_sample: float, tflops_effective: float) -> float:
    """ESTIMATE: hours = samples * (GFLOP per sample) / (effective TFLOP/s * 1e3 GFLOP/s) / 3600."""
    if tflops_effective <= 0:
        raise ValueError("effective TFLOP/s must be positive")
    seconds = samples_total * train_gflops_per_sample / (tflops_effective * 1e3)
    return seconds / 3600.0


# ---------------------------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------------------------

def build_report(kind: str, cfg: Mapping[str, Any], renderer_cfg: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Build the full budget report for ``kind`` in {"bev", "renderer"} from loaded YAML dicts."""
    if kind == "bev":
        model = lss_bev_budget(cfg)
        bi = _need(cfg, "budget_inputs")
        prec_bytes = {"fp16": 2, "fp32": 4}
        bsz = [1, 2, 4]
        ctx = float(bi["context_overhead_gb"])
        mem_total = float(bi["gpu_total_mem_gb"])
        tf_lo, tf_hi = [float(v) for v in bi["effective_tflops_range"]]
        n_cams = len(_need(cfg, "data", "camera_names"))
        extra = {}
    elif kind == "renderer":
        if renderer_cfg is None:
            raise ValueError("renderer report needs renderer_cfg")
        model = novel_view_unet_budget(renderer_cfg, (int(_need(renderer_cfg, "output", "height")),
                                                      int(_need(renderer_cfg, "output", "width"))))
        bi = _need(renderer_cfg, "budget_inputs")
        prec_bytes = {"fp16": 2, "fp32": 4}
        bsz = [1, 2, 4]
        ctx = float(bi["context_overhead_gb"])
        mem_total = float(bi["gpu_total_mem_gb"])
        tf_lo, tf_hi = [float(v) for v in bi["effective_tflops_range"]]
        n_cams = 6
        extra = {"numpy_fallback_params": numpy_fallback_param_count(renderer_cfg)}
    else:
        raise ValueError("kind must be 'bev' or 'renderer'")

    vram: Dict[str, Dict[str, float]] = {}
    for prec, nbytes in prec_bytes.items():
        vram[prec] = {f"batch{b}_gb": round(vram_gb(model.params, model.saved_elems_per_sample, b, nbytes, ctx), 3)
                      for b in bsz}
    fits = {}
    for prec in prec_bytes:
        best = max([b for b in bsz if vram[prec][f"batch{b}_gb"] <= FIT_TARGET_GB], default=0)
        fits[prec] = best
    plans = {}
    for name, (scenes, frames) in DATASET_PLANS.items():
        # ASSUMPTION: 640x360 JPEG ~60 KB/cam at q90; teacher 512x288 ~40 KB; 4 teacher views/frame.
        plans[name] = {
            "scenes": scenes,
            "frames_per_scene": frames,
            "rgb_storage_gb": round(storage_gb(scenes, frames, n_cams, 60.0), 3),
            "rgb_plus_teacher_views_gb": round(storage_gb(scenes, frames, n_cams, 60.0, 4, 40.0), 3),
            # depth float16 640x360 = 460.8 KB per camera per frame (if stored at full resolution)
            "rgb_plus_teacher_plus_depth_fp16_gb": round(
                storage_gb(scenes, frames, n_cams, 60.0, 4, 40.0, depth_fp16_kb_per_cam=460.8), 3),
        }
    calib: Optional[Dict[str, Any]] = None
    measured = MEASURED_CPU_SAVED_BYTES_FP32_B1.get(model.name)
    if measured is not None:
        analytic_bytes = model.saved_elems_per_sample * 4
        cal_vram = {f"batch{b}_gb": round(ctx + (model.params * ADAM_STATE_BYTES_PER_PARAM + measured * b) / 1e9, 3)
                    for b in bsz}
        calib = {
            "source": "MEASURED on CPU, torch 2.14.1+cpu, fp32, B=1 (docs/logs/p25_e_shape_check.json); not a GPU measurement",
            "measured_saved_gb_fp32_B1": round(measured / 1e9, 3),
            "analytic_saved_gb_fp32_B1": round(analytic_bytes / 1e9, 3),
            "measured_over_analytic": round(measured / analytic_bytes, 3),
            "vram_fp32_calibrated_ESTIMATE_gb": cal_vram,
            "largest_batch_fp32_calibrated_ESTIMATE": max(
                [b for b in bsz if cal_vram[f"batch{b}_gb"] <= FIT_TARGET_GB], default=0),
        }
    samples_default = DATASET_PLANS["medium_100_scenes"][0] * DATASET_PLANS["medium_100_scenes"][1]
    epochs = int(_need(cfg, "schedule", "epochs")) if kind == "bev" else int(_need(renderer_cfg, "training", "schedule", "epochs"))
    hours_lo_eff = gpu_hours(samples_default * epochs, model.train_gflops_per_sample, tf_hi)
    hours_hi_eff = gpu_hours(samples_default * epochs, model.train_gflops_per_sample, tf_lo)
    infer_ms_lo = model.fwd_gflops_per_sample / (tf_hi * 1e3) * 1e3
    infer_ms_hi = model.fwd_gflops_per_sample / (tf_lo * 1e3) * 1e3
    return {
        "kind": kind,
        "model": model.name,
        "params_total": model.params,
        "params_by_group": model.grouped_params(),
        "fwd_gmacs_per_sample": round(model.macs_per_sample / 1e9, 3),
        "fwd_gflops_per_sample": round(model.fwd_gflops_per_sample, 3),
        "train_gflops_per_sample": round(model.train_gflops_per_sample, 3),
        "saved_activation_elems_per_sample_M": round(model.saved_elems_per_sample / 1e6, 2),
        "vram_estimate_gb": vram,
        "largest_batch_fitting_target": fits,
        "fit_target_gb": FIT_TARGET_GB,
        "gpu_total_mem_gb": mem_total,
        "storage_plans": plans,
        "gpu_hours_plan": {
            "samples": samples_default,
            "epochs": epochs,
            "hours_range": [round(hours_lo_eff, 2), round(hours_hi_eff, 2)],
            "assumed_effective_tflops": [tf_lo, tf_hi],
        },
        "inference_gpu_ms_per_sample_estimate": [round(infer_ms_lo, 2), round(infer_ms_hi, 2)],
        "measured_cpu_calibration": calib,
        "one_billion_param_check": {
            "params": NEURAL_SCALE_1B_PARAMS,
            "fp32_adam_state_gb": round(NEURAL_SCALE_1B_PARAMS * ADAM_STATE_BYTES_PER_PARAM / 1e9, 1),
            "fp16_weights_plus_8bit_adam_gb": round(NEURAL_SCALE_1B_PARAMS * (2 + 2 + 2) / 1e9, 1),
        },
        "notes": model.notes,
        **extra,
    }


def format_report(report: Mapping[str, Any]) -> str:
    """Human-readable text. Every estimate is labelled ESTIMATE."""
    r = report
    lines = []
    lines.append(f"== budget: {r['model']} ({r['kind']}) ==")
    lines.append(f"params (EXACT, analytic): {r['params_total']:,}")
    for k, v in r["params_by_group"].items():
        lines.append(f"    {k:<12} {v:>12,}")
    lines.append(f"forward GMACs per sample (EXACT, analytic): {r['fwd_gmacs_per_sample']}")
    lines.append(f"train GFLOPs per sample (ESTIMATE = 3x forward x 2 FLOP/MAC): {r['train_gflops_per_sample']}")
    lines.append(f"saved activation elements per sample (ESTIMATE): {r['saved_activation_elems_per_sample_M']} M")
    lines.append("VRAM ESTIMATE = context overhead + 16 B/param (fp32 weights, grads, Adam m/v) + saved activations x batch")
    for prec, row in r["vram_estimate_gb"].items():
        cells = ", ".join(f"batch{k[5:-3]}={v:.2f} GB" for k, v in row.items())
        lines.append(f"VRAM ESTIMATE {prec}: {cells}")
    lines.append(f"largest batch under {r['fit_target_gb']} GB target (ESTIMATE): {r['largest_batch_fitting_target']}")
    lines.append(f"GPU total memory assumed: {r['gpu_total_mem_gb']} GB (RTX 3050 Laptop; NOT used in this work package)")
    for name, p in r["storage_plans"].items():
        lines.append(f"storage ESTIMATE [{name}]: RGB {p['rgb_storage_gb']} GB | +4 teacher views {p['rgb_plus_teacher_views_gb']} GB "
                     f"| +depth fp16 (all cams) {p['rgb_plus_teacher_plus_depth_fp16_gb']} GB")
    g = r["gpu_hours_plan"]
    lines.append(f"GPU-hours ESTIMATE ({g['samples']:,} samples x {g['epochs']} epochs, effective TFLOP/s "
                 f"{g['assumed_effective_tflops']}): {g['hours_range'][0]} .. {g['hours_range'][1]} h")
    lines.append(f"inference GPU ms/sample ESTIMATE: {r['inference_gpu_ms_per_sample_estimate'][0]} .. "
                 f"{r['inference_gpu_ms_per_sample_estimate'][1]}")
    cal = r.get("measured_cpu_calibration")
    if cal:
        lines.append(f"CPU MEASURED saved-for-backward fp32 B=1: {cal['measured_saved_gb_fp32_B1']} GB "
                     f"(analytic {cal['analytic_saved_gb_fp32_B1']} GB; measured/analytic {cal['measured_over_analytic']})")
        cells = ", ".join(f"batch{k[5:-3]}={v:.2f} GB" for k, v in cal["vram_fp32_calibrated_ESTIMATE_gb"].items())
        lines.append(f"VRAM ESTIMATE fp32 with MEASURED CPU activations (weights/Adam analytic): {cells}; "
                     f"largest batch under {r['fit_target_gb']} GB (ESTIMATE): {cal['largest_batch_fp32_calibrated_ESTIMATE']}")
    if "numpy_fallback_params" in r:
        lines.append(f"numpy random fallback params (EXACT): {r['numpy_fallback_params']:,}")
    c = r["one_billion_param_check"]
    lines.append(f"1B-param scale check: fp32 AdamW states alone ~{c['fp32_adam_state_gb']} GB; "
                 f"fp16 weights + 8-bit Adam ~{c['fp16_weights_plus_8bit_adam_gb']} GB; GPU total {r['gpu_total_mem_gb']} GB")
    for n in r["notes"]:
        lines.append(f"note: {n}")
    lines.append("All ESTIMATE lines are formulas with stated assumptions; they are NOT measurements.")
    return "\n".join(lines)
