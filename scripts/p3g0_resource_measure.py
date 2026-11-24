#!/usr/bin/env python3
"""P3-G0 GPU preflight: CPU resource measurements of the P3 PILOT path, and the derivations that use them.

Owner: P3G0-GPU peer. Output: runs/p3g0/resource/*.json. Labels: every number is MEASURED (this CPU), EXACT (torch count
or file size), ESTIMATE (formula over measured or exact inputs) or ASSUMPTION (stated input, not verified).

What is measured (CPU only; CUDA_VISIBLE_DEVICES must be exactly empty; 4 torch threads):

  step    one process per batch size. Pilot config configs/p3_pilot.yaml, real P3 train scenes read through the
          split guard (p3_train, purpose train), the trainer's own functions: p3_trainer.model_call (forward_with_aux,
          the call the trainer makes), p3_losses.compute_losses (pilot loss weights), training.data.collate, and
          BevSceneSource.sample. Measures: EXACT parameter count, micro-step time (forward + loss + backward, batch B),
          optimizer step time (clip + AdamW), data time per sample, eval time per frame (incl. p3_eval.frame_metrics),
          saved-for-backward bytes (activations separated from parameter storages), torch FLOP counter, peak RSS.
  autocast  CPU bfloat16 autocast vs fp32 on the pilot model at the smoke size (72x128, T=2): finiteness, output and
          gradient differences, and which ops produce bf16 or stay fp32 (TorchDispatchMode).
  checkpoint  size of a trainer-format checkpoint (model + AdamW state) for the pilot model, written to a scratch dir.
  storage   file sizes of runs/p3g0/scenes/{train,val}, per scene; cpu smoke output sizes (no torch).
  derive  arithmetic over the JSON files above (no torch): VRAM table, GPU time ranges, GPU-hours and cost table.

Not done here: no CUDA call, no GPU, no training, no holdout read (p3_holdout is not opened; the guard refuses it).

    CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/p3g0_resource_measure.py step --batch 1 --iters 8 --out runs/p3g0/resource/cpu_pilot_b1.json
    CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/p3g0_resource_measure.py drive
    CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/p3g0_resource_measure.py autocast
    CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/p3g0_resource_measure.py checkpoint --scratch <dir>
    .venv/bin/python scripts/p3g0_resource_measure.py storage
    .venv/bin/python scripts/p3g0_resource_measure.py derive
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

RES = REPO / "runs" / "p3g0" / "resource"
PILOT_CFG = REPO / "configs" / "p3_pilot.yaml"
MANIFEST = REPO / "runs" / "p3g0" / "splits" / "P3_SPLIT_MANIFEST.json"
SCENES = REPO / "runs" / "p3g0" / "scenes"
SMOKE_RUN = REPO / "runs" / "p3g0" / "cpu_smoke" / "run_20261123T133324Z"
THREADS = 4
LABEL = "CPU_MEASUREMENT_PILOT_PATH (CUDA hidden; NOT a GPU measurement)"
ACCUM = 4                      # configs/p3_pilot.yaml batch.grad_accum_steps
WEIGHTS_KW = dict(drivable=1.0, dynamic=1.0, dynamic_pos_weight=4.0, depth=0.0, uncertainty=0.0, use_warp_mask=False)


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _guard_env() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("refused: CUDA_VISIBLE_DEVICES must be exactly empty (this script never uses a GPU)")


def _loadavg() -> list:
    try:
        return [float(x) for x in Path("/proc/loadavg").read_text().split()[:3]]
    except OSError:  # pragma: no cover
        return []


def _median(xs: list) -> float:
    s = sorted(xs)
    n = len(s)
    return float(s[n // 2]) if n % 2 else float((s[n // 2 - 1] + s[n // 2]) / 2)


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------------------------- shared setup

def _pilot_cfg(image_hw=None, temporal_frames=None) -> dict:
    import yaml

    cfg = yaml.safe_load(PILOT_CFG.read_text(encoding="utf-8"))
    if image_hw is not None:
        cfg["data"]["image_hw"] = [int(image_hw[0]), int(image_hw[1])]
    if temporal_frames is not None:
        cfg["data"]["temporal_frames"] = int(temporal_frames)
    return cfg


def _sources(cfg: dict, split: str, purpose: str, max_scenes=None):
    """Scene sources for a split, through the split guard (datasets.p3_splits via p3_data.open_split)."""
    from openrealityview.datasets.p3_splits import load_p3_manifest
    from openrealityview.training.data import BevSceneSource
    from openrealityview.training.p3_data import open_split

    manifest = load_p3_manifest(MANIFEST)
    dirs = open_split(manifest, split, purpose, max_scenes=max_scenes)
    srcs = [BevSceneSource(d, cfg, observable_mode=cfg["losses"]["observable_mode"]) for d in dirs]
    return manifest, srcs


def _items(srcs) -> list:
    from openrealityview.training.p3_data import build_items

    return build_items(len(srcs), [s.sample_indices() for s in srcs])


def _param_storage_ptrs(model) -> set:
    return {p.untyped_storage().data_ptr() for p in model.parameters()}


# ----------------------------------------------------------------------------------------------- step

def cmd_step(args) -> dict:
    _guard_env()
    import numpy as np
    import torch
    from torch.autograd.graph import saved_tensors_hooks
    from torch.utils.flop_counter import FlopCounterMode

    from openrealityview.models.lss_bev import LSSBEV
    from openrealityview.training import p3_trainer as PT
    from openrealityview.training.data import collate
    from openrealityview.training.p3_eval import frame_metrics
    from openrealityview.training.p3_losses import LossWeights, compute_losses
    from openrealityview.training.p3_repro import environment_record

    torch.set_num_threads(THREADS)
    load_before = _loadavg()
    cfg = _pilot_cfg(args.image_hw, args.temporal_frames)
    weights = LossWeights(**WEIGHTS_KW)
    cpu = torch.device("cpu")
    B = int(args.batch)
    accum = ACCUM

    manifest, srcs = _sources(cfg, "p3_train", "train")
    items = _items(srcs)
    torch.manual_seed(0)
    model = LSSBEV.from_config(cfg).train()
    rss_after_build = _rss_mb()
    n_params = sum(p.numel() for p in model.parameters())
    n_grad = sum(p.numel() for p in model.parameters() if p.requires_grad)
    groups: dict = {}
    for name, p in model.named_parameters():
        groups[name.split(".")[0]] = groups.get(name.split(".")[0], 0) + p.numel()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4, betas=(0.9, 0.999))
    param_ptrs = _param_storage_ptrs(model)

    def batch_for(src, idx):
        """One rig per batch (training.data.collate). B > 1 repeats the same sample: model-level only."""
        sample = src.sample(idx)
        inputs, targets, masks = collate([sample] * B)
        x = {k: torch.as_tensor(np.asarray(v)) for k, v in inputs.items()}
        return x, targets, masks

    def fwd_loss(x, targets, masks):
        out = PT.model_call(model, x)                      # forward_with_aux, as the trainer calls it
        return compute_losses(out, targets, masks, None, weights, device=cpu)

    # ---- data: first touch of each scene (includes per-scene setup), then steady samples
    scenes_to_touch = min(3, len(srcs))
    first_touch, steady = [], []
    for s in range(scenes_to_touch):
        idxs = [i for (pos, i) in items if pos == s]
        t0 = time.perf_counter()
        srcs[s].sample(idxs[0])
        first_touch.append({"scene": srcs[s].scene_dir.name, "first_sample_s": round(time.perf_counter() - t0, 4)})
        t0 = time.perf_counter()
        srcs[s].sample(idxs[-1])
        steady.append(time.perf_counter() - t0)
    rep_s, rep_i = items[0]
    t0 = time.perf_counter()
    srcs[rep_s].sample(rep_i)
    same_index_repeat = time.perf_counter() - t0

    # ---- timed micro steps (warm-up 1, then iters), steady items from the first scenes
    pool = [(pos, i) for (pos, i) in items if pos < scenes_to_touch]
    pick = [pool[(k * 7) % len(pool)] for k in range(args.iters + 1)]
    micro_t, data_t, opt_t = [], [], []
    k_micro = 0
    for n_done, (pos, idx) in enumerate(pick):
        t0 = time.perf_counter()
        x, targets, masks = batch_for(srcs[pos], idx)
        t1 = time.perf_counter()
        lo = fwd_loss(x, targets, masks)
        (lo.total * (1.0 / accum)).backward()
        t2 = time.perf_counter()
        k_micro += 1
        if n_done >= 1:                                    # index 0 is the warm-up
            micro_t.append(t2 - t1)
            data_t.append(t1 - t0)
        if k_micro % accum == 0:
            t3 = time.perf_counter()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if n_done >= 1:
                opt_t.append(time.perf_counter() - t3)
    # extra optimizer-only timings (gradients from one more micro step; the update cost does not depend on values)
    x, targets, masks = batch_for(srcs[pick[0][0]], pick[0][1])
    lo = fwd_loss(x, targets, masks)
    (lo.total * (1.0 / accum)).backward()
    opt_only = []
    for _ in range(5):
        t3 = time.perf_counter()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        opt_only.append(time.perf_counter() - t3)
    opt.zero_grad(set_to_none=True)

    # ---- saved-for-backward bytes, trainer path (forward_with_aux) and forward-only path
    def saved_bytes(fn):
        saved: dict = {}

        def pack(t):
            try:
                st = t.untyped_storage()
                saved[st.data_ptr()] = st.nbytes()
            except Exception:  # pragma: no cover
                pass
            return t

        with saved_tensors_hooks(pack, lambda t: t):
            res = fn()
        total = sum(saved.values())
        params = sum(nb for key, nb in saved.items() if key in param_ptrs)
        return res, {"total_bytes": int(total), "parameter_storage_bytes": int(params),
                     "activation_and_input_bytes": int(total - params)}

    x, targets, masks = batch_for(srcs[pick[0][0]], pick[0][1])
    opt.zero_grad(set_to_none=True)
    lo_s, saved_trainer = saved_bytes(lambda: fwd_loss(x, targets, masks))
    lo_s.total.backward()
    opt.zero_grad(set_to_none=True)

    def fwd_only():
        return model.forward(images=x["images"], scatter_index=x["scatter_index"], warp_grids=x["warp_grids"])

    _, saved_fwd = saved_bytes(fwd_only)
    model.zero_grad(set_to_none=True)

    # ---- FLOPs (torch FlopCounterMode: conv / matmul family only) for one train micro step and one eval forward
    with FlopCounterMode(display=False) as fc_train:
        lo_f = fwd_loss(x, targets, masks)
        lo_f.total.backward()
    flops_train = int(fc_train.get_total_flops())
    model.zero_grad(set_to_none=True)
    with FlopCounterMode(display=False) as fc_fwd:
        with torch.no_grad():
            fwd_only()
    flops_fwd = int(fc_fwd.get_total_flops())

    # ---- eval per frame, as the trainer's _evaluate does (val split, purpose val), including frame_metrics
    eval_rows = []
    eval_t = {"data_actors_s": [], "forward_loss_s": [], "frame_metrics_s": []}
    if args.eval_frames > 0:
        _, vsrcs = _sources(cfg, "p3_val", "val", max_scenes=2)
        vitems = _items(vsrcs)[: args.eval_frames + 1]
        model.eval()
        for n_done, (pos, idx) in enumerate(vitems):
            src = vsrcs[pos]
            t0 = time.perf_counter()
            sample = src.sample(idx)
            inputs, targets_v, masks_v = collate([sample])
            x_v = {k: torch.as_tensor(np.asarray(v)) for k, v in inputs.items()}
            actors = src.p3_targets(idx, actors=True)["actors"]
            t1 = time.perf_counter()
            with torch.no_grad():
                out = PT.model_call(model, x_v)
                compute_losses(out, targets_v, masks_v, None, weights, device=cpu)
            pred = {"drivable_prob": torch.sigmoid(out["drivable"][0, 0]).cpu().numpy(),
                    "dynamic_prob": torch.sigmoid(out["dynamic"][0, 0]).cpu().numpy()}
            target = {"drivable": targets_v["drivable"][0], "dynamic": targets_v["dynamic"][0], "actors": actors}
            mk = {"observable": masks_v["observable"][0]}
            meta = {"scene_id": sample.meta["scene_id"], "frame_index": int(src.frame_id(idx)), "split": "p3_val",
                    "bev_spec": dict(cfg["grid"]), "temporal_frames": int(cfg["data"]["temporal_frames"])}
            t2 = time.perf_counter()
            if n_done >= 1:                                # index 0 = warm-up
                row = frame_metrics(pred, target, mk, meta)
                t3 = time.perf_counter()
                eval_t["data_actors_s"].append(t1 - t0)
                eval_t["forward_loss_s"].append(t2 - t1)
                eval_t["frame_metrics_s"].append(t3 - t2)
                eval_rows.append(row is not None)
            else:
                frame_metrics(pred, target, mk, meta)
        model.train()

    rss_peak = _rss_mb()
    load_after = _loadavg()
    out = {
        "label": LABEL,
        "batch_size_B": B,
        "batch_note": ("B=1 is the trainer's only supported batch (training.data.collate; one rig per batch). B>1 repeats "
                       "one sample: MODEL-LEVEL measurement, not a loader path."),
        "threads": THREADS,
        "image_hw": list(cfg["data"]["image_hw"]),
        "temporal_frames": int(cfg["data"]["temporal_frames"]),
        "camera_names": list(cfg["data"]["camera_names"]),
        "precision": "fp32 (no autocast)",
        "config_path": "configs/p3_pilot.yaml",
        "config_sha256": _sha(PILOT_CFG),
        "split_manifest_sha256": manifest["_manifest_sha256"],
        "p3_train_scenes": len(srcs),
        "p3_train_items": len(items),
        "code_hashes_sha256": {
            "models/lss_bev.py": _sha(REPO / "src/openrealityview/models/lss_bev.py"),
            "training/p3_trainer.py": _sha(REPO / "src/openrealityview/training/p3_trainer.py"),
            "training/p3_losses.py": _sha(REPO / "src/openrealityview/training/p3_losses.py"),
            "training/data.py": _sha(REPO / "src/openrealityview/training/data.py"),
        },
        "params_EXACT": int(n_params),
        "params_requires_grad_EXACT": int(n_grad),
        "params_by_group_EXACT": groups,
        "micro_step_fwd_loss_bwd_s": {"median": _median(micro_t), "all": [round(t, 4) for t in micro_t],
                                      "n": len(micro_t)},
        "data_per_sample_s": {"steady_median": _median(data_t), "steady_all": [round(t, 4) for t in data_t],
                              "first_touch_per_scene": first_touch,
                              "same_index_repeat_s": round(same_index_repeat, 4),
                              "note": "uncached-by-process; OS page cache not controlled (no root); see NOT_VERIFIED"},
        "optimizer_step_clip_adamw_s": {"median_in_loop": _median(opt_t) if opt_t else None, "in_loop_n": len(opt_t),
                                        "median_extra": _median(opt_only), "extra_all": [round(t, 5) for t in opt_only]},
        "saved_for_backward_trainer_path_bytes": saved_trainer,
        "saved_for_backward_forward_only_bytes": saved_fwd,
        "flops_train_micro_step_counted": flops_train,
        "flops_forward_counted": flops_fwd,
        "eval_per_frame_s": {k: (_median(v) if v else None) for k, v in eval_t.items()},
        "eval_frames_timed": len(eval_t["frame_metrics_s"]),
        "rss_after_build_mb": round(rss_after_build, 1),
        "rss_peak_mb": round(rss_peak, 1),
        "rss_growth_mb": round(rss_peak - rss_after_build, 1),
        "loadavg_before": load_before,
        "loadavg_after": load_after,
        "environment": environment_record(device="cpu", torch_threads=torch.get_num_threads(), cuda_queried=False),
        "measured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "warmup_micro_steps": 1,
        "iters_requested": args.iters,
    }
    if args.out:
        _write(Path(args.out), out)
    print(json.dumps({"batch": B, "params": out["params_EXACT"],
                      "micro_median_s": round(out["micro_step_fwd_loss_bwd_s"]["median"], 4),
                      "data_median_s": round(out["data_per_sample_s"]["steady_median"], 4),
                      "saved_trainer_MB": round(saved_trainer["total_bytes"] / 1e6, 1),
                      "saved_fwd_MB": round(saved_fwd["total_bytes"] / 1e6, 1),
                      "rss_peak_MB": out["rss_peak_mb"]}))
    return out


# ----------------------------------------------------------------------------------------------- autocast

def cmd_autocast(args) -> dict:
    _guard_env()
    import copy

    import numpy as np
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves

    from openrealityview.models.lss_bev import LSSBEV
    from openrealityview.training import p3_trainer as PT
    from openrealityview.training.data import collate
    from openrealityview.training.p3_losses import LossWeights, compute_losses

    torch.set_num_threads(THREADS)
    cfg = _pilot_cfg(image_hw=(72, 128), temporal_frames=2)      # smoke size; the model/grid are the pilot's
    weights = LossWeights(**WEIGHTS_KW)
    cpu = torch.device("cpu")
    _, srcs = _sources(cfg, "p3_train", "train", max_scenes=1)
    idx = _items(srcs)[3][1]
    sample = srcs[0].sample(idx)
    inputs, targets, masks = collate([sample])
    x = {k: torch.as_tensor(np.asarray(v)) for k, v in inputs.items()}

    torch.manual_seed(0)
    m32 = LSSBEV.from_config(cfg).train()
    m16 = copy.deepcopy(m32)

    # fp32 reference
    out32 = PT.model_call(m32, x)
    lo32 = compute_losses(out32, targets, masks, None, weights, device=cpu)
    lo32.total.backward()
    g32 = {n: p.grad.detach().clone() for n, p in m32.named_parameters() if p.grad is not None}

    # bf16 autocast on CPU (forward and loss inside the autocast region, as the trainer's _micro does)
    recs: list = []

    class Rec(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            res = func(*args, **(kwargs or {}))
            dts = sorted({str(t.dtype).replace("torch.", "") for t in tree_leaves(res)
                          if isinstance(t, torch.Tensor) and t.is_floating_point()})
            name = getattr(func, "__name__", str(func))
            recs.append((name, tuple(dts)))
            return res

    with torch.autocast("cpu", dtype=torch.bfloat16):
        with Rec():
            out16 = PT.model_call(m16, x)
            lo16 = compute_losses(out16, targets, masks, None, weights, device=cpu)
    lo16.total.backward()
    g16 = {n: p.grad.detach().clone() for n, p in m16.named_parameters() if p.grad is not None}

    def rel(a, b):
        a = a.float()
        b = b.float()
        return float((a - b).abs().max() / max(float(a.abs().max()), 1e-12))

    out_rel = {k: rel(out32[k], out16[k].float()) for k in ("drivable", "dynamic", "semantic", "uncertainty")
               if k in out32}
    dec_agree = {}
    for k in ("drivable", "dynamic"):
        p32 = torch.sigmoid(out32[k]) > 0.5
        p16 = torch.sigmoid(out16[k].float()) > 0.5
        dec_agree[k] = float((p32 == p16).float().mean())
    gnorm32 = float(torch.sqrt(sum((g.float() ** 2).sum() for g in g32.values())))
    gdiff = float(torch.sqrt(sum(((g32[n].float() - g16[n].float()) ** 2).sum() for n in g32)))
    finite_out = all(bool(torch.isfinite(out16[k].float()).all()) for k in out16)
    finite_grad = all(bool(torch.isfinite(g).all()) for g in g16.values())
    finite_loss = bool(torch.isfinite(lo16.total.float()))

    # which ops produced floating outputs in bf16 vs only fp32 (inside the autocast region)
    summary: dict = {}
    for name, dts in recs:
        if not dts:
            continue
        summary.setdefault(name, set()).update(dts)
    bf16_ops = sorted(n for n, d in summary.items() if "bfloat16" in d)
    fp32_only_ops = sorted(n for n, d in summary.items() if d == {"float32"})
    out = {
        "label": "CPU_AUTOCAST_CHECK (torch.autocast('cpu', bfloat16)); NOT CUDA fp16; not a GPU measurement",
        "image_hw": [72, 128], "temporal_frames": 2, "batch": 1,
        "config_sha256": _sha(PILOT_CFG),
        "finite_loss_bf16": finite_loss, "finite_outputs_bf16": finite_out, "finite_grads_bf16": finite_grad,
        "loss_fp32": float(lo32.total.detach()), "loss_bf16": float(lo16.total.detach().float()),
        "max_rel_diff_outputs_vs_fp32": out_rel,
        "decision_agreement_sigmoid_gt_0p5": dec_agree,
        "grad_norm_fp32": gnorm32,
        "grad_relative_l2_diff": gdiff / max(gnorm32, 1e-12),
        "ops_with_bf16_outputs_in_autocast_region": bf16_ops,
        "ops_with_fp32_only_outputs_in_autocast_region": fp32_only_ops,
        "n_dispatch_ops_recorded": len(recs),
        "note": ("Compares one train forward+loss+backward (BN in train mode, batch statistics) at the smoke size, "
                 "fp32 vs bf16 autocast, identical weights and input. Only CPU bf16 is exercised."),
        "measured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "loadavg_after": _loadavg(),
        "torch": torch.__version__,
    }
    if args.out:
        _write(Path(args.out), out)
    print(json.dumps({k: out[k] for k in ("finite_loss_bf16", "finite_outputs_bf16", "finite_grads_bf16",
                                          "max_rel_diff_outputs_vs_fp32", "grad_relative_l2_diff")}, indent=1))
    return out


# ----------------------------------------------------------------------------------------------- checkpoint

def cmd_checkpoint(args) -> dict:
    _guard_env()
    import numpy as np
    import torch

    from openrealityview.models.lss_bev import LSSBEV
    from openrealityview.training import p3_trainer as PT
    from openrealityview.training.data import collate
    from openrealityview.training.p3_checkpoint import capture_rng_state, save_checkpoint
    from openrealityview.training.p3_losses import LossWeights, compute_losses

    torch.set_num_threads(THREADS)
    cfg = _pilot_cfg()
    _, srcs = _sources(cfg, "p3_train", "train", max_scenes=1)
    sample = srcs[0].sample(_items(srcs)[0][1])
    inputs, targets, masks = collate([sample])
    x = {k: torch.as_tensor(np.asarray(v)) for k, v in inputs.items()}
    torch.manual_seed(0)
    model = LSSBEV.from_config(cfg).train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: 1.0)
    lo = compute_losses(PT.model_call(model, x), targets, masks, None, LossWeights(**WEIGHTS_KW),
                        device=torch.device("cpu"))
    lo.total.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    scratch = Path(args.scratch)
    payload = {"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
               "scaler": None, "step": 1, "epoch": 0, "cursor": 1, "best_value": None, "best_epoch": None,
               "bad_epochs": 0, "best_val_loss": None, "history": [], "rng": capture_rng_state("cpu"),
               "config_sha256": _sha(PILOT_CFG), "dataset_hash": "SCRATCH_MEASUREMENT",
               "code_tree_sha256": "SCRATCH_MEASUREMENT", "split_manifest_sha256": "SCRATCH_MEASUREMENT",
               "label": "CPU_MEASUREMENT_SCRATCH", "total_steps": 510, "seed": 0}
    rec = save_checkpoint(scratch / "pilot_scratch_ckpt.pt", payload)
    model_bytes = sum(t.numel() * t.element_size() for t in model.state_dict().values())
    opt_bytes = sum(t.numel() * t.element_size() for st in opt.state_dict()["state"].values()
                    for t in st.values() if torch.is_tensor(t))
    out = {
        "label": "MEASURED (file size of a trainer-format checkpoint written in scratch; CPU)",
        "file_bytes": int(rec["bytes"]), "sidecar_path": str(scratch / "pilot_scratch_ckpt.pt.sha256.json"),
        "model_state_tensor_bytes": int(model_bytes), "adamw_state_tensor_bytes": int(opt_bytes),
        "params_EXACT": int(sum(p.numel() for p in model.parameters())),
        "scratch_dir": str(scratch),
        "smoke_checkpoint_bytes_measured": int((SMOKE_RUN / "checkpoints" / "last.pt").stat().st_size),
        "note": "Same writer as p3_checkpoint.save_checkpoint. The trainer also stores history and RNG state (small).",
        "measured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if args.out:
        _write(Path(args.out), out)
    print(json.dumps({"file_bytes": out["file_bytes"], "model_state_bytes": out["model_state_tensor_bytes"],
                      "adamw_state_bytes": out["adamw_state_tensor_bytes"]}))
    return out


# ----------------------------------------------------------------------------------------------- storage

def _tree_bytes(root: Path) -> tuple:
    total, n = 0, 0
    for dp, _dn, fn in os.walk(root):
        for f in fn:
            total += os.path.getsize(os.path.join(dp, f))
            n += 1
    return total, n


def cmd_storage(args) -> dict:
    per_scene = {}
    totals = {}
    for split in ("train", "val"):
        base = SCENES / split / "scenes"
        scenes = sorted(p for p in base.iterdir() if p.is_dir())
        sizes = []
        for s in scenes:
            b, _ = _tree_bytes(s)
            sizes.append(b)
            per_scene[f"{split}/{s.name}"] = b
        tot, n = _tree_bytes(SCENES / split)
        totals[split] = {"bytes": tot, "files": n, "scenes": len(scenes),
                         "per_scene_min": min(sizes), "per_scene_median": int(_median(sizes)),
                         "per_scene_max": max(sizes), "per_scene_mean": round(sum(sizes) / len(sizes), 1)}
    holdout_dir = SCENES / "holdout"
    mean_scene = (totals["train"]["bytes"] + totals["val"]["bytes"]) / (totals["train"]["scenes"] + totals["val"]["scenes"])
    smoke_tot, smoke_n = _tree_bytes(SMOKE_RUN)
    smoke_frames = 4
    rows_bytes = os.path.getsize(SMOKE_RUN / "eval" / "epoch_000_rows.json")
    agg_bytes = os.path.getsize(SMOKE_RUN / "eval" / "epoch_000_aggregate.json")
    log_bytes = os.path.getsize(SMOKE_RUN / "train_log.jsonl")
    log_lines = sum(1 for _ in (SMOKE_RUN / "train_log.jsonl").open(encoding="utf-8"))
    ckpt_bytes = os.path.getsize(SMOKE_RUN / "checkpoints" / "last.pt")
    per_frame_rows = rows_bytes / smoke_frames
    epochs, val_frames, pilot_steps = 10, 102, 510
    est_out = {
        "checkpoints_last_plus_best_bytes": 2 * ckpt_bytes,
        "eval_rows_per_epoch_bytes": round(per_frame_rows * val_frames, 1),
        "eval_rows_total_10_epochs_bytes": round(per_frame_rows * val_frames * epochs, 1),
        "aggregate_total_10_epochs_bytes": agg_bytes * epochs,
        "train_log_bytes_510_steps": round(log_bytes / log_lines * pilot_steps, 1),
        "grad_report_and_manifest_bytes_ESTIMATE": 4000 + 4000,
    }
    est_out["total_ESTIMATE_bytes"] = round(sum(est_out.values()), 1)
    out = {
        "label": "EXACT (file sizes, os.walk) and ESTIMATE (run output, linear extrapolation from the smoke run)",
        "scenes": totals,
        "per_scene_bytes": per_scene,
        "holdout": {"dir_present": holdout_dir.exists(),
                    "projected_6_scene_bytes_ESTIMATE": round(6 * mean_scene, 1),
                    "basis": "6 x mean per-scene bytes of train+val (same generator; ESTIMATE)"},
        "checkpoint_smoke_last_pt_bytes_EXACT": ckpt_bytes,
        "smoke_run_dir": {"path": str(SMOKE_RUN.relative_to(REPO)), "bytes": smoke_tot, "files": smoke_n},
        "smoke_eval_rows_bytes_per_frame": round(per_frame_rows, 1),
        "smoke_train_log_bytes_per_line": round(log_bytes / log_lines, 1),
        "pilot_run_output_ESTIMATE": est_out,
        "measured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if args.out:
        _write(Path(args.out), out)
    print(json.dumps({"train_bytes": totals["train"]["bytes"], "val_bytes": totals["val"]["bytes"],
                      "holdout_present": holdout_dir.exists(),
                      "run_output_ESTIMATE_bytes": est_out["total_ESTIMATE_bytes"]}))
    return out


# ----------------------------------------------------------------------------------------------- drive

def cmd_drive(args) -> dict:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = str(THREADS)
    env["MKL_NUM_THREADS"] = str(THREADS)
    py = sys.executable
    me = str(Path(__file__).resolve())
    t_all = time.perf_counter()
    load0 = _loadavg()
    rows = {}
    plan = [
        ("b1", ["step", "--batch", "1", "--iters", "8", "--eval-frames", "6",
                "--out", str(RES / "cpu_pilot_b1.json")]),
        ("b2", ["step", "--batch", "2", "--iters", "3", "--eval-frames", "0",
                "--out", str(RES / "cpu_pilot_b2.json")]),
        ("b4", ["step", "--batch", "4", "--iters", "3", "--eval-frames", "0",
                "--out", str(RES / "cpu_pilot_b4.json")]),
        ("autocast", ["autocast", "--out", str(RES / "autocast_cpu_bf16.json")]),
    ]
    for key, sub in plan:
        t0 = time.perf_counter()
        proc = subprocess.run([py, me, *sub], cwd=str(REPO), env=env, capture_output=True, text=True, timeout=1500)
        rows[key] = {"returncode": proc.returncode, "wall_s": round(time.perf_counter() - t0, 2),
                     "stdout_tail": proc.stdout.strip().splitlines()[-6:],
                     "stderr_tail": proc.stderr.strip().splitlines()[-4:]}
        print(f"[{key}] rc={proc.returncode} wall={rows[key]['wall_s']}s", flush=True)
        for line in rows[key]["stdout_tail"]:
            print("   " + line, flush=True)
    summary = {"label": LABEL, "subprocess_rows": rows, "loadavg_before_drive": load0,
               "loadavg_after_drive": _loadavg(), "drive_wall_s": round(time.perf_counter() - t_all, 2),
               "measured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    _write(RES / "drive_summary.json", summary)
    return summary


# ----------------------------------------------------------------------------------------------- derive

#: ASSUMPTIONS (inputs that are not measured here; each is labelled ASSUMPTION in the output)
ASSUME = {
    "cuda_context_overhead_GB": {"low": 0.3, "central": 0.6, "high": 0.9,
                                 "basis": "ASSUMPTION; budget.py uses 0.6 (ESTIMATE). Not measured (no CUDA call)."},
    "transient_factor_on_saved": {"low": 1.0, "central": 1.2, "high": 1.5,
                                  "basis": "ASSUMPTION: backward transients and allocator fragmentation on top of saved tensors"},
    "gpu_effective_tflops": {"low": 0.5, "high": 2.0,
                             "basis": "ESTIMATE carried from configs/p3_pilot.yaml budget_inputs / budget.py; not measured on GPU"},
    "gpu_per_step_overhead_s": {"low": 0.02, "high": 0.08,
                                "basis": "ASSUMPTION: kernel-launch and Python overhead per micro step for a small model"},
    "cpu_to_gpu_speed_ratio": {"low": 3.0, "high": 10.0,
                               "basis": "ASSUMPTION: GPU micro-step speed-up over this CPU at 4 threads (cross-check only)"},
    "remote_host_cpu_data_factor": {"low": 0.5, "high": 2.0,
                                    "basis": "ASSUMPTION: data-loading speed on an unknown remote host vs this laptop CPU"},
    "laptop_gpu_W": {"low": 35.0, "high": 75.0, "basis": "ASSUMPTION: RTX 3050 Laptop board power range; verify with vendor/nvidia-smi power.limit before use"},
    "laptop_system_extra_W": {"low": 20.0, "high": 40.0, "basis": "ASSUMPTION: rest of the laptop under load"},
    "electricity_USD_per_kWh": {"low": 0.08, "high": 0.20, "basis": "ASSUMPTION: verify your tariff before use"},
    "remote_gpu_USD_per_hour": {"low": 0.2, "high": 1.5,
                                "basis": "ASSUMPTION: generic cloud GPU price range (T4/L4/A10G class); NOT a fetched quote; verify before use"},
}


def _load_json(name: str) -> dict:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def cmd_derive(args) -> dict:
    b1 = _load_json("cpu_pilot_b1.json")
    b2 = _load_json("cpu_pilot_b2.json")
    b4 = _load_json("cpu_pilot_b4.json")
    # NOTE: this is one of the derived numbers; setup_s is recomputed below from the first-touch rows.
    stor = _load_json("storage.json")
    ck = _load_json("checkpoint_size.json")
    params = b1["params_EXACT"]
    states_bytes = 16 * params                         # fp32 weight + grad + Adam m + Adam v (budget.ADAM_STATE_BYTES_PER_PARAM)
    rows_vram = {}
    for name, rec in (("b1", b1), ("b2", b2), ("b4", b4)):
        B = rec["batch_size_B"]
        act = rec["saved_for_backward_trainer_path_bytes"]["activation_and_input_bytes"]   # MEASURED (CPU, fp32)
        rss = rec["rss_growth_mb"]
        cell = {}
        for lvl in ("low", "central", "high"):
            ctx = ASSUME["cuda_context_overhead_GB"][lvl]
            tf = ASSUME["transient_factor_on_saved"][lvl]
            cell[lvl + "_GB"] = round(ctx + states_bytes / 1e9 + act * tf / 1e9, 3)
        cell["saved_activation_MB_MEASURED"] = round(act / 1e6, 1)
        cell["cpu_rss_growth_MB_MEASURED_proxy"] = rss
        cell["fits_3p5GB_central"] = cell["central_GB"] <= 3.5
        cell["batch_B"] = B
        cell["note"] = ("B=1 is the loader's only supported batch. B=2,4 are model-level estimates from the same "
                        "measured per-sample activations (linear in B)." if B > 1 else "B=1 supported by the trainer.")
        rows_vram[name] = cell
    # GPU time per micro step and per run, from measured CPU work and the stated ranges
    flops = b1["flops_train_micro_step_counted"]
    flops_eval = b1["flops_forward_counted"]
    t_cpu = b1["micro_step_fwd_loss_bwd_s"]["median"]
    t_data = b1["data_per_sample_s"]["steady_median"]
    t_eval_data = b1["eval_per_frame_s"]["data_actors_s"] or 0.0      # val frame: sample + actors JSON (measured)
    t_metric = b1["eval_per_frame_s"]["frame_metrics_s"] or 0.0       # p3_eval.frame_metrics (measured, CPU)
    eff_lo, eff_hi = ASSUME["gpu_effective_tflops"]["low"], ASSUME["gpu_effective_tflops"]["high"]
    ovh_lo, ovh_hi = ASSUME["gpu_per_step_overhead_s"]["low"], ASSUME["gpu_per_step_overhead_s"]["high"]
    gpu_micro_flops_lo = flops / (eff_hi * 1e12)           # fastest assumption
    gpu_micro_flops_hi = flops / (eff_lo * 1e12)           # slowest assumption
    gpu_micro_lo = gpu_micro_flops_lo + ovh_lo
    gpu_micro_hi = gpu_micro_flops_hi + ovh_hi
    ratio_lo, ratio_hi = ASSUME["cpu_to_gpu_speed_ratio"]["low"], ASSUME["cpu_to_gpu_speed_ratio"]["high"]
    cross_lo, cross_hi = t_cpu / ratio_hi, t_cpu / ratio_lo  # cross-check from the CPU/GPU speed ratio
    gpu_eval_lo = flops_eval / (eff_hi * 1e12) + ovh_lo / 3
    gpu_eval_hi = flops_eval / (eff_lo * 1e12) + ovh_hi / 3
    n_tr, n_va, epochs = 204, 102, 10
    rem_lo, rem_hi = ASSUME["remote_host_cpu_data_factor"]["low"], ASSUME["remote_host_cpu_data_factor"]["high"]
    # epoch = 204 micro steps (data load is sequential with GPU work: one process, no DataLoader workers) + 102 val frames
    def epoch_s(gpu_m, gpu_e, data_f):
        return n_tr * (t_data * data_f + gpu_m) + n_va * (t_eval_data * data_f + gpu_e + t_metric)
    ep_lo = epoch_s(gpu_micro_lo, gpu_eval_lo, rem_lo)
    ep_hi = epoch_s(gpu_micro_hi, gpu_eval_hi, rem_hi)
    # one-time per-scene setup (scatter index, ground-FOV mask, reader open): measured first-touch minus steady, 12 scenes
    setup_s = 12 * max(0.0, _median([r["first_sample_s"] for r in b1["data_per_sample_s"]["first_touch_per_scene"]])
                       - t_data)
    run_lo_min = 7 * ep_lo + setup_s                       # earliest possible early stop: after epoch 7 (ASSUMPTION-free rule)
    run_hi_max = 10 * ep_hi + setup_s
    wall_limit_min = 60.0
    gpu_hours_cap_proposed = 0.5   # 2x the upper full-run estimate (14.3 min); see derive note and P3_GPU_APPROVAL.md
    cost = {}
    gpu_w = ASSUME["laptop_gpu_W"]
    sys_w = ASSUME["laptop_system_extra_W"]
    px = ASSUME["electricity_USD_per_kWh"]
    cost["local_RTX3050_electricity_USD"] = {
        "run_minutes_low": round(run_lo_min / 60.0, 3), "run_minutes_high": round(run_hi_max / 60.0, 3),
        "cap_hours_proposed": gpu_hours_cap_proposed,
        "cost_at_cap_range_USD": [round(gpu_hours_cap_proposed * (gpu_w["low"] + sys_w["low"]) / 1000 * px["low"], 4),
                                  round(gpu_hours_cap_proposed * (gpu_w["high"] + sys_w["high"]) / 1000 * px["high"], 4)],
        "basis": "cap x (GPU W + extra system W) x electricity; W and price are ASSUMPTIONS",
    }
    cost["remote_gpu_max_spend_USD"] = {
        "cap_hours_proposed": gpu_hours_cap_proposed,
        "max_spend_at_cap_range_USD": [round(gpu_hours_cap_proposed * ASSUME["remote_gpu_USD_per_hour"]["low"], 3),
                                       round(gpu_hours_cap_proposed * ASSUME["remote_gpu_USD_per_hour"]["high"], 3)],
        "basis": "cap x generic price range (ASSUMPTION, verify before use). Billing granularity and transfer time not included.",
    }
    proj = {
        "label": "ESTIMATE (CPU measured inputs; GPU numbers are formulas over ASSUMPTION ranges, NOT measurements)",
        "vram_GB_table": rows_vram,
        "params_EXACT": params,
        "adamw_states_bytes_ESTIMATE_formula": states_bytes,
        "train_micro_flops_counted_MEASURED": flops,
        "forward_flops_counted_MEASURED": flops_eval,
        "cpu_micro_step_median_s_MEASURED": t_cpu,
        "cpu_achieved_GFLOPs_MEASURED_derived": round(flops / t_cpu / 1e9, 2),
        "data_per_sample_steady_s_MEASURED": t_data,
        "eval_per_frame_s_MEASURED": {"data_actors": b1["eval_per_frame_s"]["data_actors_s"],
                                      "forward_loss": b1["eval_per_frame_s"]["forward_loss_s"],
                                      "frame_metrics": t_metric},
        "gpu_micro_step_s_range_ESTIMATE": [round(gpu_micro_lo, 4), round(gpu_micro_hi, 4)],
        "gpu_micro_step_s_range_crosscheck_ratio_ESTIMATE": [round(cross_lo, 4), round(cross_hi, 4)],
        "epoch_wall_s_range_ESTIMATE": [round(ep_lo, 1), round(ep_hi, 1)],
        "run_wall_min_range_ESTIMATE": {"earliest_early_stop_7_epochs": round(run_lo_min / 60.0, 2),
                                        "full_10_epochs": round(run_hi_max / 60.0, 2),
                                        "budget_max_wall_minutes": wall_limit_min},
        "data_bound": bool(t_data > gpu_micro_hi),
        "cost": cost,
        "storage_bytes_EXACT": stor["scenes"],
        "checkpoint_file_bytes_EXACT": ck["file_bytes"],
        "assumptions": ASSUME,
        "inputs": {"b1": "cpu_pilot_b1.json", "b2": "cpu_pilot_b2.json", "b4": "cpu_pilot_b4.json",
                   "storage": "storage.json", "checkpoint": "checkpoint_size.json"},
        "measured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _write(RES / "pilot_derived_estimates.json", proj)
    print(json.dumps({"vram": {k: {kk: vv for kk, vv in v.items() if kk.endswith("_GB")} for k, v in rows_vram.items()},
                      "epoch_s": proj["epoch_wall_s_range_ESTIMATE"], "run_min": proj["run_wall_min_range_ESTIMATE"]},
                     indent=1))
    return proj


# ----------------------------------------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="p3g0_resource_measure", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("step")
    s.add_argument("--batch", type=int, default=1)
    s.add_argument("--iters", type=int, default=8)
    s.add_argument("--eval-frames", type=int, default=6)
    s.add_argument("--image-hw", type=int, nargs=2, default=None)
    s.add_argument("--temporal-frames", type=int, default=None)
    s.add_argument("--out", default=None)
    a = sub.add_parser("autocast")
    a.add_argument("--out", default=None)
    c = sub.add_parser("checkpoint")
    c.add_argument("--scratch", required=True)
    c.add_argument("--out", default=None)
    st = sub.add_parser("storage")
    st.add_argument("--out", default=str(RES / "storage.json"))
    sub.add_parser("drive")
    sub.add_parser("derive")
    args = ap.parse_args(argv)
    if args.cmd == "step":
        cmd_step(args)
    elif args.cmd == "autocast":
        cmd_autocast(args)
    elif args.cmd == "checkpoint":
        cmd_checkpoint(args)
    elif args.cmd == "storage":
        cmd_storage(args)
    elif args.cmd == "drive":
        cmd_drive(args)
    elif args.cmd == "derive":
        cmd_derive(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
