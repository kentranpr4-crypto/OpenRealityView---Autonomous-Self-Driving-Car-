#!/usr/bin/env python3
"""Cache frozen-encoder token features for a P6 dataset (inference path only).

Images are read ONLY through ``openrealityview.datasets.p6_replay.P6ReplayLoader`` (camera-only). This script never
imports the oracle loader, the simulator, or any target file. Supervision targets are NOT written to the cache; the
training side joins them from the dataset (``worldmodel/data.py``).

Usage:
    CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/p6_cache_features.py \\
        --data runs/p6/data/tiny --encoder stub --out runs/p6/smoke/cache_stub --batch 8

Outputs (in --out):
    <scene_id>.npz            feats float16 (T, 6, K, D_enc) [cameras in REQUIRED_CAMERA_NAMES order], nav float32
                              (T, 11), frame_ids int64 (T,), split (0-d str)
    cache_manifest.json       encoder name/kwargs/weights sha, dataset manifest sha, dtype, grid, per-scene counts,
                              cross-sample feature variance stats, wall time, images/s, git state, versions

Encoders: stub | dinov2 | vjepa2 (pretrained ones load from the local HF cache only; no download is attempted).
scratch_cnn is trainable and therefore cannot be cached: refused (exit 2).

--device cuda is refused (exit 3, AWAITING_GPU_APPROVAL) unless the ORV GPU gate passes for scope "p6_cache"
(flag --i-have-gpu-approval, env ORV_GPU_APPROVAL_TOKEN, approval file, config sha of --config).

Exit codes: 0 ok | 2 usage / refused encoder | 3 gate refused | 4 encoder or runtime unavailable |
            5 degenerate features (cache written for diagnosis, marked degenerate_features=true).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from openrealityview.datasets.p6_replay import P6ReplayLoader  # noqa: E402  (the ONLY dataset reader used here)
from openrealityview.datasets.p6_schema import NAV_DIM, P6_SPLITS  # noqa: E402
from openrealityview.geometry.calibration import REQUIRED_CAMERA_NAMES  # noqa: E402
from openrealityview.training.gate import check_gpu_approval  # noqa: E402
from openrealityview.worldmodel.cache_format import (  # noqa: E402
    CACHE_DTYPES,
    CACHE_FORMAT,
    CACHE_GRID,
    CACHE_MANIFEST_NAME,
    sha256_file,
)
from openrealityview.worldmodel.checkpoint import state_sha256  # noqa: E402
from openrealityview.worldmodel.encoders import DINOV2_SMALL_REPO, DINOV2_SMALL_REVISION  # noqa: E402
from openrealityview.worldmodel.provenance import git_info, library_versions  # noqa: E402

GATE_SCOPE = "p6_cache"
DEFAULT_CONFIG = REPO / "configs" / "p6_worldmodel.yaml"
EXIT_OK, EXIT_USAGE, EXIT_GATE, EXIT_UNAVAILABLE, EXIT_DEGENERATE = 0, 2, 3, 4, 5
DEGENERATE_CONSTANT_FRACTION = 0.5  # more than half of the (cam, token, dim) features with ~zero variance


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="P6 dataset root (contains scenes/ and optionally manifest.json)")
    p.add_argument("--encoder", required=True, choices=("stub", "dinov2", "vjepa2", "scratch_cnn"))
    p.add_argument("--out", required=True, help="cache output directory")
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--batch", type=int, default=8, help="frames per encoder call (6 images each)")
    p.add_argument("--threads", type=int, default=None, help="torch intra-op threads (default: torch default)")
    p.add_argument("--local-files-only", action="store_true", default=True,
                   help="pretrained encoders read the local HF cache only (default and only mode; no download)")
    p.add_argument("--dtype", default="float16", choices=CACHE_DTYPES)
    p.add_argument("--enc-dim", type=int, default=32, help="stub encoder feature width (pretrained: from the model)")
    p.add_argument("--seed", type=int, default=0, help="stub encoder seed")
    p.add_argument("--config", default=str(DEFAULT_CONFIG), help="config file whose sha the GPU gate checks")
    p.add_argument("--i-have-gpu-approval", dest="gpu_approval", action="store_true")
    p.add_argument("--scenes", nargs="*", default=None, help="restrict to these scene ids")
    p.add_argument("--overwrite", action="store_true", help="replace an existing cache_manifest.json")
    p.add_argument("--hf-cache", default=None,
                   help="Hugging Face hub cache directory holding the pinned DINOv2 snapshot (the GPU box gets it as "
                        "hf_cache.tar next to p6all.tar). Sets HF_HUB_CACHE and HF_HUB_OFFLINE=1: nothing is downloaded")
    p.add_argument("--resume", action="store_true",
                   help="reuse per-scene .npz files already in --out (from an interrupted run) instead of re-encoding")
    return p


def _scene_dirs(data: Path, only) -> list:
    scenes = data / "scenes"
    if not scenes.is_dir():
        raise FileNotFoundError(f"{scenes} not found: --data must be the dataset root")
    dirs = sorted(p for p in scenes.iterdir() if p.is_dir() and (p / "metadata.json").is_file())
    if only:
        dirs = [p for p in dirs if p.name in set(only)]
    if not dirs:
        raise FileNotFoundError(f"no scenes with metadata.json under {scenes}")
    return dirs


def _scene_split(scene_dir: Path) -> str:
    split = json.loads((scene_dir / "metadata.json").read_text(encoding="utf-8")).get("split")
    if split not in P6_SPLITS:
        raise ValueError(f"{scene_dir}: metadata split {split!r} not in {P6_SPLITS}")
    return split


def _build_encoder(args):
    from openrealityview.worldmodel.encoders import DinoV2Encoder, StubEncoder, VJepa2Encoder

    if args.encoder == "stub":
        kwargs = {"out_dim": int(args.enc_dim), "seed": int(args.seed), "grid": CACHE_GRID}
        enc = StubEncoder(**kwargs)
    elif args.encoder == "dinov2":
        kwargs = {"model_name": DINOV2_SMALL_REPO, "revision": DINOV2_SMALL_REVISION, "local_files_only": True,
                  "grid": CACHE_GRID}
        enc = DinoV2Encoder(**kwargs)
    else:
        kwargs = {"model_name": "facebook/vjepa2-vitl-fpc64-256", "local_files_only": True, "grid": CACHE_GRID}
        enc = VJepa2Encoder(**kwargs)
    return enc, kwargs


def _weights_identifier(args, kwargs) -> str:
    if args.encoder == "stub":
        return f"stub:seeded(seed={kwargs['seed']},out_dim={kwargs['out_dim']})"
    return f"hf-local:{kwargs['model_name']}@{kwargs.get('revision')}"


def _preprocessing(encoder_name: str) -> dict:
    """Written into the manifest so a cache can be re-derived without reading the code."""
    if encoder_name == "dinov2":
        return {"resize": "bilinear to input_hw (224x392, 16x28 patches)", "normalise": "imagenet mean/std",
                "tokens": "last_hidden_state minus CLS (no registers)", "pool": "adaptive avg to grid 2x4",
                "uint8_to_float": "/255"}
    if encoder_name == "stub":
        return {"resize": "none", "normalise": "[0,1]->[-1,1] inside the conv trunk", "pool": "adaptive avg to grid"}
    return {"note": "not specified for this encoder in slice 2"}


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.hf_cache is not None:
        hf = Path(args.hf_cache).resolve()
        if not hf.is_dir():
            print(f"error: --hf-cache {args.hf_cache}: not a directory (extract hf_cache.tar next to p6all)",
                  file=sys.stderr)
            return EXIT_USAGE
        # before transformers/huggingface_hub are imported (the encoder imports them lazily in _build_encoder)
        os.environ["HF_HUB_CACHE"] = str(hf)
        os.environ["HF_HUB_OFFLINE"] = "1"
    t_start = time.perf_counter()
    load_start = list(os.getloadavg()) if hasattr(os, "getloadavg") else None
    if args.threads is not None:
        import torch as _torch

        if args.threads < 1:
            print("error: --threads must be >= 1", file=sys.stderr)
            return EXIT_USAGE
        _torch.set_num_threads(int(args.threads))

    if args.encoder == "scratch_cnn":
        print("error: scratch_cnn is trainable (ablation 'scratch'); its features cannot be cached. Refused.",
              file=sys.stderr)
        return EXIT_USAGE
    if args.batch < 1:
        print("error: --batch must be >= 1", file=sys.stderr)
        return EXIT_USAGE

    if args.device == "cuda":
        cfg_path = Path(args.config)
        if not cfg_path.is_absolute():
            cfg_path = (Path.cwd() / cfg_path) if cfg_path.exists() else (REPO / cfg_path)
        decision = check_gpu_approval(scope=GATE_SCOPE, config_path=cfg_path, flag_present=args.gpu_approval)
        if not decision.approved:
            print(decision.as_text())
            print("status: AWAITING_GPU_APPROVAL (nothing was cached; no CUDA call was made)")
            return EXIT_GATE
        print(f"gate: GPU_APPROVED_NOT_LAUNCHED (scope={GATE_SCOPE}, config_sha256={decision.config_sha256[:12]}...)")

    out = Path(args.out)
    manifest_path = out / CACHE_MANIFEST_NAME
    if manifest_path.exists() and not args.overwrite:
        print(f"error: {manifest_path} exists; pass --overwrite to replace the cache", file=sys.stderr)
        return EXIT_USAGE

    data = Path(args.data)
    try:
        scene_dirs = _scene_dirs(data, args.scenes)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    try:
        encoder, enc_kwargs = _build_encoder(args)
    except Exception as exc:  # EncoderUnavailableError (missing weights / transformers) or import failures
        print(f"error: encoder {args.encoder} unavailable: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_UNAVAILABLE

    import torch

    device = torch.device(args.device)
    if args.device == "cuda" and not torch.cuda.is_available():
        print("error: --device cuda passed the gate but CUDA is not available", file=sys.stderr)
        return EXIT_UNAVAILABLE
    encoder = encoder.to(device).eval()
    weights_sha = state_sha256(encoder)
    enc_dim = int(encoder.enc_dim)
    n_tok = CACHE_GRID[0] * CACHE_GRID[1]
    out.mkdir(parents=True, exist_ok=True)

    sum_x = np.zeros((len(REQUIRED_CAMERA_NAMES), n_tok, enc_dim), dtype=np.float64)
    sum_x2 = np.zeros_like(sum_x)
    scenes_meta = {}
    total_frames = 0
    enc_wall = 0.0
    cache_bytes = 0
    stored_dtype = np.float16 if args.dtype == "float16" else np.float32
    resumed = []
    resumed_frames = 0
    try:
        for sdir in scene_dirs:
            split = _scene_split(sdir)
            loader = P6ReplayLoader(sdir)
            scene_file = out / f"{sdir.name}.npz"
            if args.resume and scene_file.is_file():
                # Interrupted-run reuse: stats are accumulated from the stored (possibly float16) features.
                with np.load(scene_file) as z:
                    stored = z["feats"]
                    frame_ids = z["frame_ids"]
                    if str(z["split"]) != split or stored.dtype != np.dtype(stored_dtype):
                        raise ValueError(f"{scene_file.name}: cached split/dtype does not match; rerun without --resume")
                if stored.shape[1:] != (len(REQUIRED_CAMERA_NAMES), n_tok, enc_dim):
                    raise ValueError(f"{scene_file.name}: cached shape {stored.shape} does not match this encoder")
                feats = stored.astype(np.float64)
                sum_x += feats.sum(axis=0)
                sum_x2 += np.square(feats).sum(axis=0)
                total_frames += stored.shape[0]
                resumed_frames += int(stored.shape[0])
                cache_bytes += scene_file.stat().st_size
                resumed.append(sdir.name)
                scenes_meta[sdir.name] = {
                    "split": split, "file": scene_file.name, "sha256": sha256_file(scene_file),
                    "n_frames": int(stored.shape[0]), "frame_id_min": int(frame_ids.min()),
                    "frame_id_max": int(frame_ids.max()), "rejected_frames": int(len(loader.rejected)),
                    "feats_shape": list(stored.shape), "feats_dtype": str(stored.dtype),
                }
                print(f"resumed {sdir.name} ({split}): {stored.shape[0]} frames (reused {scene_file.name})", flush=True)
                continue
            feats_all, nav_all, fid_all = [], [], []
            n = len(loader)
            for start in range(0, n, args.batch):
                frames = [loader[i] for i in range(start, min(n, start + args.batch))]
                imgs = np.stack([
                    np.stack([np.asarray(f.inference.images[c], dtype=np.uint8) for c in REQUIRED_CAMERA_NAMES])
                    for f in frames
                ])  # (B, 6, H, W, 3) RGB uint8
                if imgs.ndim != 5 or imgs.shape[-1] != 3:
                    raise ValueError(f"{sdir.name}: unexpected image array {imgs.shape}")
                x = torch.from_numpy(np.ascontiguousarray(imgs.transpose(0, 1, 4, 2, 3)))  # (B, 6, 3, H, W)
                t0 = time.perf_counter()
                with torch.no_grad():
                    tok = encoder.encode(x.to(device)).float().cpu().numpy()  # (B, 6, K, D)
                enc_wall += time.perf_counter() - t0
                feats_all.append(tok)
                nav_all.append(np.stack([f.nav for f in frames]).astype(np.float32))
                fid_all.extend(int(f.frame_id) for f in frames)
            if not feats_all:
                raise ValueError(f"{sdir.name}: no accepted frames")
            feats = np.concatenate(feats_all).astype(np.float32)
            nav = np.concatenate(nav_all)
            frame_ids = np.asarray(fid_all, dtype=np.int64)
            if nav.shape[1] != NAV_DIM:
                raise ValueError(f"{sdir.name}: nav dim {nav.shape[1]} != {NAV_DIM}")
            sum_x += feats.astype(np.float64).sum(axis=0)
            sum_x2 += np.square(feats.astype(np.float64)).sum(axis=0)
            total_frames += feats.shape[0]
            stored = feats.astype(np.float16 if args.dtype == "float16" else np.float32)
            tmp = out / f"{sdir.name}.tmp.npz"
            with open(tmp, "wb") as fh:
                np.savez(fh, feats=stored, nav=nav, frame_ids=frame_ids, split=np.array(split))
            os.replace(tmp, scene_file)
            cache_bytes += scene_file.stat().st_size
            scenes_meta[sdir.name] = {
                "split": split, "file": scene_file.name, "sha256": sha256_file(scene_file),
                "n_frames": int(feats.shape[0]), "frame_id_min": int(frame_ids.min()),
                "frame_id_max": int(frame_ids.max()), "rejected_frames": int(len(loader.rejected)),
                "feats_shape": list(stored.shape), "feats_dtype": str(stored.dtype),
            }
            print(f"cached {sdir.name} ({split}): {feats.shape[0]} frames x 6 cams -> {scene_file.name}", flush=True)
    except Exception as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_UNAVAILABLE

    wall = time.perf_counter() - t_start
    mean = sum_x / max(total_frames, 1)
    var = np.maximum(sum_x2 / max(total_frames, 1) - mean * mean, 0.0) * total_frames / max(total_frames - 1, 1)
    constant_fraction = float(np.mean(var < 1e-10))
    degenerate = constant_fraction > DEGENERATE_CONSTANT_FRACTION
    stats = {
        "definition": "variance across all cached frames (samples) of each (camera, token, dim) feature, unbiased",
        "var_mean": float(var.mean()), "var_min": float(var.min()), "var_max": float(var.max()),
        "frac_dims_var_below_1e-10": constant_fraction,
        "per_camera_var_mean": [float(v) for v in var.mean(axis=(1, 2))],
    }
    images = total_frames * len(REQUIRED_CAMERA_NAMES)
    encoded_images = (total_frames - resumed_frames) * len(REQUIRED_CAMERA_NAMES)
    manifest = {
        "format": CACHE_FORMAT,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "tool": "scripts/p6_cache_features.py",
        "label": "CPU_SMOKE_PLUMBING_ONLY" if (args.encoder == "stub" and args.device == "cpu") else (
            "STUB_FEATURES" if args.encoder == "stub" else "PRETRAINED_FEATURES_" + args.device.upper()),
        "encoder": {
            "name": args.encoder,
            "kwargs": {k: (list(v) if isinstance(v, tuple) else v) for k, v in enc_kwargs.items()},
            "enc_dim": enc_dim,
            "grid": list(CACHE_GRID),
            "weights_id": _weights_identifier(args, enc_kwargs),
            "weights_sha256": weights_sha,  # state_dict sha256 of the frozen module (worldmodel.checkpoint.state_sha256)
            "weights_revision": getattr(encoder, "weights_revision", None),
            "weights_file_sha256": getattr(encoder, "weights_file_sha256", None),
            "model_name": getattr(encoder, "model_name", None),
            "input_hw": list(getattr(encoder, "input_hw", ())) or None,
            "preprocessing": _preprocessing(args.encoder),
            "local_files_only": True,
            "frozen": True,
        },
        "enc_dim": enc_dim,
        "k_grid": list(CACHE_GRID),
        "n_tokens": n_tok,
        "n_cams": len(REQUIRED_CAMERA_NAMES),
        "camera_names": list(REQUIRED_CAMERA_NAMES),
        "dtype": args.dtype,
        "dataset_dir": str(data.resolve()),
        "dataset_manifest_sha256": sha256_file(data / "manifest.json") if (data / "manifest.json").is_file() else None,
        "scenes": scenes_meta,
        "resumed_scenes": resumed,
        "totals": {"scenes": len(scenes_meta), "frames": total_frames, "images": images},
        "bytes": {
            "cache_total": cache_bytes,
            "cache_per_frame": round(cache_bytes / max(total_frames, 1), 1),
            "feats_per_frame": int(n_tok * enc_dim * len(REQUIRED_CAMERA_NAMES) * np.dtype(stored_dtype).itemsize),
            "dtype": args.dtype,
        },
        "feature_stats": stats,
        "degenerate_features": degenerate,
        "timing": {
            "wall_s": round(wall, 3),
            "encode_s": round(enc_wall, 3),
            "images_encoded_this_run": encoded_images,
            "images_per_s_encode": round(encoded_images / enc_wall, 2) if enc_wall > 0 else None,
            "images_per_s_wall": round(encoded_images / wall, 2) if wall > 0 else None,
            "batch_frames": int(args.batch),
        },
        "device": args.device,
        "torch_threads": int(torch.get_num_threads()),
        "host": {
            "cpu_count": os.cpu_count(),
            "loadavg_start": load_start,
            "loadavg_end": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
        },
        "versions": library_versions(),
        "git": git_info(REPO),
        "command": " ".join([Path(sys.argv[0]).name] + sys.argv[1:]),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(f"wrote {manifest_path} ({total_frames} frames, {images} images, encode {enc_wall:.2f}s, wall {wall:.2f}s)")
    if degenerate:
        print(f"WARNING: DEGENERATE_FEATURES: {constant_fraction:.2%} of (cam, token, dim) features have ~zero variance "
              "across frames; the training CLI will refuse this cache.", file=sys.stderr)
        return EXIT_DEGENERATE
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
