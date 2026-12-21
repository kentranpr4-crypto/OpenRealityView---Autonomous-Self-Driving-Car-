#!/usr/bin/env python3
"""Replay stored test_heldout episodes here and compare them with the dataset frames (Intel Mesa vs this renderer).

For each scene p6_test_heldout_*: reset(seed) with the collection env config, then apply the executed_action stored in
frame f to reach frame f+1. Compared, frame 0 excluded:
  * ego position / yaw / speed error against timestamp.json, at EVERY frame (is the replay deterministic?)
  * every --stride-th frame: per-camera PSNR between the new render after a JPEG q90 round trip and the stored
    rgb/*.jpg, and cosine similarity of the DINOv2 tokens (DinoV2Encoder, CPU)
Verdict limits: ego position error <= --max-ego-cm, median token cosine >= --min-cosine.

  python scripts/p6_renderer_check.py --out /workspace/renderer_check.json
  python scripts/p6_renderer_check.py --physics-only --out ...     ego replay only: no rendering, no PSNR, no tokens

Exit codes: 0 pass; 1 a limit is exceeded or an episode diverges; 23 the renderer was refused.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _yaw(T) -> float:
    return math.atan2(T[1][0], T[0][0])


def check_scenes(scene_dirs: list, args: dict) -> list:
    import cv2
    import numpy as np
    import torch
    import yaml

    from openrealityview.datasets.export import encode_jpeg
    from openrealityview.geometry.calibration import REQUIRED_CAMERA_NAMES as CAMS
    from openrealityview.sim.metadrive_env import P6MetaDriveEnv

    cfg = yaml.safe_load((REPO / "configs" / "p6_metadrive.yaml").read_text(encoding="utf-8"))
    env_cfg = dict(cfg["env"])
    env_cfg.update(cfg["splits"]["test_heldout"].get("env", {}))
    for k in ("rig_yaml", "bev_yaml"):
        env_cfg[k] = str(REPO / env_cfg[k])
    env_cfg.update(render_backend="hardware", hardware_egl_vendor="default",
                   require_renderer_regex=args["require_renderer_regex"])
    quality = int(cfg["dataset"]["jpeg_quality"])
    encoder = None
    if args["physics_only"]:
        env_cfg.update(render=False, require_renderer_regex=None)
    else:
        torch.set_num_threads(int(args["threads"]))
        if not args["skip_tokens"]:
            from openrealityview.worldmodel.encoders import DinoV2Encoder

            encoder = DinoV2Encoder()

    def decode(buf) -> "np.ndarray":
        return cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)[..., ::-1].copy()

    env = None
    rows = []
    try:
        for sd in map(Path, scene_dirs):
            t0 = time.time()
            frames = sorted((sd / "frames").iterdir())
            row = {"scene_id": sd.name, "seed": int(_load(sd / "metadata.json")["seed"]), "frames": len(frames),
                   "pos_err_m": [], "yaw_err_deg": [], "speed_err_mps": [], "psnr": {c: [] for c in CAMS},
                   "img_frames": [], "cosine": [], "cosine_scene_mean_removed": None, "ended_early_at": None}
            if env is None:
                env = P6MetaDriveEnv(env_cfg)
            t_r = time.time()
            obs = env.reset(row["seed"])
            row["reset_s"] = round(time.time() - t_r, 3)
            row["gl_renderer"] = env.gl_renderer
            new_imgs, old_imgs = [], []
            for f in range(len(frames) - 1):
                action = _load(frames[f] / "targets" / "p6_step.json")["executed_action"]
                obs, _sup, done, _info = env.step(action)
                i = f + 1
                ego = _load(frames[i] / "timestamp.json")["ego"]
                Ts = ego["T_world_ego"]["T"]
                Tn = np.asarray(obs.ego.model_dump(mode="json")["T_world_ego"]["T"], dtype=float)
                row["pos_err_m"].append(float(np.linalg.norm(Tn[:3, 3] - np.asarray(Ts, dtype=float)[:3, 3])))
                dy = _yaw(Tn) - _yaw(Ts)
                row["yaw_err_deg"].append(abs(math.degrees(math.atan2(math.sin(dy), math.cos(dy)))))
                vs, vn = ego["velocity_ego_mps"], obs.ego.velocity_ego_mps
                row["speed_err_mps"].append(abs(math.hypot(vs[0], vs[1]) - math.hypot(vn[0], vn[1])))
                if not args["physics_only"] and i % int(args["stride"]) == 0:
                    new, old = [], []
                    row["img_frames"].append(i)
                    for c in CAMS:
                        a = decode(encode_jpeg(obs.images[c], quality))
                        b = decode((frames[i] / "rgb" / f"{c}.jpg").read_bytes())
                        mse = float(np.mean((a.astype(np.float64) - b) ** 2))
                        row["psnr"][c].append(99.0 if mse == 0 else 10 * math.log10(255.0 ** 2 / mse))
                        new.append(a)
                        old.append(b)
                    new_imgs.append(np.stack(new))
                    old_imgs.append(np.stack(old))
                if done and i < len(frames) - 1:
                    row["ended_early_at"] = i
                    break
            if args["fresh_env"]:  # same as the evaluation harness with --fresh-env-per-episode
                t_r = time.time()
                env.close()
                env = None
                row["close_s"] = round(time.time() - t_r, 3)
            if new_imgs and encoder is not None:
                def enc(x):
                    t = torch.from_numpy(np.stack(x)).permute(0, 1, 4, 2, 3)
                    return torch.cat([encoder.encode(t[k:k + 4]) for k in range(0, len(t), 4)])  # (F, 6, K, D)

                tn, to = enc(new_imgs), enc(old_imgs)
                row["cosine"] = torch.nn.functional.cosine_similarity(tn, to, dim=-1).flatten().tolist()
                # Raw DINOv2 cosines are high even between unrelated frames: also report them with the mean token of
                # the stored frames removed, and the raw cosine between different stored frames as a reference.
                mu = to.mean(dim=(0, 1, 2), keepdim=True)
                row["cosine_scene_mean_removed"] = torch.nn.functional.cosine_similarity(
                    tn - mu, to - mu, dim=-1).flatten().tolist()
                half = len(to) // 2
                row["cosine_reference_other_frame"] = torch.nn.functional.cosine_similarity(
                    to, to.roll(half, 0), dim=-1).flatten().tolist() if half else []
            row["wall_s"] = round(time.time() - t0, 1)
            rows.append(row)
            print(f"{sd.name}: frames {len(row['pos_err_m'])} max_pos_err {max(row['pos_err_m']):.4f} m "
                  f"ended_early_at {row['ended_early_at']} {row['wall_s']} s", flush=True)
    finally:
        if env is not None:
            env.close()
    return rows


def _stats(x, low_is_bad: bool) -> dict:
    import numpy as np

    a = np.asarray(x, dtype=float)
    if a.size == 0:
        return {"n": 0}
    out = {"n": int(a.size), "median": float(np.median(a)), "mean": float(a.mean())}
    out.update({"p05": float(np.percentile(a, 5)), "min": float(a.min())} if low_is_bad
               else {"p95": float(np.percentile(a, 95)), "max": float(a.max())})
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("/workspace/p6all"))
    p.add_argument("--out", type=Path, default=Path("/workspace/renderer_check.json"))
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--chunk", type=int, default=10,
                   help="consecutive scenes per process; 10 = how scripts/p6_collect_p6v3_eval.sh collected them. "
                        "MetaDrive carries state between episodes of one process, so this changes the replay")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=16, help="torch threads per worker")
    p.add_argument("--max-scenes", type=int, default=None)
    p.add_argument("--physics-only", action="store_true")
    p.add_argument("--skip-tokens", action="store_true", help="render and compute PSNR, but no DINOv2 tokens")
    p.add_argument("--fresh-env", action="store_true", help="close the engine after every scene")
    p.add_argument("--shuffle-seed", type=int, default=None, help="visit the scenes in a shuffled order")
    p.add_argument("--require-renderer-regex", default="NVIDIA")
    p.add_argument("--max-ego-cm", type=float, default=5.0)
    p.add_argument("--min-cosine", type=float, default=0.95)
    a = p.parse_args()
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):  # the container limits the number of threads
        os.environ.setdefault(k, str(a.threads))
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # the encoder runs on the CPU (this does not affect EGL)
    scenes = sorted(str(d) for d in (a.data / "scenes").glob("p6_test_heldout_*"))[: a.max_scenes]
    if not scenes:
        print("error: no p6_test_heldout_* scenes", file=sys.stderr)
        return 2
    if a.shuffle_seed is not None:
        import random

        random.Random(a.shuffle_seed).shuffle(scenes)
    opts = {"fresh_env": a.fresh_env, "skip_tokens": a.skip_tokens, "physics_only": a.physics_only, "stride": a.stride, "threads": a.threads,
            "require_renderer_regex": a.require_renderer_regex}
    chunks = [scenes[k:k + a.chunk] for k in range(0, len(scenes), a.chunk)]
    if a.workers < len(chunks):
        print(f"note: {len(chunks)} chunks on {a.workers} workers: some chunks share a process", file=sys.stderr)
    with ProcessPoolExecutor(max(1, a.workers), mp_context=get_context("spawn")) as ex:
        futures = [ex.submit(check_scenes, c, opts) for c in chunks]
        try:
            rows = sorted((r for f in futures for r in f.result()), key=lambda r: r["scene_id"])
        except Exception as exc:
            print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 23 if "Renderer" in type(exc).__name__ else 1

    def flat(key):
        return [v for r in rows for v in (r.get(key) or [])]

    early = [r["scene_id"] for r in rows if r["ended_early_at"] is not None]
    summary = {
        "scenes": len(rows), "gl_renderers": sorted({str(r["gl_renderer"]) for r in rows}),
        "ego_pos_err_m": _stats(flat("pos_err_m"), False), "ego_yaw_err_deg": _stats(flat("yaw_err_deg"), False),
        "ego_speed_err_mps": _stats(flat("speed_err_mps"), False), "ended_early": early,
    }
    ok_ego = summary["ego_pos_err_m"]["max"] * 100 <= a.max_ego_cm and not early
    verdict = {"ego_replay_ok": ok_ego, "max_ego_cm": a.max_ego_cm, "min_cosine": a.min_cosine}
    summary["reset_s"] = _stats([r["reset_s"] for r in rows], False)
    summary["close_s"] = _stats([r["close_s"] for r in rows if "close_s" in r], False)
    if not a.physics_only:
        summary["psnr_db"] = {c: _stats([v for r in rows for v in r["psnr"][c]], True) for c in rows[0]["psnr"]}
        summary["psnr_db"]["all"] = _stats([v for r in rows for c in r["psnr"].values() for v in c], True)
        if a.skip_tokens:
            summary["psnr_only"] = True
        summary["token_cosine"] = _stats(flat("cosine"), True)
        summary["token_cosine_scene_mean_removed"] = _stats(flat("cosine_scene_mean_removed"), True)
        summary["token_cosine_reference_other_frame"] = _stats(flat("cosine_reference_other_frame"), True)
        # Pixels are only comparable where the ego stands at the stored pose: the same numbers for frames within 1 cm
        psnr1, cos1, n1 = [], [], 0
        for r in rows:
            per = len(r["cosine"]) // max(len(r["img_frames"]), 1)
            for j, i in enumerate(r["img_frames"]):
                if r["pos_err_m"][i - 1] <= 0.01:
                    n1 += 1
                    psnr1 += [r["psnr"][c][j] for c in r["psnr"]]
                    cos1 += r["cosine"][j * per:(j + 1) * per]
        summary["frames_with_ego_within_1cm"] = {"frames": n1, "of": len(flat("img_frames")),
                                                 "psnr_db": _stats(psnr1, True), "token_cosine": _stats(cos1, True)}
        if not a.skip_tokens:
            verdict["cosine_ok"] = summary["token_cosine"]["median"] >= a.min_cosine
    verdict["pass"] = all(v for k, v in verdict.items() if k.endswith("_ok"))
    report = {"schema": "p6-renderer-check/1", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "physics_only": a.physics_only, "stride": a.stride, "chunk": a.chunk, "fresh_env": a.fresh_env, "shuffle_seed": a.shuffle_seed,
              "order": [Path(s).name for s in scenes], "summary": summary, "verdict": verdict, "scenes": rows}
    a.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "verdict": verdict}, indent=1))
    return 0 if verdict["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
