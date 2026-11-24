"""P26 CPU measurements of the LSS-BEV baseline at the CONFIGURED resolution (144x256, T=4, 6 cameras).

Measures, per batch size (each in a fresh process so peak RSS is not inherited):
  * parameter count (EXACT, from the torch module);
  * one training step (forward + loss + backward + clip + AdamW step): median over --iters after one warm-up;
  * eval forward (no grad) median;
  * saved-for-backward bytes of the training forward+loss (torch saved_tensors_hooks, unique storages, fp32);
  * process peak RSS (ru_maxrss) and the RSS right after model construction (baseline), so the delta is the
    working-set growth of the step.

This is CPU work with CUDA hidden (CUDA_VISIBLE_DEVICES must be empty). It is a MEASUREMENT, not training and not a
GPU estimate. Numbers are only comparable under the recorded load (uptime, threads, iterations).

    CUDA_VISIBLE_DEVICES= .venv/bin/python -m openrealityview.training.p26_cpu_measure --drive --out runs/p26/ml/cpu_measure.json
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SCENE = REPO / "examples" / "fixture" / "scenes" / "scene_0000"
TRAIN_CFG = REPO / "configs" / "train_bev.yaml"
#: fixture frame indices with a full T=4 history (index >= 3), one per batch element
FRAME_INDICES = [4, 5, 6, 7]


def _load_uptime() -> list:
    try:
        return [float(x) for x in Path("/proc/loadavg").read_text().split()[:3]]
    except OSError:  # pragma: no cover
        return []


def measure(batch: int, iters: int, threads: int) -> dict:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("refused: CUDA_VISIBLE_DEVICES must be exactly empty")
    sys.path.insert(0, str(REPO / "src"))
    import numpy as np
    import torch
    import yaml
    from torch.autograd.graph import saved_tensors_hooks

    from openrealityview.models.lss_bev import LSSBEV
    from openrealityview.training import baseline as BL
    from openrealityview.training import data as D

    if torch.cuda.is_available():
        raise SystemExit("refused: CUDA is available")
    torch.set_num_threads(threads)
    cfg = yaml.safe_load(TRAIN_CFG.read_text(encoding="utf-8"))   # CONFIGURED resolution, no tiny overrides
    src = D.BevSceneSource(SCENE, cfg)
    t0 = time.perf_counter()
    inputs, targets, masks = D.collate([src.sample(i) for i in FRAME_INDICES[:batch]])
    data_s = time.perf_counter() - t0
    x = {k: torch.as_tensor(v) for k, v in inputs.items()}
    torch.manual_seed(0)
    model = LSSBEV.from_config(cfg).train()
    n_params = sum(p.numel() for p in model.parameters())
    baseline_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    def step() -> float:
        t = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        out = BL.model_forward(model, x)
        loss = BL.bev_loss(out, targets, masks)["total"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        return time.perf_counter() - t

    step()  # warm-up
    times = [step() for _ in range(iters)]

    model.eval()
    with torch.no_grad():
        BL.model_forward(model, x)
        ev = []
        for _ in range(iters):
            t = time.perf_counter()
            BL.model_forward(model, x)
            ev.append(time.perf_counter() - t)
    model.train()

    saved: dict = {}

    def _pack(t):
        try:
            saved[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
        except Exception:  # pragma: no cover
            pass
        return t

    opt.zero_grad(set_to_none=True)
    with saved_tensors_hooks(_pack, lambda t: t):
        out = BL.model_forward(model, x)
        loss = BL.bev_loss(out, targets, masks)["total"]
    loss.backward()
    opt.zero_grad(set_to_none=True)

    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    med = float(np.median(times))
    return {
        "batch": batch,
        "threads": threads,
        "iters": iters,
        "config": "configs/train_bev.yaml (configured 144x256, T=4, 6 cameras, 240x160 BEV)",
        "params": int(n_params),
        "saved_bytes_fp32_train_forward": int(sum(saved.values())),
        "step_seconds_median": med,
        "step_seconds_all": [round(t, 4) for t in times],
        "eval_forward_seconds_median": float(np.median(ev)),
        "data_load_seconds_for_batch": round(data_s, 3),
        "rss_after_model_build_mb": round(baseline_rss_mb, 1),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "peak_rss_growth_mb": round(peak_rss_mb - baseline_rss_mb, 1),
        "loss_total_last": float(loss.detach()),
        "torch": torch.__version__,
        "loadavg_before_run": _load_uptime(),
        "loadavg_after_run": _load_uptime(),
        "measured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def drive(batches, iters: int, threads: int, out: Path) -> dict:
    rows = []
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    for b in batches:
        proc = subprocess.run(
            [sys.executable, "-m", "openrealityview.training.p26_cpu_measure", "--single", "--batch", str(b),
             "--iters", str(iters), "--threads", str(threads)],
            cwd=str(REPO), env=env, capture_output=True, text=True, timeout=1800)
        line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
        if proc.returncode != 0 or not line.startswith("{"):
            rows.append({"batch": b, "error": proc.stderr[-2000:], "returncode": proc.returncode})
            continue
        rows.append(json.loads(line))
    rep = {"rows": rows, "label": "CPU MEASUREMENT (torch 2.14.1+cpu, fp32); not a GPU measurement"}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="openrealityview.training.p26_cpu_measure")
    ap.add_argument("--single", action="store_true", help="measure one batch size and print JSON")
    ap.add_argument("--drive", action="store_true", help="run --single for batch sizes 1,2,4 and write --out")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=str(REPO / "runs" / "p26" / "ml" / "cpu_measure.json"))
    args = ap.parse_args(argv)
    if args.single:
        print(json.dumps(measure(args.batch, args.iters, args.threads)))
        return 0
    if args.drive:
        rep = drive([1, 2, 4], args.iters, args.threads, Path(args.out))
        for r in rep["rows"]:
            if "error" in r:
                print(f"B={r['batch']} ERROR rc={r['returncode']}")
            else:
                print(f"B={r['batch']} params={r['params']} step_median={r['step_seconds_median']:.3f}s "
                      f"eval_median={r['eval_forward_seconds_median']:.3f}s saved_fp32={r['saved_bytes_fp32_train_forward']/1e6:.1f}MB "
                      f"peak_rss={r['peak_rss_mb']:.0f}MB growth={r['peak_rss_growth_mb']:.0f}MB")
        print(f"wrote {args.out}")
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
