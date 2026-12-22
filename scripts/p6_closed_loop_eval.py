#!/usr/bin/env python3
"""Closed-loop evaluation of one policy on held-out MetaDrive maps (P6 world-model slice).

One episode = one map seed. Writes ``<out>/episodes/<split>_<seed>_<policy>.json`` per episode and ``<out>/summary.json``
(bootstrap intervals over episodes, paired BC-vs-WM differences on shared seeds, per-step timing).

Examples (from the repo root; CPU, untrained plumbing smoke, rendered)::

    CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/p6_closed_loop_eval.py --policy wm --checkpoint none \\
        --wm-profile cpu_smoke --split test_heldout --episodes 2 --max-steps 10 --out runs/p6/eval/wm_smoke

    CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/p6_closed_loop_eval.py --policy expert --split val \\
        --episodes 3 --max-steps 100 --no-render --out runs/p6/eval/expert_val

Render backend: ``--render-backend hardware`` asks the simulator not to force software GL (the rented GPU box). It is
refused (exit 2, nothing run) when the simulator has no ``render_backend`` option yet, so a hardware claim can never be
served by llvmpipe silently. ``--render-backend software`` is the workstation default. The CLI flag wins over
``env_overrides.render_backend`` in configs/p6_eval.yaml. The value is written into the run key and the summary.

Local Intel iGPU (hardware GL on the workstation): ``--render-backend hardware --hardware-egl-vendor mesa
--require-renderer-regex Intel`` pins the Mesa EGL vendor (NVIDIA is refused) and refuses any run whose GL renderer does
not match the regex. The GL renderer is recorded in every episode JSON and in the summary provenance.

Eval-time planner settings (wm checkpoints only, with --checkpoint PATH): ``--planner-override KEY=VAL`` (repeatable,
keys in worldmodel.checkpoint.PLANNER_EVAL_KEYS) and ``--planner-disable-safety`` (the H2 ablation: the CEM cost drops the
collision and off-road terms; same weights). Both are in the run key and the summary provenance.

Exit codes: 0 run finished (episodes that errored are recorded as termination "error"; see summary), 1 unexpected abort,
2 usage or configuration error (including a split/seed mismatch, --no-render with an image policy, and a hardware render
request that cannot be honoured), 3 REFUSED by the GPU gate (``--device cuda`` without a passing scope ``p6_eval``
approval; nothing was imported or run), 23 a hardware request met a software renderer (the run stops; no more episodes).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

REPO = Path(__file__).resolve().parents[1]
if (REPO / "src").is_dir() and str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

EXIT_OK = 0
EXIT_ABORT = 1
EXIT_USAGE = 2
EXIT_REFUSED = 3
EXIT_RENDER_REFUSED = 23  # a hardware request met a software renderer (closed_loop.render.RenderRefused)
# eval only, never collected: test_vn_stress (Vietnam-style stress), test_v2 (fresh maps for world model v2)
ALL_SPLITS = ("val", "test_heldout", "test_vn_stress", "test_v2")
LABEL_EXPERT = "EXPERT_PRIVILEGED_REFERENCE"
LABEL_BASELINE = "NON_LEARNED_BASELINE"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=REPO / "configs" / "p6_eval.yaml")
    p.add_argument("--policy", required=True, choices=["bc", "wm", "expert", "random", "constant"])
    p.add_argument("--checkpoint", default="none",
                   help="checkpoint path for bc/wm, or 'none' for an UNTRAINED model built from the config (default)")
    p.add_argument("--wm-profile", default="cpu_smoke", help="profile of configs/p6_worldmodel.yaml (default cpu_smoke)")
    p.add_argument("--split", required=True, choices=list(ALL_SPLITS))
    p.add_argument("--episodes", type=int, default=None, help="number of consecutive map seeds (default: config)")
    p.add_argument("--seed-start", type=int, default=None, help="first map seed (default: first seed of the split)")
    p.add_argument("--max-steps", type=int, default=None, help="control steps per episode (default: config)")
    p.add_argument("--max-wall-s", type=float, default=None, help="per-episode wall guard in seconds (default: config)")
    p.add_argument("--out", type=Path, required=True, help="output directory (episodes/ and summary.json)")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                   help="cuda: requires the ORV gate (scope p6_eval) and --i-have-gpu-approval")
    p.add_argument("--render", action=argparse.BooleanOptionalAction, default=None,
                   help="render the six cameras (default: on for bc/wm, off for expert/random/constant)")
    p.add_argument("--render-backend", choices=["software", "hardware"], default=None,
                   help="simulator GL backend: hardware = do not force llvmpipe (needs rendering; refused if the "
                        "simulator has no render_backend option). Default: env_overrides of configs/p6_eval.yaml, "
                        "else the simulator's default (software)")
    p.add_argument("--hardware-egl-vendor", choices=["default", "mesa"], default=None,
                   help="with --render-backend hardware: mesa pins the Mesa EGL vendor (local Intel iGPU; NVIDIA is "
                        "refused); default leaves EGL alone (rented GPU). Refused with any other backend")
    p.add_argument("--require-renderer-regex", default=None, metavar="REGEX",
                   help="the GL renderer must match REGEX after the first reset (e.g. 'Intel'); a mismatch is an "
                        "episode error. Needs rendering")
    p.add_argument("--planner-override", action="append", default=[], metavar="KEY=VAL",
                   help="eval-time CEM setting for a wm checkpoint (repeatable; keys in PLANNER_EVAL_KEYS, e.g. "
                        "population=64, w_collision=2.0, disable_safety=true)")
    p.add_argument("--planner-disable-safety", action="store_true",
                   help="H2 ablation: planner without the collision and off-road cost terms (= --planner-override "
                        "disable_safety=true)")
    p.add_argument("--label", default=None,
                   help="output label (default is derived: CPU_SMOKE_PLUMBING_ONLY for untrained CPU runs, etc.)")
    p.add_argument("--resume", action="store_true", help="skip episodes whose JSON already exists (same run key)")
    p.add_argument("--retry-errors", action="store_true", help="with --resume: also re-run episodes that errored")
    p.add_argument("--fresh-env-per-episode", action="store_true",
                   help="close the simulator engine after every episode, so no episode depends on the ones before it "
                        "(part of the run key; the policy stays loaded)")
    p.add_argument("--no-store-steps", action="store_true", help="omit the per-step records from episode JSONs")
    p.add_argument("--i-have-gpu-approval", dest="gpu_approval", action="store_true",
                   help="assert GPU approval (also needs the approval file and token; see the runbook)")
    return p



def _log(msg: str) -> None:
    print(msg, flush=True)


def _derive_label(policy: str, device: str, untrained: bool) -> str:
    if policy == "expert":
        return LABEL_EXPERT
    if policy in ("random", "constant"):
        return LABEL_BASELINE
    if device == "cuda":
        return "GPU_UNTRAINED_PLUMBING_ONLY" if untrained else "GPU_EVAL"
    return "CPU_SMOKE_PLUMBING_ONLY" if untrained else "CPU_EVAL"


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)

    # ---- configuration (usage errors -> 2), before any heavy import
    from openrealityview.closed_loop.config import (
        REPO_ROOT, load_eval_config, load_splits, load_yaml, resolve_seeds, env_config_for, parse_planner_overrides,
    )
    from openrealityview.closed_loop.policies import IMAGE_POLICIES

    cfg_path = args.config if args.config.is_absolute() else (REPO / args.config)
    try:
        cfg = load_eval_config(cfg_path)
        metadrive_cfg = load_yaml(Path(cfg["_paths"]["metadrive"]))
        splits = load_splits(Path(cfg["_paths"]["metadrive"]))
        seeds = resolve_seeds(splits, args.split, args.episodes if args.episodes is not None else
                              int(cfg.get("defaults", {}).get("episodes", 2)), args.seed_start)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: configuration: {exc}", file=sys.stderr)
        return EXIT_USAGE

    render = args.render if args.render is not None else (args.policy in IMAGE_POLICIES)
    if args.policy in IMAGE_POLICIES and not render:
        print("error: --no-render is only valid for expert/random/constant (image policies need the cameras)",
              file=sys.stderr)
        return EXIT_USAGE
    max_steps = int(args.max_steps if args.max_steps is not None else cfg["episode"]["max_steps"])
    if max_steps < 1:
        print("error: --max-steps must be >= 1", file=sys.stderr)
        return EXIT_USAGE
    max_wall_s = args.max_wall_s if args.max_wall_s is not None else cfg["episode"].get("max_wall_s")

    # ---- render backend (exit 2): a hardware request is refused, never silently served by llvmpipe
    from openrealityview.closed_loop.render import (
        RenderBackendError, apply_render_backend, require_render_backend, resolve_render_backend,
    )

    try:
        backend = resolve_render_backend(args.render_backend, cfg.get("env_overrides"))
        require_render_backend(backend, render=render)
    except RenderBackendError as exc:
        print(f"error: render backend: {exc}", file=sys.stderr)
        return EXIT_USAGE

    # ---- eval-time options (usage errors, exit 2, nothing run): checked before the GPU gate and any heavy import
    try:
        planner_overrides = parse_planner_overrides(args.planner_override, disable_safety=args.planner_disable_safety)
    except ValueError as exc:
        print(f"error: --planner-override: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if planner_overrides and args.policy != "wm":
        print("error: planner overrides (--planner-override / --planner-disable-safety) apply to --policy wm only",
              file=sys.stderr)
        return EXIT_USAGE
    if planner_overrides and args.checkpoint in (None, "", "none", "None"):
        print("error: planner overrides need a trained checkpoint (--checkpoint PATH); an untrained model would ignore "
              "them", file=sys.stderr)
        return EXIT_USAGE
    if args.hardware_egl_vendor is not None and backend != "hardware":
        print("error: --hardware-egl-vendor applies to --render-backend hardware only", file=sys.stderr)
        return EXIT_USAGE
    if args.require_renderer_regex is not None:
        import re

        if not render:
            print("error: --require-renderer-regex needs rendering (drop --no-render)", file=sys.stderr)
            return EXIT_USAGE
        try:
            re.compile(args.require_renderer_regex)
        except re.error as exc:
            print(f"error: --require-renderer-regex is not a valid regular expression: {exc}", file=sys.stderr)
            return EXIT_USAGE

    # ---- GPU gate (exit 3) before any torch/metadrive import
    if args.device == "cuda":
        from openrealityview.closed_loop.gpu_gate import SCOPE_EVAL, check_scope

        decision = check_scope(scope=SCOPE_EVAL, config_path=cfg_path, flag_present=args.gpu_approval)
        if not decision.approved:
            print(decision.as_text(), file=sys.stderr)
            print("REFUSED: --device cuda needs the ORV gate (scope p6_eval). Nothing was imported or run.",
                  file=sys.stderr)
            return EXIT_REFUSED
        _log(f"gate: {decision.status} (scope={SCOPE_EVAL}, config_sha256={decision.config_sha256[:12]}...)")
    else:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

    # ---- policy and environment
    from openrealityview.closed_loop.harness import build_summary, load_episodes, make_meta, run_suite, ConflictError
    from openrealityview.closed_loop.render import RenderRefused
    from openrealityview.closed_loop.policies import build_policy

    wm_cfg = None
    untrained_requested = args.policy in IMAGE_POLICIES and args.checkpoint in (None, "", "none", "None")
    if untrained_requested:  # the profile only shapes an UNTRAINED build; a checkpoint carries its own config
        from openrealityview.worldmodel.trainer import load_config

        try:
            wm_cfg = load_config(cfg["_paths"]["worldmodel"], None if args.wm_profile in ("", "default") else args.wm_profile)
        except (OSError, KeyError, ValueError) as exc:
            print(f"error: world-model config: {exc}", file=sys.stderr)
            return EXIT_USAGE
    try:
        policy, pinfo = build_policy(
            args.policy, checkpoint=args.checkpoint, wm_config=wm_cfg,
            device=args.device, constant_action=cfg.get("constant_action", [0.0, 0.2]),
            random_seed=int(cfg.get("random_seed", 0)), planner_overrides=planner_overrides or None,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"error: policy: {exc}", file=sys.stderr)
        return EXIT_USAGE

    if args.device == "cuda" and pinfo.get("untrained"):
        print("error: an UNTRAINED model is built on CPU only; use --device cpu for --checkpoint none, or pass a "
              "trained checkpoint with --device cuda", file=sys.stderr)
        return EXIT_USAGE
    label = LABEL_EXPERT if args.policy == "expert" else (args.label or _derive_label(args.policy, args.device,
                                                                                    bool(pinfo.get("untrained"))))
    if args.policy == "expert" and args.label not in (None, LABEL_EXPERT):
        _log(f"note: --label {args.label!r} ignored: the expert is always {LABEL_EXPERT}")
    wm_profile = args.wm_profile if args.policy in IMAGE_POLICIES else None
    env_cfg = env_config_for(metadrive_cfg, splits, args.split, max_steps=max_steps, render=render,
                             overrides=cfg.get("env_overrides") or {})
    env_cfg = apply_render_backend(env_cfg, backend)
    if args.hardware_egl_vendor is not None:  # CLI wins over env_overrides; part of the env config (run key)
        env_cfg["hardware_egl_vendor"] = args.hardware_egl_vendor
    if args.require_renderer_regex is not None:
        env_cfg["require_renderer_regex"] = args.require_renderer_regex
    out = args.out if args.out.is_absolute() else (REPO / args.out)
    applied_overrides = dict(pinfo.get("planner_overrides") or {})
    if planner_overrides and applied_overrides != planner_overrides:  # the loader must apply exactly what was asked
        print(f"error: planner overrides applied {applied_overrides} != requested {planner_overrides}",
              file=sys.stderr)
        return EXIT_USAGE
    meta = make_meta(label=label, policy_info=pinfo, policy_name=args.policy, split=args.split, env_config=env_cfg,
                     max_steps=max_steps, render=render, wm_profile=wm_profile, max_wall_s=max_wall_s,
                     repo_root=REPO_ROOT, render_backend=backend, planner_overrides=applied_overrides,
                     fresh_env=args.fresh_env_per_episode)
    _log(f"[closed-loop] policy={args.policy} label={label} untrained={pinfo.get('untrained')} split={args.split} "
         f"seeds={seeds[0]}..{seeds[-1]} ({len(seeds)}) max_steps={max_steps} render={render} device={args.device} "
         f"render_backend={backend or 'sim-default'} out={out}")

    from openrealityview.sim.metadrive_env import P6MetaDriveEnv

    def env_factory():
        return P6MetaDriveEnv(env_cfg)

    t0 = time.perf_counter()
    try:
        stats = run_suite(env_factory=env_factory, policy=policy, seeds=seeds, split=args.split, out_dir=out,
                          max_steps=max_steps, meta=meta, max_wall_s=max_wall_s,
                          store_steps=not args.no_store_steps, resume=args.resume, retry_errors=args.retry_errors,
                          fresh_env=args.fresh_env_per_episode,
                          log=_log)
    except ConflictError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except RenderRefused as exc:  # hardware requested, software renderer reported: the run stops (exit 23)
        print(f"REFUSED: {exc}. No further episodes were run; the episodes so far are on disk.", file=sys.stderr)
        return EXIT_RENDER_REFUSED
    except Exception as exc:  # unexpected: the run stops, episodes so far are on disk
        print(f"ABORT: {type(exc).__name__}: {str(exc)[:500]}", file=sys.stderr)
        return EXIT_ABORT
    _log(f"[closed-loop] episodes run={stats['ran']} skipped={stats['skipped']} errors={stats['errors']} "
         f"wall_s={time.perf_counter() - t0:.1f}")

    eval_cfg = cfg.get("bootstrap", {})
    comparisons = [tuple(c) for c in cfg.get("comparisons", [])]
    episodes_on_disk = load_episodes(out)
    gl_renderers = sorted({str(e.get("gl_renderer")) for e in episodes_on_disk if e.get("gl_renderer")})
    summary = build_summary(
        episodes_on_disk, label=label, out_dir=str(out), comparisons=comparisons,
        n_resamples=int(eval_cfg.get("n_resamples", 2000)), seed=int(eval_cfg.get("seed", 0)),
        confidence=float(eval_cfg.get("confidence", 0.95)),
        provenance={"config": cfg["_paths"]["eval_config"], "metadrive_config": cfg["_paths"]["metadrive"],
                    "worldmodel_config": cfg["_paths"]["worldmodel"], "git": meta["git"],
                    "device": args.device, "gpu_gate_passed": args.device == "cuda",
                    "render_backend": backend or "sim-default",
                    "hardware_egl_vendor": env_cfg.get("hardware_egl_vendor"),
                    "require_renderer_regex": env_cfg.get("require_renderer_regex"),
                    "gl_renderers": gl_renderers,
                    "fresh_env_per_episode": bool(args.fresh_env_per_episode),
                    "planner_overrides": applied_overrides,
                    "planner_disable_safety": bool(applied_overrides.get("disable_safety", False))},
    )
    tmp = out / "summary.json.tmp"
    out.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, out / "summary.json")
    _print_short_summary(summary)
    return EXIT_OK


def _print_short_summary(summary: dict) -> None:
    for split, block in summary.get("splits", {}).items():
        for lab, g in block.get("groups", {}).items():
            m = g["metrics"]

            def fmt(name: str) -> str:
                key = "rate" if name in ("success", "collision", "offroad") else "mean"
                val = m[name][key]
                if val is None:
                    return "n/a"
                return f"{val:.3f} [{m[name]['ci_lo']:.3f},{m[name]['ci_hi']:.3f}]"

            _log(f"[summary] {split}/{lab} label={g['label']} n_valid={g['n_valid']}/{g['n_episodes']} "
                 f"error={g['n_error']} success={fmt('success')} collision={fmt('collision')} "
                 f"offroad={fmt('offroad')} route_completion={fmt('route_completion')} "
                 f"sim_ms/step={g['timing']['sim_ms_per_step']} policy_ms/step={g['timing']['policy_ms_per_step']}")
        for comp in block.get("comparisons", []):
            _log(f"[summary] paired {comp['definition']} n_pairs={comp['n_pairs']} success_diff="
                 f"{comp['metrics']['success']['diff']}")
        for w in block.get("warnings", []):
            _log(f"[summary] WARNING {w}")


if __name__ == "__main__":
    raise SystemExit(main())
