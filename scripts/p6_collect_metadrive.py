#!/usr/bin/env python3
"""Collect MetaDrive episodes into the ORV dataset layout (P6 world-model slice).

One episode = one scene = one MetaDrive map seed. An episode terminates on crash_vehicle / crash_object /
out_of_road / arrive_dest or after ``max_steps`` control steps. Each frame is written as soon as its
supervision arrives. When a scene is closed, ``episode_done.json`` is written next to it (the completion record).

Renderer. ``--render-backend`` selects the GL backend (default: ``env.render_backend`` of the config, i.e.
``software``). ``software`` forces Mesa llvmpipe. ``hardware`` sets no forcing variable; ``--hardware-egl-vendor mesa``
pins the Mesa EGL vendor (local Intel iGPU), ``default`` leaves EGL alone (rented GPU). ``--require-renderer-regex``
(e.g. ``Intel``) refuses any renderer whose GL_RENDERER string does not match. The renderer that actually came up is
read from the env after the first reset. The scene metadata records it (``SceneMetadata.generator``). A scene is never
written when that renderer is refused or cannot be verified: the run exits 23 and nothing from that renderer is written.
A dataset directory must hold one renderer: a resumed run whose renderer differs from the scenes already on disk exits 23.

Resume. ``--resume`` skips every seed whose scene is complete (``episode_done.json`` present and consistent, see
``sim/writer.scene_is_complete``) and rewrites the others. An incomplete scene is removed only if it carries the
generated marker written by DatasetWriter; anything else is left alone (exit 2).

Parallel runs. Several processes may write into the same dataset directory (disjoint seeds). Give them
``--skip-manifest``; afterwards run once with ``--manifest-only`` to write ``manifest.json`` for the whole directory.

Usage (tiny smoke run from the repo root)::

    CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/p6_collect_metadrive.py \\
        --config configs/p6_metadrive.yaml --split train --episodes 2 --max-steps 60 \\
        --out runs/p6/data/tiny

Outputs: ``<out>/`` (scenes/, manifest.json) and a summary JSON (default ``<out>_summary_<split>.json`` next to the
dataset directory, or ``--summary-path``). Schema ``p6-collect-summary/2``: render backend and GL renderer, the effective
env and noise configuration, one row per scene (timings, peak RSS, load), and the run's wall time.

Exit codes: 0 success, 2 usage / config error, 23 renderer refused (mismatch, not verifiable, NVIDIA under the Mesa pin,
regex mismatch, or a dataset directory that already holds another renderer; nothing from it is written).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import resource
import shutil
import socket
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
if (REPO / "src").is_dir() and str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

#: Fixed order so that the per-episode noise seed does not depend on Python's per-process hash salt.
SPLIT_ORDER = ("train", "val", "test_heldout")
SUMMARY_SCHEMA = "p6-collect-summary/2"
RENDER_BACKEND_CHOICES = ("software", "hardware")
HARDWARE_EGL_VENDOR_CHOICES = ("mesa", "default")
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_RENDERER_REFUSED = 23


class RendererRefused(RuntimeError):
    """The renderer the env reports is not the requested one, cannot be verified, or conflicts with the dataset."""


def _load_config(path: Path) -> dict:
    import yaml

    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return data


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=REPO / "configs" / "p6_metadrive.yaml")
    p.add_argument("--split", choices=list(SPLIT_ORDER), default=None, help="required unless --manifest-only")
    p.add_argument("--episodes", type=int, default=None, help="number of episodes (= scenes); required unless "
                                                              "--manifest-only")
    p.add_argument("--max-steps", type=int, default=None, help="override env.max_steps (control steps)")
    p.add_argument("--out", type=Path, required=True, help="dataset directory (gets scenes/ and manifest.json)")
    p.add_argument("--seed-start", type=int, default=None,
                   help="first MetaDrive map seed (default: start of the split's seed range)")
    p.add_argument("--noise-sigma", type=float, default=None, help="override noise.sigma")
    p.add_argument("--noise-burst-prob", type=float, default=None, help="override noise.burst_prob")
    p.add_argument("--render-backend", choices=RENDER_BACKEND_CHOICES, default=None,
                   help="GL backend of the cameras: software (forced llvmpipe) or hardware (no forcing; EGL picks the "
                        "default device). Default: env.render_backend of the config (software). The flag wins over "
                        "the config. A renderer that does not match the backend is refused (exit 23)")
    p.add_argument("--hardware-egl-vendor", choices=HARDWARE_EGL_VENDOR_CHOICES, default=None,
                   help="with --render-backend hardware: mesa pins the Mesa EGL vendor (local Intel iGPU, refuses "
                        "NVIDIA); default leaves EGL alone (rented GPU)")
    p.add_argument("--require-renderer-regex", default=None,
                   help="the GL renderer must match this regex after the first reset, e.g. 'Intel'; else exit 23")
    p.add_argument("--resume", action="store_true",
                   help="skip seeds whose scene is complete (episode_done.json); rewrite the others")
    p.add_argument("--skip-manifest", action="store_true",
                   help="do not write manifest.json (use with parallel runs; build it once with --manifest-only)")
    p.add_argument("--manifest-only", action="store_true",
                   help="only write manifest.json for --out (no simulator, no episodes)")
    p.add_argument("--summary-path", type=Path, default=None,
                   help="summary JSON path (default: <out>_summary_<split>.json next to the dataset directory)")
    return p


def _renderer_problem(env) -> "str | None":
    """None when the env verified the requested renderer; otherwise why not (fail closed)."""
    if env.renderer_mismatch is False:
        return None
    if env.renderer_mismatch is None:
        return (f"the GL renderer could not be verified (render_backend={env.render_backend!r}; "
                "renderer_mismatch is None: render=false or the engine has not started)")
    if env.gl_renderer is None:
        return f"the GL renderer could not be queried (render_backend={env.render_backend!r})"
    return f"GL renderer {env.gl_renderer!r} does not match render_backend={env.render_backend!r}"


def _discard_scene(out_dir: Path, scene_dir: Path) -> None:
    """Remove a scene directory that THIS run has just begun. Anything else is left untouched."""
    from openrealityview.datasets.export import GENERATED_MARKER

    if scene_dir.parent != out_dir / "scenes" or not (scene_dir / GENERATED_MARKER).is_file():
        print(f"warning: not removing {scene_dir}: not a generated scene of this run", file=sys.stderr)
        return
    shutil.rmtree(scene_dir)


def _ms(seconds: float) -> float:
    return round(1000.0 * float(seconds), 2)


def _peak_rss_mb() -> float:
    """Peak resident set size of this process so far (Linux ru_maxrss is in KiB)."""
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def _row_from_done(rec: dict, scene_dir: Path) -> dict:
    row = dict(rec.get("row", {}))
    row.update(scene_id=rec["scene_id"], seed=rec.get("seed"), steps=rec.get("n_frames"),
               terminal=rec.get("terminal_reason"), scene_dir=str(scene_dir), resumed=True,
               render_backend=rec.get("render_backend"), gl_renderer=rec.get("gl_renderer"),
               render_method=rec.get("render_method"), msaa_samples=rec.get("msaa_samples"))
    return row


def _manifest_only(out_dir: Path) -> int:
    from openrealityview.geometry.warp import BevGridSpec
    from openrealityview.sim.writer import write_manifest

    if not (out_dir / "scenes").is_dir():
        print(f"error: {out_dir}/scenes does not exist; nothing to write a manifest for", file=sys.stderr)
        return EXIT_USAGE
    path = write_manifest(out_dir, BevGridSpec.from_yaml(REPO / "configs" / "bev.yaml"))
    n_scenes = sum(1 for p in (out_dir / "scenes").iterdir() if p.is_dir())
    print(f"[p6] manifest written: {path} ({n_scenes} scene directories)", flush=True)
    return EXIT_OK


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = args.out if args.out.is_absolute() else REPO / args.out
    if args.manifest_only:
        return _manifest_only(out_dir)
    if args.split is None or args.episodes is None:
        print("error: --split and --episodes are required (unless --manifest-only)", file=sys.stderr)
        return EXIT_USAGE

    t_run0 = time.perf_counter()
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    load_start = os.getloadavg()[0]
    cfg_path = args.config if args.config.is_absolute() else REPO / args.config
    try:
        cfg = _load_config(cfg_path)
    except (OSError, ValueError) as exc:
        print(f"error: cannot read config: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if args.episodes < 1:
        print("error: --episodes must be >= 1", file=sys.stderr)
        return EXIT_USAGE

    from openrealityview.datasets.p6_validate import renderer_from_generator
    from openrealityview.geometry.warp import BevGridSpec
    from openrealityview.sim.expert import (
        ExecutedActionSampler,
        ManeuverActionSampler,
        ManeuverConfig,
        P6NoiseConfig,
    )
    from openrealityview.sim.gl_backend import (
        HEADLESS_GL_ENV, RendererGuardError, check_hardware_egl_vendor, check_render_backend, check_renderer_regex,
    )
    from openrealityview.datasets.export import GENERATED_MARKER
    from openrealityview.sim.writer import P6EpisodeWriter, scene_is_complete, scene_metadata, split_seed_ranges, \
        write_manifest

    splits = cfg.get("splits", {})
    if args.split not in splits:
        print(f"error: split {args.split!r} not in config", file=sys.stderr)
        return EXIT_USAGE
    seed_range = split_seed_ranges(splits)[args.split]
    start = args.seed_start if args.seed_start is not None else seed_range.start
    seeds = list(range(start, start + args.episodes))
    if any(s not in seed_range for s in seeds):
        print(f"error: seeds {seeds[0]}..{seeds[-1]} fall outside split {args.split} range "
              f"{seed_range.start}..{seed_range.stop - 1}", file=sys.stderr)
        return EXIT_USAGE

    env_cfg = dict(cfg.get("env", {}))
    env_cfg.update(splits[args.split].get("env", {}))
    if args.max_steps is not None:
        env_cfg["max_steps"] = int(args.max_steps)
    if args.render_backend is not None:
        env_cfg["render_backend"] = args.render_backend  # the flag wins over the config (and the split override)
    if args.hardware_egl_vendor is not None:
        env_cfg["hardware_egl_vendor"] = args.hardware_egl_vendor
    if args.require_renderer_regex is not None:
        env_cfg["require_renderer_regex"] = args.require_renderer_regex
    env_cfg.setdefault("hardware_egl_vendor", "default")  # the effective value is recorded in the summary
    if not Path(env_cfg.get("rig_yaml", "configs/cameras_6.yaml")).is_absolute():
        env_cfg["rig_yaml"] = str(REPO / env_cfg.get("rig_yaml", "configs/cameras_6.yaml"))  # independent of the CWD
    env_cfg.setdefault("require_renderer_regex", None)
    try:
        backend = check_render_backend(env_cfg.get("render_backend", "software"))
        check_hardware_egl_vendor(env_cfg.get("hardware_egl_vendor", "default"))
        check_renderer_regex(env_cfg.get("require_renderer_regex"))
    except ValueError as exc:
        print(f"error: env config: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if backend == "software":
        # Forced Mesa llvmpipe, the setup of the slice-1 datasets. Set before the engine can start (the env applies the
        # same variables with setdefault). hardware sets NOTHING here: the EGL vendor is decided by hardware_egl_vendor.
        for k, v in HEADLESS_GL_ENV.items():
            os.environ.setdefault(k, v)

    noise_cfg = dict(cfg.get("noise", {}))
    if args.noise_sigma is not None:
        noise_cfg["sigma"] = float(args.noise_sigma)
    if args.noise_burst_prob is not None:
        noise_cfg["burst_prob"] = float(args.noise_burst_prob)
    noise = P6NoiseConfig(**{k: noise_cfg[k] for k in ("sigma", "burst_prob", "burst_len_steps", "burst_sigma")
                             if k in noise_cfg})
    try:
        maneuvers = ManeuverConfig.from_mapping(noise_cfg.get("maneuvers"))
    except (TypeError, ValueError) as exc:
        print(f"error: noise.maneuvers: {exc}", file=sys.stderr)
        return EXIT_USAGE

    bev = BevGridSpec.from_yaml(REPO / "configs" / "bev.yaml")
    occ_res = float(cfg.get("dataset", {}).get("occupancy_resolution_m", bev.resolution))
    if abs(bev.resolution - occ_res) > 1e-9:
        print("error: dataset.occupancy_resolution_m differs from configs/bev.yaml", file=sys.stderr)
        return EXIT_USAGE

    # ---- resume: which seeds are already complete on disk (no simulator needed for this)
    scene_ids = {s: f"p6_{args.split}_{s:05d}" for s in seeds}
    done_rows, todo = [], []
    for seed in seeds:
        scene_dir = out_dir / "scenes" / scene_ids[seed]
        rec = scene_is_complete(scene_dir, scene_ids[seed], args.split, seed) if args.resume else None
        if rec is not None:
            done_rows.append(_row_from_done(rec, scene_dir))
            print(f"[p6] resume: {scene_ids[seed]} complete ({rec.get('n_frames')} frames); skipped", flush=True)
        else:
            todo.append(seed)
    for seed in todo:
        scene_dir = out_dir / "scenes" / scene_ids[seed]
        if scene_dir.exists() and not (scene_dir / GENERATED_MARKER).exists():
            print(f"error: {scene_dir} exists and is not a generated scene (no {GENERATED_MARKER}); refusing to "
                  "overwrite it", file=sys.stderr)
            return EXIT_USAGE
    # one renderer per dataset directory: the scenes already on disk must agree
    existing = {}
    if (out_dir / "scenes").is_dir():
        for sd in sorted(p for p in (out_dir / "scenes").iterdir() if p.is_dir()):
            try:
                meta = json.loads((sd / "metadata.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            r = renderer_from_generator(str(meta.get("generator", "")))
            if r is not None:
                existing.setdefault(r, sd.name)
    if len(existing) > 1:
        print(f"error: renderer refused (exit {EXIT_RENDERER_REFUSED}): {out_dir} already holds scenes from several GL "
              f"renderers {sorted(existing)}; a dataset directory must hold one renderer", file=sys.stderr)
        return EXIT_RENDERER_REFUSED
    if done_rows:
        print(f"[p6] {len(done_rows)} seed(s) already complete, {len(todo)} to run", flush=True)

    rows = list(done_rows)
    render_info = None
    if done_rows:
        first = done_rows[0]
        render_info = dict(render_backend=first.get("render_backend", backend), gl_renderer=first.get("gl_renderer"),
                           renderer_mismatch=False, render_method=first.get("render_method"),
                           msaa_samples=first.get("msaa_samples", 0))
    if not todo:
        print("[p6] nothing to run: every requested seed is complete", flush=True)
        manifest = None if args.skip_manifest else write_manifest(out_dir, bev)
        return _finish_run(args, out_dir, rows, render_info, env_cfg, noise, seeds, t_run0, started_utc, load_start,
                           writer=None, env=None, manifest=manifest)

    from openrealityview.sim.metadrive_env import P6MetaDriveEnv

    t_init = time.perf_counter()
    try:
        env = P6MetaDriveEnv(env_cfg)
    except (TypeError, ValueError, RuntimeError) as exc:
        print(f"error: env config: {exc}", file=sys.stderr)
        return EXIT_USAGE
    print(f"[p6] split={args.split} seeds={seeds[0]}..{seeds[-1]} episodes={len(seeds)} to_run={len(todo)} "
          f"max_steps={env.cfg.max_steps} dt={env.dt:.3f}s traffic={env.cfg.traffic_density} "
          f"noise(sigma={noise.sigma}, burst_p={noise.burst_prob}, burst_len={noise.burst_len_steps}, "
          f"burst_sigma={noise.burst_sigma}) render_backend={backend} "
          f"hardware_egl_vendor={env.cfg.hardware_egl_vendor} require_renderer_regex={env.cfg.require_renderer_regex!r} "
          f"(GL renderer is read after the first reset)", flush=True)
    print(f"[p6] env constructed in {time.perf_counter() - t_init:.2f}s; GL env: "
          f"{getattr(env, 'gl_settings', {})}", flush=True)

    writer = P6EpisodeWriter(out_dir, bev, env.rig, jpeg_quality=int(cfg.get("dataset", {}).get("jpeg_quality", 90)))
    split_index = SPLIT_ORDER.index(args.split)
    renderer_checked = False
    try:
        for seed in todo:
            t_ep = time.perf_counter()
            scene_id = scene_ids[seed]
            t_reset0 = time.perf_counter()
            try:
                obs = env.reset(seed)  # the first reset starts the engine; only after it is the GL renderer known
            except RendererGuardError as exc:
                raise RendererRefused(f"{exc}. Refusing to write scene {scene_id}") from exc
            t_reset = time.perf_counter() - t_reset0
            problem = _renderer_problem(env)
            if problem is not None:
                raise RendererRefused(f"{problem}. Refusing to write scene {scene_id}")
            if not renderer_checked:
                # first reset of this run: the renderer of new scenes must be the renderer of the scenes on disk
                renderer_checked = True
                if existing and env.gl_renderer not in existing:
                    raise RendererRefused(f"GL renderer {env.gl_renderer!r} differs from the renderer of the scenes "
                                          f"already in {out_dir} ({sorted(existing)}). Refusing to write scene {scene_id}")
                render_info = dict(render_backend=env.render_backend, gl_renderer=env.gl_renderer,
                                   renderer_mismatch=False, render_method=env.render_method,
                                   msaa_samples=int(env.cfg.msaa_samples))
                print(f"[p6] renderer verified: {render_info}", flush=True)
                print(f"[p6] NVIDIA GL libraries mapped into this process: {env.nvidia_gl_libs or 'none'}", flush=True)
            # Metadata carries the renderer actually used, so it is written here, after the reset.
            scene_dir = writer.begin(scene_metadata(scene_id, args.split, seed, env.cfg.map, env.dt,
                                                    env.render_method))
            ep_seed = 10_007 * (seed + 1) + split_index
            sampler = (ExecutedActionSampler(noise, episode_seed=ep_seed, max_steps=env.cfg.max_steps)
                       if maneuvers is None else
                       ManeuverActionSampler(noise, maneuvers, episode_seed=ep_seed, max_steps=env.cfg.max_steps))
            t_expert = t_step = t_md = t_obs = t_write = 0.0
            step_totals = []
            n = 0
            burst_steps = 0
            last_info = {}
            first_step_ms = None
            done = False
            while not done:
                t0 = time.perf_counter()
                exp = env.expert_action()
                t_exp = time.perf_counter() - t0
                executed, sigma_used, in_burst = sampler(n, exp)
                burst_steps += int(in_burst)
                t1 = time.perf_counter()
                nxt, sup, done, info = env.step(executed)
                t_st = time.perf_counter() - t1
                t_expert += t_exp
                t_step += t_st
                t_md += float(info.get("t_md_step_s", 0.0))
                t_obs += float(info.get("t_observe_s", 0.0))
                step_totals.append(t_exp + t_st)
                if n == 0:
                    first_step_ms = _ms(t_exp + t_st)
                t2 = time.perf_counter()
                writer.frame(obs, sup, env.dt, sigma_used, in_burst)
                t_write += time.perf_counter() - t2
                obs = nxt
                last_info = info
                n += 1
            problem = _renderer_problem(env)  # fail closed: drop the scene this run has just begun
            if problem is not None:
                _discard_scene(out_dir, scene_dir)
                raise RendererRefused(f"{problem}. Dropped the partial scene {scene_id}")
            steady = step_totals[1:] or step_totals
            row = dict(
                scene_id=scene_id, seed=seed, steps=n, terminal=last_info.get("terminal_reason"),
                route_completion=round(float(last_info.get("route_completion", 0.0)), 4),
                burst_steps=burst_steps,
                reset_s=round(t_reset, 2),
                first_step_ms=first_step_ms,
                env_ms_per_step=_ms(t_expert + t_step) / max(n, 1),
                expert_ms_per_step=_ms(t_expert / max(n, 1)),
                md_step_ms_per_step=_ms(t_md / max(n, 1)),
                observe_ms_per_step=_ms(t_obs / max(n, 1)),
                other_step_ms_per_step=_ms((t_step - t_md - t_obs) / max(n, 1)),
                write_ms_per_step=_ms(t_write / max(n, 1)),
                steady_step_ms_median=_ms(statistics.median(steady)),
                episode_wall_s=round(time.perf_counter() - t_ep, 2),
                peak_rss_mb=_peak_rss_mb(),
                load1=round(os.getloadavg()[0], 2),
                resumed=False,
                scene_dir=str(scene_dir),
            )
            row["env_ms_per_step"] = round(row["env_ms_per_step"], 2)
            done_record = dict(
                split=args.split, seed=seed, n_frames=n, terminal_reason=row["terminal"],
                route_completion=row["route_completion"], burst_steps=burst_steps,
                render_backend=env.render_backend, gl_renderer=env.gl_renderer, render_method=env.render_method,
                msaa_samples=int(env.cfg.msaa_samples), renderer_mismatch=False,
                nvidia_gl_libs=env.nvidia_gl_libs, noise=dict(sigma=noise.sigma, burst_prob=noise.burst_prob,
                                                              burst_len_steps=noise.burst_len_steps,
                                                              burst_sigma=noise.burst_sigma),
                row=row,
            )
            if maneuvers is not None:
                done_record["noise"]["maneuvers"] = dataclasses.asdict(maneuvers)
                done_record["maneuver_schedule"] = [list(m) for m in sampler.schedule if m[0] < n]
            writer.finish_scene(done_record)
            rows.append(row)
            print("[p6] " + json.dumps(row, sort_keys=True), flush=True)
        if args.skip_manifest:
            writer.scene_dir = None
            manifest = None
        else:
            manifest = writer.finish()
    except RendererRefused as exc:
        print(f"error: renderer refused (exit {EXIT_RENDERER_REFUSED}): {exc}. The manifest was not rewritten.",
              file=sys.stderr)
        return EXIT_RENDERER_REFUSED
    finally:
        env.close()
    return _finish_run(args, out_dir, rows, render_info, env_cfg, noise, seeds, t_run0, started_utc, load_start,
                       writer=writer, env=None, manifest=manifest)


def _finish_run(args, out_dir, rows, render_info, env_cfg, noise, seeds, t_run0, started_utc, load_start, *, writer,
                env, manifest=None) -> int:
    """Write the summary (rows of this invocation: resumed and new) and report. ``writer``/``env`` are unused markers."""
    if render_info is None:
        print("error: no renderer information for the summary", file=sys.stderr)
        return EXIT_USAGE
    rows = sorted(rows, key=lambda r: r["seed"])
    total = time.perf_counter() - t_run0
    effective = {k: env_cfg.get(k) for k in ("map", "traffic_density", "decision_repeat", "physics_world_step_size",
                                             "max_steps", "settle_steps", "width", "height", "render_backend",
                                             "hardware_egl_vendor", "require_renderer_regex", "msaa_samples",
                                             "rig_yaml", "chassis_drop_m", "on_continuous_line_done")}
    summary = dict(
        schema=SUMMARY_SCHEMA, split=args.split, **(render_info or {}),
        effective_env=effective,
        noise=dict(sigma=noise.sigma, burst_prob=noise.burst_prob, burst_len_steps=noise.burst_len_steps,
                   burst_sigma=noise.burst_sigma),
        seeds_requested=[seeds[0], seeds[-1]], episodes_requested=len(seeds),
        scenes_run=sum(1 for r in rows if not r.get("resumed")), scenes_resumed=sum(1 for r in rows if r.get("resumed")),
        argv=sys.argv[1:], host=socket.gethostname(), started_utc=started_utc,
        wall_s=round(total, 2), peak_rss_mb=_peak_rss_mb(), loadavg1_start=round(load_start, 2),
        loadavg1_end=round(os.getloadavg()[0], 2), manifest_written=manifest is not None,
        scenes=rows,
    )
    if args.summary_path is None:
        summary_path = out_dir.with_name(f"{out_dir.name}_summary_{args.split}.json")
    else:
        summary_path = args.summary_path if args.summary_path.is_absolute() else REPO / args.summary_path
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[p6] {len(rows)} scene(s) in the summary ({summary['scenes_run']} run, {summary['scenes_resumed']} resumed) "
          f"in {total:.1f}s; manifest: {manifest if manifest is not None else 'not written'}; summary: {summary_path}",
          flush=True)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
