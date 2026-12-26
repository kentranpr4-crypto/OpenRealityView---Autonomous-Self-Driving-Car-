#!/usr/bin/env python3
"""Film a recorded drive again with a cinema camera: exact replay in MetaDrive, rendered at every physics step (50 pictures per second).

    .venv/bin/python scripts/film_capture.py --seed 6122 --out runs/film/6122_own [--start 100] [--brake-at 141 --action hard_brake] [--shot chase]

The recorded actions of the world-model planner (runs/p6/v4/collect/gate1) are executed; with --brake-at the car really does something else from that step on.
The replay must agree with the record (nav difference 0) or nothing is kept. Only the camera is new: it does not touch the physics. CPU and Intel iGPU.
Output: %05d.jpg, frames.json (time, speed, ego pose, camera pose, incident). Presentation only, never training data.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
import p6_v3_branches as branches  # noqa: E402

from openrealityview.sim.metadrive_env import P6MetaDriveEnv  # noqa: E402

DRIVES = REPO / "runs/p6/v4/collect/gate1"
# back, side (+ left), up, look-ahead, look-up (m), horizontal field of view
SHOTS = {"chase": (9.5, 0.0, 3.4, 9.0, 0.6, 62), "low": (7.2, -2.6, 1.3, 10.0, 0.9, 58), "high": (15.0, 0.0, 10.5, 5.0, 0.0, 58),
         "front": (-9.0, 3.2, 1.5, -1.0, 0.7, 48), "top": (4.0, 0.0, 34.0, 8.0, 0.0, 55)}


class FilmEnv(P6MetaDriveEnv):
    """The same world without the six cameras of the policy and with one large one."""

    def __init__(self, cfg, size):
        super().__init__(cfg)
        from openrealityview.sim.metadrive_rig import P6RGBCamera

        self._film_names = ("film",)
        self._sensor_names, self._sensors = {"film": "film"}, {"film": (P6RGBCamera, *size)}
        self.camera_names = ()

    def _build_md_env(self):
        self.camera_names = self._film_names
        try:
            return super()._build_md_env()
        finally:
            self.camera_names = ()

    def _attach_rig(self, ego):
        pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start", type=int, default=0, help="first control step to film")
    ap.add_argument("--stop", type=int, default=10 ** 6, help="control step to stop at")
    ap.add_argument("--brake-at", type=int)
    ap.add_argument("--action", default="hard_brake")
    ap.add_argument("--tail", type=int, default=12, help="control steps after --brake-at (10 held, then the expert)")
    ap.add_argument("--shot", choices=SHOTS, default="chase")
    ap.add_argument("--orbit", type=float, default=0.0, help="degrees per second around the car")
    ap.add_argument("--rig", action="store_true", help="the six cameras of the car (use --size 640x360) instead of the film camera")
    ap.add_argument("--lag", type=float, default=0.05)
    ap.add_argument("--every", type=int, default=1, help="keep every n-th physics step")
    ap.add_argument("--size", default="1920x1080")
    args = ap.parse_args()
    size = tuple(int(x) for x in args.size.split("x"))
    e = json.loads((DRIVES / f"drive/episodes/gate1_{args.seed}_wm.json").read_text())
    r = np.load(DRIVES / f"record_{args.seed}.npz")
    actions = r["action"].astype(float)
    cfg = dict(e["env_config"], width=size[0], height=size[1], msaa_samples=4)
    env = P6MetaDriveEnv(cfg) if args.rig else FilmEnv(cfg, size)
    args.out.mkdir(parents=True, exist_ok=True)
    rows, state, t0, err = [], {"n": 0, "on": False, "t": 0}, time.time(), 0.0
    back, side, up, ahead, lift, fov = SHOTS[args.shot]
    try:
        obs = env.reset(args.seed)
        eng, ego = env._md.engine, env._md.agent
        if not args.rig:
            cam = eng.get_sensor("film")
            cam.cam.reparentTo(eng.render)
            cam.lens.setFov(fov, math.degrees(2 * math.atan(math.tan(math.radians(fov) / 2) * size[1] / size[0])))
        smooth, step_physics = {}, eng.step_physics_world

        def follow():
            """Position and smoothed heading of the car; the direction of the camera lags half a second behind."""
            p, h = ego.origin.getPos(eng.render), math.radians(ego.origin.getH(eng.render))  # MetaDrive: H = heading - 90 deg
            fwd = np.array([-math.sin(h), math.cos(h), 0.0])
            a = args.lag if smooth else 1.0
            smooth["d"] = (1 - a) * smooth.get("d", fwd) + a * fwd
            return np.array([p.x, p.y, p.z]), fwd, smooth["d"] / np.linalg.norm(smooth["d"])

        def shoot_rig(pos, fwd, d):
            eng.graphicsEngine.renderFrame()
            v = ego.body.get_linear_velocity()
            for name in env.camera_names:
                cv2.imwrite(str(args.out / f"{len(rows):05d}_{name}.jpg"), eng.get_sensor(env._sensor_names[name]).perceive(to_float=False), [cv2.IMWRITE_JPEG_QUALITY, 92])
            rows.append({"i": len(rows), "step": state["t"], "speed": round(math.hypot(v.x, v.y), 3)})

        def shoot(pos, fwd, d):
            w = math.radians(args.orbit) * state["n"] * 0.02
            d = np.array([d[0] * math.cos(w) - d[1] * math.sin(w), d[0] * math.sin(w) + d[1] * math.cos(w), 0.0])
            left = np.array([-d[1], d[0], 0.0])
            c, look = pos - back * d + side * left + [0, 0, up], pos + ahead * d + [0, 0, lift]
            cam.cam.setPos(*c)
            cam.cam.lookAt(*look)
            eng.graphicsEngine.renderFrame()  # the read-back returns the last rendered picture
            img = cam.perceive(to_float=False)  # BGR
            v = ego.body.get_linear_velocity()
            q = cam.cam.getMat(eng.render)
            rows.append({"i": len(rows), "step": state["t"], "speed": round(math.hypot(v.x, v.y), 3), "ego": [round(float(x), 4) for x in (*pos, *fwd[:2])],
                         "cam": [[round(q.getCell(i, j), 6) for j in range(4)] for i in range(4)], "fov": fov})
            cv2.imwrite(str(args.out / f"{len(rows) - 1:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 94])

        def physics(*a, **k):
            out = step_physics(*a, **k)
            where = follow()
            if state["on"]:
                if state["n"] % args.every == 0:
                    (shoot_rig if args.rig else shoot)(*where)
                state["n"] += 1
            return out

        eng.step_physics_world = physics
        held, end = None, len(actions) if args.brake_at is None else args.brake_at + args.tail
        result = "none"
        for t in range(min(end, args.stop)):
            if args.brake_at is None or t < args.brake_at:
                err = max(err, branches.nav_error(obs, r["nav"][t]))
                a = actions[t]
            else:
                if held is None:
                    held = branches.held_action(args.action, actions[args.brake_at, 0])
                a = np.array(held) if t < args.brake_at + 10 else env.expert_action()
            state.update(on=t >= args.start, t=t)
            obs, sup, done, info = env.step(a)
            if done:
                result = info["terminal_reason"]
                if result == "max_steps":
                    result = "none"
                break
        renderer = env.gl_renderer
    finally:
        env.close()
    ok = err <= branches.NAV_TOLERANCE and (args.brake_at is not None or args.stop < len(actions) or (result == e["env_terminal_reason"] and t + 1 == e["steps"]))
    meta = {"seed": args.seed, "exact": ok, "nav_error": err, "result": result, "last_step": t, "start": args.start, "brake_at": args.brake_at, "action": args.action if args.brake_at is not None else "recorded",
            "shot": args.shot, "size": size, "dt": 0.02 * args.every, "gl_renderer": renderer, "frames": rows}
    (args.out / "frames.json").write_text(json.dumps(meta))
    print(json.dumps({k: v for k, v in meta.items() if k != "frames"}), len(rows), "pictures in", round(time.time() - t0), "s")
    if not ok:
        print("NOT EXACT: do not use this take")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
