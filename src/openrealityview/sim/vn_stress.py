"""Vietnam-style stress traffic for EVALUATION ONLY (MetaDrive approximation, not a model of real Vietnamese traffic).

Two parts, both off by default (``P6EnvConfig.traffic_profile = "default"``, ``motorbike_proxies = 0``):

* ``vn_aggressive`` traffic profile: MetaDrive's IDM traffic cars with short gaps (3 m jam distance, 0.6 s time gap),
  frequent lane changes with a small safety distance (cut-ins in front of other cars, the ego included) and higher,
  per-vehicle varied target speeds. Applied by setting these parameters on MetaDrive's IDMPolicy class
  (``apply_traffic_profile``) and restored for the default profile.
* motorbike proxies: kinematic two-wheeler stand-ins (MetaDrive's ``Cyclist`` object: a 0.4 x 1.75 m physics box,
  rendered with the bicycle mesh) that ride along the ego's road at 8-13 m/s, weave laterally, switch lanes and
  sometimes cut across the ego's lane a few metres ahead. They are scripted, not driven by a vehicle model: the label
  for any result is "motorbike proxy (approximation)".

The ego's contact with a proxy shows up as MetaDrive's ``crash_human``; ``P6MetaDriveEnv`` counts it as a collision.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

TRAFFIC_PROFILES = ("default", "vn_aggressive")

#: IDMPolicy parameters of the vn_aggressive profile (MetaDrive defaults in brackets): short gaps, frequent close lane
#: changes, faster traffic. Set on MetaDrive's own IDMPolicy class while the profile is active and restored afterwards
#: (IDMPolicy.__init__ calls super(IDMPolicy, ...) by global name, so the class itself cannot be swapped).
VN_AGGRESSIVE_IDM = {
    "DISTANCE_WANTED": 3.0,          # [10.0] m jam distance
    "TIME_WANTED": 0.6,              # [1.5] s time gap
    "LANE_CHANGE_FREQ": 12,          # [50] steps between lane-change decisions
    "SAFE_LANE_CHANGE_DISTANCE": 4,  # [15] m
    "MAX_LONG_DIST": 20,             # [30] m
    "NORMAL_SPEED": 38,              # [30] km/h
    "LANE_CHANGE_SPEED_INCREASE": 4,  # [10] km/h needed to overtake
    "ACC_FACTOR": 1.6,               # [1.0]
}
TARGET_SPEED_SPREAD = (0.9, 1.5)     # per-vehicle factor on NORMAL_SPEED

_SAVED: dict = {}                    # original IDMPolicy attributes (incl. __init__) while the profile is applied


def apply_traffic_profile(profile: str) -> None:
    """Make MetaDrive's traffic cars use the IDM parameters of ``profile`` (process-wide; idempotent)."""
    if profile not in TRAFFIC_PROFILES:
        raise ValueError(f"traffic_profile must be one of {TRAFFIC_PROFILES}, got {profile!r}")
    from metadrive.policy.idm_policy import IDMPolicy

    if profile == "default":
        for k, v in _SAVED.items():
            setattr(IDMPolicy, k, v)
        _SAVED.clear()
        return
    if _SAVED:
        return  # already applied
    _SAVED["__init__"] = IDMPolicy.__init__
    for k in VN_AGGRESSIVE_IDM:
        _SAVED[k] = getattr(IDMPolicy, k)
    for k, v in VN_AGGRESSIVE_IDM.items():
        setattr(IDMPolicy, k, v)
    orig_init = _SAVED["__init__"]

    def _init(self, control_object, random_seed):
        orig_init(self, control_object, random_seed)
        self.target_speed = self.NORMAL_SPEED * float(self.np_random.uniform(*TARGET_SPEED_SPREAD))

    IDMPolicy.__init__ = _init


def traffic_profile_active() -> bool:
    return bool(_SAVED)


@dataclass
class _Bike:
    obj: object
    s: float           # longitudinal position along the reference lane (m)
    lat: float         # lateral position in the reference lane's frame (m)
    target_lat: float
    speed: float       # m/s
    amp: float         # weave amplitude (m)
    omega: float       # weave angular frequency (rad/s)
    phase: float


class MotorbikeSwarm:
    """Scripted two-wheeler proxies around the ego on its current road (lane 0 of ``current_ref_lanes`` is the frame).

    ``reset`` spawns ``n`` proxies; ``before_step`` advances them by one control step (``dt``). Proxies that fall too far
    behind or ahead, run off the end of the reference lane, or lose their road when the ego enters a new one are
    respawned around the ego. Deterministic for a given ``seed``.
    """

    SPEED_RANGE = (8.0, 13.0)       # m/s, faster than slow car traffic, slower than a free-flowing car
    SPAWN_AHEAD = (-25.0, 60.0)     # m relative to the ego along the lane
    KEEP_RANGE = (-40.0, 90.0)
    LANE_SWITCH_P = 0.04            # per proxy per control step
    CUT_IN_P = 0.04                 # per control step, for a proxy 3-14 m ahead in another lane
    CUT_IN_SPEED = 1.05             # a proxy that cuts in rides on at >= this x the ego speed (no brake-check)
    LATERAL_RATE = 1.6              # m/s towards the target lateral position
    # Lateral centre-to-centre clearance kept from the ego when alongside or closing from behind. Car half-width plus
    # proxy half-width is about 1.2 m; 1.8 m still side-swiped (the ego drifts and yaws within a 0.2 s control step,
    # measured 2026-12-19), so 2.6 m: the proxies pass close but the ego cannot be hit from the side or the rear.
    MIN_SIDE_GAP = 2.6
    ALONGSIDE = (-10.0, 6.0)        # m (proxy s - ego s): the band where that clearance applies

    def __init__(self, engine, ego, n: int, seed: int, dt: float) -> None:
        self.engine = engine
        self.ego = ego
        self.n = int(n)
        self.dt = float(dt)
        self.rng = np.random.default_rng(int(seed))
        self.bikes: List[_Bike] = []
        self._road_key: Optional[tuple] = None
        self._lane_offsets: List[float] = []
        self.t = 0.0
        self.cut_ins = 0

    # ------------------------------------------------------------------ geometry
    def _ref(self):
        lanes = list(self.ego.navigation.current_ref_lanes)
        return lanes[0], lanes

    def _refresh_road(self) -> bool:
        lane0, lanes = self._ref()
        key = tuple(getattr(l, "index", id(l)) for l in lanes)
        if key == self._road_key:
            return False
        self._road_key = key
        s_mid = 0.5 * float(lane0.length)
        self._lane_offsets = [float(lane0.local_coordinates(l.position(s_mid, 0.0))[1]) for l in lanes]
        return True

    def _ego_coords(self):
        lane0, _ = self._ref()
        s, lat = lane0.local_coordinates(self.ego.position)
        return float(s), float(lat)

    # ------------------------------------------------------------------ lifecycle
    def reset(self) -> None:
        self.clear()
        self._refresh_road()
        for _ in range(self.n):
            self.bikes.append(self._spawn())
        self._place_all()

    def clear(self) -> None:
        ids = [b.obj.id for b in self.bikes]
        self.bikes = []
        if ids:
            self.engine.clear_objects(ids, force_destroy=True)

    def _new_state(self) -> dict:
        ego_s, ego_lat = self._ego_coords()
        lane0, _ = self._ref()
        hi = max(2.0, float(lane0.length) - 1.0)
        s = lat = None
        for _ in range(50):
            cs = ego_s + float(self.rng.uniform(*self.SPAWN_AHEAD))
            cl = float(self.rng.choice(self._lane_offsets)) + float(self.rng.uniform(-1.0, 1.0))
            near = -12.0 < cs - ego_s < 8.0  # never next to or just behind the ego
            if 1.0 <= cs <= hi and not (near and abs(cl - ego_lat) < 3.0):
                s, lat = cs, cl
                break
        if s is None:  # short road: start well ahead in another lane
            s = min(hi, ego_s + 20.0)
            others = [o for o in self._lane_offsets if abs(o - ego_lat) >= 3.0] or self._lane_offsets
            lat = float(self.rng.choice(others))
        return dict(s=s, lat=lat, target_lat=lat, speed=float(self.rng.uniform(*self.SPEED_RANGE)),
                    amp=float(self.rng.uniform(0.3, 1.0)), omega=2 * math.pi / float(self.rng.uniform(2.0, 5.0)),
                    phase=float(self.rng.uniform(0, 2 * math.pi)))

    def _spawn(self) -> _Bike:
        from metadrive.component.traffic_participants.cyclist import Cyclist

        st = self._new_state()
        lane0, _ = self._ref()
        obj = self.engine.spawn_object(Cyclist, position=lane0.position(st["s"], st["lat"]),
                                       heading_theta=lane0.heading_theta_at(st["s"]),
                                       random_seed=int(self.rng.integers(0, 2**31 - 1)))
        return _Bike(obj=obj, **st)

    def _respawn(self, b: _Bike) -> None:
        for k, v in self._new_state().items():
            setattr(b, k, v)

    # ------------------------------------------------------------------ per step
    def before_step(self) -> None:
        if not self.bikes:
            return
        if self._refresh_road():
            for b in self.bikes:
                self._respawn(b)
        lane0, _ = self._ref()
        ego_s, ego_lat = self._ego_coords()
        self.t += self.dt
        for b in self.bikes:
            b.s += b.speed * self.dt
            rel = b.s - ego_s
            if rel < self.KEEP_RANGE[0] or rel > self.KEEP_RANGE[1] or b.s > float(lane0.length) - 1.0:
                self._respawn(b)
                continue
            if 3.0 < rel < 14.0 and abs(b.target_lat - ego_lat) > 1.5 and self.rng.random() < self.CUT_IN_P:
                b.target_lat = ego_lat + float(self.rng.uniform(-0.6, 0.6))  # cut across the ego's lane ahead
                b.speed = max(b.speed, self.CUT_IN_SPEED * float(self.ego.speed_km_h) / 3.6)
                self.cut_ins += 1
            elif self.rng.random() < self.LANE_SWITCH_P:
                b.target_lat = float(self.rng.choice(self._lane_offsets)) + float(self.rng.uniform(-1.0, 1.0))
            step = self.LATERAL_RATE * self.dt
            b.lat += float(np.clip(b.target_lat - b.lat, -step, step))
        self._place_all()

    def _place_all(self) -> None:
        lane0, _ = self._ref()
        ego_s, ego_lat = self._ego_coords()
        for b in self.bikes:
            lat = b.lat + b.amp * math.sin(b.omega * self.t + b.phase)
            rel = b.s - ego_s
            if self.ALONGSIDE[0] < rel < self.ALONGSIDE[1] and abs(lat - ego_lat) < self.MIN_SIDE_GAP:
                # pass close but do not side-swipe or rear-end the ego: hold the clearance on the proxy's side
                side = 1.0 if lat >= ego_lat else -1.0
                lat = ego_lat + side * self.MIN_SIDE_GAP
                b.lat = lat
                b.target_lat = lat
            s = float(np.clip(b.s, 0.0, float(lane0.length)))
            heading = float(lane0.heading_theta_at(s))
            b.obj.set_position(lane0.position(s, lat))
            b.obj.set_heading_theta(heading)
            b.obj.set_velocity([math.cos(heading), math.sin(heading)], b.speed)

    def stats(self) -> dict:
        return {"n_proxies": len(self.bikes), "cut_ins": int(self.cut_ins)}
