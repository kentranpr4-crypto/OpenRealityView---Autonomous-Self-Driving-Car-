"""OPTIONAL CARLA adapter. Never installs CARLA; imports the ``carla`` module lazily.

Status: UNVERIFIED against a live CARLA server in this environment (no ``carla`` module and no
server are installed here). Everything that does not need a server is implemented and tested
with a fake ``carla`` module: version checks, synchronous-mode save/restore, bounded sensor
queues with frame-id gating, image conversion and coordinate conversion.

Version pins
    ``configs/carla.yaml`` pins ``carla_version``. The values ``1.0`` and ``0.9.16`` come from the
    project spec and are NOT verified here. ``check_versions`` refuses unless the module, the client
    and the server all match the pin, and the server equals the client.

Coordinates
    CARLA uses Unreal Engine axes: X forward, Y RIGHT, Z up, left-handed, angles in degrees with
    yaw positive turning right and pitch positive nose-up (UE convention). The internal convention is
    X forward, Y LEFT, Z up, right-handed, radians internally, and yaw positive turning left.
    The boundary conversion is ``p_int = (x, -y, z)``, with the rotation basis conjugated by
    ``M = diag(1, -1, 1)``. The UE basis vectors used are forward/right/up as in Unreal's
    ``FRotationMatrix``. The sign of ROLL in CARLA is not stated in the CARLA docs
    (checked: https://carla.readthedocs.io/en/latest/python_api/), so the roll convention is an
    UNVERIFIED assumption until checked against a server.
"""

from __future__ import annotations

import math
import queue
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import yaml

from ..geometry.frames import make_T, ypr_from_rotation, rotation_from_ypr

__all__ = [
    "SUPPORTED_CARLA_VERSIONS",
    "CarlaError",
    "CarlaUnavailableError",
    "CarlaVersionError",
    "FrameSyncError",
    "CarlaTimeoutError",
    "load_carla_config",
    "import_carla",
    "version_matches",
    "check_versions",
    "ue_point_to_internal",
    "internal_point_to_ue",
    "ue_rotation_basis",
    "ue_angles_to_internal_rotation",
    "internal_rotation_to_ue_angles",
    "ue_transform_to_internal",
    "internal_transform_to_ue",
    "carla_image_to_rgb",
    "synchronous_mode",
    "BoundedSensorQueue",
    "collect_synchronized_tick",
]

SUPPORTED_CARLA_VERSIONS: Tuple[str, ...] = ("1.0", "0.9.16")

_M = np.diag([1.0, -1.0, 1.0])  # UE (left-handed) <-> internal (right-handed) axis flip, Y only


class CarlaError(RuntimeError):
    """Base class for adapter errors."""


class CarlaUnavailableError(CarlaError):
    """The ``carla`` Python module or a server is not available."""


class CarlaVersionError(CarlaError):
    """Module, client or server version does not match the pin (or the pin is unsupported)."""


class FrameSyncError(CarlaError):
    """Sensor frames do not share the tick's frame id."""


class CarlaTimeoutError(CarlaError):
    """A tick or sensor queue did not deliver data within its timeout."""


# ---------------------------------------------------------------------------
# Configuration and import
# ---------------------------------------------------------------------------


def load_carla_config(path: Union[str, Path]) -> dict:
    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    pin = str(data.get("carla_version", ""))
    if pin not in SUPPORTED_CARLA_VERSIONS:
        raise CarlaVersionError(f"carla_version {pin!r} is not in supported set {SUPPORTED_CARLA_VERSIONS}")
    return data


def import_carla():
    """Import the ``carla`` module lazily. Raises :class:`CarlaUnavailableError` with a helpful message."""
    try:
        import carla  # type: ignore  # noqa: F401
    except ImportError as exc:
        raise CarlaUnavailableError(
            "the 'carla' Python module is not installed. This project does not install CARLA. "
            "Install the client matching a pinned, verified server version yourself (see configs/carla.yaml), "
            "or use the synthetic path: scripts/generate_fixture.py"
        ) from exc
    return carla


def version_matches(actual: Optional[str], pinned: str) -> bool:
    """``actual`` equals ``pinned`` or is a patch-level extension of it (``1.0`` matches ``1.0.2``)."""
    if actual is None:
        return False
    a = str(actual).strip()
    return a == pinned or a.startswith(pinned + ".")


def check_versions(carla_module, client, pinned: str) -> Dict[str, str]:
    """Refuse unless module == pin, client == pin, and server == client (all strictly checked)."""
    if pinned not in SUPPORTED_CARLA_VERSIONS:
        raise CarlaVersionError(f"pin {pinned!r} unsupported; supported: {SUPPORTED_CARLA_VERSIONS}")
    module_v = getattr(carla_module, "__version__", None)
    if not version_matches(module_v, pinned):
        raise CarlaVersionError(f"carla module version {module_v!r} does not match pin {pinned!r}")
    client_v = client.get_client_version()
    if not version_matches(client_v, pinned):
        raise CarlaVersionError(f"client library version {client_v!r} does not match pin {pinned!r}")
    server_v = client.get_server_version()
    if server_v != client_v:
        raise CarlaVersionError(
            f"server version {server_v!r} != client version {client_v!r}; refusing to run "
            "(a mismatched client/server pair is not supported)"
        )
    return {"module": str(module_v), "client": str(client_v), "server": str(server_v)}


# ---------------------------------------------------------------------------
# Coordinate conversion (UE left-handed -> internal right-handed)
# ---------------------------------------------------------------------------


def ue_point_to_internal(p) -> np.ndarray:
    """UE location (x fwd, y right, z up; metres) -> internal (x fwd, y left, z up)."""
    x, y, z = (float(v) for v in p)
    return np.array([x, -y, z])


def internal_point_to_ue(p) -> np.ndarray:
    """Inverse of :func:`ue_point_to_internal` (the flip is its own inverse)."""
    return ue_point_to_internal(p)


def ue_rotation_basis(pitch_deg: float, yaw_deg: float, roll_deg: float) -> np.ndarray:
    """UE rotation as columns ``[forward, right, up]`` in UE coordinates (Unreal FRotationMatrix form)."""
    p, y, r = math.radians(pitch_deg), math.radians(yaw_deg), math.radians(roll_deg)
    cp, sp, cy, sy, cr, sr = math.cos(p), math.sin(p), math.cos(y), math.sin(y), math.cos(r), math.sin(r)
    forward = np.array([cp * cy, cp * sy, sp])
    right = np.array([sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, -sr * cp])
    up = np.cross(forward, right)  # orthonormal completion (checked: equals (0,0,1) at zero angles)
    return np.column_stack([forward, right, up])


def ue_angles_to_internal_rotation(pitch_deg: float, yaw_deg: float, roll_deg: float) -> np.ndarray:
    """Internal 3x3 rotation (body -> world) for a CARLA rotation given in degrees.

    Internal basis columns are ``[forward, left, up] = [M f, -M r, M u]`` where ``M = diag(1,-1,1)``.
    The result is proper (det +1) because ``M`` flips a single axis and the UE basis is left-handed.
    """
    B = ue_rotation_basis(pitch_deg, yaw_deg, roll_deg)
    f, r, u = B[:, 0], B[:, 1], B[:, 2]
    return np.column_stack([_M @ f, -(_M @ r), _M @ u])


def internal_rotation_to_ue_angles(R: np.ndarray) -> Tuple[float, float, float]:
    """Inverse of :func:`ue_angles_to_internal_rotation`. Returns ``(pitch, yaw, roll)`` in degrees (UE)."""
    R = np.asarray(R, dtype=float)
    f = _M @ R[:, 0]
    r = -(_M @ R[:, 1])
    u = _M @ R[:, 2]
    pitch = math.degrees(math.atan2(f[2], math.hypot(f[0], f[1])))
    yaw = math.degrees(math.atan2(f[1], f[0]))
    cp = math.cos(math.radians(pitch))
    roll = math.degrees(math.atan2(-r[2], u[2])) if abs(cp) > 1e-9 else 0.0
    return pitch, yaw, roll


def ue_transform_to_internal(location_ue, pitch_deg: float, yaw_deg: float, roll_deg: float) -> np.ndarray:
    """CARLA ``Transform`` (UE location + pitch/yaw/roll degrees) -> internal 4x4 pose."""
    return make_T(ue_angles_to_internal_rotation(pitch_deg, yaw_deg, roll_deg), ue_point_to_internal(location_ue))


def internal_transform_to_ue(T: np.ndarray) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    T = np.asarray(T, dtype=float)
    loc = internal_point_to_ue(T[:3, 3])
    return loc, internal_rotation_to_ue_angles(T[:3, :3])


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------


def carla_image_to_rgb(raw, width: int, height: int) -> np.ndarray:
    """CARLA ``carla.Image`` raw data (BGRA, row-major) -> (H, W, 3) uint8 RGB."""
    arr = np.frombuffer(bytes(raw) if not isinstance(raw, np.ndarray) else raw.tobytes(), dtype=np.uint8)
    if arr.size != width * height * 4:
        raise ValueError(f"raw image has {arr.size} bytes, expected {width * height * 4}")
    bgra = arr.reshape(height, width, 4)
    return np.ascontiguousarray(bgra[..., [2, 1, 0]])


# ---------------------------------------------------------------------------
# Synchronous mode (always restored) and frame-gated sensor queues
# ---------------------------------------------------------------------------


@contextmanager
def synchronous_mode(world, fixed_delta_seconds: float, traffic_manager=None, tm_restore_sync: bool = False) -> Iterator:
    """Put ``world`` into synchronous mode with a fixed step; restore the ORIGINAL settings in ``finally``.

    The original settings object is captured before any change, so an exception anywhere in the
    body (or while applying the new settings) still restores the world. ``traffic_manager`` (if given) is
    set to synchronous and restored to ``tm_restore_sync`` (CARLA's default TM mode is asynchronous).
    """
    if not (fixed_delta_seconds and fixed_delta_seconds > 0):
        raise ValueError("fixed_delta_seconds must be positive")
    original = world.get_settings()
    try:
        new = world.get_settings()
        new.synchronous_mode = True
        new.fixed_delta_seconds = float(fixed_delta_seconds)
        world.apply_settings(new)
        if traffic_manager is not None:
            traffic_manager.set_synchronous_mode(True)
        yield world
    finally:
        try:
            if traffic_manager is not None:
                traffic_manager.set_synchronous_mode(bool(tm_restore_sync))
        finally:
            world.apply_settings(original)


class BoundedSensorQueue:
    """Thread-safe bounded queue fed by a CARLA sensor callback.

    The callback waits at most ``put_timeout_s`` for space. If it cannot enqueue, the overflow is
    recorded and surfaces as a :class:`FrameSyncError` on the next collection (never a silent drop).
    """

    def __init__(self, name: str, maxsize: int = 8, put_timeout_s: float = 1.0):
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1")
        self.name = name
        self._q: "queue.Queue" = queue.Queue(maxsize=maxsize)
        self.put_timeout_s = float(put_timeout_s)
        self.overflows = 0

    def callback(self, data) -> None:  # runs on CARLA's sensor thread
        try:
            self._q.put(data, timeout=self.put_timeout_s)
        except queue.Full:
            self.overflows += 1

    def get_frame(self, frame: int, timeout_s: float):
        """Return the item whose ``.frame == frame``; discard older items; error on newer or timeout."""
        while True:
            if self.overflows:
                raise FrameSyncError(f"sensor {self.name!r} queue overflowed {self.overflows} time(s)")
            try:
                item = self._q.get(timeout=timeout_s)
            except queue.Empty as exc:
                raise CarlaTimeoutError(f"sensor {self.name!r}: no data for frame {frame} within {timeout_s} s") from exc
            fid = int(item.frame)
            if fid < frame:
                continue  # stale frame from an earlier tick
            if fid > frame:
                raise FrameSyncError(f"sensor {self.name!r} delivered frame {fid} while waiting for {frame}")
            return item


def collect_synchronized_tick(
    world,
    queues: Mapping[str, BoundedSensorQueue],
    timeout_s: float = 5.0,
) -> Tuple[int, Dict[str, object]]:
    """Advance one synchronous tick and gather one item per sensor, all with the tick's frame id.

    Raises :class:`FrameSyncError` if any sensor reports a different frame id.
    """
    frame = int(world.tick())
    items: Dict[str, object] = {}
    for name, q in queues.items():
        items[name] = q.get_frame(frame, timeout_s)
    bad = {name: int(it.frame) for name, it in items.items() if int(it.frame) != frame}
    if bad:
        raise FrameSyncError(f"tick {frame} rejected: sensor frame ids differ: {bad}")
    return frame, items
