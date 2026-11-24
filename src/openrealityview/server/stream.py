"""WebSocket streaming endpoint ``/api/v1/stream``.

Protocol (JSON text messages, client -> server; see schemas.ControlMessage)
    {"type":"play"} | {"type":"pause"} | {"type":"speed","value":0.25..4}
    {"type":"seek","index":i}
    {"type":"view","view":{yaw_deg,pitch_deg,height_m,follow_distance_m,fov_h_deg},"mode":"CAMERA_GEOMETRY|NEURAL_UNTRAINED"}
    {"type":"mode","mode":"CAMERA_GEOMETRY|NEURAL_UNTRAINED"}
    {"type":"subscribe","binary":["view","points"]}
    {"type":"ping"}
    Every message may carry "ref" (string); the server echoes it in the ack.

Server -> client
    JSON: hello (once), ack, error, frame (metadata + URLs, one per playback step),
          view (metadata for the binary view that follows it), stats.
    BINARY: 16-byte header b"ORVB" | u8 kind | u8 version | u16 reserved | u32 seq | u32 frame index,
            then payload: kind 1 = view JPEG (follows its JSON "view" event with the same seq);
            kind 2 = points.bin blob (ORVP).

Backpressure
    Outbound traffic is held in three bounded lanes: control (acks/errors), frame events and
    binary payloads. Frame and binary lanes are LATEST-WINS: when full, the OLDEST queued item is
    dropped and counted (``dropped_frame_events`` / ``dropped_binary`` appear in every frame event
    and in ``/api/v1/status``). Memory is therefore bounded by the lane sizes.

Errors
    Malformed JSON or schema violations produce an ``error`` event and do not close the socket.
    Internal errors in the playback loop produce an ``error`` event and playback continues.
    Client disconnects end the connection cleanly.
"""

from __future__ import annotations

import asyncio
import collections
import json
import logging
import struct
import time
from typing import Any, Awaitable, Callable, Deque, Dict, Optional, Tuple

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from .schemas import (
    BINARY_KIND_POINTS,
    BINARY_KIND_VIEW_JPEG,
    CONTROL_ADAPTER,
    AckEvent,
    ErrorEvent,
    HelloEvent,
    ViewEvent,
    ViewParams,
)
from .session import (
    PipelineContractError,
    PipelineUnavailable,
    Session,
    ViewUnavailable,
    mode_label,
)

__all__ = ["BINARY_MAGIC", "Outbox", "StreamConnection", "encode_binary_header", "register_stream_route"]

log = logging.getLogger("openrealityview.stream")
BINARY_MAGIC = b"ORVB"
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}


def encode_binary_header(kind: int, seq: int, index: int) -> bytes:
    return struct.pack("<4sBBHII", BINARY_MAGIC, int(kind), 1, 0, int(seq) & 0xFFFFFFFF, int(index) & 0xFFFFFFFF)


class Outbox:
    """Three bounded lanes with latest-wins dropping for frame and binary lanes."""

    def __init__(self, ctrl_max: int, frame_max: int, binary_max: int):
        self._ctrl: Deque[str] = collections.deque()
        self._frame: Deque[str] = collections.deque()
        self._binary: Deque[Tuple[str, Any]] = collections.deque()
        self._max = {"ctrl": int(ctrl_max), "frame": int(frame_max), "binary": int(binary_max)}
        self.dropped = {"frame": 0, "binary": 0, "ctrl": 0}
        self._wake = asyncio.Event()

    def _lane(self, name: str) -> Deque[Any]:
        return {"ctrl": self._ctrl, "frame": self._frame, "binary": self._binary}[name]

    def _put(self, name: str, item: Any) -> bool:
        lane = self._lane(name)
        dropped = False
        if len(lane) >= self._max[name]:
            lane.popleft()
            self.dropped[name] += 1
            dropped = True
        lane.append(item)
        self._wake.set()
        return dropped

    def put_ctrl(self, text: str) -> bool:
        return self._put("ctrl", text)

    def put_frame(self, text: str) -> bool:
        return self._put("frame", text)

    def put_binary(self, item: Tuple[str, Any]) -> bool:
        """item: ('bin', bytes) | ('pair', json_text, bytes) | ('text', str)"""
        return self._put("binary", item)

    def sizes(self) -> Dict[str, int]:
        return {"ctrl": len(self._ctrl), "frame": len(self._frame), "binary": len(self._binary)}

    async def next(self) -> Tuple[str, Any]:
        """Next item in priority order: ctrl, frame, binary. Blocks until one exists."""
        while True:
            if self._ctrl:
                return "ctrl", self._ctrl.popleft()
            if self._frame:
                return "frame", self._frame.popleft()
            if self._binary:
                return "binary", self._binary.popleft()
            self._wake.clear()
            await self._wake.wait()


Send = Callable[[str], Awaitable[None]]
SendBytes = Callable[[bytes], Awaitable[None]]
Recv = Callable[[], Awaitable[Optional[str]]]


class StreamConnection:
    """One client's playback state, control handling and outbound lanes.

    ``send_text`` / ``send_bytes`` / ``recv`` are injected so the logic is testable without a socket.
    ``recv`` returns the next text message or None when the client has gone away.
    """

    def __init__(self, session: Session, send_text: Send, send_bytes: SendBytes, recv: Recv, *,
                 playing: bool = True):
        self.session = session
        self.cfg = session.cfg
        self._send_text = send_text
        self._send_bytes = send_bytes
        self._recv = recv
        self.outbox = Outbox(self.cfg.stream_control_queue, self.cfg.stream_frame_queue,
                             self.cfg.stream_binary_queue)
        self.index = 0
        self.playing = bool(playing)
        self.speed = 1.0
        self.mode = self.cfg.default_view_mode
        self.view = ViewParams(**self.cfg.default_view)
        self.subscribed_view = False  # opt-in: client sends {"type":"subscribe","binary":["view"]}
        self.subscribed_points = False
        self._frame_dirty = True
        self._view_dirty = True
        self._seq = 0
        self._last_error_key: Optional[str] = None
        self.dropped_frame_events = 0
        self.dropped_binary = 0
        self.frame_events_sent = 0
        self.binary_sent = 0

    # ------------------------------------------------------------------ helpers

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _ctrl_error(self, code: str, message: str) -> None:
        self.outbox.put_ctrl(ErrorEvent(code=code, message=message).model_dump_json())

    def _ack(self, ref: Optional[str]) -> None:
        state = {"playing": self.playing, "index": self.index, "speed": self.speed, "mode": self.mode,
                 "view": self.view.model_dump(), "subscribed_view": self.subscribed_view,
                 "subscribed_points": self.subscribed_points}
        self.outbox.put_ctrl(AckEvent(ref=ref, state=state).model_dump_json())

    def hello(self) -> HelloEvent:
        s = self.session
        return HelloEvent(
            server_version=_server_version(), source=s.source.name, data_label=s.source.data_label,
            mode_labels=["SYNTHETIC_FIXTURE", "CAMERA_GEOMETRY", "NEURAL_UNTRAINED", "ORACLE_DEBUG"],
            frame_count=s.frame_count, camera_names=s.camera_names(),
        )

    # ------------------------------------------------------------------ reader (client -> server)

    async def _reader(self) -> None:
        while True:
            text = await self._recv()
            if text is None:
                return
            try:
                data = json.loads(text)
            except ValueError:
                self._ctrl_error("bad_json", "message is not valid JSON")
                continue
            try:
                msg = CONTROL_ADAPTER.validate_python(data)
            except ValidationError as exc:
                detail = "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors())
                self._ctrl_error("invalid_message", detail[:500])
                continue
            try:
                self._apply(msg)
            except Exception as exc:  # noqa: BLE001 - never kill the socket on a control error
                log.exception("control handling failed")
                self._ctrl_error("control_failed", repr(exc)[:300])

    def _apply(self, msg: Any) -> None:
        t = msg.type
        if t == "play":
            self.playing = True
        elif t == "pause":
            self.playing = False
        elif t == "speed":
            self.speed = float(msg.value)
        elif t == "seek":
            if msg.index >= self.session.frame_count:
                self._ctrl_error("index_out_of_range", f"index {msg.index} >= {self.session.frame_count}")
                return
            self.index = int(msg.index)
            self._frame_dirty = True
            self._view_dirty = True
        elif t == "view":
            self.view = msg.view
            self.mode = msg.mode
            self._view_dirty = True
        elif t == "mode":
            self.mode = msg.mode
            self._view_dirty = True
        elif t == "subscribe":
            self.subscribed_view = "view" in msg.binary
            self.subscribed_points = "points" in msg.binary
            self._frame_dirty = True
            self._view_dirty = True
        elif t == "ping":
            pass
        self._ack(getattr(msg, "ref", None))

    # ------------------------------------------------------------------ playback (server side)

    def _interval(self) -> float:
        if self.playing:
            return 1.0 / (self.cfg.playback_fps * max(self.speed, 1e-3))
        return 0.2

    async def _playback(self) -> None:
        loop_n = self.session.frame_count
        loop = asyncio.get_running_loop()
        next_t = loop.time()
        while True:
            # Deadline-based pacing: the period is not stretched by the work done in each step.
            next_t += self._interval()
            delay = next_t - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)
            else:
                next_t = loop.time()  # fell behind (slow render): resynchronise, do not burst
            try:
                if self.playing:
                    nxt = self.index + 1
                    if nxt >= loop_n:
                        nxt = 0
                        await asyncio.to_thread(self.session.on_loop_wrap)  # causal reset at loop wrap
                    self.index = nxt
                    self._frame_dirty = True
                if self._frame_dirty:
                    self._frame_dirty = False
                    await self._emit_frame()
                    self._view_dirty = True
                if self._view_dirty and self.subscribed_view:
                    self._view_dirty = False
                    await self._emit_view()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - playback must keep running
                log.exception("playback step failed")
                self._ctrl_error("internal", repr(exc)[:300])

    async def _emit_frame(self) -> None:
        seq = self._next_seq()
        ev = await asyncio.to_thread(self.session.frame_event, self.index, seq,
                                     self.dropped_frame_events, self.dropped_binary)
        if self.outbox.put_frame(ev.model_dump_json()):
            self.dropped_frame_events += 1
            self.session.ws.add(frame_events_dropped=1)
        if self.subscribed_points:
            blob = await asyncio.to_thread(self.session.points_bin, self.index)
            self._put_binary(("bin", encode_binary_header(BINARY_KIND_POINTS, seq, self.index) + blob))

    def _put_binary(self, item: Tuple[str, Any]) -> None:
        if self.outbox.put_binary(item):
            self.dropped_binary += 1
            self.session.ws.add(binary_dropped=1)

    async def _emit_view(self) -> None:
        seq = self._next_seq()
        idx = self.index
        try:
            data, info = await asyncio.to_thread(self.session.view_jpeg, idx, self.mode, self.view)
        except (PipelineUnavailable, ViewUnavailable, PipelineContractError, ValueError) as exc:
            key = f"{idx}:{self.mode}:{type(exc).__name__}"
            if key != self._last_error_key:
                self._last_error_key = key
                self._ctrl_error("view_unavailable", str(exc)[:400])
            return
        self._last_error_key = None
        ev = ViewEvent(
            seq=seq, index=idx, frame_id=int(info["frame_id"]), mode=self.mode,
            label=str(info.get("label") or mode_label(self.mode)), params=self.view, bytes=len(data),
            latency_ms=float(info["latency_ms"]), output_shape=list(info["output_shape"]),
        )
        header = encode_binary_header(BINARY_KIND_VIEW_JPEG, seq, idx)
        self._put_binary(("pair", ev.model_dump_json(), header + data))

    # ------------------------------------------------------------------ sender (outbound lanes)

    async def _sender(self) -> None:
        while True:
            kind, payload = await self.outbox.next()
            try:
                if kind == "ctrl":
                    await self._send_text(payload)
                elif kind == "frame":
                    await self._send_text(payload)
                    self.frame_events_sent += 1
                    self.session.ws.delivered_frame_event()
                else:
                    if payload[0] == "pair":
                        await self._send_text(payload[1])
                        await self._send_bytes(payload[2])
                    elif payload[0] == "bin":
                        await self._send_bytes(payload[1])
                    else:
                        await self._send_text(payload[1])
                    self.binary_sent += 1
                    self.session.ws.add(binary_delivered=1)
            except Exception:  # noqa: BLE001 - client went away
                return

    # ------------------------------------------------------------------ lifecycle

    async def serve(self) -> None:
        self.session.ws.add(connections=1)
        self.outbox.put_ctrl(self.hello().model_dump_json())
        tasks = [asyncio.ensure_future(self._reader()), asyncio.ensure_future(self._playback()),
                 asyncio.ensure_future(self._sender())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            try:
                for t in tasks:
                    t.cancel()
                # Bounded wait, not gather(): a cancelled to_thread() future only completes when its
                # worker thread returns (a render or pipeline call may still be running). Waiting
                # without a bound would let an outer cancellation escape the endpoint.
                done, _pending = await asyncio.wait(tasks, timeout=1.0)
                for t in done:
                    if not t.cancelled() and t.exception() is not None:
                        log.debug("stream task ended with %r", t.exception())
            finally:
                # Always runs, even if this teardown itself is cancelled.
                self.session.ws.add(connections=-1)


def _server_version() -> str:
    from .schemas import SERVER_VERSION

    return SERVER_VERSION


def register_stream_route(app: Any, session: Session) -> None:
    """Attach ``/api/v1/stream`` to a FastAPI app."""

    @app.websocket("/api/v1/stream")
    async def stream(ws: WebSocket) -> None:
        origin = ws.headers.get("origin")
        if origin:
            host = origin.split("://", 1)[-1].split("/", 1)[0].rsplit(":", 1)[0]
            if host not in _LOOPBACK_HOSTS:
                await ws.close(code=1008)
                return
        await ws.accept()

        async def send_text(text: str) -> None:
            await ws.send_text(text)

        async def send_bytes(data: bytes) -> None:
            await ws.send_bytes(data)

        async def recv() -> Optional[str]:
            try:
                msg = await ws.receive()
            except WebSocketDisconnect:
                return None
            if msg.get("type") == "websocket.disconnect":
                return None
            if msg.get("text") is not None:
                return msg["text"]
            # Binary control frames are not part of the protocol: report and continue.
            return json.dumps({"type": "__binary__"})

        conn = StreamConnection(session, send_text, send_bytes, recv)
        await conn.serve()
