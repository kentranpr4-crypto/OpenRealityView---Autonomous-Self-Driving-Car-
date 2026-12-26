"""FastAPI application factory (dependency-injected).

    app = create_app(config="configs/demo.yaml", source=None, pipeline_factory=None, backends=None,
                     frontend_dist=None, source_name=..., data_dir=...)

* ``pipeline_factory(rig=, bev_spec=, config=)`` builds the CAMERA_GEOMETRY pipeline. The default
  lazily imports ``openrealityview.perception.pipeline.CameraGeometryPipeline``. If that module is
  absent, the server still runs: geometry/points/CAMERA_GEOMETRY views return HTTP 503 with the reason.
* ``backends`` (:class:`session.RenderBackends`) injects the geometry view and virtual-camera modules.
* Frontend: served from ``frontend/dist`` at ``/``. If the build is missing, ``/`` returns an
  explicit message telling the user how to build it. The API keeps working.

REST surface (all under /api/v1, every JSON body has ``api_version``)
    GET /status, /scene, /frames/{i}, /frames/{i}/camera/{name}.jpg, /frames/{i}/bev.png?layer=,
    /frames/{i}/geometry.json, /frames/{i}/points.bin?max_points=,
    /frames/{i}/view.jpg?mode=&yaw=&pitch=&height=&dist=&fov=
    /oracle/... (ORACLE_DEBUG only, see oracle_routes.py)
    WS /stream (see stream.py)
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .oracle_routes import OracleStore, make_oracle_router
from .schemas import (
    API_VERSION,
    CAMERA_MODES,
    SERVER_VERSION,
    FrameEvent,
    GeometryResponse,
    SceneResponse,
    StatusResponse,
    ViewParams,
)
from .session import (
    BEV_IMAGE_LAYERS,
    REPO_ROOT,
    PipelineContractError,
    PipelineUnavailable,
    RenderBackends,
    ServerConfig,
    Session,
    ViewUnavailable,
    load_server_config,
    mode_label,
)
from .stream import register_stream_route

__all__ = ["create_app", "FRONTEND_MISSING_HTML", "default_frontend_dist"]

log = logging.getLogger("openrealityview.server")

FRONTEND_MISSING_HTML = """<!doctype html><meta charset="utf-8"><title>OpenRealityView</title>
<body style="font-family:sans-serif;background:#111;color:#eee;padding:2em">
<h2>Frontend build not found</h2>
<p>The API is running, but <code>frontend/dist/index.html</code> is missing.</p>
<p>Build it once (local, no global installs):</p>
<pre>cd frontend &amp;&amp; npm install &amp;&amp; npm run build</pre>
<p>Status and JSON endpoints are available under <code>/api/v1/status</code>.</p></body>"""


def default_frontend_dist() -> Path:
    return REPO_ROOT / "frontend" / "dist"


def _ascii(s: str, limit: int = 240) -> str:
    return s.encode("ascii", "replace").decode("ascii")[:limit]


def _unavailable(exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=503, content={"api_version": API_VERSION, "code": "pipeline_unavailable",
                                                  "message": str(exc), "mode": "CAMERA_GEOMETRY"})


def create_app(
    config: Any = None,
    *,
    pipeline_factory: Optional[Callable[..., Any]] = None,
    source: Any = None,
    backends: Optional[RenderBackends] = None,
    frontend_dist: Optional[Any] = None,
    trusted_hosts: Optional[List[str]] = None,
    wm_trace_dir: Optional[Any] = None,
    **overrides: Any,
) -> FastAPI:
    """Build the app. ``config``: ServerConfig | mapping | yaml path | None (= configs/demo.yaml).

    ``trusted_hosts``: if given, requests whose Host header is not listed get HTTP 400. run_demo.py
    passes the loopback names, which blocks DNS-rebinding reads of the local API.
    """
    cfg = config if isinstance(config, ServerConfig) else load_server_config(config, **overrides)
    if frontend_dist is None:
        frontend_dist = cfg.frontend_dist or default_frontend_dist()
    dist = Path(frontend_dist)

    oracle_store = OracleStore(maxsize=cfg.cache_oracle, jpeg_quality=cfg.jpeg_quality)
    session = Session(cfg, source=source, pipeline_factory=pipeline_factory, backends=backends,
                      oracle_sink=oracle_store.put_from_targets)
    oracle_store.attach(session.source)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        session.start()
        yield
        session.close()

    app = FastAPI(title="OpenRealityView demo server", version=SERVER_VERSION, lifespan=lifespan,
                  docs_url="/api/v1/docs", openapi_url="/api/v1/openapi.json")
    app.state.session = session
    app.state.oracle_store = oracle_store
    app.state.config = cfg
    if trusted_hosts:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(trusted_hosts))

    # ------------------------------------------------------------------ status / scene

    @app.get("/api/v1/status", response_model=StatusResponse)
    def status() -> StatusResponse:
        return session.status(oracle_available=oracle_store.available, renderer_info=session.renderer_info())

    @app.get("/api/v1/scene", response_model=SceneResponse)
    def scene() -> SceneResponse:
        return session.scene()

    # ------------------------------------------------------------------ per-frame camera-only data

    def _index(i: int) -> int:
        if not (0 <= i < session.frame_count):
            raise HTTPException(status_code=404, detail=f"frame index {i} out of range [0, {session.frame_count})")
        return i

    @app.get("/api/v1/frames/{index}", response_model=FrameEvent)
    def frame(index: int) -> FrameEvent:
        return session.frame_event(_index(index), seq=0)

    @app.get("/api/v1/frames/{index}/camera/{name}.jpg")
    def camera_jpg(index: int, name: str) -> Response:
        i = _index(index)
        if name not in session.camera_names():
            raise HTTPException(status_code=404, detail=f"unknown camera {name!r}")
        data = session.camera_jpeg(i, name)
        return Response(content=data, media_type="image/jpeg",
                        headers={"X-ORV-Api-Version": API_VERSION,
                                 "X-ORV-Data-Label": session.source.data_label})

    @app.get("/api/v1/frames/{index}/bev.png")
    def bev_png(index: int, layer: str = Query(default="drivable")) -> Response:
        i = _index(index)
        if layer not in BEV_IMAGE_LAYERS:
            raise HTTPException(status_code=400, detail=f"layer must be one of {list(BEV_IMAGE_LAYERS)}")
        try:
            data = session.bev_png(i, layer)
        except (PipelineUnavailable, PipelineContractError) as exc:
            return _unavailable(exc)
        return Response(content=data, media_type="image/png",
                        headers={"X-ORV-Api-Version": API_VERSION, "X-ORV-Mode": "CAMERA_GEOMETRY"})

    @app.get("/api/v1/frames/{index}/geometry.json", response_model=GeometryResponse)
    def geometry(index: int) -> Any:
        i = _index(index)
        try:
            return session.geometry(i)
        except (PipelineUnavailable, PipelineContractError) as exc:
            return _unavailable(exc)

    @app.get("/api/v1/frames/{index}/points.bin")
    def points(index: int, max_points: Optional[int] = Query(default=None, ge=1000, le=200000)) -> Any:
        i = _index(index)
        try:
            data = session.points_bin(i, max_points)
        except (PipelineUnavailable, PipelineContractError) as exc:
            return _unavailable(exc)
        return Response(content=data, media_type="application/octet-stream",
                        headers={"X-ORV-Api-Version": API_VERSION, "X-ORV-Mode": "CAMERA_GEOMETRY",
                                 "X-ORV-Format": "ORVP-1"})

    dv = cfg.default_view  # defaults come from configs/demo.yaml virtual_camera section

    @app.get("/api/v1/frames/{index}/view.jpg")
    def view_jpg(
        index: int,
        mode: str = Query(default=cfg.default_view_mode),
        yaw: float = Query(default=dv["yaw_deg"]),
        pitch: float = Query(default=dv["pitch_deg"]),
        height: float = Query(default=dv["height_m"]),
        dist: float = Query(default=dv["follow_distance_m"]),
        fov: float = Query(default=dv["fov_h_deg"]),
    ) -> Any:
        i = _index(index)
        if mode not in CAMERA_MODES:
            raise HTTPException(status_code=400, detail={
                "message": "view.jpg serves CAMERA_GEOMETRY or NEURAL_UNTRAINED only",
                "mode": mode, "hint": "ORACLE_DEBUG is served under /api/v1/oracle/"})
        try:
            params = ViewParams(yaw_deg=yaw, pitch_deg=pitch, height_m=height, follow_distance_m=dist,
                                fov_h_deg=fov)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors(include_url=False, include_input=False)) from exc
        try:
            data, info = session.view_jpeg(i, mode, params)
        except (PipelineUnavailable, PipelineContractError, ViewUnavailable) as exc:
            return _unavailable(exc)
        label = str(info.get("label") or mode_label(mode))
        headers = {
            "X-ORV-Api-Version": API_VERSION,
            "X-ORV-Mode": mode,
            "X-ORV-Label": _ascii(label),
            "X-ORV-Latency-Ms": f"{info['latency_ms']:.2f}",
            "X-ORV-Frame-Id": str(info["frame_id"]),
        }
        # P25-B: view mask fractions (CAMERA_GEOMETRY only; omitted when unavailable).
        for key in ("observed", "occluded", "generated", "unknown"):
            val = info.get(f"{key}_fraction")
            if val is not None:
                headers[f"X-ORV-{key.capitalize()}-Fraction"] = f"{float(val):.4f}"
        return Response(content=data, media_type="image/jpeg", headers=headers)

    # ------------------------------------------------------------------ oracle (REST only)
    app.include_router(make_oracle_router(session, oracle_store))

    # ------------------------------------------------------------------ P6 world-model trace (opt-in, GET only)
    if wm_trace_dir is not None:
        from .worldmodel_routes import make_worldmodel_router
        app.include_router(make_worldmodel_router(wm_trace_dir))

    # ------------------------------------------------------------------ websocket
    register_stream_route(app, session)

    # ------------------------------------------------------------------ frontend

    @app.exception_handler(HTTPException)
    async def _http_exc(request, exc: HTTPException):  # noqa: ANN001
        detail = exc.detail
        body = detail if isinstance(detail, dict) else {"message": str(detail)}
        body.setdefault("api_version", API_VERSION)
        return JSONResponse(status_code=exc.status_code, content=body)

    if (dist / "index.html").is_file():
        app.mount("/", StaticFiles(directory=str(dist), html=True), name="frontend")
    else:
        @app.get("/", response_class=HTMLResponse)
        def frontend_missing() -> HTMLResponse:
            return HTMLResponse(FRONTEND_MISSING_HTML, status_code=503)

        @app.get("/{path:path}", response_class=HTMLResponse)
        def frontend_missing_any(path: str) -> HTMLResponse:
            if path.startswith("api/"):
                raise HTTPException(status_code=404, detail=f"no such endpoint: /{path}")
            return HTMLResponse(FRONTEND_MISSING_HTML, status_code=503)

    return app
