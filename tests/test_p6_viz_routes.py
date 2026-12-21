"""P6 Reality View: the world-model trace routes (server/worldmodel_routes.py) through FastAPI's TestClient.

  R1  GET endpoints: status, frames, frame detail, occupancy.bin (ORVO v1), camera JPEGs (six names);
  R2  strict path validation: bad index -> 404 / 422, unknown or traversal-like camera names -> 404, other methods 405;
  R3  labels travel with every response; no ORACLE_DEBUG; NEURAL_UNTRAINED for the smoke checkpoint;
  R4  default create_app() is unchanged: no /api/v1/wm routes; the wm_trace_dir keyword defaults to None;
  R5  a broken or inconsistent trace is refused at app creation (WmTraceError), e.g. NEURAL_PREDICTED without a
      trained label;
  R6  the router module imports no simulator, oracle module or torch (clean interpreter);
  R7  scripts/run_wm_demo.py binds loopback only and refuses a trace/scene mismatch.
Uses the smoke checkpoint and tiny P6 scene (skipped if absent); the trace is built once per module.
"""

from __future__ import annotations

import inspect
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
CKPT = REPO / "runs" / "p6" / "smoke" / "wm_cpu_eval" / "checkpoints" / "last.pt"
SCENE = REPO / "runs" / "p6" / "data" / "tiny" / "scenes" / "p6_val_01000"
OTHER_SCENE = REPO / "runs" / "p6" / "data" / "tiny" / "scenes" / "p6_train_00000"
DEMO = REPO / "scripts" / "run_wm_demo.py"
BUILDER = REPO / "scripts" / "p6_make_wm_trace.py"

pytestmark = pytest.mark.skipif(not (CKPT.is_file() and SCENE.is_dir()),
                                reason="smoke checkpoint or tiny P6 scene not present")
pytest.importorskip("torch")
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from openrealityview.server.app import create_app  # noqa: E402
from openrealityview.server.session import load_server_config  # noqa: E402
from openrealityview.server.worldmodel_routes import WmTraceError  # noqa: E402
from openrealityview.server.worldmodel_schemas import unpack_occupancy_header  # noqa: E402

CAMERAS = ("front", "front_left", "front_right", "rear", "rear_left", "rear_right")
HOSTS = ["127.0.0.1", "localhost", "testserver"]


def _build_trace(out: Path, frames: str = "0:3", top_k: int = 4) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("p6_make_wm_trace", BUILDER)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    rc = mod.main(["--checkpoint", str(CKPT), "--scene", str(SCENE), "--out", str(out), "--frames", frames,
                   "--top-k", str(top_k)])
    assert rc == 0


@pytest.fixture(scope="module")
def trace_dir(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("wm_routes") / "trace"
    _build_trace(out)
    return out


@pytest.fixture(scope="module")
def client(trace_dir):
    cfg = load_server_config(None, source="replay", data_dir=str(SCENE), precompute=False)
    app = create_app(cfg, trusted_hosts=HOSTS, wm_trace_dir=trace_dir)
    with TestClient(app) as c:
        yield c


# ------------------------------------------------------------------ R1 / R3: contract and labels

def test_status_reports_labels_and_contract(client):
    r = client.get("/api/v1/wm/status")
    assert r.status_code == 200
    body = r.json()
    assert body["api_version"] == "1.0" and body["type"] == "wm_status"
    assert body["trace_format"] == "orv-p6-wm-trace-1"
    assert body["view_mode"] == "NEURAL_UNTRAINED"
    lab = body["labels"]
    assert lab["render_mode"] == "OPEN_LOOP_REPLAY" and lab["trajectory_model"] == "KINEMATIC_APPROX"
    assert lab["data_label"] == "SIMULATOR_METADRIVE" and lab["oracle_input"].startswith("NONE")
    assert body["frame_count"] == 3 and body["camera_names"] == list(CAMERAS)
    assert body["scene_available"] is True
    assert "path" not in body["scene"] and "frame_ids" not in body["scene"]
    assert body["checkpoint"]["path"] == CKPT.name          # file name only
    assert "ORACLE" not in r.text


def test_frames_list_is_a_compact_index(client):
    body = client.get("/api/v1/wm/frames").json()
    assert body["frame_count"] == 3 and len(body["frames"]) == 3
    assert [f["index"] for f in body["frames"]] == [0, 1, 2]
    assert set(body["frames"][0]) == {"index", "frame_id", "chosen_action", "best_cost", "safety_cost_high",
                                      "history_reset"}


def test_frame_detail_carries_candidates_costs_terms_and_labels(client):
    body = client.get("/api/v1/wm/frames/1").json()
    assert body["type"] == "wm_frame" and body["index"] == 1 and body["frame_count"] == 3
    assert body["labels"]["view_mode"] == "NEURAL_UNTRAINED"
    assert len(body["chosen_action"]) == 2
    assert len(body["candidates"]) == 4
    assert len(body["best_plan"]["xy"]) == 11 and len(body["best_plan"]["actions"]) == 10
    assert set(body["candidates"][0]["terms"]) == {"collision", "offroad", "progress", "smooth"}
    assert body["verification"]["planner_top_k_cost_max_abs_diff"] < 1e-4
    assert body["horizon"] == 10 and abs(body["dt_s"] - 0.2) < 1e-9
    assert body["warning"]["safety_cost_high"] in (True, False)
    assert "oracle" not in json.dumps(body["labels"]).lower().replace("oracle_input", "")


def test_occupancy_binary_round_trips_the_header_and_body(client, trace_dir):
    r = client.get("/api/v1/wm/frames/2/occupancy.bin")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/octet-stream")
    assert r.headers["x-orv-view-mode"] == "NEURAL_UNTRAINED"
    hdr = unpack_occupancy_header(r.content)
    assert (hdr["horizon"], hdr["rows"], hdr["cols"], hdr["classes"]) == (10, 60, 40, 3)
    assert hdr["cell_m"] == 1.0 and abs(hdr["dt_s"] - 0.2) < 1e-6
    n = hdr["horizon"] * hdr["rows"] * hdr["cols"]
    assert len(r.content) == 32 + 2 * n
    cls = np.frombuffer(r.content, dtype=np.uint8, count=n, offset=32).reshape(10, 60, 40)
    drv = np.frombuffer(r.content, dtype=np.uint8, count=n, offset=32 + n).reshape(10, 60, 40)
    z = np.load(trace_dir / "frames" / "000002.npz", allow_pickle=False)
    assert np.array_equal(cls, z["occ_class"]) and np.array_equal(drv, z["drivable_q"])


@pytest.mark.parametrize("cam", CAMERAS)
def test_each_camera_is_served_from_the_scene(client, cam):
    r = client.get(f"/api/v1/wm/frames/0/camera/{cam}.jpg")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/jpeg"
    assert r.content[:2] == b"\xff\xd8"
    assert r.headers["x-orv-data-label"] == "SIMULATOR_METADRIVE"


# ------------------------------------------------------------------ R2: strict path validation

@pytest.mark.parametrize("url,code", [
    ("/api/v1/wm/frames/3", 404),                       # == frame_count
    ("/api/v1/wm/frames/99", 404),
    ("/api/v1/wm/frames/-1", 404),
    ("/api/v1/wm/frames/abc", 422),
    ("/api/v1/wm/frames/1.5", 422),
    ("/api/v1/wm/frames/3/occupancy.bin", 404),
    ("/api/v1/wm/frames/0/camera/targets.jpg", 404),    # not a camera name
    ("/api/v1/wm/frames/0/camera/rgb.jpg", 404),
    ("/api/v1/wm/frames/0/camera/front.png", 404),      # wrong suffix: no such route
    ("/api/v1/wm/frames/0/camera/%2E%2E%2Fmetadata.jpg", 404),
    ("/api/v1/wm/frames/0/camera/..%2F..%2Fcalibration.jpg", 404),
    ("/api/v1/wm/frames/0/camera/front_left%00.jpg", 404),
    ("/api/v1/wm/frames/0/camera/side_left.jpg", 404),   # optional camera: not in the trace contract
    ("/api/v1/wm/frames/0/occupancy.json", 404),
    ("/api/v1/wm/frames/0/points.bin", 404),
])
def test_invalid_paths_are_refused(client, url, code):
    r = client.get(url)
    assert r.status_code == code, (url, r.status_code, r.text[:200])
    assert r.status_code != 200


@pytest.mark.parametrize("method", ["post", "put", "delete", "patch"])
def test_only_get_is_served(client, method):
    r = getattr(client, method)("/api/v1/wm/status")
    assert r.status_code == 405


# ------------------------------------------------------------------ R4: default app unchanged

def test_default_app_has_no_world_model_routes():
    cfg = load_server_config(None, source="replay", data_dir=str(SCENE), precompute=False)
    app = create_app(cfg, trusted_hosts=HOSTS)
    with TestClient(app) as c:
        r = c.get("/api/v1/wm/status")
        assert r.status_code == 404
        assert c.get("/api/v1/status").status_code == 200
    assert inspect.signature(create_app).parameters["wm_trace_dir"].default is None


def test_app_module_only_adds_the_documented_hook():
    text = (REPO / "src" / "openrealityview" / "server" / "app.py").read_text(encoding="utf-8")
    assert text.count("wm_trace_dir") == 3          # signature, the if-guard, the call
    assert "from .worldmodel_routes import make_worldmodel_router" in text
    tree_lines = text.splitlines()
    idx = [i for i, ln in enumerate(tree_lines) if "from .worldmodel_routes import" in ln]
    assert len(idx) == 1 and tree_lines[idx[0] - 1].strip().startswith("if wm_trace_dir is not None")


# ------------------------------------------------------------------ R5: refusals at creation

def test_empty_directory_is_refused(tmp_path):
    cfg = load_server_config(None, source="replay", data_dir=str(SCENE), precompute=False)
    with pytest.raises(WmTraceError):
        create_app(cfg, trusted_hosts=HOSTS, wm_trace_dir=tmp_path)


def test_predicted_view_with_untrained_label_is_refused(tmp_path, trace_dir):
    bad = tmp_path / "bad"
    bad.mkdir()
    for p in trace_dir.iterdir():
        if p.is_file():
            (bad / p.name).write_bytes(p.read_bytes())
    (bad / "frames").mkdir()
    for p in (trace_dir / "frames").iterdir():
        (bad / "frames" / p.name).write_bytes(p.read_bytes())
    meta = json.loads((bad / "trace.json").read_text(encoding="utf-8"))
    meta["labels"]["view_mode"] = "NEURAL_PREDICTED"          # label stays CPU_SMOKE_PLUMBING_ONLY
    (bad / "trace.json").write_text(json.dumps(meta), encoding="utf-8")
    cfg = load_server_config(None, source="replay", data_dir=str(SCENE), precompute=False)
    with pytest.raises(WmTraceError, match="refused"):
        create_app(cfg, trusted_hosts=HOSTS, wm_trace_dir=bad)


def _copy_trace_with_labels(src, dst, **labels):
    dst.mkdir()
    for p in src.iterdir():
        if p.is_file():
            (dst / p.name).write_bytes(p.read_bytes())
    (dst / "frames").mkdir()
    for p in (src / "frames").iterdir():
        (dst / "frames" / p.name).write_bytes(p.read_bytes())
    meta = json.loads((dst / "trace.json").read_text(encoding="utf-8"))
    meta["labels"].update(labels)
    (dst / "trace.json").write_text(json.dumps(meta), encoding="utf-8")
    return dst


def test_forged_label_promotion_is_refused(tmp_path, trace_dir):
    bad = _copy_trace_with_labels(trace_dir, tmp_path / "bad", view_mode="NEURAL_PREDICTED",
                                  checkpoint_label_effective="GPU_TRAINED")  # raw label CPU_SMOKE_PLUMBING_ONLY
    cfg = load_server_config(None, source="replay", data_dir=str(SCENE), precompute=False)
    with pytest.raises(WmTraceError, match="cannot become"):
        create_app(cfg, trusted_hosts=HOSTS, wm_trace_dir=bad)


def test_promoted_gpu_run_is_served_as_predicted(tmp_path, trace_dir):
    ok = _copy_trace_with_labels(trace_dir, tmp_path / "ok", view_mode="NEURAL_PREDICTED",
                                 checkpoint_label="GPU_RUN_APPROVED", checkpoint_label_effective="GPU_TRAINED")
    cfg = load_server_config(None, source="replay", data_dir=str(SCENE), precompute=False)
    app = create_app(cfg, trusted_hosts=HOSTS, wm_trace_dir=ok)
    with TestClient(app) as c:
        assert c.get("/api/v1/wm/status").status_code == 200


# ------------------------------------------------------------------ R6: clean imports

def test_router_module_imports_no_simulator_oracle_or_torch():
    code = (
        "import sys, json\n"
        f"sys.path.insert(0, {str(REPO / 'src')!r})\n"
        "import openrealityview.server.worldmodel_routes\n"
        "import openrealityview.server.worldmodel_schemas\n"
        "bad = [m for m in sys.modules if m.startswith(('openrealityview.sim', 'openrealityview.datasets.synthetic',"
        " 'openrealityview.datasets.oracle', 'openrealityview.datasets.p6_oracle', 'openrealityview.perception.oracle',"
        " 'openrealityview.worldmodel', 'torch'))]\n"
        "print(json.dumps(bad))\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr[-1500:]
    assert json.loads(res.stdout.strip().splitlines()[-1]) == []


# ------------------------------------------------------------------ R7: demo runner

def test_demo_runner_refuses_non_loopback_bind():
    res = subprocess.run([sys.executable, str(DEMO), "--trace", "x", "--scene", "y", "--host", "0.0.0.0"],
                         capture_output=True, text=True, timeout=120)
    assert res.returncode == 2
    assert "invalid choice" in res.stderr or "127.0.0.1" in res.stderr


def test_demo_runner_refuses_a_trace_built_from_another_scene(trace_dir):
    if not OTHER_SCENE.is_dir():
        pytest.skip("second tiny scene not present")
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_wm_demo", DEMO)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    reason = mod.check_pair(trace_dir, OTHER_SCENE)
    assert reason and "built from" in reason
    assert mod.check_pair(trace_dir, SCENE) is None
