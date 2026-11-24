"""AC05: the CAMERA_GEOMETRY path must not read or import oracle / teacher / simulator data.

(a) static AST scan of the camera-only modules (imports, identifiers, string literals);
    a planted leaking module must be flagged (self-test of the scanner);
(b) runtime guard: every open / np.load / cv2.imread of a forbidden path raises while the
    replay loader and the pipeline run;
(c) a copy of a scene WITHOUT its targets/ directory gives identical PerceptionOutput;
(d) a clean interpreter that imports and runs the pipeline never loads oracle modules.
"""

from __future__ import annotations

import ast
import builtins
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from openrealityview.datasets.schema import FORBIDDEN_PATH_TOKENS, is_forbidden_inference_path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src" / "openrealityview"
FIXTURE_SCENE = REPO / "examples" / "fixture" / "scenes" / "scene_0000"

#: Camera-only modules that must not touch oracle code (AC05 list).
CAMERA_ONLY_FILES = sorted(
    [p for p in (SRC / "perception").glob("*.py") if p.name != "oracle_ablation.py"]
    + [
        SRC / "rendering" / "geometry_view.py",
        SRC / "rendering" / "virtual_camera.py",
        SRC / "rendering" / "neural_renderer.py",
        SRC / "datasets" / "replay.py",
    ]
)

FORBIDDEN_MODULES = (
    "openrealityview.datasets.synthetic",
    "openrealityview.datasets.oracle_loader",
    "openrealityview.datasets.oracle_schema",
    "openrealityview.perception.oracle_ablation",
    "openrealityview.server",
)
#: Identifiers / string literals that name oracle or teacher data (checked outside docstrings).
FORBIDDEN_NAMES = ("target_rgb", "virtual_rgb", "actors", "depth_gt", "semantic_gt", "instance_gt",
                   "targets/", "oracle_loader", "oracle_schema", "datasets.synthetic", "occupancy_teacher")


def _docstring_nodes(tree: ast.AST) -> set:
    """ids of string constants that are docstrings (excluded from the literal scan)."""
    doc = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant):
                doc.add(id(body[0].value))
    return doc


#: Module-level constants whose string literals NAME oracle keys in order to DROP them. replay.py removes
#: these keys from timestamp.json and never reads them (see its docstring). Allowed by name only.
DROP_LIST_CONSTANTS = ("ORACLE_TIMESTAMP_KEYS",)


def _drop_list_nodes(tree: ast.AST) -> set:
    allowed = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in DROP_LIST_CONSTANTS for t in node.targets
        ):
            for sub in ast.walk(node.value):
                if isinstance(sub, ast.Constant):
                    allowed.add(id(sub))
    return allowed


def scan_source(text: str, module_name: str) -> list:
    """Return a list of violation strings for one module's source text."""
    tree = ast.parse(text)
    violations = []
    package = module_name.rsplit(".", 1)[0] if "." in module_name else ""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(FORBIDDEN_MODULES) or any(
                    alias.name.endswith(tok) for tok in ("synthetic", "oracle_loader", "oracle_schema")
                ):
                    violations.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level:
                parts = package.split(".")
                base = ".".join(parts[: len(parts) - (node.level - 1)]) if node.level > 1 else package
                absmod = f"{base}.{mod}" if mod else base
            else:
                absmod = mod
            targets = [absmod] + [f"{absmod}.{a.name}" for a in node.names]
            for t in targets:
                if t.startswith(FORBIDDEN_MODULES) or t.split(".")[-1] in ("synthetic", "oracle_loader", "oracle_schema"):
                    violations.append(f"from {absmod} import {', '.join(a.name for a in node.names)}")
                    break
    doc = _docstring_nodes(tree) | _drop_list_nodes(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            low = node.id.lower()
            hit = [t for t in FORBIDDEN_NAMES if t in low]
            if hit:
                violations.append(f"identifier {node.id!r} contains {hit}")
        elif isinstance(node, ast.Attribute):
            low = node.attr.lower()
            hit = [t for t in FORBIDDEN_NAMES if t in low]
            if hit:
                violations.append(f"attribute {node.attr!r} contains {hit}")
        elif isinstance(node, ast.arg):
            low = node.arg.lower()
            hit = [t for t in FORBIDDEN_NAMES if t in low]
            if hit:
                violations.append(f"argument {node.arg!r} contains {hit}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc:
            hit = [t for t in FORBIDDEN_NAMES if t in node.value.lower()]
            if hit:
                violations.append(f"string {node.value!r} contains {hit}")
    return violations


# ---------------------------------------------------------------- (a) static scan

@pytest.mark.parametrize("path", CAMERA_ONLY_FILES, ids=lambda p: p.name)
def test_camera_only_modules_have_no_oracle_references(path: Path):
    text = path.read_text(encoding="utf-8")
    module = "openrealityview." + ".".join(path.relative_to(SRC).with_suffix("").parts)
    assert scan_source(text, module) == []


def test_scanner_flags_a_planted_leak():
    """Self-test: the scanner must FAIL (report violations) on a deliberately leaking module."""
    leak = (
        "from openrealityview.datasets.synthetic import SyntheticSimulator\n"
        "from ..datasets import oracle_loader\n"
        "def f(frame):\n"
        "    target_rgb = frame.images['front']\n"
        "    path = 'frames/000001/targets/depth/front.npz'\n"
        "    return target_rgb, path\n"
    )
    v = scan_source(leak, "openrealityview.perception.leaky")
    assert any("synthetic" in x for x in v)
    assert any("target_rgb" in x for x in v)
    assert any("targets/" in x for x in v)
    assert len(v) >= 3


def test_forbidden_tokens_match_schema():
    assert "targets/" in FORBIDDEN_PATH_TOKENS
    assert is_forbidden_inference_path("frames/000001/targets/depth/front.npz")
    assert not is_forbidden_inference_path("frames/000001/rgb/front.jpg")


# ---------------------------------------------------------------- (b) runtime guard

def _run_pipeline(scene: Path, n_frames: int):
    from openrealityview.datasets.replay import ReplayInferenceLoader
    from openrealityview.geometry import BevGridSpec
    from openrealityview.perception.pipeline import CameraGeometryPipeline

    loader = ReplayInferenceLoader(scene)
    spec = BevGridSpec.from_yaml(REPO / "configs" / "bev.yaml")
    pipe = CameraGeometryPipeline.from_frame_rig(loader[0], spec)
    outs = [pipe.process(loader[i]) for i in range(n_frames)]
    return outs


def test_runtime_guard_blocks_targets_and_pipeline_runs(monkeypatch):
    scene = FIXTURE_SCENE
    if not scene.is_dir():
        pytest.skip("fixture scene missing")
    scene_str = str(scene.resolve())
    attempted: list = []

    def forbidden(path) -> bool:
        if not isinstance(path, (str, bytes, os.PathLike)):
            return False
        p = os.fsdecode(path) if not isinstance(path, str) else path
        p = p.replace("\\", "/")
        if p.startswith(scene_str + "/"):
            rel = p[len(scene_str) + 1:]
            return is_forbidden_inference_path(rel)
        return "/targets/" in p

    def guard(name, original):
        def wrapper(file, *args, **kwargs):
            if forbidden(file):
                attempted.append((name, str(file)))
                raise PermissionError(f"oracle path opened by camera-only code via {name}: {file}")
            return original(file, *args, **kwargs)
        return wrapper

    monkeypatch.setattr(builtins, "open", guard("builtins.open", builtins.open))
    monkeypatch.setattr(io, "open", guard("io.open", io.open))
    monkeypatch.setattr(np, "load", guard("np.load", np.load))
    orig_imread = cv2.imread
    monkeypatch.setattr(cv2, "imread", guard("cv2.imread", orig_imread))

    outs = _run_pipeline(scene, n_frames=4)
    assert len(outs) == 4
    assert attempted == [], f"oracle paths were opened: {attempted}"
    for o in outs:
        assert o.mode == "CAMERA_GEOMETRY"
        assert o.depth_source == "ground_contact_estimator"


# ---------------------------------------------------------------- (c) targets removed -> identical output

def _copy_scene(src: Path, dst: Path, frame_ids, drop_targets: bool) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "metadata.json", dst / "metadata.json")
    shutil.copy(src / "calibration.json", dst / "calibration.json")
    for fid in frame_ids:
        fsrc = src / "frames" / f"{fid:06d}"
        fdst = dst / "frames" / f"{fid:06d}"
        fdst.mkdir(parents=True, exist_ok=True)
        shutil.copy(fsrc / "timestamp.json", fdst / "timestamp.json")
        shutil.copytree(fsrc / "rgb", fdst / "rgb")
        if not drop_targets and (fsrc / "targets").is_dir():
            shutil.copytree(fsrc / "targets", fdst / "targets")
    return dst


def _outputs_equal(a, b) -> None:
    assert a.frame_id == b.frame_id
    assert a.mode == b.mode
    assert np.array_equal(a.T_world_ego, b.T_world_ego)
    for k in a.bev:
        assert np.array_equal(a.bev[k], b.bev[k], equal_nan=True), k
    assert np.array_equal(a.points.points_ego, b.points.points_ego)
    assert np.array_equal(a.points.colors, b.points.colors)
    for cam in a.depth:
        assert np.array_equal(a.depth[cam], b.depth[cam], equal_nan=True), cam
    assert [t.track_id for t in a.tracks] == [t.track_id for t in b.tracks]


def test_identical_output_when_targets_are_absent(tmp_path: Path):
    if not FIXTURE_SCENE.is_dir():
        pytest.skip("fixture scene missing")
    from openrealityview.datasets.replay import ReplayInferenceLoader
    from openrealityview.geometry import BevGridSpec
    from openrealityview.perception.pipeline import CameraGeometryPipeline

    ids = [0, 1, 2]
    with_t = _copy_scene(FIXTURE_SCENE, tmp_path / "with_targets", ids, drop_targets=False)
    no_t = _copy_scene(FIXTURE_SCENE, tmp_path / "no_targets", ids, drop_targets=True)
    assert not (no_t / "frames" / "000001" / "targets").exists()
    assert (with_t / "frames" / "000001" / "targets").is_dir()
    spec = BevGridSpec.from_yaml(REPO / "configs" / "bev.yaml")
    runs = []
    for scene in (with_t, no_t):
        loader = ReplayInferenceLoader(scene)
        pipe = CameraGeometryPipeline.from_frame_rig(loader[0], spec)
        runs.append([pipe.process(loader[i]) for i in range(len(loader))])
    for a, b in zip(*runs):
        _outputs_equal(a, b)


# ---------------------------------------------------------------- (d) clean interpreter, sys.modules

def test_pipeline_does_not_import_oracle_modules():
    code = (
        "import sys, json\n"
        "sys.path.insert(0, %r)\n"
        "from openrealityview.datasets.replay import ReplayInferenceLoader\n"
        "from openrealityview.geometry import BevGridSpec\n"
        "from openrealityview.perception.pipeline import CameraGeometryPipeline\n"
        "L = ReplayInferenceLoader(%r)\n"
        "spec = BevGridSpec.from_yaml(%r)\n"
        "p = CameraGeometryPipeline.from_frame_rig(L[0], spec)\n"
        "p.process(L[0]); p.process(L[1])\n"
        "bad = [m for m in sys.modules if m.endswith(('datasets.synthetic', 'datasets.oracle_loader',"
        " 'datasets.oracle_schema', 'perception.oracle_ablation')) or m.startswith('openrealityview.server')]\n"
        "print(json.dumps(bad))\n"
    ) % (str(SRC.parent), str(FIXTURE_SCENE), str(REPO / "configs" / "bev.yaml"))
    if not FIXTURE_SCENE.is_dir():
        pytest.skip("fixture scene missing")
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout.strip().splitlines()[-1]) == []


# ---------------------------------------------------------------- (e) server path (P25-B, finding F1)
#
# The camera path of the server must not touch oracle data. In session.py the oracle is produced by the
# source together with the frame (``source.load -> (frame, oracle)``) and routed ONLY to ``oracle_sink``.
# Static checks below pin that structure; the runtime check feeds a sentinel oracle and asserts it never
# reaches the pipeline, a cache, or a camera-path output.

SERVER = SRC / "server"
#: Session methods that build or serve camera-path data. None may name oracle objects.
SERVER_CAMERA_PATH_FUNCS = (
    "_process", "_output_entry", "output", "geometry", "frame_event", "view_jpeg", "camera_jpeg",
    "_render_geometry", "_render_neural", "_neural_features", "pipeline_state", "_ensure_pipeline",
)
#: Names that identify oracle objects inside the camera path. ``oracle`` itself is checked for the
#: camera-path functions only (``inference_frame`` is the single place that routes the oracle to the sink).
SERVER_FORBIDDEN_IN_CAMERA_PATH = ("oracle", "target", "actor", "teacher")
#: Modules the server must never import at module level (the simulator is only imported inside SyntheticSource).
SERVER_FORBIDDEN_IMPORTS = ("datasets.oracle_loader", "datasets.oracle_schema", "perception.oracle_ablation")


def _functions_by_name(tree: ast.AST) -> dict:
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.setdefault(node.name, []).append(node)
    return out


def _identifiers(node: ast.AST) -> list:
    names = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            names.append(sub.id)
        elif isinstance(sub, ast.Attribute):
            names.append(sub.attr)
        elif isinstance(sub, ast.arg):
            names.append(sub.arg)
    return names


def test_server_camera_path_functions_name_no_oracle_objects():
    tree = ast.parse((SERVER / "session.py").read_text(encoding="utf-8"))
    funcs = _functions_by_name(tree)
    checked = 0
    for name in SERVER_CAMERA_PATH_FUNCS:
        for fn in funcs.get(name, []):
            checked += 1
            # whole underscore-separated tokens (prefix match): "_pipeline_factory" is not an actor reference
            bad = sorted({x for x in _identifiers(fn)
                          for part in x.lower().split("_") for tok in SERVER_FORBIDDEN_IN_CAMERA_PATH
                          if part.startswith(tok)})
            assert bad == [], f"session.{name} names oracle objects: {bad}"
    assert checked >= 8, "camera-path functions were not found; update SERVER_CAMERA_PATH_FUNCS"


def test_server_inference_frame_routes_oracle_only_to_the_sink():
    """inference_frame may touch the oracle only to hand it to the sink; the cached value is the frame."""
    tree = ast.parse((SERVER / "session.py").read_text(encoding="utf-8"))
    fn = _functions_by_name(tree)["inference_frame"][0]
    src = ast.get_source_segment((SERVER / "session.py").read_text(encoding="utf-8"), fn)
    for line in src.splitlines():
        if "oracle" in line.lower():
            assert ("oracle_sink" in line) or ("frame, oracle" in line) or ("oracle is not None" in line) or (
                "del oracle" in line), f"unexpected oracle use in inference_frame: {line.strip()}"
    # the frame cache is written with the frame only
    puts = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "put"]
    assert puts, "inference_frame must cache the InferenceFrame"
    for call in puts:
        assert "oracle" not in " ".join(_identifiers(call)).lower()


def test_server_modules_do_not_import_oracle_or_synthetic_at_module_level():
    """session.py imports the simulator only lazily inside SyntheticSource; stream.py and app.py never import it."""
    for fname in ("session.py", "stream.py", "app.py"):
        text = (SERVER / fname).read_text(encoding="utf-8")
        tree = ast.parse(text)
        for node in tree.body:   # module-level statements only
            mods = []
            if isinstance(node, ast.ImportFrom):
                mods = [node.module or ""] + [f"{node.module or ''}.{a.name}" for a in node.names]
            elif isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            for m in mods:
                assert not any(tok in m for tok in SERVER_FORBIDDEN_IMPORTS), f"{fname} imports {m} at module level"
                assert "synthetic" not in m.split("."), f"{fname} imports the simulator at module level: {m}"


def test_simulator_import_in_session_is_confined_to_synthetic_source():
    """The only function of session.py that imports the simulator is SyntheticSource.__init__."""
    text = (SERVER / "session.py").read_text(encoding="utf-8")
    tree = ast.parse(text)
    owners = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for sub in ast.walk(node):
                if isinstance(sub, ast.ImportFrom) and "synthetic" in (sub.module or ""):
                    owners.append(node.name)
                if isinstance(sub, ast.ImportFrom) and any(
                    tok in (sub.module or "") for tok in ("oracle_loader", "oracle_schema")
                ):
                    owners.append("FORBIDDEN:" + node.name)
    assert owners == ["__init__"], f"simulator/oracle import owners in session.py: {owners}"


def test_server_pipeline_receives_only_inference_frames_at_runtime():
    """Runtime (server path): a source that yields (real InferenceFrame, SENTINEL oracle).

    The pipeline must receive only the InferenceFrame, the sentinel must reach the oracle sink exactly once per
    frame, and no cache or camera-path output may hold the sentinel.
    """
    if not FIXTURE_SCENE.is_dir():
        pytest.skip("fixture scene missing")
    from openrealityview.datasets.replay import ReplayInferenceLoader
    from openrealityview.datasets.schema import InferenceFrame
    from openrealityview.server.session import Session, load_server_config

    SENTINEL = object()
    loader = ReplayInferenceLoader(FIXTURE_SCENE)
    seen_by_pipeline: list = []
    sink_calls: list = []

    class _Recording:
        """Stand-in pipeline that records its inputs and returns a real CAMERA_GEOMETRY output."""

        def __init__(self, **kw):
            from openrealityview.perception.pipeline import CameraGeometryPipeline

            self._inner = CameraGeometryPipeline.from_frame_rig(loader[0], kw["bev_spec"], config=kw.get("config"))

        def reset(self):
            self._inner.reset()

        def process(self, frame):
            seen_by_pipeline.append(frame)
            return self._inner.process(frame)

    class _Source:
        name = "replay"
        is_synthetic_fixture = True
        data_label = "SYNTHETIC_FIXTURE"
        frame_count = 2

        def frame_id(self, index):
            return int(loader.frame_ids[index])

        def load(self, index):
            return loader[index], SENTINEL

        def calibration(self):
            return loader.rig

        def scene_metadata(self):
            return {}

        def scene_id(self):
            return "sentinel"

    cfg = load_server_config(None, source="replay", data_dir=str(FIXTURE_SCENE), precompute=False)
    session = Session(cfg, source=_Source(), pipeline_factory=_Recording,
                      oracle_sink=lambda i, o: sink_calls.append((i, o)))
    outs = [session.output(i) for i in range(2)]
    assert len(outs) == 2
    assert len(seen_by_pipeline) == 2
    for fr in seen_by_pipeline:
        assert isinstance(fr, InferenceFrame)
        assert fr is not SENTINEL
    assert [i for i, _ in sink_calls] == [0, 1]
    assert all(o is SENTINEL for _, o in sink_calls)
    for entry in list(session._frames._d.values()):
        assert entry is not SENTINEL
    for out, _dt in list(session._outputs._d.values()):
        assert not any(v is SENTINEL for v in vars(out).values())
    g = session.geometry(0)
    assert g.is_synthetic_fixture is True


def test_server_camera_path_scanner_flags_planted_oracle_reference():
    """Self-test of the server scanner: a planted oracle name inside a camera-path function must be reported."""
    leak = (
        "class Session:\n"
        "    def _process(self, j):\n"
        "        oracle_targets = self.source.load(j)[1]\n"
        "        return self._pipeline.process(oracle_targets)\n"
    )
    tree = ast.parse(leak)
    fn = _functions_by_name(tree)["_process"][0]
    bad = sorted({x for x in _identifiers(fn)
                  for part in x.lower().split("_") for tok in SERVER_FORBIDDEN_IN_CAMERA_PATH
                  if part.startswith(tok)})
    assert "oracle_targets" in bad
