"""P6 world model: oracle separation (AGENTS.md rule 1) for the world-model inference path.

Extends the scanner logic of tests/test_no_oracle_leak.py (that file is not modified). Inference modules are
encoders, model, heads, planner, bc, tokens, checkpoint. Static checks:
  S1  no import of simulator / oracle / p6 oracle-loader modules anywhere in openrealityview.worldmodel, EXCEPT the
      training-side window dataset ``data.py`` (TRAINING_SIDE_MODULES), which may import ``p6_oracle_loader`` only (the
      P6 contract: the oracle loader is for training and offline evaluation). data.py must not be re-exported from the
      package __init__ (R2);
  S2  no forbidden identifier, attribute, argument, or string literal in the inference modules (docstrings excluded);
  S3  the inference entry points (plan, act, encode, forward of inference modules) take no forbidden field names
      (datasets.schema.FORBIDDEN_INFERENCE_FIELDS, case-insensitive substring match).
Runtime:
  R1  importing the package in a clean interpreter loads none of the forbidden modules.
Planted violations (self-tests of the scanner; nothing planted is left in src):
  P1  a leaking module is flagged; P2  a leaking signature is flagged.
"""

from __future__ import annotations

import ast
import inspect
import json
import subprocess
import sys
from pathlib import Path

import pytest

from openrealityview.datasets.schema import FORBIDDEN_INFERENCE_FIELDS

torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]
WM = REPO / "src" / "openrealityview" / "worldmodel"

INFERENCE_MODULES = sorted(WM / name for name in ("encoders.py", "model.py", "heads.py", "planner.py", "bc.py",
                                                  "tokens.py", "checkpoint.py"))
ALL_WM_MODULES = sorted(WM.glob("*.py"))
#: training-side modules: the only place allowed to import the P6 oracle loader (see data.py docstring)
TRAINING_SIDE_MODULES = (WM / "data.py",)
ORACLE_LOADER = "openrealityview.datasets.p6_oracle_loader"

#: Same families as tests/test_no_oracle_leak.py, plus the P6 simulator and oracle-loader modules.
FORBIDDEN_MODULES = (
    "openrealityview.datasets.synthetic",
    "openrealityview.datasets.oracle_loader",
    "openrealityview.datasets.oracle_schema",
    "openrealityview.datasets.p6_oracle_loader",
    "openrealityview.perception.oracle_ablation",
    "openrealityview.server",
    "openrealityview.sim",
)
FORBIDDEN_LEAF_NAMES = ("synthetic", "oracle_loader", "oracle_schema", "p6_oracle_loader")
FORBIDDEN_NAMES = (
    "target_rgb", "virtual_rgb", "actors", "depth_gt", "semantic_gt", "instance_gt", "targets/",
    "oracle_loader", "oracle_schema", "datasets.synthetic", "occupancy_teacher", "p6_oracle_loader",
    "p6_step", "openrealityview.sim",
)


def _docstring_ids(tree: ast.AST) -> set:
    doc = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant):
                doc.add(id(body[0].value))
    return doc


def scan_imports(text: str, module_name: str, allow_oracle_loader: bool = False) -> list:
    tree = ast.parse(text)
    package = module_name.rsplit(".", 1)[0] if "." in module_name else ""
    out = []

    def _forbidden(name: str) -> bool:
        if allow_oracle_loader and (name == ORACLE_LOADER or name.startswith(ORACLE_LOADER + ".")):
            return False
        return name.startswith(FORBIDDEN_MODULES) or name.split(".")[-1] in FORBIDDEN_LEAF_NAMES

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _forbidden(alias.name):
                    out.append(f"import {alias.name}")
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
                if _forbidden(t):
                    out.append(f"from {absmod} import {', '.join(a.name for a in node.names)}")
                    break
    return out


def scan_names(text: str) -> list:
    tree = ast.parse(text)
    doc = _docstring_ids(tree)
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            hit = [t for t in FORBIDDEN_NAMES if t in node.id.lower()]
            if hit:
                out.append(f"identifier {node.id!r} contains {hit}")
        elif isinstance(node, ast.Attribute):
            hit = [t for t in FORBIDDEN_NAMES if t in node.attr.lower()]
            if hit:
                out.append(f"attribute {node.attr!r} contains {hit}")
        elif isinstance(node, ast.arg):
            hit = [t for t in FORBIDDEN_NAMES if t in node.arg.lower()]
            if hit:
                out.append(f"argument {node.arg!r} contains {hit}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc:
            hit = [t for t in FORBIDDEN_NAMES if t in node.value.lower()]
            if hit:
                out.append(f"string {node.value!r} contains {hit}")
    return out


def forbidden_argument_names(names) -> list:
    bad = []
    for n in names:
        if n == "self":
            continue
        hit = [f for f in FORBIDDEN_INFERENCE_FIELDS if f in n.lower()]
        if hit:
            bad.append((n, hit))
    return bad


# ---------------------------------------------------------------- S1 / S2: static scan

@pytest.mark.parametrize("path", ALL_WM_MODULES, ids=lambda p: p.name)
def test_worldmodel_modules_import_no_simulator_or_oracle(path: Path):
    allow = path in TRAINING_SIDE_MODULES
    assert scan_imports(path.read_text(encoding="utf-8"), f"openrealityview.worldmodel.{path.stem}",
                        allow_oracle_loader=allow) == []


def test_only_the_training_side_module_imports_the_oracle_loader():
    importers = [p.name for p in ALL_WM_MODULES if "p6_oracle_loader" in p.read_text(encoding="utf-8")]
    assert importers == [p.name for p in TRAINING_SIDE_MODULES], importers


def test_training_side_module_is_not_reexported_by_the_package():
    init_text = (WM / "__init__.py").read_text(encoding="utf-8")
    assert "from .data" not in init_text and "import data" not in init_text


@pytest.mark.parametrize("path", INFERENCE_MODULES, ids=lambda p: p.name)
def test_inference_modules_name_no_oracle_or_target_data(path: Path):
    assert scan_names(path.read_text(encoding="utf-8")) == []


# ---------------------------------------------------------------- S3: entry-point signatures

def _entry_points():
    from openrealityview.worldmodel import (
        BCPolicy,
        CEMPlanner,
        CostHeads,
        OccupancyProbe,
        StubEncoder,
        WorldModel,
        WorldModelPlanner,
    )
    from openrealityview.worldmodel.encoders import DinoV2Encoder, VJepa2Encoder

    return {
        "WorldModelPlanner.act": WorldModelPlanner.act,
        "BCPolicy.act": BCPolicy.act,
        "BCPolicy.forward": BCPolicy.forward,
        "CEMPlanner.plan": CEMPlanner.plan,
        "CostHeads.forward": CostHeads.forward,
        "OccupancyProbe.forward": OccupancyProbe.forward,
        "WorldModel.rollout": WorldModel.rollout,
        "WorldModel.predict_next": WorldModel.predict_next,
        "StubEncoder.encode": StubEncoder.encode,
        "DinoV2Encoder.encode": DinoV2Encoder.encode,
        "VJepa2Encoder.encode": VJepa2Encoder.encode,
    }


def test_inference_entry_points_take_no_forbidden_fields():
    for name, fn in _entry_points().items():
        params = list(inspect.signature(fn).parameters)
        assert forbidden_argument_names(params) == [], f"{name} takes forbidden inputs: {params}"


def test_act_signatures_match_the_planner_api_style():
    from openrealityview.worldmodel import BCPolicy, WorldModelPlanner

    assert list(inspect.signature(WorldModelPlanner.act).parameters) == ["self", "obs", "nav"]
    assert list(inspect.signature(BCPolicy.act).parameters) == ["self", "obs", "nav"]


# ---------------------------------------------------------------- self-tests (planted violations)

def test_scanner_flags_a_planted_import_and_name():
    leak = (
        "from openrealityview.sim import MetaDriveSim\n"
        "from ..datasets import p6_oracle_loader\n"
        "def f(frame):\n"
        "    target_rgb = frame.images['front']\n"
        "    path = 'frames/000001/targets/depth/front.npz'\n"
        "    return target_rgb, path\n"
    )
    assert any("openrealityview.sim" in v for v in scan_imports(leak, "openrealityview.worldmodel.leaky"))
    assert any("p6_oracle_loader" in v for v in scan_imports(leak, "openrealityview.worldmodel.leaky"))
    names = scan_names(leak)
    assert any("target_rgb" in v for v in names)
    assert any("targets/" in v for v in names)


def test_scanner_flags_a_planted_leaking_signature():
    def act(self, obs, nav, occupancy=None):  # planted: an oracle-style input
        return obs

    assert forbidden_argument_names(list(inspect.signature(act).parameters)) != []


def test_clean_signature_is_not_flagged():
    def act(self, obs, nav, history=None):
        return obs

    assert forbidden_argument_names(list(inspect.signature(act).parameters)) == []


# ---------------------------------------------------------------- R1: runtime, clean interpreter

def test_package_import_loads_no_simulator_or_oracle_module():
    code = (
        "import sys, json\n"
        f"sys.path.insert(0, {str(REPO / 'src')!r})\n"
        "import openrealityview.worldmodel as wm\n"
        "from openrealityview.worldmodel import load_config, build_planner\n"
        f"cfg = load_config({str(REPO / 'configs' / 'p6_worldmodel.yaml')!r}, 'cpu_smoke')\n"
        "from openrealityview.worldmodel.trainer import WorldModelSystem\n"
        "s = WorldModelSystem(cfg)\n"
        "p = build_planner(cfg, s)\n"
        "bad = [m for m in sys.modules if m.endswith(('datasets.synthetic', 'datasets.oracle_loader',"
        " 'datasets.oracle_schema', 'datasets.p6_oracle_loader', 'perception.oracle_ablation'))"
        " or m.startswith(('openrealityview.server', 'openrealityview.sim'))]\n"
        "print(json.dumps(bad))\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300,
                         env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin"})
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout.strip().splitlines()[-1]) == []
