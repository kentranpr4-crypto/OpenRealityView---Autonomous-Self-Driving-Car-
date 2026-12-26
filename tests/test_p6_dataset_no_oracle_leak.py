"""P6 oracle separation: static and runtime checks for the inference path.

Mirrors the rules of ``tests/test_no_oracle_leak.py`` (forbidden modules and names; the scanner is copied,
not imported and modified). The existing leak test is NOT changed.

(a) AST scan of ``datasets/p6_replay.py`` (inference loader), ``datasets/p6_schema.py`` and the
    observation-building functions of ``sim/metadrive_env.py`` (they produce what the policy sees);
(b) a planted leaking module is flagged (self-test of the scanner);
(c) runtime: the P6 inference loader never opens an oracle path while it runs;
(d) a clean interpreter that imports the inference loader loads no oracle or simulator module.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src" / "openrealityview"

#: Inference-side P6 modules that must stay oracle-free.
INFERENCE_FILES = [
    SRC / "datasets" / "p6_replay.py",
    SRC / "datasets" / "p6_schema.py",
]

#: Same forbidden modules as tests/test_no_oracle_leak.py, plus the P6 oracle loader and the simulator package.
FORBIDDEN_MODULES = (
    "openrealityview.datasets.synthetic",
    "openrealityview.datasets.oracle_loader",
    "openrealityview.datasets.oracle_schema",
    "openrealityview.datasets.p6_oracle_loader",
    "openrealityview.datasets.p6_validate",
    "openrealityview.perception.oracle_ablation",
    "openrealityview.server",
    "openrealityview.sim",
    "metadrive",
    "panda3d",
)
#: Identifiers / string literals that name oracle or teacher data (checked outside docstrings).
FORBIDDEN_NAMES = ("target_rgb", "virtual_rgb", "actors", "depth_gt", "semantic_gt", "instance_gt",
                   "targets/", "oracle_loader", "oracle_schema", "datasets.synthetic", "occupancy_teacher",
                   "p6_oracle", "p6_step", "occupancy.npz", "expert", "supervision")

#: Names of the functions in sim/metadrive_env.py that build what the policy observes.
OBSERVATION_FUNCS = ("_observation", "_nav_vector", "_route_waypoints_world", "_ego_pose")
#: Tokens that must not appear in the observation-building code (oracle concepts).
OBS_FORBIDDEN = ("expert", "occupancy", "supervision", "oracle", "target", "actor", "executed", "p6_step",
                 "crash", "route_completion_truth")


def _docstring_ids(tree: ast.AST) -> set:
    doc = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant):
                doc.add(id(body[0].value))
    return doc


def scan_source(text: str, module_name: str) -> list:
    """Violation strings for one module's source (imports, identifiers, attributes, arguments, string literals)."""
    tree = ast.parse(text)
    violations = []
    package = module_name.rsplit(".", 1)[0] if "." in module_name else ""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(FORBIDDEN_MODULES) or alias.name.split(".")[-1] in (
                        "synthetic", "oracle_loader", "oracle_schema", "p6_oracle_loader"):
                    violations.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level:
                parts = package.split(".")
                base = ".".join(parts[: len(parts) - (node.level - 1)]) if node.level > 1 else package
                absmod = f"{base}.{mod}" if mod else base
            else:
                absmod = mod
            for t in [absmod] + [f"{absmod}.{a.name}" for a in node.names]:
                if t.startswith(FORBIDDEN_MODULES) or t.split(".")[-1] in (
                        "synthetic", "oracle_loader", "oracle_schema", "p6_oracle_loader"):
                    violations.append(f"from {absmod} import {', '.join(a.name for a in node.names)}")
                    break
    doc = _docstring_ids(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            hit = [t for t in FORBIDDEN_NAMES if t in node.id.lower()]
            if hit:
                violations.append(f"identifier {node.id!r} contains {hit}")
        elif isinstance(node, ast.Attribute):
            hit = [t for t in FORBIDDEN_NAMES if t in node.attr.lower()]
            if hit:
                violations.append(f"attribute {node.attr!r} contains {hit}")
        elif isinstance(node, ast.arg):
            hit = [t for t in FORBIDDEN_NAMES if t in node.arg.lower()]
            if hit:
                violations.append(f"argument {node.arg!r} contains {hit}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc:
            hit = [t for t in FORBIDDEN_NAMES if t in node.value.lower()]
            if hit:
                violations.append(f"string {node.value!r} contains {hit}")
    return violations


def _function_nodes(tree: ast.AST, names) -> dict:
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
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
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            names.append(sub.value)
    return names


# ------------------------------------------------------------------ (a) static scan

@pytest.mark.parametrize("path", INFERENCE_FILES, ids=lambda p: p.name)
def test_inference_modules_have_no_oracle_references(path: Path):
    text = path.read_text(encoding="utf-8")
    module = "openrealityview." + ".".join(path.relative_to(SRC).with_suffix("").parts)
    assert scan_source(text, module) == []


def test_p6_replay_never_names_the_oracle_directory():
    text = (SRC / "datasets" / "p6_replay.py").read_text(encoding="utf-8")
    assert "targets" not in text.lower(), "p6_replay.py must not name the oracle directory"


def test_observation_building_code_names_no_oracle_concepts():
    path = SRC / "sim" / "metadrive_env.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    funcs = _function_nodes(tree, OBSERVATION_FUNCS)
    assert set(funcs) == set(OBSERVATION_FUNCS), f"observation functions not found: {set(OBSERVATION_FUNCS) - set(funcs)}"
    for name, nodes in funcs.items():
        for fn in nodes:
            bad = sorted({tok for ident in _identifiers(fn) for tok in OBS_FORBIDDEN if tok in ident.lower()})
            assert bad == [], f"{name} references oracle concepts: {bad}"


def test_scanner_flags_a_planted_leak():
    """Self-test: the scanner must report violations on a deliberately leaking module."""
    leak = (
        "from openrealityview.datasets.p6_oracle_loader import load_step_targets\n"
        "from metadrive.envs import MetaDriveEnv\n"
        "def f(frame):\n"
        "    expert_action = frame.nav\n"
        "    path = 'frames/000001/targets/p6_step.json'\n"
        "    return expert_action, path\n"
    )
    v = scan_source(leak, "openrealityview.datasets.leaky")
    assert any("p6_oracle_loader" in x for x in v)
    assert any("metadrive" in x for x in v)
    assert any("expert" in x for x in v)
    assert any("targets/" in x for x in v)


def test_observation_scanner_flags_a_planted_leak():
    leak = (
        "class E:\n"
        "    def _observation(self):\n"
        "        expert_a = self.expert_action()\n"
        "        return expert_a\n"
    )
    fn = _function_nodes(ast.parse(leak), ("_observation",))["_observation"][0]
    bad = sorted({tok for ident in _identifiers(fn) for tok in OBS_FORBIDDEN if tok in ident.lower()})
    assert "expert" in bad


# ------------------------------------------------------------------ (c) runtime guard

def test_runtime_loader_never_touches_oracle_files(tmp_path: Path, monkeypatch):
    import builtins
    import io

    from test_p6_dataset_validate import build_p6_dataset, _scene
    from openrealityview.datasets.p6_replay import P6ReplayLoader

    root = build_p6_dataset(tmp_path / "ds", plan=(("train", 0, 2),))
    attempted = []
    real_open = builtins.open

    def guard(file, *args, **kwargs):
        p = str(file).replace("\\", "/")
        if "/targets/" in p or p.endswith("occupancy.npz") or p.endswith("p6_step.json"):
            attempted.append(p)
            raise PermissionError(f"oracle path opened by camera-only code: {p}")
        return real_open(file, *args, **kwargs)

    import numpy as np

    real_np_load = np.load

    def guard_np_load(file, *args, **kwargs):
        if "targets" in str(file).replace("\\", "/"):
            attempted.append(str(file))
            raise PermissionError(f"oracle path loaded: {file}")
        return real_np_load(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guard)
    monkeypatch.setattr(io, "open", guard)
    monkeypatch.setattr(np, "load", guard_np_load)
    loader = P6ReplayLoader(_scene(root))
    frames = list(loader.frames())
    assert len(frames) == 2
    assert attempted == []


# ------------------------------------------------------------------ (d) clean interpreter

def test_clean_interpreter_loads_no_oracle_or_simulator_module():
    import subprocess
    import sys

    code = (
        "import sys, json\n"
        "sys.path.insert(0, %r)\n"
        "from openrealityview.datasets.p6_replay import P6ReplayLoader\n"
        "from openrealityview.datasets.p6_schema import nav_vector\n"
        "bad = [m for m in sys.modules if m.endswith(('datasets.synthetic', 'datasets.oracle_loader',"
        " 'datasets.oracle_schema', 'datasets.p6_oracle_loader', 'perception.oracle_ablation'))"
        " or m.startswith(('openrealityview.server', 'openrealityview.sim', 'metadrive', 'panda3d'))]\n"
        "print(json.dumps(bad))\n"
    ) % str(SRC.parent)
    res = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout.strip().splitlines()[-1]) == []
