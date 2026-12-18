"""P6 feature cache: the image path imports only the camera-only dataset reader. Static (AST) and runtime (fresh
interpreter) checks. The oracle loader, simulator and target files must never be touched by the cache script."""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "p6_cache_features.py"
TINY = REPO / "runs" / "p6" / "data" / "tiny"
FORBIDDEN_PREFIXES = ("openrealityview.datasets.p6_oracle_loader", "openrealityview.datasets.oracle",
                      "openrealityview.datasets.synthetic", "openrealityview.sim", "openrealityview.server",
                      "openrealityview.perception.oracle_ablation")


def _imports(tree: ast.AST):
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            out.append(node.module or "")
    return out


def test_cache_script_source_imports_no_oracle_or_simulator_module():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    mods = _imports(tree)
    bad = [m for m in mods if m.startswith(FORBIDDEN_PREFIXES) or "oracle" in m or m.endswith(".sim")]
    assert bad == [], bad
    assert "openrealityview.datasets.p6_replay" in mods  # the image reader it does use


def test_cache_script_string_literals_name_no_target_files():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    doc_ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant):
                doc_ids.add(id(first.value))
    literals = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                and id(n) not in doc_ids]
    assert not [s for s in literals if "targets" in s or "p6_step" in s or "occupancy" in s], literals


@pytest.mark.skipif(not (TINY / "scenes" / "p6_train_00001").is_dir(), reason="runs/p6/data/tiny not present")
def test_running_the_cache_loads_no_oracle_module(tmp_path):
    data = tmp_path / "data"
    shutil.copytree(TINY / "scenes" / "p6_train_00001", data / "scenes" / "p6_train_00001")
    code = (
        "import runpy, sys, json\n"
        f"sys.argv = ['p6_cache_features.py', '--data', {str(data)!r}, '--encoder', 'stub', "
        f"'--out', {str(tmp_path / 'cache')!r}]\n"
        "try:\n"
        f"    runpy.run_path({str(SCRIPT)!r}, run_name='__main__')\n"
        "except SystemExit as e:\n"
        "    rc = e.code\n"
        "else:\n"
        "    rc = 0\n"
        "bad = sorted(m for m in sys.modules if 'oracle' in m or m.startswith('openrealityview.sim')"
        " or m.startswith('openrealityview.server') or 'synthetic' in m)\n"
        "print(json.dumps({'rc': rc, 'bad': bad}))\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600,
                         cwd=str(REPO), env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin",
                                             "HOME": str(tmp_path)})
    assert res.returncode == 0, res.stderr[-2000:]
    report = json.loads(res.stdout.strip().splitlines()[-1])
    assert report == {"rc": 0, "bad": []}
