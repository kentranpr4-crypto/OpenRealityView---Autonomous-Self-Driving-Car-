"""P6 Reality View: static checks of the world-model tab (frontend/src/**) and of the built bundle (frontend/dist).

  F1  the WM files call only /api/v1/wm endpoints (never /oracle) and do not import the oracle tab;
  F2  the labels the tab must show are present in the WM source;
  F3  the ORVO occupancy parser in wmTypes.ts reads the same byte offsets as server/worldmodel_schemas.py;
  F4  dashboard.ts wires the tab with minimal edits (import, tab button, container, showTab branch);
  F5  the built bundle (npm run build) exists and contains the WM labels (skipped if dist is not built).
The browser render itself is checked by a headless screenshot, not by this test (see the report).
"""

from __future__ import annotations

import re
import struct
from pathlib import Path

import pytest

from openrealityview.server.worldmodel_schemas import OCC_HEADER_BYTES, OCC_HEADER_FMT

REPO = Path(__file__).resolve().parents[1]
FE = REPO / "frontend"
SRC = FE / "src"
WM_FILES = [SRC / "api" / "wmTypes.ts", SRC / "scene" / "wmOverlay.ts", SRC / "views" / "worldModelTab.ts"]


def _text(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def test_wm_files_use_only_the_wm_api_and_not_the_oracle_tab():
    for p in WM_FILES:
        t = _text(p)
        assert "/oracle" not in t, p
        assert "oracleTab" not in t, p
    tab = _text(SRC / "views" / "worldModelTab.ts")
    assert "/wm/status" in tab and "/wm/frames/" in tab and "occupancy.bin" in tab


def test_required_labels_are_shown_by_the_tab():
    tab = _text(SRC / "views" / "worldModelTab.ts")
    for label in ("NEURAL_UNTRAINED", "NEURAL_PREDICTED", "OPEN_LOOP_REPLAY", "KINEMATIC_APPROX",
                  "SIMULATOR_METADRIVE", "SAFETY COST HIGH"):
        assert label in tab, label


def test_occupancy_parser_offsets_match_the_python_header():
    ts = _text(SRC / "api" / "wmTypes.ts")
    assert f"const OCC_HEADER_BYTES = {OCC_HEADER_BYTES};" in ts
    # Python: "<4sHHHHHBBff8x" -> magic 0-3, u16 version 4, u16 header 6, u16 H 8, u16 rows 10, u16 cols 12,
    # u8 classes 14, u8 reserved 15, f32 cell 16, f32 dt 20.
    assert struct.calcsize(OCC_HEADER_FMT) == OCC_HEADER_BYTES
    for expr in ("getUint16(4, true)", "getUint16(6, true)", "getUint16(8, true)", "getUint16(10, true)",
                 "getUint16(12, true)", "getFloat32(16, true)", "getFloat32(20, true)"):
        assert expr in ts, expr
    assert "getUint8(0)" in ts and "'ORVO'" in ts


def test_dashboard_wiring_is_minimal_and_present():
    dash = _text(SRC / "views" / "dashboard.ts")
    assert "import { WorldModelTab } from './worldModelTab';" in dash
    assert "'demo' | 'oracle' | 'wm'" in dash
    assert "new WorldModelTab(this.r.wmRoot)" in dash
    assert "if (location.hash.startsWith('#wm')) this.showTab('wm');" in dash
    # the existing ORACLE_DEBUG tab keeps its own container and is not referenced by the WM branch
    assert "this.r.oracleRoot!.hidden = tab !== 'oracle';" in dash


def test_no_overlay_or_tab_code_uses_a_network_host_other_than_the_api():
    for p in WM_FILES:
        t = _text(p)
        assert not re.search(r"https?://", t), p


@pytest.mark.skipif(not (FE / "dist" / "index.html").is_file(), reason="frontend/dist not built")
def test_built_bundle_contains_the_world_model_tab():
    index = _text(FE / "dist" / "index.html")
    assets = re.findall(r'assets/(index-[A-Za-z0-9_-]+\.js)', index)
    assert assets, "bundle script not referenced by dist/index.html"
    js = _text(FE / "dist" / "assets" / assets[0])
    for s in ("SAFETY COST HIGH", "OPEN_LOOP_REPLAY", "KINEMATIC_APPROX", "World model (P6)", "ORVO"):
        assert s in js, s
