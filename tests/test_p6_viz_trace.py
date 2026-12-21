"""P6 Reality View: the offline trace builder (scripts/p6_make_wm_trace.py) on the real smoke checkpoint and tiny scene.

Uses runs/p6/smoke/wm_cpu_eval/checkpoints/last.pt (label CPU_SMOKE_PLUMBING_ONLY -> NEURAL_UNTRAINED) and
runs/p6/data/tiny/scenes/p6_val_01000 (SIMULATOR_METADRIVE). Skipped if either artifact is absent.

  T1  trace.json schema and labels (view_mode, render/trajectory/data labels, no oracle input);
  T2  per-frame files: candidate ordering, shapes and dtypes of the occupancy, chosen-plan bookkeeping;
  T3  the planner's costs and occupancy are reproduced (verification fields);
  T4  runtime guard: the builder never opens a path under targets/ and never imports the oracle loader;
  T5  the warning flag follows --warn-collision-prob;
  T6  view_mode mapping (NEURAL_PREDICTED only for an explicitly trained label);
  T7  refusals: non-MetaDrive scene, existing trace without --force, bad frame range.
"""

from __future__ import annotations

import builtins
import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
CKPT = REPO / "runs" / "p6" / "smoke" / "wm_cpu_eval" / "checkpoints" / "last.pt"
SCENE = REPO / "runs" / "p6" / "data" / "tiny" / "scenes" / "p6_val_01000"
SCRIPT = REPO / "scripts" / "p6_make_wm_trace.py"

pytestmark = pytest.mark.skipif(not (CKPT.is_file() and SCENE.is_dir()),
                                reason="smoke checkpoint or tiny P6 scene not present")
torch = pytest.importorskip("torch")


def _load_script():
    spec = importlib.util.spec_from_file_location("p6_make_wm_trace", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _build(out: Path, frames: str = "0:3", top_k: int = 4, extra=()):
    mod = _load_script()
    argv = ["--checkpoint", str(CKPT), "--scene", str(SCENE), "--out", str(out), "--frames", frames,
            "--top-k", str(top_k), *extra]
    return mod.main(argv)


@pytest.fixture(scope="module")
def trace_dir(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("wm_trace") / "trace"
    rc = _build(out)
    assert rc == 0
    return out


def _meta(trace: Path) -> dict:
    return json.loads((trace / "trace.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ T1

def test_trace_meta_schema_and_labels(trace_dir):
    meta = _meta(trace_dir)
    assert meta["trace_format"] == "orv-p6-wm-trace-1"
    lab = meta["labels"]
    assert lab["view_mode"] == "NEURAL_UNTRAINED"          # CPU_SMOKE_PLUMBING_ONLY is not a trained label
    assert lab["render_mode"] == "OPEN_LOOP_REPLAY"
    assert lab["trajectory_model"] == "KINEMATIC_APPROX"
    assert lab["data_label"] == "SIMULATOR_METADRIVE"
    assert lab["checkpoint_label"] == "CPU_SMOKE_PLUMBING_ONLY"
    assert lab["oracle_input"].startswith("NONE")
    assert lab["is_synthetic_fixture"] is False
    assert "ORACLE_DEBUG" not in json.dumps(meta)
    ck = meta["checkpoint"]
    assert len(ck["sha256"]) == 64 and ck["mode"] == "wm" and ck["step"] == 40
    assert Path(ck["path"]).resolve() == CKPT.resolve()
    sc = meta["scene"]
    assert sc["scene_id"] == "p6_val_01000" and "metadrive" in sc["generator"].lower()
    assert sc["frame_selection"] == "0:3" and len(sc["frame_ids"]) == 3
    probe = meta["probe"]
    assert (probe["rows"], probe["cols"], probe["cell_m"]) == (60, 40, 1.0)
    assert probe["x_range_m"] == [-30.0, 30.0] and probe["y_range_m"] == [-20.0, 20.0]
    assert meta["planner"]["horizon"] == 10 and abs(meta["planner"]["dt_s"] - 0.2) < 1e-12
    assert meta["planner"]["top_k"] == 4
    assert meta["trajectory_model"]["name"] == "KINEMATIC_APPROX"
    assert len(meta["frames"]) == 3 and [r["index"] for r in meta["frames"]] == [0, 1, 2]


# ------------------------------------------------------------------ T2 / T3

def test_per_frame_files_shapes_and_bookkeeping(trace_dir):
    meta = _meta(trace_dir)
    for row in meta["frames"]:
        fr = json.loads((trace_dir / row["file"]).read_text(encoding="utf-8"))
        assert fr["index"] == row["index"] and fr["frame_id"] == row["frame_id"]
        ca = fr["chosen_action"]
        assert len(ca) == 2 and all(-1.0 <= v <= 1.0 for v in ca)
        best = fr["best_plan"]
        assert np.asarray(best["actions"]).shape == (10, 2)
        assert np.asarray(best["xy"]).shape == (11, 2)
        assert np.allclose(best["actions"][0], ca, atol=1e-6)     # MPC: the chosen action is the first plan step
        costs = [c["total_cost"] for c in fr["candidates"]]
        assert costs == sorted(costs)                             # ascending: rank 1 is the lowest cost
        assert [c["rank"] for c in fr["candidates"]] == list(range(1, len(costs) + 1))
        assert sum(c["is_best"] for c in fr["candidates"]) in (0, 1)
        for c in fr["candidates"]:
            assert set(c["terms"]) == {"collision", "offroad", "progress", "smooth"}
            assert np.asarray(c["xy"]).shape == (11, 2)
            assert len(c["collision_prob"]) == 10 and len(c["offroad_prob"]) == 10
            assert len(c["progress_step"]) == 10
            assert all(0.0 <= p <= 1.0 for p in c["collision_prob"] + c["offroad_prob"])
        v = fr["verification"]
        assert v["planner_top_k_cost_max_abs_diff"] < 1e-4
        assert v["occupancy_equals_planner"] is True
        z = np.load(trace_dir / row["npz"], allow_pickle=False)
        assert z["occ_class"].shape == (10, 60, 40) and z["occ_class"].dtype == np.uint8
        assert z["drivable_q"].shape == (10, 60, 40) and z["drivable_q"].dtype == np.uint8
        assert set(np.unique(z["occ_class"])).issubset({0, 1, 2})
        assert fr["warning"]["threshold"] == 0.5
        assert fr["warning"]["safety_cost_high"] == (fr["warning"]["value"] > 0.5)


def test_summary_reports_planner_agreement(trace_dir):
    s = _meta(trace_dir)["summary"]
    assert s["frames"] == 3
    assert s["max_planner_cost_diff"] < 1e-4
    assert s["occupancy_equals_planner_all"] is True


def test_history_resets_at_the_first_frame_of_a_segment(trace_dir):
    meta = _meta(trace_dir)
    assert meta["frames"][0]["history_reset"] is True
    assert all(r["history_reset"] is False for r in meta["frames"][1:])


# ------------------------------------------------------------------ T4: no oracle input

def test_builder_never_opens_targets_and_never_loads_the_oracle(tmp_path, monkeypatch):
    forbidden_hits: list = []
    real_open = builtins.open

    def guarded_open(file, *args, **kwargs):
        p = str(file).replace("\\", "/")
        if "/targets/" in p or p.endswith("p6_step.json") or p.endswith("occupancy.npz"):
            forbidden_hits.append(p)
            raise PermissionError(f"oracle path opened: {p}")
        return real_open(file, *args, **kwargs)

    real_load = np.load

    def guarded_load(file, *args, **kwargs):
        p = str(file).replace("\\", "/")
        if "/targets/" in p or p.endswith("occupancy.npz"):
            forbidden_hits.append(p)
            raise PermissionError(f"oracle path loaded: {p}")
        return real_load(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(io, "open", guarded_open)
    monkeypatch.setattr(np, "load", guarded_load)
    rc = _build(tmp_path / "guarded", frames="0:2", top_k=3)
    assert rc == 0
    assert forbidden_hits == []


def test_builder_process_loads_no_oracle_or_simulator_module(tmp_path):
    """Clean interpreter: run the builder on two frames and list the forbidden modules that got imported."""
    import subprocess

    code = (
        "import sys, json, importlib.util\n"
        f"spec = importlib.util.spec_from_file_location('b', {str(SCRIPT)!r})\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        f"rc = m.main(['--checkpoint', {str(CKPT)!r}, '--scene', {str(SCENE)!r}, '--out', {str(tmp_path / 'clean')!r},"
        " '--frames', '0:2', '--top-k', '3'])\n"
        "bad = [k for k in sys.modules if k.endswith(('datasets.synthetic', 'datasets.oracle_loader',"
        " 'datasets.oracle_schema', 'datasets.p6_oracle_loader', 'perception.oracle_ablation'))"
        " or k.startswith('openrealityview.sim') or k.startswith('openrealityview.server.session')]\n"
        "print(json.dumps({'rc': rc, 'bad': bad}))\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600, cwd=str(REPO))
    assert res.returncode == 0, res.stderr[-2000:]
    got = json.loads(res.stdout.strip().splitlines()[-1])
    assert got == {"rc": 0, "bad": []}


def test_builder_module_names_no_oracle_loader():
    text = SCRIPT.read_text(encoding="utf-8")
    assert "p6_oracle_loader" not in text and "oracle_loader" not in text
    assert "from openrealityview.sim" not in text and "import openrealityview.sim" not in text


# ------------------------------------------------------------------ T5: warning flag

def test_warning_flag_follows_the_threshold(tmp_path):
    rc = _build(tmp_path / "low", frames="0:1", top_k=3, extra=["--warn-collision-prob", "0.01"])
    assert rc == 0
    m_low = _meta(tmp_path / "low")
    assert m_low["frames"][0]["safety_cost_high"] is True          # smoke P(collision) max ~0.07 > 0.01
    assert m_low["summary"]["frames_with_safety_warning"] == 1
    rc = _build(tmp_path / "high", frames="0:1", top_k=3, extra=["--warn-collision-prob", "0.99"])
    assert rc == 0
    m_high = _meta(tmp_path / "high")
    assert m_high["frames"][0]["safety_cost_high"] is False
    assert m_high["summary"]["frames_with_safety_warning"] == 0


# ------------------------------------------------------------------ T6: label mapping

@pytest.mark.parametrize("label,mode", [
    ("CPU_SMOKE_PLUMBING_ONLY", "NEURAL_UNTRAINED"),
    ("GPU_RUN_APPROVED", "NEURAL_UNTRAINED"),
    ("UNLABELED", "NEURAL_UNTRAINED"),
    ("", "NEURAL_UNTRAINED"),
    ("CPU_TRAINED", "NEURAL_PREDICTED"),
    ("GPU_TRAINED", "NEURAL_PREDICTED"),
])
def test_view_mode_is_predicted_only_for_explicit_trained_labels(label, mode):
    from openrealityview.server.worldmodel_schemas import view_mode_for_label

    got, reason = view_mode_for_label(label)
    assert got == mode and reason


# ------------------------------------------------------------------ T7: refusals

def test_refuses_a_scene_that_is_not_metadrive(tmp_path):
    fake = tmp_path / "scene"
    fake.mkdir()
    (fake / "metadata.json").write_text(json.dumps({"scene_id": "x", "generator": "carla-sim"}), encoding="utf-8")
    mod = _load_script()
    argv = ["--checkpoint", str(CKPT), "--scene", str(fake), "--out", str(tmp_path / "out"), "--frames", "0:1"]
    assert mod.main(argv) == 2
    assert not (tmp_path / "out" / "trace.json").exists()


def test_refuses_to_overwrite_without_force(trace_dir):
    assert _build(trace_dir, frames="0:1") == 2
    meta_before = _meta(trace_dir)
    assert meta_before["summary"]["frames"] == 3  # untouched


def test_refuses_bad_frame_ranges(tmp_path):
    assert _build(tmp_path / "bad", frames="5:2") == 2
    assert _build(tmp_path / "bad2", frames="0:99") == 2
    assert _build(tmp_path / "bad3", frames="x") == 2


def test_refuses_non_cpu_device(tmp_path):
    mod = _load_script()
    argv = ["--checkpoint", str(CKPT), "--scene", str(SCENE), "--out", str(tmp_path / "gpu"), "--device", "cuda"]
    assert mod.main(argv) == 2
    assert not (tmp_path / "gpu" / "trace.json").exists()


# ------------------------------------------------------------------ T6b: GPU run promotion

def _finished_gpu_manifest(**over):
    m = {"label": "GPU_RUN_APPROVED", "status": "DONE", "steps_completed": 20000, "target_steps": 20000,
         "cache_encoder": {"name": "dinov2"}, "train_scenes": [f"p6_train_{i:05d}" for i in range(1000)]}
    m.update(over)
    return m


def test_finished_gpu_run_is_promoted_to_gpu_trained():
    from openrealityview.server.worldmodel_schemas import effective_checkpoint_label, view_mode_for_label

    label, reason = effective_checkpoint_label("GPU_RUN_APPROVED", _finished_gpu_manifest())
    assert label == "GPU_TRAINED" and "20000/20000" in reason
    assert view_mode_for_label(label)[0] == "NEURAL_PREDICTED"


@pytest.mark.parametrize("manifest", [
    None,
    _finished_gpu_manifest(status="RUNNING"),
    _finished_gpu_manifest(steps_completed=1999),
    _finished_gpu_manifest(cache_encoder={"name": "stub"}),
    _finished_gpu_manifest(train_scenes=["p6_train_00000"] * 10),
    _finished_gpu_manifest(label="CPU_SMOKE_PLUMBING_ONLY"),
])
def test_unfinished_or_untrusted_gpu_run_stays_untrained(manifest):
    from openrealityview.server.worldmodel_schemas import effective_checkpoint_label

    label, reason = effective_checkpoint_label("GPU_RUN_APPROVED", manifest)
    assert label == "GPU_RUN_APPROVED" and reason


def test_promotion_only_applies_to_gpu_run_label():
    from openrealityview.server.worldmodel_schemas import effective_checkpoint_label

    assert effective_checkpoint_label("CPU_SMOKE_PLUMBING_ONLY", _finished_gpu_manifest())[0] == \
        "CPU_SMOKE_PLUMBING_ONLY"
