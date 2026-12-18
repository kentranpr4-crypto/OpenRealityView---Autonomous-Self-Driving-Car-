"""P3-G2 evaluate stage: openrealityview.release.evaluate, report and figures.

CPU only (CUDA_VISIBLE_DEVICES must be empty for the run), no network, no matplotlib, no GPU.
Groups:
  * no-torch and CLI contract (exit codes, label/device resolution, report-only without torch)
  * figures are valid PNG files drawn with PIL; report text carries the label and the statements the protocol needs
  * failure analysis on zero IoU; never clobber a completed final evaluation
  * reference comparison on the REAL reference artifacts: identical frames -> computed; subset -> refused;
    tampered targets -> refused with integrity failure (synthetic predictions, real targets)
  * end-to-end CPU_MINI_DEV_ONLY: real cpu-mini train, then the evaluate stage THROUGH THE ORCHESTRATOR; the holdout
    and p26_test are never opened (spy); refusals for a tampered or missing best.pt
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
# repo layout: configs/p3_full.yaml; release layout: config/p3_full.yaml (Lead P3-G2 integration fix)
FULL = next(p for p in (REPO / "configs" / "p3_full.yaml", REPO / "config" / "p3_full.yaml") if p.exists())
PILOT = REPO / "configs" / "p3_pilot.yaml"
SCENES = REPO / "runs" / "p3g0" / "scenes"
SPLITS = REPO / "runs" / "p3g0" / "splits"
REF_DIR = REPO / "runs" / "p3g2" / "geometric_reference"
REF_FILES = ("runs/p3g2/geometric_reference/per_frame.json", "runs/p3g2/geometric_reference/masks.npz",
             "runs/p3g2/geometric_reference/REFERENCE_METRICS.json")

from openrealityview.release import evaluate as E  # noqa: E402
from openrealityview.release import figures as FG  # noqa: E402
from openrealityview.release import reference as REF  # noqa: E402
from openrealityview.release import report as RP  # noqa: E402
from openrealityview.training.p3_release_run import TRAIN_CSV_HEADER, VAL_CSV_HEADER  # noqa: E402

MINI = "CPU_MINI_DEV_ONLY"
FULLLABEL = "GPU_FULL"


# ============================================================================================== helpers

def _sha(p: Path) -> str:
    import hashlib

    return hashlib.sha256(p.read_bytes()).hexdigest()


def _csv(path: Path, header, rows) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=header, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _synthetic_interrupted_run(base: Path, label: str = MINI, name: str = "cpu-mini_syn") -> Path:
    """A run directory as the orchestrator leaves it after SIGTERM (exit 10): logs and CSVs, no evaluation."""
    d = base / name
    (d / "metrics").mkdir(parents=True)
    (d / "budget").mkdir()
    (d / "status.json").write_text(json.dumps({
        "label": label, "status": "INTERRUPTED", "exit_code": 10, "stop_reason": "SIGTERM honoured at step 3",
        "global_step": 3, "epoch": 1, "best_value": 0.1, "best_epoch": 0, "run_id": name}), encoding="utf-8")
    (d / "manifest.json").write_text(json.dumps({
        "status": "INTERRUPTED", "stop_reason": "SIGTERM honoured at step 3",
        "stage_history": [{"stage": "train-finished", "status": "INTERRUPTED", "exit_code": 10}]}), encoding="utf-8")
    trows = [{"label": label, "device": "cpu", "epoch": 0, "step": s, "cursor": s, "lr": 3e-4,
              "loss_total": 1.5 - 0.05 * s, "drivable_bce": 0.7, "dynamic_bce": 0.8, "grad_norm": 1.0,
              "micro_batches": 1, "mask_fraction": 0.9, "observable_fraction": 0.9, "step_wall_s": 0.1,
              "elapsed_s": 0.1 * s} for s in (1, 2, 3)]
    _csv(d / "metrics" / "train.csv", TRAIN_CSV_HEADER, trows)
    _csv(d / "metrics" / "validation.csv", VAL_CSV_HEADER, [
        {"label": label, "device": "cpu", "epoch": 0, "val_loss": 1.45, "drv_iou_frame_mean": 0.2,
         "drv_iou_pooled": 0.2, "dyn_iou_frame_mean": 0.01, "dyn_iou_pooled": 0.01, "n_frames": 3, "best": 1}])
    (d / "budget" / "ledger.json").write_text(json.dumps({
        "status": "OK", "cap": {"effective_s": 1800.0}, "segments": [
            {"kind": "smoke", "status": "CLOSED", "elapsed_s": 4.0, "outcome": "SMOKE_PASSED exit 0"},
            {"kind": "train", "status": "CLOSED", "elapsed_s": 3.0, "outcome": "INTERRUPTED exit 10"}]}), encoding="utf-8")
    return d


def _labelled_record(label: str, **over) -> dict:
    rec = {"label": label, "device": "cpu" if label == MINI else "cuda", "run_id": "x", "run_dir": "/tmp/x",
           "mode": "cpu-mini" if label == MINI else "full", "report_kind": "PARTIAL", "status": "PARTIAL",
           "status_reason": "test", "generated_utc": "2026-01-01T00:00:00Z",
           "trainer": {"status": "COMPLETED", "exit_code": 0, "stop_reason": "max_steps", "global_step": 4,
                       "best_value": 0.0, "best_epoch": 1, "smoke_verdict": "PASS"},
           "hashes": {"config sha256 (file)": "a" * 64}, "final": None, "comparison": None, "reproduction": None,
           "latency": {"device": "cpu", "n": 0}, "vram": {"status": "NOT_MEASURED"}, "training": {},
           "train_loss": {}, "history": [], "failure_analysis": None, "figures": {}, "not_measured": ["x"],
           "warnings": []}
    rec.update(over)
    return rec


def _record_for_tables(records_count: int = 3, p_value: float = 0.0, seed: int = 0):
    """Synthetic per-frame records for E._mask_table / E._confusion (no torch, no data)."""
    rng = np.random.default_rng(seed)
    shape = (240, 160)
    recs = []
    for i in range(records_count):
        t = rng.random(shape) > 0.56
        dyn_t = (rng.random(shape) > 0.99)
        obs = np.ones(shape, dtype=bool)
        ev = rng.random(shape) > 0.2
        ev[0, 0] = True
        recs.append({"scene_id": "p3_val_4201", "frame_index": 3 + i, "scene_dir": Path("/nowhere"), "idx": i,
                     "drv": np.full(shape, p_value, dtype=np.float32),
                     "dyn": np.full(shape, 0.1, dtype=np.float32), "drv_t": t.astype(np.float32),
                     "dyn_t": dyn_t.astype(np.float32), "obs": obs, "ev": ev, "actors": [], "loss": 1.0,
                     "latency_ms": 10.0})
    return recs


# ============================================================================================== no torch, CLI contract

def test_release_modules_import_without_torch_or_matplotlib():
    code = ("import sys\n"
            "import openrealityview.release.evaluate, openrealityview.release.report, openrealityview.release.figures\n"
            "print('TORCH' if 'torch' in sys.modules else 'NOTORCH')\n"
            "print('MPL' if 'matplotlib' in sys.modules else 'NOMPL')\n")
    env = {**os.environ, "PYTHONPATH": str(SRC), "CUDA_VISIBLE_DEVICES": ""}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(REPO),
                         timeout=300)
    assert out.returncode == 0, out.stderr
    assert "NOTORCH" in out.stdout and "NOMPL" in out.stdout


def test_exit_code_table_is_complete_and_documented():
    import re

    assert sorted(E.EXIT_CODES) == list(range(8))
    doc = E.__doc__ or ""
    for code in range(8):
        assert re.search(rf"^\s+{code}\s", doc, re.M), f"exit code {code} is not in the module docstring"
    assert E.EXIT_REFERENCE == 4 and E.EXIT_NO_CUDA == 5 and E.EXIT_OOM == 6 and E.EXIT_NONFINITE == 7


def test_missing_run_dir_is_usage_exit_2(tmp_path):
    assert E.main(["--run-dir", str(tmp_path / "nope"), "--label", MINI, "--report-only"]) == 2


def test_label_device_and_directory_mismatches_are_usage_errors(tmp_path):
    d = _synthetic_interrupted_run(tmp_path, label=MINI)
    # the label must match the cpu-mini directory and the device of the label
    assert E.main(["--run-dir", str(d), "--label", FULLLABEL, "--report-only"]) == 2          # GPU label, mini dir
    assert E.main(["--run-dir", str(d), "--label", MINI, "--device", "cuda", "--report-only"]) == 2
    g = _synthetic_interrupted_run(tmp_path, label=FULLLABEL, name="gpu_run")
    assert E.main(["--run-dir", str(g), "--label", MINI, "--report-only"]) == 2               # mini label, GPU dir
    assert E.main(["--run-dir", str(d), "--label", "PRODUCTION", "--report-only"]) == 2
    # the run's own status label must agree with the label asked for
    assert E.main(["--run-dir", str(g), "--label", FULLLABEL, "--device", "cpu", "--report-only"]) == 2


def test_gpu_label_with_hidden_gpu_is_exit_5_before_any_checkpoint_check(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    g = _synthetic_interrupted_run(tmp_path, label=FULLLABEL, name="gpu_hidden")
    (g / "checkpoints").mkdir()        # a checkpoint is not needed for the refusal; the device check comes first
    assert E.main(["--run-dir", str(g), "--root", str(tmp_path), "--label", FULLLABEL, "--device", "cuda"]) == 5
    text = (g / "REPORT.md").read_text(encoding="utf-8")
    assert "REFUSED" in text and "CUDA_VISIBLE_DEVICES is empty" in text


def test_report_only_builds_partial_report_and_curves_without_torch(tmp_path):
    d = _synthetic_interrupted_run(tmp_path)
    code = ("import sys\n"
            "from openrealityview.release import evaluate as E\n"
            f"rc = E.main(['--run-dir', {str(d)!r}, '--root', {str(tmp_path)!r}, '--label', {MINI!r}, '--report-only'])\n"
            "print('RC', rc)\n"
            "print('TORCH' if 'torch' in sys.modules else 'NOTORCH')\n")
    env = {**os.environ, "PYTHONPATH": str(SRC), "CUDA_VISIBLE_DEVICES": ""}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(REPO),
                         timeout=300)
    assert out.returncode == 0, out.stderr
    assert "RC 0" in out.stdout and "NOTORCH" in out.stdout, out.stdout
    text = (d / "REPORT.md").read_text(encoding="utf-8")
    assert "PARTIAL" in text and "best checkpoint not evaluated" in text
    assert "CPU_MINI_DEV_ONLY" in text and "NOT A GPU RESULT" in text
    assert (d / "figures" / "loss_curve.png").is_file() and (d / "figures" / "iou_curve.png").is_file()
    assert not (d / "figures" / "predictions.png").exists(), "no model inference: no predictions figure"
    fv = json.loads((d / "metrics" / "final_validation.json").read_text(encoding="utf-8"))
    assert fv["status"] == "NOT_EVALUATED" and fv["label"] == MINI


def test_report_only_never_overwrites_a_completed_final_evaluation(tmp_path):
    d = _synthetic_interrupted_run(tmp_path)
    final = d / "metrics" / "final_validation.json"
    final.write_text(json.dumps({"schema": E.SCHEMA_FINAL, "label": MINI, "status": "EVALUATED"}), encoding="utf-8")
    before = _sha(final)
    assert E.main(["--run-dir", str(d), "--root", str(tmp_path), "--label", MINI, "--report-only"]) == 0
    assert _sha(final) == before, "a completed final result must not be replaced by a partial one"
    assert (d / "REPORT_ATTEMPT_PARTIAL.md").is_file()
    assert not (d / "REPORT.md").exists(), "the partial attempt goes to a side file"


# ============================================================================================== figures

def _is_png(path: Path) -> Image.Image:
    assert path.is_file(), path
    im = Image.open(path)
    assert im.format == "PNG"
    im.load()
    assert im.size[0] > 50 and im.size[1] > 50
    return im


def test_figures_are_png_drawn_with_pil_and_carry_the_label(tmp_path):
    steps = [(float(s), 1.5 - 0.1 * s) for s in range(1, 6)]
    FG.loss_curve(tmp_path / "loss_curve.png", step_points=steps, val_points=[(3.0, 1.4)], banner=FG.banner_text(MINI))
    FG.iou_curve(tmp_path / "iou_curve.png", epochs=[0, 1, 2], drv=[0.1, 0.2, float("nan")], dyn=[0.0, 0.0, 0.0],
                 best_epoch=1.0, banner=FG.banner_text(FULLLABEL))
    rng = np.random.default_rng(1)
    gt = rng.random((240, 160)) > 0.5
    lay = {"name": "drivable", "gt": gt, "learned": gt, "reference": None, "valid": gt | True,
           "reference_note": "absent in this test"}
    FG.predictions(tmp_path / "predictions.png", blocks=[{"title": "t", "layers": [lay]}], banner=FG.banner_text(MINI))
    tab = {"normalized": [[0.9, 0.1], [0.2, 0.8]], "counts": [[9, 1], [2, 8]]}
    FG.confusion_matrix(tmp_path / "confusion_matrix.png",
                        tables={"observable": {"drivable": tab, "dynamic": {"status": "NOT_COMPUTABLE", "reason": "x"}},
                                "eval_cells": {"drivable": tab, "dynamic": tab}}, banner=FG.banner_text(MINI))
    for name in ("loss_curve.png", "iou_curve.png", "predictions.png", "confusion_matrix.png"):
        im = _is_png(tmp_path / name)
        assert im.mode == "RGB"
    empty = FG.loss_curve(tmp_path / "empty_loss.png", step_points=[], val_points=[], banner=FG.banner_text(MINI))
    assert Path(empty).is_file() and _is_png(tmp_path / "empty_loss.png")


def test_matplotlib_is_not_a_dependency_of_the_figures():
    src = (SRC / "openrealityview" / "release" / "figures.py").read_text(encoding="utf-8")
    imports = [ln.strip() for ln in src.splitlines() if ln.startswith(("import ", "from "))]
    assert not any("matplotlib" in ln for ln in imports), imports


# ============================================================================================== report text

def test_mini_report_is_unmistakable_and_gpu_report_is_not_labelled_mini():
    mini = RP.render(_labelled_record(MINI))
    assert mini.splitlines()[0].startswith("# CPU_MINI_DEV_ONLY")
    assert "NOT A GPU RESULT" in mini and "NO MODEL-QUALITY CLAIM" in mini
    gpu = RP.render(_labelled_record(FULLLABEL))
    assert "NOT A GPU RESULT" not in gpu and "CPU_MINI_DEV_ONLY" not in gpu
    assert gpu.splitlines()[0].startswith("# GPU_FULL")


def test_report_states_depth_heads_and_both_masks_separately():
    final = {"val_loss_mean": 1.0, "depth": {"status": "NOT_APPLICABLE"},
             "masks": {"observable": {"n_frames": 3, "drv_iou_frame_mean": 0.5},
                       "eval_cells": {"status": "NOT_COMPUTABLE", "reason": "frame set differs"}}}
    text = RP.render(_labelled_record(MINI, final=final))
    assert "Depth is NOT supervised" in text and "Depth: NOT_APPLICABLE" in text
    assert "4a. Selection mask: observable" in text and "4b. Reference cells: eval_cells" in text
    assert "drivable (row 0" in text and "semantic occupancy (rows 2-9" in text
    assert "98.4 %" in text and "pos_weight 4.0" in text
    assert "holdout (p3_holdout) and p26_test were never read" in text


def test_failure_analysis_path_on_zero_iou_states_no_success_claim():
    recs = _record_for_tables(3, p_value=0.3)           # every drivable probability below 0.5: IoU 0
    rec = _labelled_record(MINI, _logs={"val_rows": [{"epoch": 0, "val_loss": 1.4}]})
    from openrealityview.training.p3_eval import frame_metrics

    rows = [frame_metrics({"drivable_prob": r["drv"], "dynamic_prob": r["dyn"]},
                          {"drivable": r["drv_t"], "dynamic": r["dyn_t"], "actors": []}, {"observable": r["obs"]},
                          {"split": "p3_val", "scene_id": r["scene_id"], "frame_index": r["frame_index"],
                           "bev_spec": {"x_min": -30.0, "x_max": 30.0, "y_min": -20.0, "y_max": 20.0,
                                        "resolution": 0.25}, "temporal_frames": 4}) for r in recs]
    conf = E._confusion(recs, "obs")
    table = E._mask_table(rows, conf)
    assert table["drv_iou_frame_mean"] == 0.0
    assert E._iou_failed(table, {"status": "NOT_COMPUTABLE", "reason": "x"})
    fa = E._failure_analysis(recs, table, {"status": "NOT_COMPUTABLE", "reason": "x"}, rec)
    rec.update(status="EVALUATED_FAILURE_ANALYSIS", report_kind="FINAL", failure_analysis=fa,
               final={"val_loss_mean": 1.0, "masks": {"observable": table, "eval_cells": {"status": "NOT_COMPUTABLE",
                                                                                          "reason": "x"}}})
    text = RP.render(rec)
    assert "FAILURE ANALYSIS" in text and "NO SUCCESS CLAIM" in text
    assert "predicted drivable positive fraction" in text
    assert "Drivable probability histogram" in text
    # a successful drivable IoU does not trigger the failure analysis
    good = _record_for_tables(3, p_value=1.0)
    rows_ok = [frame_metrics({"drivable_prob": r["drv"], "dynamic_prob": r["dyn"]},
                             {"drivable": r["drv_t"], "dynamic": r["dyn_t"], "actors": []}, {"observable": r["obs"]},
                             {"split": "p3_val", "scene_id": r["scene_id"], "frame_index": r["frame_index"],
                              "bev_spec": {"x_min": -30.0, "x_max": 30.0, "y_min": -20.0, "y_max": 20.0,
                                           "resolution": 0.25}, "temporal_frames": 4}) for r in good]
    ok_table = E._mask_table(rows_ok, E._confusion(good, "obs"))
    assert not E._iou_failed(ok_table, {"status": "NOT_COMPUTABLE", "reason": "x"})


def test_refused_report_says_so_and_has_no_final_numbers(tmp_path):
    d = _synthetic_interrupted_run(tmp_path, name="cpu-mini_refused")
    rec = _labelled_record(MINI, report_kind="REFUSED", status="REFUSED", status_reason="checkpoint integrity")
    text = RP.render(rec)
    assert "EVALUATION REFUSED OR STOPPED" in text and "NOT_EVALUATED" in text


# ============================================================================================== reference on real artifacts

def _real_targets_for_reference():
    """Oracle targets of the 102 scored p3_val frames through the trainer's own code path (no images, no model)."""
    import yaml

    from openrealityview.datasets.p3_splits import load_p3_manifest
    from openrealityview.training.data import BevSceneSource
    from openrealityview.training.p3_data import VAL_SPLIT, open_split

    man = load_p3_manifest(SPLITS / "P3_SPLIT_MANIFEST.json")
    dirs = open_split(man, *VAL_SPLIT, root=REPO)
    cfg = yaml.safe_load(PILOT.read_text(encoding="utf-8"))
    out = {}
    for d in dirs:
        src = BevSceneSource(d, cfg)
        sid = src.reader.metadata.scene_id
        for idx in src.sample_indices():
            fid = src.frame_id(idx)
            tg = src._targets(fid)
            actors = src.p3_targets(idx, actors=True)["actors"]
            out[(sid, int(fid))] = {"drivable": np.asarray(tg["drivable"], dtype=np.float32),
                                    "dynamic": np.asarray(tg["dynamic"], dtype=np.float32), "actors": actors}
    return out


@pytest.fixture(scope="module")
def real_ref_and_targets():
    ref = REF.load_reference(REF_DIR)
    targets = _real_targets_for_reference()
    return ref, targets


def _records_from(ref, targets, drv_fn, keys=None):
    recs, keys_out = [], []
    for k in (keys if keys is not None else ref.keys):
        t = targets[k]
        drv = drv_fn(t["drivable"])
        recs.append({"drv": drv.astype(np.float32), "dyn": np.zeros_like(t["dynamic"], dtype=np.float32),
                     "drv_t": t["drivable"], "dyn_t": t["dynamic"], "actors": t["actors"]})
        keys_out.append(k)
    return recs, keys_out


@pytest.mark.requires_p3_data
@pytest.mark.requires_local_artifacts(*REF_FILES)
def test_reference_comparison_computed_on_identical_frames_with_real_artifacts(real_ref_and_targets):
    ref, targets = real_ref_and_targets
    assert len(ref.keys) == 102
    rec_perfect, keys = _records_from(ref, targets, lambda d: d.copy())
    comp = E._comparison(ref, None, "IDENTICAL", rec_perfect, keys, "CPU_MINI_DEV_ONLY", False)
    assert comp["status"] == "COMPUTED", comp
    assert comp["primary"]["n_frames"] == 102 and comp["primary"]["n_resamples"] == 2000
    assert comp["primary"]["seed"] == 2026 and comp["primary"]["verdict"] == "BEATS_BASELINE"
    assert comp["primary"]["ci_low"] > 0.0
    # an all-background predictor scores IoU 0 on every frame: clearly WORSE than the reference
    rec_zero, keys = _records_from(ref, targets, lambda d: np.zeros_like(d))
    comp0 = E._comparison(ref, None, "IDENTICAL", rec_zero, keys, "CPU_MINI_DEV_ONLY", False)
    assert comp0["status"] == "COMPUTED" and comp0["primary"]["verdict"] == "WORSE_THAN_BASELINE"
    assert comp0["learned_drv_frame_mean"] == 0.0


@pytest.mark.requires_p3_data
@pytest.mark.requires_local_artifacts(*REF_FILES)
def test_reference_comparison_refused_on_a_different_frame_set(real_ref_and_targets):
    ref, targets = real_ref_and_targets
    subset = ref.keys[:3]                       # the cpu-mini situation: 3 of the 102 reference frames
    recs, keys = _records_from(ref, targets, lambda d: d.copy(), keys=subset)
    comp = E._comparison(ref, None, "SUBSET", recs, keys, "CPU_MINI_DEV_ONLY", False)
    assert comp["status"] == "REFUSED" and "frame sets differ" in comp["reason"]
    assert "primary" not in comp, "no statistic may be produced for different frames"


@pytest.mark.requires_p3_data
@pytest.mark.requires_local_artifacts(*REF_FILES)
def test_reference_comparison_refused_when_the_targets_differ_from_the_reference(real_ref_and_targets):
    ref, targets = real_ref_and_targets
    recs, keys = _records_from(ref, targets, lambda d: d.copy())
    flipped = recs[7]["drv_t"].copy()
    flipped[0, 0] = 1.0 - flipped[0, 0]         # one GT cell changed: the gt digest no longer matches
    recs[7]["drv_t"] = flipped
    comp = E._comparison(ref, None, "IDENTICAL", recs, keys, "CPU_MINI_DEV_ONLY", False)
    assert comp["status"] == "REFUSED" and comp.get("integrity_failed") is True


def test_missing_reference_is_refused_and_flagged(tmp_path):
    comp = E._comparison(None, "reference artifact missing", "NO_REFERENCE", [], [], MINI, True)
    assert comp["status"] == "REFUSED" and comp["integrity_failed"] is True


# ============================================================================================== end to end (cpu-mini)

def _make_staging_root(root: Path) -> Path:
    (root / "config").mkdir(parents=True)
    (root / "manifests").mkdir()
    (root / "data").mkdir()
    cfg = root / "config" / "p3_full.yaml"
    cfg.write_text(FULL.read_text(encoding="utf-8"), encoding="utf-8")
    for f in ("P3_SPLIT_MANIFEST.json", "P3_SPLIT_MANIFEST.sha256", "P3_DATA_LOCK_RECORD.json"):
        shutil.copy(SPLITS / f, root / "manifests" / f)
    shutil.copy(SCENES / "DATA_LOCK.sha256", root / "manifests" / "DATA_LOCK.sha256")
    (root / "data" / "train").symlink_to(SCENES / "train")
    (root / "data" / "val").symlink_to(SCENES / "val")
    (root / "manifests" / "geometric_reference").symlink_to(REF_DIR)
    return cfg


@pytest.fixture
def staged(tmp_path, monkeypatch):
    if not (SCENES / "train").is_dir() or not (SCENES / "val").is_dir():
        pytest.skip("P3 scenes absent")
    root = tmp_path / "release"
    cfg = _make_staging_root(root)
    token = secrets.token_urlsafe(24)
    approval = tmp_path / "approval" / "gpu_approval.json"
    approval.parent.mkdir(parents=True, exist_ok=True)
    approval.write_text(json.dumps({"token": token, "scope": "train_bev", "config_sha256": _sha(cfg),
                                    "max_gpu_hours": 0.5}), encoding="utf-8")
    monkeypatch.setenv("ORV_GPU_APPROVAL_FILE", str(approval))
    monkeypatch.setenv("ORV_GPU_APPROVAL_TOKEN", token)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv("ORV_DEV_BUDGET_CAP_S", raising=False)
    return {"root": root, "cfg": cfg, "token": token, "tmp": tmp_path}


@pytest.fixture
def split_spy(monkeypatch):
    """Records every split the data layer is asked to open (open_split and the policy check)."""
    from openrealityview.training import p3_data as PD

    calls = []
    real_open = PD.open_split
    real_check = PD.assert_split_allowed

    def open_spy(manifest, split, purpose, **kw):
        calls.append((split, purpose))
        return real_open(manifest, split, purpose, **kw)

    def check_spy(manifest, split, purpose, token=None):
        calls.append((split, purpose))
        return real_check(manifest, split, purpose, token)

    monkeypatch.setattr(PD, "open_split", open_spy)
    monkeypatch.setattr(PD, "assert_split_allowed", check_spy)
    return calls


def _no_token_in_outputs(run_dir: Path, token: str) -> None:
    for p in run_dir.rglob("*"):
        if p.is_file() and p.suffix not in (".pt",) and p.name != "config.yaml":
            assert token not in p.read_text(encoding="utf-8", errors="ignore"), f"token leaked into {p}"


@pytest.mark.requires_p3_data
@pytest.mark.requires_local_artifacts(*REF_FILES)
def test_e2e_cpu_mini_train_then_evaluate_through_the_orchestrator(staged, split_spy, tmp_path):
    from openrealityview.training import p3_release_run as R

    base = ["--config", str(staged["cfg"]), "--root", str(staged["root"]), "--mode", "cpu-mini", "--approve-gpu"]
    assert R.main(["train", *base, "--run-id", "ev1"]) == 0
    run = staged["root"] / "outputs" / "cpu-mini_ev1"
    assert (run / "checkpoints" / "best.pt").is_file()

    split_spy.clear()
    rc = R.main(["evaluate", *base, "--run-id", "ev1"])
    assert rc == 0, "the orchestrator maps the evaluate return code (0 = report written)"

    # the holdout and p26_test were never opened by the evaluate stage
    assert split_spy, "the evaluation must open the validation split"
    assert {s for s, _ in split_spy} == {"p3_val"} and {p for _, p in split_spy} == {"val"}

    # the orchestrator opened and closed the evaluate ledger segment (this module never writes the ledger)
    led = json.loads((run / "budget" / "ledger.json").read_text(encoding="utf-8"))
    assert [s["kind"] for s in led["segments"]] == ["train", "evaluate"]
    assert led["segments"][-1]["status"] == "CLOSED"

    # labels propagate: every JSON artefact that carries a label says CPU_MINI_DEV_ONLY
    final = json.loads((run / "metrics" / "final_validation.json").read_text(encoding="utf-8"))
    assert final["label"] == MINI and final["status"] in ("EVALUATED", "EVALUATED_FAILURE_ANALYSIS")
    assert final["n_frames"] == 3 and final["split"] == "p3_val"
    assert final["depth"]["status"] == "NOT_APPLICABLE"
    per = json.loads((run / "metrics" / "per_scene.json").read_text(encoding="utf-8"))
    assert per["label"] == MINI and "selection_epoch_per_scene_trainer" in per
    rec = json.loads((run / "metrics" / "evaluate_record.json").read_text(encoding="utf-8"))
    assert rec["label"] == MINI and rec["comparison_status"] == "REFUSED"
    refcmp = json.loads((run / "metrics" / "reference_comparison.json").read_text(encoding="utf-8"))
    assert refcmp["comparison"]["status"] == "REFUSED" and "primary" not in refcmp["comparison"]
    assert refcmp["label"] == MINI
    assert rec["latency"]["device"].startswith("cpu") and rec["vram"]["status"] == "NOT_MEASURED"

    # the trainer's recorded best epoch is reproduced by the re-evaluation (same frames, same observable mask)
    assert rec["reproduction"]["status"] == "MATCH", rec["reproduction"]

    # two separate mask tables; the reference cells are computed only on the 3 evaluated frames and labelled as a subset
    assert set(final["masks"]) == {"observable", "eval_cells"}
    assert final["masks"]["eval_cells"]["n_frames"] == 3
    assert "SUBSET" in final["masks"]["eval_cells"]["subset_note"]

    # the comparison with the reference is REFUSED (the frame sets differ) and no verdict is produced
    comp = json.loads((run / "metrics" / "evaluate_record.json").read_text(encoding="utf-8"))["comparison_status"]
    assert comp == "REFUSED"

    # the report: label in the title, both mask tables, depth statement, comparison refusal, no GPU wording
    text = (run / "REPORT.md").read_text(encoding="utf-8")
    assert text.splitlines()[0].startswith("# CPU_MINI_DEV_ONLY") and "NOT A GPU RESULT" in text
    assert "4a. Selection mask" in text and "4b. Reference cells" in text
    assert "Status: **REFUSED**" in text and "frame sets differ" in text
    assert "GPU_FULL" not in text
    assert "PARTIAL" not in text.split("## 1. Status")[1].split("## 2.")[0]

    # figures: valid PNG files, drawn with PIL, with the mini label banner (the banner is part of the image)
    for name in ("loss_curve.png", "iou_curve.png", "predictions.png", "confusion_matrix.png"):
        im = Image.open(run / "figures" / name)
        assert im.format == "PNG"
        im.load()
    # the reference re-run of the three frames reproduces the artifacts (the panel is from the causal re-run)
    assert rec["reference_rerun"]["ok"] is True
    assert "reproduces the artifacts" in rec["figures"]["predictions.png"]

    # NOT_MEASURED items are named, and the approval token is nowhere in the run directory
    assert "CUDA peak VRAM: NOT_MEASURED" in text
    _no_token_in_outputs(run, staged["token"])

    # IoU-dependent consistency: a zero drivable IoU must come with the failure analysis, and the converse
    iou = final["masks"]["observable"]["drv_iou_frame_mean"]
    expect_failure = iou is None or not np.isfinite(iou) or iou <= 0.0
    assert expect_failure == (final["status"] == "EVALUATED_FAILURE_ANALYSIS")
    if expect_failure:
        assert "NO SUCCESS CLAIM" in text and "FAILURE ANALYSIS" in text

    # the same outputs are produced by the module entry point when called directly (no second ledger segment)
    rc2 = E.main(["--run-dir", str(run), "--config", str(staged["cfg"]), "--root", str(staged["root"]),
                  "--device", "cpu", "--label", MINI, "--run-id", "ev1"])
    assert rc2 == 0
    assert json.loads((run / "budget" / "ledger.json").read_text())["segments"][-1]["kind"] == "evaluate"


@pytest.mark.requires_p3_data
@pytest.mark.requires_local_artifacts(*REF_FILES)
def test_e2e_tampered_or_missing_checkpoint_is_refused_and_leaves_a_report(staged, tmp_path):
    from openrealityview.training import p3_release_run as R

    base = ["--config", str(staged["cfg"]), "--root", str(staged["root"]), "--mode", "cpu-mini", "--approve-gpu"]
    assert R.main(["train", *base, "--run-id", "tp1"]) == 0
    src = staged["root"] / "outputs" / "cpu-mini_tp1"
    # copy without the data: the run directory holds logs, checkpoints and smoke files only
    tampered = staged["root"] / "outputs" / "cpu-mini_tp1_tamper"
    shutil.copytree(src, tampered)
    with (tampered / "checkpoints" / "best.pt").open("ab") as fh:
        fh.write(b"tamper")                                # bytes no longer match the sidecar
    rc = E.main(["--run-dir", str(tampered), "--config", str(staged["cfg"]), "--root", str(staged["root"]),
                 "--device", "cpu", "--label", MINI, "--run-id", "tp1_tamper"])
    assert rc == 3
    assert "checkpoint integrity" in (tampered / "REPORT.md").read_text(encoding="utf-8")
    assert not (tampered / "metrics" / "final_validation.json").exists()

    missing = staged["root"] / "outputs" / "cpu-mini_tp1_missing"
    shutil.copytree(src, missing)
    (missing / "checkpoints" / "best.pt").unlink()
    rc2 = E.main(["--run-dir", str(missing), "--config", str(staged["cfg"]), "--root", str(staged["root"]),
                  "--device", "cpu", "--label", MINI, "--run-id", "tp1_missing"])
    assert rc2 == 3
    text = (missing / "REPORT.md").read_text(encoding="utf-8")
    assert "best checkpoint not evaluated" in text and "PARTIAL" in text


# ============================================================================================== P3-G2-FIX D2: CUDA gate

def _gpu_run_with_approval(tmp_path, monkeypatch, *, with_file: bool, with_env_token: bool):
    """Synthetic GPU_FULL run + a config and an approval file in tmp_path; returns (run_dir, cfg_path, token)."""
    import secrets as _secrets

    root = tmp_path / "rel"
    (root / "config").mkdir(parents=True)
    cfg = root / "config" / "p3_full.yaml"
    cfg.write_text(FULL.read_text(encoding="utf-8"), encoding="utf-8")
    token = _secrets.token_urlsafe(24)
    approval = tmp_path / "approval" / "gpu_approval.json"
    if with_file:
        approval.parent.mkdir(parents=True, exist_ok=True)
        approval.write_text(json.dumps({"token": token, "scope": "train_bev", "config_sha256": _sha(cfg),
                                        "max_gpu_hours": 0.5}), encoding="utf-8")
    monkeypatch.setenv("ORV_GPU_APPROVAL_FILE", str(approval))
    if with_env_token:
        monkeypatch.setenv("ORV_GPU_APPROVAL_TOKEN", token)
    else:
        monkeypatch.delenv("ORV_GPU_APPROVAL_TOKEN", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")          # visible, so the hidden-GPU check does not decide first
    g = _synthetic_interrupted_run(tmp_path, label=FULLLABEL, name="gpu_gate")
    (g / "checkpoints").mkdir()
    (g / "checkpoints" / "best.pt").write_bytes(b"not a checkpoint: must never be read before the gate")
    return g, cfg, token


def test_direct_cuda_evaluation_without_approval_is_refused_before_any_cuda_call(tmp_path, monkeypatch):
    """D2: `evaluate --device cuda` (not report-only) needs the trainer's approval. Refused with exit 3 and a REFUSED
    report; torch's CUDA query is never reached (it would raise here)."""
    import torch

    g, cfg, _ = _gpu_run_with_approval(tmp_path, monkeypatch, with_file=False, with_env_token=False)

    def boom():
        raise AssertionError("CUDA was queried before the approval gate")

    monkeypatch.setattr(torch.cuda, "is_available", boom)
    rc = E.main(["--run-dir", str(g), "--config", str(cfg), "--root", str(tmp_path / "rel"), "--label", FULLLABEL,
                 "--device", "cuda", "--approve-gpu"])
    assert rc == 3
    text = (g / "REPORT.md").read_text(encoding="utf-8")
    assert "REFUSED_NO_APPROVAL" in text and "approval file not found" in text
    assert not (g / "metrics" / "final_validation.json").exists()


def test_direct_cuda_evaluation_without_the_approve_flag_is_refused_even_with_a_valid_approval(tmp_path, monkeypatch):
    import torch

    g, cfg, _ = _gpu_run_with_approval(tmp_path, monkeypatch, with_file=True, with_env_token=True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: (_ for _ in ()).throw(AssertionError("CUDA queried")))
    rc = E.main(["--run-dir", str(g), "--config", str(cfg), "--root", str(tmp_path / "rel"), "--label", FULLLABEL,
                 "--device", "cuda"])
    assert rc == 3
    assert "CLI flag" in (g / "REPORT.md").read_text(encoding="utf-8")


def test_direct_cuda_evaluation_with_a_token_missing_from_the_env_is_refused(tmp_path, monkeypatch):
    g, cfg, _ = _gpu_run_with_approval(tmp_path, monkeypatch, with_file=True, with_env_token=False)
    rc = E.main(["--run-dir", str(g), "--config", str(cfg), "--root", str(tmp_path / "rel"), "--label", FULLLABEL,
                 "--device", "cuda", "--approve-gpu"])
    assert rc == 3
    assert "ORV_GPU_APPROVAL_TOKEN is not set" in (g / "REPORT.md").read_text(encoding="utf-8")


def test_direct_cuda_evaluation_passes_the_gate_then_hits_the_cuda_check(tmp_path, monkeypatch):
    """With the approval (file, env token, flag) the gate passes; the next refusal is the device check (no fallback)."""
    import torch

    g, cfg, _ = _gpu_run_with_approval(tmp_path, monkeypatch, with_file=True, with_env_token=True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    rc = E.main(["--run-dir", str(g), "--config", str(cfg), "--root", str(tmp_path / "rel"), "--label", FULLLABEL,
                 "--device", "cuda", "--approve-gpu"])
    assert rc == 5
    assert "refusing to fall back to CPU" in (g / "REPORT.md").read_text(encoding="utf-8")


def test_cpu_developer_evaluation_needs_the_mini_label_and_runs_no_gpu(tmp_path, monkeypatch):
    """D2 (decision): the CPU path is only the CPU_MINI_DEV_ONLY developer label; GPU_FULL cannot run on cpu."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    g = _synthetic_interrupted_run(tmp_path, label=FULLLABEL, name="gpu_on_cpu")
    assert E.main(["--run-dir", str(g), "--label", FULLLABEL, "--device", "cpu", "--report-only"]) == 2
