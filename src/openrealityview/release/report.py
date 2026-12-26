"""P3-G2 REPORT.md renderer. Formatting only: every number comes from the record built by ``release.evaluate``.

Record keys (all optional except ``label``, ``status``, ``run_dir``)::

    label, device, run_id, run_dir, mode, report_kind (FINAL | PARTIAL | REFUSED), status, status_reason,
    generated_utc, trainer {...}, hashes {...}, final {...} | None, comparison {...} | None,
    reproduction {...} | None, latency {...}, vram {...}, training {...}, train_loss {...}, history [...],
    failure_analysis {...} | None, figures {name: status}, not_measured [...], warnings [...]

Labels: ``CPU_MINI_DEV_ONLY`` gets a title that cannot be mistaken for a GPU result and states that no model-quality
claim is made. The two mask tables are rendered separately and each one names its mask.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional

__all__ = ["render", "write_report", "HEADS_TRUTH", "CAVEATS", "MASK_DESCRIPTIONS"]

MINI = "CPU_MINI_DEV_ONLY"

MASK_DESCRIPTIONS = {
    "observable": ("observable (ground-FOV loss mask, calibration only). This is the mask of the trainer's selection, "
                   "early stopping and loss. It is NOT the reference protocol cell set."),
    "eval_cells": ("eval_cells (reference protocol 5.2 cells = candidate visibility & ~unknown, from the camera-geometry "
                   "reference artifacts). Used ONLY for the final comparison with the reference."),
}

HEADS_TRUTH = [
    ("drivable (row 0 of the 1x1 head)", "drivable teacher, |d| <= 9 m (vehicle footprints included)",
     "TRAINED", "weight 1.0, masked BCE on the observable mask"),
    ("dynamic occupancy (row 1)", "occupancy class 2 (dynamic actor footprints)", "TRAINED",
     "weight 1.0, BCE with pos_weight 4.0 (prior-matched value 127 train / 146 val; kept, pre-registered)"),
    ("semantic occupancy (rows 2-9, 8 classes)", "none (no semantic BEV target)", "NOT TRAINED",
     "zero gradient by design; not reported"),
    ("uncertainty (row 10)", "none in the pilot", "NOT TRAINED", "weight 0; not reported"),
    ("depth distribution (48 bins, softmax over neck channels 64..111)", "none (depth_ce weight 0)",
     "NOT SUPERVISED", "rows receive gradient only through the BEV losses; no depth metric is reported"),
    ("independent supervised depth head", "-", "DOES NOT EXIST", "depth is not a supervised output of this model"),
]

CAVEATS = [
    "Data is PROCEDURAL_SYNTHETIC_OPENREALITYVIEW (procedural generator). No CARLA, nuScenes, Waymo or real-camera claim.",
    "Validation is p3_val only: 6 scenes, 102 scored frames (frame_index 3..19), one road-family set. A bootstrap over "
    "six scene clusters has low power (protocol section 10); a null verdict is the expected common outcome.",
    "Depth is NOT supervised (depth_ce weight 0). Depth metrics are NOT_APPLICABLE; they are not a result of this run.",
    "The drivable label is geometric (|d| <= 9 m). It includes vehicle footprints: 98.4 % of observable vehicle cells "
    "are labelled drivable, and 2.5 % of drivable cells lie under vehicles (audit, docs/P3_G2_MODEL_AUDIT.md section 4).",
    "The dynamic pos_weight is the pre-registered 4.0. The prior-matched value (127 train, 146 val) was not used.",
    "Selection and early stopping use the observable mask. The final reference comparison uses the reference eval_cells. "
    "The two tables are separate and their numbers must not be compared as if they were one metric.",
    "Semantic and uncertainty rows are not trained and are not reported.",
    "The holdout (p3_holdout) and p26_test were never read by this evaluation.",
    "Latency and VRAM are measured only on the device named in this report. No CUDA numerics are verified here.",
]


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _f(v: Any, nd: int = 4) -> str:
    if v is None:
        return "NOT_MEASURED"
    if isinstance(v, str):
        return v
    if _is_num(v):
        if math.isnan(float(v)):
            return "NOT_COMPUTABLE (NaN)"
        return f"{float(v):.{nd}f}"
    return str(v)


def _ep(v: Any) -> str:
    return str(int(v)) if _is_num(v) and not math.isnan(float(v)) else str(v)


def _pct(v: Any) -> str:
    if not _is_num(v) or math.isnan(float(v)):
        return _f(v)
    return f"{100.0 * float(v):.2f} %"


def _stop_text(sr: Any) -> str:
    if not sr:
        return "none"
    return (f"{sr.get('file')}: exit {sr.get('exit_code')}, reason {sr.get('reason')}, step {sr.get('step')}, "
            f"last checkpoint {sr.get('last_checkpoint')}")


def _md_table(header: List[str], rows: List[List[Any]]) -> List[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return out


def _banner_block(rec: Mapping[str, Any]) -> List[str]:
    label = rec.get("label", "UNKNOWN")
    if label == MINI:
        return [
            "# CPU_MINI_DEV_ONLY: developer evaluation, NOT A GPU RESULT, NO MODEL-QUALITY CLAIM",
            "",
            "> **CPU_MINI_DEV_ONLY.** This run used the developer mode (`--mode cpu-mini`, CPU, tiny caps: 2 training scenes, "
            "1 validation scene, 3 frames per scene, 2 epochs, 72x128 images). It exercises the code paths only. It is not a "
            "GPU result and it supports no model-quality claim.",
            "",
        ]
    return [f"# {label}: P3 post-training report", ""]


def _status_block(rec: Mapping[str, Any]) -> List[str]:
    tr = rec.get("trainer") or {}
    rows = [
        ["label", rec.get("label")],
        ["device", rec.get("device")],
        ["run id", rec.get("run_id")],
        ["run directory", rec.get("run_dir")],
        ["report kind", rec.get("report_kind")],
        ["status", rec.get("status")],
        ["status reason", rec.get("status_reason")],
        ["trainer status", f"{tr.get('status')} (exit {tr.get('exit_code')}, stop: {tr.get('stop_reason')})"],
        ["trainer global step", tr.get("global_step")],
        ["trainer best epoch (0-based) / best val IoU", f"{tr.get('best_epoch')} / {_f(tr.get('best_value'))}"],
        ["smoke verdict", tr.get("smoke_verdict")],
        ["trainer stop record", _stop_text(tr.get("stop_record"))],
        ["generated (UTC)", rec.get("generated_utc")],
    ]
    out = ["## 1. Status", ""]
    out += _md_table(["item", "value"], rows)
    if rec.get("report_kind") == "PARTIAL":
        out += ["", "**PARTIAL: best checkpoint not evaluated.** The numbers below come from the trainer's own logs only "
                "(loss and validation rows recorded during training). No final evaluation of checkpoints/best.pt was run."]
    elif rec.get("report_kind") == "REFUSED":
        out += ["", f"**EVALUATION REFUSED OR STOPPED: {rec.get('status_reason', '')}.** No final metric below is a "
                "result of this stage. The tables show what the logs contain, if anything."]
    out.append("")
    return out


def _hash_block(rec: Mapping[str, Any]) -> List[str]:
    h = rec.get("hashes") or {}
    rows = [[k, v] for k, v in h.items()]
    out = ["## 2. Provenance and hashes", ""]
    out += _md_table(["item", "value"], rows) if rows else ["(no hashes recorded)"]
    out.append("")
    return out


def _heads_block() -> List[str]:
    out = ["## 3. Heads and targets (what the model was trained on)", ""]
    out += _md_table(["head", "target", "status", "note"], [list(r) for r in HEADS_TRUTH])
    out += ["", "**Depth is NOT supervised in this run** (depth_ce weight 0; no independent depth head). Depth metrics are "
            "NOT_APPLICABLE for this model and are not reported as results.", ""]
    return out


def _mask_rows(t: Mapping[str, Any]) -> List[List[Any]]:
    return [
        ["drivable IoU, frame mean (primary for the reference rule)", _f(t.get("drv_iou_frame_mean"))],
        ["drivable IoU, pooled", _f(t.get("drv_iou_pooled"))],
        ["drivable precision / recall, pooled", f"{_f(t.get('drv_precision_pooled'))} / {_f(t.get('drv_recall_pooled'))}"],
        ["dynamic IoU, frame mean", _f(t.get("dyn_iou_frame_mean"))],
        ["dynamic IoU, pooled", _f(t.get("dyn_iou_pooled"))],
        ["dynamic precision / recall, pooled", f"{_f(t.get('dyn_precision_pooled'))} / {_f(t.get('dyn_recall_pooled'))}"],
        ["dynamic detection recall / precision within 16 m (one-to-one, 4 m)",
         f"{_f(t.get('det16_recall'))} / {_f(t.get('det16_precision'))}"],
        ["frames", t.get("n_frames")],
        ["frames with undefined drivable IoU (union 0, excluded from the mean)", t.get("n_frames_drv_iou_nan")],
    ]


def _results_blocks(rec: Mapping[str, Any]) -> List[str]:
    fin = rec.get("final")
    out = ["## 4. Validation results (p3_val, 2 masks, two separate tables)", ""]
    if not fin:
        out += ["NOT_EVALUATED: " + str(rec.get("status_reason", "no final evaluation ran")), ""]
        return out
    out += [f"Validation loss, mean over the scored frames (training objective, observable mask): "
            f"**{_f(fin.get('val_loss_mean'))}**. Depth: NOT_APPLICABLE (not supervised).", ""]
    out += ["### 4a. Selection mask: observable", "", MASK_DESCRIPTIONS["observable"], ""]
    obs = (fin.get("masks") or {}).get("observable") or {}
    out += _md_table(["metric", "value"], _mask_rows(obs)) if obs else ["NOT_MEASURED"]
    out.append("")
    out += ["### 4b. Reference cells: eval_cells", "", MASK_DESCRIPTIONS["eval_cells"], ""]
    ev = (fin.get("masks") or {}).get("eval_cells") or {}
    if ev.get("status") and "drv_iou_frame_mean" not in ev:
        out += [f"**{ev.get('status')}**: {ev.get('reason', '')}", ""]
    else:
        out += _md_table(["metric", "value"], _mask_rows(ev)) if ev else ["NOT_MEASURED"]
        if ev.get("subset_note"):
            out += ["", ev["subset_note"]]
        out.append("")
    out += ["### 4c. Confusion (counts and row-normalised), per mask", ""]
    for mk in ("observable", "eval_cells"):
        m = (fin.get("masks") or {}).get(mk) or {}
        conf = m.get("confusion")
        if not conf:
            out += [f"{mk}: NOT_COMPUTABLE ({m.get('reason', 'not computed')})", ""]
            continue
        for layer in ("drivable", "dynamic"):
            c = conf.get(layer) or {}
            cnt = c.get("counts")
            nrm = c.get("normalized")
            if not cnt:
                continue
            rows = [["GT 0", f"TN {cnt[0][0]} / {_f(nrm[0][0])}", f"FP {cnt[0][1]} / {_f(nrm[0][1])}"],
                    ["GT 1", f"FN {cnt[1][0]} / {_f(nrm[1][0])}", f"TP {cnt[1][1]} / {_f(nrm[1][1])}"]]
            out += [f"{mk} / {layer} (cells {c.get('cells')}, predicted positive fraction "
                    f"{_pct(c.get('pred_positive_fraction'))}, GT positive rate {_pct(c.get('gt_positive_rate'))})", ""]
            out += _md_table(["GT \\ pred", "pred 0", "pred 1"], rows)
            out.append("")
    return out


def _comparison_block(rec: Mapping[str, Any]) -> List[str]:
    comp = rec.get("comparison")
    out = ["## 5. Reference comparison (camera-geometry reference, same frames and same eval_cells)", ""]
    if not comp:
        out += ["NOT_RUN: no comparison was attempted (no final evaluation).", ""]
        return out
    out += [f"Status: **{comp.get('status')}**. {comp.get('reason', '')}", ""]
    if comp.get("status") != "COMPUTED":
        out += ["No BEATS / WORSE verdict is drawn: the comparison did not run on identical frames and masks.", ""]
        return out
    p = comp.get("primary") or {}
    out += _md_table(
        ["endpoint (primary)", "learned - reference (point)", "95 % CI (paired cluster bootstrap)", "verdict"],
        [["drv_iou_frame_mean", _f(p.get("point_diff")),
          f"[{_f(p.get('ci_low'))}, {_f(p.get('ci_high'))}]", f"**{p.get('verdict')}**"]])
    out += ["", f"Frames compared: {p.get('n_frames')} over {p.get('n_scenes')} scenes; resamples "
            f"{p.get('n_resamples')}, seed {p.get('seed')}; masks: {p.get('masks_checked', 'checked')}.", ""]
    out += [f"Learned drivable IoU frame mean {_f(comp.get('learned_drv_frame_mean'))}; reference "
            f"{_f(comp.get('reference_drv_frame_mean'))}.", ""]
    sec = comp.get("secondary") or {}
    if sec:
        rows = [[k, _f(v.get("point_diff")), f"[{_f(v.get('ci_low'))}, {_f(v.get('ci_high'))}]", v.get("verdict")]
                for k, v in sec.items()]
        out += ["Secondary endpoints (exploratory, not corrected for multiplicity):", ""]
        out += _md_table(["endpoint", "learned - reference", "95 % CI", "verdict"], rows)
        out.append("")
    ps = comp.get("per_scene") or {}
    if ps:
        rows = [[sc, _f(v.get("learned")), _f(v.get("reference")), _f(v.get("diff"))] for sc, v in ps.items()]
        out += ["Per scene (drivable IoU frame mean):", ""]
        out += _md_table(["scene", "learned", "reference", "difference"], rows)
        out.append("")
    out += ["Verdict rule (protocol 3.2): BEATS_BASELINE only if the CI lower bound of (learned - reference) > 0; "
            "WORSE_THAN_BASELINE only if the CI upper bound < 0; otherwise NO_SIGNIFICANT_DIFFERENCE; NOT_COMPUTABLE "
            "is not a pass.", ""]
    return out


def _repro_block(rec: Mapping[str, Any]) -> List[str]:
    rp = rec.get("reproduction")
    out = ["## 6. Reproduction check (re-evaluated best.pt vs the trainer's recorded best epoch)", ""]
    if not rp:
        out += ["NOT_RUN.", ""]
        return out
    rows = []
    for k, v in rp.items():
        if k in ("tolerance", "abs_difference_drv_iou") and _is_num(v):
            rows.append([k, f"{float(v):.3e}"])
        else:
            rows.append([k, _f(v) if _is_num(v) or v is None else v])
    out += _md_table(["item", "value"], rows)
    out.append("")
    return out


def _run_block(rec: Mapping[str, Any]) -> List[str]:
    lat = rec.get("latency") or {}
    vram = rec.get("vram") or {}
    tr = rec.get("training") or {}
    tl = rec.get("train_loss") or {}
    out = ["## 7. Inference latency, memory, training duration, train loss", ""]
    out += ["### Inference latency (model forward only, device-synchronised)", ""]
    out += _md_table(["item", "value"], [
        ["device", lat.get("device", "NOT_MEASURED")],
        ["frames timed", lat.get("n")],
        ["warm-up forwards (not timed)", lat.get("warmup")],
        ["median per frame (ms)", _f(lat.get("median_ms"), 2)],
        ["p90 per frame (ms)", _f(lat.get("p90_ms"), 2)],
    ])
    out += ["", "### Memory", ""]
    out += _md_table(["item", "value"], [
        ["evaluation peak allocated (GB)", _f(vram.get("eval_max_allocated_gb"))],
        ["evaluation peak reserved (GB)", _f(vram.get("eval_max_reserved_gb"))],
        ["train-loop peak reserved over steps (GB, from train_log)", _f(vram.get("train_max_reserved_gb"))],
        ["smoke-measured VRAM (GB, smoke/SMOKE_RESULT.json)", _f(vram.get("smoke_max_reserved_gb"))],
        ["status", vram.get("status", "NOT_MEASURED")],
    ])
    out += ["", "### Training duration (budget/ledger.json, closed segments)", ""]
    out += _md_table(["item", "value"], [
        ["smoke (s)", _f(tr.get("smoke_s"), 1)],
        ["train segments (s, sum)", _f(tr.get("train_s"), 1)],
        ["evaluate segments before this report (s)", _f(tr.get("evaluate_prior_s"), 1)],
        ["ledger spent, closed segments (s)", _f(tr.get("spent_s"), 1)],
        ["effective cap (s)", _f(tr.get("cap_s"), 1)],
        ["ledger status", tr.get("ledger_status")],
        ["trainer elapsed at last logged step (s)", _f(tr.get("trainer_elapsed_s"), 1)],
    ])
    out += ["", "### Train loss (metrics/train.csv)", ""]
    if not tl.get("n_steps"):
        out += ["NOT_MEASURED: no training steps recorded.", ""]
    else:
        out += _md_table(["item", "value"], [
            ["optimizer steps logged", tl.get("n_steps")],
            ["first step loss_total", _f(tl.get("first_step_loss"))],
            ["last step loss_total", _f(tl.get("last_step_loss"))],
            ["last epoch mean loss_total", _f(tl.get("last_epoch_mean"))],
            ["last epoch mean drivable_bce / dynamic_bce",
             f"{_f(tl.get('last_epoch_drivable_bce'))} / {_f(tl.get('last_epoch_dynamic_bce'))}"],
        ])
        out.append("")
    return out


def _history_block(rec: Mapping[str, Any]) -> List[str]:
    hist = rec.get("history") or []
    out = ["## 8. Validation history (trainer, metrics/validation.csv, selection mask)", ""]
    if not hist:
        out += ["NOT_MEASURED: no validation epochs recorded.", ""]
        return out
    rows = []
    for h in hist:
        rows.append([_ep(h.get("epoch")), _f(h.get("val_loss")), _f(h.get("drv_iou_frame_mean")),
                     _f(h.get("dyn_iou_frame_mean")), "best" if h.get("best") else ""])
    out += _md_table(["epoch (0-based)", "val loss", "drv IoU frame mean", "dyn IoU frame mean", ""], rows)
    out.append("")
    return out


def _failure_block(rec: Mapping[str, Any]) -> List[str]:
    fa = rec.get("failure_analysis")
    if not fa:
        return []
    out = ["## 9. FAILURE ANALYSIS (drivable IoU is zero or undefined)", "",
           "**NO SUCCESS CLAIM.** The drivable IoU on at least one mask is 0 or NaN. The analysis below describes the "
           "model's output; it is not a result.", ""]
    out += _md_table(["quantity", "value"], [[k, v] for k, v in (fa.get("summary") or {}).items()])
    out.append("")
    hist = fa.get("histogram") or []
    if hist:
        out += ["Drivable probability histogram over the observable cells (10 bins on [0, 1]):", ""]
        out += _md_table(["bin", "count", "fraction"], [[b["bin"], b["count"], _f(b["fraction"])] for b in hist])
        out.append("")
    lt = fa.get("loss_trend") or []
    if lt:
        out += ["Loss trend (validation loss per epoch):", ""]
        out += _md_table(["epoch", "val loss"], [[_ep(r["epoch"]), _f(r["val_loss"])] for r in lt])
        out.append("")
    for line in fa.get("notes", []):
        out.append(f"- {line}")
    out.append("")
    return out


def _figures_block(rec: Mapping[str, Any]) -> List[str]:
    figs = rec.get("figures") or {}
    out = ["## 10. Figures (PIL, no matplotlib)", ""]
    if not figs:
        out += ["NOT_MEASURED: no figure written.", ""]
        return out
    out += _md_table(["file (figures/)", "status"], [[k, v] for k, v in figs.items()])
    out.append("")
    return out


def _caveat_block(rec: Mapping[str, Any]) -> List[str]:
    out = ["## 11. Caveats", ""]
    out += [f"- {c}" for c in CAVEATS]
    out.append("")
    nm = rec.get("not_measured") or []
    out += ["## 12. NOT_MEASURED and NOT_APPLICABLE items", ""]
    out += [f"- {x}" for x in nm] if nm else ["- none recorded"]
    out.append("")
    warn = rec.get("warnings") or []
    if warn:
        out += ["## 13. Warnings", ""] + [f"- {w}" for w in warn] + [""]
    return out


def render(rec: Mapping[str, Any]) -> str:
    """The full REPORT.md text for a record. Deterministic for a given record."""
    out: List[str] = []
    out += _banner_block(rec)
    out += _status_block(rec)
    out += _hash_block(rec)
    out += _heads_block()
    out += _results_blocks(rec)
    out += _comparison_block(rec)
    out += _repro_block(rec)
    out += _run_block(rec)
    out += _history_block(rec)
    out += _failure_block(rec)
    out += _figures_block(rec)
    out += _caveat_block(rec)
    return "\n".join(out).rstrip() + "\n"


def write_report(path, rec: Mapping[str, Any]) -> str:
    """Write REPORT.md atomically (temporary file + os.replace). Returns the text written."""
    import os
    from pathlib import Path

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = render(rec)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)
    return text
