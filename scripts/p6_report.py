"""P6 results report: H1-H4 verdicts and the data-scaling curve from a finished, locally evaluated run.

    .venv/bin/python scripts/p6_report.py RUN_DIR          # after scripts/p6_eval_local.sh RUN_DIR

Reads RUN_DIR/eval/<group>/episodes/*.json (closed loop), RUN_DIR/train_*/metrics.jsonl (H3) and
RUN_DIR/offline/probe/probe_eval.json (H4). Writes RUN_DIR/report.json and RUN_DIR/REPORT.md.

Rules (docs/P6_SPEC.md section 2):
* H1: per map seed, each method's metric is averaged over its training seeds (eval groups s0, s1, s2); the paired
  bootstrap over map seeds of WM - BC must give a collision CI entirely below 0 and a route-completion CI whose lower
  bound is above -0.05. Each training seed is also reported on its own.
* H2: same WM checkpoint (seed 0), no-safety - full: collision CI entirely above 0.
* H3: SIGReg (train_wm_main) keeps val z_mean_std >= 0.5 and effective rank >= 25 % of its step-0 value at the last
  evaluation; "none" (train_wm_none) ends with z_mean_std < 0.1.
* H4: copied from scripts/p6_probe_eval.py.
A verdict is SUPPORTED, NOT_SUPPORTED or NOT_RUN (inputs missing). Nothing is inferred from missing data.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from openrealityview.closed_loop.metrics import (  # noqa: E402
    bootstrap_ci,
    paired_bootstrap_diff,
    summarize_policy,
    valid_episodes,
)

SEED_GROUPS = ("s0", "s1", "s2")
SUBSET_GROUPS = (("sub100", 100), ("sub300", 300))
RC_MARGIN = -0.05
METRICS = ("collision", "offroad", "success", "route_completion")


def load_episodes(group_dir: Path) -> List[dict]:
    eps = []
    for f in sorted((group_dir / "episodes").glob("*.json")):
        try:
            eps.append(json.loads(f.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    return eps


def by_policy(eps: List[dict], policy: str, split: str = "test_heldout") -> Dict[int, dict]:
    """Valid episodes of one policy on one split, keyed by map seed."""
    return {int(e["seed"]): e for e in valid_episodes(eps) if e.get("policy") == policy and e.get("split") == split}


def _num(e: Mapping, m: str) -> float:
    return float(e[m])


def seed_means(groups: List[Dict[int, dict]], metric: str) -> Dict[int, float]:
    """Per map seed, the mean over the groups (training seeds) that have that map seed; only seeds present in all."""
    common = set.intersection(*(set(g) for g in groups)) if groups else set()
    return {s: float(np.mean([_num(g[s], metric) for g in groups])) for s in sorted(common)}


def paired(a: Dict[int, float], b: Dict[int, float]) -> dict:
    seeds = sorted(set(a) & set(b))
    res = paired_bootstrap_diff([a[s] for s in seeds], [b[s] for s in seeds])
    return {"diff": res["estimate"], "ci_lo": res["ci_lo"], "ci_hi": res["ci_hi"], "n_pairs": len(seeds)}


def h1(eval_dir: Path) -> dict:
    bc_groups, wm_groups, per_seed = [], [], {}
    for g in SEED_GROUPS:
        d = eval_dir / g
        if not d.is_dir():
            continue
        eps = load_episodes(d)
        bc, wm = by_policy(eps, "bc"), by_policy(eps, "wm")
        if not bc or not wm:
            continue
        bc_groups.append(bc)
        wm_groups.append(wm)
        per_seed[g] = {m: paired({s: _num(e, m) for s, e in bc.items()}, {s: _num(e, m) for s, e in wm.items()})
                       for m in METRICS}
    if not bc_groups:
        return {"verdict": "NOT_RUN", "reason": "no eval group with both BC and WM episodes"}
    pooled = {m: paired(seed_means(bc_groups, m), seed_means(wm_groups, m)) for m in METRICS}
    col, rc = pooled["collision"], pooled["route_completion"]
    ok = (col["ci_hi"] is not None and col["ci_hi"] < 0.0 and rc["ci_lo"] is not None and rc["ci_lo"] > RC_MARGIN)
    return {"verdict": "SUPPORTED" if ok else "NOT_SUPPORTED", "training_seeds": len(bc_groups),
            "rule": "WM - BC, per-map-seed mean over training seeds: collision CI hi < 0 and route_completion CI lo > "
                    f"{RC_MARGIN}", "pooled": pooled, "per_training_seed": per_seed,
            "complete": len(bc_groups) == len(SEED_GROUPS)}


def h2(eval_dir: Path) -> dict:
    full_d, off_d = eval_dir / "s0", eval_dir / "wm_nosafety_s0"
    if not (full_d.is_dir() and off_d.is_dir()):
        return {"verdict": "NOT_RUN", "reason": "eval/s0 or eval/wm_nosafety_s0 missing"}
    full, off = by_policy(load_episodes(full_d), "wm"), by_policy(load_episodes(off_d), "wm")
    if not full or not off:
        return {"verdict": "NOT_RUN", "reason": "no WM episodes in one of the groups"}
    res = {m: paired({s: _num(e, m) for s, e in full.items()}, {s: _num(e, m) for s, e in off.items()})
           for m in METRICS}
    ok = res["collision"]["ci_lo"] is not None and res["collision"]["ci_lo"] > 0.0
    return {"verdict": "SUPPORTED" if ok else "NOT_SUPPORTED", "rule": "no-safety - full: collision CI lo > 0",
            "diff": res}


def _val_rows(path: Path) -> List[dict]:
    rows = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("val_z_mean_std") is not None:
            rows.append(r)
    return rows


def h3(run: Path) -> dict:
    main, none = _val_rows(run / "train_wm_main" / "metrics.jsonl"), _val_rows(run / "train_wm_none" / "metrics.jsonl")
    if not main or not none:
        return {"verdict": "NOT_RUN", "reason": "val rows missing for train_wm_main or train_wm_none"}
    m0, m1, n1 = main[0], main[-1], none[-1]
    erank0, erank1 = m0.get("val_z_effective_rank"), m1.get("val_z_effective_rank")
    sig_ok = (m1["val_z_mean_std"] >= 0.5 and erank0 and erank1 is not None and erank1 >= 0.25 * erank0)
    none_collapsed = n1["val_z_mean_std"] < 0.1
    return {"verdict": "SUPPORTED" if (sig_ok and none_collapsed) else "NOT_SUPPORTED",
            "rule": "SIGReg: z_mean_std >= 0.5 and erank >= 0.25 x step-0 erank; none: z_mean_std < 0.1 (last val)",
            "sigreg": {"z_mean_std": m1["val_z_mean_std"], "erank": erank1, "erank_step0": erank0,
                       "step": m1.get("step")},
            "none": {"z_mean_std": n1["val_z_mean_std"], "erank": n1.get("val_z_effective_rank"), "step": n1.get("step")}}


def h4(run: Path) -> dict:
    p = run / "offline" / "probe" / "probe_eval.json"
    if not p.is_file():
        return {"verdict": "NOT_RUN", "reason": f"{p} missing"}
    return dict(json.loads(p.read_text(encoding="utf-8"))["H4"])


def scaling(eval_dir: Path, n_full: Optional[int]) -> List[dict]:
    rows = []
    groups = list(SUBSET_GROUPS) + [("s0", n_full)]
    for g, n in groups:
        d = eval_dir / g
        if not d.is_dir():
            continue
        eps = load_episodes(d)
        row = {"group": g, "train_maps": n}
        for pol in ("bc", "wm"):
            e = list(by_policy(eps, pol).values())
            if e:
                row[pol] = {m: bootstrap_ci([_num(x, m) for x in e]) for m in ("collision", "route_completion")}
        rows.append(row)
    return rows


def vn_stress(eval_dir: Path) -> dict:
    """Vietnam-style stress test (approximation): per-policy rates and the paired WM - BC difference, plus the change
    from the default held-out test for the same checkpoints (eval/s0). Descriptive: no pre-registered verdict."""
    d = eval_dir / "vn_s0"
    if not d.is_dir():
        return {"status": "NOT_RUN", "reason": "eval/vn_s0 missing"}
    eps = load_episodes(d)
    out = {"status": "RUN", "label": "VN_STRESS_APPROXIMATION (MetaDrive: aggressive IDM traffic + motorbike proxies)",
           "policies": {}}
    pols = {p: by_policy(eps, p, "test_vn_stress") for p in ("bc", "wm", "expert")}
    for p, e in pols.items():
        if e:
            out["policies"][p] = summarize_policy(list(e.values()))
    if pols["bc"] and pols["wm"]:
        out["wm_minus_bc"] = {m: paired({s: _num(e, m) for s, e in pols["bc"].items()},
                                        {s: _num(e, m) for s, e in pols["wm"].items()}) for m in METRICS}
    s0 = eval_dir / "s0"
    if s0.is_dir():
        base = load_episodes(s0)
        out["collision_rate_default_vs_vn"] = {
            p: {"default": bootstrap_ci([_num(x, "collision") for x in by_policy(base, p).values()]),
                "vn": bootstrap_ci([_num(x, "collision") for x in pols[p].values()])}
            for p in ("bc", "wm") if pols[p]}
    return out


def baselines(eval_dir: Path) -> dict:
    """LAW-style (BC + auxiliary latent loss; its episodes carry policy "bc") and TD-MPC2-style (policy "wm") against the
    seed-0 BC and WM of eval/s0, paired by map seed. Descriptive: no pre-registered verdict."""
    s0 = eval_dir / "s0"
    base = load_episodes(s0) if s0.is_dir() else []
    bc0, wm0 = by_policy(base, "bc"), by_policy(base, "wm")
    groups = {"law": ("law_s0", "bc"), "tdmpc": ("tdmpc_s0", "wm")}
    eps = {}
    for name, (sub, pol) in groups.items():
        d = eval_dir / sub
        if d.is_dir():
            eps[name] = by_policy(load_episodes(d), pol)
    if not eps:
        return {"status": "NOT_RUN", "reason": "eval/law_s0 and eval/tdmpc_s0 missing"}
    out = {"status": "RUN", "policies": {k: summarize_policy(list(v.values())) for k, v in eps.items() if v},
           "paired": {}}

    def pair_m(a: Dict[int, dict], b: Dict[int, dict]) -> dict:
        return {m: paired({s: _num(e, m) for s, e in a.items()}, {s: _num(e, m) for s, e in b.items()}) for m in METRICS}

    if eps.get("law") and bc0:
        out["paired"]["law_minus_bc"] = pair_m(bc0, eps["law"])
    if eps.get("law") and wm0:
        out["paired"]["wm_minus_law"] = pair_m(eps["law"], wm0)
    if eps.get("tdmpc") and wm0:
        out["paired"]["tdmpc_minus_wm"] = pair_m(wm0, eps["tdmpc"])
    return out


def refs(eval_dir: Path) -> Dict[str, dict]:
    d = eval_dir / "refs"
    if not d.is_dir():
        return {}
    eps = load_episodes(d)
    return {p: summarize_policy([e for e in eps if e.get("policy") == p and e.get("split") == "test_heldout"])
            for p in ("expert", "random", "constant")}


def _fmt(r: Optional[dict]) -> str:
    if not r or r.get("diff") is None:
        return "n/a"
    return f"{r['diff']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] (n={r['n_pairs']})"


def _fmt_ci(r: Optional[dict]) -> str:
    """A bootstrap_ci result ("estimate") or a summarize_policy metric ("rate" / "mean")."""
    est = None if not r else next((r[k] for k in ("estimate", "rate", "mean") if r.get(k) is not None), None)
    if est is None:
        return "n/a"
    return f"{est:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]"


def markdown(rep: dict) -> str:
    L = [f"# P6 results: {rep['run_dir']}", "",
         "All closed-loop numbers: held-out maps (traffic 0.2), rendered on the Intel iGPU, 95% percentile bootstrap.",
         "", "| Hypothesis | Verdict | Key numbers |", "|---|---|---|"]
    h = rep["H1"]
    L.append(f"| H1 WM vs BC | {h['verdict']} | " + (
        f"collision {_fmt(h['pooled']['collision'])}; route completion {_fmt(h['pooled']['route_completion'])}; "
        f"{h['training_seeds']} training seed(s)" if "pooled" in h else h.get("reason", "")) + " |")
    h = rep["H2"]
    L.append(f"| H2 safety cost | {h['verdict']} | " + (
        f"collision (no-safety - full) {_fmt(h['diff']['collision'])}" if "diff" in h else h.get("reason", "")) + " |")
    h = rep["H3"]
    L.append(f"| H3 SIGReg vs none | {h['verdict']} | " + (
        f"SIGReg z_mean_std {h['sigreg']['z_mean_std']:.3f}, none {h['none']['z_mean_std']:.3f}"
        if "sigreg" in h else h.get("reason", "")) + " |")
    L.append(f"| H4 probe vs prior | {rep['H4'].get('verdict')} | {rep['H4'].get('reason', '')} |")
    if rep["scaling"]:
        L += ["", "## Data scaling (training seed 0)", "", "| train maps | BC collision | WM collision | "
              "BC route completion | WM route completion |", "|---|---|---|---|---|"]
        for r in rep["scaling"]:
            L.append(f"| {r['train_maps']} | {_fmt_ci(r.get('bc', {}).get('collision'))} | "
                     f"{_fmt_ci(r.get('wm', {}).get('collision'))} | {_fmt_ci(r.get('bc', {}).get('route_completion'))} | "
                     f"{_fmt_ci(r.get('wm', {}).get('route_completion'))} |")
    vn = rep.get("vn_stress", {})
    if vn.get("status") == "RUN":
        L += ["", "## Vietnam-style stress test (approximation, not real Vietnamese traffic)", "",
              "Aggressive IDM traffic (short gaps, close cut-ins) and 8 scripted motorbike proxies (bicycle mesh); "
              "never seen in training. Descriptive, no pre-registered verdict.", "",
              "| policy | collision | route completion |", "|---|---|---|"]
        for p, s in vn["policies"].items():
            L.append(f"| {p} | {_fmt_ci(s['metrics'].get('collision'))} | {_fmt_ci(s['metrics'].get('route_completion'))} |")
        if "wm_minus_bc" in vn:
            L.append("")
            L.append(f"WM - BC (paired): collision {_fmt(vn['wm_minus_bc']['collision'])}; "
                     f"route completion {_fmt(vn['wm_minus_bc']['route_completion'])}")
    bl = rep.get("baselines", {})
    if bl.get("status") == "RUN":
        L += ["", "## Baselines (training seed 0, held-out maps; descriptive)", "",
              "LAW-style = BC + auxiliary next-latent loss (world model as a training signal for the policy). "
              "TD-MPC2-style = stop-grad latent consistency (no SIGReg) + TD value as the planner's terminal term.", "",
              "| policy | collision | route completion |", "|---|---|---|"]
        for p, s in bl["policies"].items():
            L.append(f"| {p} | {_fmt_ci(s['metrics'].get('collision'))} | {_fmt_ci(s['metrics'].get('route_completion'))} |")
        names = {"law_minus_bc": "LAW - BC", "wm_minus_law": "WM - LAW", "tdmpc_minus_wm": "TD-MPC2-style - WM"}
        for key, res in bl["paired"].items():
            L.append(f"\n{names[key]} (paired): collision {_fmt(res['collision'])}; "
                     f"route completion {_fmt(res['route_completion'])}")
    if rep["references"]:
        L += ["", "## Reference policies", "", "| policy | collision | route completion |", "|---|---|---|"]
        for p, s in rep["references"].items():
            mets = s["metrics"]
            L.append(f"| {p} | {_fmt_ci(mets.get('collision'))} | {_fmt_ci(mets.get('route_completion'))} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    args = ap.parse_args(argv)
    run = args.run_dir
    if not run.is_dir():
        print(f"error: {run} is not a directory", file=sys.stderr)
        return 2
    n_full = None
    man = run / "train_wm_main" / "run_manifest.json"
    if man.is_file():
        n_full = len(json.loads(man.read_text(encoding="utf-8")).get("train_scenes", [])) or None
    ev = run / "eval"
    rep = {"run_dir": str(run), "H1": h1(ev), "H2": h2(ev), "H3": h3(run), "H4": h4(run),
           "scaling": scaling(ev, n_full), "references": refs(ev), "vn_stress": vn_stress(ev),
           "baselines": baselines(ev)}
    (run / "report.json").write_text(json.dumps(rep, indent=2, sort_keys=True), encoding="utf-8")
    md = markdown(rep)
    (run / "REPORT.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
