"""P3-G2 launcher tests: env_check parsing, GPU monitor decisions, the approval workflow, and the shell launcher.

CPU only, offline, no GPU. Labels used below:
* MOCK nvidia-smi: a fake ``nvidia-smi`` script on PATH inside a temporary tree (RTX 4090, 24564 MiB, driver 595.99.02,
  CUDA 13.2 header). It is never the real tool.
* STUB torch: a fake ``torch`` package inside the temporary tree's src/ (device capability 8.9, arch list with sm_89,
  CUDA matmul result 4.0). It is never a GPU measurement.
* STUB orchestrator and STUB data module: the temporary tree's training/p3_release_run.py and release/data_verify.py are
  stand-ins. The stub orchestrator calls the REAL gate (openrealityview.training.gate) and writes placeholder files.
* The real approval, gate, env_check and gpu_monitor code is copied into the temporary tree unchanged.

The real ``.local/p3_holdout_token.txt`` is never read here, and no test prints a token value.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import select
import shutil
import stat
import subprocess
import sys
import tarfile
import time
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
# Inside the shipped archive the scripts sit at the release root; in the repository they sit in release/.
RELEASE_SRC = REPO if (REPO / "train.sh").exists() else REPO / "release"
SRC = REPO / "src"
sys.path.insert(0, str(SRC))

from openrealityview.release import approval as A  # noqa: E402
from openrealityview.release import env_check as E  # noqa: E402
from openrealityview.release import gpu_monitor as M  # noqa: E402
from openrealityview.training import gate as G  # noqa: E402

# the repository keeps the config in configs/, the shipped archive in config/
CONFIG_SRC = next(p for p in (REPO / "configs" / "p3_full.yaml", REPO / "config" / "p3_full.yaml") if p.exists())
# an interpreter with PyYAML: the repository .venv, or the interpreter that runs the tests (the release venv)
PY_WITH_DEPS = Path(os.environ["ORV_TEST_PYTHON"]) if os.environ.get("ORV_TEST_PYTHON") else (
    REPO / ".venv" / "bin" / "python" if (REPO / ".venv" / "bin" / "python").exists() else Path(sys.executable))

RTX4090_CSV = "NVIDIA GeForce RTX 4090, 595.99.02, 24564, 412, 0, 8.9\n"
HEADER_CUDA_132 = "| NVIDIA-SMI 595.99.02   Driver Version: 595.99.02   CUDA Version: 13.2 |\n"
MEMINFO_64G = "MemTotal:       67108864 kB\nMemFree:        1000000 kB\n"  # 64 GiB SYSTEM RAM, not VRAM


# ============================================================================ env_check (pure)

def test_parse_gpu_csv_six_fields_and_five_fields():
    g = E.parse_gpu_csv(RTX4090_CSV)
    assert len(g) == 1
    assert g[0]["name"] == "NVIDIA GeForce RTX 4090"
    assert g[0]["mem_total_mib"] == 24564.0
    assert g[0]["compute_cap"] == (8, 9)
    g5 = E.parse_gpu_csv("NVIDIA GeForce RTX 4090, 595.99.02, 24564, 412, 0\n")
    assert g5[0]["compute_cap"] is None and g5[0]["mem_used_mib"] == 412.0


def test_parse_gpu_csv_rejects_format_drift():
    with pytest.raises(ValueError):
        E.parse_gpu_csv("only, three, fields\n")


def test_parse_cuda_header_and_missing():
    assert E.parse_cuda_header(HEADER_CUDA_132) == (13, 2)
    assert E.parse_cuda_header("no header here") is None


def test_parse_compute_apps_none_and_some():
    assert E.parse_compute_apps("No running processes found\n") == []
    apps = E.parse_compute_apps("4242, python, 3100\n")
    assert apps == [{"pid": 4242, "process_name": "python", "used_mib": 3100.0}]


def test_meminfo_is_system_ram_not_vram():
    assert E.parse_meminfo_gb(MEMINFO_64G) == 64.0


@pytest.mark.parametrize("driver_cuda,drv_major,expected_tags", [
    ((13, 2), 595, ["cu130", "cu129", "cu128", "cu126", "cu124", "cu121", "cu118"]),
    ((12, 9), 575, ["cu129", "cu128", "cu126", "cu124", "cu121", "cu118"]),
    ((12, 4), 550, ["cu124", "cu121", "cu118"]),
    ((12, 9), 530, ["cu121", "cu118"]),            # driver major too old for cu129/cu128 minimums
    ((11, 8), 520, ["cu118"]),
    ((11, 7), 515, []),                             # no candidate at all
    (None, 595, []),                                # header missing
])
def test_cuda_index_selection_table(driver_cuda, drv_major, expected_tags):
    tags = [c["tag"] for c in E.candidates_for_driver(driver_cuda, drv_major)]
    assert tags == expected_tags
    for c in E.candidates_for_driver(driver_cuda, drv_major):
        assert c["index_url"] == f"https://download.pytorch.org/whl/{c['tag']}"


def _facts(**over):
    base = dict(
        gpus=E.parse_gpu_csv(RTX4090_CSV), apps=[], driver_cuda=(13, 2), meminfo_text=MEMINFO_64G,
        os_name="Linux", machine="x86_64", python_version="3.10.12", disk_free_gb=100.0, visible_devices="",
    )
    base.update(over)
    return base


def _checks(report):
    return {c["name"]: c["status"] for c in report["checks"]}


def test_preflight_rtx4090_idle_passes_and_uses_vram_not_ram():
    rep = E.evaluate_preflight(**_facts())
    assert rep["result"] == "PASS"
    assert _checks(rep)["gpu_idle"] == "PASS"
    assert rep["gpu"]["vram_total_mib"] == 24564.0
    assert rep["gpu"]["compute_capability"] == "8.9"
    assert rep["cuda"]["selected_candidate"]["tag"] == "cu130"
    assert rep["host"]["ram_gib"] == 64.0  # recorded only


def test_preflight_busy_gpu_is_refused_and_override_is_recorded():
    busy = E.parse_gpu_csv("NVIDIA GeForce RTX 4090, 595.99.02, 24564, 9000, 85, 8.9\n")
    rep = E.evaluate_preflight(**_facts(gpus=busy))
    assert rep["result"] == "FAIL" and _checks(rep)["gpu_idle"] == "FAIL"
    rep2 = E.evaluate_preflight(**_facts(gpus=busy, busy_override_reason="owner agreed, ticket 12"))
    assert rep2["result"] == "PASS" and _checks(rep2)["gpu_idle"] == "OVERRIDDEN"
    assert rep2["override"]["reason"] == "owner agreed, ticket 12"


def test_preflight_compute_process_is_busy_even_with_low_memory():
    apps = E.parse_compute_apps("777, other_user_job, 500\n")
    rep = E.evaluate_preflight(**_facts(apps=apps))
    assert rep["result"] == "FAIL"
    assert "pid=777" in next(c["detail"] for c in rep["checks"] if c["name"] == "gpu_idle")


def test_preflight_old_driver_fails():
    old = E.parse_gpu_csv("NVIDIA GeForce RTX 4090, 470.82.01, 24564, 300, 0, 8.9\n")
    rep = E.evaluate_preflight(**_facts(gpus=old, driver_cuda=(11, 4)))
    assert _checks(rep)["driver"] == "FAIL"
    assert rep["result"] == "FAIL"


def test_preflight_no_gpu_fails():
    rep = E.evaluate_preflight(**_facts(gpus=[]))
    assert _checks(rep)["gpu_present"] == "FAIL" and rep["result"] == "FAIL"


def test_preflight_two_gpus_need_one_selected():
    two = E.parse_gpu_csv(RTX4090_CSV + "NVIDIA GeForce RTX 4090, 595.99.02, 24564, 100, 0, 8.9\n")
    assert _checks(E.evaluate_preflight(**_facts(gpus=two)))["gpu_present"] == "FAIL"
    rep = E.evaluate_preflight(**_facts(gpus=two, visible_devices="1"))
    assert rep["gpu"]["index"] == 1 and _checks(rep)["gpu_present"] == "PASS"


def test_preflight_missing_driver_cuda_and_old_python_and_low_disk():
    assert _checks(E.evaluate_preflight(**_facts(driver_cuda=None)))["driver_cuda_max"] == "FAIL"
    assert _checks(E.evaluate_preflight(**_facts(python_version="3.9.18")))["python"] == "FAIL"
    assert _checks(E.evaluate_preflight(**_facts(disk_free_gb=3.0)))["disk_free"] == "FAIL"


def test_default_own_cap_is_92_percent_of_total_vram():
    assert E.default_own_cap_mib(24564) == 22598
    assert E.default_own_cap_mib(None) is None


@pytest.mark.parametrize("cap,arch,ok,needle", [
    ((8, 9), ["sm_89"], True, "exact"),
    ((8, 9), ["sm_80", "sm_86", "sm_90"], True, "cubin sm_80"),
    ((8, 9), ["sm_70", "sm_75"], False, "no cubin or PTX"),
    ((8, 9), ["sm_90"], False, "no cubin or PTX"),        # a higher minor is not binary-compatible downward
    ((8, 9), ["compute_80"], True, "PTX compute_80"),
])
def test_arch_coverage_rule(cap, arch, ok, needle):
    got, rule = E.arch_coverage(cap, arch)
    assert got is ok and needle in rule


def test_preflight_cli_writes_json_and_exit_codes(tmp_path):
    gpu = tmp_path / "gpu.csv"; gpu.write_text(RTX4090_CSV)
    apps = tmp_path / "apps.csv"; apps.write_text("No running processes found\n")
    hdr = tmp_path / "hdr.txt"; hdr.write_text(HEADER_CUDA_132)
    mem = tmp_path / "meminfo"; mem.write_text(MEMINFO_64G)
    out = tmp_path / "preflight.json"
    cmd = [str(PY_WITH_DEPS), "-m", "openrealityview.release.env_check", "preflight", "--gpu-csv", str(gpu),
           "--apps-csv", str(apps), "--header", str(hdr), "--meminfo", str(mem), "--os-name", "Linux",
           "--machine", "x86_64", "--python-version", "3.10.12", "--disk-free-gb", "80", "--out", str(out)]
    env = dict(os.environ, PYTHONPATH=str(SRC), CUDA_VISIBLE_DEVICES="")
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert json.loads(out.read_text())["result"] == "PASS"
    # busy: exit 21 (the launcher's hardware code)
    gpu.write_text("NVIDIA GeForce RTX 4090, 595.99.02, 24564, 9000, 0, 8.9\n")
    r2 = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert r2.returncode == 21


# ============================================================================ gpu_monitor (pure + injected)

def test_descendants_from_fake_proc_tree(tmp_path):
    proc = tmp_path / "proc"
    rows = {100: (1, "train.sh"), 101: (100, "python"), 102: (101, "trainer"), 200: (1, "other"), 201: (200, "x")}
    for pid, (ppid, name) in rows.items():
        d = proc / str(pid)
        d.mkdir(parents=True)
        (d / "stat").write_text(f"{pid} ({name}) S {ppid} 0 0 0 -1 0\n")
    assert M.descendants(100, str(proc)) == {100, 101, 102}


def test_decide_own_over_cap_and_foreign_is_only_logged():
    apps = M.parse_apps("101, trainer, 23000\n555, other_user, 900\n")
    d = M.decide(apps, own_pids={101}, own_cap_mib=22598)
    assert d["action"] == "own_over_cap" and d["own_pids"] == [101] and d["foreign_pids"] == [555]
    d2 = M.decide(M.parse_apps("555, other_user, 23000\n"), own_pids={101}, own_cap_mib=22598)
    assert d2["action"] == "ok" and d2["foreign_pids"] == [555]  # foreign never triggers an action


def test_run_monitor_signals_only_own_pids(tmp_path):
    proc = tmp_path / "proc"
    (proc / "100").mkdir(parents=True)
    (proc / "100" / "stat").write_text("100 (sh) S 1 0 0\n")
    (proc / "101").mkdir()
    (proc / "101" / "stat").write_text("101 (python) S 100 0 0\n")
    sent = []
    # sample 1 and 2: own trainer (101) at 23000 MiB over the cap; foreign 555 present. sample 3: idle again.
    seq = [("23000, 24564, 99, 60, 200\n", "101, trainer, 23000\n555, other, 900\n"),
           ("23000, 24564, 99, 60, 200\n", "101, trainer, 23000\n555, other, 900\n"),
           ("900, 24564, 0, 50, 90\n", "555, other, 900\n")]
    state = {"i": 0}

    def gq():
        return seq[min(state["i"], len(seq) - 1)][0]

    def aq():
        out = seq[min(state["i"], len(seq) - 1)][1]
        state["i"] += 1
        return out

    csv_path = tmp_path / "logs" / "gpu_usage.csv"
    ev = tmp_path / "logs" / "events.log"
    summary = M.run_monitor(root_pid=100, csv_path=csv_path, events_path=ev, interval=0.0, own_cap_mib=22598,
                            max_samples=3, proc_root=str(proc), query_gpu=gq, query_apps=aq,
                            signal_fn=lambda pid, sig: sent.append((pid, sig)))
    assert all(pid == 101 for pid, _ in sent), sent          # never the foreign PID 555
    assert len(sent) == 1                                       # once per breach episode
    assert summary["own_over_cap_events"] == 1 and summary["foreign_process_samples"] == 3
    text = ev.read_text()
    assert "FOREIGN compute process pid=555" in text and "ACTION" in text
    assert (csv_path.parent / "monitor_summary.json").exists()


# ============================================================================ approval (real gate)

CFG_SHA = hashlib.sha256(CONFIG_SRC.read_bytes()).hexdigest()


def _write_config(tmp_path, cap=0.5):
    cfg = tmp_path / "config" / "p3_full.yaml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_bytes(CONFIG_SRC.read_bytes())
    return cfg


def test_phrase_and_matching():
    phrase = A.make_phrase(CFG_SHA, 0.5)
    assert phrase == f"APPROVE {CFG_SHA[:12]} GPU 0.5h"
    assert A.phrase_matches("  " + phrase + "\n", phrase)
    assert not A.phrase_matches(phrase.lower(), phrase)
    assert not A.phrase_matches("APPROVE 000000000000 GPU 0.5h", phrase)


def test_load_cap_from_config(tmp_path):
    cfg = _write_config(tmp_path)
    assert A.load_cap(cfg) == 0.5
    bad = tmp_path / "bad.yaml"
    bad.write_text("budget: {}\n")
    with pytest.raises(ValueError):
        A.load_cap(bad)


def test_interactive_wrong_phrase_refused_and_no_file(tmp_path):
    cfg = _write_config(tmp_path)
    approval = tmp_path / "approval" / "gpu_approval.json"
    out = io.StringIO()
    rc = A.interactive_approve(config_path=cfg, approval_file=approval, run_id="RID", mode="full",
                               gpu_name="NVIDIA GeForce RTX 4090", gpu_total_mib=24564,
                               input_fn=lambda prompt: "yes please", out=out)
    assert rc == A.EXIT_REFUSED
    assert not approval.exists()
    assert "did not match" in out.getvalue()


def test_interactive_correct_phrase_creates_0600_file_gate_approves_token_never_printed(tmp_path):
    cfg = _write_config(tmp_path)
    approval = tmp_path / "approval" / "gpu_approval.json"
    out = io.StringIO()
    phrase = A.make_phrase(CFG_SHA, 0.5)
    rc = A.interactive_approve(config_path=cfg, approval_file=approval, run_id="RID", mode="full",
                               gpu_name="NVIDIA GeForce RTX 4090", gpu_total_mib=24564,
                               input_fn=lambda prompt: phrase, out=out)
    assert rc == A.EXIT_OK, out.getvalue()
    assert stat.S_IMODE(approval.stat().st_mode) == 0o600
    record = json.loads(approval.read_text())
    assert len(record["token"]) >= 32 and record["scope"] == "train_bev"
    assert record["config_sha256"] == CFG_SHA and record["max_gpu_hours"] == 0.5
    assert record["token"] not in out.getvalue()
    decision = G.check_gpu_approval(scope="train_bev", config_path=cfg, flag_present=True,
                                    env={G.ENV_TOKEN: record["token"]}, approval_file=approval)
    assert decision.approved
    # the gate refuses a wrong env token, and the message never shows either value
    wrong = G.check_gpu_approval(scope="train_bev", config_path=cfg, flag_present=True,
                                 env={G.ENV_TOKEN: "x" * 40}, approval_file=approval)
    assert not wrong.approved and record["token"] not in wrong.as_text()


def test_existing_approval_for_other_config_is_refused_not_overwritten(tmp_path):
    cfg = _write_config(tmp_path)
    approval = tmp_path / "approval" / "gpu_approval.json"
    approval.parent.mkdir(parents=True)
    other = {"token": "t" * 40, "scope": "train_bev", "config_sha256": "0" * 64, "max_gpu_hours": 0.5}
    approval.write_text(json.dumps(other))
    out = io.StringIO()
    rc = A.interactive_approve(config_path=cfg, approval_file=approval, run_id="RID", mode="full", gpu_name="g",
                               gpu_total_mib=None, input_fn=lambda p: A.make_phrase(CFG_SHA, 0.5), out=out)
    assert rc == A.EXIT_REFUSED and "DIFFERENT config" in out.getvalue()
    assert json.loads(approval.read_text()) == other


def test_non_interactive_prerequisites(tmp_path):
    cfg = _write_config(tmp_path)
    approval = tmp_path / "approval" / "gpu_approval.json"
    out = io.StringIO()
    rc = A.non_interactive_check(config_path=cfg, approval_file=approval, env={}, out=out)
    assert rc == 3 and "approval file missing" in out.getvalue()
    assert not approval.exists()
    approval.parent.mkdir(parents=True)
    token = "k" * 43
    approval.write_text(json.dumps({"token": token, "scope": "train_bev", "config_sha256": CFG_SHA,
                                    "max_gpu_hours": 0.5}))
    out2 = io.StringIO()
    assert A.non_interactive_check(config_path=cfg, approval_file=approval, env={}, out=out2) == 3
    assert "ORV_GPU_APPROVAL_TOKEN is not set" in out2.getvalue() and token not in out2.getvalue()
    out3 = io.StringIO()
    assert A.non_interactive_check(config_path=cfg, approval_file=approval,
                                   env={G.ENV_TOKEN: token}, out=out3) == 0
    assert token not in out3.getvalue()


def test_template_is_rejected_by_the_gate(tmp_path):
    cfg = _write_config(tmp_path)
    template = RELEASE_SRC / "approval" / "APPROVAL_TEMPLATE.json"
    data = json.loads(template.read_text())
    approval = tmp_path / "approval" / "gpu_approval.json"
    approval.parent.mkdir(parents=True)
    approval.write_text(json.dumps(data))
    d = G.check_gpu_approval(scope="train_bev", config_path=cfg, flag_present=True,
                             env={G.ENV_TOKEN: data["token"]}, approval_file=approval)
    assert not d.approved
    assert any("template" in r or "placeholder" in r or "shorter" in r for r in d.reasons)
    assert any("config_sha256" in r for r in d.reasons)


def test_gate_module_is_unmodified_by_this_package():
    """The gate is read-only for P3-G2: its tests exist elsewhere; here we check the package does not wrap it."""
    text = (SRC / "openrealityview" / "training" / "gate.py").read_text()
    assert "def check_gpu_approval" in text and "STATUS_APPROVED" in text


def test_scanners_find_planted_token_and_approval_names(tmp_path):
    secret = "SECRET-" + "q" * 30
    tree = tmp_path / "run"
    (tree / "logs").mkdir(parents=True)
    (tree / "logs" / "ok.txt").write_text("nothing here")
    assert A.scan_tree(tree, [secret]) == []
    (tree / "logs" / "leak.txt").write_text(f"oops {secret} oops")
    (tree / "gpu_approval.json").write_text("{}")
    offenders = A.scan_tree(tree, [secret])
    assert any("leak.txt" in o for o in offenders)
    assert any("gpu_approval.json" in o for o in offenders)
    assert all(secret not in o for o in offenders)  # names only


def test_archive_scanner_catches_token_inside_tar(tmp_path):
    secret = "ARCHIVE-SECRET-" + "z" * 24
    src = tmp_path / "x.txt"
    src.write_text(f"prefix {secret} suffix")
    arc = tmp_path / "a.tar.gz"
    with tarfile.open(arc, "w:gz") as tf:
        tf.add(src, arcname="run/x.txt")
    offenders = A.scan_archive(arc, [secret])
    assert offenders == ["run/x.txt (contains a secret)"]


def test_exec_refuses_template_and_runs_child_with_token_in_env_only(tmp_path):
    cfg = _write_config(tmp_path)
    approval = tmp_path / "approval" / "gpu_approval.json"
    approval.parent.mkdir(parents=True)
    token = "E" * 43
    approval.write_text(json.dumps({"token": token, "scope": "train_bev", "config_sha256": CFG_SHA,
                                    "max_gpu_hours": 0.5}))
    probe = ("import os,sys; t=os.environ.get('ORV_GPU_APPROVAL_TOKEN',''); "
             "print('child_has_token=' + str(len(t) >= 16)); print('file_env=' + os.environ.get('ORV_GPU_APPROVAL_FILE',''))")
    env = dict(os.environ, PYTHONPATH=str(SRC))
    r = subprocess.run([str(PY_WITH_DEPS), "-m", "openrealityview.release.approval", "exec", "--config", str(cfg),
                        "--approval-file", str(approval), "--", str(PY_WITH_DEPS), "-c", probe],
                       capture_output=True, text=True, env=env, cwd=str(tmp_path))
    assert r.returncode == 0, r.stderr
    assert "child_has_token=True" in r.stdout
    assert token not in r.stdout and token not in r.stderr
    # a template file never reaches the child
    approval.write_text((RELEASE_SRC / "approval" / "APPROVAL_TEMPLATE.json").read_text())
    r2 = subprocess.run([str(PY_WITH_DEPS), "-m", "openrealityview.release.approval", "exec", "--config", str(cfg),
                         "--approval-file", str(approval), "--", str(PY_WITH_DEPS), "-c", probe],
                        capture_output=True, text=True, env=env, cwd=str(tmp_path))
    assert r2.returncode == 3 and "child_has_token" not in r2.stdout


# ============================================================================ shell launcher (temporary release tree)

STUB_ORCH = '''"""STUB orchestrator for the launcher tests (NOT the trainer). Calls the REAL gate; writes placeholder files only."""
import argparse, json, os, sys
from pathlib import Path
from openrealityview.training.gate import check_gpu_approval


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["smoke", "train", "evaluate", "status"])
    p.add_argument("--config", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--mode", default="full")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--approve-gpu", action="store_true")
    p.add_argument("--preflight", default=None)
    a = p.parse_args(argv)
    root = Path.cwd()
    if a.stage != "status":
        d = check_gpu_approval(scope="train_bev", config_path=root / a.config, flag_present=a.approve_gpu)
        if not d.approved:
            print(d.as_text())
            return 3
    run_dir = root / "outputs" / (a.run_id if a.mode == "full" else "cpu-mini_" + a.run_id)
    label = "GPU_FULL" if a.mode == "full" else "CPU_MINI_DEV_ONLY"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(exist_ok=True)
    seen = {"CUDA_DEVICE_ORDER": os.environ.get("CUDA_DEVICE_ORDER"),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"), "preflight": a.preflight,
            "token_in_env": bool(os.environ.get("ORV_GPU_APPROVAL_TOKEN"))}
    (run_dir / "logs" / ("stub_env_%s.json" % a.stage)).write_text(json.dumps(seen))
    if a.stage == "smoke":
        (run_dir / "smoke").mkdir(exist_ok=True)
        (run_dir / "smoke" / "SMOKE_RESULT.json").write_text(json.dumps({"verdict": "PASS", "label": label}))
        print("STUB smoke PASS label=" + label)
    elif a.stage == "train":
        if os.environ.get("STUB_TRAP") == "1":
            # behave like the trainer's interrupt contract: checkpoint on SIGTERM, exit 10 (INTERRUPTED)
            import signal, time

            def _on_term(signum, frame):
                (run_dir / "checkpoints").mkdir(exist_ok=True)
                (run_dir / "checkpoints" / "interrupted.pt").write_bytes(b"stub-interrupt")
                print("STUB SIGTERM honoured: checkpoint written", flush=True)
                sys.exit(10)

            signal.signal(signal.SIGTERM, _on_term)
            print("STUB train start", flush=True)
            time.sleep(60)
        (run_dir / "checkpoints").mkdir(exist_ok=True)
        (run_dir / "checkpoints" / "last.pt").write_bytes(b"stub-last")
        (run_dir / "checkpoints" / "best.pt").write_bytes(b"stub-best")
        (run_dir / "logs" / "train.log").write_text("STUB train resume=%s label=%s\\n" % (a.resume, label))
        print("STUB train done resume=%s label=%s" % (a.resume, label))
    elif a.stage == "evaluate":
        (run_dir / "eval").mkdir(exist_ok=True)
        (run_dir / "eval" / "metrics.json").write_text(json.dumps({"stub": True, "label": label}))
        print("STUB evaluate done label=" + label)
    if os.environ.get("STUB_LEAK") == "1" and a.stage == "train":
        (run_dir / "logs" / "leak.txt").write_text(os.environ.get("ORV_GPU_APPROVAL_TOKEN", ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

STUB_DATA = '''"""STUB data module for the launcher tests: NOT a data check."""
import argparse, json, sys


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--root")
    p.add_argument("--config")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    with open(a.out, "w") as fh:
        json.dump({"schema": "STUB", "ok": True, "label": "STUB_NOT_A_DATA_CHECK"}, fh)
    print("STUB data verify (no data was read)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

STUB_TORCH = '''"""STUB torch for the launcher tests: reports a Ada (sm_89) device and a CUDA matmul result. NOT a GPU."""
from types import SimpleNamespace

__version__ = "2.14.1+cu130"
version = SimpleNamespace(cuda="13.0")


class _T:
    def __init__(self, v):
        self.v = v

    def __matmul__(self, other):
        return _T(self.v * other.v * 4)

    def __getitem__(self, idx):
        return _T(self.v)

    def item(self):
        return float(self.v)


def ones(shape, device=None):
    return _T(1.0)


cuda = SimpleNamespace(
    is_available=lambda: True,
    device_count=lambda: 1,
    get_device_name=lambda i: "NVIDIA GeForce RTX 4090 (STUB)",
    get_device_capability=lambda i: (8, 9),
    get_arch_list=lambda: ["sm_80", "sm_86", "sm_89", "sm_90"],
)
'''

FAKE_NVIDIA_SMI = '''#!/usr/bin/env bash
# MOCK nvidia-smi for the launcher tests. NOT the real tool. Default: RTX 4090, 24564 MiB, driver 595.99.02, CUDA 13.2.
# FAKE_GPU_NAME overrides the name (P3-G2-FIX D5 warning test). The uuid is a fixed fake value.
NAME="${FAKE_GPU_NAME:-NVIDIA GeForce RTX 4090}"
case "$*" in
  *"--query-compute-apps"*) echo "No running processes found" ;;
  *"pci.bus_id"*) echo "0, GPU-00000000-fake-uuid-0000-000000000000, 00000000:01:00.0, $NAME" ;;
  *"compute_cap"*) echo "$NAME, 595.99.02, 24564, ${FAKE_MEM_USED:-412}, 0, 8.9" ;;
  *"--query-gpu=memory.used"*) echo "${FAKE_MEM_USED:-412}, 24564, 0, 55, 120.5" ;;
  *) printf '| NVIDIA-SMI 595.99.02   Driver Version: 595.99.02   CUDA Version: 13.2 |\\n' ;;
esac
'''


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_release_tree(root: Path) -> Path:
    """A temporary release tree: scripts + real approval/gate/env/monitor code + STUB orchestrator/data/torch."""
    root.mkdir(parents=True, exist_ok=True)
    for name in ["train.sh", "setup_env.sh", "verify_gpu.sh", "verify_data.sh", "verify_bundle.sh", "lib.sh",
                 "requirements.lock", "requirements-torch.txt", "requirements-test.lock", "README_REMOTE.md"]:
        src = RELEASE_SRC / name
        if src.exists():
            shutil.copy2(src, root / name)
    (root / "approval").mkdir(exist_ok=True)
    shutil.copy2(RELEASE_SRC / "approval" / "APPROVAL_TEMPLATE.json" if (RELEASE_SRC / "approval").exists()
                 else RELEASE_SRC / "APPROVAL_TEMPLATE.json", root / "approval" / "APPROVAL_TEMPLATE.json")
    (root / "config").mkdir(exist_ok=True)
    shutil.copy2(CONFIG_SRC, root / "config" / "p3_full.yaml")
    shutil.copytree(SRC / "openrealityview", root / "src" / "openrealityview",
                    ignore=shutil.ignore_patterns("__pycache__"))
    orch = root / "src" / "openrealityview" / "training" / "p3_release_run.py"
    orch.write_text(STUB_ORCH)
    data = root / "src" / "openrealityview" / "release" / "data_verify.py"
    data.write_text(STUB_DATA)
    (root / "src" / "torch").mkdir(parents=True, exist_ok=True)
    (root / "src" / "torch" / "__init__.py").write_text(STUB_TORCH)
    (root / "outputs").mkdir(exist_ok=True)
    (root / "outputs" / ".keep").write_text("")
    bin_dir = root / "fakebin"
    bin_dir.mkdir(exist_ok=True)
    smi = bin_dir / "nvidia-smi"
    smi.write_text(FAKE_NVIDIA_SMI)
    smi.chmod(0o755)
    write_manifest(root)
    return root


def write_manifest(root: Path) -> None:
    """RELEASE_MANIFEST.sha256 for every file except runtime areas (same rule as verify_bundle.sh)."""
    lines = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        if rel_dir.startswith(("outputs", ".venv-release", "approval")) or "__pycache__" in rel_dir:
            dirnames[:] = []
            continue
        for name in filenames:
            rel = (Path(rel_dir) / name).as_posix() if rel_dir != "." else name
            if name == "RELEASE_MANIFEST.sha256" or rel.startswith(("outputs/", "approval/", ".venv-release/")):
                continue
            if rel.endswith(".pyc") or "/__pycache__/" in f"/{rel}":
                continue
            lines.append(f"{_sha(root / rel)}  {rel}")
    (root / "RELEASE_MANIFEST.sha256").write_text("\n".join(sorted(lines, key=lambda s: s.split("  ")[1])) + "\n")


def _env(root: Path, **extra) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("ORV_GPU_APPROVAL_TOKEN", "ORV_GPU_APPROVAL_FILE",
                                                             "ORV_DEV_PYTHON", "CUDA_VISIBLE_DEVICES")}
    env["PATH"] = f"{root / 'fakebin'}:/usr/bin:/bin"
    env["ORV_BASE_PYTHON"] = "/usr/bin/python3"
    env["ORV_MONITOR_INTERVAL"] = "1"
    env["ORV_DEV_PYTHON"] = str(PY_WITH_DEPS)
    env.update({k: str(v) for k, v in extra.items()})
    return env


def _run(root: Path, args, env, stdin=subprocess.DEVNULL, timeout=240):
    return subprocess.run(["bash", str(root / "train.sh"), *args], cwd=str(root), env=env, stdin=stdin,
                          capture_output=True, text=True, timeout=timeout)


@pytest.fixture(scope="module")
def tree_template(tmp_path_factory):
    if not PY_WITH_DEPS.exists():
        pytest.skip("repository .venv (needs PyYAML) not present")
    base = tmp_path_factory.mktemp("rel_template")
    return make_release_tree(base / "release")


@pytest.fixture
def tree(tree_template, tmp_path):
    dst = tmp_path / "release"
    shutil.copytree(tree_template, dst, symlinks=False)
    # restore the executable bits (copytree keeps modes; be explicit)
    for name in ["train.sh", "setup_env.sh", "verify_gpu.sh", "verify_data.sh", "verify_bundle.sh"]:
        (dst / name).chmod(0o755)
    (dst / "fakebin" / "nvidia-smi").chmod(0o755)
    shutil.rmtree(dst / "outputs", ignore_errors=True)
    (dst / "outputs").mkdir()
    (dst / "outputs" / ".keep").write_text("")
    return dst


def test_help_lists_exit_codes(tree):
    r = _run(tree, ["--help"], _env(tree))
    assert r.returncode == 0
    for code in ["20     bundle integrity", "21     hardware preflight", "22     environment", "23     data",
                 "8      trainer", "--approve-gpu", "--resume"]:
        assert code in r.stdout, code


def test_bundle_verifier_detects_tamper_unlisted_and_absolute(tree):
    env = _env(tree)
    ok = subprocess.run(["bash", str(tree / "verify_bundle.sh")], cwd=str(tree), env=env, capture_output=True, text=True)
    assert ok.returncode == 0, ok.stdout + ok.stderr
    (tree / "lib.sh").write_text((tree / "lib.sh").read_text() + "\n# tampered\n")
    bad = subprocess.run(["bash", str(tree / "verify_bundle.sh")], cwd=str(tree), env=env, capture_output=True, text=True)
    assert bad.returncode == 20 and "lib.sh" in bad.stderr
    write_manifest(tree)                                   # re-baseline, then add an unlisted file
    (tree / "extra_payload.sh").write_text("echo injected\n")
    unl = subprocess.run(["bash", str(tree / "verify_bundle.sh")], cwd=str(tree), env=env, capture_output=True, text=True)
    assert unl.returncode == 20 and "extra_payload.sh" in unl.stderr
    (tree / "extra_payload.sh").unlink()
    write_manifest(tree)
    man = tree / "RELEASE_MANIFEST.sha256"
    man.write_text(man.read_text() + f"{'a' * 64}  /etc/passwd\n")
    absl = subprocess.run(["bash", str(tree / "verify_bundle.sh")], cwd=str(tree), env=env, capture_output=True, text=True)
    assert absl.returncode == 20


def test_missing_manifest_is_a_bundle_failure(tree):
    (tree / "RELEASE_MANIFEST.sha256").unlink()
    r = _run(tree, ["--approve-gpu", "--mode", "full"], _env(tree))
    assert r.returncode == 20


def test_dry_run_creates_nothing_and_shows_plan(tree):
    r = _run(tree, ["--approve-gpu", "--mode", "full", "--dry-run"], _env(tree))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "PLAN" in r.stdout and "approval prerequisites now" in r.stdout
    assert not any(p.is_dir() and p.name.startswith("p3full_") for p in (tree / "outputs").iterdir())


def test_full_without_approve_gpu_is_refused_before_any_run(tree):
    r = _run(tree, ["--mode", "full"], _env(tree))
    assert r.returncode == 3 and "--approve-gpu" in r.stderr
    assert not any(p.is_dir() and p.name.startswith("p3full_") for p in (tree / "outputs").iterdir())


def test_resume_with_no_previous_run_refuses_and_never_starts_from_zero(tree):
    r = _run(tree, ["--approve-gpu", "--mode", "full", "--resume"], _env(tree))
    assert r.returncode == 3 and "Refusing to start from zero" in r.stderr
    assert not (tree / "outputs" / "LATEST_full").exists()


def test_non_interactive_without_prerequisites_exits_3_with_message(tree):
    r = _run(tree, ["--approve-gpu", "--mode", "full", "--non-interactive"], _env(tree))
    assert r.returncode == 3
    text = r.stdout + r.stderr   # train.sh sends stderr through its launcher.log tee, so both streams are checked
    assert "approval file" in text and "ORV_GPU_APPROVAL_TOKEN" in text
    assert "value never shown" in text


def test_unknown_option_and_bad_combinations_are_usage_errors(tree):
    env = _env(tree)
    assert _run(tree, ["--frobnicate"], env).returncode == 2
    assert _run(tree, ["--approve-gpu", "--mode", "full", "--device", "cpu"], env).returncode == 2
    assert _run(tree, ["--approve-gpu", "--mode", "cpu-mini", "--device", "cuda"], env).returncode == 2
    assert _run(tree, ["--approve-gpu", "--mode", "full", "--allow-busy-gpu", "  "], env).returncode == 2


def test_setup_env_cpu_reuse_passes_and_is_labelled_dev(tree):
    if not PY_WITH_DEPS.exists():
        pytest.skip("repository .venv not present")
    run_dir = tree / "run_cpu"
    r = subprocess.run(["bash", str(tree / "setup_env.sh"), "--device", "cpu", "--run-dir", str(run_dir),
                        "--reuse-python", str(PY_WITH_DEPS)], cwd=str(tree), env=_env(tree),
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    rec = json.loads((run_dir / "environment.json").read_text())
    assert rec["env_mode"] == "DEV_REUSED_ENV" and rec["device_flavor"] == "cpu"
    assert (tree / ".venv-release" / "RUN_PYTHON").read_text().strip() == str(PY_WITH_DEPS)


def test_setup_env_cuda_refuses_cpu_only_torch(tree):
    """The repository venv has a CPU torch build: the CUDA check must fail (exit 22), never fall back."""
    if not PY_WITH_DEPS.exists():
        pytest.skip("repository .venv not present")
    shutil.rmtree(tree / "src" / "torch")      # the STUB torch must not shadow the real CPU build here
    preflight = tree / "pf.json"
    preflight.write_text(json.dumps({"cuda": {"driver_max_cuda": "13.2"},
                                     "gpu": {"driver_version": "595.99.02"}}))
    env = _env(tree)
    env.pop("PYTHONPATH", None)
    r = subprocess.run(["bash", str(tree / "setup_env.sh"), "--device", "cuda", "--preflight", str(preflight),
                        "--run-dir", str(tree / "run_cuda_cpu_torch"), "--reuse-python", str(PY_WITH_DEPS)],
                       cwd=str(tree), env=env, capture_output=True, text=True)
    # the real repository venv has a CPU-only torch build: torch-check must fail (no CUDA), exit 22, never fall back
    assert r.returncode == 22, r.stdout + r.stderr
    assert "torch.version.cuda=None" in r.stdout or "CPU build" in r.stdout


def test_verify_gpu_mock_idle_pass_and_busy_21(tree):
    out = tree / "pf_idle.json"
    env = _env(tree, CUDA_VISIBLE_DEVICES="0")
    r = subprocess.run(["bash", str(tree / "verify_gpu.sh"), "--out", str(out), "--logs", str(tree / "lg1")],
                       cwd=str(tree), env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert json.loads(out.read_text())["gpu"]["name"] == "NVIDIA GeForce RTX 4090"
    env2 = _env(tree, CUDA_VISIBLE_DEVICES="0", FAKE_MEM_USED="9000")
    out2 = tree / "pf_busy.json"
    r2 = subprocess.run(["bash", str(tree / "verify_gpu.sh"), "--out", str(out2), "--logs", str(tree / "lg2")],
                        cwd=str(tree), env=env2, capture_output=True, text=True)
    assert r2.returncode == 21
    r3 = subprocess.run(["bash", str(tree / "verify_gpu.sh"), "--out", str(out2), "--logs", str(tree / "lg3"),
                         "--busy-override-reason", "owner agreed"], cwd=str(tree), env=env2,
                        capture_output=True, text=True)
    assert r3.returncode == 0 and json.loads(out2.read_text())["override"]["reason"] == "owner agreed"


def _path_without(binary: str, dest: Path) -> str:
    """A PATH directory holding a symlink to every system tool EXCEPT ``binary`` (the real one is never executed)."""
    dest.mkdir(parents=True, exist_ok=True)
    for d in ("/usr/bin", "/bin"):
        if not os.path.isdir(d):
            continue
        for name in os.listdir(d):
            link = dest / name
            if name != binary and not link.exists() and os.path.exists(os.path.join(d, name)):
                os.symlink(os.path.join(d, name), link)
    return str(dest)


def test_verify_gpu_without_nvidia_smi_fails_cleanly(tree, tmp_path):
    env = _env(tree)
    env["PATH"] = _path_without("nvidia-smi", tmp_path / "bin_without_smi")
    assert shutil.which("nvidia-smi", path=env["PATH"]) is None
    out = tmp_path / "pf_none.json"
    r = subprocess.run(["bash", str(tree / "verify_gpu.sh"), "--out", str(out), "--logs", str(tmp_path / "lgn")],
                       cwd=str(tree), env=env, capture_output=True, text=True)
    assert r.returncode == 21
    assert json.loads(out.read_text())["result"] == "FAIL"


def _interactive(tree: Path, env: dict, timeout: float = 240.0):
    """Run train.sh with a real pseudo-terminal on stdin; answer the phrase by reading the prompt."""
    import pty

    master, slave = pty.openpty()
    proc = subprocess.Popen(["bash", str(tree / "train.sh"), "--approve-gpu", "--mode", "full"], cwd=str(tree),
                            env=env, stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    os.close(slave)
    buf = b""
    answered = {"phrase": None}
    deadline = time.time() + timeout
    phrase_re = re.compile(rb"APPROVE ([0-9a-f]{12}) GPU [0-9.]+h")
    wrong = env.get("PHRASE_MODE") == "wrong"
    while True:
        if time.time() > deadline:
            proc.kill()
            break
        r, _, _ = select.select([proc.stdout], [], [], 1.0)
        if r:
            chunk = os.read(proc.stdout.fileno(), 65536)
            if not chunk:
                break
            buf += chunk
            m = phrase_re.search(buf)
            if m and answered["phrase"] is None:
                answered["phrase"] = m.group(0).decode()
                answer = "not the phrase" if wrong else answered["phrase"]
                os.write(master, answer.encode() + b"\n")
    proc.wait()
    os.close(master)
    return proc.returncode, buf.decode("utf-8", "replace"), answered["phrase"]


def test_interactive_wrong_phrase_refused_exit_3_no_approval_file(tree):
    env = _env(tree, CUDA_VISIBLE_DEVICES="0", PHRASE_MODE="wrong")
    rc, text, phrase = _interactive(tree, env)
    assert phrase is not None, text
    assert rc == 3, text
    assert not (tree / "approval" / "gpu_approval.json").exists()
    assert "did not match" in text


def test_interactive_correct_phrase_full_chain_pass_archive_scanned_token_absent(tree):
    env = _env(tree, CUDA_VISIBLE_DEVICES="0")
    rc, text, phrase = _interactive(tree, env)
    assert phrase is not None, text
    assert rc == 0, text
    approval = tree / "approval" / "gpu_approval.json"
    assert approval.exists() and stat.S_IMODE(approval.stat().st_mode) == 0o600
    token = json.loads(approval.read_text())["token"]
    assert token not in text                              # the transcript never shows the token
    run = next(p for p in (tree / "outputs").iterdir() if p.is_dir() and p.name.startswith("p3full_"))
    assert "STUB smoke PASS label=GPU_FULL" in (run / "logs" / "E_smoke.log").read_text()
    assert "STUB train done resume=False" in (run / "logs" / "F_train.log").read_text()
    archive = tree / "outputs" / f"{run.name}_results.tar.gz"
    assert archive.exists()
    with tarfile.open(archive, "r:gz") as tf:
        names = tf.getnames()
        assert not any("gpu_approval" in n or n.endswith(".token") for n in names)
        for m in tf.getmembers():
            if m.isfile():
                assert token.encode() not in tf.extractfile(m).read()
    assert (run / "launcher_summary.json").exists()
    summary = json.loads((run / "launcher_summary.json").read_text())
    assert summary["status"] == "PASS" and summary["exit_code"] == 0


def test_non_interactive_full_chain_then_resume_skips_smoke(tree):
    approval = tree / "approval" / "gpu_approval.json"
    token = "N" * 43
    cfg_sha = _sha(tree / "config" / "p3_full.yaml")
    approval.write_text(json.dumps({"token": token, "scope": "train_bev", "config_sha256": cfg_sha,
                                    "max_gpu_hours": 0.5}))
    approval.chmod(0o600)
    env = _env(tree, CUDA_VISIBLE_DEVICES="0", ORV_GPU_APPROVAL_TOKEN=token)
    r = _run(tree, ["--approve-gpu", "--mode", "full", "--non-interactive"], env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert token not in r.stdout and token not in r.stderr
    latest = (tree / "outputs" / "LATEST_full").read_text().strip()
    run = tree / "outputs" / latest
    assert (run / "launcher_summary.json").exists()
    # resume: the most recent run is resumed, smoke is not repeated, the trainer gets --resume
    r2 = _run(tree, ["--approve-gpu", "--mode", "full", "--non-interactive", "--resume"], env)
    assert r2.returncode == 0, r2.stdout + r2.stderr
    assert f"RESUMING run {latest}" in r2.stdout
    assert "already passed in this run, skipped" in r2.stdout
    assert "STUB train done resume=True" in (run / "logs" / "F_train.log").read_text()


def test_secret_leak_in_outputs_fails_scan_and_removes_archive(tree):
    approval = tree / "approval" / "gpu_approval.json"
    token = "L" * 43
    cfg_sha = _sha(tree / "config" / "p3_full.yaml")
    approval.write_text(json.dumps({"token": token, "scope": "train_bev", "config_sha256": cfg_sha,
                                    "max_gpu_hours": 0.5}))
    env = _env(tree, CUDA_VISIBLE_DEVICES="0", ORV_GPU_APPROVAL_TOKEN=token, STUB_LEAK="1")
    r = _run(tree, ["--approve-gpu", "--mode", "full", "--non-interactive"], env)
    assert r.returncode == 26, r.stdout + r.stderr
    assert token not in r.stdout + r.stderr
    run = next(p for p in (tree / "outputs").iterdir() if p.is_dir() and p.name.startswith("p3full_"))
    assert not (tree / "outputs" / f"{run.name}_results.tar.gz").exists()
    assert "leak.txt" in (run / "logs" / "secret_scan_tree.txt").read_text()


def test_cpu_mini_dev_mode_is_gated_and_labelled(tree):
    approval = tree / "approval" / "gpu_approval.json"
    token = "C" * 43
    cfg_sha = _sha(tree / "config" / "p3_full.yaml")
    approval.write_text(json.dumps({"token": token, "scope": "train_bev", "config_sha256": cfg_sha,
                                    "max_gpu_hours": 0.5}))
    env = _env(tree, ORV_GPU_APPROVAL_TOKEN=token)
    r = _run(tree, ["--approve-gpu", "--mode", "cpu-mini", "--device", "cpu", "--non-interactive"], env)
    assert r.returncode == 0, r.stdout + r.stderr
    runs = [p for p in (tree / "outputs").iterdir() if p.is_dir() and p.name.startswith("cpu-mini_")]
    assert len(runs) == 1
    assert "STUB train done resume=False label=CPU_MINI_DEV_ONLY" in (runs[0] / "logs" / "F_train.log").read_text()
    assert (tree / "outputs" / f"{runs[0].name}_results.tar.gz").exists()
    assert not (runs[0] / "gpu_usage.csv").exists() and not (runs[0] / "logs" / "gpu_usage.csv").exists()


def test_sigterm_to_launcher_is_forwarded_and_trainer_checkpoints(tree):
    """The launcher forwards SIGTERM to the running stage; the stage checkpoints and exits 10 (INTERRUPTED)."""
    import signal as _signal

    approval = tree / "approval" / "gpu_approval.json"
    token = "T" * 43
    cfg_sha = _sha(tree / "config" / "p3_full.yaml")
    approval.write_text(json.dumps({"token": token, "scope": "train_bev", "config_sha256": cfg_sha,
                                    "max_gpu_hours": 0.5}))
    env = _env(tree, CUDA_VISIBLE_DEVICES="0", ORV_GPU_APPROVAL_TOKEN=token, STUB_TRAP="1")
    proc = subprocess.Popen(["bash", str(tree / "train.sh"), "--approve-gpu", "--mode", "full", "--non-interactive"],
                            cwd=str(tree), env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    run = None
    deadline = time.time() + 120
    while time.time() < deadline:
        cands = [p for p in (tree / "outputs").iterdir() if p.is_dir() and p.name.startswith("p3full_")] \
            if (tree / "outputs").exists() else []
        if cands:
            run = cands[0]
            f = run / "logs" / "F_train.log"
            if f.exists() and "STUB train start" in f.read_text():
                break
        time.sleep(0.2)
    assert run is not None and "STUB train start" in (run / "logs" / "F_train.log").read_text()
    proc.send_signal(_signal.SIGTERM)
    out, _ = proc.communicate(timeout=120)
    assert proc.returncode == 10, out
    assert "signal TERM received" in out
    assert (run / "checkpoints" / "interrupted.pt").exists()
    summary = json.loads((run / "launcher_summary.json").read_text())
    assert summary["status"] == "INTERRUPTED" and summary["exit_code"] == 10
    stages = {s_["stage"]: s_["status"] for s_ in summary["stages"]}
    assert stages["F_train"] == "FAIL" and stages["G_evaluate"] == "SKIPPED"


def test_non_interactive_warns_loudly_when_approval_exceeds_config_cap(tmp_path):
    cfg = _write_config(tmp_path)
    approval = tmp_path / "approval" / "gpu_approval.json"
    approval.parent.mkdir(parents=True)
    token = "W" * 43
    approval.write_text(json.dumps({"token": token, "scope": "train_bev", "config_sha256": CFG_SHA,
                                    "max_gpu_hours": 5.0}))
    out = io.StringIO()
    rc = A.non_interactive_check(config_path=cfg, approval_file=approval, env={G.ENV_TOKEN: token}, out=out)
    assert rc == 0
    text = out.getvalue()
    assert "WARNING" in text and "EFFECTIVE cap is min(approval, config) = 0.5 h" in text
    assert token not in text


# ============================================================================ P3-G2-FIX D4, D5, D6 (launcher)

def _write_approval(tree: Path, token: str) -> None:
    approval = tree / "approval" / "gpu_approval.json"
    approval.write_text(json.dumps({"token": token, "scope": "train_bev",
                                    "config_sha256": _sha(tree / "config" / "p3_full.yaml"), "max_gpu_hours": 0.5}))
    approval.chmod(0o600)


def test_train_sh_traps_hup_on_the_same_graceful_path_as_term():
    """D4: an SSH drop (SIGHUP) must reach the stage as the graceful TERM path, not kill it without a checkpoint."""
    text = (RELEASE_SRC / "train.sh").read_text(encoding="utf-8")
    assert "trap 'on_signal HUP TERM' HUP" in text
    assert "trap 'on_signal TERM' TERM" in text
    assert "trap - INT TERM HUP" in text, "the EXIT path must clear every trapped signal"


def test_sighup_to_launcher_is_forwarded_like_sigterm_and_trainer_checkpoints(tree):
    """D4: the same contract as the SIGTERM test: the launcher forwards the stop to the stage; the stage checkpoints
    and exits 10 (INTERRUPTED). Simulates an SSH drop without nohup (the trap is active)."""
    import signal as _signal

    token = "H" * 43
    _write_approval(tree, token)
    env = _env(tree, CUDA_VISIBLE_DEVICES="0", ORV_GPU_APPROVAL_TOKEN=token, STUB_TRAP="1")
    proc = subprocess.Popen(["bash", str(tree / "train.sh"), "--approve-gpu", "--mode", "full", "--non-interactive"],
                            cwd=str(tree), env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    run = None
    deadline = time.time() + 120
    while time.time() < deadline:
        cands = [p for p in (tree / "outputs").iterdir() if p.is_dir() and p.name.startswith("p3full_")] \
            if (tree / "outputs").exists() else []
        if cands:
            run = cands[0]
            f = run / "logs" / "F_train.log"
            if f.exists() and "STUB train start" in f.read_text():
                break
        time.sleep(0.2)
    assert run is not None and "STUB train start" in (run / "logs" / "F_train.log").read_text()
    proc.send_signal(_signal.SIGHUP)
    out, _ = proc.communicate(timeout=120)
    assert proc.returncode == 10, out
    assert "signal HUP received" in out and "forwarding SIGTERM" in out
    assert (run / "checkpoints" / "interrupted.pt").exists()
    summary = json.loads((run / "launcher_summary.json").read_text())
    assert summary["status"] == "INTERRUPTED" and summary["exit_code"] == 10


def test_non_interactive_with_a_file_but_no_env_token_refuses_exit_3(tree):
    """D6: the enforcement point for non-interactive runs is train.sh: a token from the FILE alone never starts a run."""
    token = "F" * 43
    _write_approval(tree, token)
    env = _env(tree, CUDA_VISIBLE_DEVICES="0")               # no ORV_GPU_APPROVAL_TOKEN in the environment
    r = _run(tree, ["--approve-gpu", "--mode", "full", "--non-interactive"], env)
    text = r.stdout + r.stderr
    assert r.returncode == 3, text
    assert "ORV_GPU_APPROVAL_TOKEN set: no" in text and "approval file" in text
    assert token not in text
    for run in (tree / "outputs").iterdir():
        if run.is_dir():
            assert not (run / "logs" / "E_smoke.log").exists(), "no stage may start"


def test_gpu_children_get_pci_bus_order_the_preflight_path_and_a_recorded_gpu_identity(tree):
    """D5: CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES=<preflight index> reach the trainer; the preflight
    records the GPU's uuid and pci bus id (read-only query by the selected index); the token is in the child's
    environment only (the approval exec wrapper), never in the parent's output."""
    token = "P" * 43
    _write_approval(tree, token)
    env = _env(tree, CUDA_VISIBLE_DEVICES="0", ORV_GPU_APPROVAL_TOKEN=token)
    r = _run(tree, ["--approve-gpu", "--mode", "full", "--non-interactive"], env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert token not in r.stdout + r.stderr
    run = next(p for p in (tree / "outputs").iterdir() if p.is_dir() and p.name.startswith("p3full_"))
    seen = json.loads((run / "logs" / "stub_env_smoke.json").read_text())
    assert seen["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert seen["CUDA_VISIBLE_DEVICES"] == "0"
    assert seen["preflight"] and seen["preflight"].endswith("preflight.json")
    assert seen["token_in_env"] is True
    pf = json.loads((run / "preflight.json").read_text())
    assert pf["gpu"]["name"] == "NVIDIA GeForce RTX 4090"
    assert pf["gpu"]["uuid"].startswith("GPU-") and pf["gpu"]["pci_bus_id"] == "00000000:01:00.0"
    assert pf["gpu"]["target_rtx_4090"] is True and pf["gpu"]["name_matches_nvidia_smi_row"] is True
    assert "does not contain 4090" not in r.stdout


def test_a_gpu_that_is_not_a_4090_is_a_loud_warning_and_is_recorded_not_refused(tree):
    token = "Q" * 43
    _write_approval(tree, token)
    env = _env(tree, CUDA_VISIBLE_DEVICES="0", ORV_GPU_APPROVAL_TOKEN=token, FAKE_GPU_NAME="NVIDIA GeForce RTX 3090")
    r = _run(tree, ["--approve-gpu", "--mode", "full", "--non-interactive"], env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "WARNING: GPU name 'NVIDIA GeForce RTX 3090' does not contain 4090" in r.stdout
    run = next(p for p in (tree / "outputs").iterdir() if p.is_dir() and p.name.startswith("p3full_"))
    pf = json.loads((run / "preflight.json").read_text())
    assert pf["gpu"]["target_rtx_4090"] is False
    assert any("does not contain 4090" in w for w in pf.get("warnings", []))
