"""Hardware, driver/CUDA and torch checks for the P3 remote GPU release.

Two parts, with different dependencies:

* Stdlib only (runs with the system ``python3`` before any venv exists): parsing of ``nvidia-smi`` text output,
  ``/proc/meminfo``, CUDA index selection and the preflight decision. Everything here is a pure function over text
  or numbers, so it is testable with MOCK ``nvidia-smi`` output files.
* ``torch_check`` imports torch lazily and runs only inside the release venv (``setup_env.sh``) or after it.

Rules (each one is a documented, logged decision; see docs/P3_REMOTE_GPU_RUNBOOK.md section 4):

* Memory of the GPU, never of system RAM: VRAM comes from ``nvidia-smi memory.total`` (the 64 GB reported for the
  workstation is system RAM and is only recorded).
* Busy GPU: refused when ``memory.used`` > ``GPU_IDLE_MEM_MAX_MIB`` or utilization > ``GPU_IDLE_UTIL_MAX_PCT`` or any
  compute process is listed. The only override is the operator flag ``--allow-busy-gpu REASON`` (train.sh), which is
  written into the run record. Nothing here kills, signals or touches another process.
* CUDA index: the highest candidate wheel CUDA version that does not exceed the driver's maximum CUDA version
  (``CUDA Version: X.Y`` in the ``nvidia-smi`` header), and whose minimum driver is satisfied.
* Architecture coverage (torch_check): the device capability (e.g. RTX 4090 = Ada = 8.9 = sm_89) must be covered by
  the wheel: ``sm_89`` in the arch list, or an ``sm_8N`` cubin with N <= 9 (same major, binary-compatible upward), or a
  ``compute_NN`` PTX with NN <= 89 (JIT-compiled by the driver).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "TORCH_PIN",
    "CUDA_CANDIDATES",
    "GPU_IDLE_MEM_MAX_MIB_DEFAULT",
    "GPU_IDLE_UTIL_MAX_PCT_DEFAULT",
    "MIN_FREE_GB_RELEASE_DIR",
    "MIN_RAM_GB_WARN",
    "parse_gpu_csv",
    "parse_cuda_header",
    "parse_compute_apps",
    "parse_meminfo_gb",
    "parse_version_tuple",
    "driver_major",
    "candidates_for_driver",
    "capability_from_name",
    "arch_coverage",
    "default_own_cap_mib",
    "evaluate_preflight",
    "torch_check",
]

#: The reviewed torch version (runs/p3g0/gpu_bundle/requirements-gpu.lock.txt). Base version; the local tag is chosen.
TORCH_PIN = "2.14.1"
PYTORCH_INDEX = "https://download.pytorch.org/whl"

#: (tag, wheel CUDA (major, minor), minimum driver major). Descending. Index availability of torch 2.14.1 for each tag
#: is UNVERIFIED here (no network): setup_env.sh tries them in order and records the one that worked.
#: The minimum-driver column is from NVIDIA's CUDA release notes as recalled (UNVERIFIED in this environment); it is
#: a secondary guard only: the driver's own CUDA header is the primary check.
CUDA_CANDIDATES: Tuple[Tuple[str, Tuple[int, int], int], ...] = (
    ("cu130", (13, 0), 580),
    ("cu129", (12, 9), 575),
    ("cu128", (12, 8), 570),
    ("cu126", (12, 6), 560),
    ("cu124", (12, 4), 550),
    ("cu121", (12, 1), 530),
    ("cu118", (11, 8), 520),
)

GPU_IDLE_MEM_MAX_MIB_DEFAULT = 1024  # ASSUMPTION: a desktop session on a shared workstation uses a few hundred MiB
GPU_IDLE_UTIL_MAX_PCT_DEFAULT = 20  # ASSUMPTION
OWN_CAP_FRACTION = 0.92  # monitor rule: our own process may use at most 92 % of the GPU's total VRAM
MIN_FREE_GB_RELEASE_DIR = 12.0  # ASSUMPTION: torch CUDA wheel and nvidia runtime libraries unpacked (several GB)
MIN_RAM_GB_WARN = 16.0  # WARN only
MIN_DRIVER_MAJOR_ANY = 520  # below this no candidate wheel is supported
MIN_CAPABILITY = (7, 5)

#: Name fragments -> compute capability. Used ONLY when nvidia-smi does not report compute_cap.
_CAPABILITY_BY_NAME: Tuple[Tuple[str, Tuple[int, int]], ...] = (
    ("RTX 4090", (8, 9)), ("RTX 4080", (8, 9)), ("RTX 4070", (8, 9)), ("RTX 4060", (8, 9)), ("L40", (8, 9)),
    ("RTX 3090", (8, 6)), ("RTX 3080", (8, 6)), ("RTX 3070", (8, 6)), ("RTX 3060", (8, 6)), ("RTX 3050", (8, 6)),
    ("A100", (8, 0)), ("A10", (8, 6)), ("H100", (9, 0)), ("H200", (9, 0)),
)

_NA = {"", "[N/A]", "N/A", "[Not Supported]", "[Unknown Error]"}


def _num(tok: str) -> Optional[float]:
    tok = (tok or "").strip()
    if tok in _NA:
        return None
    try:
        return float(tok)
    except ValueError:
        return None


def parse_version_tuple(text: str) -> Tuple[int, int]:
    """'13.0' -> (13, 0). Raises ValueError on anything else."""
    m = re.fullmatch(r"\s*(\d+)\.(\d+)\s*", str(text))
    if not m:
        raise ValueError(f"not a major.minor version: {text!r}")
    return int(m.group(1)), int(m.group(2))


def driver_major(driver_version: Optional[str]) -> Optional[int]:
    m = re.match(r"\s*(\d+)\.", str(driver_version or ""))
    return int(m.group(1)) if m else None


def parse_gpu_csv(text: str) -> List[Dict[str, Any]]:
    """Parse ``nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu,compute_cap
    --format=csv,noheader,nounits`` (or the 5-field variant without compute_cap). One dict per GPU, in nvidia-smi
    order (= index order). Unknown or N/A values become None. A line with fewer than 5 fields is an error."""
    gpus: List[Dict[str, Any]] = []
    for line in (text or "").splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            raise ValueError(f"unexpected nvidia-smi --query-gpu line (need >= 5 fields): {line!r}")
        cap = parts[5] if len(parts) > 5 else ""  # older drivers: the 5-field query has no compute_cap
        cap_val: Optional[Tuple[int, int]] = None
        if cap not in _NA:
            try:
                cap_val = parse_version_tuple(cap)
            except ValueError:
                cap_val = None
        gpus.append({
            "index": len(gpus),
            "name": parts[0],
            "driver_version": parts[1] if parts[1] not in _NA else None,
            "mem_total_mib": _num(parts[2]),
            "mem_used_mib": _num(parts[3]),
            "util_pct": _num(parts[4]),
            "compute_cap": cap_val,
        })
    return gpus


def parse_cuda_header(text: str) -> Optional[Tuple[int, int]]:
    """The driver's maximum CUDA version from the plain ``nvidia-smi`` header.

    Older drivers print 'CUDA Version: 13.0'; driver 615 and later print 'CUDA UMD Version: 13.4' (the same value,
    renamed; seen on a vast.ai RTX 4090 box, 2026-12-20).
    """
    m = re.search(r"CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)", text or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def parse_compute_apps(text: str) -> List[Dict[str, Any]]:
    """Parse ``nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits``.
    'No running processes found' or an empty output means no compute process."""
    apps: List[Dict[str, Any]] = []
    for line in (text or "").splitlines():
        s = line.strip()
        if not s or "no running processes" in s.lower():
            continue
        parts = [p.strip() for p in s.split(",")]
        try:
            pid: Optional[int] = int(parts[0])
        except ValueError:
            pid = None
        apps.append({
            "pid": pid,
            "process_name": parts[1] if len(parts) > 1 else "",
            "used_mib": _num(parts[2]) if len(parts) > 2 else None,
        })
    return apps


def parse_meminfo_gb(text: str) -> Optional[float]:
    """MemTotal from /proc/meminfo text, in GiB (system RAM, not VRAM)."""
    m = re.search(r"^MemTotal:\s+(\d+)\s+kB", text or "", re.MULTILINE)
    return round(int(m.group(1)) / (1024 * 1024), 2) if m else None


def candidates_for_driver(driver_cuda: Optional[Tuple[int, int]], driver_major_: Optional[int],
                          candidates: Sequence[Tuple[str, Tuple[int, int], int]] = CUDA_CANDIDATES
                          ) -> List[Dict[str, Any]]:
    """Candidate wheel tags the driver can run, highest first. Empty list if none (or driver unknown)."""
    if driver_cuda is None:
        return []
    out = []
    for tag, cuda, min_drv in candidates:
        if cuda <= driver_cuda and (driver_major_ or 0) >= min_drv:
            out.append({"tag": tag, "cuda": f"{cuda[0]}.{cuda[1]}", "min_driver_major": min_drv,
                        "index_url": f"{PYTORCH_INDEX}/{tag}"})
    return out


def capability_from_name(name: str) -> Optional[Tuple[int, int]]:
    for frag, cap in _CAPABILITY_BY_NAME:
        if frag in (name or ""):
            return cap
    return None


def arch_coverage(capability: Tuple[int, int], arch_list: Sequence[str]) -> Tuple[bool, str]:
    """Does the torch build contain code the device can run? Returns (ok, rule that matched)."""
    major, minor = capability
    dev = major * 10 + minor
    arch = set(arch_list or [])
    if f"sm_{dev}" in arch:
        return True, f"exact cubin sm_{dev}"
    for a in sorted(arch):
        m = re.fullmatch(r"sm_(\d+)", a)
        if m and int(m.group(1)) // 10 == major and int(m.group(1)) <= dev:
            return True, f"cubin {a} (same major, binary-compatible with sm_{dev})"
    for a in sorted(arch):
        m = re.fullmatch(r"compute_(\d+)", a)
        if m and int(m.group(1)) <= dev:
            return True, f"PTX {a} (JIT-compiled by the driver for sm_{dev})"
    return False, f"no cubin or PTX covering sm_{dev}"


def default_own_cap_mib(total_mib: Optional[float]) -> Optional[int]:
    """The monitor's cap for OUR process: a physical guard, not the training budget (config budget.max_vram_gb is
    the trainer's own guard). None if the total is unknown."""
    if not total_mib:
        return None
    return int(total_mib * OWN_CAP_FRACTION)


def _check(name: str, status: str, detail: str) -> Dict[str, str]:
    return {"name": name, "status": status, "detail": detail}


def evaluate_preflight(
    *,
    gpus: List[Dict[str, Any]],
    apps: List[Dict[str, Any]],
    driver_cuda: Optional[Tuple[int, int]],
    meminfo_text: str,
    os_name: str,
    machine: str,
    python_version: str,
    disk_free_gb: Optional[float],
    visible_devices: Optional[str],
    idle_mem_max_mib: float = GPU_IDLE_MEM_MAX_MIB_DEFAULT,
    idle_util_max_pct: float = GPU_IDLE_UTIL_MAX_PCT_DEFAULT,
    busy_override_reason: Optional[str] = None,
    min_free_gb: float = MIN_FREE_GB_RELEASE_DIR,
    measured_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Pure decision over parsed facts. ``result`` is PASS only if no check is FAIL. A busy-GPU finding is
    recorded as OVERRIDDEN (not PASS) when a non-empty operator reason is given."""
    checks: List[Dict[str, str]] = []
    failed = False

    def add(name: str, status: str, detail: str) -> None:
        nonlocal failed
        checks.append(_check(name, status, detail))
        if status == "FAIL":
            failed = True

    # ---- host
    add("os_arch", "PASS" if (os_name == "Linux" and machine in ("x86_64", "amd64"))
        else "FAIL", f"os={os_name} arch={machine} (need Linux x86_64 for the cuXYZ wheels)")
    try:
        pv = parse_version_tuple(".".join(python_version.split(".")[:2]))
    except ValueError:
        pv = None
    if pv is not None and pv >= (3, 10):
        add("python", "PASS", f"python {python_version} (>= 3.10; the pin is 3.10.12)")
    else:
        add("python", "FAIL", f"python {python_version!r} (need >= 3.10)")
    ram = parse_meminfo_gb(meminfo_text)
    if ram is None:
        add("system_ram", "WARN", "MemTotal unreadable (informational only)")
    elif ram < MIN_RAM_GB_WARN:
        add("system_ram", "WARN", f"{ram} GiB system RAM (< {MIN_RAM_GB_WARN}; informational, the trainer is VRAM bound)")
    else:
        add("system_ram", "PASS", f"{ram} GiB system RAM (informational; VRAM is checked separately)")
    if disk_free_gb is None:
        add("disk_free", "FAIL", "free disk unreadable")
    elif disk_free_gb < min_free_gb:
        add("disk_free", "FAIL", f"{disk_free_gb:.1f} GB free < {min_free_gb} GB (torch CUDA wheels and runtime)")
    else:
        add("disk_free", "PASS", f"{disk_free_gb:.1f} GB free (>= {min_free_gb} GB)")

    # ---- GPU selection
    selected: Optional[Dict[str, Any]] = None
    if not gpus:
        add("gpu_present", "FAIL", "nvidia-smi reports no GPU (or is not installed)")
    else:
        if len(gpus) == 1:
            selected = gpus[0]
        elif visible_devices not in (None, ""):
            idxs = [s.strip() for s in visible_devices.split(",") if s.strip()]
            if len(idxs) == 1 and idxs[0].isdigit() and int(idxs[0]) < len(gpus):
                selected = gpus[int(idxs[0])]
        if selected is None:
            add("gpu_present", "FAIL", f"{len(gpus)} GPUs visible: set CUDA_VISIBLE_DEVICES=<one index> and re-run")
        else:
            add("gpu_present", "PASS", f"one GPU selected: index {selected['index']} {selected['name']}")

    cap: Optional[Tuple[int, int]] = None
    if selected is not None:
        total = selected.get("mem_total_mib")
        if total:
            add("vram_total", "PASS", f"{total:.0f} MiB VRAM on the GPU (system RAM is not VRAM)")
        else:
            add("vram_total", "FAIL", "GPU memory.total unreadable")
        cap = selected.get("compute_cap")
        if cap is None:
            cap = capability_from_name(selected["name"])
            if cap is None:
                add("compute_capability", "WARN", "compute_cap not reported and the name is not in the table: "
                    "torch_check will verify on the device")
            else:
                add("compute_capability", "WARN", f"compute_cap not reported; name table gives {cap[0]}.{cap[1]} "
                    "(torch_check verifies on the device)")
        else:
            if cap >= MIN_CAPABILITY:
                add("compute_capability", "PASS", f"{cap[0]}.{cap[1]} (sm_{cap[0]}{cap[1]})")
            else:
                add("compute_capability", "FAIL", f"{cap[0]}.{cap[1]} < {MIN_CAPABILITY[0]}.{MIN_CAPABILITY[1]}")

    # ---- driver and CUDA
    dmaj = driver_major(selected.get("driver_version") if selected else None)
    if selected is None:
        add("driver", "FAIL", "no selected GPU, driver not evaluated")
    elif dmaj is None:
        add("driver", "FAIL", "driver version unreadable")
    elif dmaj < MIN_DRIVER_MAJOR_ANY:
        add("driver", "FAIL", f"driver {selected['driver_version']} (major {dmaj}) < {MIN_DRIVER_MAJOR_ANY}: too old")
    else:
        add("driver", "PASS", f"driver {selected['driver_version']} (major {dmaj})")

    cands = candidates_for_driver(driver_cuda, dmaj)
    if driver_cuda is None:
        add("driver_cuda_max", "FAIL", "driver CUDA version not in the nvidia-smi header: cannot choose a torch index")
    else:
        add("driver_cuda_max", "PASS", f"driver supports CUDA up to {driver_cuda[0]}.{driver_cuda[1]}")
    if driver_cuda is not None and not cands:
        add("cuda_index", "FAIL", f"no candidate torch index <= driver CUDA {driver_cuda[0]}.{driver_cuda[1]}")
    elif cands:
        add("cuda_index", "PASS", f"candidates for this driver (highest first): " + ", ".join(c["tag"] for c in cands))

    # ---- busy GPU (read-only facts; never a kill)
    busy: List[str] = []
    if selected is not None:
        used = selected.get("mem_used_mib")
        if used is None:
            busy.append("memory.used unreadable")
        elif used > idle_mem_max_mib:
            busy.append(f"memory.used {used:.0f} MiB > idle max {idle_mem_max_mib:.0f} MiB")
        util = selected.get("util_pct")
        if util is not None and util > idle_util_max_pct:
            busy.append(f"utilization {util:.0f} % > idle max {idle_util_max_pct:.0f} %")
    if apps:
        busy.append("compute processes on the GPU: " + "; ".join(
            f"pid={a.get('pid')} name={a.get('process_name')} used={a.get('used_mib')} MiB" for a in apps))
    override = None
    if busy:
        reason = (busy_override_reason or "").strip()
        if reason:
            add("gpu_idle", "OVERRIDDEN", "BUSY (" + " | ".join(busy) + f"); operator override: {reason}")
            override = {"reason": reason, "busy_findings": busy}
        else:
            add("gpu_idle", "FAIL", "BUSY: " + " | ".join(busy)
                + " (refused; rerun with --allow-busy-gpu \"<reason>\" only if the other workload is known and allowed)")
    else:
        add("gpu_idle", "PASS", f"idle: memory.used <= {idle_mem_max_mib:.0f} MiB, utilization <= "
            f"{idle_util_max_pct:.0f} %, no compute process")

    result = "FAIL" if failed else "PASS"
    return {
        "schema": "orv.p3.preflight.v1",
        "label": "MEASURED_ON_TARGET_HOST" if gpus else "NO_GPU_REPORTED",
        "result": result,
        "measured_utc": measured_utc,
        "checks": checks,
        "host": {"os": os_name, "machine": machine, "python": python_version, "ram_gib": ram,
                 "disk_free_gb": disk_free_gb},
        "gpu": None if selected is None else {
            "index": selected["index"], "name": selected["name"], "vram_total_mib": selected.get("mem_total_mib"),
            "vram_used_mib_before_launch": selected.get("mem_used_mib"), "driver_version": selected.get("driver_version"),
            "compute_capability": None if cap is None else f"{cap[0]}.{cap[1]}",
            "gpus_visible": len(gpus),
        },
        "cuda": {
            "driver_max_cuda": None if driver_cuda is None else f"{driver_cuda[0]}.{driver_cuda[1]}",
            "candidates": cands,
            "selected_candidate": cands[0] if cands else None,
            "note": "candidate index availability for torch 2.14.1 is UNVERIFIED until setup_env.sh installs it",
        },
        "compute_apps_seen": len(apps),
        "override": override,
    }


def torch_check(*, expected_torch: str = TORCH_PIN, require_cuda: bool = True) -> Dict[str, Any]:
    """Post-install check inside the release venv. Imports torch (lazy). Never trains, never allocates more than a
    4x4 matrix. Returns a dict with ``ok`` and per-check details; callers map ``ok`` to the exit code."""
    out: Dict[str, Any] = {"schema": "orv.p3.torch_check.v1", "checks": [], "ok": False}

    def add(name: str, ok: bool, detail: str) -> None:
        out["checks"].append({"name": name, "status": "PASS" if ok else "FAIL", "detail": detail})

    try:
        import torch  # noqa: WPS433 - lazy on purpose
    except Exception as exc:  # pragma: no cover - environment dependent
        add("torch_import", False, f"import failed: {type(exc).__name__}: {exc}")
        return out
    add("torch_import", True, f"torch {torch.__version__}")
    out["torch_version"] = str(torch.__version__)
    base = str(torch.__version__).split("+")[0]
    add("torch_pin", base == expected_torch, f"base version {base} (pin {expected_torch})")
    out["cuda_build"] = getattr(torch.version, "cuda", None)
    if not require_cuda:
        add("cpu_mode", True, f"CPU mode: torch.version.cuda={out['cuda_build']} (CUDA not required)")
        out["ok"] = all(c["status"] == "PASS" for c in out["checks"])
        return out
    add("cuda_build", out["cuda_build"] is not None, f"torch.version.cuda={out['cuda_build']} (None = CPU build)")
    avail = bool(torch.cuda.is_available())
    add("cuda_available", avail, f"torch.cuda.is_available()={avail}")
    if not avail or out["cuda_build"] is None:
        out["ok"] = False
        return out
    count = torch.cuda.device_count()
    add("device_count", count >= 1, f"device_count={count}")
    name = torch.cuda.get_device_name(0)
    cap = tuple(torch.cuda.get_device_capability(0))
    out["device_name"] = name
    out["device_capability"] = f"{cap[0]}.{cap[1]}"
    add("device_capability", cap >= MIN_CAPABILITY, f"{name} capability {cap[0]}.{cap[1]}")
    arch = list(torch.cuda.get_arch_list())
    out["arch_list"] = arch
    ok_arch, rule = arch_coverage(cap, arch)
    add("arch_coverage", ok_arch, f"{rule}; arch list = {' '.join(arch) if arch else '(empty)'}")
    try:
        a = torch.ones((4, 4), device="cuda")
        b = a @ a
        val = float(b[0, 0].item())
        add("cuda_matmul", abs(val - 4.0) < 1e-6, f"4x4 matmul on device, element [0,0]={val}")
    except Exception as exc:
        add("cuda_matmul", False, f"CUDA matmul failed: {type(exc).__name__}: {exc}")
    out["ok"] = all(c["status"] == "PASS" for c in out["checks"])
    return out


# ----------------------------------------------------------------------------- CLI

def _read(path: Optional[str]) -> str:
    if not path:
        return ""
    p = Path(path)
    return p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""


def _cmd_preflight(a: argparse.Namespace) -> int:
    gpus = parse_gpu_csv(_read(a.gpu_csv))
    apps = parse_compute_apps(_read(a.apps_csv))
    driver_cuda = parse_cuda_header(_read(a.header))
    report = evaluate_preflight(
        gpus=gpus, apps=apps, driver_cuda=driver_cuda, meminfo_text=_read(a.meminfo),
        os_name=a.os_name, machine=a.machine, python_version=a.python_version,
        disk_free_gb=a.disk_free_gb, visible_devices=a.visible_devices,
        idle_mem_max_mib=a.idle_mem_max_mib, idle_util_max_pct=a.idle_util_max_pct,
        busy_override_reason=a.busy_override_reason, min_free_gb=a.min_free_gb,
        measured_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for c in report["checks"]:
        print(f"{c['status']:<10} {c['name']:<20} {c['detail']}")
    print(f"PREFLIGHT RESULT: {report['result']} -> {a.out}")
    return 0 if report["result"] == "PASS" else 21


def _cmd_candidates(a: argparse.Namespace) -> int:
    cuda = parse_version_tuple(a.driver_cuda) if a.driver_cuda else None
    for c in candidates_for_driver(cuda, driver_major(a.driver_version)):
        print(f"{c['tag']}\t{c['index_url']}\t{c['cuda']}")
    return 0


def _cmd_env_record(a: argparse.Namespace) -> int:
    tc = json.loads(Path(a.torch_check).read_text(encoding="utf-8")) if Path(a.torch_check).exists() else {}
    rec = {
        "schema": "orv.p3.environment.v1",
        "env_mode": a.env_mode,
        "device_flavor": a.device,
        "python": a.python,
        "python_version": a.python_version,
        "torch_pin": TORCH_PIN,
        "torch_version": tc.get("torch_version"),
        "torch_cuda_build": tc.get("cuda_build"),
        "device_name": tc.get("device_name"),
        "device_capability": tc.get("device_capability"),
        "cuda_index_tag": a.index_tag or None,
        "cuda_index_url": a.index_url or None,
        "wheelhouse": a.wheelhouse or None,
        "requirements_lock_sha256": a.lock_sha256,
        "torch_check_ok": bool(tc.get("ok")),
        "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "label": ("DEV_REUSED_ENV (developer override; not the release venv)" if a.env_mode == "DEV_REUSED_ENV"
                  else "RELEASE_VENV"),
        "unverified": ["torch 2.14.1 availability on the selected index (verified only by the successful install "
                       "and torch-check on the target host)"],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"environment record: {a.out} (env_mode={a.env_mode})")
    return 0


def _cmd_torch_check(a: argparse.Namespace) -> int:
    res = torch_check(expected_torch=a.expected_torch, require_cuda=not a.cpu)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for c in res["checks"]:
        print(f"{c['status']:<5} {c['name']:<18} {c['detail']}")
    print(f"TORCH CHECK: {'PASS' if res['ok'] else 'FAIL'}")
    return 0 if res["ok"] else 22


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m openrealityview.release.env_check")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("preflight", help="decide the GPU preflight from nvidia-smi text captures")
    p.add_argument("--gpu-csv")
    p.add_argument("--apps-csv")
    p.add_argument("--header")
    p.add_argument("--meminfo", default="/proc/meminfo")
    p.add_argument("--os-name", default=platform.system())
    p.add_argument("--machine", default=platform.machine())
    p.add_argument("--python-version", default=platform.python_version())
    p.add_argument("--disk-free-gb", type=float, default=None)
    p.add_argument("--visible-devices", default=os.environ.get("CUDA_VISIBLE_DEVICES"))
    p.add_argument("--idle-mem-max-mib", type=float, default=GPU_IDLE_MEM_MAX_MIB_DEFAULT)
    p.add_argument("--idle-util-max-pct", type=float, default=GPU_IDLE_UTIL_MAX_PCT_DEFAULT)
    p.add_argument("--busy-override-reason", default="")
    p.add_argument("--min-free-gb", type=float, default=MIN_FREE_GB_RELEASE_DIR)
    p.add_argument("--out", required=True)
    p.set_defaults(func=_cmd_preflight)

    c = sub.add_parser("cuda-candidates", help="print candidate torch indices for a driver (tag, url, cuda)")
    c.add_argument("--driver-cuda", default="")
    c.add_argument("--driver-version", default="")
    c.set_defaults(func=_cmd_candidates)

    t = sub.add_parser("torch-check", help="post-install torch/CUDA check (run inside the release venv)")
    t.add_argument("--out", required=True)
    t.add_argument("--expected-torch", default=TORCH_PIN)
    t.add_argument("--cpu", action="store_true", help="CPU mode: torch import and pin only")
    t.set_defaults(func=_cmd_torch_check)

    e = sub.add_parser("env-record", help="write environment.json from the torch-check result")
    e.add_argument("--out", required=True)
    e.add_argument("--torch-check", required=True)
    e.add_argument("--env-mode", required=True, choices=["RELEASE_VENV", "DEV_REUSED_ENV"])
    e.add_argument("--device", required=True, choices=["cuda", "cpu"])
    e.add_argument("--python", required=True)
    e.add_argument("--python-version", default="")
    e.add_argument("--index-tag", default="")
    e.add_argument("--index-url", default="")
    e.add_argument("--wheelhouse", default="")
    e.add_argument("--lock-sha256", default="")
    e.set_defaults(func=_cmd_env_record)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
