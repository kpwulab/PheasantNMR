"""What this computer offers, for the Projects
screen: CPU cores, memory, the NVIDIA cards (``nvidia-smi``), the free space of the disks the projects live on (and the user's quota when ``quota`` exists),
the Python that runs Pheasant NMR with numpy / scipy / torch. Every part is optional: what cannot be read is left out, nothing is installed or started."""
from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from typing import Dict, List, Optional


def _run(cmd: List[str], timeout: float = 4.0) -> Optional[str]:
    if not shutil.which(cmd[0]):
        return None
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def cpu() -> Dict:
    out = dict(logical=os.cpu_count() or 1, physical=None, model=platform.processor() or None)
    try:
        model, phys = None, set()
        core = sock = None
        for line in open("/proc/cpuinfo"):
            k, _, v = line.partition(":")
            k, v = k.strip(), v.strip()
            if k == "model name" and not model:
                model = v
            elif k == "physical id":
                sock = v
            elif k == "core id":
                core = v
                phys.add((sock, core))
        out["model"] = model or out["model"]
        out["physical"] = len(phys) or None
    except OSError:
        s = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        if s:
            out["model"] = s.strip()
        s = _run(["sysctl", "-n", "hw.physicalcpu"])
        if s and s.strip().isdigit():
            out["physical"] = int(s)
    return out


def memory() -> Dict:
    """total and available memory (GB)"""
    try:
        m = {}
        for line in open("/proc/meminfo"):
            k, _, v = line.partition(":")
            m[k] = int(v.split()[0]) / 1024 ** 2
        return dict(total_gb=round(m["MemTotal"], 1), available_gb=round(m.get("MemAvailable", m.get("MemFree", 0)), 1))
    except (OSError, KeyError, ValueError):                         # macOS / Windows (memguard, which also knows the available memory there)
        from .memguard import GB, _mac, _windows
        try:
            t, a = _mac() if sys.platform == "darwin" else (_windows() if os.name == "nt" else (None, None))
        except Exception:
            t, a = None, None
        return dict(total_gb=round(t / GB, 1), available_gb=round(a / GB, 1) if a else None) if t else {}


def gpus() -> List[Dict]:
    s = _run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu,driver_version", "--format=csv,noheader,nounits"])
    out = []
    for line in (s or "").splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 6:
            continue
        try:
            out.append(dict(index=int(p[0]), name=p[1], memory_gb=round(float(p[2]) / 1024, 1), used_gb=round(float(p[3]) / 1024, 1), busy=int(float(p[4])), driver=p[5]))
        except ValueError:
            continue
    return out


def disks(folders: List[str]) -> List[Dict]:
    """free space of the disks that hold ``folders`` (one row per disk)"""
    seen, out = set(), []
    for f in folders:
        f = os.path.realpath(os.path.expanduser(f))
        while f and not os.path.isdir(f):
            f = os.path.dirname(f)
        if not f:
            continue
        try:
            st = os.stat(f)
            u = shutil.disk_usage(f)
        except OSError:
            continue
        if st.st_dev in seen:
            continue
        seen.add(st.st_dev)
        out.append(dict(folder=f, total_gb=round(u.total / 1024 ** 3), free_gb=round(u.free / 1024 ** 3), used_pct=round(100 * (u.total - u.free) / u.total) if u.total else None))
    return out


def quota() -> Optional[str]:
    """the user's disk quota as ``quota -s`` prints it (None when there is no quota command or no quota)"""
    s = _run(["quota", "-s", "-w"])
    if not s or "none" in s.lower() and len(s.splitlines()) <= 1:
        return None
    return s.strip() or None


def _version(mod: str) -> Optional[str]:
    if importlib.util.find_spec(mod) is None:
        return None
    try:
        from importlib.metadata import version
        return version(mod)
    except Exception:
        return "installed"


def python() -> Dict:
    return dict(version=platform.python_version(), executable=sys.executable, numpy=_version("numpy"), scipy=_version("scipy"), torch=_version("torch"))


def summary(folders: Optional[List[str]] = None) -> Dict:
    return dict(host=platform.node(), os="%s %s" % (platform.system(), platform.release()), cpu=cpu(), memory=memory(), gpus=gpus(),
                disks=disks([os.path.expanduser("~")] + list(folders or [])), quota=quota(), python=python())
