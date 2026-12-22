"""How much memory the computer has, so that the big operations (3D picking, fitting, the cube cache of the Strips) stay inside it. A laptop with 8 GB must be able to run
Pheasant NMR: a heavy operation is cut down or refused with a message that says what to change, instead of filling the memory (the system then swaps, or kills the session).

Linux reads ``/proc/meminfo``, macOS ``sysctl`` and ``vm_stat``, Windows ``GlobalMemoryStatusEx``; elsewhere nothing is known (``None``) and the operations run as before. ``PHEASANT_MEM_GB`` overrides what is
available (to try a small machine, or to keep Pheasant NMR to a share of a big one).
"""
from __future__ import annotations

import os
import subprocess
import sys

from . import userdirs

GB = float(2 ** 30)


def _linux():
    out = {}
    with open("/proc/meminfo") as fh:
        for ln in fh:
            k, _, v = ln.partition(":")
            if k in ("MemTotal", "MemAvailable", "MemFree"):
                out[k] = int(v.split()[0]) * 1024
    return out.get("MemTotal"), out.get("MemAvailable", out.get("MemFree"))


def _mac():
    total = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
    txt = subprocess.check_output(["vm_stat"], text=True)
    page = 4096
    free = 0
    for ln in txt.splitlines():
        if "page size of" in ln:
            page = int(ln.split("page size of")[1].split()[0])
        if ln.startswith(("Pages free", "Pages inactive", "Pages speculative")):
            free += int(ln.split(":")[1].strip().rstrip("."))
    return total, free * page


def _windows():
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):     # type: ignore[attr-defined]
        return None, None
    return int(m.ullTotalPhys), int(m.ullAvailPhys)


def memory():
    """(total, available) bytes of the computer, None where it is not known; ``PHEASANT_MEM_GB`` sets both limits (available = that, total = the smaller one)."""
    try:
        total, avail = _linux() if os.path.exists("/proc/meminfo") else (_mac() if sys.platform == "darwin" else (_windows() if os.name == "nt" else (None, None)))
    except Exception:
        total, avail = None, None
    v = (userdirs.env("PHEASANT_MEM_GB") or "").strip()
    try:
        if v and float(v) > 0:
            cap = int(float(v) * GB)
            total = min(total, cap) if total else cap
            avail = min(avail, cap) if avail else cap
    except ValueError:
        pass
    return total, avail


def available() -> int | None:
    return memory()[1]


def budget(fraction: float = 0.5, floor: int = 256 * 2 ** 20) -> int | None:
    """What one operation may use: ``fraction`` of the memory that is available now (at least ``floor``), None when it is not known."""
    a = available()
    return None if a is None else max(int(fraction * a), floor)


def check(need: int, what: str, fraction: float = 0.6) -> None:
    """Raise a ``MemoryError`` with a plain message when ``need`` bytes are more than ``fraction`` of the available memory."""
    a = available()
    if a is not None and need > fraction * a:
        raise MemoryError("%s needs about %.1f GB and %.1f GB are free on this computer: close other programs, use a smaller region, or a computer with more memory (PHEASANT_MEM_GB can change what Pheasant NMR takes to be free)"
                          % (what, need / GB, a / GB))


def cache_bytes() -> int:
    """How much memory the cubes kept for the Strips may take together: a quarter of the memory of the computer (at least 400 MB)."""
    t = memory()[0]
    return max(int(0.25 * t), 400 * 2 ** 20) if t else 3 * 400 * 2 ** 20
