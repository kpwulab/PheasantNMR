"""Processes and links that work the same on Linux, macOS and Windows.

* ``detached``: the keyword arguments of ``subprocess.Popen`` that start a worker in its own process group (POSIX: a new session; Windows: a new process group),
  so that the worker and its children can be ended together, and a Ctrl-C in the terminal of the server does not reach it.
* ``alive(pid)``: is the process there? (Windows: ``os.kill(pid, 0)`` would END the process, so it is asked through the Windows API instead.)
* ``end_group(pid, force)``: end a worker started with ``detached`` and its children (POSIX: SIGTERM / SIGKILL to its process group; Windows: ``taskkill /T``).
  A pid of 0 or 1 is never signalled (``killpg(0)`` would hit the caller's own group: the server).
* ``link(src, dst)``: a symbolic link, with a message that says what to turn on where Windows does not allow one.
"""
from __future__ import annotations

import os
import signal
import subprocess

WINDOWS = os.name == "nt"


def detached() -> dict:
    if WINDOWS:
        return dict(creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200))
    return dict(start_new_session=True)


def alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if WINDOWS:
        try:
            import ctypes
            k32 = ctypes.windll.kernel32                                           # type: ignore[attr-defined]
            h = k32.OpenProcess(0x1000, False, pid)                                # PROCESS_QUERY_LIMITED_INFORMATION
            if not h:
                return False
            code = ctypes.c_ulong()
            ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
            k32.CloseHandle(h)
            return (not ok) or code.value == 259                                   # STILL_ACTIVE
        except Exception:
            return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    try:                                                                           # Linux: a zombie (ended, not yet collected) is not alive
        with open("/proc/%d/status" % pid) as fh:
            return "zombie" not in fh.read().lower()
    except OSError:
        return True


def end_group(pid: int, force: bool = False) -> bool:
    """True when a signal / taskkill was sent."""
    try:
        pid = int(pid or 0)
    except (TypeError, ValueError):
        return False
    if pid <= 1:
        return False
    if WINDOWS:
        try:
            r = subprocess.run(["taskkill", "/PID", str(pid), "/T"] + (["/F"] if force else []), capture_output=True, timeout=20)
            if r.returncode != 0 and not force:                                    # a console program ignores the polite request: end it
                r = subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, timeout=20)
            return r.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False
    sig = signal.SIGKILL if force else signal.SIGTERM
    try:
        g = os.getpgid(pid)
        if g == os.getpgid(0):                                                     # not a group of its own: never the server's group
            raise OSError("same process group")
        os.killpg(g, sig)
        return True
    except (OSError, ProcessLookupError):
        try:
            os.kill(pid, sig)
            return True
        except OSError:
            return False


def open_folder(path: str) -> str:
    """Show a folder in the file manager of this computer:
    macOS Finder (``open``), Windows Explorer (``os.startfile``), Linux the desktop's file manager (``xdg-open``, else ``gio open``). Returns what was used."""
    import sys
    if not os.path.isdir(path):
        raise FileNotFoundError(path)
    if WINDOWS:
        os.startfile(path)                                                       # type: ignore[attr-defined]
        return "Explorer"
    if sys.platform == "darwin":
        subprocess.Popen(["open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return "Finder"
    import shutil
    for cmd in (["xdg-open", path], ["gio", "open", path]):
        if shutil.which(cmd[0]):
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **detached())
            return "the file manager"
    raise RuntimeError("no file manager command (xdg-open / gio) on this computer: the folder is " + path)


def link(src: str, dst: str) -> None:
    """A symbolic link ``dst`` -> ``src`` (the raw files of combined projects, SM-NOESY parts and moved projects are links, never copies: raw data stay read-only
    and in one place). Windows allows symbolic links only with Developer Mode on (or as administrator): without it the error says so."""
    try:
        os.symlink(src, dst, target_is_directory=os.path.isdir(src))
    except OSError as e:
        if WINDOWS:
            raise OSError("Windows did not allow a symbolic link (%s -> %s): turn on Developer Mode (Settings > System > For developers), or run Pheasant NMR in WSL2" % (dst, src)) from e
        raise
