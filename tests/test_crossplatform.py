"""Linux / macOS / Windows helpers: process checks and ends, links, the UTF-8 rerun of the command, memory. The Windows branches cannot run here;
what is tested is that the POSIX branch keeps its behaviour and that the dangerous cases (pid 0 / 1, the server's own process group) are never signalled."""
import os
import subprocess
import sys
import time

import pytest

from pheasant_nmr import memguard, procutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_alive():
    assert procutil.alive(os.getpid())
    assert not procutil.alive(0) and not procutil.alive(-5)
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    assert not procutil.alive(p.pid)                 # ended and collected


def test_end_group_never_pid_0_or_1():
    assert procutil.end_group(0) is False
    assert procutil.end_group(1) is False
    assert procutil.end_group(None) is False
    assert procutil.end_group("x") is False


@pytest.mark.skipif(os.name == "nt", reason="POSIX process groups")
def test_end_group_detached_child_and_grandchild():
    code = "import subprocess, sys, time; q = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); print(q.pid, flush=True); time.sleep(60)"
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, **procutil.detached())
    grand = int(p.stdout.readline())
    assert procutil.end_group(p.pid)
    p.wait(timeout=10)
    for _ in range(50):                              # the grandchild is in the same group: ended too
        if not procutil.alive(grand):
            break
        time.sleep(0.1)
    assert not procutil.alive(grand)


@pytest.mark.skipif(os.name == "nt", reason="POSIX process groups")
def test_end_group_same_group_only_that_process():
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])    # NOT detached: shares the group of this test
    assert procutil.end_group(p.pid, force=True)
    assert p.wait(timeout=10) != 0
    assert procutil.alive(os.getpid())               # this process (its group) was not signalled


def test_link(tmp_path):
    src = tmp_path / "exp"
    (src / "pdata" / "1").mkdir(parents=True)
    (src / "acqus").write_text("##$SFO1= 600.13\n")
    dst = tmp_path / "job"
    dst.mkdir()
    for fn in os.listdir(src):
        procutil.link(str(src / fn), str(dst / fn))
    assert os.path.islink(dst / "acqus") and os.path.islink(dst / "pdata")
    assert (dst / "acqus").read_text().startswith("##$SFO1")
    assert os.path.isdir(dst / "pdata" / "1")


def test_utf8_rerun_when_the_system_encoding_is_not_utf8():
    """a cp950 system (Taiwan Windows) is imitated by patching the encoding in a child that runs without UTF-8 mode; the command must run again in UTF-8 mode"""
    code = ("import locale, sys; locale.getpreferredencoding = lambda *a: 'cp950'; sys.argv = ['pheasant', 'info', '--help']; "
            "import pheasant_nmr.cli as c; c.main()")
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    env.pop("PYTHONUTF8", None)
    env.pop("PHEASANT_UTF8_RERUN", None)
    r = subprocess.run([sys.executable, "-X", "utf8=0", "-c", code], capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "usage" in r.stdout.lower()


def test_no_rerun_in_utf8_mode(monkeypatch):
    from pheasant_nmr import cli
    called = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: called.append(a))
    if sys.flags.utf8_mode or (__import__("locale").getpreferredencoding(False) or "").lower().replace("-", "") == "utf8":
        cli._utf8_mode()
        assert not called


def test_memory_known_here():
    t, a = memguard.memory()
    if sys.platform.startswith("linux") or sys.platform == "darwin" or os.name == "nt":
        assert t and a and 0 < a <= t


def test_open_folder_uses_the_file_manager_of_each_system(tmp_path, monkeypatch):
    """the export folder in Finder (macOS), Explorer (Windows) or the desktop's file manager (Linux); nothing is opened here (Popen is replaced)"""
    calls = []
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **k: calls.append(cmd))
    monkeypatch.setattr(procutil, "WINDOWS", False)
    monkeypatch.setattr(sys, "platform", "darwin")
    assert procutil.open_folder(str(tmp_path)) == "Finder" and calls[-1] == ["open", str(tmp_path)]
    monkeypatch.setattr(sys, "platform", "linux")
    import shutil
    monkeypatch.setattr(shutil, "which", lambda c: "/usr/bin/" + c if c == "xdg-open" else None)
    assert procutil.open_folder(str(tmp_path)) == "the file manager" and calls[-1] == ["xdg-open", str(tmp_path)]
    monkeypatch.setattr(shutil, "which", lambda c: None)
    with pytest.raises(RuntimeError):
        procutil.open_folder(str(tmp_path))
    started = []
    monkeypatch.setattr(procutil, "WINDOWS", True)
    monkeypatch.setattr(os, "startfile", lambda p: started.append(p), raising=False)
    assert procutil.open_folder(str(tmp_path)) == "Explorer" and started == [str(tmp_path)]
    with pytest.raises(FileNotFoundError):
        procutil.open_folder(str(tmp_path / "missing"))


def test_a_listed_gpu_platform_that_does_not_work_is_not_used(monkeypatch):
    """OpenCL in OpenMM's list but no device -> the structure runs on the CPU"""
    from pheasant_nmr.structure.calc3d import service as C
    from pheasant_nmr.autopilot import service as AP
    mac = dict(ok=True, python="/x/python", openmm="8.6.1", platforms=["Reference", "CPU", "OpenCL"], gpu_platforms=[],
               gpu_errors={"OpenCL": "No compatible OpenCL platform is available"})
    assert not C.gpu_ok(mac)
    assert C.gpu_ok(dict(mac, gpu_platforms=["OpenCL"]))
    assert C.gpu_ok(dict(platforms=["CPU", "CUDA"]))                        # an older probe without the test: the list, as before
    monkeypatch.setattr(C, "environment", lambda refresh=False: mac)
    d = AP.structure_device(76)
    assert d["device"] == "cpu" and d["gpu"] is False
