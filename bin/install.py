#!/usr/bin/env python3
"""Pheasant NMR installer for Linux, macOS and Windows: one script, only the Python standard library.

    python3 bin/install.py                 check this computer and the Python packages, ask, then install
    python3 bin/install.py --check         only report (nothing is installed or written)
    python3 bin/install.py --yes           do not ask (for scripts)

    --prefix DIR     the environment (default ~/.venvs/pheasant; Windows %USERPROFILE%\\.venvs\\pheasant)
    --here           use the Python environment you are in now (an active venv or conda environment) instead of making one
    --manager M      auto (default) | pip | conda: how the packages are installed in a conda environment
    --cuda VER       auto (default: from the NVIDIA driver) | cpu | 12.6 | 12.8 | 13   (OpenMM and torch builds)
    --4d             add the 4D NUS reconstruction (torch)
    --no-structure   leave out OpenMM / pdbfixer (no structure calculation 5a / 5b)
    --no-link        do not put the `pheasant` command into ~/.local/bin (Linux, macOS)
    --no-path        do not add ~/.local/bin to PATH in your shell's startup file
    --no-app         macOS: do not make ~/Applications/Pheasant NMR.app

What it does, in this order: (1) checks Python, pip (or conda), the NVIDIA driver and the free disk space; (2) finds or makes the environment (it never installs
into the system Python); (3) lists every package with the version found and the version needed, and asks before it installs or upgrades the missing and the old
ones; (4) installs Pheasant NMR, copies the models, writes the `pheasant` command; (5) runs `pheasant selftest`. It can be run again at any time (update or
repair). The folder is either the source (pyproject.toml next to pheasant_nmr/) or holds pheasant_nmr-*.whl and models/.
To remove Pheasant NMR: delete the environment folder, the launcher ~/.local/bin/pheasant and the block between the "Pheasant NMR" marker lines in your shell
startup file.
"""
import argparse
import glob
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WIN = os.name == "nt"
MAC = sys.platform == "darwin"
MIN_PYTHON = (3, 10) if WIN or MAC else (3, 9)
MAX_PYTHON = (3, 13)          # newer Pythons: some packages (for example gemmi) have no wheel yet

# name -> (needed version or "", what for, group). The floors are the oldest versions this installer accepts; pip decides the rest.
PACKAGES = [
    ("numpy", "1.23", "everything", "core"),
    ("scipy", "1.9", "everything", "core"),
    ("cryptography", "3.4", "checks a voluntary registration code offline", "core"),
    ("gemmi", "0.6.5", "structure files, structural quality", "quality"),
    ("openmm", "8.1", "structure calculation (water refinement, 5a / 5b)", "structure"),
    ("pdbfixer", "", "structure preparation", "structure"),
    ("torch", "", "4D NUS reconstruction (optional)", "4d"),
]


def say(msg):
    print("\n== " + msg, flush=True)


def die(msg):
    print("\nERROR: " + msg, file=sys.stderr)
    sys.exit(1)


def run(cmd, check=True, quiet=False, **kw):
    if not quiet:
        print("  $ " + " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], **kw)
    if check and r.returncode:
        die("the command failed (exit code %d): %s" % (r.returncode, " ".join(str(c) for c in cmd)))
    return r


def ask(question, assume_yes):
    if assume_yes:
        print("%s [yes: --yes]" % question)
        return True
    if not sys.stdin.isatty():
        print("%s [no: not an interactive terminal; use --yes to agree]" % question)
        return False
    while True:
        a = input("%s [Y/n] " % question).strip().lower()
        if a in ("", "y", "yes"):
            return True
        if a in ("n", "no"):
            return False


def vtuple(v):
    out = []
    for part in re.split(r"[.+-]", v or ""):
        m = re.match(r"\d+", part)
        if not m:
            break
        out.append(int(m.group(0)))
    return tuple(out)


def venv_python(prefix):
    return os.path.join(prefix, "Scripts", "python.exe") if WIN else os.path.join(prefix, "bin", "python")


def installed_versions(py):
    """{package: version or None} as seen by that Python (importlib.metadata runs inside it)."""
    code = ("import json, importlib.metadata as m\nout = {}\nfor n in %r:\n    try:\n        out[n] = m.version(n)\n    except Exception:\n        out[n] = None\n"
            "print(json.dumps(out))") % [p[0] for p in PACKAGES]
    r = subprocess.run([py, "-c", code], capture_output=True, text=True)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return {p[0]: None for p in PACKAGES}


def gpu_info():
    """(names, driver CUDA version or '') from nvidia-smi."""
    if not shutil.which("nvidia-smi"):
        return [], ""
    r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
    if r.returncode:
        return [], ""
    names = re.findall(r"GPU \d+: (.*?) \(UUID", r.stdout)
    r2 = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
    m = re.search(r"CUDA Version: (\d+\.\d+)", r2.stdout)
    return names, (m.group(1) if m else "")


def main():
    ap = argparse.ArgumentParser(description="Pheasant NMR installer", formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--prefix", default=os.path.join(os.path.expanduser("~"), ".venvs", "pheasant"))
    ap.add_argument("--here", action="store_true")
    ap.add_argument("--manager", choices=("auto", "pip", "conda"), default="auto")
    ap.add_argument("--cuda", default="auto")
    ap.add_argument("--4d", dest="fourd", action="store_true")
    ap.add_argument("--no-structure", action="store_true")
    ap.add_argument("--no-link", action="store_true")
    ap.add_argument("--no-path", action="store_true")
    ap.add_argument("--no-app", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()

    # ---- 1. this computer
    say("checking this computer")
    print("system: %s %s, Python %s (%s)" % (platform.system(), platform.release(), platform.python_version(), sys.executable))
    if sys.version_info < MIN_PYTHON:
        die("Python %d.%d or newer is needed on this system (this one is %s): install it (python.org, Homebrew, or your package manager) and run this script with it"
            % (MIN_PYTHON + (platform.python_version(),)))
    if sys.version_info[:2] > MAX_PYTHON:
        msg = ("this Python is %s; Pheasant NMR is tried with Python %d.%d to %d.%d, and some packages (for example gemmi) have no wheel for newer versions"
               % (platform.python_version(), MIN_PYTHON[0], MIN_PYTHON[1], MAX_PYTHON[0], MAX_PYTHON[1]))
        if WIN or MAC:
            die(msg + ". Install Python 3.12 (python.org) next to it and run this script with it" + (", for example: py -3.12 bin\\install.py" if WIN else ""))
        print("warning: " + msg)
    if MAC and platform.machine() != "arm64":
        print("note: this Mac is not Apple Silicon (%s); it has not been tried" % platform.machine())
    r = subprocess.run([sys.executable, "-m", "pip", "--version"], capture_output=True, text=True)
    have_pip = r.returncode == 0
    print("pip: %s" % (r.stdout.strip() if have_pip else "NOT available for this Python"))
    in_conda = bool(os.environ.get("CONDA_PREFIX")) and os.path.exists(os.path.join(os.environ["CONDA_PREFIX"], "conda-meta"))
    conda = shutil.which("conda") or shutil.which("mamba") or shutil.which("micromamba")
    print("conda: %s" % (("active environment " + os.environ["CONDA_PREFIX"]) if in_conda else ("found at %s (no environment active)" % conda if conda else "not found")))
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    if a.here and not (in_venv or in_conda):
        die("--here: no active venv or conda environment (activate one first, or leave out --here to make %s)" % a.prefix)
    names, drv = gpu_info()
    print("NVIDIA GPU: %s" % (", ".join(names) + " (driver CUDA %s)" % drv if names else "none found (structures and 4D run on the CPU)"))
    if a.cuda not in ("auto", "cpu", "12.6", "12.8", "13", "13.0"):
        die("--cuda %s: choose auto, cpu, 12.6, 12.8 or 13" % a.cuda)
    cuda = a.cuda
    if cuda == "auto":
        cuda = (drv or "12.6") if names and not MAC else "cpu"
    if cuda != "cpu" and not names:
        die("--cuda %s but no NVIDIA GPU / driver found (nvidia-smi): use --cuda cpu" % cuda)
    if cuda != "cpu" and drv and int(cuda.split(".")[0]) > int(drv.split(".")[0]):
        die("--cuda %s needs a newer NVIDIA driver (this one: CUDA %s): choose a lower one or update the driver" % (cuda, drv))
    free_gb = shutil.disk_usage(os.path.expanduser("~")).free / 1e9
    print("free disk space: %.0f GB (Pheasant NMR needs about 1.2 GB; with --4d about 7 GB)" % free_gb)
    if free_gb < 2:
        print("warning: less than 2 GB free")
    src = os.path.isfile(os.path.join(ROOT, "pyproject.toml")) and os.path.isdir(os.path.join(ROOT, "pheasant_nmr"))
    wheels = sorted(glob.glob(os.path.join(ROOT, "pheasant_nmr-*.whl")) + glob.glob(os.path.join(HERE, "pheasant_nmr-*.whl")))
    if not src and not wheels:
        die("no source (pyproject.toml + pheasant_nmr/) and no pheasant_nmr-*.whl next to this script: run it from the Pheasant NMR folder")
    target = (wheels[-1] if wheels and not src else ROOT)
    print("installs from: %s" % target)

    # ---- 2. the environment
    say("the environment")
    if a.here:
        py = sys.executable
        prefix = sys.prefix
        print("using the active environment: %s" % prefix)
    else:
        prefix = os.path.abspath(os.path.expanduser(a.prefix))
        py = venv_python(prefix)
        if os.path.exists(py):
            print("exists: %s" % prefix)
        else:
            print("will be made: %s" % prefix)
            try:
                import ensurepip, venv  # noqa: F401
            except ImportError:
                die("this Python cannot make environments (venv / ensurepip missing): e.g. sudo apt install python3-venv, or use --here in a conda environment")
    managed = a.manager == "conda" or (a.manager == "auto" and a.here and in_conda and conda)
    if a.manager == "conda" and not (a.here and in_conda):
        die("--manager conda needs --here in an active conda environment")

    # ---- 3. the packages
    say("Python packages")
    vers = installed_versions(py) if os.path.exists(py) else {p[0]: None for p in PACKAGES}
    want = {"core"} | ({"quality"}) | (set() if a.no_structure else {"structure"}) | ({"4d"} if a.fourd else set())
    todo = []
    print("%-14s %-12s %-10s %-8s %s" % ("package", "found", "needed", "status", "used for"))
    for name, need, use, grp in PACKAGES:
        have = vers.get(name)
        if grp not in want:
            status = "skipped"
        elif not have:
            status = "missing"
        elif need and vtuple(have) < vtuple(need):
            status = "OLD"
        else:
            status = "ok"
        if status in ("missing", "OLD"):
            todo.append((name, status))
        print("%-14s %-12s %-10s %-8s %s" % (name, have or "-", ">=" + need if need else "any", status, use))
    if os.path.exists(py):
        r = subprocess.run([py, "-m", "pip", "--version"], capture_output=True, text=True)
        print("pip in the environment: %s" % (r.stdout.split(" from ")[0] if r.returncode == 0 else "missing (will be added)"))
    if a.check:
        print("\n--check: nothing was installed. %d package(s) missing or old." % len(todo))
        return 0
    if True:
        if not ask("Install or upgrade %s, make the environment if needed, and install Pheasant NMR?" % (", ".join(n for n, _ in todo) or "nothing else"), a.yes):
            print("stopped: nothing changed")
            return 1

    if not a.here and not os.path.exists(py):
        os.makedirs(os.path.dirname(prefix), exist_ok=True)
        run([sys.executable, "-m", "venv", prefix])
    env = dict(os.environ, PIP_NO_CACHE_DIR="1")           # no copy of the downloads (torch alone is ~3 GB)
    run([py, "-m", "ensurepip", "--upgrade"], check=False, quiet=True, env=env, capture_output=True)
    run([py, "-m", "pip", "install", "--upgrade", "--quiet", "pip", "setuptools", "wheel"], env=env)
    extras = ["quality"] + ([] if a.no_structure else ["structure"])
    spec = "%s[%s]" % (target, ",".join(extras))
    if managed and not a.no_structure:                      # conda-forge builds of the compiled packages first (they bring the right libraries)
        pk = ["openmm>=8.1", "pdbfixer", "gemmi>=0.6.5"]
        print("conda: %s from conda-forge" % ", ".join(pk))
        run([conda, "install", "-y", "-c", "conda-forge"] + pk, check=False)
    say("Pheasant NMR")
    run([py, "-m", "pip", "install", "--upgrade", "--quiet", spec], env=env)
    if names and not a.no_structure and cuda != "cpu" and not MAC:
        run([py, "-m", "pip", "install", "--upgrade", "--quiet", "openmm[cuda12]"], check=False, env=env)
    if a.fourd:
        cmaj = int(cuda.split(".")[0]) if cuda != "cpu" else 0
        idx = None
        if cuda == "cpu" and not MAC:
            idx = "https://download.pytorch.org/whl/cpu"
        elif cmaj == 12:
            idx = "https://download.pytorch.org/whl/cu128" if cuda == "12.8" else "https://download.pytorch.org/whl/cu126"
        cmd = [py, "-m", "pip", "install", "--upgrade", "--quiet", "torch"] + (["--index-url", idx] if idx else [])
        print("torch for %s" % ("CUDA " + cuda if cuda != "cpu" else "the CPU"))
        run(cmd, env=env)
        ok = subprocess.run([py, "-c", "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"], capture_output=True).returncode == 0
        if cuda != "cpu" and not ok:
            print("warning: torch does not see the GPU (try a lower --cuda): the 4D reconstruction runs on the CPU")

    # ---- models
    say("the models")
    md = os.path.join(prefix, "share", "pheasant", "models")
    os.makedirs(md, exist_ok=True)
    srcdirs = [os.path.join(ROOT, "data", "models"), os.path.join(ROOT, "models"), os.path.join(HERE, "models")]
    found = []
    for d in srcdirs:
        found += sorted(glob.glob(os.path.join(d, "cs_bundle*.npz")))[-1:] + glob.glob(os.path.join(d, "S2CS*.npz")) + glob.glob(os.path.join(d, "NOEmatch*.pt"))
    for f in found:
        dst = os.path.join(md, os.path.basename(f))
        if os.path.exists(dst) and open(dst, "rb").read(1 << 20) == open(f, "rb").read(1 << 20) and os.path.getsize(dst) == os.path.getsize(f):
            print("up to date: " + os.path.basename(f))
        else:
            shutil.copy2(f, dst)
            print("copied: " + os.path.basename(f))
    if not any(os.path.basename(f).startswith("cs_bundle") for f in found):
        print("warning: no CNNShift model (cs_bundle*.npz) found next to the installer")

    # ---- the command
    if WIN:
        say("the pheasant command")
        exe = os.path.join(prefix, "Scripts", "pheasant.exe")
        print("start Pheasant NMR with:  %s     (or: %s -m pheasant_nmr.cli)" % (exe if os.path.exists(exe) else "pheasant", py))
    elif not a.no_link:
        say("the pheasant command")
        write_launcher(py, prefix)
        if not a.no_path:
            add_path(py)
        if MAC and not a.no_app:
            app = os.path.join(HERE, "mac_app.sh")
            if os.path.exists(app):
                run(["bash", app, "--prefix", prefix], check=False)

    # ---- the GPU of OpenMM: NVRTC is matched to the driver (the newest one makes kernels an older driver cannot load), tested by compiling a kernel; says CUDA, OpenCL or the CPU
    if names and not a.no_structure and cuda != "cpu" and not MAC:
        say("OpenMM on the GPU")
        run([py, "-X", "utf8", "-m", "pheasant_nmr.cli", "repair-gpu"], check=False, env=env)

    # ---- verify
    say("selftest")
    r = run([py, "-X", "utf8", "-m", "pheasant_nmr.cli", "selftest"], check=False)
    if r.returncode:
        die("the selftest found a problem (above)")
    print("\nDone. Start Pheasant NMR with:  pheasant   (or %s -m pheasant_nmr.cli)" % py)
    return 0


def write_launcher(py, prefix):
    d = os.path.join(os.path.expanduser("~"), ".local", "bin")
    os.makedirs(d, exist_ok=True)
    f = os.path.join(d, "pheasant")
    if os.path.lexists(f):
        os.remove(f)                                       # never write through an old link
    with open(f, "w") as fh:
        fh.write('#!/bin/sh\n# Pheasant NMR launcher, written by install.py (environment: %s). Remove this file to remove the command.\nexec "%s" -m pheasant_nmr.cli "$@"\n' % (prefix, py))
    os.chmod(f, 0o755)
    print("launcher: ~/.local/bin/pheasant -> %s -m pheasant_nmr.cli" % py)
    out = subprocess.run([f, "--version"], capture_output=True, text=True).stdout
    if "Pheasant NMR" not in out:
        die("the launcher ~/.local/bin/pheasant does not start Pheasant NMR")


def add_path(py):
    home = os.path.expanduser("~")
    if os.path.join(home, ".local", "bin") in os.environ.get("PATH", "").split(os.pathsep):
        print("PATH: ~/.local/bin is already on it")
        return
    sh = os.path.basename(os.environ.get("SHELL", "sh"))
    if sh == "zsh":
        rc, kind = os.path.join(home, ".zprofile" if MAC else ".zshrc"), "sh"
    elif sh == "bash":
        rc, kind = os.path.join(home, ".bash_profile" if MAC else ".bashrc"), "sh"
    elif sh == "tcsh":
        rc = os.path.join(home, ".tcshrc") if os.path.exists(os.path.join(home, ".tcshrc")) or not os.path.exists(os.path.join(home, ".cshrc")) else os.path.join(home, ".cshrc")
        kind = "csh"
    elif sh == "csh":
        rc, kind = os.path.join(home, ".cshrc"), "csh"
    else:
        print("note: your shell (%s) is not set up here: put ~/.local/bin on your PATH yourself, or run %s -m pheasant_nmr.cli" % (sh, py))
        return
    if os.path.exists(rc) and ">>> Pheasant NMR >>>" in open(rc).read():
        print("PATH: already set in %s (open a new terminal if pheasant is not found)" % rc)
        return
    line = 'setenv PATH "$HOME/.local/bin:$PATH"' if kind == "csh" else 'export PATH="$HOME/.local/bin:$PATH"'
    with open(rc, "a") as fh:
        fh.write("\n# >>> Pheasant NMR >>> (added by the installer; delete these three lines to undo)\n%s\n# <<< Pheasant NMR <<<\n" % line)
    print("PATH: ~/.local/bin added to %s (%s); open a new terminal window, then type: pheasant" % (rc, sh))


if __name__ == "__main__":
    sys.exit(main())
