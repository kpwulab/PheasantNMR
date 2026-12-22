"""``pheasant selftest``: what this computer can run (before the public Linux release;).

Every check prints one line: ``ok`` / ``warn`` (a feature is missing or slower) / ``FAIL`` (Pheasant NMR itself cannot run). At the end: the features this installation
can run, and the Python, the package versions and the paths that a bug report needs. Nothing is changed; no network. Exit code 1 only when a FAIL was found."""
from __future__ import annotations

import importlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from typing import List, Tuple

Row = Tuple[str, str, str]                       # (status, check, detail)


def _ver(mod: str):
    try:
        m = importlib.import_module(mod)
        return getattr(m, "__version__", "?")
    except Exception as e:
        return None if isinstance(e, ImportError) else "error: %s" % str(e)[:80]


def _core() -> List[Row]:
    out = []
    ok = sys.version_info >= (3, 9)
    out.append(("ok" if ok else "FAIL", "Python", "%s (%s)" % (platform.python_version(), sys.executable)))
    for mod, need in (("numpy", True), ("scipy", True), ("gemmi", False)):
        v = _ver(mod)
        st = "ok" if v and not str(v).startswith("error") else ("FAIL" if need else "warn")
        out.append((st, mod, v or ("missing: " + ("Pheasant NMR cannot run" if need else "the Structural quality tab (MolProbity-like checks) is off"))))
    out.append(("ok" if sys.platform.startswith("linux") or sys.platform == "darwin" else "warn", "operating system",
                "%s %s%s" % (platform.system(), platform.release(), "" if sys.platform.startswith("linux") else (": macOS: tried on Apple Silicon (structures on the CPU; 5c with Xplor-NIH)" if sys.platform == "darwin" else ": Windows is not supported yet (WSL2 works as Linux)"))))
    return out


def _package() -> List[Row]:
    out = []
    import pheasant_nmr
    here = os.path.dirname(os.path.abspath(pheasant_nmr.__file__))
    out.append(("ok", "Pheasant NMR", "%s (%s) at %s" % (pheasant_nmr.__version__, getattr(pheasant_nmr, "__codename__", ""), here)))
    for sub in ("autoassign", "autonoe", "autopilot", "autoprocess", "nus4d", "deposit", "quality", "structure.calc3d", "structure.xplor5c", "structure.cnnshift", "structure.s2cs", "noematch.service"):
        try:
            importlib.import_module("pheasant_nmr." + sub)
        except Exception as e:
            out.append(("FAIL", "module " + sub, "%s: %s (an incomplete installation)" % (type(e).__name__, str(e)[:100])))
    files = ["phaser.html", "assets/hn_pick_model.npz", "assets/tocsy_pick_model.npz", "assets/noesy_pick_model.npz", "structure/xplor5c/fold_protocol.py.tmpl"]
    miss = [f for f in files if not os.path.isfile(os.path.join(here, f))]
    out.append(("FAIL" if miss else "ok", "package files", ("missing: " + ", ".join(miss)) if miss else "%d checked" % len(files)))
    return out


def _models() -> List[Row]:
    out = []
    try:
        from .structure.cnnshift import bundle
        p = bundle.find_bundle()
        out.append(("ok", "CNNShift model", p))
    except Exception as e:
        out.append(("warn", "CNNShift model", "not found (CNNShift and the torsion windows from the shifts are off): %s" % str(e)[:160]))
    try:
        from .structure import s2cs_service
        ms = s2cs_service.models() if hasattr(s2cs_service, "models") else None
        p = None
        for d in s2cs_service.search_dirs():
            import glob
            g = sorted(glob.glob(os.path.join(d, "S2CS*.npz")))
            if g:
                p = g[-1]
                break
        out.append(("ok" if p else "warn", "S2CS model", p or "not found (the shift prediction from a structure is off)"))
    except Exception as e:
        out.append(("warn", "S2CS model", str(e)[:160]))
    try:
        from .noematch import service as NM
        ms = NM.models()
        out.append(("ok" if ms else "warn", "NOEmatch model (test)", ", ".join(ms) if ms else "not found (the NOEmatch consensus of the structure calculation is off)"))
        if ms:
            tp = NM.torch_python()
            out.append(("ok" if tp["ok"] else "warn", "NOEmatch torch (test)", ("%s (torch %s)" % (tp["python"], tp.get("torch"))) if tp["ok"] else tp["install"]))
    except Exception as e:
        out.append(("warn", "NOEmatch model (test)", str(e)[:160]))
    return out


def _gpu() -> List[Row]:
    out = []
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            r = subprocess.run([smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
            cards = [l.strip() for l in r.stdout.splitlines() if l.strip()]
            out.append(("ok" if cards else "warn", "NVIDIA GPU", "; ".join(cards) or "nvidia-smi found no card"))
        except Exception as e:
            out.append(("warn", "NVIDIA GPU", "nvidia-smi failed: %s" % e))
    else:
        out.append(("warn", "NVIDIA GPU", "none (nvidia-smi not found): structures on the CPU (quick size, slow), 4D NUS on the CPU"))
    try:
        import torch
        cuda = torch.cuda.is_available()
        out.append(("ok" if cuda else "warn", "torch (4D NUS)", "%s, CUDA %s" % (torch.__version__, "yes: %s" % torch.cuda.get_device_name(0) if cuda else "no: the 4D reconstruction runs on the CPU")))
    except ImportError:
        out.append(("warn", "torch (4D NUS)", "not installed: the 4D NUS reconstruction is off (add it with: python3 bin/install.py --4d)"))
    except Exception as e:
        out.append(("warn", "torch (4D NUS)", "error: %s" % str(e)[:120]))
    return out


def _openmm() -> List[Row]:
    out = []
    try:
        from .structure.calc3d import service as c3d
        env = c3d.environment(refresh=True)
    except Exception as e:
        return [("warn", "OpenMM (structures)", "check failed: %s" % e)]
    if not env.get("ok"):
        return [("warn", "OpenMM (structures)", "not found: the structure calculation (5a / 5b) and the water refinement are off. " + env.get("install", ""))]
    plat = env.get("platforms") or []
    good = env.get("gpu_platforms") or []
    gpu = bool(good)
    bad = "; ".join("%s listed but not usable" % k for k in (env.get("gpu_errors") or {}))
    out.append(("ok" if gpu else "warn", "OpenMM (structures)", "%s, platforms %s, Python %s%s" % (env.get("openmm"), ", ".join(plat), env.get("python"),
               (" (GPU: %s)" % ", ".join(good)) if gpu else " (no working GPU%s: structures on the CPU, quick size; 5b needs a GPU)" % ((": " + bad) if bad else ""))))
    return out


def _programs() -> List[Row]:
    out = []
    try:
        from . import programs
        for key, label, why in (("xplor", "Xplor-NIH", "method 5c"), ("poky", "POKY", "opening the exported POKY projects (optional)")):
            p = programs.find(key)
            out.append(("ok" if p else "warn", label, p or "not found (%s); choose it on the Projects page (Programs) if it is installed" % why))
    except Exception as e:
        out.append(("warn", "external programs", str(e)[:120]))
    return out


def _disk() -> List[Row]:
    try:
        d = tempfile.gettempdir()
        free = shutil.disk_usage(d).free / 1e9
        return [("ok" if free > 5 else "warn", "free disk (temporary folder)", "%.0f GB in %s" % (free, d))]
    except Exception:
        return []


def run(quick: bool = False) -> int:
    rows: List[Row] = []
    for f in (_core, _package, _models, _gpu, _openmm, _programs, _disk):
        try:
            rows += f()
        except Exception as e:
            rows.append(("FAIL", f.__name__.strip("_"), "%s: %s" % (type(e).__name__, e)))
    w = max(len(r[1]) for r in rows)
    for st, name, det in rows:
        print("%-4s  %-*s  %s" % (st, w, name, det))
    got = {r[1]: r[0] for r in rows}
    feats = [("processing, peaks, SpinWeave, autoNOE, autoPilot", got.get("numpy") == "ok" and got.get("scipy") == "ok"),
             ("CNNShift / S2CS", got.get("CNNShift model") == "ok" and got.get("S2CS model") == "ok"),
             ("structures 5a / 5b on a GPU", got.get("OpenMM (structures)") == "ok"),
             ("structures 5a on the CPU (quick, slow)", "OpenMM (structures)" in got and "not found" not in [d for s, n, d in rows if n == "OpenMM (structures)"][0]),
             ("5c Xplor-NIH", got.get("Xplor-NIH") == "ok" and "OpenMM (structures)" in got),
             ("4D NUS on a GPU", got.get("torch (4D NUS)") == "ok"),
             ("NOEmatch consensus (test)", got.get("NOEmatch model (test)") == "ok" and got.get("NOEmatch torch (test)") == "ok")]
    print("\nthis installation can run:")
    for name, ok in feats:
        print("  [%s] %s" % ("x" if ok else " ", name))
    bad = [r for r in rows if r[0] == "FAIL"]
    print("\n%s" % ("FAILED: %d check(s) above; Pheasant NMR may not start" % len(bad) if bad else "Pheasant NMR can start (warnings: optional features)."))
    return 1 if bad else 0
