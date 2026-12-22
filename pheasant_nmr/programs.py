"""External programs Pheasant NMR works with. Each is looked for on the PATH and in the usual places; the person can point at the program (or its installation folder) on the Projects screen; the
choice is kept in ``<config>/pheasant/programs.json``. ``find(key)`` gives the path or None."""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
from typing import Dict, List, Optional

from . import procutil, userdirs

PROGRAMS = [
    dict(key="poky", label="POKY", what="NMR assignment and analysis (opens the poky/ export of a project)", url="https://poky.clas.ucdenver.edu",
         names=["poky", "poky.sh"], inside=["bin/poky.sh", "bin/poky", "poky.sh", "poky"],
         places=["/opt/software/poky_linux", "/opt/poky_linux", "/opt/poky", "~/poky_linux", "~/Poky", "/Applications/POKY.app/Contents/MacOS"]),
    dict(key="xplor", label="Xplor-NIH", what="structure calculation and refinement", url="https://nmr.cit.nih.gov/xplor-nih/",
         names=["xplor"], inside=["bin/xplor", "xplor"], places=["/opt/software/xplor-nih", "/opt/xplor-nih*", "/usr/local/xplor-nih*", "~/xplor-nih*"]),
    dict(key="cyana", label="CYANA", what="NOE assignment and structure calculation", url="https://www.cyana.org",
         names=["cyana"], inside=["cyana", "bin/cyana"], places=["/opt/software/cyana*", "/opt/cyana*", "/usr/local/cyana*", "~/cyana*"]),
    dict(key="openmm", label="Python with OpenMM", what="the structure calculation of auto NOE and Structure (a Python that can import openmm)", url="https://openmm.org",
         names=[], inside=["bin/python", "bin/python3"], places=["~/.venvs/pheasant-openmm", "~/miniconda3/envs/openmm", "~/anaconda3/envs/openmm"]),
]
_BY = {p["key"]: p for p in PROGRAMS}


def _saved_path() -> str:
    return os.path.join(userdirs.config_dir(), "programs.json")


def _saved() -> Dict[str, str]:
    try:
        d = json.load(open(_saved_path()))
        return {k: v for k, v in d.get("programs", {}).items() if isinstance(v, str)}
    except (OSError, ValueError):
        return {}


def _exe(p: str) -> bool:
    return os.path.isfile(p) and os.access(p, os.X_OK)


def _in_folder(prog: dict, folder: str) -> Optional[str]:
    for rel in prog["inside"]:
        f = os.path.join(folder, rel)
        if _exe(f):
            return f
    return None


def detect(key: str) -> Optional[str]:
    """the PATH, then the usual installation folders"""
    prog = _BY[key]
    if key == "openmm" and userdirs.env("PHEASANT_OPENMM_PYTHON") and _exe(os.path.expanduser(userdirs.env("PHEASANT_OPENMM_PYTHON"))):
        return os.path.expanduser(userdirs.env("PHEASANT_OPENMM_PYTHON"))
    for n in prog["names"]:
        w = shutil.which(n)
        if w:
            return w
    for pat in prog["places"]:
        for folder in sorted(glob.glob(os.path.expanduser(pat)), reverse=True):
            f = _in_folder(prog, folder)
            if f:
                return f
    return None


def find(key: str) -> Optional[str]:
    s = _saved().get(key)
    if s and _exe(s):
        return s
    return detect(key)


def listing() -> List[dict]:
    sv = _saved()
    out = []
    for p in PROGRAMS:
        s = sv.get(p["key"])
        if s and _exe(s):
            path, src = s, "chosen"
        else:
            path = detect(p["key"])
            src = "found" if path else "missing"
        out.append(dict(key=p["key"], label=p["label"], what=p["what"], url=p["url"], path=path, source=src))
    return out


def choose(key: str, path: str) -> dict:
    """the person points at the program or at its installation folder ("" = back to the automatic search)"""
    if key not in _BY:
        raise ValueError("unknown program %s" % key)
    sv = _saved()
    if not path:
        sv.pop(key, None)
    else:
        path = os.path.realpath(os.path.expanduser(path))
        exe = path if _exe(path) else (_in_folder(_BY[key], path) if os.path.isdir(path) else None)
        if not exe:
            raise ValueError("no %s program in %s (looked for %s)" % (_BY[key]["label"], path, ", ".join(_BY[key]["inside"])))
        sv[key] = exe
    os.makedirs(os.path.dirname(_saved_path()), exist_ok=True)
    with open(_saved_path(), "w") as fh:
        json.dump(dict(format="pheasant-programs", programs=sv), fh, indent=1)
    return next(x for x in listing() if x["key"] == key)


def open_in_poky(proj_file: str) -> str:
    """start POKY with a project or save file (a separate process, the page goes on)"""
    exe = find("poky")
    if not exe:
        raise ValueError("POKY was not found: choose it on the Projects screen (Programs)")
    subprocess.Popen([exe, proj_file], cwd=os.path.dirname(proj_file), stdout=subprocess.DEVNULL, **procutil.detached(), stderr=subprocess.DEVNULL)
    return exe
