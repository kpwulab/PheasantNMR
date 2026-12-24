"""Where Pheasant NMR keeps what it writes.

Everything the program writes for a job (experiment) goes into the sub-folder ``PheasantNMR`` of that job, for example ``12/PheasantNMR/``: every processed
spectrum, the parameters (with the display settings), the assignments, the results, and a small ``index.json`` that lists the spectra. The Analysis of a project folder is
kept in ``<project>/PheasantNMR/analysis.json``. The raw Bruker files are never mixed with it.
"""
from __future__ import annotations

import datetime
import glob
import json
import os
import re

OUT = "PheasantNMR"                          # the folder inside a job (and inside the project folder)
SUFFIX = "PheasantNMR"                       # <job>-PheasantNMR.ucsf
PARAMS_NAME = "PheasantNMR.params"
JOB_NAME = "job.json"                            # a mark on the job (keep / hide), kept with the job
PARAMS3D_NAME = "PheasantNMR-3D.params.json"   # a 3D job: the parameters of both phasing planes and the 3D options
ASSIGN_NAME = "PheasantNMR-assignments.list"
DISPLAY3D_NAME = "PheasantNMR-3D.display.json"
INDEX_NAME = "index.json"
ANALYSIS_NAME = "analysis.json"              # <project>/PheasantNMR/analysis.json
COMP_NAMES = ("IP", "AP", "up", "down", "NOE", "REF")


_JOB_RE = re.compile(r"([A-J])-(\d+)")


def job_key(name: str):
    """the order of job folders: numbered experiments (11, 12, ...) in numeric order, then the jobs of a project of several data folders (A-10, A-11, B-5, ...;
    multiproject.py) by folder letter and number, then anything else by name"""
    name = os.path.basename(str(name).rstrip("/"))
    if name.isdigit():
        return (0, "", int(name), "")
    if name[:-1].isdigit() and name[-1] in "CN":                       # the 13C / 15N part of an SM-NOESY (smnoesy.py) right after its job
        return (0, "", int(name[:-1]), name[-1])
    m = _JOB_RE.fullmatch(name)
    if m:
        return (1, m.group(1), int(m.group(2)), "")
    m = _JOB_RE.fullmatch(name[:-1]) if name[-1:] in ("C", "N") else None
    if m:
        return (1, m.group(1), int(m.group(2)), name[-1])
    return (2, "", 0, name.lower())


def job_name(expdir: str) -> str:
    """the experiment's own folder name (the target when the job folder is a link)"""
    return os.path.basename(os.path.realpath(os.path.normpath(expdir)))


def out_dir(expdir: str) -> str:
    """``<job>/PheasantNMR`` (or ``<project>/PheasantNMR``)"""
    return os.path.join(expdir, OUT)


def _file(expdir: str, name: str) -> str:
    return os.path.join(out_dir(expdir), name)


# ---------------------------------------------------------------- where things are written (always the new place)
def ucsf_path(expdir: str) -> str:
    """Where *Save .ucsf* writes by default: <job>/PheasantNMR/<number>-PheasantNMR.ucsf"""
    return _file(expdir, job_name(expdir) + "-%s.ucsf" % SUFFIX)


def ipap_path(expdir: str, comp: str) -> str:
    """<job>/PheasantNMR/<number>-<IP|AP|up|down|NOE|REF|pNN>-PheasantNMR.ucsf"""
    return _file(expdir, f"{job_name(expdir)}-{comp}-{SUFFIX}.ucsf")


def oned_path(expdir: str) -> str:
    """<job>/PheasantNMR/<number>-1D-PheasantNMR.txt: the processed 1D spectrum as text (ppm, intensity)."""
    return _file(expdir, job_name(expdir) + "-1D-%s.txt" % SUFFIX)


def params_path(expdir: str) -> str:
    return _file(expdir, PARAMS_NAME)


def job_path(expdir: str) -> str:
    return os.path.join(out_dir(expdir), JOB_NAME)


def read_mark(expdir: str):
    """"keep", "hide" or None (undetermined) for a job."""
    try:
        m = json.load(open(job_path(expdir))).get("mark")
        return m if m in ("keep", "hide") else None
    except (OSError, ValueError, AttributeError):
        return None


def write_mark(expdir: str, mark):
    """Set the mark of a job ("keep", "hide" or None to clear it); the file is removed when nothing is left in it."""
    if mark not in ("keep", "hide", None):
        raise ValueError("mark must be keep, hide or none")
    path = job_path(expdir)
    if mark is None:
        try:
            os.remove(path)
            if not os.listdir(out_dir(expdir)):
                os.rmdir(out_dir(expdir))                      # nothing else is in the folder: do not leave an empty one in the raw data
        except OSError:
            pass
        return None
    os.makedirs(out_dir(expdir), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(dict(mark=mark, updated=datetime.datetime.now().isoformat(timespec="seconds")), fh)
    return mark


def display3d_path(expdir: str) -> str:
    """How the three projections of a 3D are drawn (lowest contour of each, level spacing): <job>/PheasantNMR/PheasantNMR-3D.display.json."""
    return _file(expdir, DISPLAY3D_NAME)


def params3d_path(expdir: str) -> str:
    return _file(expdir, PARAMS3D_NAME)


def assign_path(expdir: str) -> str:
    return _file(expdir, ASSIGN_NAME)


def index_path(expdir: str) -> str:
    return os.path.join(out_dir(expdir), INDEX_NAME)


def analysis_path(project: str) -> str:
    return os.path.join(out_dir(project), ANALYSIS_NAME)


def job_analysis_path(expdir: str) -> str:
    """The Analysis (peak list, shifts, selection) of one job: <job>/PheasantNMR/analysis.json."""
    return os.path.join(out_dir(expdir), ANALYSIS_NAME)


def job_of(path: str) -> str:
    """The job folder that a file written by Pheasant NMR belongs to: the parent of a ``PheasantNMR`` folder, else the folder of the file."""
    d = os.path.dirname(os.path.realpath(path))
    return os.path.dirname(d) if os.path.basename(d) == OUT else d


def _first(*paths):
    return next((p for p in paths if os.path.isfile(p)), None)


# ---------------------------------------------------------------- finding what exists
def find_ucsf(expdir):
    return _first(ucsf_path(expdir))


def find_ipap(expdir, comp):
    return _first(ipap_path(expdir, comp))


def find_assign(expdir):
    return _first(assign_path(expdir))


def fix_analysis_paths(project, data):
    """The spectra of a saved Analysis that are no longer where it says: point them at the file of the same name in the job's ``PheasantNMR/`` folder.
    (restored; the 0.7.9 clean-up of the old names removed it while ``/api/analysis`` still called it, so no saved Analysis was read back.)"""
    for f in (data or {}).get("files", []):
        p = f.get("path") or ""
        full = p if os.path.isabs(p) else os.path.join(project, p)
        if not os.path.isfile(full):
            cand = os.path.join(os.path.dirname(full), OUT, os.path.basename(full))
            if os.path.isfile(cand):
                f["path"] = cand if os.path.isabs(p) else os.path.relpath(cand, project)
    return data


def find_analysis(project):
    return _first(analysis_path(project))


def has_spectrum(expdir) -> bool:
    """Does the job have any spectrum written by Pheasant NMR (plain, a component, or a plane)?"""
    return bool(find_ucsf(expdir) or any(find_ipap(expdir, c) for c in COMP_NAMES) or find_ipap(expdir, "p01") or find_ipap(expdir, "3D")
                or os.path.isfile(oned_path(expdir)))


def find_params_files(expdir):
    """Saved parameter files of a job, newest first: PheasantNMR/PheasantNMR.params, any ``*.params.txt`` in the job folder, and ``<name>.params.txt`` in the
    working directory or next to the job folder."""
    name = job_name(expdir)
    found = set(glob.glob(os.path.join(expdir, "*.params.txt")))
    if os.path.isfile(params_path(expdir)):
        found.add(params_path(expdir))
    for d in (os.getcwd(), os.path.dirname(expdir)):
        f = os.path.join(d, name + ".params.txt")
        if os.path.isfile(f):
            found.add(f)
    return sorted(found, key=os.path.getmtime, reverse=True)


# ---------------------------------------------------------------- the index of a job
def read_index(expdir):
    """The index of a job as dict(file name -> entry); {} when there is none or it cannot be read."""
    try:
        d = json.load(open(index_path(expdir)))
        return {e["file"]: e for e in d.get("spectra", []) if "file" in e}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _write_index(expdir, entries):
    from . import __version__
    os.makedirs(out_dir(expdir), exist_ok=True)
    doc = dict(format=1, pheasant=__version__, job=job_name(expdir), updated=datetime.datetime.now().isoformat(timespec="seconds"),
               params=PARAMS_NAME, spectra=sorted(entries.values(), key=lambda e: e["file"]))
    tmp = index_path(expdir) + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(doc, fh, indent=1)
    os.replace(tmp, index_path(expdir))


def register(expdir, path, kind, comp=None, x=None, x_unit=None, shape=None, params=None):
    """Record one spectrum written by Pheasant NMR in the index of its job: ``kind`` is "2d", "ip" ... "plane"; ``x`` the delay of a plane (``x_unit``), ``params`` the
    processing parameters it came from (compact copy)."""
    from . import __version__
    entries = read_index(expdir)
    keep = {k: v for k, v in (params or {}).items() if k not in ("display", "oned", "series")}
    entries[os.path.basename(path)] = dict(
        file=os.path.basename(path), kind=kind, comp=comp, x=x, x_unit=x_unit, shape=list(shape) if shape is not None else None,
        written=datetime.datetime.now().isoformat(timespec="seconds"), pheasant=__version__, params=keep or None)
    _write_index(expdir, entries)


def rebuild_index(expdir):
    """Make the index agree with the files in ``PheasantNMR/``: keep the entries of files that exist, add the ones that are missing (kind from the name)."""
    entries = {k: v for k, v in read_index(expdir).items() if os.path.isfile(os.path.join(out_dir(expdir), k))}
    n = re.escape(job_name(expdir))
    alt = SUFFIX
    for f in sorted(glob.glob(os.path.join(out_dir(expdir), "*.ucsf"))):
        fn = os.path.basename(f)
        if fn in entries:
            continue
        m = re.fullmatch(rf"{n}(?:-(IP|AP|up|down|NOE|REF|3D|p\d\d))?-(?:{alt})\.ucsf", fn)
        comp = m.group(1) if m else None
        kind = "plane" if comp and re.fullmatch(r"p\d\d", comp) else (comp.lower() if comp else "2d")      # "3d" for the cube
        x = None
        if kind == "plane":                                                   # the delay of plane k from the lists of the job
            try:
                from .bruker import series_layout
                sl = series_layout(expdir)
                vals = sl.get("values") or []
                k = int(comp[1:]) - 1
                x = vals[k] if k < len(vals) and sl.get("unit") == "ms" else None
            except Exception:
                x = None
        entries[fn] = dict(file=fn, kind=kind, comp=comp, x=x, x_unit="ms" if x is not None else None, shape=None, written=datetime.datetime.fromtimestamp(os.path.getmtime(f)).isoformat(timespec="seconds"),
                           pheasant=None, params=None)
    _write_index(expdir, entries)


def safe_label(name: str) -> bool:
    """a folder / job name that may be written into the page: no characters that make markup (< > & " ' ` and control characters)"""
    return not any(c in name for c in '<>&"\'`') and name.isprintable()
