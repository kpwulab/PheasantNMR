"""Assignments of peaks: save them next to an experiment, find them in a project folder, and take them to the spectrum of another experiment.

A source of assignments is one of
* a **job** (experiment): ``PheasantNMR-assignments.list`` in its folder (written by *Save assignments of this job*), or, when there is none, the saved Analysis of the
  project (``PheasantNMR.analysis.json``) if it was made on that job's spectra: its peaks with their labels (kind ``job`` / ``analysis``);
* ``file``: any Sparky / POKY ``.list`` or CSV / TSV peak list in the project folder or one of its experiment folders.
The positions come from the source spectrum; the page snaps them to the maxima of the target spectrum (and can look for a systematic shift first).
"""
from __future__ import annotations

import datetime
import json
import os

from .peaklist import read_peaklist, write_poky_list, residue_number
from . import paths
from .paths import ASSIGN_NAME, ANALYSIS_NAME

_LIST_EXT = (".list", ".csv", ".tsv")


def under(project: str, path: str) -> bool:
    """Is ``path`` inside the project folder (after resolving links)?"""
    r, p = os.path.realpath(project), os.path.realpath(path)
    return p == r or p.startswith(r + os.sep)


def _assigned(peaks) -> int:
    return sum(1 for p in peaks if (p.get("assign") or "") not in ("", "?-?"))


def analysis_peaks(fn: str) -> list:
    """The peaks of a saved Analysis as a peak list (positions of the first spectrum, labels, residue numbers)."""
    out = []
    for p in json.load(open(fn)).get("peaks", []):
        lab = p.get("label") or ""
        res = p.get("resn")
        out.append(dict(assign=lab or "?-?", w1=float(p["y0"]), w2=float(p["x0"]), height=None, volume=None,
                        res=res if res is not None else (residue_number(lab) if lab else None)))
    return out


def table_peaks(fn: str) -> list:
    """The peaks of a ``peaks.json`` as a peak list (1H = w2, 15N = w1, labels, residue numbers); a table that is not 1H / 15N gives an empty list."""
    from . import peaktable as pt
    t = json.load(open(fn))
    ih, inn = pt.dim_index(t, "1H"), pt.dim_index(t, "15N")
    if ih is None or inn is None:
        return []
    out = []
    for q in t.get("peaks", []):
        a = q.get("assignment") or {}
        lab = pt.label_of(a) if pt.is_assigned(a) else ""
        out.append(dict(assign=lab or "?-?", w1=float(q["pos"][inn]["ppm"]), w2=float(q["pos"][ih]["ppm"]), height=q.get("height"), volume=q.get("volume"),
                        res=a.get("resn")))
    return out


def source_peaks(project: str, path: str) -> list:
    if not under(project, path):
        raise PermissionError("that file is not inside the project folder")
    if os.path.basename(path) == "peaks.json":
        return table_peaks(path)
    if os.path.basename(path) == ANALYSIS_NAME:
        return analysis_peaks(path)
    return read_peaklist(path)


def _when(path: str) -> str:
    return datetime.datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y-%m-%d %H:%M")


def analysis_job(project: str, fn: str):
    """The job (experiment folder) a saved Analysis was made on: the folder of its first spectrum, or None."""
    try:
        files = json.load(open(fn)).get("files", [])
    except (OSError, ValueError):
        return None
    root = os.path.realpath(project)
    for f in files:
        p = f.get("path") or ""
        if os.path.isabs(p):                                   # C:\... on Windows too
            rp = os.path.realpath(p)
            p = rp[len(root) + 1:] if rp.startswith(root + os.sep) else ""
        p = p.replace("\\", "/")
        first = p.split("/")[0]
        if first and os.path.isfile(os.path.join(project, first, "acqus")):
            return first
    return None


def find_sources(project: str, analysis_name: str = "") -> list:
    """Where assignments can be taken from, simplest first: **jobs** (experiments) that have assignments, then peak list files.
    A job has assignments when its peak table (``peaks.json``) has assigned peaks, else when ``PheasantNMR-assignments.list`` was saved (older versions: *Save assignments of this job* in its ``Pheasant NMR`` folder (*Save assignments of this job*; an older loose copy in the job
    folder counts too) or, when there is none, the saved Analysis of the project was made on its spectra and its peaks carry assignments.
    Returns list of dict(kind, job, name, path, n, assigned, when); ``name`` is what the page shows ("job 12")."""
    jobs, files = {}, []
    dirs = sorted((d for d in os.listdir(project) if os.path.isdir(os.path.join(project, d)) and not d.startswith(".") and d != paths.OUT),
                  key=paths.job_key)

    def read(f):
        try:
            return read_peaklist(f)
        except (OSError, ValueError):
            return []
    for sub in [""] + dirs:
        d = os.path.join(project, sub)
        if sub:
            pj = os.path.join(paths.out_dir(d), "peaks.json")                      # the peak table of the job: the list of its peaks and their assignments
            if os.path.isfile(pj):
                try:
                    pkj = table_peaks(pj)
                    if _assigned(pkj):
                        jobs[sub] = dict(kind="peaks", job=sub, name=f"job {sub}", path=pj, n=len(pkj), assigned=_assigned(pkj), when=_when(pj))
                except (OSError, ValueError, KeyError):
                    pass
            f = paths.find_assign(d)                                              # <job>/PheasantNMR/PheasantNMR-assignments.list (or an old loose one)
            pk = read(f) if f and sub not in jobs else []
            if pk:
                jobs[sub] = dict(kind="job", job=sub, name=f"job {sub}", path=f, n=len(pk), assigned=_assigned(pk), when=_when(f))
            ja = paths.job_analysis_path(d)                                        # the Analysis saved for this job counts when there is no list
            if sub not in jobs and os.path.isfile(ja):
                try:
                    pka = analysis_peaks(ja)
                    if _assigned(pka):
                        jobs[sub] = dict(kind="analysis", job=sub, name=f"job {sub}", path=ja, n=len(pka), assigned=_assigned(pka), when=_when(ja))
                except (OSError, ValueError, KeyError):
                    pass
        try:
            names = sorted(os.listdir(d))
        except OSError:
            continue
        for name in names:                                                          # peak list files of the user (not Pheasant NMR's own assignments list)
            f = os.path.join(d, name)
            if os.path.isfile(f) and name.lower().endswith(_LIST_EXT) and name != ASSIGN_NAME:
                pk = read(f)
                if pk:
                    files.append(dict(kind="file", job=None, name=(f"{sub}/" if sub else "") + name, path=f, n=len(pk), assigned=_assigned(pk), when=_when(f)))
    fn = paths.find_analysis(project)
    if fn:
        try:
            pk = analysis_peaks(fn)
            job = analysis_job(project, fn)
            if _assigned(pk) and not (job and job in jobs):          # an explicitly saved list of that job wins
                key = job or "(analysis)"
                jobs[key] = dict(kind="analysis", job=job, name=f"job {job}" if job else "the saved analysis", path=fn, n=len(pk),
                                 assigned=_assigned(pk), when=_when(fn))
        except (OSError, ValueError, KeyError):
            pass
    order = paths.job_key
    return [jobs[k] for k in sorted(jobs, key=order)] + files


def save_assignments(project: str, spectrum: str, peaks: list) -> str:
    """Write the peaks (dicts with assign, w1, w2, height) as ``PheasantNMR-assignments.list`` in the folder of ``spectrum``."""
    if not under(project, spectrum):
        raise PermissionError("the spectrum is not inside the project folder")
    dest = paths.assign_path(paths.job_of(spectrum))                                   # <job>/PheasantNMR/PheasantNMR-assignments.list
    write_poky_list(dest, [dict(assign=p.get("assign") or "?-?", w1=float(p["w1"]), w2=float(p["w2"]), height=p.get("height")) for p in peaks])
    return dest
