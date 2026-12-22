"""The analysis results of the experiments of a project, apart from the peaks: a pool where the user collects what the analyses found.

Each experiment keeps its own results, ``<job>/PheasantNMR/results.json`` (``pheasant-results``, version 2): one **column** for each result the user added (a name of their own: R1, R2,
hetNOE, J ...) with where it came from (analysis, spectra, model, unit, date), and for every peak that has a value the value and its error, together with a snapshot of the peak
(assignment and position) when it was measured. Nothing is assumed between experiments: a result is saved whether the peaks are assigned or not.

``pool`` lists the results of all experiments side by side. Every result is a group of its own (the peak - job and number -, its 1H and 15N, the value and its error), so that each value
stays with the position it was measured at. Values of different experiments share a row **only when the assignment and the position are identical** (the same assignment, or both without
one, and 1H and 15N within a very small tolerance); nothing is attached by closeness. Nothing in the peak lists or the assignments is changed.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os

from . import paths
from . import peaktable as pt

FORMAT = "pheasant-results"
FORMATS = (FORMAT,)
VERSION = 2
TOL = (0.005, 0.05)               # 1H, 15N ppm: positions that count as identical


class Exists(ValueError):
    """A result of that name is already in this experiment (the caller asks the user whether to replace it)."""


def path(job_dir: str) -> str:
    return os.path.join(paths.out_dir(job_dir), "results.json")


def new_table(job: str = "") -> dict:
    from . import __version__
    return dict(format=FORMAT, version=VERSION, pheasant=__version__, job=str(job), updated=pt.now(), columns=[], peaks={}, values={})


def load(job_dir: str) -> dict:
    p = path(job_dir)
    job = os.path.basename(job_dir.rstrip("/"))
    if not os.path.isfile(p):
        return new_table(job)
    t = json.load(open(p))
    if t.get("format") not in FORMATS or t.get("version") != VERSION:
        raise ValueError(f"{p} is not a Pheasant NMR analysis table of this version")
    return t


def save(job_dir: str, table: dict) -> str:
    table["updated"] = pt.now()
    p = path(job_dir)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(table, fh, indent=1)
    os.replace(tmp, p)
    return p


def _clean_name(name) -> str:
    s = " ".join(str(name or "").split())[:60]
    if not s:
        raise ValueError("give the result a name (R1, R2, hetNOE, J ...)")
    return s


def snapshot(peak: dict, peak_table: dict) -> dict:
    a = peak.get("assignment") or {}
    ih, inn = pt.dim_index(peak_table, "1H"), pt.dim_index(peak_table, "15N")
    pos = [round(peak["pos"][i]["ppm"], 4) if i is not None and i < len(peak["pos"]) else None for i in (ih, inn)]
    assigned = pt.is_assigned(a)
    return dict(label=pt.label_of(a) if assigned else "", resn=a.get("resn") if assigned else None, resname=a.get("resname") if assigned else None, pos=pos)


def add_column(table: dict, name: str, peak_table: dict, values: list, analysis: str = "", unit: str = "", source: dict = None, model: str = "", output: str = "",
               replace: bool = False) -> dict:
    """Add the results of ``values`` (``[dict(pid, value, err)]``, ids of the peaks of ``peak_table``) as a column called ``name``. A column of the same name is an error
    (``Exists``) unless ``replace``. Returns the column."""
    name = _clean_name(name)
    old = next((c for c in table["columns"] if c["name"] == name), None)
    if old is not None and not replace:
        raise Exists(f"there is a result called {name!r} already")
    pos = None
    if old is not None:                                  # replaced in place: the same id and the same place in the list (the Results tab does not jump)
        pos = table["columns"].index(old)
        delete_column(table, old["id"])
    ids = [int(c["id"][1:]) for c in table["columns"] if c["id"][1:].isdigit()]
    cid = old["id"] if old is not None else "c%d" % (max(ids + [0]) + 1)
    by = {q["id"]: q for q in peak_table["peaks"]}
    n = 0
    for v in values:
        q = by.get(v.get("pid"))
        r = v.get("value")
        if q is None or r is None or r != r:
            continue
        table["peaks"][str(q["id"])] = snapshot(q, peak_table)
        table["values"].setdefault(str(q["id"]), {})[cid] = dict(value=float(r), err=None if v.get("err") is None else float(v["err"]))
        n += 1
    col = dict(id=cid, name=name, analysis=analysis, unit=str(unit or ""), source=source or {}, model=str(model or ""), output=output, date=pt.now(), n=n)
    if pos is None:
        table["columns"].append(col)
    else:
        table["columns"].insert(pos, col)
    return col


def delete_column(table: dict, cid: str) -> bool:
    k = len(table["columns"])
    table["columns"] = [c for c in table["columns"] if c["id"] != cid]
    for pid in list(table["values"]):
        table["values"][pid].pop(cid, None)
        if not table["values"][pid]:
            del table["values"][pid]
            table["peaks"].pop(pid, None)
    return len(table["columns"]) < k


def rename_column(table: dict, cid: str, name: str) -> dict:
    name = _clean_name(name)
    if any(c["name"] == name and c["id"] != cid for c in table["columns"]):
        raise Exists(f"there is a result called {name!r} already")
    col = next((c for c in table["columns"] if c["id"] == cid), None)
    if col is None:
        raise ValueError("no such result")
    col["name"] = name
    return col


def jobs_with_results(project: str) -> list:
    """The experiments of the project that have an analysis table: ``[job]``, in the order of the folder."""
    out = []
    for d in sorted(os.listdir(project), key=paths.job_key):
        if os.path.isfile(path(os.path.join(project, d))):
            out.append(d)
    return out


# ---------------------------------------------------------------- the pool: the results of the experiments side by side
def pool(project: str, tol=TOL) -> dict:
    """The groups (results) and the rows. A row holds the entries (peaks with a value) that have the same assignment and the same position; an entry of an experiment never joins a row
    that already has a peak of that experiment."""
    columns, entries = [], []
    for job in jobs_with_results(project):
        tab = load(os.path.join(project, job))
        for c in tab["columns"]:
            columns.append(dict(c, key=f"{job}:{c['id']}", job=job))
        for p, vals in tab["values"].items():
            s = tab["peaks"].get(p) or {}
            entries.append(dict(job=job, pid=int(p), label=s.get("label", ""), resn=s.get("resn"), resname=s.get("resname"), pos=s.get("pos") or [None, None],
                                values={f"{job}:{cid}": v for cid, v in vals.items()}))
    entries.sort(key=lambda e: (e["resn"] is None, e["resn"] if e["resn"] is not None else 0, e["label"], e["pos"][0] if e["pos"][0] is not None else 0, e["job"], e["pid"]))
    rows = []
    for e in entries:
        home = None
        for r in rows:
            if e["job"] in r["jobs"] or r["label"] != e["label"]:
                continue
            if None in e["pos"] or None in r["pos"] or abs(e["pos"][0] - r["pos"][0]) > tol[0] or abs(e["pos"][1] - r["pos"][1]) > tol[1]:
                continue
            home = r
            break
        if home is None:
            home = dict(label=e["label"], resn=e["resn"], resname=e["resname"], pos=e["pos"], jobs=set(), cells={})
            rows.append(home)
        home["jobs"].add(e["job"])
        for key, v in e["values"].items():
            home["cells"][key] = dict(value=v["value"], err=v.get("err"), from_job=e["job"], from_pid=e["pid"], pos=e["pos"])
    for r in rows:
        r["jobs"] = sorted(r["jobs"])
    names = {}
    for c in columns:
        names.setdefault(c["name"], []).append(c)
    for n, cs in names.items():
        for c in cs:
            c["header"] = n if len(cs) == 1 else f"{n} (job {c['job']})"
    return dict(tol=list(tol), columns=columns, rows=rows)


def _g(v) -> str:
    return "" if v is None else ("%.6g" % v)


def to_csv(m: dict, fmt: str = "wide") -> str:
    """``wide``: one row per assignment-and-position; for every result the peak the value is from (``<name>_peak``, job:number), its ``<name>_1H`` and ``<name>_15N``, the value
    and its error; ``long``: one row per value. The details of every result are comment lines."""
    cols = m["columns"]
    out = io.StringIO()
    wr = csv.writer(out, lineterminator="\n")
    out.write(f"# values share a row only when the assignment is the same and 1H and 15N are within {m['tol'][0]} and {m['tol'][1]} ppm; nothing is attached by closeness\n")
    for c in cols:
        src = "; ".join(f"{k}={v}" for k, v in (c.get("source") or {}).items())
        out.write(f"# {c['header']}: {c.get('analysis', '')}, experiment {c['job']}, {src}{', model ' + c['model'] if c.get('model') else ''}, unit {c.get('unit') or '-'}, {c.get('date', '')}\n")
    if fmt == "long":
        wr.writerow(["result", "experiment", "peak", "assignment", "1H", "15N", "value", "error", "unit", "analysis"])
        for r in m["rows"]:
            for c in cols:
                v = r["cells"].get(c["key"])
                if v:
                    p = v.get("pos") or [None, None]
                    wr.writerow([c["header"], c["job"], f"job{v['from_job']}:{v['from_pid']}", r["label"], _g(p[0]), _g(p[1]), _g(v["value"]), _g(v.get("err")), c.get("unit", ""), c.get("analysis", "")])
        return out.getvalue()
    if fmt != "wide":
        raise ValueError("format: wide or long")
    wr.writerow(["assignment", "1H", "15N"] + [x for c in cols for x in (c["header"] + "_peak", c["header"] + "_1H", c["header"] + "_15N", c["header"], c["header"] + "_err")])
    for r in m["rows"]:
        line = [r["label"], _g(r["pos"][0]), _g(r["pos"][1])]
        for c in cols:
            v = r["cells"].get(c["key"])
            if v:
                p = v.get("pos") or [None, None]
                line += [f"job{v['from_job']}:{v['from_pid']}", _g(p[0]), _g(p[1]), _g(v["value"]), _g(v.get("err"))]
            else:
                line += [""] * 5
        wr.writerow(line)
    return out.getvalue()
