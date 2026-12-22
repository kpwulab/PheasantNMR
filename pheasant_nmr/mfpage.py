"""Analysis > ModelFree: the page side of modelfree.py.

Data (one source per field; two sources at one field stop the run and the person picks one):
* autoRelax runs (result.json) of this project or of another project in the list (a second field is usually another data folder);
* tables imported into the project (CSV / TSV: residue, R1 or T1, R2 or T2, NOE with their errors; one field per table or a field column) and BMRB
  entries (an entry number, fetched from the BMRB API, or an NMR-STAR file); kept in PheasantNMR/modelfree/data/;
* the saved Relaxation / Peak ratios analyses of the jobs (Data analysis), grouped by field.
R1rho is never used as R2 .
The NH directions come from a structure of the project (template, a PDB / mmCIF of the folder, a structure calculation) or none (isotropic tensor
only); its numbering is put on the data's with the project sequence as the reference, as autoPilot does (modelfree.calibrate_numbering).
Runs are written to <project>/PheasantNMR/modelfree/mf-YYYYMMDD-HHMMSS/ (modelfree.csv / .json, tensor2_data.txt, the figure, inputs.json).
"""
import datetime
import json
import os
import re
import threading
import time
import uuid

from . import modelfree as MF


def runs_dir(project: str) -> str:
    return os.path.join(project, "PheasantNMR", "modelfree")


def data_dir(project: str) -> str:
    return os.path.join(runs_dir(project), "data")


AA3 = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L", LYS="K", MET="M", PHE="F", PRO="P",
           SER="S", THR="T", TRP="W", TYR="Y", VAL="V")


# ---------------------------------------------------------------- sources: autoRelax runs
def _rx_runs(project: str):
    d = os.path.join(project, "PheasantNMR", "relaxauto")
    if not os.path.isdir(d):
        return []
    return [os.path.join(d, n, "result.json") for n in sorted(os.listdir(d), reverse=True) if os.path.isfile(os.path.join(d, n, "result.json"))]


def _rx_info(path: str, here: bool, pname: str) -> dict:
    r = json.load(open(path))
    J = r.get("jobs") or {}
    field = next((float(J[k]["sfo1"]) for k in ("r1", "r2", "noe") if (J.get(k) or {}).get("sfo1")), None)
    if field is None:
        try:
            field = MF.dataset_from_autorelax(path).field
        except Exception:
            field = None
    temps = [J[k]["temp_K"] for k in ("r1", "r2", "noe") if (J.get(k) or {}).get("temp_K")]
    rows = r.get("rows") or []
    full = sum(1 for x in rows if all(x.get(k) is not None for k in ("r1", "r2", "noe")))
    run = os.path.basename(os.path.dirname(path))
    return dict(kind="autorelax", id=path, path=path, run=run, label="autoRelax " + run.replace("rx-", ""), project=pname, here=here, field_mhz=field,
                temp_K=sum(temps) / len(temps) if temps else None, n=len(rows), n_full=full,
                detail=", ".join("%s job %s" % (k.upper(), (J.get(k) or {}).get("job")) for k in ("r1", "r2", "noe") if J.get(k)))


# ---------------------------------------------------------------- sources: imported tables and BMRB entries
def _imports(project: str):
    d = data_dir(project)
    out = []
    if os.path.isdir(d):
        for n in sorted(os.listdir(d)):
            if n.endswith(".json"):
                try:
                    r = json.load(open(os.path.join(d, n)))
                except Exception:
                    continue
                rows = r.get("rows") or {}
                full = sum(1 for v in rows.values() if v[0] is not None and v[2] is not None and v[4] is not None)
                kinds = [k for i, k in ((0, "R1"), (2, "R2"), (4, "NOE")) if any(v[i] is not None for v in rows.values())]
                out.append(dict(kind="import", id=n[:-5], path=os.path.join(d, n), label=r.get("source") or n[:-5], project=os.path.basename(project.rstrip("/")),
                                here=True, field_mhz=r.get("field"), temp_K=r.get("temp_K"), n=len(rows), n_full=full,
                                detail="imported %s; %s%s" % ((r.get("created") or "")[:10], ", ".join(kinds), "; " + r["lists"] if r.get("lists") else "")))
    return out


def _load_import(path: str) -> "MF.Dataset":
    r = json.load(open(path))
    return MF.Dataset(r["field"], {int(k): tuple(v) for k, v in r["rows"].items()}, label=r.get("source") or os.path.basename(path), temp_K=r.get("temp_K"),
                      names={int(k): v for k, v in (r.get("names") or {}).items()})


def _safe(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    return s[:60] or "table"


def _save_import(project: str, name: str, field: float, rows: dict, names: dict, source: str, temp_K=None, notes=None, lists: str = "") -> str:
    os.makedirs(data_dir(project), exist_ok=True)
    nid = "%s_%.0fMHz" % (_safe(name), field)
    f = os.path.join(data_dir(project), nid + ".json")
    if os.path.exists(f):
        raise ValueError("an import named %s is already in the project: delete it first or give another name" % nid)
    with open(f, "w") as fh:
        json.dump(dict(format="pheasant-mf-data", source=source, lists=lists, field=float(field), temp_K=temp_K, rows={str(k): list(v) for k, v in sorted(rows.items())},
                       names={str(k): v for k, v in names.items()}, notes=notes or [], created=datetime.datetime.now().isoformat(timespec="seconds")), fh, indent=1)
    return nid


def delete_import(project: str, nid: str) -> None:
    f = os.path.join(data_dir(project), os.path.basename(nid) + ".json")
    if not os.path.isfile(f):
        raise ValueError("no such import")
    os.remove(f)


_HDR_RES = {"residue", "res", "resid", "resnum", "residuenumber", "resno", "residueno", "seqid", "number", "n", "num", "position", "pos"}
_HDR_NAME = {"resname", "residuename", "aa", "aminoacid", "name", "compid", "restype", "type"}
_HDR_FIELD = {"field", "fieldmhz", "mhz", "b0", "frequency", "spectrometer", "sfo1", "fieldstrength"}
_VAL = {"r1": "R1", "r2": "R2", "t1": "T1", "t2": "T2", "noe": "NOE", "hetnoe": "NOE", "nhnoe": "NOE", "hnnoe": "NOE", "hnoe": "NOE", "1h15nnoe": "NOE",
        "heteronuclearnoe": "NOE"}


def _hdr(col: str):
    """(role, quantity, is_error, unit) of a column header"""
    raw = col.strip()
    unit = ""
    m = re.search(r"[\(\[]([^\)\]]*)[\)\]]", raw)
    if m:
        unit = m.group(1).strip().lower()
        raw = (raw[:m.start()] + raw[m.end():]).strip()
    k = re.sub(r"[^a-z0-9]", "", raw.lower())
    if re.search(r"rho|t1r|r1r(?!2)", k):
        return ("rho", None, False, unit)
    if k in _HDR_RES:
        return ("res", None, False, unit)
    if k in _HDR_NAME:
        return ("name", None, False, unit)
    if k in _HDR_FIELD:
        return ("field", None, False, unit)
    for key, q in sorted(_VAL.items(), key=lambda x: -len(x[0])):
        for pre in ("d", "err", "error", "sd", "sigma", "delta", "u"):
            if k == pre + key:
                return ("val", q, True, unit)
        for suf in ("err", "error", "sd", "sigma", "e", "uncertainty", "std", "stdev"):
            if k == key + suf:
                return ("val", q, True, unit)
        for us in ("ms", "s"):                                   # T1ms, T2_s: the unit written into the name
            if q in ("T1", "T2") and k == key + us:
                return ("val", q, False, unit or us)
            for pre in ("d", "err", "sd"):
                if q in ("T1", "T2") and (k == pre + key + us or k == key + us + pre or k == key + "err" + us):
                    return ("val", q, True, unit or us)
        if k == key:
            return ("val", q, False, unit)
    return (None, None, False, unit)


def _resparse(v: str):
    """'10', 'A10', 'Ala10', 'A10N-A10H', '10A' -> (10, 'A' or None)"""
    m = re.match(r"^\s*([A-Za-z]{1,3})?\s*(-?\d+)\s*([A-Za-z])?", v or "")
    if not m:
        return None, None
    n = int(m.group(2))
    a = m.group(1)
    if a:
        a = a.upper()
        a = AA3.get(a) if len(a) == 3 else (a if len(a) == 1 and a in "ACDEFGHIKLMNPQRSTVWY" else None)
    elif m.group(3) and m.group(3).upper() in "ACDEFGHIKLMNPQRSTVWY" and not re.match(r"^\s*-?\d+\s*[A-Za-z]{2}", v):
        a = m.group(3).upper()
    return n, a


def parse_table(text: str, field=None) -> list:
    """a CSV / TSV / space-separated table -> [dict(field, rows {res: (R1, dR1, R2, dR2, NOE, dNOE)}, names, notes)], one per field (a field column, or the
    field given). Rates in s-1; T1 / T2 need their unit in the header (T1 (ms), T2_s). Every value needs its error. R1rho columns are refused."""
    lines = [ln for ln in text.replace("\r", "").split("\n") if ln.strip() and not ln.lstrip().startswith("#")]
    if len(lines) < 2:
        raise ValueError("the table needs a header line and at least one row")
    head = lines[0]
    sep = "," if "," in head else "\t" if "\t" in head else ";" if ";" in head else None
    split = (lambda ln: [x.strip().strip('"') for x in ln.split(sep)]) if sep else (lambda ln: ln.split())
    cols = split(head)
    roles = [_hdr(c) for c in cols]
    if any(r[0] == "rho" for r in roles):
        raise ValueError("an R1rho / T1rho column: R1rho cannot be used for the model-free analysis here (it is not R2; its analysis needs the offset and the "
                         "spin-lock field and is not in Pheasant yet). Give R2 or T2 from a CPMG / Hahn-echo experiment")
    ires = next((i for i, r in enumerate(roles) if r[0] == "res"), 0 if roles and roles[0][0] is None else None)
    if ires is None:
        raise ValueError("no residue column (residue, res, resid ...)")
    iname = next((i for i, r in enumerate(roles) if r[0] == "name"), None)
    ifield = next((i for i, r in enumerate(roles) if r[0] == "field"), None)
    col = {}
    for i, (role, q, err, unit) in enumerate(roles):
        if role == "val":
            key = (q, err)
            if key in col:
                raise ValueError("two columns for %s%s (%s and %s)" % ("the error of " if err else "", q, cols[col[key][0]], cols[i]))
            col[key] = (i, unit)
    notes = []
    want = {}
    for q, alt in (("R1", "T1"), ("R2", "T2"), ("NOE", None)):
        have = (q, False) in col
        have_alt = alt and (alt, False) in col
        if have and have_alt:
            raise ValueError("both %s and %s columns: keep one" % (q, alt))
        if not have and not have_alt:
            if q == "NOE":
                notes.append("no NOE column: the fit uses R1 and R2 only (fewer models can be tested)")
                continue
            raise ValueError("no %s (or %s) column" % (q, alt))
        use = q if have else alt
        if (use, True) not in col:
            raise ValueError("no error column for %s (dR1, R1_err, R1 sd ...): the fit weights every value by its error" % use)
        unit = (col[(use, False)][1] or "").replace(" ", "")
        if use in ("T1", "T2"):
            if unit not in ("ms", "s", "sec", "msec"):
                raise ValueError("the %s column has no unit: write %s (ms) or %s (s) in the header" % (use, use, use))
            sc = 1e-3 if unit in ("ms", "msec") else 1.0
        else:
            sc = 1000.0 if unit in ("ms-1", "1/ms", "ms^-1") else 1.0
        want[q] = (use, col[(use, False)][0], col[(use, True)][0], sc)
    groups, names = {}, {}
    for ln in lines[1:]:
        p = split(ln)
        if len(p) < len(cols):
            p += [""] * (len(cols) - len(p))
        n, a = _resparse(p[ires])
        if n is None:
            continue
        if iname is not None and p[iname]:
            nm = p[iname].strip().upper()
            a = AA3.get(nm, nm if len(nm) == 1 else a)
        f = None
        if ifield is not None:
            try:
                f = float(p[ifield])
            except ValueError:
                raise ValueError("residue %d: field '%s' is not a number" % (n, p[ifield]))
        else:
            f = field
        if f is None:
            raise ValueError("give the field (1H MHz) of the table, or add a field column")
        num = lambda s: None if s.strip() in ("", "nan", "NaN", "NA", "-", "?", ".") else float(s)
        vals = []
        for q in ("R1", "R2", "NOE"):
            if q not in want:
                vals += [None, None]
                continue
            use, iv, ie, sc = want[q]
            try:
                v, e = num(p[iv]), num(p[ie])
            except ValueError:
                raise ValueError("residue %d: %s '%s' / '%s' is not a number" % (n, use, p[iv], p[ie]))
            if v is not None and use in ("T1", "T2"):
                T, eT = v * sc, (e * sc if e is not None else None)
                v, e = (1.0 / T, eT / T ** 2 if eT is not None else None) if T > 0 else (None, None)
            elif v is not None:
                v, e = v * sc, (e * sc if e is not None else None)
            vals += [v, e]
        g = groups.setdefault(round(float(f), 1), {})
        if n in g:
            raise ValueError("residue %d is listed twice at %.1f MHz: keep one row per residue and field" % (n, f))
        g[n] = tuple(vals)
        if a:
            if names.get(n, a) != a:
                raise ValueError("residue %d is %s in one row and %s in another" % (n, names[n], a))
            names[n] = a
    if not groups:
        raise ValueError("no rows with a residue number")
    return [dict(field=f, rows=g, names={n: names[n] for n in g if n in names}, notes=list(notes)) for f, g in sorted(groups.items())]


def import_table(project: str, text: str, name: str, field=None, temp_K=None) -> dict:
    parts = parse_table(text, field)
    saved = []
    for p in parts:
        saved.append(_save_import(project, os.path.splitext(name or "table")[0], p["field"], p["rows"], p["names"], "table %s" % (name or ""),
                                  temp_K, p["notes"]))
    return dict(saved=saved, notes=sorted({x for p in parts for x in p["notes"]}))


def fetch_bmrb(entry: str) -> dict:
    """the entry from the BMRB API (internet); a generic client name, no personal details"""
    import urllib.request
    if not re.fullmatch(r"\d{1,6}", str(entry).strip()):
        raise ValueError("a BMRB entry number (digits)")
    req = urllib.request.Request("https://api.bmrb.io/v2/entry/%s" % str(entry).strip(), headers={"User-Agent": "PheasantNMR", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as fh:
        d = json.load(fh)
    if isinstance(d, dict) and d.get("error"):
        raise ValueError("BMRB: %s" % d["error"])
    return d


def import_bmrb(project: str, entry: str = "", text: str = "", choose: dict = None) -> dict:
    """the R1 / R2 / NOE lists of a BMRB entry, one import per field. When a field has two lists of one kind, nothing is saved: the lists are returned
    (needs_choice) and the person picks one """
    from . import bmrbrelax as BR
    e = BR.read(fetch_bmrb(entry)) if entry and not text else BR.read(text=text)
    if not e["lists"]:
        raise ValueError("no 15N R1 / R2 / NOE lists in this entry" + (" (R1rho lists %s are not used)" % ", ".join(e["rho"]) if e["rho"] else ""))
    g = BR.by_field(e)
    choose = choose or {}
    need = []
    for f, kk in sorted(g.items()):
        for k, L in kk.items():
            if len(L) > 1 and choose.get("%d:%s" % (f, k)) not in [x["name"] for x in L]:
                need.append(dict(key="%d:%s" % (f, k), field=f, kind=k, lists=[dict(name=x["name"], n=x["n"], unit=x["unit"], details=x["details"],
                                                                                coherence=x["coherence"]) for x in L]))
    eid = e["entry"] or entry or "entry"
    if need:
        return dict(needs_choice=need, entry=eid, title=e["title"])
    saved, notes = [], list(e["notes"])
    if e["rho"]:
        notes.append("R1rho list(s) not used: " + ", ".join(e["rho"]))
    for f, kk in sorted(g.items()):
        pick = {k: (L[0] if len(L) == 1 else next(x for x in L if x["name"] == choose["%d:%s" % (f, k)])) for k, L in kk.items()}
        fld = next(iter(pick.values()))["field"]
        res = sorted(set().union(*[set(x["rows"]) for x in pick.values()]))
        rows, names = {}, {}
        for n in res:
            v = []
            for k in ("R1", "R2", "NOE"):
                v += list(pick[k]["rows"].get(n, (None, None))) if k in pick else [None, None]
            rows[n] = tuple(v)
            for x in pick.values():
                if n in x["names"]:
                    names[n] = x["names"][n]
        missing = [k for k in ("R1", "R2", "NOE") if k not in pick]
        nid = _save_import(project, "BMRB%s" % eid, fld, rows, names, "BMRB %s" % eid, e["temp_K"], (["no %s list at this field" % "/".join(missing)] if missing else []),
                           lists="lists " + ", ".join(pick[k]["name"] for k in ("R1", "R2", "NOE") if k in pick))
        saved.append(nid)
    return dict(saved=saved, entry=eid, title=e["title"], notes=notes)


EXAMPLE_CSV = ("# PheasantNMR model-free data: one row per residue; rates in s-1 (or T1 / T2 with the unit in the header, e.g. T1 (ms)); every value with its\n"
               "# error. One field per table (give it when importing) or a field column (1H MHz). R1rho / T1rho cannot be used as R2.\n"
               "residue,R1,R1_err,R2,R2_err,NOE,NOE_err\nM1,1.712,0.032,6.95,0.12,0.62,0.03\nQ2,1.698,0.030,7.10,0.11,0.78,0.02\n")


# ---------------------------------------------------------------- sources: the saved Relaxation / Peak ratios analyses of the jobs
def _job_analyses(project: str) -> dict:
    """{field (rounded): dict(field, temp, r1 [jobs], r2 [jobs], noe [jobs])} from <job>/PheasantNMR/analysis.json; R1rho jobs listed apart"""
    from . import hdx as HX
    from .relaxauto import kind_of, _acq
    g, rho = {}, []
    for n in HX.project_jobs(project):
        d = os.path.join(project, n)
        f = os.path.join(d, "PheasantNMR", "analysis.json")
        if not os.path.isfile(f):
            continue
        try:
            a = json.load(open(f))
        except Exception:
            continue
        m = a.get("mode2")
        if m not in ("relax", "noe") or not any((p.get("res") or {}) for p in a.get("peaks") or []):
            continue
        k = kind_of(d)
        if k == "r1rho":
            rho.append(n)
            continue
        kind = "noe" if m == "noe" else k if k in ("r1", "r2") else None
        if not kind:
            continue
        q = _acq(d)
        try:
            fld = float(q.get("SFO1"))
        except (TypeError, ValueError):
            continue
        e = g.setdefault(round(fld), dict(field=fld, temps=[], r1=[], r2=[], noe=[]))
        e[kind].append(n)
        if q.get("TE"):
            e["temps"].append(float(q["TE"]))
    return dict(groups=g, rho=rho)


def _analysis_rows(project: str, job: str, kind: str):
    from .relaxauto import BACKBONE
    a = json.load(open(os.path.join(project, job, "PheasantNMR", "analysis.json")))
    out, names, twice = {}, {}, set()
    for p in a.get("peaks") or []:
        r = p.get("res") or {}
        if p.get("use") is False or not r or not BACKBONE.match(p.get("label") or ""):
            continue
        m = re.match(r"^\s*([A-Za-z])\s*(-?\d+)", p.get("label") or "")
        n = int(p["resn"]) if p.get("resn") is not None else int(m.group(2))
        if kind == "noe":
            v, e = r.get("noe"), r.get("noe_err")
        else:                                                     # the Relaxation analysis keeps the delays in ms: R = rate x 1000 (as its page shows it)
            v = r.get("rate") * 1000 if r.get("rate") is not None else None
            e = r.get("rate_err") * 1000 if r.get("rate_err") is not None else None
        if v is None:
            continue
        if n in out:
            twice.add(n)
        out[n] = (v, e)
        names[n] = m.group(1).upper()
    for n in twice:                                               # two peaks of one residue: neither is used (check them in the analysis)
        out.pop(n, None)
    return out, names, sorted(twice)


def _analysis_dataset(project: str, field: float, jobs: dict):
    rows, names, notes = {}, {}, []
    parts = {}
    for k in ("r1", "r2", "noe"):
        if jobs.get(k):
            parts[k], nm, tw = _analysis_rows(project, jobs[k], k)
            names.update(nm)
            if tw:
                notes.append("%s job %s: residues %s have two peaks, not used" % (k.upper(), jobs[k], ", ".join(map(str, tw))))
    for n in sorted(set().union(*[set(v) for v in parts.values()]) if parts else []):
        v = []
        for k in ("r1", "r2", "noe"):
            v += list(parts.get(k, {}).get(n, (None, None)))
        rows[n] = tuple(v)
    ds = MF.Dataset(field, rows, label="analyses " + ", ".join("%s %s" % (k.upper(), jobs[k]) for k in ("r1", "r2", "noe") if jobs.get(k)), names=names)
    ds.notes = notes
    return ds, []


def _analysis_sources(project: str) -> list:
    A = _job_analyses(project)
    out = []
    for f, e in sorted(A["groups"].items()):
        multi = {k: e[k] for k in ("r1", "r2", "noe") if len(e[k]) > 1}
        out.append(dict(kind="analyses", id="analyses@%d" % f, label="Relaxation / Peak ratios analyses", project=os.path.basename(project.rstrip("/")), here=True,
                        field_mhz=e["field"], temp_K=sum(e["temps"]) / len(e["temps"]) if e["temps"] else None, jobs={k: e[k] for k in ("r1", "r2", "noe")},
                        choose=multi, n=None, n_full=None,
                        detail=", ".join("%s job%s %s" % (k.upper(), "s" if len(e[k]) > 1 else "", "/".join(e[k])) for k in ("r1", "r2", "noe") if e[k])))
    if A["rho"]:
        out.append(dict(kind="note", id="rho", label="R1rho jobs %s: not used (R1rho is not R2)" % ", ".join(A["rho"])))
    return out


def sources(project: str) -> dict:
    """all the data the page offers: this project's autoRelax runs, imports and saved analyses, then the autoRelax runs of the other projects"""
    from . import projects
    out, seen = [], set()
    for f in _rx_runs(project):
        try:
            out.append(_rx_info(f, True, os.path.basename(project.rstrip("/"))))
            seen.add(os.path.realpath(f))
        except Exception:
            pass
    out += _imports(project)
    try:
        out += _analysis_sources(project)
    except Exception:
        pass
    for p in projects.listing():
        if not p.get("exists") or os.path.realpath(p["path"]) == os.path.realpath(project):
            continue
        for f in _rx_runs(p["path"]):
            if os.path.realpath(f) in seen:
                continue
            try:
                out.append(_rx_info(f, False, p.get("name") or os.path.basename(p["path"].rstrip("/"))))
                seen.add(os.path.realpath(f))
            except Exception:
                pass
    return dict(runs=out)


def load_source(project: str, src: dict):
    """(Dataset, notes) of one chosen source"""
    k = src.get("kind")
    if k == "autorelax":
        p = str(src.get("path") or src.get("id") or "")
        if not (p.endswith("result.json") and os.path.isfile(p) and os.sep + "relaxauto" + os.sep in p):
            raise ValueError("not an autoRelax run: %s" % p)
        return MF.dataset_from_autorelax(p), []
    if k == "import":
        f = os.path.join(data_dir(project), os.path.basename(str(src.get("id") or "")) + ".json")
        if not os.path.isfile(f):
            raise ValueError("no such import: %s" % src.get("id"))
        return _load_import(f), []
    if k == "analyses":
        A = _job_analyses(project)["groups"]
        try:
            f = int(str(src.get("id", "")).split("@")[1])
        except (IndexError, ValueError):
            raise ValueError("unknown analyses")
        e = A.get(f)
        if not e:
            raise ValueError("no saved analyses at %d MHz" % f)
        pick = dict(src.get("jobs") or {})
        jobs = {}
        for kk in ("r1", "r2", "noe"):
            c = e[kk]
            if len(c) > 1:
                if pick.get(kk) not in c:
                    raise ValueError("%d MHz: %d %s analyses (jobs %s): choose one" % (f, len(c), kk.upper(), ", ".join(c)))
                jobs[kk] = pick[kk]
            elif c:
                jobs[kk] = c[0]
        ds, notes = _analysis_dataset(project, e["field"], jobs)
        ds.temp_K = sum(e["temps"]) / len(e["temps"]) if e["temps"] else None
        return ds, notes
    raise ValueError("unknown data source")


def structures(project: str) -> list:
    """[dict(id, label)] for the NH vectors: the project template, PDB / mmCIF files of the project folder, model 1 of the structure calculations"""
    from . import projects
    out = []
    try:
        s = projects.get_settings(project)
        if s.get("template"):
            out.append(dict(id="file:" + s["template"], label="%s (the project template)" % s["template"]))
    except Exception:
        pass
    have = {o["id"] for o in out}
    for m in sorted(os.listdir(project)) if os.path.isdir(project) else []:
        if re.search(r"\.(pdb|cif|ent)(\.gz)?$", m, re.I) and os.path.isfile(os.path.join(project, m)) and "file:" + m not in have:
            out.append(dict(id="file:" + m, label="%s (project folder)" % m))
    d3 = os.path.join(project, "PheasantNMR", "structure3d")
    if os.path.isdir(d3):
        for n in sorted(os.listdir(d3), reverse=True):
            fin = os.path.join(d3, n, "FINAL")
            if os.path.isdir(fin):
                for m in sorted(os.listdir(fin)):
                    if m.endswith(".pdb"):
                        out.append(dict(id="s3d:%s/%s" % (n, m), label="structure calculation %s, %s (model 1)" % (n.replace("run-", ""), m)))
                        break
    return out


def _structure_path(project: str, sid: str, tmp_dir: str):
    """a file path for modelfree.nh_vectors: the file itself, or model 1 of an ensemble written into the run folder"""
    if not sid:
        return None
    if sid.startswith("path:"):
        f = sid[5:]
        if not os.path.isfile(f):
            raise ValueError("structure file not found: %s" % f)
        return f
    if sid.startswith("file:"):
        f = os.path.join(project, os.path.basename(sid[5:]))
    elif sid.startswith("s3d:"):
        run, m = sid[4:].split("/", 1)
        f = os.path.join(project, "PheasantNMR", "structure3d", os.path.basename(run), "FINAL", os.path.basename(m))
    else:
        raise ValueError("unknown structure")
    if not os.path.isfile(f):
        raise ValueError("structure file not found: %s" % f)
    from .relaxauto import _first_model
    text = _first_model(f)
    if text.count("\nMODEL") or "ENDMDL" in open(f, errors="replace").read(200000):
        g = os.path.join(tmp_dir, "structure_model1" + (".cif" if "_atom_site." in text else ".pdb"))
        with open(g, "w") as fh:
            fh.write(text)
        return g
    return f


_JOBS: dict = {}


def start(project: str, sources: list = None, structure: str = "", chain: str = "", tensor: str = "auto", csa_ppm: float = -172.0, r_nh_A: float = 1.02,
          mc: int = MF.MC_N, runs: list = None) -> str:
    """sources: [dict(kind autorelax | import | analyses, id / path, jobs)] (runs: autoRelax result.json paths, the first form of the page)"""
    srcs = list(sources or []) + [dict(kind="autorelax", path=str(p)) for p in (runs or [])]
    if not srcs:
        raise ValueError("choose at least one data set")
    if tensor not in ("auto", "iso", "axial", "aniso"):
        raise ValueError("tensor: auto, iso, axial or aniso")
    if tensor in ("axial", "aniso") and not structure:
        raise ValueError("an axial or anisotropic tensor needs a structure (the NH directions)")
    csa, rnh, mc = float(csa_ppm), float(r_nh_A), int(mc)
    if not (-250 <= csa <= -100) or not (0.95 <= rnh <= 1.10) or not (0 <= mc <= 2000):
        raise ValueError("CSA -250 to -100 ppm, rNH 0.95 to 1.10 A, Monte Carlo 0 to 2000")
    loaded = [load_source(project, x) for x in srcs]                     # checked before the run starts (unknown files, analyses to choose)
    ds = [d for d, _ in loaded]
    fields = [round(d.field) for d in ds]
    dup = sorted({f for f in fields if fields.count(f) > 1})
    if dup:
        raise ValueError("two data sets at %s MHz: choose one per field (or delete the other)" % ", ".join(map(str, dup)))
    name = "mf-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = os.path.join(runs_dir(project), name)
    jid = uuid.uuid4().hex[:8]
    job = dict(id=jid, done=False, error=None, msg="starting", started=time.time(), run=name, log=[])
    _JOBS[jid] = job

    def log(s):
        job["msg"] = s
        job["log"].append(s)

    def go():
        try:
            from . import projects
            os.makedirs(out, exist_ok=True)
            order = sorted(range(len(ds)), key=lambda i: ds[i].field)
            dso = [ds[i] for i in order]
            spath = _structure_path(project, structure, out)
            try:
                st = projects.get_settings(project)
            except Exception:
                st = {}
            seq, first = st.get("sequence") or None, int(st.get("first") or 1)
            from . import __version__
            inputs = dict(sources=[srcs[i] for i in order], data=[d.label for d in dso], fields_mhz=[d.field for d in dso], structure=structure, structure_file=spath,
                          chain=chain or None, tensor=tensor, csa_ppm=csa, r_nh_A=rnh, mc=mc, sequence_from_project=bool(seq), first=first, pheasant=__version__,
                          created=datetime.datetime.now().isoformat(timespec="seconds"))
            with open(os.path.join(out, "inputs.json"), "w") as fh:
                json.dump(inputs, fh, indent=1)
            log("fitting: %d field(s) %s MHz, %s" % (len(dso), " + ".join("%.1f" % d.field for d in dso), "structure " + os.path.basename(spath) if spath else "no structure (isotropic)"))
            MF.run(dso, spath, chain or None, out, r_nh=rnh * 1e-10, csa=csa * 1e-6, tensor_kind=tensor if spath else "iso", mc=mc, log=log, sequence=seq, first=first)
            log("done")
        except Exception as e:
            job["error"] = "%s: %s" % (type(e).__name__, e)
        job["done"] = True

    threading.Thread(target=go, daemon=True).start()
    return jid


def status(jid: str) -> dict:
    j = _JOBS.get(jid)
    if not j:
        raise KeyError("unknown run")
    return dict(done=j["done"], failed=j["error"], msg=j["msg"], run=j["run"], log=j["log"][-20:], seconds=round(time.time() - j["started"], 1))


def list_runs(project: str) -> list:
    d = runs_dir(project)
    out = []
    if os.path.isdir(d):
        for n in sorted(os.listdir(d), reverse=True):
            f = os.path.join(d, n, "modelfree.json")
            if os.path.isfile(f):
                try:
                    i = json.load(open(os.path.join(d, n, "inputs.json")))
                except Exception:
                    i = {}
                try:
                    r = json.load(open(f))
                    out.append(dict(run=n, fields=r.get("fields_mhz"), tensor=(r.get("tensor") or {}).get("chosen"), structure=os.path.basename(i.get("structure_file") or "") or None,
                                    n=sum(1 for x in r.get("residues") or [] if x.get("model"))))
                except Exception:
                    pass
    return out


def summary(r: dict) -> dict:
    """counts for the page and the report: models, exact fits, rejected model 5, no model"""
    R = r.get("residues") or []
    fitted = [x for x in R if x.get("model")]
    models = {}
    for x in fitted:
        models[str(x["model"])] = models.get(str(x["model"]), 0) + 1
    return dict(n=len(R), fitted=len(fitted), models=models, exact=sum(1 for x in fitted if x.get("exact_fit")),
                m5_rejected=sum(1 for x in R if "model 5 rejected" in (x.get("note") or "")), unfitted=[x["residue"] for x in R if not x.get("model")])


def load_run(project: str, run: str) -> dict:
    n = os.path.basename(run)
    d = os.path.join(runs_dir(project), n)
    r = json.load(open(os.path.join(d, "modelfree.json")))
    try:
        r["inputs"] = json.load(open(os.path.join(d, "inputs.json")))
    except Exception:
        r["inputs"] = {}
    r["run"] = n
    r["summary"] = summary(r)
    r["figure"] = os.path.isfile(os.path.join(d, "modelfree.svg"))
    r["methods"] = methods(r)
    return r


FILES = ("modelfree.csv", "modelfree.json", "tensor2_data.txt", "modelfree.svg", "modelfree.png", "modelfree.pdf", "report.txt")


def file_path(project: str, run: str, name: str) -> str:
    if name not in FILES:
        raise ValueError("unknown file")
    f = os.path.join(runs_dir(project), os.path.basename(run), name)
    if name == "report.txt":
        with open(f, "w") as fh:
            fh.write(report_text(load_run(project, run)))
    if not os.path.isfile(f):
        raise ValueError("%s not in this run" % name)
    return f


REFS = [
    "[1] Kay LE, Torchia DA, Bax A (1989) Biochemistry 28:8972-8979 (15N R1, R2, NOE equations).",
    "[2] Lipari G, Szabo A (1982) J Am Chem Soc 104:4546-4559 and 4559-4570 (model-free spectral density, S2, te).",
    "[3] Clore GM, Szabo A, Bax A, Kay LE, Driscoll PC, Gronenborn AM (1990) J Am Chem Soc 112:4989-4991 (extended model: S2f, S2s, ts).",
    "[4] Woessner DE (1962) J Chem Phys 37:647-654 (rotational diffusion of a rigid body: isotropic, axial, anisotropic terms).",
    "[5] Tjandra N, Feller SE, Pastor RW, Bax A (1995) J Am Chem Soc 117:12562-12566 (tensor from R2/R1; residues with exchange or fast motion left out).",
    "[6] Dosset P, Hus JC, Blackledge M, Marion D (2000) J Biomol NMR 16:23-28 (TENSOR2; F-tests between tensor models).",
    "[7] d'Auvergne EJ, Gooley PR (2003) J Biomol NMR 25:25-39 (model selection by AIC).",
    "[8] d'Auvergne EJ, Gooley PR (2008) J Biomol NMR 40:107-119 and 121-133 (model-free optimisation and protocol; read only, no code used).",
]


def methods(r: dict) -> list:
    c = r.get("constants") or {}
    T = r.get("tensor") or {}
    i = r.get("inputs") or {}
    return [
        dict(title="Data", lines=[
            "R1, R2 and the {1H}-15N NOE of the backbone amides with their errors, one data set per field: autoRelax runs, the saved Relaxation / Peak "
            "ratios analyses of the jobs, or tables / BMRB entries imported into the project. Every value is used with its own error. R1rho is not used as R2.",
            "Structure numbering: put on the data's with the project sequence as the reference (as autoPilot), else with the residue names of the data; "
            "this run: %s." % ((r.get("numbering") or {}).get("note") or "no structure"),
            "This run: %s MHz; structure %s." % (" + ".join("%.1f" % f for f in r.get("fields_mhz") or []), os.path.basename(i.get("structure_file") or "") or "none (isotropic tensor only)")]),
        dict(title="Relaxation rates [1]", lines=[
            "EQ R1 = d2/4 [J(wH-wN) + 3J(wN) + 6J(wH+wN)] + c2 J(wN)",
            "EQ R2 = d2/8 [4J(0) + J(wH-wN) + 3J(wN) + 6J(wH) + 6J(wH+wN)] + c2/6 [4J(0) + 3J(wN)] + Rex   Rex scales with B0^2, given at the lowest field (%.1f MHz)" % (r.get("rex_ref_field_mhz") or 0),
            "EQ NOE = 1 + d2/(4 R1) (gH/gN) [6J(wH+wN) - J(wH-wN)]",
            "EQ d = (mu0/4pi) hbar gH gN / rNH^3,  c2 = (wN CSA)^2 / 3   rNH %.2f A, CSA %.0f ppm" % (c.get("r_nh_A", 1.02), c.get("csa_ppm", -172)),
            "Larmor frequencies with their signs (w = -g B0; gN < 0): J(wH-wN) is at |wH|+|wN| (zero quantum), J(wH+wN) at |wH|-|wN| (double quantum)."]),
        dict(title="Spectral density and diffusion tensor [2-6]", lines=[
            "EQ J(w) = 2/5 sum_k A_k [S2 t_k/(1+w^2 t_k^2) + (1-S2) t'_k/(1+w^2 t'_k^2)],  t'_k = t_k te/(t_k+te)   Lipari-Szabo [2]; A_k, t_k from the tensor and the NH direction [4]",
            "EQ J(w) = 2/5 sum_k A_k [S2 t_k/(1+w^2 t_k^2) + (S2f-S2) t'_k/(1+w^2 t'_k^2)],  t'_k = t_k ts/(t_k+ts),  S2 = S2f S2s   extended model [3]; ts < tm",
            "EQ tm = 1 / (6 Diso)   overall correlation time",
            "The tensor is fitted to R2/R1 of rigid residues (NOE > 0.65 at every field; residues with exchange or fast motion left out by the T1/T2 criterion "
            "of [5], 1.5 SD), with S2 = 1 and te = 0; isotropic, axial and anisotropic are compared by F-tests (p < 0.05) [6]. Chosen here: %s, tm %.2f ns." % (
                T.get("chosen", "?"), (T.get("summary") or {}).get("tm_ns") or 0)]),
        dict(title="Residue models [2, 3, 7]", lines=[
            "Model 1: S2; 2: S2, te; 3: S2, Rex; 4: S2, te, Rex; 5: S2f, S2s, ts (te of the fast motion -> 0). Each fitted by weighted least squares with the "
            "tensor fixed; the model with the lowest AIC = chi2 + 2k is taken [7] (k parameters, k <= number of data; k = n is an exact fit and is flagged).",
            "Model 5 keeps ts below tm (internal motion faster than the overall tumbling) and is rejected when ts reaches 0.99 tm: the residue takes the best "
            "other model and a note.",
            "Errors: Monte Carlo, %d data sets drawn around the back-calculated values with each value's own error, fitted again; sd = half the 16-84 %% range." % (r.get("mc") or 0)]),
        dict(title="References", lines=list(REFS)),
    ]


def report_text(r: dict) -> str:
    s, T, i = r.get("summary") or summary(r), r.get("tensor") or {}, r.get("inputs") or {}
    ts = T.get("summary") or {}
    L = ["Pheasant NMR model-free analysis: %s" % r.get("run", ""), "",
         "Fields: %s MHz" % " + ".join("%.1f" % f for f in r.get("fields_mhz") or []),
         "Data: " + "; ".join(i.get("data") or i.get("runs") or []),
         "Numbering: %s" % ((r.get("numbering") or {}).get("note") or "no structure"),
         "Structure: %s" % (i.get("structure_file") or "none (isotropic tensor only)"),
         "Tensor: %s, tm %.3f ns%s" % (T.get("chosen"), ts.get("tm_ns") or 0, (", anisotropy %.3f" % ts["anisotropy"]) if ts.get("anisotropy") else (", Dpar/Dper %.3f" % ts["Dratio"]) if ts.get("Dratio") else ""),
         "Rigid residues for the tensor: %d; left out: %d" % (len(T.get("rigid") or []), len(T.get("excluded") or [])),
         "Residues fitted: %d of %d; models %s; exact fits %d; model 5 rejected (ts at tm) %d" % (
             s["fitted"], s["n"], ", ".join("%s: %d" % (k, v) for k, v in sorted(s["models"].items())), s["exact"], s["m5_rejected"]), "",
         "%-8s %-5s %-12s %-12s %-12s %-8s %s" % ("residue", "model", "S2", "te (ps)", "Rex (s-1)", "chi2", "note")]
    f = lambda v, e: "" if v is None else ("%.3f" % v if e is None else "%.3f+-%.3f" % (v, e))
    for x in r.get("residues") or []:
        if not x.get("model"):
            L.append("%-8s %-5s %s" % (x["residue"], "-", x.get("note", "")))
            continue
        L.append("%-8s %-5s %-12s %-12s %-12s %-8.2f %s" % (x["residue"], x["model"], f(x.get("S2"), x.get("dS2")), f(x.get("te_ps"), x.get("dte_ps")),
                                                          f(x.get("Rex"), x.get("dRex")), x.get("chi2") or 0, x.get("note", "")))
    L += ["", "EQUATIONS AND REFERENCES"]
    for sec in methods(r):
        L.append("  " + sec["title"])
        L += ["    " + (x[3:] if x.startswith("EQ ") else x) for x in sec["lines"]]
    return "\n".join(L) + "\n"
