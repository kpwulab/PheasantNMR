"""autoRelax (named auto-R1-R2-hetNOE until author; "for this job, the
function and equation should be same as separate analysis/tab").

The server part (this module) does what the Relaxation and Peak ratios analyses need before they can run, for the R1 (T1), R2 (T2) and hetNOE jobs:

* processing: autoProcess phases (twod.auto2d) of the strongest plane of a T1 / T2 stack (the shortest delay) or of the reference FIDs of an interleaved hetNOE,
  then the job is processed and written by batch.process_experiment, exactly as Batch processing writes it (planes p01 ... with their delays; NOE / REF);
* peaks: the peak table (peaks.json) of every job, from the assigned 2D 15N HSQC (one common offset onto the reference plane, each entry to its own maximum,
  as hdx.list_peaks does for an HSQC list), the assignments copied;

The analysis itself (following the peaks through the planes, the fits, the ratios) runs on the page with the code of the Relaxation / Peak ratios analyses, and
is saved as each job's own analysis.json (the file those analyses read). The page then sends the collected numbers here (save_run): the run, report.txt, CSV.
"""
from __future__ import annotations

import csv
import datetime
import io
import json
import math
import os
import re
import shutil
import threading
import time
import uuid
from typing import Callable, Optional

import numpy as np

from . import hdx as HX

from .analysis import MC_TRIALS as MC_N, MC_FLAG, MC_FRAC, mc_suggestion   # Monte Carlo errors on request (analysis.fit_relax)
NOE_LOW = 0.65                 # hetNOE below this: flexible on the ps-ns time scale (a common reading of the backbone 1H-15N NOE; shown, not used in fits)


# ---------------------------------------------------------------- jobs
def _acq(d: str) -> dict:
    from .bruker import read_jcamp
    try:
        return read_jcamp(os.path.join(d, "acqus"))
    except Exception:
        return {}


def kind_of(expdir: str) -> Optional[str]:
    """r1 / r2 / noe (interleaved hetNOE) / noe_split (one half written by TopSpin's split) / r1rho / None, from the pulse program and the data.
    r1rho (a spin lock: Bruker hsqctretf3gpsitc3d.3, trtretf3gpsitc3d.3, names with t1rho / r1rho) is never taken as R2 (author
    ; it needs its own analysis with the offset and the spin-lock field)"""
    from .bruker import is_hetnoe, series_layout
    pp = str(_acq(expdir).get("PULPROG") or "").strip("<> ").lower()
    if not os.path.isfile(os.path.join(expdir, "acqu2s")):
        return None
    if re.search(r"t1rho|r1rho|hsqctre|trtre", pp):
        return "r1rho"
    if "hsqcnoe" in pp:
        return "noe" if is_hetnoe(expdir) else "noe_split"
    try:
        n = series_layout(expdir)["nplanes"]
    except Exception:
        n = 1
    if n > 1 and ("t1" in pp or "r1" in pp):
        return "r1"
    if n > 1 and ("t2" in pp or "r2" in pp):
        return "r2"
    return None


def _n_assigned(d: str) -> tuple:
    from . import peaktable as PT
    try:
        t = PT.load(d)
    except Exception:
        return 0, 0
    if not t or not t.get("peaks") or PT.dim_index(t, "1H") is None or PT.dim_index(t, "15N") is None or len(t.get("dims") or []) != 2:      # a 1H / 15N table only
        return 0, 0
    return len(t["peaks"]), sum(1 for p in t["peaks"] if PT.is_assigned(p.get("assignment") or {}) and is_backbone_amide(p.get("assignment")))      # assigned backbone amides


def jobs(project: str) -> dict:
    """the relaxation jobs of the project (pulse program, delays, processed or not) and the 2D jobs whose peak table can give the peaks and labels"""
    from .bruker import series_layout, series_delay_note
    from .paths import find_ipap
    out, refs = [], []
    for n in HX.project_jobs(project):
        d = os.path.join(project, n)
        a = _acq(d)
        k = kind_of(d)
        pp = str(a.get("PULPROG") or "").strip("<> ")
        if k:
            o = dict(name=n, kind=k, pulprog=pp, temp_K=float(a["TE"]) if a.get("TE") else None, sfo1=float(a["SFO1"]) if a.get("SFO1") else None)
            if k in ("r1", "r2"):
                sl = series_layout(d)
                o.update(nplanes=sl["nplanes"], delays=sl.get("values"), unit=sl.get("unit"), source=sl.get("source"), processed=bool(find_ipap(d, "p01")),
                         note=(series_delay_note(d, sl["nplanes"]) or {}).get("text"))
            elif k == "noe":
                o.update(processed=bool(find_ipap(d, "NOE") and find_ipap(d, "REF")))
            out.append(o)
            continue
        if os.path.isfile(os.path.join(d, "acqu2s")) and not os.path.isfile(os.path.join(d, "acqu3s")):
            np_, na = _n_assigned(d)
            if na:                                                    # only an assigned table can be used (user)
                refs.append(dict(name=n, pulprog=pp, peaks=np_, assigned=na))
    pick = lambda kind: next((o["name"] for o in reversed(out) if o["kind"] == kind), None)
    best = max(refs, key=lambda r: (r["assigned"], r["peaks"]), default=None)
    return dict(jobs=out, refs=refs, default=dict(r1=pick("r1"), r2=pick("r2"), noe=pick("noe"), ref=best["name"] if best else None))


# the page name: autoRelax (; was auto-R1-R2-hetNOE, still recognised in files written before)
PAGE = "autoRelax"
PAGE_NAMES = (PAGE, "auto-R1-R2-hetNOE")

# ---------------------------------------------------------------- processing and peaks of one job
def _made_here(f: str) -> bool:
    """an analysis.json / peaks.json written by this page (a later run replaces it without a copy); anything else a person may have made is kept"""
    try:
        d = json.load(open(f))
    except Exception:
        return False
    if (d.get("made_by") or {}).get("page") in PAGE_NAMES:
        return True
    P = d.get("peaks") if isinstance(d.get("peaks"), list) else None
    return bool(P) and "format" in d and all((p.get("origin") or {}).get("kind") in PAGE_NAMES for p in P)


def _backup(f: str, stamp: str) -> Optional[str]:
    if os.path.isfile(f) and not _made_here(f):
        b = f[:-5] + ".before-auto-" + stamp + ".json"
        shutil.copyfile(f, b)
        return b
    return None


def _ref_plane(expdir: str, kind: str) -> tuple:
    """(path, name) of the spectrum the peaks are put on: the plane of the shortest delay of a stack (the strongest), the reference of a hetNOE"""
    from .bruker import series_layout
    from .paths import find_ipap
    if kind == "noe":
        return find_ipap(expdir, "REF"), "REF"
    vals = series_layout(expdir).get("values") or []
    k = int(np.argmin(vals)) if vals else 0
    name = "p%02d" % (k + 1)
    return find_ipap(expdir, name), name


def process_job(expdir: str, kind: str, ref_dir: Optional[str], log: Callable) -> dict:
    """autoProcess phases, then batch.process_experiment (overwrite). Returns dict(phases, note, files, auto)"""
    from .autoprocess import twod as A2
    from .autoprocess import records as AR
    from .autoprocess.headless import _saved_2d
    from .batch import process_experiment
    from .bruker import read_bruker, series_layout, guess_plane_layout
    from .pipeline import merged, guess_sat_class
    name = os.path.basename(expdir.rstrip("/"))
    base = merged(_saved_2d(expdir) or (_saved_2d(ref_dir) if ref_dir else {}))
    if kind == "noe":
        g = guess_sat_class(expdir, base)
        part = "ref" if g["sat"] == "even" else "noe"                     # the reference FIDs: the class that is not saturated
        raw = read_bruker(expdir, part=part)
        what = "the reference FIDs (%s; saturated = %s FIDs, %s)" % ("recorded-odd" if part == "ref" else "recorded-even", g["sat"], g["basis"])
    else:
        sl = series_layout(expdir)
        n = sl["nplanes"]
        lay = guess_plane_layout(expdir, n)["layout"]
        vals = sl.get("values") or []
        k = int(np.argmin(vals)) if vals else 0
        raw = read_bruker(expdir, plane=k, nplanes=n, layout=lay)
        what = "plane %d (delay %s ms, the shortest)" % (k + 1, ("%g" % vals[k]) if vals else "?")
    r = A2.auto2d(expdir, base, spec=raw)
    if r["ok"] and r.get("phases"):
        ph, ext = r["phases"], r["ext"]
        how = "autoProcess of %s" % what
    else:
        ph = dict(p0=base["p0"], p1=base["p1"], p0_2=base["p0_2"], p1_2=base["p1_2"])
        ext = base.get("ext")
        how = "autoProcess of %s did not converge (%s): the saved phases" % (what, r.get("reason") or "; ".join(r.get("warnings") or []))
    P = HX._final_params(base, ph, ext)
    out = process_experiment(expdir, P, overwrite=True)
    if not out.get("ok"):
        raise RuntimeError("%s: processing failed (%s)" % (name, out.get("error") or out.get("note")))
    try:
        AR.save(expdir, False, r, P, output=out["files"][0] if out.get("files") else None)
    except Exception:
        pass
    log("%s: %s, p0 %.1f p1 %.1f / p0 %.1f p1 %.1f; %s" % (name, how, P["p0"], P["p1"], P["p0_2"], P["p1_2"], out.get("note", "")))
    return dict(phases=dict(p0=P["p0"], p1=P["p1"], p0_2=P["p0_2"], p1_2=P["p1_2"]), how=how, note=out.get("note", ""), files=out.get("files", []))


def is_backbone_amide(a) -> bool:
    """an assignment to a backbone amide (atoms N / H): autoRelax reports only these (user unassigned peaks, side-chain NH2 and other
    side-chain NH are left out of the results; they stay in the peak tables as neighbours, so that the line shape fit separates them)"""
    if not a:
        return False
    at = a.get("atoms") or {}
    n, h = str(at.get("15N") or "").upper(), str(at.get("1H") or "").upper()
    if n or h:
        return n == "N" and h in ("H", "HN")
    return bool(BACKBONE.match(str(a.get("label") or "")))


def ref_entries(ref_dir: str) -> dict:
    """the peaks of the assigned HSQC (its peak table) as list entries: w1 = 15N, w2 = 1H, the assignment kept; all of them (the neighbours of the fit), with the counts"""
    from . import peaktable as PT
    t = PT.load(ref_dir)
    if not t or not t.get("peaks"):
        raise ValueError("job %s has no peak table" % os.path.basename(ref_dir))
    ih, ix = PT.dim_index(t, "1H"), PT.het_index(t)
    if ih is None or ix is None:
        raise ValueError("the peak table of job %s is not 1H / 15N" % os.path.basename(ref_dir))
    E, nbb, nsc, nun = [], 0, 0, 0
    for p in t["peaks"]:
        h, x = PT.ppm_of(p, ih), PT.ppm_of(p, ix)
        if h is None or x is None:
            continue
        a = p.get("assignment") or {}
        if not PT.is_assigned(a):
            nun += 1
        elif is_backbone_amide(a):
            nbb += 1
        else:
            nsc += 1
        E.append(dict(w1=float(x), w2=float(h), assign=PT.label_of(a) if PT.is_assigned(a) else "", assignment=a if PT.is_assigned(a) else None, ref_id=p["id"]))
    return dict(name="peak table of job %s" % os.path.basename(ref_dir), entries=E, backbone=nbb, sidechain=nsc, unassigned=nun)


def write_peaks(expdir: str, kind: str, src: dict, stamp: str, log: Callable) -> dict:
    """the peak table of the job: the entries of ``src`` moved onto its reference plane (hdx.list_peaks: one common offset, each to its own maximum)"""
    from . import peaktable as PT
    from .exptype import classify
    from .ucsf import read_ucsf
    name = os.path.basename(expdir.rstrip("/"))
    f, plane = _ref_plane(expdir, kind)
    if not f:
        raise ValueError("%s: no processed %s" % (name, plane))
    S = HX._hx(read_ucsf(f))
    peaks, info = HX.list_peaks(S, src)
    E = src["entries"]
    ax = S.axes
    t = PT.new_table(name, [dict(axis="1H", sf_mhz=round(float(ax[1].obs_mhz), 4)), dict(axis=ax[0].label, sf_mhz=round(float(ax[0].obs_mhz), 4))],
                     (classify(expdir) or {}).get("label", ""))
    for i, p in enumerate(peaks):
        e = E[i]
        v = HX._bilinear(S.data, HX._fpt(ax[0], p["x"]), HX._fpt(ax[1], p["h"]))
        q = PT.new_peak(i + 1, [p["h"], p["x"]], height=None if v is None else float(v))
        if e.get("assignment"):
            q["assignment"] = json.loads(json.dumps(e["assignment"]))
        q["origin"] = dict(kind=PAGE, ref=src["name"], ref_id=e.get("ref_id"), on=plane, snapped=bool(p.get("snapped")))
        q["pos_source"] = "picked" if p.get("snapped") else "imported"
        t["peaks"].append(q)
    pf = PT.peaks_path(expdir)
    bk = _backup(pf, stamp)
    PT.save(expdir, t)
    log("%s: %d peaks from the %s on %s (common offset 1H %+.3f, %s %+.2f ppm; %d of %d on a maximum)%s" % (
        name, len(peaks), src["name"], plane, info["dh"], ax[0].label, info["dx"], info["snapped"], info["entries"], ("; the old table kept as " + os.path.basename(bk)) if bk else ""))
    return dict(peaks=len(peaks), snapped=info["snapped"], dh=info["dh"], dx=info["dx"], on=plane, backup=bk)


def prepare(project: str, sel: dict, ref: Optional[str], reprocess: bool = False, progress: Optional[Callable] = None, cancel=None) -> dict:
    """process the chosen jobs (when they have no spectra yet, or ``reprocess``) and write their peak tables from the assigned HSQC ``ref``"""
    from . import paths
    say = progress or (lambda *a, **k: None)
    logs = []

    def log(s):
        logs.append(s)
        say(s)
    if not ref:
        raise ValueError("choose the assigned 2D HSQC whose peaks and labels are used")
    ref_dir = os.path.join(project, os.path.basename(ref))
    src = ref_entries(ref_dir)
    if not src.get("backbone"):
        raise ValueError("job %s has no assigned backbone amides: autoRelax needs an assigned HSQC" % os.path.basename(ref_dir))
    log("job %s: %d assigned backbone amides are reported; %d side-chain NH and %d unassigned peaks stay in the tables only as neighbours of the fit" % (
        os.path.basename(ref_dir), src["backbone"], src["sidechain"], src["unassigned"]))
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    J = jobs(project)
    known = {o["name"]: o for o in J["jobs"]}
    todo = [(k, str(sel[k])) for k in ("r1", "r2", "noe") if sel.get(k)]
    if not todo:
        raise ValueError("choose at least one of the R1, R2 and hetNOE jobs")
    out = dict(ref=os.path.basename(ref_dir), stamp=stamp, jobs={}, log=logs)
    for i, (k, n) in enumerate(todo):
        if cancel is not None and cancel.is_set():
            raise RuntimeError("stopped")
        o = known.get(n)
        if not o or o["kind"] != k:
            raise ValueError("job %s is not a%s %s experiment" % (n, "n" if k == "r1" else "", {"r1": "R1 (T1)", "r2": "R2 (T2)", "noe": "interleaved hetNOE"}[k]))
        d = os.path.join(project, n)
        say("%s (%s): %s" % (n, k, "processing" if (reprocess or not o.get("processed")) else "its processed spectra"), frac=0.05 + 0.9 * i / len(todo))
        rec = dict(job=n, kind=k, delays=o.get("delays"), unit=o.get("unit"), delay_note=o.get("note"), pulprog=o["pulprog"], temp_K=o.get("temp_K"), sfo1=o.get("sfo1"))      # sfo1: the 1H frequency (MHz), the field for model-free
        if reprocess or not o.get("processed"):
            rec["processing"] = process_job(d, k, ref_dir, log)
        else:
            rec["processing"] = dict(how="the processed spectra of the job (Reprocess to process them again)")
            log("%s: its processed spectra are used" % n)
        bk = _backup(paths.job_analysis_path(d), stamp)
        if bk:
            log("%s: the old analysis kept as %s" % (n, os.path.basename(bk)))
        rec["peaks"] = write_peaks(d, k, src, stamp, log)
        out["jobs"][k] = rec
    return out


# ---------------------------------------------------------------- background
_JOBS: dict = {}


def start(project: str, **kw) -> str:
    jid = uuid.uuid4().hex[:8]
    job = dict(id=jid, done=False, error=None, msg="starting", frac=0.0, started=time.time(), result=None)
    ev = threading.Event()
    job["_cancel"] = ev
    _JOBS[jid] = job

    def prog(msg, frac=None):
        job["msg"] = msg
        if frac is not None:
            job["frac"] = float(frac)

    def go():
        try:
            job["result"] = prepare(project, progress=prog, cancel=ev, **kw)
            job["msg"] = "spectra and peaks ready"
        except Exception as e:
            job["error"] = f"{type(e).__name__}: {e}"
        job["done"] = True

    threading.Thread(target=go, daemon=True).start()
    return jid


def status(jid: str) -> dict:
    j = _JOBS.get(jid)
    if not j:
        raise KeyError("unknown run")
    out = {k: v for k, v in j.items() if not k.startswith("_") and k != "error"} | dict(seconds=round(time.time() - j["started"], 1))
    out["failed"] = j.get("error")
    return out


def stop(jid: str) -> None:
    j = _JOBS.get(jid)
    if j:
        j["_cancel"].set()


# ---------------------------------------------------------------- runs: what the page collected from the analyses
def runs_dir(project: str) -> str:
    return os.path.join(project, "PheasantNMR", "relaxauto")


def _num(v):
    return None if v is None or not isinstance(v, (int, float)) or not math.isfinite(v) else float(v)


# ---------------------------------------------------------------- secondary structure for the stacked plot (asked on the page, never automatic)
def ss_sources(project: str) -> list:
    """[dict(id, label)]: the CNNShift prediction from the shifts, the DSSP of the structure CNNShift used, the structure calculations (model 1 of FINAL), PDB / mmCIF files of the project folder"""
    out = []
    P = os.path.join(project, "PheasantNMR")
    f = os.path.join(P, "structure", "cnnshift.json")
    if os.path.isfile(f):
        try:
            d = json.load(open(f))
            if (d.get("result") or {}).get("residues"):
                out.append(dict(id="cnnshift", label="CNNShift, predicted from the shifts (%s)" % (d.get("saved") or "")[:16].replace("T", " ")))
            st = d.get("structure_ss") or {}
            if st.get("ss3"):
                out.append(dict(id="cnnshift_structure", label="DSSP of %s (the structure of the CNNShift run)" % (((d.get("inputs") or {}).get("structure") or {}).get("name") or "its structure")))
        except Exception:
            pass
    d3 = os.path.join(P, "structure3d")
    if os.path.isdir(d3):
        for n in sorted(os.listdir(d3), reverse=True):
            fin = os.path.join(d3, n, "FINAL")
            if os.path.isdir(fin):
                for m in sorted(os.listdir(fin)):
                    if m.endswith(".pdb"):
                        out.append(dict(id="s3d:%s/%s" % (n, m), label="DSSP of structure calculation %s, %s (model 1)" % (n.replace("run-", ""), m)))
    for m in sorted(os.listdir(project)) if os.path.isdir(project) else []:
        if re.search(r"\.(pdb|cif|ent)(\.gz)?$", m, re.I) and os.path.isfile(os.path.join(project, m)):
            out.append(dict(id="file:" + m, label="DSSP of %s (project folder)" % m))
    return out


def ss_get(project: str, sid: str) -> dict:
    """dict(nums, ss3 ("H" / "E" / "L" per residue), conf (CNNShift only), label) of one source of ss_sources"""
    lab = next((o["label"] for o in ss_sources(project) if o["id"] == sid), None)
    if lab is None:
        raise ValueError("unknown secondary structure source")
    P = os.path.join(project, "PheasantNMR")
    if sid in ("cnnshift", "cnnshift_structure"):
        d = json.load(open(os.path.join(P, "structure", "cnnshift.json")))
        if sid == "cnnshift":
            R = d["result"]["residues"]
            return dict(nums=[r["resnum"] for r in R], ss3="".join(r.get("ss") or "L" for r in R), conf=[r.get("ss_conf") for r in R], label=lab)
        st = d["structure_ss"]
        return dict(nums=st["nums"], ss3=st["ss3"], conf=None, label=lab)
    from .structure import dssp
    if sid.startswith("s3d:"):
        run, m = sid[4:].split("/", 1)
        f = os.path.join(P, "structure3d", os.path.basename(run), "FINAL", os.path.basename(m))
    else:
        f = os.path.join(project, os.path.basename(sid[5:]))
    a = dssp.assign(_first_model(f))
    return dict(nums=a["nums"], ss3=a["ss3"], conf=None, label=lab)


def _first_model(f: str) -> str:
    """the text of model 1 of a PDB file (an ensemble: the lowest-energy model first); other files as they are"""
    import gzip
    with (gzip.open(f, "rt", errors="replace") if f.endswith(".gz") else open(f, errors="replace")) as fh:
        text = fh.read()
    if "_atom_site." in text or "ENDMDL" not in text:
        return text
    return text.split("ENDMDL", 1)[0] + "\nEND\n"


BACKBONE = re.compile(r"^\s*[A-Za-z]\s*-?\d+\s*N\s*-\s*[A-Za-z]?\s*-?\d*\s*H\s*$")      # a backbone amide label (A81N-A81H), as rxBackbone of the page


def derive(res: dict) -> dict:
    """R2/R1 with its error, the counts, mean and SD; nothing is fitted here (the fits are those of the Relaxation analysis). No medians """
    for r in res.get("rows", []):
        r1, r2, e1, e2 = _num(r.get("r1")), _num(r.get("r2")), _num(r.get("r1_err")), _num(r.get("r2_err"))
        if r1 and r2 and r1 > 0:
            q = r2 / r1
            r["r2r1"] = q
            r["r2r1_err"] = abs(q) * math.hypot((e1 or 0) / r1, (e2 or 0) / r2) if (e1 is not None or e2 is not None) else None
        else:
            r["r2r1"] = r["r2r1_err"] = None
        r["noe_low"] = bool(r.get("noe") is not None and r["noe"] < NOE_LOW)
    vals = lambda k: [r[k] for r in res["rows"] if _num(r.get(k)) is not None]
    mean = lambda k: float(np.mean(vals(k))) if vals(k) else None
    sd = lambda k: float(np.std(vals(k), ddof=1)) if len(vals(k)) > 1 else None
    cnt = lambda k: sum(1 for r in res["rows"] if _num(r.get(k)) is not None)
    res["summary"] = dict(n=len(res["rows"]), r1=cnt("r1"), r2=cnt("r2"), noe=cnt("noe"), r2r1=cnt("r2r1"), mean_r1=mean("r1"), sd_r1=sd("r1"), mean_r2=mean("r2"), sd_r2=sd("r2"),
                          mean_noe=mean("noe"), sd_noe=sd("noe"), mean_r2r1=mean("r2r1"), sd_r2r1=sd("r2r1"), noe_low=sum(1 for r in res["rows"] if r["noe_low"]))
    # errors are the covariance ones unless the user asked for Monte Carlo (mc_r1 / mc_r2: rates with Monte Carlo errors); sug_r1 / sug_r2: peaks
    # with sd >= 20 % of R and whether that is more than half of them (Monte Carlo suggested), each rate on its own
    mcn = lambda k: sum(1 for r in res["rows"] if ((r.get("fit") or {}).get(k) or {}).get("err_method") == "monte_carlo")
    res["summary"].update(mc_r1=mcn("r1"), mc_r2=mcn("r2"))
    for k in ("r1", "r2"):
        res["summary"]["sug_" + k] = mc_suggestion([_num(r.get(k)) for r in res["rows"]], [_num(r.get(k + "_err")) for r in res["rows"]])
    if any("overlap" in r for r in res["rows"]):                      # the overlap type (page): runs made before it have no such field
        ov = [r for r in res["rows"] if r.get("overlap")]
        res["summary"].update(overlap=len(ov), overlap_bb=sum(1 for r in ov if BACKBONE.match(r.get("label") or "")))
    return res


def save_run(project: str, res: dict) -> dict:
    from . import __version__
    name = "rx-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    d = os.path.join(runs_dir(project), name)
    os.makedirs(d, exist_ok=True)
    res = dict(res, pheasant=__version__, created=datetime.datetime.now().isoformat(timespec="seconds"), project=project)
    res.pop("methods", None)
    res.pop("run", None)
    derive(res)
    with open(os.path.join(d, "result.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    res["run"] = name
    with open(os.path.join(d, "report.txt"), "w") as fh:
        fh.write(report_text(res))
    with open(os.path.join(d, "residues.csv"), "w") as fh:
        fh.write(rows_csv(res))
    return load_run(project, name)


def list_runs(project: str) -> list:
    d = runs_dir(project)
    out = []
    if os.path.isdir(d):
        for n in sorted(os.listdir(d), reverse=True):
            f = os.path.join(d, n, "result.json")
            if os.path.isfile(f):
                try:
                    r = json.load(open(f))
                    out.append(dict(run=n, jobs={k: v.get("job") for k, v in (r.get("jobs") or {}).items()}, n=len(r.get("rows") or []), how=r.get("how", "")))
                except Exception:
                    pass
    return out


def load_run(project: str, run_name: str) -> dict:
    n = os.path.basename(run_name)
    with open(os.path.join(runs_dir(project), n, "result.json")) as fh:
        res = json.load(fh)
    res["run"] = n
    derive(res)                                                           # the summary again from the rows (runs saved before had medians)
    res["methods"] = methods(res)                                         # made on reading, never stored
    return res


# ---------------------------------------------------------------- reports
_f = HX._fmt


def res_name(label) -> str:
    """I36 for I36N-I36H: only backbone amides are reported, the residue is the name"""
    m = re.match(r"\s*([A-Za-z])\s*(-?\d+)", label or "")
    return (m.group(1).upper() + m.group(2)) if m else (label or "")


def rows_csv(res) -> str:
    b = io.StringIO()
    w = csv.writer(b)
    w.writerow(["residue", "peak", "1H", "15N", "R1 (s-1)", "R1 sd", "T1 (ms)", "R2 (s-1)", "R2 sd", "T2 (ms)", "hetNOE", "hetNOE sd", "R2/R1", "R2/R1 sd",
                "R1 job", "R2 job", "hetNOE job", "type", "note"])
    J = res.get("jobs") or {}
    for r in res["rows"]:
        w.writerow([res_name(r.get("label")) or "", r.get("pid", ""), _f(r.get("h"), 4), _f(r.get("x"), 3), _f(r.get("r1"), 4), _f(r.get("r1_err"), 2),
                    _f(r.get("t1"), 4), _f(r.get("r2"), 4), _f(r.get("r2_err"), 2), _f(r.get("t2"), 4), _f(r.get("noe"), 4), _f(r.get("noe_err"), 2), _f(r.get("r2r1"), 4),
                    _f(r.get("r2r1_err"), 2), (J.get("r1") or {}).get("job", ""), (J.get("r2") or {}).get("job", ""), (J.get("noe") or {}).get("job", ""),
                    "overlap" if r.get("overlap") else "", "; ".join(r.get("notes") or [])])
    return b.getvalue()


def report_text(res) -> str:
    sm = res.get("summary") or {}
    J = res.get("jobs") or {}
    L = ["Pheasant NMR %s - autoRelax (%s)" % (res.get("pheasant", ""), res.get("run", "")), "created %s" % res.get("created", ""), "",
         "JOBS", "  project            %s" % res.get("project", ""), "  peaks and labels   %s" % res.get("ref", "")]
    for k, nm in (("r1", "R1 (T1)"), ("r2", "R2 (T2)"), ("noe", "hetNOE")):
        j = J.get(k)
        if not j:
            L.append("  %-18s not used" % nm)
            continue
        L.append("  %-18s job %s, %s, %s K" % (nm, j.get("job"), j.get("pulprog", ""), _f(j.get("temp_K"), 5)))
        if k != "noe":
            L.append("  %-18s delays (ms) %s; model %s" % ("", ", ".join("%g" % v for v in j.get("delays") or []), j.get("model", "")))
            if j.get("delay_note"):
                L.append("  %-18s %s" % ("", j["delay_note"]))
        else:
            L.append("  %-18s reference %s, saturated %s (%s)" % ("", j.get("ref_file", ""), j.get("noe_file", ""), j.get("roles", "")))
        if (j.get("processing") or {}).get("how"):
            L.append("  %-18s %s" % ("", j["processing"]["how"]))
    lf = res.get("left") or {}
    L += ["", "SUMMARY",
          "  peaks              %d assigned backbone amides%s" % (sm.get("n", 0), ("; not reported: %d side-chain NH, %d unassigned (in the tables as neighbours of the fit)" % (
              lf.get("sidechain", 0), lf.get("unassigned", 0))) if lf else ""),
          "  R1                 %d fitted, mean %s, SD %s s-1" % (sm.get("r1", 0), _f(sm.get("mean_r1"), 4), _f(sm.get("sd_r1"), 3)),
          "  R2                 %d fitted, mean %s, SD %s s-1" % (sm.get("r2", 0), _f(sm.get("mean_r2"), 4), _f(sm.get("sd_r2"), 3)),
          "  hetNOE             %d, mean %s, SD %s; %d below %.2f" % (sm.get("noe", 0), _f(sm.get("mean_noe"), 3), _f(sm.get("sd_noe"), 3), sm.get("noe_low", 0), NOE_LOW),
          "  R2/R1              %d, mean %s, SD %s" % (sm.get("r2r1", 0), _f(sm.get("mean_r2r1"), 4), _f(sm.get("sd_r2r1"), 3)),
          ] + error_lines(sm)
    if sm.get("overlap") is not None:
        L += ["  overlap type       %d peaks. In the first plane of its series (R1 / R2: the first delay, hetNOE: the reference) a peak has no" % sm["overlap"],
              "                     maximum of its own (the closest is > ~0.02 ppm 1H or 0.2 ppm 15N from its table position: a shoulder of a",
              "                     neighbour), or it shares its closest maximum with another peak. Their heights depend on how the overlap is split:",
              "                     nothing is changed, check each of them in the spectra yourself."]
    L += ["",
          "%-8s %-6s %8s %8s %16s %16s %14s %14s %-7s  %s" % ("residue", "peak", "1H", "15N", "R1 (s-1)", "R2 (s-1)", "hetNOE", "R2/R1", "type", "note")]
    pm = lambda v, e, d: ("%s +- %s" % (_f(v, d), _f(e, 2))) if v is not None else ""
    for r in res["rows"]:
        L.append("%-8s %-6s %8s %8s %16s %16s %14s %14s %-7s  %s" % (res_name(r.get("label")), r.get("pid", ""), _f(r.get("h"), 4),
                                                              _f(r.get("x"), 4), pm(r.get("r1"), r.get("r1_err"), 4), pm(r.get("r2"), r.get("r2_err"), 4),
                                                              pm(r.get("noe"), r.get("noe_err"), 3), pm(r.get("r2r1"), r.get("r2r1_err"), 4),
                                                              "overlap" if r.get("overlap") else "", "; ".join(r.get("notes") or [])))
    L += ["", "LOG"] + ["  " + s for s in res.get("log", [])]
    L += ["", methods_text(res)]
    return "\n".join(L) + "\n"


def error_lines(sm: dict) -> list:
    """the errors of R1 and R2 in the report: covariance or Monte Carlo, the peaks with sd >= 20 % of R, and the suggestion"""
    L = []
    for k, nm in (("r1", "R1"), ("r2", "R2")):
        g = sm.get("sug_" + k)
        if not sm.get(k) or not g:
            continue
        how = ("Monte Carlo (%d data sets per peak)" % MC_N) if sm.get("mc_" + k) else "covariance of the fit"
        t = "  %-18s %s; %d of %d peaks with sd >= %.0f %% of R" % (nm + " errors", how, g["flagged"], g["n"], 100 * MC_FLAG)
        if g["suggest"] and not sm.get("mc_" + k):
            t += " (more than half): consider Monte Carlo errors (button on the page)"
        L.append(t)
    return L


# ---------------------------------------------------------------- equations and references: the same text as the Relaxation and Peak ratios analyses
RX_REFS = [
    "[1] Kay LE, Torchia DA, Bax A (1989) Backbone dynamics of proteins as studied by 15N inverse detected heteronuclear NMR spectroscopy: application to "
    "staphylococcal nuclease. Biochemistry 28, 8972-8979.",
    "[2] Farrow NA, Muhandiram R, Singer AU, Pascal SM, Kay CM, Gish G, Shoelson SE, Pawson T, Forman-Kay JD, Kay LE (1994) Backbone dynamics of a free and a "
    "phosphopeptide-complexed Src homology 2 domain studied by 15N NMR relaxation. Biochemistry 33, 5984-6003.",
]


HEIGHTS_SFIT = ("Heights: the line shape fit of the series (Peak picking > series fit; peaks do not move): the strongest spectrum is fitted with Gaussian line "
                "shapes, every peak with its own widths and overlapping peaks together; every other spectrum gets only the heights at those positions and widths, "
                "each with its error (a signal that is gone comes out as about zero with its error, not as the noise).")
HEIGHTS_TRACK = ("Heights: the highest point near each peak, refined by a parabola through it and its two neighbours in each dimension; each peak on the nearest "
                 "maximum of the first spectrum (within 0.04 ppm 1H / 0.4 ppm 15N), then followed from spectrum to spectrum (within 0.05 / 0.5 ppm). In a crowded "
                 "spectrum a peak without its own maximum can be pulled to a neighbour: the notes say so.")


def methods_relax(model: str = "exp", heights: str = "sfit", auto: bool = False) -> list:
    """the Relaxation analysis (Data analysis > Relaxation): one section. ``auto``: the autoRelax page, which shows only the model it used"""
    from .analysis import RELAX_MODELS
    L = [HEIGHTS_SFIT if heights == "sfit" else HEIGHTS_TRACK,
         "The fit, by least squares over all delays (the delay 0 included), every point weighted by %s:" % (
             "its own error from the line shape fit" if heights == "sfit" else "the noise of its plane (median |intensity| / 0.6745)")]
    for k, v in RELAX_MODELS.items():
        if auto and k != model:
            continue
        L.append("EQ %s   model '%s'%s" % (re.split(r"\s{2,}", v)[0].strip(), k, "" if auto else " (used here)" if k == model else ""))
    if auto:
        L.append("autoRelax uses this model. For the other models (decay to an offset, saturation or inversion recovery) use Data analysis > Relaxation.")
    L += ["EQ R = -b%s, T = 1 / R   R in s-1 (delays in ms: R x 1000), sd of R from the covariance of the fit, multiplied by sqrt(chi2/dof) when chi2/dof > 1 (the points scatter more than their errors)" % ("" if auto and model == "exp" else " (model exp)"),
          "A peak whose sd of R is %.0f %% of R or more is flagged in its note (a large error; the covariance estimate can be less accurate there). When more than %.0f %% of "
          "the peaks of a rate (R1 or R2, each on its own) are flagged, Monte Carlo errors are suggested; they are computed only when asked for: %d data sets "
          "per peak = the fitted curve + Gaussian noise of each point's own sd (x the same sqrt(chi2/dof)), each fitted again (fixed random seed: the same "
          "data give the same errors); the sd of R = half the 16-84 %% range of the fitted values (1 sd for a normal distribution, not dominated by a few "
          "runaway fits of weak data)." % (100 * MC_FLAG, 100 * MC_FRAC, MC_N),
          "100 % of a peak: its height in the strongest plane (the delays are in any order). A fit whose rms deviation is above 10 % of that height is marked "
          "'poor fit'; a peak weaker than 4 x noise in a plane is 'weak or not found'."]
    return L


def methods_noe(heights: str = "sfit") -> list:
    """the Peak ratios analysis (Data analysis > Peak ratios): one section"""
    return [(HEIGHTS_SFIT if heights == "sfit" else HEIGHTS_TRACK) + " The same for the reference and the saturated spectrum.",
            "EQ hetNOE = I(saturated) / I(reference)",
            "EQ sd = |hetNOE| x sqrt( (noise_sat / I_sat)^2 + (noise_ref / I_ref)^2 )   noise = median |intensity| / 0.6745 of each spectrum (as Peak ratios computes it)",
            "Which spectrum is the reference: from the names (NOE / REF) of the two halves of the interleaved experiment, else from the heights. A median ratio "
            "above 1 is flagged: backbone amides have hetNOE < 1, so the two spectra are probably swapped.",
            "hetNOE below %.2f is marked (ps-ns flexibility, a common reading [1, 2]); not used in any fit." % NOE_LOW]


def methods_analysis(kind: str, model: str = "exp", heights: str = "track") -> list:
    """Data analysis > Relaxation / Peak ratios: their equations and references, the text autoRelax shows for them"""
    if kind == "noe":
        return [dict(title="hetNOE (Peak ratios)", lines=methods_noe(heights)), dict(title="References", lines=list(RX_REFS))]
    return [dict(title="Relaxation rate (Relaxation)", lines=methods_relax(model, heights)), dict(title="References", lines=list(RX_REFS))]


def methods(res) -> list:
    J = res.get("jobs") or {}
    out = []
    pr = [o for o in ((J.get("r1") or {}).get("processing"), (J.get("r2") or {}).get("processing"), (J.get("noe") or {}).get("processing")) if o]
    out.append(dict(title="Spectra and peaks", lines=[
        "Each job processed with the phases of autoProcess: the plane with the shortest delay of a T1 / T2 series, the reference FIDs of an interleaved hetNOE; "
        "all planes with the same parameters (Batch processing), temperature water referencing.",
        "Delays: vdlist (ms), or vclist loop counters x the length of one CPMG loop read from the pulse program (d31 for the Bruker hsqct2etf3gptcwg3d).",
        "Peaks and labels: the peak table of the assigned 2D HSQC (%s), moved onto the reference plane by one common offset, each peak to its own maximum." % res.get("ref", "?")]
        + (["This run: " + "; ".join("%s: %s" % (k, J[k]["processing"]["how"]) for k in ("r1", "r2", "noe") if J.get(k) and (J[k].get("processing") or {}).get("how"))] if pr else [])))
    if J.get("r1") or J.get("r2"):
        jr = J.get("r1") or J.get("r2") or {}
        out.append(dict(title="R1 and R2 (the Relaxation analysis)", lines=methods_relax(jr.get("model", "exp"), jr.get("heights", "track"), auto=True)))
    if J.get("noe"):
        out.append(dict(title="hetNOE (the Peak ratios analysis)", lines=methods_noe(J["noe"].get("heights", "track"))))
    out.append(dict(title="R2/R1", lines=[
        "EQ R2/R1,  sd = (R2/R1) x sqrt( (sd_R1 / R1)^2 + (sd_R2 / R2)^2 )   listed, not interpreted here"]))
    out.append(dict(title="References", lines=list(RX_REFS)))
    return out


def methods_text(res) -> str:
    L = ["EQUATIONS AND REFERENCES"]
    for s in methods(res):
        L.append("  " + s["title"])
        L += [("        " + x[3:]) if x.startswith("EQ ") else ("    " + x) for x in s["lines"]]
    return "\n".join(L)
