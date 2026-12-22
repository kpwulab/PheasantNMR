"""autoCSP-Kd: automatic chemical shift perturbation (CSP) and Kd from a 2D 1H-15N HSQC titration.

Input: HSQC jobs of one protein with rising ligand concentration (concentrations are read from the job titles, e.g. "80 uM ... titration 1:0.5", and can be corrected
on the page) and an assigned HSQC. Every job is processed with the same parameters, the peaks of the assigned HSQC are placed on the spectrum without ligand and
followed through the series in the order of ligand concentration: each spectrum is fitted starting at the positions of the previous one, a peak may move by at most
STEP_H / STEP_N ppm per step, and its widths stay those without ligand.

Output: for every assigned backbone amide the shift changes and CSP = sqrt(dH^2 + (alpha dN)^2) (alpha 0.14, Williamson 2013), classed as ``traced`` (found in every
spectrum, height at least LOST_FRAC of the height without ligand) or ``not traced`` (lost, weakened or at the step limit: slow or intermediate exchange, or overlap;
such peaks are not fitted and are left for manual tracing). Kd is fitted for every traced peak with a clear shift and one common Kd for the traced peaks whose
largest CSP is at least mean + 1 SD (signed 1H and 15N changes together; Hobbs, Drant & Williamson, J Biomol NMR 76, 153 (2022)). Fast exchange and 1:1 binding are
assumed, and the concentrations are the totals given in the titles.

Results go to <project>/PheasantNMR/autocsp/<run>/ (result.json, report.txt, residues.csv); the peak tables of the jobs receive the followed peaks.
"""
from __future__ import annotations

import csv
import datetime
import io
import json
import math
import os
import re
import threading
import time
import uuid
from typing import Callable, Optional

import numpy as np

from . import hdx as HX
from . import relaxauto as RXA

PAGE = "autoCSP-Kd"
ALPHA = 0.14            # 15N weight of the CSP (Williamson, Prog Nucl Magn Reson Spectrosc 73, 1 (2013))
STEP_H = 0.05           # ppm a peak may move from one spectrum to the next (1H)
STEP_N = 0.5            # ppm (15N)
LOST_FRAC = 0.3         # a peak whose height (relative to its height without ligand) falls below this fraction of the typical one of that spectrum is not traced
                        # (30 %, author relative to the typical peak because every peak weakens as the complex forms: XYZ + 8 Ub, 40 % on average)
SN_MIN = 3.0            # a fitted peak weaker than this S/N is not found
CSP_FIT_MIN = 0.02      # ppm: a peak whose largest CSP is smaller has no clear shift: no Kd of its own
MIN_GLOBAL = 3          # peaks needed for the global fit; fewer than this above mean + 1 SD: the MIN_GLOBAL + 2 largest traced shifts are used

RE_CONC = re.compile(r"(\d+(?:\.\d+)?)\s*(?:u|µ|μ)M\b", re.I)
RE_RATIO = re.compile(r"\b1\s*:\s*(\d+(?:\.\d+)?)\s*\(([^)]*)\)")


# ---------------------------------------------------------------- jobs and concentrations
def _title(expdir: str) -> str:
    for p in ("pdata/1/title",):
        f = os.path.join(expdir, p)
        if os.path.isfile(f):
            try:
                return " ".join(open(f, errors="replace").read().split())
            except OSError:
                pass
    return ""


def parse_title(text: str) -> dict:
    """protein concentration (uM), ratio protein : ligand and the ligand name from a title such as "15N-Y-XYZ at 288K, 80 uM titration 1:0.5 (15N-Y-XYZ:Ub)".
    A title with "1:0" or "only" in the brackets is the spectrum without ligand. Nothing found: None values."""
    out = dict(P=None, ratio=None, ligand=None)
    m = RE_CONC.search(text or "")
    if m:
        out["P"] = float(m.group(1))
    r = RE_RATIO.search(text or "")
    if r:
        out["ratio"] = float(r.group(1))
        inside = r.group(2)
        out["ligand"] = inside.split(":", 1)[1].strip() if ":" in inside else None
    return out


def _is_15n_hsqc(expdir: str) -> bool:
    from .exptype import classify
    if not os.path.isfile(os.path.join(expdir, "acqu2s")) or os.path.isfile(os.path.join(expdir, "acqu3s")):
        return False
    c = classify(expdir) or {}
    return c.get("nuclei") == ["1H", "15N"] and c.get("kind") == "full" and "noe" not in str(c.get("pulprog") or "").lower()


def jobs(project: str) -> dict:
    """the 2D 15N HSQC jobs of the project with what their titles say, the series by ligand (the jobs without ligand belong to every series), and the
    jobs whose peak table has assigned backbone amides (the source of the peaks and labels)"""
    from .paths import find_ucsf
    out, refs = [], []
    for n in HX.project_jobs(project):
        d = os.path.join(project, n)
        if not _is_15n_hsqc(d):
            continue
        t = _title(d)
        p = parse_title(t)
        a = RXA._acq(d)
        out.append(dict(name=n, title=t, P=p["P"], ratio=p["ratio"], ligand=p["ligand"], L=(p["ratio"] * p["P"]) if (p["ratio"] is not None and p["P"]) else None,
                        processed=bool(find_ucsf(d)), temp_K=float(a["TE"]) if a.get("TE") else None, sfo1=float(a["SFO1"]) if a.get("SFO1") else None,
                        td=[int(a.get("TD") or 0), int(HX._jc(d, "acqu2s").get("TD") or 0)]))
        np_, na = RXA._n_assigned(d)
        if na:
            refs.append(dict(name=n, peaks=np_, assigned=na))
    ligs = sorted({o["ligand"] for o in out if o["ligand"]})
    zero = [o["name"] for o in out if o["ratio"] == 0]
    series = {}
    for lg in ligs:
        mem = [o for o in out if o["ligand"] == lg and o["ratio"] is not None]
        if not mem:
            continue
        sig = {(o["td"][0], o["td"][1], round(o["sfo1"] or 0, 1)) for o in mem}
        z = [o["name"] for o in out if o["name"] in zero and (o["td"][0], o["td"][1], round(o["sfo1"] or 0, 1)) in sig]
        names = z[:1] + [o["name"] for o in sorted(mem, key=lambda o: o["ratio"])]
        series[lg] = names
    best = max(refs, key=lambda r: (r["assigned"], r["peaks"]), default=None)
    first = max(series.items(), key=lambda kv: len(kv[1]))[0] if series else None
    return dict(jobs=out, refs=refs, series=series, default=dict(ligand=first, ref=best["name"] if best else None,
                                                                    P=next((o["P"] for o in out if first and o["name"] in series[first] and o["P"]), None)))


# ---------------------------------------------------------------- processing
def _process(expdir: str, params: dict, log: Callable) -> None:
    from .batch import process_experiment
    out = process_experiment(expdir, params, overwrite=True)
    if not out.get("ok"):
        raise RuntimeError("%s: processing failed (%s)" % (os.path.basename(expdir), out.get("error") or out.get("note")))


def _params_of(first_dir: str, ref_dir: Optional[str], log: Callable) -> tuple:
    """autoProcess phases of the job without ligand; the saved parameters of that job (else of the reference) for the rest. Returns (params, how)"""
    from .autoprocess import twod as A2
    from .autoprocess.headless import _saved_2d
    from .bruker import read_bruker
    from .pipeline import merged
    base = merged(_saved_2d(first_dir) or (_saved_2d(ref_dir) if ref_dir else {}))
    r = A2.auto2d(first_dir, base, spec=read_bruker(first_dir))
    if r["ok"] and r.get("phases"):
        ph, ext, how = r["phases"], r["ext"], "autoProcess of job %s" % os.path.basename(first_dir)
    else:
        ph = dict(p0=base["p0"], p1=base["p1"], p0_2=base["p0_2"], p1_2=base["p1_2"])
        ext, how = base.get("ext"), "autoProcess of job %s did not converge (%s): the saved phases" % (os.path.basename(first_dir), r.get("reason") or "; ".join(r.get("warnings") or []))
    P = HX._final_params(base, ph, ext)
    log("processing: %s, p0 %.1f p1 %.1f / p0 %.1f p1 %.1f, the same parameters for every job" % (how, P["p0"], P["p1"], P["p0_2"], P["p1_2"]))
    return P, how


# ---------------------------------------------------------------- following the peaks
def _spec(expdir: str):
    from .paths import find_ucsf
    from .ucsf import read_ucsf
    f = find_ucsf(expdir)
    if not f:
        raise ValueError("job %s has no processed spectrum" % os.path.basename(expdir))
    return HX._hx(read_ucsf(f))


def _pts(ax, ppm) -> float:
    return float(HX._fpt(ax, ppm))


def follow(specs: list, peaks: list, gains: list, log: Callable = lambda s: None, cancel=None) -> list:
    """``specs``: the spectra in the order of the ligand concentration (heteronucleus first, 1H last), ``peaks``: [dict(x, h)] on the first one (ppm).
    Returns one list per spectrum of dict(x, h, height, snr, ok, at_bound) per peak (the order of ``peaks``); heights divided by NS x RG relative to the first."""
    from . import fitting as F
    S0 = specs[0]
    ax0 = S0.axes
    pos0 = [(_pts(ax0[0], p["x"]), _pts(ax0[1], p["h"])) for p in peaks]
    r0 = F.fit(S0.data, pos0, noise=HX._noise(S0.data))
    out = []

    def conv(S, res, g):
        ax = S.axes
        row = []
        for q in res:
            if q is None or q.get("pos") is None:
                row.append(dict(ok=False))
                continue
            y, x = q["pos"]
            row.append(dict(x=float(HX._ppm(ax[0], y)), h=float(HX._ppm(ax[1], x)), height=None if q.get("height") is None else float(q["height"]) / g,
                            snr=q.get("snr") if q.get("snr") is not None else (q["height"] / q["height_err"] if q.get("height_err") else None),
                            ok=bool(q.get("ok", True)), at_bound=bool(q.get("at_bound")), widths=q.get("widths")))
        return row
    out.append(conv(S0, r0, 1.0))
    w_ppm = [None if q is None or not q.get("widths") else (q["widths"][0] * abs(ax0[0].dppm), q["widths"][1] * abs(ax0[1].dppm)) for q in r0]
    prev = out[0]
    for k in range(1, len(specs)):
        if cancel is not None and cancel.is_set():
            raise RuntimeError("stopped")
        S = specs[k]
        ax = S.axes
        start = [((_pts(ax[0], q["x"]), _pts(ax[1], q["h"])) if q.get("ok") and q.get("x") is not None else (_pts(ax[0], peaks[i]["x"]), _pts(ax[1], peaks[i]["h"])))
                 for i, q in enumerate(prev)]
        widths = [None if w is None else (w[0] / abs(ax[0].dppm), w[1] / abs(ax[1].dppm)) for w in w_ppm]
        sm = max(STEP_N / abs(ax[0].dppm), STEP_H / abs(ax[1].dppm))
        res = F.fit(S.data, start, noise=HX._noise(S.data), widths=widths, lw="fixed", shift_max=sm)
        row = conv(S, res, gains[k] / gains[0])
        out.append(row)
        prev = [q if q.get("ok") else p for q, p in zip(row, prev)]
    return out


def typical_ratio(track: list) -> list:
    """per spectrum: the summed height / summed height without ligand of the peaks found in both with S/N >= 10 without ligand (every peak weakens as the
    complex forms; a ratio of sums, so a weak peak without ligand cannot dominate as it does in a mean of ratios: XYZ spectrum 4 gave 174 %)"""
    out = []
    for row in track:
        a = b = 0.0
        for q, q0 in zip(row, track[0]):
            if q.get("ok") and q0.get("ok") and q.get("height") is not None and q0.get("height") and (q0.get("snr") or 0) >= 10:
                a += abs(q["height"])
                b += abs(q0["height"])
        out.append(a / b if b > 0 else 1.0)
    return out


def classify(track: list, i: int, typ: Optional[list] = None) -> dict:
    """traced / broadened / not traced for peak ``i`` (``track`` from follow, ``typ`` from typical_ratio). ``broadened``: the peak is found in every spectrum with S/N >= SN_MIN and moves within the step limit, but its height falls
    below LOST_FRAC of the typical peak (intermediate exchange broadens the line while the position keeps moving). The path is real: it is reported with its CSP and its own Kd,
    flagged, and kept out of the global fit. Before, such a peak was cut off at the spectrum where it weakened, and the largest shift of XYZ (V21, 0.33 ppm) was reported as 0.02."""
    h0 = track[0][i].get("height")
    typ = typ or [1.0] * len(track)
    weak = None
    for k, row in enumerate(track):
        q = row[i]
        if not q.get("ok") or q.get("x") is None:
            return dict(cls="not traced", why="not found in spectrum %d" % (k + 1), at=k)
        if k and q.get("at_bound"):
            return dict(cls="not traced", why="moved farther than %.2f / %.1f ppm (1H / 15N) between spectra %d and %d" % (STEP_H, STEP_N, k, k + 1), at=k)
        if (q.get("snr") or 0) < SN_MIN:
            return dict(cls="not traced", why="S/N %.1f in spectrum %d" % (q.get("snr") or 0, k + 1), at=k)
        if weak is None and h0 and q.get("height") is not None and abs(q["height"] / h0) < LOST_FRAC * typ[k]:
            weak = "broadened: height %.0f %% of the height without ligand in spectrum %d, the typical peak %.0f %% (below %.0f %% of it); position followed (S/N >= %g)" % (
                100 * abs(q["height"] / h0), k + 1, 100 * typ[k], 100 * LOST_FRAC, SN_MIN)
    if weak:
        return dict(cls="broadened", why=weak, at=None)
    return dict(cls="traced", why="", at=None)


# ---------------------------------------------------------------- the run
def run(project: str, series: list, P_uM: float, ref: str, alpha: float = ALPHA, reprocess: bool = False, progress: Optional[Callable] = None, cancel=None) -> dict:
    """``series``: [dict(job, L)] (L: total ligand concentration, uM; one job without ligand, L = 0), ``P_uM``: total protein concentration, ``ref``: the job whose
    peak table gives the peaks and labels"""
    from . import analysis as AN
    from . import peaktable as PT
    from . import __version__
    from .paths import find_ucsf
    say = progress or (lambda *a, **k: None)
    logs = []

    def log(s):
        logs.append(s)
        say(s)
    S = sorted([dict(job=str(s["job"]), L=float(s["L"])) for s in series if s.get("job") is not None and s.get("L") is not None], key=lambda s: s["L"])
    if len(S) < 4:
        raise ValueError("a titration needs at least 4 spectra with a ligand concentration (%d given)" % len(S))
    if S[0]["L"] != 0:
        raise ValueError("the series needs the spectrum without ligand (L = 0)")
    if not P_uM or P_uM <= 0:
        raise ValueError("give the total protein concentration (uM)")
    if not ref:
        raise ValueError("choose the assigned HSQC whose peaks and labels are used")
    J = lambda n: os.path.join(project, n)
    ref_dir = J(os.path.basename(ref))
    src = RXA.ref_entries(ref_dir)
    if not src.get("backbone"):
        raise ValueError("job %s has no assigned backbone amides: autoCSP-Kd needs an assigned HSQC" % os.path.basename(ref_dir))
    log("job %s: %d assigned backbone amides are reported; %d side-chain NH and %d unassigned peaks are followed as neighbours only" % (
        os.path.basename(ref_dir), src["backbone"], src["sidechain"], src["unassigned"]))
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    todo = [s["job"] for s in S if reprocess or not find_ucsf(J(s["job"]))]
    proc = dict(how="the processed spectra of the jobs")
    if todo:
        params, how = _params_of(J(S[0]["job"]), ref_dir, log)
        proc = dict(how=how, p0=params["p0"], p1=params["p1"], p0_2=params["p0_2"], p1_2=params["p1_2"], jobs=todo)
        for i, n in enumerate(todo):
            if cancel is not None and cancel.is_set():
                raise RuntimeError("stopped")
            say("processing job %s (%d / %d)" % (n, i + 1, len(todo)), frac=0.05 + 0.5 * i / len(todo))
            _process(J(n), params, log)
    else:
        log("every job has a processed spectrum (reprocess to process them again)")
    specs = [_spec(J(s["job"])) for s in S]
    gains = [HX._gain(J(s["job"])) for s in S]
    say("peaks on job %s" % S[0]["job"], frac=0.6)
    pk0, info = HX.list_peaks(specs[0], src)
    log("%d peaks from the peak table of job %s on job %s (common offset 1H %+.3f, %s %+.2f ppm; %d of %d on a maximum)" % (
        len(pk0), os.path.basename(ref_dir), S[0]["job"], info["dh"], specs[0].axes[0].label, info["dx"], info["snapped"], info["entries"]))
    say("following the peaks through %d spectra" % len(S), frac=0.7)
    track = follow(specs, [dict(x=p["x"], h=p["h"]) for p in pk0], gains, log, cancel)
    E = src["entries"]
    L = [s["L"] for s in S]
    Pv = [float(P_uM)] * len(S)
    typ = typical_ratio(track)
    log("typical height relative to the spectrum without ligand: " + ", ".join("%.0f %%" % (100 * v) for v in typ))
    rows = []
    for i, e in enumerate(E):
        a = e.get("assignment")
        if not a or not RXA.is_backbone_amide(a):
            continue
        c = classify(track, i, typ)
        dh = [None if not row[i].get("ok") or row[i].get("x") is None else row[i]["h"] - track[0][i]["h"] for row in track]
        dn = [None if not row[i].get("ok") or row[i].get("x") is None else row[i]["x"] - track[0][i]["x"] for row in track]
        csp = [None if a_ is None or b_ is None else math.hypot(a_, alpha * b_) for a_, b_ in zip(dh, dn)]
        last = len(S) if c["cls"] in ("traced", "broadened") else c["at"]
        seen = [v for v in csp[:last] if v is not None]
        r = dict(label=e.get("assign") or "", resn=_resn(e.get("assign")), peak=i + 1, cls=c["cls"], why=c["why"], dh=dh, dn=dn, csp=csp,
                 height=[row[i].get("height") for row in track], snr=[row[i].get("snr") for row in track],
                 pos_h=[row[i].get("h") if row[i].get("ok") else None for row in track], pos_x=[row[i].get("x") if row[i].get("ok") else None for row in track],
                 csp_max=(max(seen) if seen else None), kd=None, kd_err=None, dmax=None, global_=False)
        if c["cls"] in ("traced", "broadened") and r["csp_max"] is not None and r["csp_max"] >= CSP_FIT_MIN:
            try:
                f = AN.fit_kd(Pv, L, csp)
                r.update(kd=f["kd"], kd_err=f["kd_err"], dmax=f["dmax"], rmse=f["rmse"])
            except Exception as ex:
                r["kd_note"] = str(ex)
        rows.append(r)
    traced = [r for r in rows if r["cls"] == "traced" and r["csp_max"] is not None]
    cm = np.array([r["csp_max"] for r in traced]) if traced else np.zeros(0)
    G = dict(kd=None)
    if len(traced) >= 2:
        thr = float(cm.mean() + cm.std(ddof=1)) if len(cm) > 1 else 0.0
        sel = [r for r in traced if r["csp_max"] >= thr]
        rule = "largest CSP at least the mean + 1 SD of the traced peaks (%.3f ppm)" % thr
        if len(sel) < MIN_GLOBAL:
            sel = sorted(traced, key=lambda r: -r["csp_max"])[:MIN_GLOBAL + 2]
            rule = "fewer than %d peaks above the mean + 1 SD (%.3f ppm): the %d largest shifts" % (MIN_GLOBAL, thr, len(sel))
        ser, w = [], []
        for r in sel:
            ser += [[np.nan if v is None else v for v in r["dh"]], [np.nan if v is None else v for v in r["dn"]]]
            w += [1.0, alpha]
        try:
            g = AN.fit_kd_shifts(Pv, L, ser, w)
            for k, r in enumerate(sel):
                r["global_"] = True
                r["dmax_h"], r["dmax_n"] = g["dmax"][2 * k], g["dmax"][2 * k + 1]
            own = [r["kd"] for r in sel if r.get("kd") is not None]
            norm = []                                                      # per concentration: mean and SD of change / fitted maximum over the series of the fit
            for k in range(len(L)):
                v = [d[k] / m for r in sel for d, m in ((r["dh"], r["dmax_h"]), (r["dn"], r["dmax_n"])) if d[k] is not None and m]
                norm.append(dict(L=L[k], mean=float(np.mean(v)) if v else None, sd=float(np.std(v, ddof=1)) if len(v) > 1 else None, n=len(v)))
            G = dict(kd=g["kd"], kd_err=g["kd_err"], rmse=g["rmse"], n_peaks=len(sel), n_points=g.get("n_points"), rule=rule, threshold=thr,
                     peaks=[r["label"] for r in sel], kd_peaks_mean=float(np.mean(own)) if own else None, kd_peaks_sd=float(np.std(own, ddof=1)) if len(own) > 1 else None,
                     normalized=norm)
            log("global fit: Kd %.3g +- %.2g uM from %d peaks (%s)" % (g["kd"], g["kd_err"] or float("nan"), len(sel), rule))
        except Exception as ex:
            G = dict(kd=None, note=str(ex), rule=rule)
            log("global fit failed: %s" % ex)
    lost = [r for r in rows if r["cls"] not in ("traced", "broadened")]
    broad = [r for r in rows if r["cls"] == "broadened"]
    if broad:
        log("%d amides are broadened (height below %.0f %% of the typical peak) but followed; they have a CSP and a Kd of their own and are not in the global fit: %s" % (len(broad), 100 * LOST_FRAC, ", ".join(r["label"].split("N-")[0] for r in broad)))
    if lost:
        log("%d of %d assigned amides are not traced (lost, weakened or moved too far): trace them by hand in Data analysis > Titration if needed" % (len(lost), len(rows)))
    _write_tables(project, S, track, pk0, E, stamp, log)
    res = dict(page=PAGE, pheasant=__version__, created=datetime.datetime.now().isoformat(timespec="seconds"), project=project, ref=os.path.basename(ref_dir),
               series=S, P=float(P_uM), alpha=float(alpha), processing=proc, offset=dict(dh=info["dh"], dx=info["dx"], snapped=info["snapped"], entries=info["entries"]),
               rows=rows, global_fit=G, typical_height=typ, rules=dict(step_h=STEP_H, step_n=STEP_N, lost_frac=LOST_FRAC, sn_min=SN_MIN, csp_fit_min=CSP_FIT_MIN, min_global=MIN_GLOBAL),
               counts=dict(assigned=len(rows), traced=len(traced), broadened=len(broad), not_traced=len(lost), fitted=sum(1 for r in rows if r.get("kd") is not None)), log=logs)
    return save_run(project, res)


def _resn(label) -> Optional[int]:
    m = re.match(r"\s*[A-Za-z]\s*(-?\d+)", str(label or ""))
    return int(m.group(1)) if m else None


def _write_tables(project, S, track, pk0, E, stamp, log):
    """the followed peaks into the peak table of every job (labels kept), so Data analysis > Titration shows them; an old table not written here is kept"""
    from . import peaktable as PT
    from .exptype import classify as xc
    for k, s in enumerate(S):
        d = os.path.join(project, s["job"])
        Sp = _spec(d)
        ax = Sp.axes
        t = PT.new_table(s["job"], [dict(axis="1H", sf_mhz=round(float(ax[1].obs_mhz), 4)), dict(axis=ax[0].label, sf_mhz=round(float(ax[0].obs_mhz), 4))],
                         (xc(d) or {}).get("label", ""))
        for i, q in enumerate(track[k]):
            if not q.get("ok") or q.get("x") is None:
                continue
            e = E[i]
            p = PT.new_peak(len(t["peaks"]) + 1, [q["h"], q["x"]], height=q.get("height"))
            if e.get("assignment"):
                p["assignment"] = json.loads(json.dumps(e["assignment"]))
            p["origin"] = dict(kind=PAGE, ref_id=e.get("ref_id"), step=k + 1)
            p["pos_source"] = "fitted"
            t["peaks"].append(p)
        bk = RXA._backup(PT.peaks_path(d), stamp)
        PT.save(d, t)
        if bk:
            log("job %s: the old peak table kept as %s" % (s["job"], os.path.basename(bk)))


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
            job["result"] = run(project, progress=prog, cancel=ev, **kw)
            job["msg"] = "done"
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


# ---------------------------------------------------------------- runs
def runs_dir(project: str) -> str:
    return os.path.join(project, "PheasantNMR", "autocsp")


def save_run(project: str, res: dict) -> dict:
    name = "csp-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    d = os.path.join(runs_dir(project), name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "result.json"), "w") as fh:
        json.dump(_clean(res), fh, indent=1)
    res = dict(res, run=name)
    with open(os.path.join(d, "report.txt"), "w") as fh:
        fh.write(report_text(res))
    with open(os.path.join(d, "residues.csv"), "w") as fh:
        fh.write(rows_csv(res))
    with open(os.path.join(d, "global.csv"), "w") as fh:
        fh.write(global_csv(res))
    return load_run(project, name)


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def list_runs(project: str) -> list:
    d = runs_dir(project)
    out = []
    if os.path.isdir(d):
        for n in sorted(os.listdir(d), reverse=True):
            f = os.path.join(d, n, "result.json")
            if os.path.isfile(f):
                try:
                    r = json.load(open(f))
                    g = r.get("global_fit") or {}
                    out.append(dict(run=n, jobs=[s["job"] for s in r.get("series") or []], kd=g.get("kd"), n=len(r.get("rows") or [])))
                except Exception:
                    pass
    return out


def strips(project: str, run_name: str, label: str, zoom: float = 1.0) -> dict:
    """the real peaks of one residue in every spectrum of a saved run, for the contour picture of the page.
    A window around the followed path (at least 1.2 ppm in 15N and 0.08 ppm in 1H; ``zoom`` widens it), cut from each processed spectrum and scaled to integers; the page draws the
    contours (the same marching squares as the other views) in the colour of the ligand concentration and the followed path on top. The lowest contour is a twelfth of the height of the
    peak without ligand, so a weak or broadened peak is not lost, and every spectrum of the residue uses the same levels."""
    from .paths import find_ucsf
    from .ucsf import read_ucsf
    R = load_run(project, run_name)
    r = next((x for x in R["rows"] if x["label"] == label), None)
    if r is None:
        raise ValueError("no residue %s in this run" % label)
    h0, x0 = r["pos_h"][0], r["pos_x"][0]
    if h0 is None or x0 is None:
        raise ValueError("%s has no position without ligand" % label)
    hs = [v for v in r["pos_h"] if v is not None]
    xs = [v for v in r["pos_x"] if v is not None]
    zoom = min(max(float(zoom), 1.0), 6.0)
    wh = max(0.08, (max(hs) - min(hs)) / 2 + 0.05) * zoom
    wx = max(1.2, (max(xs) - min(xs)) / 2 + 0.7) * zoom
    ch, cx = (max(hs) + min(hs)) / 2, (max(xs) + min(xs)) / 2
    h_start = next((v for v in (r.get("height") or []) if v), None) or R.get("typical_height") or 1.0
    unit = float(h_start) / 12.0 / 20.0                      # the data are sent in units of 1/20 of the lowest contour
    out = []
    for s_, hh, xx in zip(R["series"], r["pos_h"], r["pos_x"]):
        d = os.path.join(project, s_["job"])
        f = find_ucsf(d)
        if not f:
            out.append(dict(job=s_["job"], L=s_["L"], ok=False))
            continue
        sp = read_ucsf(f)
        axes = {a.label: i for i, a in enumerate(sp.axes)}
        ih = next(i for i, a in enumerate(sp.axes) if a.label == "1H")
        ix = 1 - ih
        a_h, a_x = sp.axes[ih], sp.axes[ix]
        data = np.asarray(sp.data)
        if ih == 0:
            data = data.T                                    # rows: the heteronucleus, columns: 1H
        r0, r1 = sorted((int(round((a_x.hi_ppm - (cx + wx)) / a_x.dppm)), int(round((a_x.hi_ppm - (cx - wx)) / a_x.dppm))))
        c0, c1 = sorted((int(round((a_h.hi_ppm - (ch + wh)) / a_h.dppm)), int(round((a_h.hi_ppm - (ch - wh)) / a_h.dppm))))
        r0, c0 = max(r0, 0), max(c0, 0)
        r1, c1 = min(r1, data.shape[0]), min(c1, data.shape[1])
        if r1 - r0 < 3 or c1 - c0 < 3:
            out.append(dict(job=s_["job"], L=s_["L"], ok=False))
            continue
        crop = np.rint(data[r0:r1, c0:c1] / unit).clip(-32000, 32000).astype(int)
        out.append(dict(job=s_["job"], L=s_["L"], ok=True, rows=int(r1 - r0), cols=int(c1 - c0), h_hi=float(a_h.hi_ppm - c0 * a_h.dppm), dh=float(a_h.dppm),
                        x_hi=float(a_x.hi_ppm - r0 * a_x.dppm), dx=float(a_x.dppm), data=crop.ravel().tolist(), h=hh, x=xx))
    return dict(label=label, cls=r.get("cls"), spectra=out, base=20.0, factor=1.5, levels=9, window=dict(h=[ch - wh, ch + wh], x=[cx - wx, cx + wx]))


def load_run(project: str, run_name: str) -> dict:
    n = os.path.basename(run_name)
    with open(os.path.join(runs_dir(project), n, "result.json")) as fh:
        res = json.load(fh)
    res["run"] = n
    res["methods"] = methods_items(res)
    res["references"] = REFERENCES
    return res


# ---------------------------------------------------------------- reports
def _f(v, nd=3):
    return "" if v is None else ("%.*f" % (nd, v))


def rows_csv(res) -> str:
    S = res["series"]
    b = io.StringIO()
    w = csv.writer(b)
    w.writerow(["residue", "label", "class", "why", "csp_max_ppm", "kd_uM", "kd_err_uM", "in_global_fit"] + ["csp_%g_uM" % s["L"] for s in S]
               + ["dH_%g_uM" % s["L"] for s in S] + ["dN_%g_uM" % s["L"] for s in S])
    for r in sorted(res["rows"], key=lambda r: (r.get("resn") is None, r.get("resn") or 0)):
        w.writerow([r.get("resn"), r["label"], r["cls"], r.get("why", ""), _f(r.get("csp_max"), 4), _f(r.get("kd"), 2), _f(r.get("kd_err"), 2), "yes" if r.get("global_") else ""]
                   + [_f(v, 4) for v in r["csp"]] + [_f(v, 4) for v in r["dh"]] + [_f(v, 3) for v in r["dn"]])
    return b.getvalue()


def report_text(res) -> str:
    S, G, C = res["series"], res.get("global_fit") or {}, res.get("counts") or {}
    L = ["Pheasant %s: titration (CSP and Kd), run %s" % (PAGE, res.get("run", "")),
         "project %s; peaks and labels from job %s; protein %g uM; alpha (15N) %g" % (res.get("project"), res.get("ref"), res["P"], res["alpha"]),
         "series: " + ", ".join("%s (%g uM)" % (s["job"], s["L"]) for s in S),
         "processing: %s" % (res.get("processing") or {}).get("how", ""),
         "", "assigned backbone amides %d: traced %d, not traced %d (to be traced by hand in Data analysis > Titration), own Kd fitted %d" % (
             C.get("assigned", 0), C.get("traced", 0), C.get("not_traced", 0), C.get("fitted", 0))]
    if G.get("kd") is not None:
        L.append("global Kd %.3g +- %.2g uM from %d peaks (%s): %s" % (G["kd"], G.get("kd_err") or float("nan"), G.get("n_peaks", 0), G.get("rule", ""), ", ".join(G.get("peaks") or [])))
        if G.get("kd_peaks_mean") is not None:
            L.append("the same peaks fitted one by one: Kd %.3g +- %.2g uM (mean +- SD of their own fits)" % (G["kd_peaks_mean"], G.get("kd_peaks_sd") or float("nan")))
    elif G.get("note"):
        L.append("global fit: %s" % G["note"])
    L += ["", "residue  class        CSPmax(ppm)  Kd(uM)        note"]
    for r in sorted(res["rows"], key=lambda r: (r.get("resn") is None, r.get("resn") or 0)):
        kd = "" if r.get("kd") is None else "%.3g +- %.2g" % (r["kd"], r.get("kd_err") or float("nan"))
        L.append("%-8s %-12s %-12s %-13s %s%s" % (r["label"], r["cls"], _f(r.get("csp_max"), 4), kd, r.get("why", ""), " [global fit]" if r.get("global_") else ""))
    L += ["", "log:"] + ["  " + s for s in res.get("log") or []]
    L += ["", "methods:"] + ["  " + s for s in methods(res)]
    return "\n".join(L) + "\n"


REFERENCES = [
    "Williamson MP. Using chemical shift perturbation to characterise ligand binding. Prog Nucl Magn Reson Spectrosc 73, 1-16 (2013).",
    "Hobbs B, Drant J, Williamson MP. J Biomol NMR 76, 153-163 (2022).",
]


def methods_items(res) -> list:
    """the equations and rules as (heading, text) pairs, readable on the page (Greek letters, superscripts); the references are listed apart (REFERENCES)"""
    a = res.get("alpha", ALPHA)
    R = res.get("rules") or {}
    return [
        ("Shift change", "Δδ = δ([L]) − δ([L] = 0), for ¹H and ¹⁵N of every assigned backbone amide."),
        ("CSP", "CSP = √[ Δδ(¹H)² + (α · Δδ(¹⁵N))² ],   α = %g  [1]" % a),
        ("Following the peaks", "The spectra are taken in order of ligand concentration. Each one is fitted (line shapes of all peaks and their neighbours together) "
         "starting at the positions of the one before; a peak may move at most %g ppm (¹H) / %g ppm (¹⁵N) per step; the widths stay those without ligand."
         % (R.get("step_h", STEP_H), R.get("step_n", STEP_N))),
        ("Broadened", "The peak is found in every spectrum (S/N at least %g, within the step limit) but its height, relative to its height without ligand, falls below %.0f %% of that of the "
         "typical peak of the spectrum: intermediate exchange broadens the line while the position keeps moving. Its CSP and its own Kd are reported, flagged; it is not "
         "used in the global fit." % (R.get("sn_min", SN_MIN), 100 * R.get("lost_frac", LOST_FRAC))),
        ("Not followed (no fit)", "Not found, S/N below %g, or at the step limit: the peak is lost (slow exchange, strong overlap or a very weak peak). Trace it by hand in "
         "Data analysis > Titration." % R.get("sn_min", SN_MIN)),
        ("Binding (1:1, fast exchange)", "Δδ = Δδmax · [PL] / [P],   [PL] = ( [P] + [L] + Kd − √( ([P] + [L] + Kd)² − 4[P][L] ) ) / 2,   "
         "[P], [L]: total concentrations."),
        ("Kd of one residue", "The equation above fitted to its CSP (CSP max ≥ %g ppm)." % R.get("csp_fit_min", CSP_FIT_MIN)),
        ("Global Kd", "The signed Δδ(¹H) and Δδ(¹⁵N) of the residues whose largest CSP is at least the mean + 1 SD of the followed residues, fitted together "
         "to one Kd with a Δδmax for each series; ¹⁵N weighted by α [2]. Every point has the same weight; the error of Kd is from the fit "
         "(Jacobian, scaled by the residual variance)."),
        ("Normalized changes", "Δδ / Δδmax with Δδmax the fitted maximum: the fraction of protein bound, which reaches 1 only at full binding (default). "
         "Dividing instead by Δδ at the highest concentration (0 to 1) is offered for display only; it makes an unsaturated titration look saturated. "
         "Mean ± SD over the series at each concentration; also the Kd of the same residues fitted one by one (mean ± SD)."),
    ]


def methods(res) -> list:
    """plain-text lines for the report: the items, then the references"""
    return ["%s: %s" % (h, t) for h, t in methods_items(res)] + ["References:"] + ["[%d] %s" % (i + 1, r) for i, r in enumerate(REFERENCES)]


def global_rows(res, norm: str = "fit") -> list:
    """the table of the global fit: one row per residue and nucleus, the change and the normalized change at every concentration; then mean and SD rows.
    ``norm`` 'fit' (by the fitted maximum) or 'obs' (by the change at the highest concentration, 0 to 1)"""
    S = res["series"]
    out = []
    cols = {k: [] for k in range(len(S))}
    for r in res["rows"]:
        if not r.get("global_"):
            continue
        for nuc, arr, dm in (("1H", r["dh"], r.get("dmax_h")), ("15N", r["dn"], r.get("dmax_n"))):
            last = next((v for v in reversed(arr) if v is not None), None)
            d = dm if norm == "fit" else last
            vals = [None if (v is None or not d) else v / d for v in arr]
            for k, v in enumerate(vals):
                if v is not None:
                    cols[k].append(v)
            out.append(dict(residue=r["label"].split("N-")[0], nucleus=nuc, dmax=dm, change=arr, normalized=vals))
    stats = [dict(mean=float(np.mean(cols[k])) if cols[k] else None, sd=float(np.std(cols[k], ddof=1)) if len(cols[k]) > 1 else None, n=len(cols[k])) for k in range(len(S))]
    return out, stats


def global_csv(res) -> str:
    S = res["series"]
    b = io.StringIO()
    w = csv.writer(b)
    for norm, title in (("fit", "normalized by the fitted maximum change"), ("obs", "normalized by the change at the highest concentration (0 to 1)")):
        rows, st = global_rows(res, norm)
        w.writerow(["# " + title])
        w.writerow(["residue", "nucleus", "fitted_max_change_ppm"] + ["%g_uM" % s["L"] for s in S])
        for r in rows:
            w.writerow([r["residue"], r["nucleus"], _f(r["dmax"], 4)] + [_f(v, 4) for v in r["normalized"]])
        w.writerow(["mean", "", ""] + [_f(x["mean"], 4) for x in st])
        w.writerow(["SD", "", ""] + [_f(x["sd"], 4) for x in st])
        w.writerow([])
    w.writerow(["# shift changes (ppm) of the residues of the global fit"])
    w.writerow(["residue", "nucleus"] + ["%g_uM" % s["L"] for s in S])
    for r in global_rows(res, "fit")[0]:
        w.writerow([r["residue"], r["nucleus"]] + [_f(v, 4) for v in r["change"]])
    return b.getvalue()
