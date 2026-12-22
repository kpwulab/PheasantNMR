"""Amide temperature coefficients from a series of 2D spectra at different temperatures.

* jobs: chosen by the user; the temperature of each from acqus TE (K).
* spectra: autoProcess of every job (referenced from the water at the temperature of that job: 7.83 - T/96.9 ppm), the job's own processed spectrum, or any .ucsf file of
  the project, as chosen per job.
* peaks: on the reference job, picked, from its peak table, or from a list file or the peak table of any 2D job of the project (one common offset, each entry moved to its
  own maximum; a list that does not line up stops the run).
* tracking: from the reference temperature outwards, step by step; the position expected from the trend so far, the nearest maximum of the next spectrum within a window that
  grows with the temperature step; one maximum per peak.
* coefficient: a parabola through all temperatures (Baxter & Williamson 1997); the coefficient is its slope at the middle of the range (the chord slope between the two ends);
  the two end points are offered as the other choice. Curvature c (ppb/K^2) is called significant (F test p < 0.01) only beyond the curvature common to all peaks, because
  without an internal reference at each temperature the curvature of the water referencing is in every peak.
* class: the 1H coefficient above / at or below -4.6 ppb/K (Cierpicki & Otlewski 2001; above it a hydrogen bond is suggested).
* checks: the referencing of every job; jobs at the same temperature measured at different times (reversibility).
Results in <project>/PheasantNMR/tempcoef/<run>/ (result.json, report.txt, peaks.csv, shifts.csv).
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
from typing import Callable, List, Optional

import numpy as np

from . import hdx as HX

HBOND_LIMIT = -4.6          # ppb/K: the limit of Cierpicki & Otlewski 2001, J Biomol NMR 21, 249-261 (a coefficient above it
                            # suggests a hydrogen bond); only the limit and the reference are reported, the interpretation is the user's
TRACK_SN = 5.0              # maxima above this x noise are candidates
WIN_H = (0.02, 0.012)       # ppm: 1H window = a + b x |dT| (K): -12 ppb/K is about the steepest amide
WIN_X = (0.15, 0.05)        # ppm: 15N window
MIN_POINTS = 4              # a fit needs this many temperatures
MIN_SPAN = 8.0              # ... over at least this many K
SAME_T = 0.6                # K: two jobs closer than this are the same temperature (a reversibility check)
CURVE_P = 0.01


def _acq(expdir: str) -> dict:
    from .bruker import read_jcamp
    try:
        return read_jcamp(os.path.join(expdir, "acqus"))
    except Exception:
        return {}


_TK = re.compile(r"(?<![\d.])(\d{3}(?:\.\d+)?)\s*K(?![a-z])", re.I)


def ucsf_files(project: str) -> list:
    """the .ucsf files of the project outside the jobs' own PheasantNMR folders (spectra processed elsewhere); the temperature from the name ('281K') if any"""
    out = []
    for root, dirs, files in os.walk(project):
        dirs[:] = [d for d in dirs if d not in ("PheasantNMR", "export") and not d.startswith(".")]
        if root.count(os.sep) - project.rstrip(os.sep).count(os.sep) > 2:
            dirs[:] = []
        for f in sorted(files):
            if f.lower().endswith(".ucsf"):
                m = _TK.search(f)
                out.append(dict(path=os.path.relpath(os.path.join(root, f), project), temp_K=float(m.group(1)) if m else None))
    return out


def jobs(project: str) -> dict:
    """the 2D jobs of the project with their temperature and experiment, and the .ucsf files found"""
    from .paths import find_ucsf
    out = []
    for n in HX.project_jobs(project):
        d = os.path.join(project, n)
        a = _acq(d)
        try:
            nd = 2 if os.path.isfile(os.path.join(d, "acqu2s")) and not os.path.isfile(os.path.join(d, "acqu3s")) else (3 if os.path.isfile(os.path.join(d, "acqu3s")) else 1)
        except Exception:
            nd = 0
        if nd != 2:
            continue
        f = find_ucsf(d)
        npk, nas = HX.peak_counts(d)                                      # its peak table can be the assignment list
        out.append(dict(name=n, pulprog=str(a.get("PULPROG") or "").strip("<> "), temp_K=float(a["TE"]) if a.get("TE") else None,
                        signature=list(map(str, HX.signature(d))), processed=bool(f and os.path.isfile(f)), peaks=npk, assigned=nas))
    return dict(jobs=out, files=ucsf_files(project))


# ---------------------------------------------------------------- spectra
def _shifted(sp, dx: float, dh: float):
    """the spectrum with its axes moved by dx (heteronucleus) / dh (1H) ppm"""
    from .core import Spectrum
    ax = [sp.axes[0].copy(hi_ppm=sp.axes[0].hi_ppm + dx, car_ppm=sp.axes[0].car_ppm + dx), sp.axes[1].copy(hi_ppm=sp.axes[1].hi_ppm + dh, car_ppm=sp.axes[1].car_ppm + dh)]
    return Spectrum(data=sp.data, axes=ax, meta=dict(sp.meta))


def _calibrate_to(sp, auto_sp) -> tuple:
    """the common offset (1H, het) that brings a spectrum processed elsewhere onto the temperature-referenced autoProcess of the same job"""
    from . import analysis as AN
    mx = sorted(_maxima_ppm(auto_sp, 10.0), key=lambda m: -m[3])[:150]
    sh = AN.estimate_list_shift(sp, [dict(w1=m[0], w2=m[1]) for m in mx])
    if sh.get("significant"):
        return -sh["dh"], -sh["dn"], sh
    return 0.0, 0.0, sh


def _spectrum(project: str, job: str, source: str, base: dict, log, water_mhz: Optional[float] = None, calibrate: bool = True) -> tuple:
    """(spectrum het x 1H, how, processing info) of one job. ``water_mhz``: the frequency of the water (MHz), held by the deuterium lock; None: at the
    carrier of the job. Spectra processed elsewhere are moved onto the temperature-referenced autoProcess of the same job (``calibrate``)"""
    from .autoprocess import twod as A2
    from .bruker import read_bruker
    from .pipeline import process_spec
    from .paths import find_ucsf, read_index
    from .ucsf import read_ucsf
    from .reference import water_ppm
    d = os.path.join(project, job)
    te = _acq(d).get("TE")
    te = float(te) if te else None
    if source == "pheasant":
        f = find_ucsf(d)
        if not f or not os.path.isfile(f):
            raise ValueError("job %s has no processed spectrum" % job)
        ent = (read_index(d) or {}).get(os.path.basename(f)) or {}
        ref = ((ent.get("params") or {}).get("ref") or {})
        sp = HX._hx(read_ucsf(f))
        how = "its processed spectrum (%s)" % os.path.basename(f)
        pi = dict(source="pheasant", file=f, referenced=bool(ref.get("on")), temp_K=te)
        if calibrate:
            a_sp, _, a_pi = _spectrum(project, job, "auto", base, log, water_mhz)
            dh, dx, sh = _calibrate_to(sp, a_sp)
            sp = _shifted(sp, dx, dh)
            pi.update(calib_dh=dh, calib_dx=dx, water_off_carrier=a_pi.get("water_off_carrier"))
            how += "; moved onto the temperature referencing by 1H %+.4f, %s %+.3f ppm" % (dh, sp.axes[0].label, dx) if sh.get("significant") else "; already on the temperature referencing"
        elif not ref.get("on"):
            how += "; NOT referenced by temperature when it was processed"
        return sp, how, pi
    if source and source not in ("auto", "pheasant"):
        f = os.path.join(project, source)
        if not os.path.isfile(f):
            raise ValueError("file %s not found" % source)
        sp = HX._hx(read_ucsf(f))
        how = "the file %s" % source
        pi = dict(source="file", file=source, referenced=None, temp_K=te)
        if calibrate:
            a_sp, _, a_pi = _spectrum(project, job, "auto", base, log, water_mhz)
            dh, dx, sh = _calibrate_to(sp, a_sp)
            sp = _shifted(sp, dx, dh)
            pi.update(calib_dh=dh, calib_dx=dx, referenced=True, water_off_carrier=a_pi.get("water_off_carrier"))
            how += ("; moved onto the temperature referencing by 1H %+.4f, %s %+.3f ppm" % (dh, sp.axes[0].label, dx)) if sh.get("significant") else "; already on the temperature referencing"
        else:
            how += " (referencing as in the file)"
        return sp, how, pi
    raw = read_bruker(d)
    r = A2.auto2d(d, base, spec=raw)
    if r["ok"] and r.get("phases"):
        ph, ext = r["phases"], r["ext"]
        note = "autoProcess p0 %.1f p1 %.1f / p0 %.1f p1 %.1f" % (ph["p0"], ph["p1"], ph["p0_2"], ph["p1_2"])
    else:
        ph = dict(p0=base["p0"], p1=base["p1"], p0_2=base["p0_2"], p1_2=base["p1_2"])
        ext = base.get("ext")
        note = "autoProcess did not converge (%s): the saved phases" % (r.get("reason") or "; ".join(r.get("warnings") or []))
    P = HX._final_params(base, ph, ext)
    a1 = raw.axes[-1]
    off = 0.0
    if water_mhz:                                                         # the water held at one frequency by the lock: where it sits on this job's nominal axis
        off = (water_mhz - a1.obs_mhz) / a1.obs_mhz * 1e6
        P["ref"] = dict(P["ref"], water_obs=a1.car_ppm + off)
    sp = HX._hx(process_spec(raw, P))
    return sp, note, dict(source="auto", phases=ph, ext=ext, params=P, referenced=True, temp_K=te, water_ppm=round(water_ppm(te or 298.0), 4),
                          sfo1=a1.obs_mhz, water_off_carrier=off)


def _maxima_ppm(spec, sn: float) -> list:
    D, ax = spec.data, spec.axes
    nz = HX._noise(D)
    out = []
    for sg in (1, -1):
        for a_, b_ in HX._local_max(D * sg, nz, sn):
            ga = a_ + HX._parab(D[a_ - 1, b_] * sg, D[a_, b_] * sg, D[a_ + 1, b_] * sg)
            gb = b_ + HX._parab(D[a_, b_ - 1] * sg, D[a_, b_] * sg, D[a_, b_ + 1] * sg)
            out.append((HX._ppm(ax[0], ga), HX._ppm(ax[1], gb), sg, float(D[a_, b_] * sg / nz)))
    return out


def _step(pred: list, mx: list, dT: float, signs: list) -> list:
    """one maximum per peak: nearest pairs first, inside the window for this temperature step; None where nothing is found"""
    wh, wx = WIN_H[0] + WIN_H[1] * abs(dT), WIN_X[0] + WIN_X[1] * abs(dT)
    pairs = []
    for k, pp in enumerate(pred):
        if pp is None:
            continue
        for m, (xx, hh, sg, sn) in enumerate(mx):
            if sg != signs[k]:
                continue
            a_, b_ = (hh - pp[1]) / wh, (xx - pp[0]) / wx
            if abs(a_) <= 1 and abs(b_) <= 1:
                pairs.append((math.hypot(a_, b_), k, m))
    pairs.sort()
    got, used = {}, set()
    for _, k, m in pairs:
        if k in got or m in used:
            continue
        got[k] = m
        used.add(m)
    return [(mx[got[k]][0], mx[got[k]][1], mx[got[k]][3]) if k in got else None for k in range(len(pred))]


def _quadfit(T, y, t_at: float) -> dict:
    """delta = a + b (T - Tm) + c (T - Tm)^2
    (Baxter & Williamson 1997); the coefficient is the slope at ``t_at`` (the middle of the temperature range: for a parabola this is the slope of the chord
    between the two ends, here from all points), with its SD from the covariance; c in ppm/K^2"""
    T, y = np.asarray(T, float), np.asarray(y, float)
    n, tm = len(T), float(np.mean(T))
    A = np.c_[np.ones(n), T - tm, (T - tm) ** 2]
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ c
    dof = n - 3
    s2 = float(r @ r) / dof if dof > 0 else float("nan")
    cov = s2 * np.linalg.inv(A.T @ A) if dof > 0 else np.full((3, 3), np.nan)
    d = t_at - tm
    slope = float(c[1] + 2 * c[2] * d)
    var = cov[1, 1] + 4 * d * d * cov[2, 2] + 4 * d * cov[1, 2]
    return dict(a=float(c[0]), b=float(c[1]), c=float(c[2]), c_sd=float(math.sqrt(cov[2, 2])) if dof > 0 else None, t_mean=tm, t_at=float(t_at),
                slope=slope, slope_sd=float(math.sqrt(var)) if dof > 0 and var >= 0 else None, rmsd=float(math.sqrt(float(r @ r) / n)), n=n)


def _linfit(T, y, common_quad: float = 0.0) -> dict:
    """straight line; the curvature tested after the curvature common to the series is taken out (``common_quad``, ppm/K^2)"""
    T, y = np.asarray(T, float), np.asarray(y, float)
    n = len(T)
    A = np.c_[T - T.mean(), np.ones(n)]
    c, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ c
    dof = n - 2
    s2 = float(r @ r) / dof if dof > 0 else float("nan")
    cov = s2 * np.linalg.inv(A.T @ A) if dof > 0 else np.full((2, 2), np.nan)
    out = dict(slope=float(c[0]), slope_sd=float(math.sqrt(cov[0, 0])) if dof > 0 else None, intercept_at_mean=float(c[1]), t_mean=float(T.mean()),
               rmsd=float(math.sqrt(float(r @ r) / n)), n=n)
    if n >= 5:
        from scipy.stats import f as fdist
        yc = y - common_quad * (T - T.mean()) ** 2
        cc, *_ = np.linalg.lstsq(A, yc, rcond=None)
        rc = yc - A @ cc
        A2 = np.c_[(T - T.mean()) ** 2, T - T.mean(), np.ones(n)]
        c2, *_ = np.linalg.lstsq(A2, y, rcond=None)
        r2 = y - A2 @ c2
        chi1, chi2 = float(rc @ rc), float(r2 @ r2)
        if chi2 > 0 and chi1 > chi2:
            F = (chi1 - chi2) / (chi2 / (n - 3))
            p = float(1.0 - fdist.cdf(F, 1, n - 3))
        else:
            p = 1.0
        out.update(quad=float(c2[0]), quad_own=float(c2[0]) - common_quad, curve_p=p, curved=bool(p < CURVE_P))
    return out


# ---------------------------------------------------------------- the run
def run(project: str, jobs_sel: List[str], ref_job: Optional[str] = None, sources: Optional[dict] = None, assign_list=None, list_mode: str = "peaks",
        sequence: Optional[str] = None, seq_first: int = 1, save_spectra: bool = False, progress: Optional[Callable] = None, cancel=None,
        out_dir: Optional[str] = None, calibrate: bool = True) -> dict:
    from .autoprocess.headless import _saved_2d
    from .pipeline import merged
    from . import __version__
    say = progress or (lambda *a, **k: None)
    logs = []

    def log(s):
        logs.append(s)
        say(s)

    sources = sources or {}
    J = lambda n: os.path.join(project, n)
    info = []
    for n in jobs_sel:
        te = _acq(J(n)).get("TE")
        if not te:
            raise ValueError("job %s has no temperature (TE) in acqus" % n)
        info.append(dict(job=n, temp_K=float(te), acq_start=HX.acq_times(J(n)).get("start")))
    if len(info) < MIN_POINTS:
        raise ValueError("at least %d jobs at different temperatures are needed" % MIN_POINTS)
    sig = {(HX.signature(J(x["job"]))[0],) + tuple(d[0] for d in HX.signature(J(x["job"]))[1:]) for x in info}
    sizes = {tuple(HX.signature(J(x["job"]))) for x in info}
    notes = []
    if len(sig) > 1:
        notes.append("the jobs are not all the same experiment (pulse program or nuclei differ): check that this is intended")
    elif len(sizes) > 1:
        notes.append("the jobs differ in size or spectral width (same pulse program): fine for the shifts, the resolution differs")
    info.sort(key=lambda x: (x["temp_K"], x["acq_start"] or 0))
    temps = [x["temp_K"] for x in info]
    names = [x["job"] for x in info]
    if (not ref_job or ref_job not in names) and isinstance(assign_list, dict) and assign_list.get("job") in names:
        ref_job = assign_list["job"]                                      # the list is the peak table of a job of the series: that job is the reference
        log("reference job %s (%.1f K): the job of the peak table chosen as the list" % (ref_job, temps[names.index(ref_job)]))
    if not ref_job or ref_job not in names:
        tgt = 298.0
        if assign_list:
            m = _TK.search(HX._list_name(assign_list))
            tgt = float(m.group(1)) if m else tgt
        ref_job = names[int(np.argmin([abs(t - tgt) for t in temps]))]
        log("reference job %s (%.1f K): the job nearest %.0f K%s" % (ref_job, temps[names.index(ref_job)], tgt, " (the temperature in the list name)" if assign_list else ""))
    ki = names.index(ref_job)
    log("%d jobs, %.1f - %.1f K, reference %s at %.1f K" % (len(names), temps[0], temps[-1], ref_job, temps[ki]))
    base = merged(_saved_2d(J(ref_job)) or {})
    sf_ref = _acq(J(ref_job)).get("SFO1")
    water_mhz = float(sf_ref) if sf_ref else None                          # the water at the carrier of the reference job, held there by the lock
    sfo = {n: float(_acq(J(n)).get("SFO1") or 0) for n in names}
    if water_mhz and max(abs(v - water_mhz) for v in sfo.values()) > 1e-6:
        notes.append("the 1H carrier differs between the jobs (up to %.1f Hz): the water is taken at one frequency (held by the lock), checked below" % (
            max(abs(v - water_mhz) for v in sfo.values()) * 1e6))
    specs, proc = [], []
    for k, n in enumerate(names):
        if cancel is not None and cancel.is_set():
            raise RuntimeError("stopped")
        say("spectrum %d / %d (job %s, %.1f K)" % (k + 1, len(names), n, temps[k]), frac=0.05 + 0.6 * k / len(names))
        sp, how, pi = _spectrum(project, n, sources.get(n, "auto"), base, log, water_mhz, calibrate)
        specs.append(sp)
        pi["how"] = how
        pi["job"] = n
        if save_spectra and pi["source"] == "auto":
            pi["written"] = _write(J(n), sp, pi["params"], __version__)
        pi.pop("params", None)
        proc.append(pi)
        log("job %s (%.1f K): %s" % (n, temps[k], how))
    srcs = {p["source"] for p in proc}
    if len(srcs) > 1:
        notes.append("the spectra come from different sources (%s): their referencing may differ" % ", ".join(sorted(srcs)))
    if any(p["source"] == "pheasant" and not p.get("referenced") for p in proc):
        notes.append("some processed spectra were not referenced by temperature: their shifts carry the drift of the water reference")
    # peaks on the reference
    spec_ref = specs[ki]
    lab_info = None
    if assign_list and list_mode == "peaks":
        peaks, lab_info = HX.list_peaks(spec_ref, assign_list)
        log("peaks from the list %s: %d entries, %d on a maximum of the reference (list offset 1H %+.3f, 15N %+.2f ppm)" % (
            os.path.basename(lab_info["file"]), lab_info["entries"], lab_info["snapped"], lab_info["dh"], lab_info["dx"]))
    else:
        peaks = HX._ref_peaks(J(ref_job), spec_ref, log)
        if assign_list:
            lab_info = HX.transfer_labels(peaks, spec_ref, assign_list)
            log("labels from %s: %d of %d entries (list offset 1H %+.3f, 15N %+.2f ppm)" % (os.path.basename(lab_info["file"]), lab_info["labelled"],
                                                                                         lab_info["entries"], lab_info["dh"], lab_info["dx"]))
    if not peaks:
        raise ValueError("no peaks on the reference spectrum")
    signs = [p.get("sign", 1) for p in peaks]
    # tracking from the reference outwards
    say("following the peaks through the temperatures", frac=0.7)
    pos = [[None] * len(names) for _ in peaks]
    sn = [[None] * len(names) for _ in peaks]
    mx_ref = _maxima_ppm(spec_ref, TRACK_SN)
    first = _step([(p["x"], p["h"]) for p in peaks], mx_ref, 0.0, signs)
    for m, (p, f) in enumerate(zip(peaks, first)):
        pos[m][ki] = (f[0], f[1]) if f else None
        sn[m][ki] = f[2] if f else None
        p["seen_ref"] = f is not None
    for direction in (1, -1):
        k = ki
        while 0 <= k + direction < len(names):
            k2 = k + direction
            dT = temps[k2] - temps[k]
            pred = []
            for m in range(len(peaks)):
                # the last two found positions in this direction give the trend (ppm per K); else no trend
                got = [(temps[j], pos[m][j]) for j in (range(ki, k + 1) if direction > 0 else range(ki, k - 1, -1)) if pos[m][j] is not None]
                if not got:
                    pred.append(None)
                    continue
                tl, pl = got[-1]
                if len(got) >= 2 and abs(got[-1][0] - got[-2][0]) > 0.5:
                    t0, p0 = got[-2]
                    sx, sh = (pl[0] - p0[0]) / (tl - t0), (pl[1] - p0[1]) / (tl - t0)
                    pred.append((pl[0] + sx * (temps[k2] - tl), pl[1] + sh * (temps[k2] - tl)))
                else:
                    pred.append(pl)
            mx2 = _maxima_ppm(specs[k2], TRACK_SN)
            strong = [pp if (pp is not None and (sn[m][k] or 0) >= 30) else None for m, pp in enumerate(pred)]      # the common move of this step from the strong peaks
            r0 = _step(strong, mx2, 2.0 * abs(dT) + 2.0, signs)
            dd = [(r[0] - pp[0], r[1] - pp[1]) for r, pp in zip(r0, strong) if r is not None and pp is not None]
            if len(dd) >= 5:
                cx, ch = float(np.median([d[0] for d in dd])), float(np.median([d[1] for d in dd]))
                pred = [None if pp is None else (pp[0] + cx, pp[1] + ch) for pp in pred]
            res = _step(pred, mx2, dT, signs)
            for m, r in enumerate(res):
                pos[m][k2] = (r[0], r[1]) if r else None
                sn[m][k2] = r[2] if r else None
            k = k2
    # the water: held at one frequency by the lock, or at the carrier of every job? the one that leaves the straighter lines (they differ only where the
    # carrier was moved between the jobs: by the carrier move of each job, the same ppm on both axes)
    offs = [p.get("water_off_carrier") or 0.0 for p in proc]
    water = dict(model="lock", note="the water held at one frequency by the deuterium lock (the carrier of %s)" % ref_job)
    if any(abs(o) > 1e-4 for o in offs) and all(p.get("water_off_carrier") is not None for p in proc):
        def pooled_rmsd(add):                                                 # (author: no medians): the rms deviation pooled over the peaks
            r = []
            for m in range(len(peaks)):
                pts = [(temps[j], pos[m][j][1] + add[j]) for j in range(len(names)) if pos[m][j] is not None]
                if len(pts) >= MIN_POINTS:
                    r.append(_linfit([q[0] for q in pts], [q[1] for q in pts])["rmsd"])
            return float(np.sqrt(np.mean(np.square(r)))) if r else None
        a_, b_ = pooled_rmsd([0.0] * len(names)), pooled_rmsd(offs)
        water.update(rmsd_lock=a_, rmsd_carrier=b_, carrier_moves_hz=[round(o * 1e-6 * (sfo.get(n) or 0) * 1e6, 2) for o, n in zip(offs, names)])
        if a_ is not None and b_ is not None and b_ < a_:
            water.update(model="carrier", note="the water at the carrier of every job (the carrier followed the water)")
            pos = [[None if q is None else (q[0] + offs[j], q[1] + offs[j]) for j, q in enumerate(row)] for row in pos]
        log("water reference: the carrier moved by up to %.1f Hz between the jobs; straightness of the 1H lines (rms deviation over the peaks): water held by the lock %.1f ppb, "
            "water at each carrier %.1f ppb: %s" % (max(abs(x) for x in water["carrier_moves_hz"]), 1000 * a_, 1000 * b_, water["note"]))
    # the curvature common to all peaks (1H, 15N): from the referencing (the water shift is not quite linear in T) or the temperature calibration of the probe,
    # not from the protein; a peak is "curved" only beyond it
    qh, qx = [], []
    for m in range(len(peaks)):
        pts = [(temps[j], pos[m][j][1], pos[m][j][0]) for j in range(len(names)) if pos[m][j] is not None]
        if len(pts) >= 5:
            qh.append(_linfit([q[0] for q in pts], [q[1] for q in pts]).get("quad"))
            qx.append(_linfit([q[0] for q in pts], [q[2] for q in pts]).get("quad"))
    qh, qx = [v for v in qh if v is not None], [v for v in qx if v is not None]
    common = dict(h=float(np.mean(qh)) if len(qh) >= 10 else 0.0, x=float(np.mean(qx)) if len(qx) >= 10 else 0.0,      # the mean (was the median)
                  h_same_sign=float(np.mean(np.sign(qh) == np.sign(np.mean(qh)))) if len(qh) >= 10 else None)
    if len(qh) >= 10:
        log("curvature common to the peaks: 1H %.4f ppb/K2 (%.0f %% of the peaks the same sign), %s %.4f ppb/K2; a peak is called curved only beyond it" % (
            1000 * common["h"], 100 * common["h_same_sign"], spec_ref.axes[0].label, 1000 * common["x"]))
    # fits
    for m, p in enumerate(peaks):
        pts = [(temps[j], pos[m][j][1], pos[m][j][0]) for j in range(len(names)) if pos[m][j] is not None]
        p["found"] = len(pts)
        p["track"] = [None if q is None else [round(q[1], 5), round(q[0], 4)] for q in pos[m]]
        p["sn"] = [None if v is None else round(v, 1) for v in sn[m]]
        span = (max(t for t, _, _ in pts) - min(t for t, _, _ in pts)) if pts else 0.0
        if len(pts) < MIN_POINTS or span < MIN_SPAN:
            p.update(cls="few", text="followed at %d temperatures over %.1f K: too few for a coefficient" % (len(pts), span), fit_h=None, fit_x=None)
            continue
        T = [t for t, _, _ in pts]
        fh, fx = _linfit(T, [h for _, h, _ in pts], common["h"]), _linfit(T, [x for _, _, x in pts], common["x"])
        p["fit_h"], p["fit_x"] = fh, fx
        tmid = 0.5 * (min(T) + max(T))
        qh = _quadfit(T, [h for _, h, _ in pts], tmid) if len(pts) >= 4 else None
        qx = _quadfit(T, [x for _, _, x in pts], tmid) if len(pts) >= 4 else None
        p["quad_h"], p["quad_x"] = qh, qx
        # the coefficient from the lowest and the highest
        # temperature where the peak was followed (several jobs at one end: their mean); its SD from the scatter about the line, sqrt(2) x rms / dT
        tl, th_ = min(T), max(T)
        lo = [q for q in pts if abs(q[0] - tl) < SAME_T]
        hi = [q for q in pts if abs(q[0] - th_) < SAME_T]
        dT = float(np.mean([q[0] for q in hi]) - np.mean([q[0] for q in lo]))
        p["ends_h"] = 1000.0 * (np.mean([q[1] for q in hi]) - np.mean([q[1] for q in lo])) / dT
        p["ends_x"] = 1000.0 * (np.mean([q[2] for q in hi]) - np.mean([q[2] for q in lo])) / dT
        p["ends_h_sd"], p["ends_x_sd"] = 1000.0 * math.sqrt(2) * fh["rmsd"] / dT, 1000.0 * math.sqrt(2) * fx["rmsd"] / dT
        p["ends_K"] = [round(tl, 2), round(th_, 2)]
        p["curv_h"] = 1000.0 * qh["c"] if qh else None                     # ppb/K^2
        p["curv_x"] = 1000.0 * qx["c"] if qx else None
        p["curv_h_rel"] = 1000.0 * (qh["c"] - common["h"]) if qh else None # beyond the curvature common to all peaks (no internal reference: relative)
        p["quad_coef_h"] = 1000.0 * qh["slope"] if qh else p["ends_h"]
        p["quad_coef_h_sd"] = 1000.0 * (qh["slope_sd"] or 0.0) if qh else p["ends_h_sd"]
        p["quad_coef_x"] = 1000.0 * qx["slope"] if qx else p["ends_x"]
        p["quad_coef_x_sd"] = 1000.0 * (qx["slope_sd"] or 0.0) if qx else p["ends_x_sd"]
        # the default coefficient: the curvature fit (slope at the middle temperature); the two end points are the other choice on the page
        p["coef_h"], p["coef_h_sd"], p["coef_x"], p["coef_x_sd"] = p["quad_coef_h"], p["quad_coef_h_sd"], p["quad_coef_x"], p["quad_coef_x_sd"]
        p["cls_ends"] = "above" if p["ends_h"] > HBOND_LIMIT else "below"
        p["fit_coef_h"], p["fit_coef_h_sd"] = fh["slope"] * 1000.0, (fh["slope_sd"] or 0.0) * 1000.0      # ppb/K, the straight line through all points
        p["fit_coef_x"], p["fit_coef_x_sd"] = fx["slope"] * 1000.0, (fx["slope_sd"] or 0.0) * 1000.0
        above = p["coef_h"] > HBOND_LIMIT
        p["cls"] = "above" if above else "below"
        bits = ["1H coefficient %.2f ppb/K (curvature fit, slope at %.1f K), %s %.1f ppb/K; two end points (%.0f, %.0f K) %.2f ppb/K; curvature %s ppb/K2" % (
            p["coef_h"], tmid, "above" if above else "at or below", HBOND_LIMIT, tl, th_, p["ends_h"], _f(p["curv_h"], 3))]
        if fh.get("curved"):
            bits.append("curved in 1H beyond the common curvature (F test p = %.2g, %+.3f ppb/K2 of its own): a second conformation?" % (fh["curve_p"], 1000 * fh["quad_own"]))
        if len(pts) < len(names):
            bits.append("found at %d of %d temperatures" % (len(pts), len(names)))
        p["text"] = "; ".join(bits)
    # reversibility: jobs at the same temperature
    rev = []
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            if abs(temps[a] - temps[b]) < SAME_T:
                both = [m for m in range(len(peaks)) if pos[m][a] and pos[m][b]]
                dh = [abs(pos[m][a][1] - pos[m][b][1]) for m in both]
                dx = [abs(pos[m][a][0] - pos[m][b][0]) for m in both]
                if dh:                                                        # (author: no medians): rms and the largest, with its peak
                    lab = lambda m: peaks[m].get("label") or "peak %d" % peaks[m]["id"]
                    rev.append(dict(a=names[a], b=names[b], temp_K=round(temps[a], 2), n=len(dh),
                                    dh_rms=float(np.sqrt(np.mean(np.square(dh)))), dh_max=float(np.max(dh)), dh_max_peak=lab(both[int(np.argmax(dh))]),
                                    dx_rms=float(np.sqrt(np.mean(np.square(dx)))), dx_max=float(np.max(dx)), dx_max_peak=lab(both[int(np.argmax(dx))])))
                    r_ = rev[-1]
                    log("same temperature %s / %s (%.1f K): %d peaks, 1H differ by %.4f ppm rms (%.4f max, %s), 15N %.3f rms (%.3f max, %s)" % (
                        names[a], names[b], temps[a], len(dh), r_["dh_rms"], r_["dh_max"], r_["dh_max_peak"], r_["dx_rms"], r_["dx_max"], r_["dx_max_peak"]))
    counts = {c: sum(p["cls"] == c for p in peaks) for c in ("above", "below", "few")}
    counts_ends = {c: sum(p.get("cls_ends", p["cls"]) == c for p in peaks) for c in ("above", "below", "few")}
    co = [p["coef_h"] for p in peaks if p.get("coef_h") is not None]
    if co:
        log("1H coefficients (curvature fit; two end points: %d above): %d above %.1f ppb/K, %d at or below, %d too few points; mean %.2f ppb/K (%d peaks)" % (counts_ends["above"],
            counts["above"], HBOND_LIMIT, counts["below"], counts["few"], float(np.mean(co)), len(co)))
    sample = HX.sample_info(J(ref_job), sequence, seq_first, None, peaks)
    if sample.get("check"):
        log("sequence: %d residues from %d; %s" % (len(sample["sequence"]), sample["first"], sample["check"]["text"]))
    res = dict(format="pheasant-tempcoef", version=2, coef_method="curvature fit (slope at the middle temperature); two end points beside it", counts_ends=counts_ends, pheasant=__version__, created=datetime.datetime.now().isoformat(timespec="seconds"), project=project,
               jobs=names, temps=temps, ref_job=ref_job, processing=proc, water=water, common_curvature=common, peaks=peaks, labels=lab_info, reversibility=rev, counts=counts, notes=notes,
               mean_coef_h=float(np.mean(co)) if co else None, sd_coef_h=float(np.std(co, ddof=1)) if len(co) > 1 else None, hbond_limit=HBOND_LIMIT, sample=sample, log=logs, axes=dict(x=spec_ref.axes[0].label, h="1H"))
    out = out_dir or os.path.join(runs_dir(project), "tc-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out, exist_ok=True)
    res["run"] = os.path.basename(out)
    with open(os.path.join(out, "result.json"), "w") as fh:
        json.dump(HX._clean(res), fh, indent=0)
    for fn, txt in (("report.txt", report_text(res)), ("peaks.csv", peaks_csv(res)), ("shifts.csv", shifts_csv(res))):
        with open(os.path.join(out, fn), "w") as fh:
            fh.write(txt)
    say("done", frac=1.0)
    return res


def _write(expdir: str, spec, params: dict, ver: str) -> str:
    """the job's own UCSF when it has none (or one written by this analysis); a spectrum processed otherwise is kept"""
    from .paths import ucsf_path, register, read_index
    from .ucsf import write_ucsf
    out = ucsf_path(expdir)
    if os.path.isfile(out):
        ent = (read_index(expdir) or {}).get(os.path.basename(out)) or {}
        if not (ent.get("params") or {}).get("tempcoef"):
            return "kept"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    write_ucsf(out, spec, comment=f"Pheasant NMR {ver} temperature", order=[0, 1])
    try:
        register(expdir, out, "2d", params=dict(params, tempcoef=True))
    except Exception:
        pass
    return "written"


# ---------------------------------------------------------------- reports
_f = HX._fmt


def peaks_csv(res) -> str:
    b = io.StringIO()
    w = csv.writer(b)
    w.writerow(["peak", "label", "1H_ref", "%s_ref" % res["axes"]["x"], "class (curvature fit vs -4.6)", "coef_1H curvature fit (ppb/K)", "sd", "coef_%s curvature fit (ppb/K)" % res["axes"]["x"], "sd",
                "coef_1H end points (ppb/K)", "sd", "coef_%s end points (ppb/K)" % res["axes"]["x"], "sd", "class (end points)", "curvature_1H (ppb/K2)",
                "curvature_1H beyond common (ppb/K2)", "curvature_%s (ppb/K2)" % res["axes"]["x"], "end points (K)", "curved_1H", "curve_p", "found", "note"])
    for p in res["peaks"]:
        fh = p.get("fit_h") or {}
        w.writerow([p["id"], p.get("label", ""), round(p["h"], 4), round(p["x"], 3), p["cls"], _f(p.get("coef_h"), 4), _f(p.get("coef_h_sd"), 2),
                    _f(p.get("coef_x"), 4), _f(p.get("coef_x_sd"), 2), _f(p.get("ends_h"), 4), _f(p.get("ends_h_sd"), 2), _f(p.get("ends_x"), 4),
                    _f(p.get("ends_x_sd"), 2), p.get("cls_ends", ""), _f(p.get("curv_h"), 3), _f(p.get("curv_h_rel"), 3), _f(p.get("curv_x"), 3),
                    "-".join("%g" % v for v in p.get("ends_K") or []), "yes" if fh.get("curved") else "", _f(fh.get("curve_p"), 2), p.get("found", ""),
                    "; ".join(x for x in (p.get("text", ""), p.get("note", "")) if x)])
    return b.getvalue()


def shifts_csv(res) -> str:
    """the followed position of every peak at every temperature"""
    b = io.StringIO()
    w = csv.writer(b)
    hdr = ["job", "T (K)"]
    for p in res["peaks"]:
        nm = "peak %s%s" % (p["id"], " " + p["label"] if p.get("label") else "")
        hdr += [nm + " 1H", nm + " " + res["axes"]["x"]]
    w.writerow(hdr)
    for k, n in enumerate(res["jobs"]):
        row = [n, "%.2f" % res["temps"][k]]
        for p in res["peaks"]:
            q = p["track"][k]
            row += ["", ""] if q is None else ["%.4f" % q[0], "%.3f" % q[1]]
        w.writerow(row)
    return b.getvalue()


def rev_text(r, xlab="15N") -> str:
    """the difference of two jobs at the same temperature: rms and the largest with its peak (runs before kept only a median: the largest is shown)"""
    if r.get("dh_rms") is not None:
        return "1H differ %.2f ppb rms (%.2f max, %s), %s %.2f ppb rms (%.2f max, %s)" % (1000 * r["dh_rms"], 1000 * r["dh_max"], r.get("dh_max_peak", "?"),
                                                                                 xlab, 1000 * r["dx_rms"], 1000 * r["dx_max"], r.get("dx_max_peak", "?"))
    return "1H differ up to %.2f ppb, %s up to %.2f ppb (run again for the rms)" % (1000 * r["dh_max"], xlab, 1000 * r["dx_max"])


def report_text(res) -> str:
    c = res["counts"]
    sm = res.get("sample") or {}
    L = ["Pheasant NMR %s - temperature coefficients (%s)" % (res["pheasant"], res.get("run", "")), "created %s" % res["created"], "",
         "SERIES",
         "  project            %s" % res["project"],
         "  jobs               %d: %s" % (len(res["jobs"]), ", ".join("%s (%.1f K)" % (n, t) for n, t in zip(res["jobs"], res["temps"]))),
         "  reference          %s" % res["ref_job"],
         "  sequence           %s" % (("%d residues from %d; %s" % (len(sm["sequence"]), sm["first"], sm["check"]["text"])) if sm.get("sequence") else "not given"),
         "", "PROCESSING"]
    for p in res["processing"]:
        L.append("  %-6s %7.2f K  %s%s" % (p["job"], p["temp_K"] or 0, p["how"], ("; water %.3f ppm" % p["water_ppm"]) if p.get("water_ppm") is not None else ""))
    w = res.get("water") or {}
    L += ["  referencing: the water at its shift for the temperature of each job (7.83 - T/96.9 ppm vs DSS; 15N indirect, IUPAC ratio); %s" % w.get("note", "")]
    if w.get("rmsd_lock") is not None:
        L.append("  water position checked: rms deviation from the straight lines (1H, over the peaks) %.1f ppb with the water held by the lock, %.1f ppb with the water at each "
                 "carrier (carrier moves %s Hz)" % (1000 * w["rmsd_lock"], 1000 * w["rmsd_carrier"], ", ".join("%g" % x for x in w.get("carrier_moves_hz", []))))
    if res.get("reversibility"):
        L += ["", "SAME TEMPERATURE, MEASURED AGAIN"]
        for r in res["reversibility"]:
            L.append("  %s / %s at %.1f K: %d peaks; %s" % (r["a"], r["b"], r["temp_K"], r["n"], rev_text(r, res["axes"]["x"])))
    L += ["", "PEAKS (%d)" % len(res["peaks"]),
          "  above %.1f ppb/K    %d   1H coefficient from the curvature fit (Cierpicki & Otlewski 2001: above it, a hydrogen bond is suggested); two end points: %d" % (
              res["hbond_limit"], c["above"], (res.get("counts_ends") or {}).get("above", 0)),
          "  at or below         %d   two end points: %d" % (c["below"], (res.get("counts_ends") or {}).get("below", 0)),
          "  too few points      %d" % c["few"],
          ("  mean 1H coefficient %s ppb/K (SD %s)" % (_f(res.get("mean_coef_h"), 3), _f(res.get("sd_coef_h"), 3)) if res.get("mean_coef_h") is not None
           else "  (run made before 2026-12-14: run again for the mean 1H coefficient)"), ""]
    L.append("%-5s %-10s %8s %8s %-6s %16s %16s %10s %16s %6s  %s" % ("peak", "label", "1H", res["axes"]["x"], "class", "1H fit (ppb/K)", "1H ends (ppb/K)", "curv ppb/K2", "%s fit (ppb/K)" % res["axes"]["x"], "n", "note"))
    for p in res["peaks"]:
        ch = ("%s +- %s" % (_f(p["coef_h"], 3), _f(p["coef_h_sd"], 2))) if p.get("coef_h") is not None else ""
        cx = ("%s +- %s" % (_f(p["coef_x"], 3), _f(p["coef_x_sd"], 2))) if p.get("coef_x") is not None else ""
        ce = ("%s +- %s" % (_f(p["ends_h"], 3), _f(p["ends_h_sd"], 2))) if p.get("ends_h") is not None else ""
        L.append("%-5s %-10s %8.3f %8.2f %-6s %16s %16s %10s %16s %6s  %s" % (p["id"], (p.get("label") or "")[:10], p["h"], p["x"], p["cls"], ch, ce, _f(p.get("curv_h"), 3), cx,
                                                                         p.get("found", ""), p.get("text", "")))
    L += ["", "NOTES"] + ["  " + s for s in res.get("notes", [])] + ["", "LOG"] + ["  " + s for s in res.get("log", [])]
    L += ["", methods_text(res)]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- background runs
_JOBS: dict = {}


def start(project: str, **kw) -> str:
    jid = uuid.uuid4().hex[:8]
    job = dict(id=jid, done=False, error=None, msg="starting", frac=0.0, started=time.time(), run=None)
    ev = threading.Event()
    job["_cancel"] = ev
    _JOBS[jid] = job

    def prog(msg, frac=None):
        job["msg"] = msg
        if frac is not None:
            job["frac"] = float(frac)

    def go():
        try:
            r = run(project, progress=prog, cancel=ev, **kw)
            job["run"] = r["run"]
        except Exception as e:
            job["error"] = f"{type(e).__name__}: {e}"
        job["done"] = True

    threading.Thread(target=go, daemon=True).start()
    return jid


def status(jid: str) -> dict:
    j = _JOBS.get(jid)
    if not j:
        raise KeyError("unknown temperature run")
    out = {k: v for k, v in j.items() if not k.startswith("_") and k != "error"} | dict(seconds=round(time.time() - j["started"], 1))
    out["failed"] = j.get("error")                                        # not "error": the page's api() treats a reply with "error" as a failed request
    return out


def stop(jid: str) -> None:
    j = _JOBS.get(jid)
    if j:
        j["_cancel"].set()


def runs_dir(project: str) -> str:
    return os.path.join(project, "PheasantNMR", "tempcoef")


def list_runs(project: str) -> list:
    d = runs_dir(project)
    out = []
    if os.path.isdir(d):
        for n in sorted(os.listdir(d), reverse=True):
            f = os.path.join(d, n, "result.json")
            if os.path.isfile(f):
                try:
                    r = json.load(open(f))
                    out.append(dict(run=n, jobs=len(r["jobs"]), t0=r["temps"][0], t1=r["temps"][-1], ref=r["ref_job"]))
                except Exception:
                    pass
    return out


def save_sequence(project: str, run_name: str, sequence: str, first: int) -> dict:
    """the sequence given after the run: checked against the labels, saved in the run"""
    n = os.path.basename(run_name)
    d = os.path.join(runs_dir(project), n)
    res = load_run(project, n)
    res.pop("methods", None)
    sm = dict(res.get("sample") or {})
    sm["sequence"], sm["first"] = HX.clean_sequence(sequence), int(first or 1)
    if sm["sequence"]:
        sm["check"] = HX.sequence_check(sm["sequence"], sm["first"], res["peaks"])
    else:
        sm.pop("check", None)
    res["sample"] = sm
    with open(os.path.join(d, "result.json"), "w") as fh:
        json.dump(HX._clean(res), fh, indent=0)
    with open(os.path.join(d, "report.txt"), "w") as fh:
        fh.write(report_text(res))
    res["methods"] = methods(res)
    return res


def load_run(project: str, run_name: str) -> dict:
    n = os.path.basename(run_name)
    with open(os.path.join(runs_dir(project), n, "result.json")) as fh:
        res = json.load(fh)
    res["run"] = n
    res["methods"] = methods(res)                                         # made on reading, never stored
    return res


# ---------------------------------------------------------------- equations and references (author
# ): one text for the page, the PDF and report.txt.
# A line starting with "EQ " is an equation (the page sets it in monospace, the reports indent it).
TC_REFS = [
    "[1] Wishart DS, Bigam CG, Yao J, Abildgaard F, Dyson HJ, Oldfield E, Markley JL, Sykes BD (1995) 1H, 13C and 15N chemical shift referencing in "
    "biomolecular NMR. J Biomol NMR 6, 135-140.",
    "[2] Markley JL, Bax A, Arata Y, Hilbers CW, Kaptein R, Sykes BD, Wright PE, Wuthrich K (1998) Recommendations for the presentation of NMR structures of "
    "proteins and nucleic acids. Pure Appl Chem 70, 117-142.",
    "[3] Baxter NJ, Williamson MP (1997) Temperature dependence of 1H chemical shifts in proteins. J Biomol NMR 9, 359-369.",
    "[4] Cierpicki T, Otlewski J (2001) Amide proton temperature coefficients as hydrogen bond indicators in proteins. J Biomol NMR 21, 249-261.",
    "[5] Tomlinson JH, Williamson MP (2012) Amide temperature coefficients in the protein G B1 domain. J Biomol NMR 52, 57-64.",
]


def methods(res) -> list:
    """the equations and references of this run, as sections [{title, lines}]"""
    w = res.get("water") or {}
    cc = res.get("common_curvature") or {}
    xa = (res.get("axes") or {}).get("x", "15N")
    out = []
    L = ["Temperature of every job: acqus TE (K).",
         "1H referencing of the autoProcessed spectra: the water at its shift for the temperature of each job [1]; %s indirect through the IUPAC ratio [1, 2]:" % xa,
         "EQ delta(H2O) = 7.83 - T / 96.9 ppm   T in K, DSS scale",
         "EQ Xi(15N) = 0.101329118   15N frequency / 1H frequency of DSS"]
    if w.get("rmsd_lock") is not None:
        L.append("The water frequency was taken %s (straighter 1H lines: rms deviation %.1f ppb held by the lock vs %.1f ppb at each carrier)." % (
            "as held by the lock at the reference job" if w.get("model") == "lock" else "at the carrier of each job", 1000 * w["rmsd_lock"], 1000 * w["rmsd_carrier"]))
    L.append("Spectra processed elsewhere: moved onto the autoProcess of the same job by one common 1H / %s offset found from the peaks." % xa)
    out.append(dict(title="Spectra and referencing", lines=L))
    out.append(dict(title="Following the peaks", lines=[
        "From the reference job (%s) outwards, one temperature at a time: the position expected from the trend so far, the nearest maximum of the next spectrum "
        "within a window that grows with the temperature step, one maximum per peak (nearest pairs first, after a common offset of the strong peaks)." % res.get("ref_job", "?"),
        "A peak needs at least %d temperatures over %g K or more for a coefficient." % (MIN_POINTS, MIN_SPAN)]))
    out.append(dict(title="Temperature coefficient", lines=[
        "Curvature fit (default) [3]: a parabola through the shifts at all temperatures, by least squares:",
        "EQ delta(T) = a + b (T - Tm) + c (T - Tm)^2          Tm = mean temperature of the points",
        "EQ coefficient = d delta / dT at Tmid = b + 2 c (Tmid - Tm)     Tmid = (T_low + T_high) / 2, the middle of the range",
        "For a parabola this equals the slope of the chord between the two ends, but it uses every point; sd from the covariance of the fit.",
        "Two end points (choice on the page):",
        "EQ coefficient = ( delta(T_high) - delta(T_low) ) / ( T_high - T_low )   sd = sqrt(2) rmsd(line) / (T_high - T_low)",
        "Several jobs at one end temperature: their mean. Units: ppb/K = 1000 x ppm/K; 1H and %s alike." % xa,
        "Published work uses the amide 1H coefficient [3, 4], and so do the plots here. The %s coefficient is calculated the same way and given in the table "
        "for reference; no comparable structural reading of it is established [5]." % xa,
        "Curvature c (ppb/K^2): every peak shares a common curvature from the referencing (here 1H %s, %s %s ppb/K^2, the mean over the peaks); a peak is called "
        "curved only beyond it (F test p < %g of a parabola against a line after the common curvature is removed). Without DSS in a 1H 1D at each temperature "
        "this curvature is relative, not absolute." % (
            "?" if cc.get("h") is None else "%+.4f" % (1000 * cc["h"]), xa, "?" if cc.get("x") is None else "%+.4f" % (1000 * cc["x"]), CURVE_P)]))
    out.append(dict(title="Hydrogen bonds", lines=[
        "EQ 1H coefficient > %.1f ppb/K   a hydrogen bond is suggested [4]" % HBOND_LIMIT,
        "EQ 1H coefficient <= %.1f ppb/K   no hydrogen bond suggested (solvent-exposed amide)" % HBOND_LIMIT,
        "A single limit, as published [4]; curved peaks (a second conformation?) and coefficients near the limit deserve a closer look."]))
    out.append(dict(title="Reversibility", lines=[
        "Jobs at the same temperature (within %g K) measured at different times: the rms and the largest 1H shift difference of the peaks (a sample that changed shows here)." % SAME_T]))
    out.append(dict(title="References", lines=list(TC_REFS)))
    return out


def methods_text(res) -> str:
    """the methods sections as plain text (report.txt)"""
    L = ["EQUATIONS AND REFERENCES"]
    for s in methods(res):
        L.append("  " + s["title"])
        L += [("        " + x[3:]) if x.startswith("EQ ") else ("    " + x) for x in s["lines"]]
    return "\n".join(L)
