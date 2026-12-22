"""Hydrogen-deuterium exchange (HDX) analysis from a series of 2D spectra recorded after dissolving the protein in D2O.

Input: the first job of the series (the first spectrum in D2O), the time point of each experiment (middle or end of its acquisition) and optionally the dead time
(0 min when not given). The series is the run of jobs from the first one on with the same experiment (pulse program, nuclei, sizes, spectral widths); other jobs are skipped
and listed. The job just before the first one, when it is the same experiment (usually the full spectrum in H2O), provides the peak list.

* times: start and end of each acquisition from audita.txt (TopSpin), else the end from the acqus DATE; t = dead time + (middle or end of the job - start of the first job).
* processing: autoProcess on the first job; its phases, window, LP and POLY are applied to every job. The phase is checked at the peaks of the first job, and a run of jobs
  that deviates by more than PHASE_TOL_DEG is phased again.
* calibration: the reference list is moved onto the first spectrum (one common 1H / 15N offset, because D2O shifts the peaks), then each peak to its own maximum; the drift of
  later jobs against the first one is measured on strong peaks and followed.
* fit per peak: I(t) = A exp(-k t) (+ C when an offset is clearly needed), heights divided by NS x RG. Peaks gone before the first spectrum and peaks that barely decay
  get bounds, not rates. No sequence is needed; protection factors need the intrinsic rates from hxrates.
Results go to <project>/PheasantNMR/hdx/<run>/ (result.json, report.txt, peaks.csv, intensities.csv).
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

TIMING = ("mid", "end")
HOURS_AFTER_DAYS = 3.0           # the time unit is hours when the series is longer than this
PHASE_TOL_DEG = 10.0             # a run of jobs whose phase deviates more than this from the series is phased again (10 deg: 1.5 % of the height)
PHASE_RUN = 3                    # ... at least this many jobs in a row (one noisy job is not a change)
PHASE_PEAK_SN = 20.0             # peaks of the first job used for the phase and drift checks
SN_SEEN = 5.0                    # a peak is taken as present in the first spectrum above this signal-to-noise
TRACK_SN = 20.0                  # a peak follows its own maximum in a job while it is this strong there (the peaks move as D2O exchanges in)
TRACK_STEP_PTS = (0.3, 0.5)      # ... by at most this much from one job to the next (points: het, 1H): the isotope shift is slow; a weak peak pulled by a neighbour jumps
TRACK_MAX_PTS = (1.5, 2.0)       # ... at most this far (points: het, 1H) from its first position beyond the common drift (no jump to a neighbour)
START_LOW, START_HIGH = 0.7, 1.4  # a free fit that starts outside this (in units of s x the H2O height) is flagged: overlap in the H2O spectrum, or a fraction
                                 # exchanged before the first spectrum (R4: the slow peaks 0.92-1.23 of s, 10-90 %; M6 0.5)
FAST_LEFT = 0.05                 # a peak with at most this fraction of its H2O height left in the first spectrum exchanged before it
SN_REF_JUDGE = 20.0              # a peak missing from the first spectrum is "exchanged before it" only when it is this strong in the reference
SLOW_DECAY = 0.10
                                 # less than 10 % exchanged by the last spectrum (from t = 0, the fit) = super slow: no rate, PF not determined
SPEED = ((0.10, "super slow"), (0.25, "slow"), (0.50, "medium"), (0.80, "fast"), (9.0, "very fast"))      # by the fraction exchanged at the last spectrum


NO_SD_SPEEDS = ("fast", "very fast")


def speed_of(exchanged: Optional[float]) -> Optional[str]:
    if exchanged is None:
        return None
    for lim, name in SPEED:
        if exchanged < lim:
            return name
    return SPEED[-1][1]
PICK_MULT, PICK_CONTRAST = 8.0, 10.0
WIN_H, WIN_X = 0.025, 0.25       # ppm: where a reference peak looks for its maximum in the first spectrum (after the common offset; R4 HDX: strong peaks moved <= 0.026 / 0.17)


# ---------------------------------------------------------------- jobs, times, series
def _jc(expdir: str, fn: str) -> dict:
    from .bruker import read_jcamp
    f = os.path.join(expdir, fn)
    return read_jcamp(f) if os.path.isfile(f) else {}


_TS = re.compile(r"(started|completed) at (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:\.\d+)?) ?([+-]\d{4})?")


def _epoch(s: str, tz: Optional[str]) -> float:
    fmt = "%Y-%m-%d %H:%M:%S.%f" if "." in s else "%Y-%m-%d %H:%M:%S"
    d = datetime.datetime.strptime(s, fmt)
    if tz:
        sg = 1 if tz[0] == "+" else -1
        d = d.replace(tzinfo=datetime.timezone(sg * datetime.timedelta(hours=int(tz[1:3]), minutes=int(tz[3:5]))))
    else:
        d = d.replace(tzinfo=datetime.timezone.utc)
    return d.timestamp()


def acq_times(expdir: str) -> dict:
    """start and end (epoch seconds) of the acquisition: audita.txt 'started at' / 'completed at' (the last record), else the end from acqus DATE (the time
    TopSpin wrote acqus: the end of the acquisition) and no start. dict(start, end, source)"""
    start = end = None
    try:
        with open(os.path.join(expdir, "audita.txt"), errors="replace") as fh:
            for m in _TS.finditer(fh.read()):
                v = _epoch(m.group(2), m.group(3))
                if m.group(1) == "started":
                    start = v
                else:
                    end = v
    except OSError:
        pass
    if start is not None and end is not None and end >= start:
        return dict(start=start, end=end, source="audita.txt")
    try:
        d = float(_jc(expdir, "acqus").get("DATE"))
    except (TypeError, ValueError):
        d = None
    if end is None:
        end = d
    return dict(start=start, end=end, source="audita.txt" if start is not None else "acqus DATE (end only)")


def signature(expdir: str) -> tuple:
    """what makes two jobs the same experiment: pulse program, nuclei, sizes and spectral widths of the dimensions"""
    out = []
    for fn in ("acqus", "acqu2s", "acqu3s"):
        a = _jc(expdir, fn)
        if not a:
            continue
        out.append((str(a.get("NUC1", "")).strip("<>"), str(a.get("TD", "")), "%.3f" % float(a.get("SW_h") or 0) if fn else ""))
    pp = str(_jc(expdir, "acqus").get("PULPROG", "")).strip("<> ")
    return (pp,) + tuple(out)


def _gain(expdir: str) -> float:
    a = _jc(expdir, "acqus")
    try:
        return float(a.get("NS") or 1) * float(a.get("RG") or 1)
    except (TypeError, ValueError):
        return 1.0


def project_jobs(project: str) -> List[str]:
    from .paths import job_key
    return sorted([n for n in os.listdir(project) if os.path.isfile(os.path.join(project, n, "acqus"))], key=job_key)


def default_ref(project: str, first: str) -> Optional[str]:
    """the job before the first one when it is the same experiment (pulse program and nuclei; its size may differ: a longer full spectrum)"""
    names = project_jobs(project)
    if first not in names:
        return None
    i = names.index(first)
    if i == 0:
        return None
    prev = names[i - 1]
    s0, s1 = signature(os.path.join(project, first)), signature(os.path.join(project, prev))
    same = s0[0] == s1[0] and [d[0] for d in s0[1:]] == [d[0] for d in s1[1:]]
    return prev if same else None


END_GAP_FACTOR = 5.0             # a gap this many times the largest of the last three spacings ends the series ...
END_GAP_MIN_S = 3600.0           # ... when it is also at least an hour (HDX schedules often grow: 5, 10, 20, 40 min)


def detect_end(ends):
    """where a series of same-experiment jobs ends: ``ends`` = acquisition end times (s) in job order; returns (number of jobs kept, dict(gap_min, spacing_min) of the gap
    that ended it); all jobs are kept when there is no such gap. The first three jobs are always kept."""
    n = len(ends)
    for i in range(2, n - 1):
        gap = ends[i + 1] - ends[i]
        prev = [ends[j + 1] - ends[j] for j in range(max(0, i - 3), i)]
        ref = max(prev) if prev else 0.0
        if gap > max(END_GAP_FACTOR * ref, END_GAP_MIN_S):
            return i + 1, dict(auto=True, gap_min=gap / 60.0, spacing_min=ref / 60.0, last_job_index=i)
    return n, dict(auto=True, gap_min=None, spacing_min=None)


def series(project: str, first: str, last: Optional[str] = None, ref: str = "auto", timing: str = "mid", dead_min: float = 0.0) -> dict:
    """the jobs of the series, their times and the unit; nothing is processed. ``ref``: 'auto' (the job before), '' / None (none) or a job name"""
    from .paths import job_key
    if timing not in TIMING:
        raise ValueError("timing is 'mid' or 'end'")
    names = project_jobs(project)
    if first not in names:
        raise ValueError(f"job {first} is not an experiment of this project")
    sig0 = signature(os.path.join(project, first))
    if len(sig0) < 3:
        raise ValueError(f"job {first} is not a 2D experiment")
    auto = last == "auto"                                      # the end of the series is looked for in the times (``detect_end``), the person confirms it
    if last in ("auto", "end"):
        last = None
    jobs, skipped = [], []
    for n in names[names.index(first):]:
        if last and job_key(n) > job_key(last):
            break
        (jobs if signature(os.path.join(project, n)) == sig0 else skipped).append(n)
    if ref == "auto":
        refj, ref_how = default_ref(project, first), "the job before the first one"
        if refj is None:
            ref_how = "none: the job before the first one is not the same experiment"
    elif ref:
        if ref not in names:
            raise ValueError(f"reference job {ref} is not an experiment of this project")
        refj, ref_how = ref, "chosen"
    else:
        refj, ref_how = None, "none (chosen)"
    T = [acq_times(os.path.join(project, n)) for n in jobs]
    durs = [t["end"] - t["start"] for t in T if t["start"] is not None and t["end"] is not None]
    dur = float(np.median(durs)) if durs else 0.0
    notes = []
    for t in T:
        if t["start"] is None and t["end"] is not None:
            t["start"] = t["end"] - dur
            t["source"] += "; start = end - %.0f s (the median acquisition time)" % dur
        if t["end"] is None:
            raise ValueError("a job of the series has no time stamp (audita.txt / acqus DATE)")
    detected = None
    if auto:
        k, detected = detect_end([t["end"] for t in T])
        if k < len(jobs):
            later = jobs[k:]
            detected["later"] = later
            notes.append("the series ends at %s: the next job of the same experiment, %s, was acquired %.1f h after it (the spacing of the series is %.1f min); %s and the %d job%s after it are not included - choose 'to the end of the series' to include them" % (
                jobs[k - 1], later[0], detected["gap_min"] / 60.0, detected["spacing_min"], later[0], len(later) - 1, "" if len(later) == 2 else "s"))
            jobs, T = jobs[:k], T[:k]
            skipped = [s for s in skipped if job_key(s) < job_key(jobs[-1])]
    if any("end only" in t["source"] for t in T):
        notes.append("%d jobs have no audita.txt: their start is the end minus the median acquisition time" % sum("end only" in t["source"] for t in T))
    t0 = T[0]["start"]
    pt = [(t["start"] + t["end"]) / 2.0 if timing == "mid" else t["end"] for t in T]
    sec = [float(dead_min) * 60.0 + p - t0 for p in pt]
    span_days = sec[-1] / 86400.0 if sec else 0.0
    unit = "h" if span_days > HOURS_AFTER_DAYS else "min"
    f = 3600.0 if unit == "h" else 60.0
    order = [i for i in range(1, len(sec)) if sec[i] < sec[i - 1]]
    if order:
        notes.append("the times are not in the order of the job numbers at %s" % ", ".join(jobs[i] for i in order[:5]))
    g0 = _gain(os.path.join(project, first))
    gains = [_gain(os.path.join(project, n)) / g0 for n in jobs]
    if any(abs(g - 1) > 1e-6 for g in gains):
        notes.append("NS x RG differ between the jobs: the heights are divided by NS x RG relative to the first job")
    return dict(project=project, first=first, last=jobs[-1], jobs=jobs, skipped=skipped, ref=refj, ref_how=ref_how, timing=timing, dead_min=float(dead_min),
                unit=unit, unit_factor_s=f, t_s=sec, t=[s / f for s in sec], start=[t["start"] for t in T], end=[t["end"] for t in T],
                time_source=T[0]["source"], acq_s=dur, t0_iso=datetime.datetime.fromtimestamp(t0, datetime.timezone.utc).isoformat(timespec="seconds"),
                span_days=span_days, gain=gains, signature=list(map(str, sig0)), notes=notes, detected=detected)


# ---------------------------------------------------------------- spectra
def _hx(spec):
    """the spectrum with the heteronucleus first and 1H last (the UCSF order of every other part of Pheasant)"""
    from .core import Spectrum
    labs = [a.label for a in spec.axes]
    if len(labs) != 2 or "1H" not in labs:
        raise ValueError("an HDX series needs 2D spectra with a 1H axis (this one has %s)" % "/".join(labs))
    if labs[0] == "1H":
        return Spectrum(data=np.ascontiguousarray(np.asarray(spec.data, np.float32).T), axes=list(spec.axes[::-1]), meta=dict(spec.meta))
    return Spectrum(data=np.asarray(spec.data, np.float32), axes=list(spec.axes), meta=dict(spec.meta))


def _noise(D) -> float:
    from .picking import noise_estimate
    return float(noise_estimate(D)["sigma"]) or 1e-30


def _final_params(base: dict, ph: dict, ext) -> dict:
    from .pipeline import merged
    p = merged(dict(base, p0=ph["p0"], p1=ph["p1"], p0_2=ph["p0_2"], p1_2=ph["p1_2"], ext=ext))
    p["lp"] = dict(p["lp"], on=True)
    p["poly"] = dict(p["poly"], direct=True, indirect=True)
    p["ref"] = dict(on=True, temp=None, water_obs=None, water_ref=None)
    return p


def _quick(p: dict) -> dict:
    q = dict(p)
    q["lp"] = dict(p["lp"], on=False)
    q["poly"] = dict(p["poly"], direct=False, indirect=False)
    return q


def _three(raw, q):
    """the spectrum with the phases q and with 90 deg more in each dimension (the dispersive parts), heteronucleus first"""
    from .pipeline import process_spec
    a = _hx(process_spec(raw, q))
    b = _hx(process_spec(raw, dict(q, p0=q["p0"] + 90.0)))
    c = _hx(process_spec(raw, dict(q, p0_2=q["p0_2"] + 90.0)))
    return a, b.data, c.data


def _wmed(x, w):
    if not len(x):
        return None
    o = np.argsort(x)
    cw = np.cumsum(np.asarray(w)[o])
    return float(np.asarray(x)[o][np.searchsorted(cw, cw[-1] / 2.0)])


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def _phase_at(A, Dd, Di, pts, noise):
    """weighted median phase error (deg) of the direct and the indirect dimension at the maxima near ``pts`` (points: het, 1H)"""
    dd, di, w = [], [], []
    for i, j in pts:
        sl = (slice(max(0, i - 1), i + 2), slice(max(0, j - 1), j + 2))
        m = A[sl] ** 2 + Dd[sl] ** 2 + Di[sl] ** 2
        a, b = np.unravel_index(int(np.argmax(m)), m.shape)
        a += sl[0].start
        b += sl[1].start
        mag = math.sqrt(float(A[a, b] ** 2 + Dd[a, b] ** 2 + Di[a, b] ** 2))
        if mag < 10.0 * noise:
            continue
        dd.append(math.degrees(math.atan2(-float(Dd[a, b]), float(A[a, b]))))
        di.append(math.degrees(math.atan2(-float(Di[a, b]), float(A[a, b]))))
        w.append(mag)
    if not w:
        return None, None, 0
    ref = 0.0
    return _wmed(_wrap(np.array(dd) - ref), w), _wmed(_wrap(np.array(di) - ref), w), len(w)


def _maxima(D, noise, mult):
    from scipy.ndimage import maximum_filter
    a = np.abs(D)
    m = (a == maximum_filter(a, size=5)) & (a > mult * noise)
    m[:2, :] = m[-2:, :] = False
    m[:, :2] = m[:, -2:] = False
    pts = np.argwhere(m)
    return pts[np.argsort(-a[tuple(pts.T)])]


def _local_max(D, noise, mult):
    """maxima of D (3 x 3) above mult x noise, away from the edges"""
    from scipy.ndimage import maximum_filter
    m = (D == maximum_filter(D, size=3)) & (D > mult * noise)
    m[:1, :] = m[-1:, :] = False
    m[:, :1] = m[:, -1:] = False
    return [tuple(v) for v in np.argwhere(m)]


def _parab(y0, y1, y2):
    d = y0 - 2 * y1 + y2
    return 0.0 if d == 0 else float(np.clip(0.5 * (y0 - y2) / d, -0.5, 0.5))


def _bilinear(D, fi, fj):
    n0, n1 = D.shape
    if not (0 <= fi <= n0 - 1 and 0 <= fj <= n1 - 1):
        return None
    i0, j0 = min(int(fi), n0 - 2), min(int(fj), n1 - 2)
    a, b = fi - i0, fj - j0
    return float((1 - a) * (1 - b) * D[i0, j0] + a * (1 - b) * D[i0 + 1, j0] + (1 - a) * b * D[i0, j0 + 1] + a * b * D[i0 + 1, j0 + 1])


def _fpt(ax, ppm):
    return (ax.hi_ppm - ppm) / ax.dppm


def _ppm(ax, f):
    return ax.hi_ppm - f * ax.dppm


# ---------------------------------------------------------------- peaks of the reference
def _ref_peaks(refdir: Optional[str], spec_ref, log) -> list:
    """the peak table of the reference job when it has 2D peaks, else the peaks picked on the reference spectrum. dict(id, label, x (het ppm), h (1H ppm), sign)"""
    from . import peaktable as PT
    out = []
    if refdir:
        try:
            t = PT.load(refdir)
        except Exception:
            t = None
        if t and t.get("peaks"):
            ih, ix = PT.dim_index(t, "1H"), PT.het_index(t)
            if ih is not None and ix is not None:
                for p in t["peaks"]:
                    h, x = PT.ppm_of(p, ih), PT.ppm_of(p, ix)
                    if h is None or x is None:
                        continue
                    lab = PT.label_of(p.get("assignment") or {}) if PT.is_assigned(p.get("assignment") or {}) else ""
                    out.append(dict(id=p["id"], label=lab, x=float(x), h=float(h), sign=-1 if (p.get("height") or 0) < 0 else 1, src="peak table"))
                if len(out) >= 3:
                    log("%d peaks from the peak table of the reference job %s" % (len(out), os.path.basename(refdir)))
                    return out
                out = []
    from .picking import pick
    ax = spec_ref.axes
    r = pick(spec_ref.data, [ax[0], ax[1]], mult=PICK_MULT, contrast=PICK_CONTRAST, sign=0)
    for k, p in enumerate(r["peaks"], 1):
        out.append(dict(id=k, label="", x=float(p["pos"][0]), h=float(p["pos"][1]), sign=1 if p.get("height", 1) >= 0 else -1, src="picked"))
    log("%d peaks picked on the %s (%g x noise, contrast %g)" % (len(out), "reference" if refdir else "first spectrum", PICK_MULT, PICK_CONTRAST))
    return out


LABEL_TOL = (0.03, 0.3)           # ppm (1H, het): a list entry and a reference peak are one peak within this, after the common offset
LIST_MIN_FRAC = 0.5               # at least this
LIST_MIN_N = 5                    # fraction (and number) of the list entries must sit on a maximum of the reference within 0.02 / 0.2 ppm after the common
                                  # offset, and clearly more than at random offsets, else the run stops. R4 HDX test: the right list 75/78 (shifted copies too),
                                  # other proteins / a list moved beyond the search range 5-11 (chance 5-9)


def _list_check(src, sh, n_all):
    """stop when the list does not line up with the reference spectrum (another protein, other conditions, a referencing beyond the search range)"""
    m = sh.get("matched", 0) if sh.get("significant") else sh.get("matched_zero", 0)
    if n_all and m >= max(LIST_MIN_N, LIST_MIN_FRAC * n_all) and m > (sh.get("chance") or 0) + 3:
        return
    raise ValueError("the list %s does not line up with the reference spectrum: after the best common shift only %d of %d entries sit on a peak "
                     "(about %.0f by chance; searched 1H +-%.2f ppm, %s +-%.1f ppm). Check that the list is from this protein under these conditions, "
                     "or choose another list (or use the picked peaks)." % (os.path.basename(_list_name(src)), m, n_all, sh.get("chance") or 0,
                                                                         sh.get("max_h", 0.15), "15N", sh.get("max_n", 2.0)))


def _list_entries(src) -> list:
    """entries (dict assign, w1 = heteronucleus, w2 = 1H) of a peak list: a path, or (name, text) of a file chosen on the page"""
    from .peaklist import read_peaklist, parse_peaklist
    if isinstance(src, dict):                                             # entries already made (relaxauto: the peak table of the assigned HSQC)
        return [e for e in src.get("entries") or [] if e.get("w1") is not None and e.get("w2") is not None]
    E = parse_peaklist(src[1]) if isinstance(src, (tuple, list)) else read_peaklist(os.path.realpath(os.path.expanduser(src)))
    return [e for e in E if e.get("w1") is not None and e.get("w2") is not None]


def peak_counts(expdir: str) -> tuple:
    """(peaks, assigned) of the job's peak table (0, 0 without one): the peak table of a job can be the assignment list of HDX and dδ/dT"""
    from . import peaktable as PT
    try:
        pk = (PT.load(expdir) or {}).get("peaks") or []
    except Exception:
        return 0, 0
    return len(pk), sum(1 for p in pk if PT.is_assigned(p.get("assignment") or {}))


def job_list(project: str, job: str) -> dict:
    """the peak table of a job of the project as a list source (hdx.list_peaks / transfer_labels): its entries with the assignments, and the job"""
    from .relaxauto import ref_entries
    j = os.path.basename(str(job))
    return dict(ref_entries(os.path.join(project, j)), job=j)


def _list_name(src) -> str:
    if isinstance(src, dict):
        return str(src.get("name") or "peak table")
    return str(src[0]) if isinstance(src, (tuple, list)) else str(src)


def _list_offset(spec_ref, L) -> tuple:
    from . import analysis as AN
    sh = AN.estimate_list_shift(spec_ref, [dict(w1=e["w1"], w2=e["w2"]) for e in L])
    return ((sh["dh"], sh["dn"]) if sh.get("significant") else (0.0, 0.0)), sh


def list_peaks(spec_ref, src) -> tuple:
    """the peaks of the analysis from a peak list: one common offset onto the reference
    spectrum, then each entry to its own maximum of the reference within LABEL_TOL (nearest pairs first; an entry without one keeps the moved position).
    Returns (peaks, info)."""
    L = _list_entries(src)
    if not L:
        raise ValueError("no peaks in the list %s" % _list_name(src))
    (dh, dx), sh = _list_offset(spec_ref, L)
    _list_check(src, sh, len(L))
    D, ax = spec_ref.data, spec_ref.axes
    nz = _noise(D)
    mx = []
    for sg in (1, -1):
        for a_, b_ in _local_max(D * sg, nz, SN_SEEN):
            ga = a_ + _parab(D[a_ - 1, b_] * sg, D[a_, b_] * sg, D[a_ + 1, b_] * sg)
            gb = b_ + _parab(D[a_, b_ - 1] * sg, D[a_, b_] * sg, D[a_, b_ + 1] * sg)
            mx.append((_ppm(ax[0], ga), _ppm(ax[1], gb), sg))
    pairs = []
    for i, e in enumerate(L):
        for m, (xx, hh, sg) in enumerate(mx):
            a_, b_ = (hh - e["w2"] - dh) / LABEL_TOL[0], (xx - e["w1"] - dx) / LABEL_TOL[1]
            if abs(a_) <= 1 and abs(b_) <= 1:
                pairs.append((math.hypot(a_, b_), i, m))
    pairs.sort()
    got, used = {}, set()
    for _, i, m in pairs:
        if i in got or m in used:
            continue
        got[i] = m
        used.add(m)
    peaks = []
    for i, e in enumerate(L):
        if i in got:
            xx, hh, sg = mx[got[i]]
        else:
            xx, hh = e["w1"] + dx, e["w2"] + dh
            v = _bilinear(D, _fpt(ax[0], xx), _fpt(ax[1], hh))
            sg = -1 if (v or 0) < 0 else 1
        peaks.append(dict(id=i + 1, label=str(e.get("assign") or ""), x=float(xx), h=float(hh), sign=sg, src="list", label_src=_list_name(src) if e.get("assign") else "",
                          list_pos=[e["w1"], e["w2"]], snapped=i in got))
    info = dict(file=_list_name(src), mode="peaks", entries=len(L), labelled=sum(1 for p in peaks if p["label"]), snapped=len(got), dh=dh, dx=dx,
                significant=bool(sh.get("significant")), note=sh.get("note"), unmatched=[peaks[i]["label"] or str(i + 1) for i in range(len(L)) if i not in got])
    return peaks, info


def transfer_labels(peaks: list, spec_ref, src) -> dict:
    """the assignments of a peak list (Sparky / POKY .list, CSV; a path or (name, text)) on the reference peaks: one common offset between the list and the
    reference spectrum (analysis.estimate_list_shift), then each entry to the nearest unlabelled peak within LABEL_TOL, nearest pairs first (one entry per peak)"""
    L = [e for e in _list_entries(src) if e.get("assign")]
    path = _list_name(src)
    if not L:
        raise ValueError("no assigned peaks in %s" % path)
    (dh, dx), sh = _list_offset(spec_ref, L)
    _list_check(src, sh, len(L))
    pairs = []
    for i, e in enumerate(L):
        for k, p in enumerate(peaks):
            a_, b_ = (p["h"] - e["w2"] - dh) / LABEL_TOL[0], (p["x"] - e["w1"] - dx) / LABEL_TOL[1]
            if abs(a_) <= 1 and abs(b_) <= 1:
                pairs.append((math.hypot(a_, b_), i, k))
    pairs.sort()
    used_e, used_p, n = set(), set(), 0
    for _, i, k in pairs:
        if i in used_e or k in used_p or peaks[k].get("label"):
            continue
        used_e.add(i)
        used_p.add(k)
        peaks[k]["label"] = str(L[i]["assign"])
        peaks[k]["label_src"] = os.path.basename(path)
        n += 1
    return dict(file=path, mode="labels", entries=len(L), labelled=n, dh=dh, dx=dx, significant=bool(sh.get("significant")), note=sh.get("note"),
                unmatched=[str(L[i]["assign"]) for i in range(len(L)) if i not in used_e])


# ---------------------------------------------------------------- sample: sequence, pH, temperature (for protection factors)
AA3 = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L", LYS="K", MET="M", PHE="F", PRO="P", SER="S",
           THR="T", TRP="W", TYR="Y", VAL="V", HSD="H", HSE="H", HIE="H", HID="H", MSE="M")


def seq3(text: str):
    """a Sparky / POKY .seq file ("GLY 1" per line): (one-letter sequence, first number), else None"""
    L = [l.strip() for l in str(text).splitlines() if l.strip()]
    m = [re.match(r"^([A-Za-z]{3})\s+(-?\d+)", l) for l in L]
    ok = [x for x in m if x]
    if not L or len(ok) < 0.8 * len(L):
        return None
    return "".join(AA3.get(x.group(1).upper(), "X") for x in ok), int(ok[0].group(2))


def clean_sequence(text: Optional[str]) -> str:
    """one-letter sequence from pasted text or a FASTA / .seq file: header lines (>) dropped, only the first record, digits / spaces / stop marks removed"""
    if not text:
        return ""
    t3 = seq3(text)
    if t3:
        return t3[0]
    out, seen = [], False
    for line in str(text).splitlines():
        if line.startswith(">"):
            if seen:
                break
            continue
        seen = seen or bool(line.strip())
        out.append(line)
    return "".join(ch for ch in "".join(out) if ch.isalpha()).upper()


_LAB = re.compile(r"^\s*([A-Za-z])\s*(-?\d+)")


def sequence_check(seq: str, first: int, peaks: list) -> dict:
    """the residue type in every label (G4N-H: G at 4) against the sequence"""
    n = ok = 0
    bad = []
    for p in peaks:
        m = _LAB.match(str(p.get("label") or ""))
        if not m:
            continue
        aa, num = m.group(1).upper(), int(m.group(2))
        n += 1
        i = num - first
        if 0 <= i < len(seq) and seq[i] == aa:
            ok += 1
        else:
            bad.append("%s%d (sequence: %s)" % (aa, num, seq[i] if 0 <= i < len(seq) else "outside"))
    text = ("%d of %d labels agree with the sequence" % (ok, n) + ("; not: " + ", ".join(bad[:12]) + (" ..." if len(bad) > 12 else "") if bad else "")) if n else "no labels to check"
    return dict(labels=n, agree=ok, mismatch=bad, text=text)


def sample_info(expdir: str, sequence: Optional[str], first: int, ph: Optional[float], peaks: list) -> dict:
    """what protection factors need: the sequence (with the number of its first residue), the pH the user measured (as read on the meter) and the
    temperature of the first D2O spectrum (acqus TE)"""
    from .bruker import read_jcamp
    te, acq = None, {}
    try:
        acq = read_jcamp(os.path.join(expdir, "acqus"))
        te = float(acq.get("TE"))
    except Exception:
        pass
    seq = clean_sequence(sequence)
    out = dict(sequence=seq, first=int(first or 1), ph=None if ph is None else float(ph), temp_K=te,
               spectrometer=dict(sfo1=acq.get("SFO1"), instrument=str(acq.get("INSTRUM") or "").strip("<> "), probe=str(acq.get("PROBHD") or "").strip("<> "),
                                 pulprog=str(acq.get("PULPROG") or "").strip("<> "), solvent=str(acq.get("SOLVENT") or "").strip("<> ")))
    if seq:
        out["check"] = sequence_check(seq, out["first"], peaks)
    return out


def add_pf(res: dict, sequence: Optional[str] = None, first: Optional[int] = None, ph: Optional[float] = None) -> dict:
    """protection factors of the labelled peaks: PF = k_int / k (hxrates: Bai 1993, Connelly 1993, Nguyen 2018; H in D2O, pD = pH reading + 0.4) and
    dG = RT ln PF (EX2). A rate: PF; slow (upper bound of k): PF above; exchanged before the first spectrum (lower bound of k): PF below.
    Updates res["sample"] and every peak (kint, pf, pf_bound, dG); returns a summary"""
    from . import hxrates
    sm = dict(res.get("sample") or {})
    if sequence is not None:
        sm["sequence"] = clean_sequence(sequence)
    if first is not None:
        sm["first"] = int(first)
    if ph is not None:
        sm["ph"] = float(ph)
    if sm.get("temp_K") is None or not sm.get("spectrometer"):
        si = sample_info(os.path.join(res["series"]["project"], res["series"]["first"]), None, 1, None, [])
        sm["temp_K"] = sm.get("temp_K") if sm.get("temp_K") is not None else si["temp_K"]
        sm["spectrometer"] = sm.get("spectrometer") or si["spectrometer"]
    res["sample"] = sm
    for p in res["peaks"]:
        for k in ("kint", "pf", "pf_bound", "dG", "pf_note", "pf_nd", "pf_err"):
            p.pop(k, None)
    seq, f0, ph_, T = sm.get("sequence") or "", int(sm.get("first") or 1), sm.get("ph"), sm.get("temp_K")
    if not seq or ph_ is None or not T:
        sm["pf"] = dict(done=False, text="protection factors need the sequence and the pH" + ("" if T else " (and the temperature)"))
        return sm["pf"]
    sm["check"] = sequence_check(seq, f0, res["peaks"])
    ki = hxrates.kint(seq, ph_, T)
    per = 60.0 if res["series"]["unit"] == "min" else 3600.0              # k_int per second -> per minute / hour, the unit of the fitted rates
    n = dict(pf=0, nd=0, below=0)
    for p in res["peaks"]:
        m = _LAB.match(str(p.get("label") or ""))
        if not m:
            continue
        i = int(m.group(2)) - f0
        if not 0 <= i < len(seq) or seq[i] != m.group(1).upper():
            p["pf_note"] = "label does not match the sequence"
            continue
        if ki[i] is None:
            p["pf_note"] = "no intrinsic rate (first residue or Pro)"
            continue
        kk = ki[i] * per
        p["kint"] = kk
        if p["cls"] == "fit" and p.get("k"):
            r = hxrates.protection(p["k"], kk, T)
            p.update(pf=r["pf"], dG=r["dG"])
            if p.get("k_err") and p["k"] > p["k_err"]:
                p["pf_err"] = r["pf"] * p["k_err"] / p["k"]
            n["pf"] += 1
        elif p["cls"] == "slow":                                          # a peak that may never exchange has a PF that is not determined (ND), unlike a super fast one
            p["pf_nd"] = True
            p["pf_note"] = "PF not determined (super slow: less than %.0f %% exchanged in the series)" % (100 * SLOW_DECAY)
            n["nd"] += 1
        elif p["cls"] == "fast" and p.get("k_bound"):
            r = hxrates.protection(p["k_bound"], kk, T)
            p.update(pf=r["pf"], dG=r["dG"], pf_bound="<")
            n["below"] += 1
    pd_ = hxrates.pd_from_ph(ph_)
    sm["pf"] = dict(done=True, pD=pd_, temp_K=T, n=n, text="protection factors: %d from a rate, %d not determined (super slow), %d upper bounds (exchanged before the first "
                    "spectrum); k_int from the sequence at pD %.2f (pH reading %.2f + 0.4), %.1f K (Bai 1993, Connelly 1993, Nguyen 2018; H in D2O)" % (
                        n["pf"], n["nd"], n["below"], pd_, ph_, T))
    return sm["pf"]


# ---------------------------------------------------------------- the fit
def fit_decay(t, y, sigma) -> dict:
    """I = A exp(-k t) (2 parameters) and I = A exp(-k t) + C (3); the offset model is taken when it is clearly better (F test p < 0.01) and its rate is defined.
    Errors from the covariance, scaled by sqrt(chi2 / dof) when that is above 1 (a model that does not describe the points)."""
    from scipy.optimize import least_squares
    from scipy.stats import f as fdist
    t, y, s = (np.asarray(v, float) for v in (t, y, sigma))
    ok = np.isfinite(t) & np.isfinite(y) & np.isfinite(s) & (s > 0)
    t, y, s = t[ok], y[ok], s[ok]
    n = len(t)
    if n < 3:
        raise ValueError("fewer than 3 points")
    span = float(np.ptp(t)) or 1.0
    tmin = float(t.min())
    y0 = float(y[np.argmin(t)])

    def run(off):
        k0 = 1.0 / span
        pos = y > 3 * s
        if pos.sum() >= 2 and np.ptp(t[pos]) > 0:
            b = np.polyfit(t[pos], np.log(y[pos]), 1)[0]
            k0 = max(1e-6 / span, -b)
        p0 = [max(y0, float(y.max())) * math.exp(k0 * tmin), k0] + ([0.0] if off else [])
        lo = [0.0, 0.0] + ([-5.0 * float(np.median(s))] if off else [])
        hi = [np.inf, np.inf] + ([np.inf] if off else [])
        f = lambda p: (p[0] * np.exp(-p[1] * t) + (p[2] if off else 0.0) - y) / s
        r = least_squares(f, np.clip(p0, [l + 1e-12 if np.isfinite(l) else l for l in lo], hi), bounds=(lo, hi),
                          x_scale=[abs(p0[0]) or 1.0, abs(k0) or 1.0 / span] + ([float(np.median(s))] if off else []))
        chi2 = float(np.sum(r.fun ** 2))
        dof = n - len(r.x)
        try:
            cov = np.linalg.inv(r.jac.T @ r.jac)
            e = np.sqrt(np.clip(np.diag(cov), 0, None))
        except np.linalg.LinAlgError:
            e = np.full(len(r.x), np.nan)
        red = chi2 / dof if dof > 0 else float("nan")
        if dof > 0 and red > 1:
            e = e * math.sqrt(red)
        return dict(p=r.x, e=e, chi2=chi2, dof=dof, red=red)

    a = run(False)
    b = run(True) if n >= 5 else None
    use, why = a, "decay to zero"
    if b is not None and b["dof"] > 0 and a["chi2"] > b["chi2"]:
        F = (a["chi2"] - b["chi2"]) / (b["chi2"] / b["dof"]) if b["chi2"] > 0 else float("inf")
        pval = float(1.0 - fdist.cdf(F, 1, b["dof"])) if np.isfinite(F) else 0.0
        if pval < 0.01 and np.isfinite(b["e"][1]) and b["e"][1] < b["p"][1]:
            use, why = b, "decay to an offset (F test p = %.2g)" % pval
    p, e = use["p"], use["e"]
    k, ke = float(p[1]), float(e[1])
    pred = p[0] * np.exp(-p[1] * t) + (p[2] if len(p) > 2 else 0.0)
    return dict(model="offset" if len(p) > 2 else "zero", model_text=why, A=float(p[0]), A_err=float(e[0]), k=k, k_err=ke,
                C=float(p[2]) if len(p) > 2 else 0.0, C_err=float(e[2]) if len(p) > 2 else 0.0, chi2_red=use["red"], n=n,
                rmse=float(np.sqrt(np.mean((pred - y) ** 2))), decay=float(1.0 - math.exp(-k * span)),
                exchanged=float(p[0] * (1.0 - math.exp(-k * float(t.max()))) / (p[0] + (p[2] if len(p) > 2 else 0.0))) if p[0] + (p[2] if len(p) > 2 else 0.0) > 0 else None)


def classify(fit: Optional[dict], sn_first: float, sn_ref: Optional[float], t_first: float, t_last: float, overlap: bool = False) -> dict:
    """what the numbers of a peak may be reported as: a rate, a lower bound (gone before the first spectrum), an upper bound (barely decays), or nothing"""
    L2 = math.log(2.0)
    if overlap:
        return dict(cls="overlap", text="overlapped: not judged", k=None, k_err=None, t_half=None, t_half_err=None, bound=None)
    if sn_first < SN_SEEN:
        if sn_ref is not None and sn_ref < SN_REF_JUDGE:
            return dict(cls="weak", text="too weak in the reference (S/N %.0f) to tell" % sn_ref, k=None, k_err=None, t_half=None, t_half_err=None, bound=None)
        if t_first > 0:
            return dict(cls="fast", text="exchanged before the first spectrum", k=None, k_err=None, t_half=None, t_half_err=None, bound="<", t_half_bound=t_first,
                        k_bound=L2 / t_first)
        return dict(cls="fast", text="exchanged before the first spectrum", k=None, k_err=None, t_half=None, t_half_err=None, bound="<", t_half_bound=None, k_bound=None)
    if fit is None:
        return dict(cls="nofit", text="no fit", k=None, k_err=None, t_half=None, t_half_err=None, bound=None)
    k, ke = fit["k"], fit["k_err"]
    span = max(t_last - t_first, 1e-12)
    ex = fit.get("exchanged")
    ex = fit["decay"] if ex is None else ex
    if ex < SLOW_DECAY:
        ku = k + 2.0 * (ke if np.isfinite(ke) else k)
        ku = max(ku, -math.log(1.0 - SLOW_DECAY) / span) if not np.isfinite(ku) or ku <= 0 else ku
        return dict(cls="slow", text="super slow: %.0f %% exchanged by the last spectrum (below %.0f %%), too little for a rate; it may never exchange" % (
            100 * max(ex, 0.0), 100 * SLOW_DECAY), k=k, k_err=ke, t_half=None, t_half_err=None, bound=">", t_half_bound=L2 / ku, k_bound=ku)
    th = L2 / k if k > 0 else None
    the = (L2 * ke / k ** 2) if (k > 0 and np.isfinite(ke)) else None
    if th is not None and t_first > 0 and th < t_first:                   # a half-life shorter than the
        # first time point is not measured (the signal is left in the first spectrum only): reported like a peak gone before the first spectrum, a bound
        return dict(cls="fast", text="exchanged mostly before the first spectrum: the fitted half-life is shorter than the first time point, so only a bound is given", k=None, k_err=None, t_half=None, t_half_err=None, bound="<", t_half_bound=t_first,
                    k_bound=L2 / t_first, k_fit=k, t_half_fit=th)
    weak = sn_first < 10.0
    poor = not np.isfinite(ke) or ke > 0.5 * k
    early = False                                                          # a half-life below the first time point is a bound now (above)
    big_c = fit.get("model") == "offset" and fit["C"] > 0.3 * (fit["A"] + fit["C"])
    bits = ["rate from the fit"] + (["weak in the first spectrum (S/N %.0f)" % sn_first] if weak else []) + (["uncertain (error above 50 %)"] if poor else []) + \
           (["large offset (%.0f %% of the start): an overlapping peak or H2O left in the sample? check" % (100 * fit["C"] / (fit["A"] + fit["C"]))] if big_c else [])
    return dict(cls="fit", text="; ".join(bits), k=k, k_err=ke, t_half=th, t_half_err=the, bound=None, weak=weak, uncertain=bool(poor or early or big_c))


# ---------------------------------------------------------------- the run
def run(project: str, first: str, last: Optional[str] = None, ref: str = "auto", timing: str = "mid", dead_min: float = 0.0,
        save_spectra: bool = True, progress: Optional[Callable] = None, cancel=None, out_dir: Optional[str] = None, assign_list=None,
        list_mode: str = "peaks", sequence: Optional[str] = None, seq_first: int = 1, ph: Optional[float] = None) -> dict:
    """``assign_list``: a peak list (path, or (name, text) of a file chosen on the page); ``list_mode`` 'peaks' (its peaks are the peaks of the analysis) or
    'labels' (the peaks are picked on the reference, the list gives the labels)"""
    sample_ph = ph                                                        # "ph" is the phases further down
    from .autoprocess import twod as A2
    from .autoprocess.headless import _saved_2d
    from .bruker import read_bruker
    from .pipeline import merged, process_spec
    from . import analysis as AN
    from . import __version__
    say = progress or (lambda *a, **k: None)
    logs = []

    def log(s):
        logs.append(s)
        say(s)

    S = series(project, first, last, ref, timing, dead_min)
    jobs, unit = S["jobs"], S["unit"]
    if len(jobs) < 3:
        raise ValueError("the series has %d jobs: at least 3 are needed" % len(jobs))
    log("series: %d jobs (%s - %s), %.1f %s, time point = %s of each experiment, dead time %.1f min" % (
        len(jobs), jobs[0], jobs[-1], S["t"][-1], unit, "middle" if timing == "mid" else "end", float(dead_min)))
    J = lambda n: os.path.join(project, n)
    refdir = J(S["ref"]) if S["ref"] else None
    # processing parameters: the saved ones of the reference (else of the first job), phases from autoProcess of the first job
    base = merged(_saved_2d(refdir) if refdir and _saved_2d(refdir) else _saved_2d(J(first)))
    raw0 = read_bruker(J(first))
    r1 = A2.auto2d(J(first), base, spec=raw0)
    proc = dict(first_auto=dict(ok=r1["ok"], phases=r1.get("phases"), warnings=r1.get("warnings"), reason=r1.get("reason")))
    if r1["ok"] and r1.get("phases"):
        ph, ext = r1["phases"], r1["ext"]
        log("autoProcess of %s: p0 %.1f p1 %.1f / p0 %.1f p1 %.1f" % (first, ph["p0"], ph["p1"], ph["p0_2"], ph["p1_2"]))
    else:
        ph = dict(p0=base["p0"], p1=base["p1"], p0_2=base["p0_2"], p1_2=base["p1_2"])
        ext = base.get("ext")
        log("autoProcess of %s did not converge (%s): the saved phases are used" % (first, r1.get("reason") or "; ".join(r1.get("warnings") or [])))
    P = _final_params(base, ph, ext)
    proc["params"] = dict(p0=P["p0"], p1=P["p1"], p0_2=P["p0_2"], p1_2=P["p1_2"], ext=P.get("ext"), lp=P["lp"].get("on"), poly=P["poly"].get("direct"))
    # pass 1: the phase of every job at the strong peaks of the first one (no LP / POLY: fast)
    Q = _quick(P)
    A0, Dd0, Di0 = _three(raw0, Q)
    n0 = _noise(A0.data)
    ppts = _maxima(np.sqrt(A0.data ** 2 + Dd0 ** 2 + Di0 ** 2), n0, PHASE_PEAK_SN)[:80]
    base_d, base_i, _ = _phase_at(A0.data, Dd0, Di0, ppts, n0)
    trace = []
    for k, n in enumerate(jobs):
        if cancel is not None and cancel.is_set():
            raise RuntimeError("stopped")
        say("phase check %d / %d (job %s)" % (k + 1, len(jobs), n), frac=0.05 + 0.35 * k / len(jobs))
        raw = raw0 if k == 0 else read_bruker(J(n))
        A, Dd, Di = (A0, Dd0, Di0) if k == 0 else _three(raw, Q)
        d, i, m = _phase_at(A.data, Dd, Di, ppts, _noise(A.data))
        trace.append(dict(job=n, dir=None if d is None else round(_wrap(d - base_d), 2), ind=None if i is None else round(_wrap(i - base_i), 2), n=m))
    flagged = _phase_runs(trace)
    corr = {}
    for n in flagged:                                                     # phase the job again: the sign of the correction is the one that removes the deviation
        k = jobs.index(n)
        tr = trace[k]
        raw = read_bruker(J(n))
        best = None
        for sd in (1, -1):
            for si in (1, -1):
                q = dict(Q, p0=Q["p0"] + sd * (tr["dir"] or 0.0), p0_2=Q["p0_2"] + si * (tr["ind"] or 0.0))
                A, Dd, Di = _three(raw, q)
                d, i, _ = _phase_at(A.data, Dd, Di, ppts, _noise(A.data))
                if d is None:
                    continue
                score = abs(_wrap(d - base_d)) + abs(_wrap(i - base_i))
                if best is None or score < best[0]:
                    best = (score, q["p0"] - Q["p0"], q["p0_2"] - Q["p0_2"], _wrap(d - base_d), _wrap(i - base_i))
        if best:
            corr[n] = dict(dp0=round(best[1], 2), dp0_2=round(best[2], 2), after_dir=round(best[3], 2), after_ind=round(best[4], 2))
    dv = [t["dir"] for t in trace if t["dir"] is not None]
    iv = [t["ind"] for t in trace if t["ind"] is not None]
    phase = dict(trace=trace, tol_deg=PHASE_TOL_DEG, run=PHASE_RUN, flagged=flagged, corrected=corr, peaks=int(len(ppts)),
                 dir_sd=float(np.std(dv)) if dv else None, ind_sd=float(np.std(iv)) if iv else None,
                 dir_max=float(np.max(np.abs(dv))) if dv else None, ind_max=float(np.max(np.abs(iv))) if iv else None)
    if flagged:
        log("phase: %d jobs deviate by more than %g deg in a run of %d or more and were phased again: %s" % (len(flagged), PHASE_TOL_DEG, PHASE_RUN, ", ".join(flagged[:12])))
    else:
        log("phase: the phases of %s hold for all jobs (largest deviation %.1f deg direct, %.1f deg indirect; SD %.1f / %.1f)" % (
            first, phase["dir_max"] or 0, phase["ind_max"] or 0, phase["dir_sd"] or 0, phase["ind_sd"] or 0))
    # the reference spectrum: its own processed spectrum when it has one, else autoProcess with its own phases
    from .paths import find_ucsf, ucsf_path, register
    from .ucsf import read_ucsf, write_ucsf
    spec_first = _hx(process_spec(raw0, P))
    ref_info = dict(job=S["ref"], how=S["ref_how"])
    if refdir:
        f = find_ucsf(refdir)
        if f and os.path.isfile(f):
            spec_ref = read_ucsf(f)
            if [a.label for a in spec_ref.axes][-1] != "1H":
                spec_ref = _hx(spec_ref)
            ref_info["spectrum"] = "its processed spectrum (%s)" % os.path.basename(f)
        else:
            rawr = read_bruker(refdir)
            rr = A2.auto2d(refdir, base, spec=rawr)
            phr = rr["phases"] if rr["ok"] and rr.get("phases") else ph
            spec_ref = _hx(process_spec(rawr, _final_params(base, phr, rr.get("ext") or ext)))
            ref_info["spectrum"] = "autoProcess (p0 %.1f p1 %.1f)" % (phr["p0"], phr["p1"])
            if save_spectra:
                _write(refdir, spec_ref, _final_params(base, phr, rr.get("ext") or ext), __version__, allow_replace=False)
    else:
        spec_ref = spec_first
        ref_info["spectrum"] = "none: the first spectrum is the reference"
    lab_info = None
    if assign_list and list_mode == "peaks":                              # the user's HSQC list is the peak list
        peaks, lab_info = list_peaks(spec_ref, assign_list)
        log("peaks from the list %s: %d entries, %d on a maximum of the %s (list offset 1H %+.3f, %s %+.2f ppm%s)" % (
            os.path.basename(lab_info["file"]), lab_info["entries"], lab_info["snapped"], "reference" if refdir else "first spectrum", lab_info["dh"],
            spec_ref.axes[0].label, lab_info["dx"], "" if lab_info["significant"] else ": none significant"))
    else:
        peaks = _ref_peaks(refdir if refdir else J(first), spec_ref, log) if refdir else _ref_peaks(None, spec_first, log)
    if not peaks:
        raise ValueError("no peaks in the reference spectrum")
    if assign_list and list_mode != "peaks":                              # labels from a list file
        lab_info = transfer_labels(peaks, spec_ref, assign_list)
        log("assignments from %s: %d of %d list entries put on the reference peaks (list offset 1H %+.3f, %s %+.2f ppm%s)" % (
            os.path.basename(lab_info["file"]), lab_info["labelled"], lab_info["entries"], lab_info["dh"], spec_ref.axes[0].label, lab_info["dx"],
            "" if lab_info["significant"] else ": none significant"))
    nref = _noise(spec_ref.data)
    axr = spec_ref.axes
    for p in peaks:
        v = _bilinear(spec_ref.data, _fpt(axr[0], p["x"]), _fpt(axr[1], p["h"]))
        p["sn_ref"] = None if v is None else abs(v) / nref
    # the height of every peak in the reference, processed exactly like the
    # series (same window, LP, POLY; its own phases) and divided by NS x RG relative to the first job, so I / I(ref) is the fraction left of the H2O peak
    ref_scale = None
    if refdir:
        try:
            rawh = read_bruker(refdir)
            rh = A2.auto2d(refdir, base, spec=rawh)
            phh = rh["phases"] if rh["ok"] and rh.get("phases") else ph
            spec_h = _hx(process_spec(rawh, _final_params(base, phh, ext)))
            gref = _gain(refdir) / _gain(J(first))
            Dh, axh = spec_h.data, spec_h.axes
            for p in peaks:
                ci, cj = int(round(_fpt(axh[0], p["x"]))), int(round(_fpt(axh[1], p["h"])))
                if 1 <= ci < Dh.shape[0] - 1 and 1 <= cj < Dh.shape[1] - 1:
                    p["h_ref"] = float((Dh[ci - 1:ci + 2, cj - 1:cj + 2] * p["sign"]).max() / gref)
            ref_scale = dict(gain=gref, noise=_noise(Dh) / gref)
        except Exception as e:
            log("reference heights not read (%s): the curves are shown relative to the fit" % e)
    # calibration reference -> first spectrum: one common offset, then each peak to its maximum nearby
    if refdir:
        sh = AN.estimate_list_shift(spec_first, [dict(w1=p["x"], w2=p["h"]) for p in peaks])
        dh, dx = (sh["dh"], sh["dn"]) if sh.get("significant") else (0.0, 0.0)
        cal = dict(dh=dh, dx=dx, found_dh=sh.get("dh"), found_dx=sh.get("dn"), significant=bool(sh.get("significant")), matched=sh.get("matched"),
                   matched_zero=sh.get("matched_zero"), chance=sh.get("chance"), note=sh.get("note"))
        log("calibration %s -> %s: %s 1H %+.3f ppm, %s %+.2f ppm (%s)" % (S["ref"], first, "offset" if cal["significant"] else "no significant offset;",
                                                                     dh, axr[0].label, dx, sh.get("note", "")))
    else:
        cal = dict(dh=0.0, dx=0.0, significant=False, note="no reference")
    D1 = spec_first.data
    ax1 = spec_first.axes
    n1 = _noise(D1)
    wi = max(1, int(round(WIN_X / ax1[0].dppm)))
    wj = max(1, int(round(WIN_H / ax1[1].dppm)))
    for p in peaks:
        p.update(x1=p["x"] + cal["dx"], h1=p["h"] + cal["dh"], seen=False, moved_h=0.0, moved_x=0.0)
    # one maximum of the first spectrum per peak: the pairs (peak, maximum) inside the window, nearest first (two reference peaks never take the same maximum)
    mx = []
    for sg in (1, -1):
        for a_, b_ in _local_max(D1 * sg, n1, SN_SEEN):
            ga = a_ + _parab(D1[a_ - 1, b_] * sg, D1[a_, b_] * sg, D1[a_ + 1, b_] * sg)
            gb = b_ + _parab(D1[a_, b_ - 1] * sg, D1[a_, b_] * sg, D1[a_, b_ + 1] * sg)
            mx.append((_ppm(ax1[0], ga), _ppm(ax1[1], gb), sg, float(D1[a_, b_] * sg)))
    pairs = []
    for k, p in enumerate(peaks):
        for m, (xx, hh, sg, v) in enumerate(mx):
            if sg != p["sign"]:
                continue
            dx_, dh_ = (xx - p["x1"]) / WIN_X, (hh - p["h1"]) / WIN_H
            if abs(dx_) <= 1 and abs(dh_) <= 1:
                pairs.append((math.hypot(dx_, dh_), k, m))
    pairs.sort()
    taken_p, taken_m, inwin = set(), {}, {}
    for d_, k, m in pairs:
        inwin.setdefault(k, []).append(m)
        if k in taken_p or m in taken_m:
            continue
        taken_p.add(k)
        taken_m[m] = k
        p = peaks[k]
        xx, hh = mx[m][0], mx[m][1]
        p.update(x1=xx, h1=hh, seen=True, moved_x=xx - p["x"] - cal["dx"], moved_h=hh - p["h"] - cal["dh"])
    for k, p in enumerate(peaks):
        if not p["seen"] and inwin.get(k):
            owner = sorted({peaks[taken_m[m]]["id"] for m in inwin[k] if m in taken_m})
            if owner:
                p["overlap"] = owner
                p["note"] = "the maximum near it in the first spectrum belongs to peak %s (closer): not judged" % ", ".join(map(str, owner))
    # pass 2: final spectra, drift against the first spectrum, heights
    strong = [p for p in peaks if p["seen"]]
    H = np.full((len(peaks), len(jobs)), np.nan)
    own = [(0.0, 0.0)] * len(peaks)                                       # each peak's own offset from its first position beyond the common drift (points)
    ntrack = [0] * len(peaks)
    trk = [[] for _ in peaks]                                              # position against the first spectrum per job (ppm: het, 1H), drift included
    noise, drift = [], []
    wrote, kept = 0, 0
    for k, n in enumerate(jobs):
        if cancel is not None and cancel.is_set():
            raise RuntimeError("stopped")
        say("spectra and heights %d / %d (job %s)" % (k + 1, len(jobs), n), frac=0.4 + 0.55 * k / len(jobs))
        if k == 0:
            sp, pj = spec_first, P
        else:
            pj = dict(P, p0=P["p0"] + corr[n]["dp0"], p0_2=P["p0_2"] + corr[n]["dp0_2"]) if n in corr else P
            sp = _hx(process_spec(read_bruker(J(n)), pj))
        if save_spectra:
            w = _write(J(n), sp, pj, __version__, allow_replace=True)
            wrote += w == "written"
            kept += w == "kept"
        D = sp.data
        nz = _noise(D)
        noise.append(nz)
        dd = []
        for p in strong:
            fi, fj = _fpt(ax1[0], p["x1"]), _fpt(ax1[1], p["h1"])
            ci, cj = int(round(fi)), int(round(fj))
            if not (3 <= ci < D.shape[0] - 3 and 3 <= cj < D.shape[1] - 3):
                continue
            sub = D[ci - 2:ci + 3, cj - 2:cj + 3] * p["sign"]
            a, b = np.unravel_index(int(np.argmax(sub)), sub.shape)
            if sub[a, b] < PHASE_PEAK_SN * nz or a in (0, 4) or b in (0, 4):
                continue
            a += ci - 2
            b += cj - 2
            ga = a + _parab(D[a - 1, b] * p["sign"], D[a, b] * p["sign"], D[a + 1, b] * p["sign"])
            gb = b + _parab(D[a, b - 1] * p["sign"], D[a, b] * p["sign"], D[a, b + 1] * p["sign"])
            dd.append((ga - fi, gb - fj))
        if len(dd) >= 5:
            di_, dj_ = float(np.median([d[0] for d in dd])), float(np.median([d[1] for d in dd]))
        else:
            di_, dj_ = (drift[-1]["di"], drift[-1]["dj"]) if drift else (0.0, 0.0)
        drift.append(dict(job=n, di=di_, dj=dj_, dh=-dj_ * ax1[1].dppm, dx=-di_ * ax1[0].dppm, n=len(dd)))
        g = S["gain"][k]
        for m, p in enumerate(peaks):                                     # each peak follows its own maximum while it is strong (the isotope shift grows as the
            f0i, f0j = _fpt(ax1[0], p["x1"]) + di_, _fpt(ax1[1], p["h1"]) + dj_     # neighbours exchange), else it keeps its last own offset
            oi, oj = own[m]
            if p["seen"]:
                ci, cj = int(round(f0i + oi)), int(round(f0j + oj))
                if 1 <= ci < D.shape[0] - 1 and 1 <= cj < D.shape[1] - 1:
                    sub = D[ci - 1:ci + 2, cj - 1:cj + 2] * p["sign"]
                    if sub[1, 1] >= sub.max() and sub[1, 1] >= TRACK_SN * nz:
                        ga = ci + _parab(sub[0, 1], sub[1, 1], sub[2, 1])
                        gb = cj + _parab(sub[1, 0], sub[1, 1], sub[1, 2])
                        ni, nj = ga - f0i, gb - f0j
                        if abs(ni) <= TRACK_MAX_PTS[0] and abs(nj) <= TRACK_MAX_PTS[1] and abs(ni - oi) <= TRACK_STEP_PTS[0] and abs(nj - oj) <= TRACK_STEP_PTS[1]:
                            own[m] = (ni, nj)
                            ntrack[m] += 1
                    else:                                                 # the maximum moved by a point: look one step further
                        a_, b_ = np.unravel_index(int(np.argmax(sub)), sub.shape)
                        ci2, cj2 = ci + a_ - 1, cj + b_ - 1
                        if (a_, b_) != (1, 1) and 1 <= ci2 < D.shape[0] - 1 and 1 <= cj2 < D.shape[1] - 1:
                            s2 = D[ci2 - 1:ci2 + 2, cj2 - 1:cj2 + 2] * p["sign"]
                            if s2[1, 1] >= s2.max() and s2[1, 1] >= TRACK_SN * nz:
                                ni = ci2 + _parab(s2[0, 1], s2[1, 1], s2[2, 1]) - f0i
                                nj = cj2 + _parab(s2[1, 0], s2[1, 1], s2[1, 2]) - f0j
                                if abs(ni) <= TRACK_MAX_PTS[0] and abs(nj) <= TRACK_MAX_PTS[1] and abs(ni - oi) <= TRACK_STEP_PTS[0] and abs(nj - oj) <= TRACK_STEP_PTS[1]:
                                    own[m] = (ni, nj)
                                    ntrack[m] += 1
            oi, oj = own[m]
            trk[m].append((round(-(di_ + oi) * ax1[0].dppm, 4), round(-(dj_ + oj) * ax1[1].dppm, 5)))
            v = _bilinear(D, f0i + oi, f0j + oj)
            H[m, k] = np.nan if v is None else v * p["sign"] / g
    noise = np.array(noise) / np.array(S["gain"])
    for m, p in enumerate(peaks):
        p["tracked"] = ntrack[m]
        p["track"] = trk[m]
        last = trk[m][-1] if trk[m] else (0.0, 0.0)
        p["moved_series_x"], p["moved_series_h"] = last[0] - drift[-1]["dx"], last[1] - drift[-1]["dh"]       # its own move over the series, the common drift removed
    mv = [p for p in peaks if p["seen"] and p["tracked"] >= len(jobs) // 2]
    if mv:
        log("own shift of the peaks over the series (the common drift removed, %d peaks followed in at least half of the jobs): up to %.4f ppm 1H, %.3f ppm %s" % (
            len(mv), max(abs(p["moved_series_h"]) for p in mv), max(abs(p["moved_series_x"]) for p in mv), ax1[0].label))
    dhs = [abs(d["dh"]) for d in drift]
    dxs = [abs(d["dx"]) for d in drift]
    log("drift against %s: largest %.4f ppm 1H, %.3f ppm %s (median of %d strong peaks per job)" % (first, max(dhs), max(dxs), ax1[0].label,
                                                                                                int(np.median([d["n"] for d in drift]))))
    if save_spectra:
        log("spectra: %d written into the jobs (PheasantNMR folders)%s" % (wrote, ", %d kept (processed before, not by HDX)" % kept if kept else ""))
    # fits
    t = np.array(S["t"])
    for m, p in enumerate(peaks):
        y = H[m]
        sn_first = float(y[0] / noise[0]) if np.isfinite(y[0]) else 0.0
        p["sn_first"] = sn_first
        if not p["seen"] and not p.get("overlap") and sn_first >= SN_SEEN:        # signal at its place but no maximum of its own: the flank of a neighbour
            p["overlap"] = [None]
            p["note"] = "no maximum of its own in the first spectrum, only the flank of a neighbour (S/N %.0f at its place): not judged" % sn_first
        fit = None
        if p["seen"] and sn_first >= SN_SEEN and not p.get("overlap"):
            try:
                fit = fit_decay(t, y, noise)
            except Exception as e:
                p["fit_error"] = str(e)
        p["fit"] = fit
        p.update(classify(fit, sn_first, p.get("sn_ref"), float(t[0]), float(t[-1]), overlap=bool(p.get("overlap"))))
    for p in peaks:
        hr = p.get("h_ref")
        p["ratio_ok"] = bool(hr and ref_scale and hr >= SN_REF_JUDGE * ref_scale["noise"])
        if p["ratio_ok"] and p.get("fit"):
            p["A_over_ref"] = float(p["fit"]["A"] / hr)
    for m, p in enumerate(peaks):
        y0 = H[m, 0]
        p["first_over_ref"] = float(y0 / p["h_ref"]) if p["ratio_ok"] and np.isfinite(y0) else None
        if p["first_over_ref"] is not None and p["first_over_ref"] <= FAST_LEFT and p["cls"] in ("fit", "slow", "nofit"):
            was = p["cls"]
            p.update(classify(None, 0.0, p.get("sn_ref"), float(t[0]), float(t[-1])))
            p["text"] = "exchanged before the first spectrum (%.1f %% of its H2O height left)" % (100 * p["first_over_ref"])
            p["note"] = "; ".join(filter(None, [p.get("note"), "was '%s' from the small rest of the signal" % was]))
            p.pop("A_over_ref", None)
            p["fit_rest"], p["fit"] = p.get("fit"), None
    if ref_scale:                                                         # (same
        a0 = [p["A_over_ref"] for p in peaks if p.get("A_over_ref") is not None and p["cls"] == "slow"]          # concentration in both samples): ONE common
        if len(a0) < 3:                                                   # factor s between the H2O reference and the D2O series, from the peaks that barely
            a0 = [p["A_over_ref"] for p in peaks if p.get("A_over_ref") is not None and p["cls"] == "fit" and (p.get("t_half") or 0) > 3 * t[0]]  # decay
        if len(a0) >= 3:
            sv = float(np.median(a0))
            ref_scale.update(s=sv, s_lo=float(np.percentile(a0, 10)), s_hi=float(np.percentile(a0, 90)), s_n=len(a0), slow_median=sv, slow_n=len(a0))
            log("one common factor between the H2O reference %s and the D2O series: s = %.2f (median of %d peaks that barely exchange, 10-90 %% %.2f-%.2f); "
                "the start of every peak is projected from the series" % (S["ref"], sv, len(a0), ref_scale["s_lo"], ref_scale["s_hi"]))
            for p in peaks:                                               # the
                f0 = p.get("fit")                                         # curves are the heights over the start projected from the series (A of the fit);
                if p.get("ratio_ok") and f0 and p["cls"] in ("fit", "slow") and (p.get("t_half") or np.inf) >= t[0]:   # s only flags odd starts
                    st = f0["A"] / (sv * p["h_ref"])
                    p["start"] = float(st)
                    if not START_LOW <= st <= START_HIGH:
                        p["note"] = "; ".join(filter(None, [p.get("note"), "projected start %.2f x (s x its H2O height) instead of 1: overlap in the H2O spectrum "
                                                                            "(a neighbour that exchanged), or a part exchanged before the first spectrum? check" % st]))
        else:
            log("too few peaks that barely exchange to set the common factor between the H2O reference and the D2O series: heights shown against the H2O "
                "reference alone")
    for p in peaks:                                                       # how much each peak exchanged by the last spectrum, and its speed band
        f_ = p.get("fit")
        p["exchanged"] = 1.0 if p["cls"] == "fast" else (max(0.0, min(1.0, f_["exchanged"])) if f_ and f_.get("exchanged") is not None and p["cls"] in ("fit", "slow") else None)
        p["speed"] = speed_of(p["exchanged"])
    sample = sample_info(J(first), sequence, seq_first, sample_ph, peaks)
    if sample.get("check"):
        log("sequence: %d residues from %d; %s" % (len(sample["sequence"]), sample["first"], sample["check"]["text"]))
    counts = {c: sum(p["cls"] == c for p in peaks) for c in ("fit", "slow", "fast", "weak", "overlap", "nofit")}
    log("peaks: %d with a rate, %d slow (upper bound), %d exchanged before the first spectrum, %d too weak to tell, %d overlapped, %d without a fit" % (
        counts["fit"], counts["slow"], counts["fast"], counts["weak"], counts["overlap"], counts["nofit"]))
    res = dict(format="pheasant-hdx", version=1, pheasant=__version__, created=datetime.datetime.now().isoformat(timespec="seconds"),
               series={k: v for k, v in S.items() if k not in ("start", "end")}, reference=ref_info, labels=lab_info, processing=proc, phase=phase, calibration=cal, ref_scale=ref_scale, sample=sample,
               drift=drift, peaks=peaks, heights=[[None if not np.isfinite(v) else float(v) for v in row] for row in H], noise=[float(v) for v in noise],
               counts=counts, log=logs, axes=dict(x=ax1[0].label, h="1H"))
    pfs = add_pf(res)
    if pfs.get("done"):
        log(pfs["text"])
    out = out_dir or os.path.join(project, "PheasantNMR", "hdx", "hdx-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out, exist_ok=True)
    res["run"] = os.path.basename(out)
    with open(os.path.join(out, "result.json"), "w") as fh:
        json.dump(_clean(res), fh, indent=0)
    for fn, txt in (("report.txt", report_text(res)), ("peaks.csv", peaks_csv(res)), ("intensities.csv", intensities_csv(res)), ("ratios.csv", ratios_csv(res))):
        with open(os.path.join(out, fn), "w") as fh:
            fh.write(txt)
    res["dir"] = out
    say("done", frac=1.0)
    return res


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _phase_runs(trace) -> list:
    """jobs in runs of PHASE_RUN or more whose deviation (direct or indirect) is above PHASE_TOL_DEG"""
    bad = [(t["dir"] is not None and abs(t["dir"]) > PHASE_TOL_DEG) or (t["ind"] is not None and abs(t["ind"]) > PHASE_TOL_DEG) for t in trace]
    out, k = [], 0
    while k < len(bad):
        if bad[k]:
            e = k
            while e < len(bad) and bad[e]:
                e += 1
            if e - k >= PHASE_RUN:
                out += [trace[i]["job"] for i in range(k, e)]
            k = e
        else:
            k += 1
    return out


def _write(expdir: str, spec, params: dict, ver: str, allow_replace: bool) -> str:
    """the job's own UCSF: written when it has none, or (allow_replace) when the one there was written by HDX; a spectrum processed otherwise is kept"""
    from .paths import ucsf_path, register, read_index
    from .ucsf import write_ucsf
    out = ucsf_path(expdir)
    if os.path.isfile(out):
        ent = (read_index(expdir) or {}).get(os.path.basename(out)) or {}
        if not (allow_replace and (ent.get("params") or {}).get("hdx")):
            return "kept"
    if os.path.islink(out):
        os.unlink(out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    write_ucsf(out, spec, comment=f"Pheasant NMR {ver} HDX", order=[0, 1])           # the spectrum is already heteronucleus first, 1H last (the file order)
    try:
        register(expdir, out, "2d", params=dict(params, hdx=True))
    except Exception:
        pass
    return "written"


# ---------------------------------------------------------------- reports
def _fmt(v, nd=3):
    if v is None:
        return ""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(v):
        return ""
    if v == 0:
        return "0"
    return ("%%.%dg" % nd) % v


def peak_rows(res) -> list:
    u = res["series"]["unit"]
    rows = []
    for p in res["peaks"]:
        f = p.get("fit") or {}
        rows.append({"peak": p["id"], "label": p.get("label", ""), "1H_ref": round(p["h"], 4), "%s_ref" % res["axes"]["x"]: round(p["x"], 3),
                     "1H_first": round(p["h1"], 4), "%s_first" % res["axes"]["x"]: round(p["x1"], 3), "S/N_ref": _fmt(p.get("sn_ref"), 3),
                     "S/N_first": _fmt(p.get("sn_first"), 3), "class": p["cls"], "k (1/%s)" % u: _fmt(p.get("k"), 4), "k_err": _fmt(p.get("k_err"), 2),
                     "t_half (%s)" % u: _fmt(p.get("t_half"), 4), "t_half_err": _fmt(p.get("t_half_err"), 2),
                     "bound": ("t_half %s %s %s" % (p["bound"], _fmt(p.get("t_half_bound"), 3), u)) if p.get("bound") and p.get("t_half_bound") else "",
                     "own_shift_1H": _fmt(p.get("moved_series_h"), 3), "own_shift_%s" % res["axes"]["x"]: _fmt(p.get("moved_series_x"), 3), "followed_jobs": p.get("tracked", ""),
                     "k_int (1/%s)" % u: _fmt(p.get("kint"), 4), "exchanged": _fmt(p.get("exchanged"), 3), "speed": p.get("speed") or "",
                     "PF": "ND" if p.get("pf_nd") else _fmt(p.get("pf"), 4), "PF_bound": p.get("pf_bound", ""), "dG (kcal/mol)": _fmt(p.get("dG"), 3),
                     "model": f.get("model", ""), "offset_C": _fmt(f.get("C"), 3) if f else "", "chi2_red": _fmt(f.get("chi2_red"), 3) if f else "",
                     "note": "; ".join(x for x in (p.get("text", ""), p.get("note", "")) if x)})
    return rows


def peaks_csv(res) -> str:
    rows = peak_rows(res)
    b = io.StringIO()
    if rows:
        w = csv.DictWriter(b, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return b.getvalue()


def intensities_csv(res) -> str:
    S = res["series"]
    b = io.StringIO()
    w = csv.writer(b)
    w.writerow(["job", "t (%s)" % S["unit"], "noise"] + ["peak %s%s" % (p["id"], " " + p["label"] if p.get("label") else "") for p in res["peaks"]])
    for k, n in enumerate(S["jobs"]):
        w.writerow([n, "%.4f" % S["t"][k], "%.4g" % res["noise"][k]] + ["" if res["heights"][m][k] is None else "%.5g" % res["heights"][m][k] for m in range(len(res["peaks"]))])
    return b.getvalue()


def ratio_basis(res, p) -> tuple:
    """what the heights of a peak are divided by, and its standard deviation: (I0, sd(I0), kind). A fit: I0 = A + C (the start projected to t = 0, sd from
    the fit, covariance of A and C left out); no fit: the H2O reference height (sd = its noise); no reference: the first spectrum (sd = its noise)"""
    f = p.get("fit")
    if f:
        return f["A"] + (f.get("C") or 0.0), math.hypot(f.get("A_err") or 0.0, f.get("C_err") or 0.0), "projected start"
    rs = res.get("ref_scale") or {}
    if p.get("ratio_ok") and p.get("h_ref"):
        return p["h_ref"], rs.get("noise") or 0.0, "H2O reference"
    y0 = res["heights"][res["peaks"].index(p)][0]
    if not (res.get("reference") or {}).get("job") and y0 and y0 >= 20 * res["noise"][0]:
        return y0, res["noise"][0], "first spectrum"
    return None, None, None


def ratio_sd(I, sI, I0, sI0) -> Optional[float]:
    """r = I / I0,
    sd(r) = |r| sqrt((sd(I) / I)^2 + (sd(I0) / I0)^2), written as sqrt(sd(I)^2 + r^2 sd(I0)^2) / I0 so that it stays finite when I is near 0"""
    if I is None or not I0:
        return None
    r = I / I0
    return math.sqrt(sI ** 2 + (r * sI0) ** 2) / abs(I0)


def ratios_csv(res) -> str:
    """I / I0 and its standard deviation for every peak and job (the curves of the page)"""
    S = res["series"]
    b = io.StringIO()
    w = csv.writer(b)
    base = [ratio_basis(res, p) for p in res["peaks"]]
    w.writerow(["peak", "label", "class", "divided by", "I0", "sd(I0)"])
    for p, (I0, s0, kind) in zip(res["peaks"], base):
        w.writerow([p["id"], p.get("label", ""), p["cls"], kind or "", _fmt(I0, 5), _fmt(s0, 3)])
    w.writerow([])
    hdr = ["job", "t (%s)" % S["unit"]]
    for p in res["peaks"]:
        nm = "peak %s%s" % (p["id"], " " + p["label"] if p.get("label") else "")
        hdr += [nm + " I/I0", nm + " sd"]
    w.writerow(hdr)
    for k, n in enumerate(S["jobs"]):
        row = [n, "%.4f" % S["t"][k]]
        for m, (I0, s0, kind) in enumerate(base):
            I = res["heights"][m][k]
            if I is None or not I0:
                row += ["", ""]
            else:                                                         # the two fast bands: no sd
                fastband = res["peaks"][m].get("speed") in NO_SD_SPEEDS
                row += ["%.5g" % (I / I0), "" if fastband else "%.3g" % ratio_sd(I, res["noise"][k], I0, s0)]
        w.writerow(row)
    return b.getvalue()


def report_text(res) -> str:
    S, u = res["series"], res["series"]["unit"]
    c = res["counts"]
    rs = res.get("ref_scale")
    L = ["Pheasant NMR %s - HDX analysis (%s)" % (res["pheasant"], res.get("run", "")), "created %s" % res["created"], "",
         "SERIES",
         "  project            %s" % S["project"],
         "  jobs               %d: %s - %s%s" % (len(S["jobs"]), S["first"], S["last"], ("; skipped (other experiments): " + ", ".join(S["skipped"][:20])) if S["skipped"] else ""),
         "  experiment         %s" % S["signature"][0],
         "  time point         %s of each experiment (%s)" % ("middle" if S["timing"] == "mid" else "end", S["time_source"]),
         "  dead time          %.1f min" % S["dead_min"],
         "  time zero          start of job %s minus the dead time (%s UTC)" % (S["first"], S["t0_iso"]),
         "  times              %.2f - %.2f %s (acquisition %.1f min per job)" % (S["t"][0], S["t"][-1], u, S["acq_s"] / 60.0),
         "  unit               %s%s" % ("hours" if u == "h" else "minutes", " (series longer than %g days)" % HOURS_AFTER_DAYS if u == "h" else ""),
         "  reference          %s (%s); %s" % (res["reference"]["job"] or "none", res["reference"]["how"], res["reference"].get("spectrum", "")),
         "  intensities        %s" % (("I / I(H2O reference %s), NS x RG divided out%s" % (res["reference"]["job"], "; slow peaks start at %.2f of it (median of %d)" % (
             rs["slow_median"], rs["slow_n"]) if rs.get("slow_median") is not None else "")) if rs else
                                     "no H2O reference: the first D2O spectrum %s = 1" % S["first"])]
    sm = res.get("sample") or {}
    L.append("  sample             pH %s (as measured); %s K (acqus TE); sequence %s" % (
        "not given" if sm.get("ph") is None else "%g" % sm["ph"], "?" if sm.get("temp_K") is None else "%.1f" % sm["temp_K"],
        ("%d residues from %d; %s" % (len(sm["sequence"]), sm["first"], sm["check"]["text"])) if sm.get("sequence") else "not given"))
    lb = res.get("labels")
    if lb:
        if lb.get("mode") == "peaks":
            L.append("  peak list          %s: its %d peaks are the peaks of the analysis; %d on a maximum of the reference (list offset 1H %+.3f, %s %+.2f ppm); no maximum: %s" % (
                os.path.basename(lb["file"]), lb["entries"], lb["snapped"], lb["dh"], res["axes"]["x"], lb["dx"], ", ".join(lb["unmatched"][:30]) or "none"))
        else:
            L.append("  assignments        %s: %d of %d entries on reference peaks (list offset 1H %+.3f, %s %+.2f ppm); not matched: %s" % (
                os.path.basename(lb["file"]), lb["labelled"], lb["entries"], lb["dh"], res["axes"]["x"], lb["dx"], ", ".join(lb["unmatched"][:30]) or "none"))
    for n in S.get("notes") or []:
        L.append("  note               " + n)
    pr, ph = res["processing"], res["phase"]
    L += ["", "PROCESSING",
          "  phases (autoProcess of %s)  p0 %.1f  p1 %.1f  |  p0 %.1f  p1 %.1f;  LP %s, POLY %s" % (
              S["first"], pr["params"]["p0"], pr["params"]["p1"], pr["params"]["p0_2"], pr["params"]["p1_2"], "on" if pr["params"]["lp"] else "off",
              "on" if pr["params"]["poly"] else "off"),
          "  phase check        %d peaks of the first job; deviation SD %.1f / %.1f deg, largest %.1f / %.1f deg (direct / indirect)" % (
              ph["peaks"], ph["dir_sd"] or 0, ph["ind_sd"] or 0, ph["dir_max"] or 0, ph["ind_max"] or 0),
          "  phased again       %s" % (", ".join("%s (%+.1f / %+.1f deg)" % (n, v["dp0"], v["dp0_2"]) for n, v in ph["corrected"].items()) or
                                      "none (no run of %d jobs above %g deg)" % (ph["run"], ph["tol_deg"]))]
    cal = res["calibration"]
    L += ["  calibration        reference -> first: 1H %+.3f ppm, %s %+.2f ppm%s" % (cal["dh"], res["axes"]["x"], cal["dx"],
                                                                                    "" if cal.get("significant") else " (no significant common offset; each peak still moves to its own maximum)")]
    dr = res["drift"]
    L += ["  drift              largest %.4f ppm 1H, %.3f ppm %s against the first job (common to all peaks)" % (max(abs(d["dh"]) for d in dr), max(abs(d["dx"]) for d in dr), res["axes"]["x"])]
    mv = [p for p in res["peaks"] if p.get("seen") and (p.get("tracked") or 0) >= len(S["jobs"]) // 2]
    if mv:
        L += ["  own shifts         each peak follows its own maximum while S/N >= %g, <= %g / %g points per job (the isotope shift grows as D2O exchanges in): up to %.4f ppm 1H, %.3f ppm %s over the series (%d peaks)" % (
            TRACK_SN, TRACK_STEP_PTS[0], TRACK_STEP_PTS[1], max(abs(p["moved_series_h"]) for p in mv), max(abs(p["moved_series_x"]) for p in mv), res["axes"]["x"], len(mv))]
    L += ["", "PEAKS (%d)" % len(res["peaks"]),
          "  with a rate        %d" % c["fit"],
          "  super slow         %d   less than %.0f %% exchanged by the last spectrum (no rate, PF not determined)" % (c["slow"], 100 * SLOW_DECAY),
          "  speed bands        %s   (fraction exchanged by the last spectrum: < 10, 10-25, 25-50, 50-80, >= 80 %%)" % ", ".join(
              "%s %d" % (nm, sum(p.get("speed") == nm for p in res["peaks"])) for _, nm in SPEED),
          "  fast (lower bound) %d   gone before the first spectrum" % c["fast"],
          "  too weak to tell   %d" % c["weak"],
          "  overlapped         %d   the maximum near it belongs to a closer peak" % c.get("overlap", 0), ""]
    hdr = "%-5s %-10s %8s %8s %6s %-5s %5s %-10s %12s %12s %11s %7s  %s" % ("peak", "label", "1H", res["axes"]["x"], "S/N1", "class", "exch", "speed", "k (1/%s)" % u,
                                                                         "t1/2 (%s)" % u, "PF", "dG", "note")
    L.append(hdr)
    for p in res["peaks"]:
        if p["cls"] == "fit":
            kk = "%s +- %s" % (_fmt(p["k"]), _fmt(p["k_err"], 2))
            th = "%s +- %s" % (_fmt(p["t_half"]), _fmt(p["t_half_err"], 2))
        elif p.get("bound") and p.get("t_half_bound"):
            kk = ("> " if p["bound"] == "<" else "< ") + _fmt(p.get("k_bound"))
            th = p["bound"] + " " + _fmt(p["t_half_bound"])
        else:
            kk = th = ""
        pf = "ND" if p.get("pf_nd") else ((p.get("pf_bound") or "") + " " + _fmt(p["pf"], 3)).strip() if p.get("pf") else ""
        dg = "ND" if p.get("pf_nd") else ((p.get("pf_bound") or "") + _fmt(p["dG"], 3)) if p.get("dG") is not None else ""
        L.append("%-5s %-10s %8.3f %8.2f %6s %-5s %5s %-10s %12s %12s %11s %7s  %s" % (p["id"], (p.get("label") or "")[:10], p["h1"], p["x1"], _fmt(p.get("sn_first"), 3), p["cls"],
                                                                              "" if p.get("exchanged") is None else "%.0f%%" % (100 * p["exchanged"]), p.get("speed") or "", kk, th,
                                                                    pf, dg, "; ".join(x for x in (p.get("text", ""), p.get("note", ""), p.get("pf_note", "")) if x)))
    L += ["", "LOG"] + ["  " + s for s in res.get("log", [])]
    pfi = (res.get("sample") or {}).get("pf") or {}
    L += ["", pfi.get("text") if pfi.get("done") else "Rates are per peak; protection factors need the sequence and the pH (Sequence and pH on the page).",
          "PF = k_int / k, dG = RT ln PF (kcal/mol, EX2 assumed); k_int: Bai et al. 1993, Connelly et al. 1993, Nguyen et al. 2018 (H in D2O, pD = pH reading + 0.4)."]
    L += ["", methods_text(res)]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- runs in the background, saved runs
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
        raise KeyError("unknown HDX run")
    out = {k: v for k, v in j.items() if not k.startswith("_") and k != "error"} | dict(seconds=round(time.time() - j["started"], 1))
    out["failed"] = j.get("error")                                        # not "error": the page's api() treats a reply with "error" as a failed request
    return out


def stop(jid: str) -> None:
    j = _JOBS.get(jid)
    if j:
        j["_cancel"].set()


def runs_dir(project: str) -> str:
    return os.path.join(project, "PheasantNMR", "hdx")


def list_runs(project: str) -> list:
    d = runs_dir(project)
    out = []
    if os.path.isdir(d):
        for n in sorted(os.listdir(d), reverse=True):
            f = os.path.join(d, n, "result.json")
            if os.path.isfile(f):
                try:
                    with open(f) as fh:
                        r = json.load(fh)
                    S = r["series"]
                    out.append(dict(run=n, created=r.get("created"), first=S["first"], last=S["last"], n=len(S["jobs"]), timing=S["timing"], dead_min=S["dead_min"],
                                    peaks=len(r["peaks"])))
                except Exception:
                    continue
    return out


def save_pf(project: str, run_name: str, sequence: Optional[str], first: Optional[int], ph: Optional[float]) -> dict:
    """protection factors for a saved run (sequence / pH given after the run): result.json, report.txt and peaks.csv written again"""
    n = os.path.basename(run_name)
    d = os.path.join(runs_dir(project), n)
    res = load_run(project, n)
    res.pop("methods", None)                                              # never stored
    add_pf(res, sequence, first, ph)
    with open(os.path.join(d, "result.json"), "w") as fh:
        json.dump(_clean(res), fh, indent=0)
    for fn, txt in (("report.txt", report_text(res)), ("peaks.csv", peaks_csv(res)), ("ratios.csv", ratios_csv(res))):
        with open(os.path.join(d, fn), "w") as fh:
            fh.write(txt)
    res["methods"] = methods(res)
    return res


def load_run(project: str, run_name: str) -> dict:
    n = os.path.basename(run_name)
    f = os.path.join(runs_dir(project), n, "result.json")
    with open(f) as fh:
        res = json.load(fh)
    res["run"] = n                                                        # the folder is the run (a copied folder keeps working)
    sm = res.setdefault("sample", {})
    if not sm.get("spectrometer"):                                        # a run from before the spectrometer was recorded: read now (acqus of the first job)
        try:
            si = sample_info(os.path.join(project, res["series"]["first"]), None, 1, None, [])
            sm["spectrometer"] = si["spectrometer"]
            if sm.get("temp_K") is None:
                sm["temp_K"] = si["temp_K"]
        except Exception:
            pass
    res["methods"] = methods(res)                                         # made on reading, never stored: an old run gets the current text
    return res


# ---------------------------------------------------------------- equations and references: one text for the page, the PDF and report.txt.
# A line starting with "EQ " is an equation (the page sets it in monospace, the reports indent it).
HDX_REFS = [
    "[1] Bai Y, Milne JS, Mayne L, Englander SW (1993) Primary structure effects on peptide group hydrogen exchange. Proteins 17, 75-86.",
    "[2] Connelly GP, Bai Y, Jeng MF, Englander SW (1993) Isotope effects in peptide group hydrogen exchange. Proteins 17, 87-92.",
    "[3] Nguyen D, Mayne L, Phillips MC, Englander SW (2018) Reference parameters for protein hydrogen exchange rates. J Am Soc Mass Spectrom 29, 1936-1939.",
    "[4] Mori S, van Zijl PCM, Shortle D (1997) Measurement of water-amide proton exchange rates in the denatured state of staphylococcal nuclease by a "
    "magnetization transfer technique. Proteins 28, 325-332.",
    "[5] Glasoe PK, Long FA (1960) Use of glass electrodes to measure acidities in deuterium oxide. J Phys Chem 64, 188-190.",
    "[6] Englander SW, Kallenbach NR (1983) Hydrogen exchange and structural dynamics of proteins and nucleic acids. Q Rev Biophys 16, 521-655.",
]


def methods(res) -> list:
    """the equations and references of this run, as sections [{title, lines}]"""
    S, u = res["series"], res["series"]["unit"]
    ref = (res.get("reference") or {}).get("job")
    rs = res.get("ref_scale") or {}
    sm = res.get("sample") or {}
    pf = sm.get("pf") or {}
    out = []
    L = ["Height of every peak at its own (drift-corrected) maximum in each job, divided by NS x RG of that job; sd(I) = the noise of that job.",
         "Time: t = dead time + (%s of each job - start of the first job), %s; dead time %g min." % (
             "middle" if S["timing"] == "mid" else "end", "hours" if u == "h" else "minutes", S["dead_min"]),
         "Each curve is shown as the ratio r = I / I0:",
         "EQ r(t) = I(t) / I0          I0 = A + C (the start projected to t = 0 by the fit below, so every fitted curve starts at 1)",
         "EQ sd(r) = sqrt( sd(I)^2 + r^2 sd(I0)^2 ) / I0",
         "Peaks without a fit: I0 = %s. No error bars for the fast and very fast bands (their signals are weak)." % (
             "the height in the H2O reference (job %s)" % ref if ref else "the height in the first D2O spectrum (no H2O reference)")]
    if ref and rs.get("s") is not None:
        L.append("H2O reference job %s: the super slow peaks start at s = %.2f of their H2O height (median of %d); s is reported and used for the flags only "
                 "(a fitted start outside %.1f - %.1f x s: overlap in the H2O spectrum)." % (ref, rs["s"], rs.get("s_n") or 0, START_LOW, START_HIGH))
    out.append(dict(title="Intensities and ratios", lines=L))
    out.append(dict(title="Exchange rate", lines=[
        "Weighted least squares (weight 1 / sd(I)^2) for every peak:",
        "EQ I(t) = A exp(-k t)            decay to zero",
        "EQ I(t) = A exp(-k t) + C        decay to an offset; used only when it is clearly better (F test p < 0.01)",
        "EQ t1/2 = ln 2 / k,  sd(t1/2) = ln 2 sd(k) / k^2",
        "EQ exchanged = A (1 - exp(-k t_last)) / (A + C)     the fraction exchanged by the last spectrum",
        "sd(k) from the covariance of the fit, scaled by sqrt(reduced chi2) when that is above 1."]))
    out.append(dict(title="Classes", lines=[
        "Exchanged before the first spectrum: S/N below %g in the first spectrum (strong in the reference, S/N %g or more), or at most %d %% of its H2O height: "
        "k > ln 2 / t_first (a lower bound). The same bound when a fit gives a half-life shorter than the first time point (the signal is left in the first "
        "spectrum only, so the rate is not measured)." % (SN_SEEN, SN_REF_JUDGE, round(100 * FAST_LEFT)),
        "Super slow: less than %d %% exchanged by the last spectrum: too little for a rate; only an upper bound k_max = k + 2 sd(k) is given, and PF = ND (not determined)." % round(100 * SLOW_DECAY),
        "Speed bands by the fraction exchanged by the last spectrum: super slow < 10 %, slow 10-25 %, medium 25-50 %, fast 50-80 %, very fast 80-100 %.",
        "Overlapped peaks and peaks too weak in the reference are not judged."]))
    L = ["Intrinsic (unprotected) rate of every amide from the sequence, for H in D2O [1-4]:",
         "EQ pD = pH reading + 0.4   glass electrode in D2O [5]",
         "EQ k_int = Fa ka [D+] Ft_a(T) + Fb kb [OD-] Ft_b(T) + Fb kw Ft_w(T)   acid-, base- and water-catalysed exchange",
         "EQ Fa = 10^(L_acid(i) + R_acid(i-1)),  Fb = 10^(L_base(i) + R_base(i-1))   L: own side chain, R: preceding side chain ([3] Table 2)",
         "EQ [D+] = 10^-pD,  [OD-] = 10^(pD - pKw),  pKw(D2O) = 15.05   [2]",
         "EQ Ft(T) = exp( -Ea / R (1/T - 1/293 K) )   Ea = 14, 17, 19 kcal/mol (acid, base, water) [1]",
         "Reference rates (poly-DL-alanine, H in D2O [3] Table 1): log10 ka = 1.62 M^-1 min^-1, log10 kb = 10.18 M^-1 min^-1, log10 kw = -1.50 min^-1.",
         "Asp, Glu, His and the C-terminal carboxyl: charged and neutral factors weighted by their fractions (pKa 4.48, 4.93, 7.42 at 278 K) [3, 4]; "
         "residue 2 carries the N-terminal factor, the last residue the C-terminal one; the first residue and Pro have no amide hydrogen.",
         "EQ PF = k_int / k,  dG = R T ln PF   EX2 assumed [6]",
         "Bounds carry over: exchanged before the first spectrum gives PF below a value; super slow gives ND."]
    if pf.get("done") or pf.get("pD") is not None:
        L.append("This run: pH %s (as measured), pD %s, %s K (acqus TE)." % (
            "?" if sm.get("ph") is None else "%g" % sm["ph"], "?" if pf.get("pD") is None else "%.2f" % pf["pD"],
            "?" if pf.get("temp_K") is None else "%.1f" % pf["temp_K"]))
    else:
        L.append("Not calculated for this run: give the sequence and the pH (Sequence and pH, then Calculate PF).")
    out.append(dict(title="Protection factors", lines=L))
    out.append(dict(title="References", lines=list(HDX_REFS)))
    return out


def methods_text(res) -> str:
    """the methods sections as plain text (report.txt)"""
    L = ["EQUATIONS AND REFERENCES"]
    for s in methods(res):
        L.append("  " + s["title"])
        L += [("        " + x[3:]) if x.startswith("EQ ") else ("    " + x) for x in s["lines"]]
    return "\n".join(L)
