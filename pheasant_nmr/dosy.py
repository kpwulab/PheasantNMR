"""DOSY: diffusion coefficients from a series of 1D spectra recorded with increasing gradient strength (Bruker ``ledbpgp2s``, ``stebpgp1s``, ...).

``ser`` holds one FID per gradient strength (FnMODE 0 or 1, so the rows are separate 1D FIDs, not an indirect dimension) and the file ``difflist`` the gradient strengths. The signal of a
spin with diffusion coefficient D falls as the Stejskal-Tanner equation

    I(g) = I0 * exp(-D * B(g)),    B(g) = (gamma * g * delta)^2 * (Delta' - delta / 3)

(SI units: gamma in rad s-1 T-1, g in T m-1, delta and Delta' in s; D in m2 s-1). The values used are shown to the user and can be changed:

* ``g``: the ``difflist`` values, in G/cm (the Bruker ramp: the file holds the strength at 100 % times the ramp); a different unit is set with ``gscale`` (T/m per list unit).
* ``delta`` (little delta): 2 x P30, the two lobes of the bipolar gradient pair.
* ``Delta'`` (big delta): D20 - D16 / 2 (the diffusion delay D20 less half of the gradient recovery delay D16), as TopSpin's ``setdiffparm`` writes for the ``ledbpgp2s`` family.
"""
from __future__ import annotations

import os

import numpy as np

GAMMA_HZ_PER_G = {"1H": 4257.7, "2H": 653.57, "13C": 1070.5, "19F": 4005.5, "31P": 1723.5, "15N": -431.7}   # gamma / 2 pi, Hz per gauss
DOSY_PROGRAMS = ("led", "ste", "dosy", "diff", "bpp")


def _acq(expdir, name):
    from .bruker import read_jcamp
    try:
        return read_jcamp(os.path.join(expdir, name))
    except OSError:
        return None


def is_dosy(expdir: str) -> bool:
    """A series of FIDs with a gradient list: ``difflist`` next to a ``ser`` whose second dimension has 3 or more rows in a quadrature-free mode."""
    a1, a2 = _acq(expdir, "acqus"), _acq(expdir, "acqu2s")
    if not a1 or not a2 or not os.path.isfile(os.path.join(expdir, "difflist")):
        return False
    if int(a2.get("FnMODE", 0) or 0) in (3, 4, 5, 6):
        return False
    prog = str(a1.get("PULPROG", "")).lower()
    return int(a2.get("TD", 0) or 0) >= 3 and any(k in prog for k in DOSY_PROGRAMS)


def gradients(expdir: str) -> np.ndarray:
    vals = [float(x) for x in open(os.path.join(expdir, "difflist")).read().split()]
    return np.array(vals)


def parameters(expdir: str) -> dict:
    """The values of the Stejskal-Tanner equation as found in the experiment (each can be overridden by the user)."""
    a1 = _acq(expdir, "acqus") or {}
    P, D = a1.get("P") or [], a1.get("D") or []
    p30 = float(P[30]) if len(P) > 30 else 0.0                        # microseconds
    d20 = float(D[20]) if len(D) > 20 else 0.0                        # seconds
    d16 = float(D[16]) if len(D) > 16 else 0.0
    nuc = str(a1.get("NUC1", "1H")).strip("<>")
    import re
    m = re.search(r"(\d+)([A-Za-z]+)", nuc)
    nuc = f"{m.group(1)}{m.group(2)}" if m else nuc
    return dict(delta_ms=2.0 * p30 / 1000.0, bigdelta_ms=(d20 - d16 / 2.0) * 1000.0, gamma_hz_per_g=GAMMA_HZ_PER_G.get(nuc, 4257.7), nucleus=nuc,
                gscale=0.01, gunit="G/cm", d20_ms=d20 * 1000.0, d16_ms=d16 * 1000.0, p30_us=p30)


def info(expdir: str) -> dict:
    g = gradients(expdir)
    p = parameters(expdir)
    a = _acq(expdir, "acqus") or {}
    return dict(n=int(len(g)), g=[float(x) for x in g], **p, pulprog=str(a.get("PULPROG", "")), solvent=str(a.get("SOLVENT", "")))


def bfactor(g, p) -> np.ndarray:
    """B(g) in s m-2 (``D * B`` is the exponent)."""
    gam = 2.0 * np.pi * abs(p["gamma_hz_per_g"]) * 1e4                # rad s-1 T-1
    gt = np.asarray(g, float) * p["gscale"]                           # T m-1
    d, big = p["delta_ms"] * 1e-3, p["bigdelta_ms"] * 1e-3
    return (gam * gt * d) ** 2 * (big - d / 3.0)


def fit_decay(I, B, sigma=None):
    """I = I0 exp(-D B): returns dict(D, D_err, I0, r2, ok). Nonlinear least squares in x = B / max(B), started from a log-linear fit."""
    from scipy.optimize import curve_fit
    I, B = np.asarray(I, float), np.asarray(B, float)
    bmax = float(B.max()) or 1e-30
    x = B / bmax
    good = I > 0
    if good.sum() < 3 or I[0] <= 0:
        return dict(D=None, D_err=None, I0=None, r2=None, ok=False)
    c = np.polyfit(x[good], np.log(I[good]), 1, w=np.sqrt(I[good]))
    a0, I00 = max(-c[0], 1e-6), float(np.exp(c[1]))
    err = None
    try:
        popt, pcov = curve_fit(lambda xx, a, I0: I0 * np.exp(-a * xx), x, I, p0=[a0, I00], sigma=sigma, absolute_sigma=sigma is not None, maxfev=4000)
        a, I0 = float(popt[0]), float(popt[1])
        err = float(np.sqrt(abs(pcov[0, 0])) / bmax) if np.isfinite(pcov[0, 0]) else None
    except Exception:
        a, I0 = float(a0), I00
    D = a / bmax
    res = I - I0 * np.exp(-a * x)
    ss = float(((I - I.mean()) ** 2).sum()) or 1e-30
    return dict(D=D, D_err=err, I0=I0, r2=float(1.0 - (res ** 2).sum() / ss), ok=bool(D > 0))


def process_series(expdir: str, p: dict):
    """The FIDs of ``ser`` as phased real spectra: (ppm, data (n, N) real, noise). ``p``: p0, p1 (degrees), lb (Hz), zf (factor), ext (hi, lo ppm) or None."""
    from . import funcs as f
    from .bruker import _label, digital_filter_delay, read_ser, remove_group_delay
    from .core import Axis, Spectrum
    ser, acqus, _ = read_ser(expdir)
    fid = remove_group_delay(ser, digital_filter_delay(acqus))
    sfo = float(acqus["SFO1"])
    ax = Axis(label=_label(acqus.get("NUC1", "1H")), n=fid.shape[-1], td=fid.shape[-1], sw_hz=float(acqus["SW_h"]), obs_mhz=sfo,
              car_ppm=float(acqus["O1"]) / sfo, domain="time", grpdly=0.0)
    s = Spectrum(fid.astype(complex), [ax])
    s = f.em(s, float(p.get("lb", 1.0)), 0.5)
    s = f.zf(s, factor=int(p.get("zf", 2)))
    s = f.ft(s)
    p0, p1 = float(p.get("p0", 0.0)), float(p.get("p1", 0.0))
    if p.get("auto"):                                                  # phase of the first (strongest) spectrum, applied to all
        p0, p1 = f.autophase_acme(s.data[0])
    p["p0_used"], p["p1_used"] = float(p0), float(p1)
    s = f.ps(s, p0, p1, di=True)
    a = s.x
    ppm = a.ppm_scale()
    data = np.real(s.data)
    ext = p.get("ext")
    if ext:
        lo, hi = max(0, a.ppm_to_pt(ext[0])), min(len(ppm) - 1, a.ppm_to_pt(ext[1]))
        ppm, data = ppm[lo:hi + 1], data[:, lo:hi + 1]
    noise = float(np.median(np.abs(data[0] - np.median(data[0]))) / 0.6745) or 1e-30
    return ppm, data, noise


def pick_peaks(ppm, row, noise, thr=20.0, max_peaks=120, min_sep_ppm=0.02):
    """Local maxima of the first (strongest) spectrum above ``thr`` x noise, strongest first, at least ``min_sep_ppm`` apart."""
    from scipy.ndimage import maximum_filter
    m = (row == maximum_filter(row, size=7)) & (row > thr * noise)
    idx = np.nonzero(m)[0]
    idx = idx[np.argsort(row[idx])[::-1]]
    out = []
    for k in idx:
        if all(abs(ppm[k] - ppm[j]) >= min_sep_ppm for j in out):
            out.append(int(k))
        if len(out) >= max_peaks:
            break
    return sorted(out)


def run(expdir: str, p: dict) -> dict:
    """The whole analysis: processing, peak fits and a point-by-point D map. Returns JSON-ready dict (see ``phaser`` endpoint /api/dosy/run)."""
    inf = info(expdir)
    q = {k: (float(p[k]) if p.get(k) not in (None, "") else inf[k]) for k in ("delta_ms", "bigdelta_ms", "gamma_hz_per_g", "gscale")}
    g = np.array(inf["g"])
    B = bfactor(g, q)
    ppm, data, noise = process_series(expdir, p)
    n = min(len(g), data.shape[0])
    g, B, data = g[:n], B[:n], data[:n]
    first = data[0]
    thr = float(p.get("thr", 8.0))                        # peaks: local maxima of the first spectrum above thr x noise
    w = int(p.get("wint", 3))                              # a peak is followed by the sum of 2 w + 1 points around its maximum (better signal-to-noise than one point)
    idx = [int(i) for i in pick_peaks(ppm, first, noise, thr, int(p.get("max_peaks", 120)))]
    for x in (p.get("add") or []):                         # peaks the user added by hand (their ppm), snapped to the local maximum
        i = int(np.argmin(np.abs(ppm - float(x))))
        i = max(0, i - 3) + int(np.argmax(first[max(0, i - 3):i + 4]))
        if all(abs(i - j) > 2 for j in idx):
            idx.append(i)
    idx = sorted(idx)
    peaks = []
    for k in idx:
        lo, hi = max(0, k - w), min(first.size, k + w + 1)
        I = data[:, lo:hi].sum(axis=1)
        sig = noise * np.sqrt(hi - lo)
        r = fit_decay(I, B, sigma=np.full(n, sig))
        snr0, snrl = float(first[k] / noise), float(data[-1, k] / noise)
        weak = (not r["ok"]) or (r["r2"] is not None and r["r2"] < 0.9) or (r["D_err"] is not None and r["D"] and r["D_err"] / r["D"] > 0.3)
        peaks.append(dict(ppm=float(ppm[k]), height=float(first[k]), snr=snr0, snr_last=snrl, weak=bool(weak), I=[float(x) for x in I],
                          **{kk: r[kk] for kk in ("D", "D_err", "I0", "r2", "ok")}))
    # the D map: every point above ``map_thr`` x noise of the first spectrum (5 unless the user sets it: the noise is estimated from the whole first spectrum, which broad protein signals inflate, so a higher cut leaves only the strongest small-molecule signals) outside the regions to ignore (the water, for example),
    # weighted log-linear fit (fast, vectorised). Nothing is cut relative to the tallest point: a huge solvent peak must not hide the rest of the spectrum.
    map_thr = float(p.get("map_thr") or 5.0)
    excl = [(min(float(a), float(b)), max(float(a), float(b))) for a, b in (p.get("exclude") or [])]
    above = first > map_thr * noise
    keep = above.copy()
    for lo_, hi_ in excl:
        keep &= ~((ppm >= lo_) & (ppm <= hi_))
    mk = np.nonzero(keep)[0]
    imax = int(np.argmax(first))
    pts = []
    if len(mk):
        Y = np.log(np.maximum(data[:, mk], noise * 0.5))
        W = np.maximum(data[:, mk], noise * 0.5) ** 2
        Sw, Sb, Sbb = W.sum(0), (W * B[:, None]).sum(0), (W * B[:, None] ** 2).sum(0)
        Sy, Sby = (W * Y).sum(0), (W * B[:, None] * Y).sum(0)
        den = Sw * Sbb - Sb ** 2
        slope = np.where(den > 0, (Sw * Sby - Sb * Sy) / np.where(den > 0, den, 1), 0.0)
        Dm = -slope
        sel = np.nonzero(Dm > 0)[0]
        map_info_neg = int(len(mk) - len(sel))
        step = max(1, len(sel) // 4000)
        for j in sel[::step]:
            pts.append([float(ppm[mk[j]]), float(Dm[j]), float(first[mk[j]])])
    map_info = dict(points=int(first.size), above=int(above.sum()), excluded=int((above & ~keep).sum()), used=len(pts), thr=map_thr, noise=noise,
                    exclude=[[hi_, lo_] for lo_, hi_ in excl], max_ppm=float(ppm[imax]), max_snr=float(first[imax] / noise), no_decay=locals().get("map_info_neg", 0))
    step = max(1, len(ppm) // 6000)
    return dict(ok=True, map_info=map_info, info=inf, used=q, p0=p.get("p0_used"), p1=p.get("p1_used"), noise=noise, n=int(n), g=[float(x) for x in g], B=[float(x) for x in B],
                ppm=[round(float(v), 5) for v in ppm[::step]], first=[float(v) for v in first[::step]], peaks=peaks, map=pts)


# ---------------------------------------------------------------- what is kept in the job's Pheasant NMR folder
FILE_NAME = "dosy.json"          # <job>/PheasantNMR/dosy.json: settings and results of the last run
CSV_NAME = "dosy-peaks.csv"      # <job>/PheasantNMR/dosy-peaks.csv: the table of the fitted peaks
DECAY_NAME = "dosy-decays.csv"   # <job>/PheasantNMR/dosy-decays.csv: the intensity of every peak at every gradient, with g, g^2 and B


def decays_csv(res: dict) -> str:
    """The raw decays as text: one row per gradient (index, g in the unit of the list, g^2, B = the exponent factor of the equation in s/m2) and one
    column per peak with its intensity (the column name is the ppm of the peak); the fitted D of each peak is in the first comment line."""
    g, B, pk = res["g"], res["B"], res["peaks"]
    lines = ["# peak ppm: " + ", ".join("%.3f" % p["ppm"] for p in pk),
             "# D (m2/s):  " + ", ".join(("%.4e" % p["D"]) if p.get("ok") else "-" for p in pk),
             "index,g,g2,B_s_m2," + ",".join("I_%.3f" % p["ppm"] for p in pk)]
    for k in range(len(g)):
        lines.append(",".join([str(k + 1), "%.4f" % g[k], "%.4f" % (g[k] ** 2), "%.6e" % B[k]] + ["%.6e" % p["I"][k] for p in pk]))
    return "\n".join(lines) + "\n"


def saved_path(expdir: str) -> str:
    from . import paths
    return os.path.join(paths.out_dir(expdir), FILE_NAME)


def save(expdir: str, settings: dict, res: dict) -> str:
    """Write the settings that were used and the results next to the other files of the job; returns the path of ``dosy.json``."""
    import datetime
    import json
    from . import __version__
    fn = saved_path(expdir)
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    doc = dict(pheasant=__version__, written=datetime.datetime.now().isoformat(timespec="seconds"), job=os.path.basename(os.path.normpath(expdir)),
               settings=settings, result=res)
    tmp = fn + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(doc, fh)
    os.replace(tmp, fn)
    with open(os.path.join(os.path.dirname(fn), DECAY_NAME), "w") as fh:
        fh.write(decays_csv(res))
    with open(os.path.join(os.path.dirname(fn), CSV_NAME), "w") as fh:
        fh.write("peak,ppm,log10_D_m2_s,D_m2_s,D_err_m2_s,I0,r2,height\n")
        for i, pk in enumerate(res["peaks"]):
            ok = pk.get("ok")
            fh.write(",".join([str(i + 1), "%.4f" % pk["ppm"], ("%.3f" % np.log10(pk["D"])) if ok else "", ("%.4e" % pk["D"]) if ok else "",
                               ("%.2e" % pk["D_err"]) if pk.get("D_err") else "", ("%.4e" % pk["I0"]) if pk.get("I0") is not None else "",
                               ("%.5f" % pk["r2"]) if pk.get("r2") is not None else "", "%.3e" % pk["height"]]) + "\n")
    return fn


def load_saved(expdir: str):
    import json
    try:
        return json.load(open(saved_path(expdir)))
    except (OSError, ValueError):
        return None
