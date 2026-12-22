"""The standard 2D processing recipe (the nmrproc.com of a phase-sensitive HSQC),
split into stages so the phasing GUI can stop after each Fourier transform."""
from __future__ import annotations

import json
from . import funcs as f
from .bruker import read_bruker

DEFAULTS = dict(
    sp=dict(off=0.5, end=1.0, pow=1.0, c=0.5),   # window of the direct dimension (and of the indirect one unless sp_ind is set): a cosine bell; ``type`` names another one (funcs.WINDOWS: sp, em, gm, gmb, tm, tri, none)
    sp_ind=None,           # window of the indirect dimension (same keys as sp); None = the same as sp
    p0=0.0, p1=0.0,        # direct dimension phase (degrees; NMRPipe convention)
    p0_2=0.0, p1_2=0.0,    # indirect dimension phase
    ext=None,              # direct-dimension region [hi, lo] ppm to keep (None = keep all)
    poly=dict(direct=False, indirect=False, order=4),   # POLY baseline correction, done on the finished spectrum
    zf=dict(direct=2, indirect=2),   # zero-fill: size = next power of 2 >= factor x acquired points
    lp=dict(on=False, order=8, pred=0, fb=True),   # linear prediction of the indirect dimension (pred 0 = double)
    display=dict(thr=8.0, fac=1.6, pos=True, neg=True,   # 2D view: lowest contour (x noise), level spacing, signs
                 x_hi=None, x_lo=None, y_hi=None, y_lo=None),   # zoom window in ppm (None = whole spectrum)
    ref=dict(on=False, temp=None, water_obs=None, water_ref=None),   # ppm referencing from water + temperature (reference.py)
    sol=dict(on=False, fl=16, shape=2),   # time-domain solvent suppression of the direct dimension
    ipap=dict(k=1.0, d0=-90.0, d0_2=90.0),   # IPAP: AP scale, and AP phase offsets (degrees) relative to IP in F2 / F1
    oned=dict(win=1, lb=0.3, off=0.5, end=1.0, pow=2.0),   # 1D window: win 1 = exponential (lb Hz), 2 = sine bell (off, end, pow)
    series=dict(n=1, layout=1),   # a stack of n 2D planes in one ser (pseudo-3D / interleaved): layout 1 = one after the other, 2 = interleaved
    ist=dict(itr=500, gamma=0.99),   # NUS 2D: iterations and threshold decay of the IST reconstruction (nus.py); not used by other experiments
    noe=dict(sat="auto"),   # interleaved hetNOE: which recorded FID class is saturated: auto (from the data) | even | odd
    calibration=dict(offsets=dict(f1=0.0, f2=0.0, f3=0.0), decisions=dict(f1="pending", f2="pending", f3="pending"),
                     units=dict(f1="ppm", f2="ppm", f3="ppm")),   # confirmed ppm offsets of the axes (calibration.py); 2D: f1 indirect, f2 direct
    flip=False,            # mirror the indirect dimension (negate the sine rows); see orient.py
)


def ind_window(p: dict) -> dict:
    """The window of the indirect dimension: ``sp_ind`` if it is set, else the one of the direct dimension."""
    return p.get("sp_ind") or p["sp"]


def merged(params=None) -> dict:
    p = json.loads(json.dumps(DEFAULTS))
    for k, v in (params or {}).items():
        if k == "sp_ind":                      # the window of the indirect dimension, when it is not the one of the direct dimension
            p[k] = dict(v) if isinstance(v, dict) and v else None
        elif k in ("sp", "poly", "lp", "display", "zf", "ref", "sol", "ipap", "oned", "series", "noe", "ist") and isinstance(v, dict):
            p[k].update(v)
        else:
            p[k] = v
    return p


def _calibrated(spec, p):
    """Add the confirmed axis offsets (F1 indirect, F2 direct); the data stay as they are. A plane of a 3D has its own offsets (threed.py)."""
    if spec.meta.get("gd_phase"):
        return spec
    from .calibration import normalize, shifted
    off = normalize(p.get("calibration"))["offsets"]
    return shifted(spec, [off["f1"], off["f2"]]) if off["f1"] or off["f2"] else spec


def direct_ft(spec, params):
    """Window, zero-fill and FT the direct dimension (complex result)."""
    from .reference import apply_ref
    p = merged(params)
    spec = apply_ref(spec, p)
    spec = _calibrated(spec, p)
    if p["flip"]:
        spec = spec.copy()
        spec.data[:, 1, :] *= -1
    if p["sol"]["on"]:
        spec = f.sol(spec, p["sol"]["fl"], p["sol"]["shape"])
    s = f.ft(f.zf(f.apod(spec, **p["sp"]), factor=p["zf"]["direct"]))
    if spec.meta.get("gd_phase") and spec.x.grpdly:        # a plane of a 3D: the group delay is left in the FID and removed by phase (threed.py)
        from .threed import GD_SIGN
        s = f.ps(s, 0.0, GD_SIGN * 360.0 * spec.x.grpdly)
    if spec.meta.get("nus2d"):                              # a non-uniformly sampled 2D: the missing t1 increments (nus.py)
        from .nus import reconstruct_2d
        s = reconstruct_2d(s, p["ist"])
    return s


def indirect_ft(spec_f2, params):
    """Phase/extract the direct dimension, transpose, then window/zero-fill/FT
    the indirect dimension (complex result, indirect dimension is X)."""
    p = merged(params)
    s = f.ps(spec_f2, p["p0"], p["p1"], di=True)
    if p["ext"]:
        s = f.ext(s, p["ext"][0], p["ext"][1])
    s = f.tp(s)
    if p["lp"]["on"]:
        s = f.lp(s, p["lp"]["pred"], p["lp"]["order"], p["lp"]["fb"])
    return f.ft(f.zf(f.apod(s, **ind_window(p)), factor=p["zf"]["indirect"]))


def indirect_ft_parts(spec_f2, params):
    """The indirect-FT'd data split into the F2-real and F2-imaginary parts (A, B), with no phase,
    POLY or LP applied: final spectrum = Re[(A cos(phi2) - B sin(phi2)) exp(i phi1)] for any
    phases, which lets the browser re-phase a picked slice instantly (exact up to POLY/LP)."""
    import numpy as np
    from .core import Spectrum
    p = merged(params)

    def part(d):
        t = f.tp(Spectrum(np.ascontiguousarray(d), [a.copy() for a in spec_f2.axes]))
        return f.ft(f.zf(f.apod(t, **ind_window(p)), factor=p["zf"]["indirect"]))
    return part(spec_f2.data.real), part(spec_f2.data.imag)


def finish(spec_f1, params):
    """Phase the indirect dimension and do the POLY baseline of the direct and then the indirect dimension on the FINISHED spectrum."""
    p = merged(params)
    s = f.ps(spec_f1, p["p0_2"], p["p1_2"], di=True)
    if p["poly"]["direct"]:
        s = f.tp(f.poly(f.tp(s), p["poly"]["order"]))
    if p["poly"]["indirect"]:
        s = f.poly(s, p["poly"]["order"])
    return s


def direct_ft_1d(spec, params):
    """1D: referencing, solvent suppression, window (exponential or sine bell), zero-fill and FT (complex, unphased)."""
    from .reference import apply_ref
    p = merged(params)
    spec = apply_ref(spec, p)
    if p["sol"]["on"]:
        spec = f.sol(spec, p["sol"]["fl"], p["sol"]["shape"])
    w = p["oned"]
    if w.get("type"):                              # any window function: oned = dict(type="gm", g1=..., ...); the first point is halved unless c is given
        spec = f.apod(spec, **{"c": 0.5, **w})
    else:
        spec = f.em(spec, w["lb"], 0.5) if int(w["win"]) == 1 else f.sp(spec, w["off"], w["end"], w["pow"], 0.5)
    return f.ft(f.zf(spec, factor=p["zf"]["direct"]))


def finish_1d(spec_f, params, with_baseline=True):
    """Phase (real part), baseline (POLY, direct) and extract region of a 1D spectrum from ``direct_ft_1d``."""
    p = merged(params)
    s = f.ps(spec_f, p["p0"], p["p1"], di=True)
    if with_baseline and p["poly"]["direct"]:
        s = f.poly(s, p["poly"]["order"])
    if p["ext"]:
        s = f.ext(s, p["ext"][0], p["ext"][1])
    return s


def write_1d_text(out, r, expdir):
    """Write a processed 1D spectrum ``r`` (``process_1d``) as text: a header and the columns ppm, intensity."""
    import os
    from . import __version__
    ppm = r.x.ppm_scale()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as fh:
        fh.write(f"# Pheasant NMR 1D spectrum of {expdir}\n# {r.x.label}  SF {r.x.obs_mhz:.6f} MHz  carrier {r.x.car_ppm:.4f} ppm  Pheasant NMR {__version__}\n# ppm\tintensity\n")
        fh.write("\n".join(f"{a:.5f}\t{b:.6g}" for a, b in zip(ppm, r.data)) + "\n")
    return len(ppm)


def process_1d(spec, params=None):
    return finish_1d(direct_ft_1d(spec, params), params)


def process_spec(spec, params=None):
    return finish(indirect_ft(direct_ft(spec, params), params), params)


def process(expdir: str, params=None):
    """Process an experiment (for IPAP data: the in-phase spectrum; see ``process_ipap``)."""
    return process_spec(read_bruker(expdir), params)


def ipap_label(ip, s1, s2):
    """Name the two combined spectra by where their peaks sit in the indirect dimension:
    returns (upfield, downfield) = (lower, higher mean ppm of the strongest points)."""
    import numpy as np
    ppm = ip.axes[-1].ppm_scale()

    def com(s):
        d = s.data
        idx = np.argsort(d.ravel())[::-1][:3000]
        w = d.ravel()[idx].clip(min=0)
        return float((ppm[np.unravel_index(idx, d.shape)[-1]] * w).sum() / (w.sum() or 1))
    return (s1, s2) if com(s1) <= com(s2) else (s2, s1)


def process_planes(expdir: str, params=None):
    """Process every plane of a stack (``series.n`` planes, ``series.layout``) with the same parameters. Returns [(name, Spectrum)], names p01, p02 ..."""
    p = merged(params)
    n, lay = int(p["series"]["n"]), int(p["series"]["layout"])
    return [(f"p{k + 1:02d}", process_spec(read_bruker(expdir, plane=k, nplanes=n, layout=lay), p)) for k in range(n)]


def guess_sat_class(expdir: str, params=None) -> dict:
    """Which recorded FID class of an interleaved hetNOE experiment is the saturated one?

    The saturated spectrum has the lower amide peaks (1H-15N NOE < 1 for backbone amides at the usual fields), so the class whose
    strong peaks are lower for most peaks is the saturated one. Peak heights are phase-independent magnitudes; the peaks are
    picked on the higher of the two spectra (not on one class, which would bias the ratio). With too little evidence the
    empirical default of the Bruker ``hsqcnoef3gpsi`` data of this lab is used (even FIDs = reference, in 8 of 8 sessions).
    Returns dict(sat, basis, frac, ratio, peaks, confidence)."""
    import numpy as np
    from scipy.ndimage import maximum_filter
    from .orient import hypercomplex_magnitude
    p = merged(params)
    me = hypercomplex_magnitude(read_bruker(expdir, part="noe"), p)[0]          # recorded-even FIDs
    mo = hypercomplex_magnitude(read_bruker(expdir, part="ref"), p)[0]          # recorded-odd FIDs
    top = np.maximum(me, mo)
    noise = float(np.median(top) / 0.6745) or 1e-30
    pk = (top == maximum_filter(top, size=5)) & (top > 30 * noise)
    n = int(pk.sum())
    if n < 8:
        return dict(sat="odd", basis="prior", frac=None, ratio=None, peaks=n, confidence="none")
    r = me[pk] / np.maximum(mo[pk], 1e-30)
    frac = float(np.mean(r > 1.0))                 # share of peaks that are higher in the even class
    margin = abs(frac - 0.5) * 2
    conf = "clear" if margin >= 0.6 else "probable" if margin >= 0.3 else "uncertain"
    if conf == "uncertain":
        return dict(sat="odd", basis="prior", frac=frac, ratio=float(np.median(r)), peaks=n, confidence=conf)
    return dict(sat="odd" if frac > 0.5 else "even", basis="data", frac=frac, ratio=float(np.median(r)), peaks=n, confidence=conf)


def process_noe(expdir: str, params=None):
    """Interleaved heteronuclear NOE: process the two recorded FID classes with the same parameters and decide which one is the
    saturated (NOE) spectrum: ``params["noe"]["sat"]`` = "even" / "odd" (set by the user) or "auto" (``guess_sat_class``).
    Returns dict(noe, ref, ratio, swapped, peaks, sat, basis, frac, confidence): ``ratio`` is the median NOE / reference
    peak-height ratio, ``swapped`` is True when the odd FIDs are the saturated ones (the old assumption was even)."""
    import numpy as np
    from scipy.ndimage import maximum_filter
    p = merged(params)
    a = process_spec(read_bruker(expdir, part="noe"), p)        # recorded-even FIDs
    b = process_spec(read_bruker(expdir, part="ref"), p)        # recorded-odd FIDs
    want = str(p["noe"]["sat"]).lower()
    if want in ("even", "odd"):
        g = dict(sat=want, basis="user", frac=None, ratio=None, peaks=0, confidence="set by the user")
    else:
        g = guess_sat_class(expdir, p)
    noe, ref = (a, b) if g["sat"] == "even" else (b, a)
    d = ref.data
    noise = float(np.median(np.abs(d)) / 0.6745) or 1e-30
    pk = (d == maximum_filter(d, size=5)) & (d > 30 * noise) & (np.abs(noe.data) > 10 * noise)
    r = float(np.median(noe.data[pk] / d[pk])) if pk.sum() >= 5 else None
    return dict(noe=noe, ref=ref, ratio=r, swapped=g["sat"] == "odd", peaks=int(pk.sum()), sat=g["sat"], basis=g["basis"],
                frac=g["frac"], confidence=g["confidence"], mag_ratio=g["ratio"])


def process_ipap(expdir: str, params=None):
    """IPAP: process the in-phase (IP) and anti-phase (AP) parts and combine them. The AP part uses the IP
    phases plus the offsets ``ipap.d0`` (F2) and ``ipap.d0_2`` (F1) -- an AP spectrum is 90 degrees away from
    IP in both dimensions -- and the combinations IP +- k*AP each hold one component of the 1J(NH) doublet.
    Returns dict(ip, ap, up, down) of Spectrum (up = the component at lower 15N ppm)."""
    p = merged(params)
    ip = process_spec(read_bruker(expdir, ipap="ip"), p)
    pa = merged(p)
    pa["p0"] = p["p0"] + p["ipap"]["d0"]
    pa["p0_2"] = p["p0_2"] + p["ipap"]["d0_2"]
    ap = process_spec(read_bruker(expdir, ipap="ap"), pa)
    k = p["ipap"]["k"]
    s1, s2 = ip.copy(), ip.copy()
    s1.data = ip.data + k * ap.data
    s2.data = ip.data - k * ap.data
    up, down = ipap_label(ip, s1, s2)
    return dict(ip=ip, ap=ap, up=up, down=down)
