"""Check whether the axes of a processed 3D agree with the two base root sets, the 15N-HSQC and the 13C-HSQC.

A Bruker 3D can be off although its phases are fine: a mirrored 15N axis (e.g. hncacbgpwg3d), or an indirect 1H axis moved by a quarter of its spectral width (e.g. hccconhgp3d2,
hcchdigp3d: the pulse program advances the phase by -90 degrees per t1 increment, which moves the frequencies by -SW/4; TopSpin needs SR for it). The calibration against the HSQC
shifts an axis by a small offset only, so neither error can be found there.

Every indirect axis of the cube is tried as processed, mirrored about the middle of its window, and moved by +-SW/4 and SW/2 (folded into the window), and the peaks of the cube
are compared with the HSQC peaks:
  * the hetero axis of the directly detected 1H (15N of an amide 3D, 13C of a 13C-HSQC-based 3D): (1H, X) pairs against the HSQC of that nucleus;
  * an indirect 1H of a 13C-HSQC-based 3D: (1H, 13C of the same peak) against the 13C-HSQC (diagonal and same-carbon peaks);
  * any other axis: its values against the HSQC values of that nucleus (weaker; decides only with a clear margin).
A change is made only when it gives at least MARGIN[0] times the matches of the axis as processed and MARGIN[1] more; otherwise the axis is left as it is.
The phase advance of the pulse program (``ramp_shifts``) is reported beside the result. Fixes are written to PheasantNMR/axis_fix.json of the job and applied to the saved cube
(``apply``); ``apply_saved`` applies them again after any later processing of the job.
"""
from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional

import numpy as np

TOL = {"1H": 0.035, "15N": 0.3, "13C": 0.4}
TOL_1D = {"1H": 0.01, "13C": 0.15, "15N": 0.15}
SHIFTS = (0.0, 0.25, -0.25, 0.5)                 # of the spectral width of the axis
MARGIN = (1.5, 30)
FIX_FILE = "axis_fix.json"


def _window(ax):
    s = ax.ppm_scale()
    sw = abs(s[0] - s[-1]) * len(s) / max(1, len(s) - 1)
    return 0.5 * (s[0] + s[-1]), sw


def _fold(x, c, sw):
    lo = c - sw / 2.0
    return lo + np.mod(x - lo, sw)


def hsqc_peaks(spec, top: int = 400) -> Optional[np.ndarray]:
    """(1H, X) of the strongest local maxima (either sign) of a processed 2D HSQC; None if it has fewer than 20"""
    from scipy.ndimage import maximum_filter
    D = np.abs(np.asarray(spec.data, np.float64))
    noise = float(np.median(D)) / 0.6745 or 1.0
    loc = (D == maximum_filter(D, size=5)) & (D > 12 * noise)
    iy, ix = np.where(loc)
    if len(iy) < 20:
        return None
    o = np.argsort(-D[iy, ix])[:top]
    s0, s1 = spec.axes[0].ppm_scale(), spec.axes[1].ppm_scale()
    return np.c_[s1[ix[o]], s0[iy[o]]]


def cube_peaks(cube, top: int = 800) -> np.ndarray:
    """the strongest local maxima (either sign) of a cube, ppm in the order of its axes"""
    from scipy.ndimage import maximum_filter
    D = np.abs(np.asarray(cube.data, np.float32))
    noise = float(np.median(D)) / 0.6745 or 1.0
    loc = (D == maximum_filter(D, size=(3, 3, 5))) & (D > 10 * noise)
    idx = np.argwhere(loc)
    o = np.argsort(-D[loc])[:top]
    idx = idx[o]
    sc = [a.ppm_scale() for a in cube.axes]
    return np.stack([sc[k][idx[:, k]] for k in range(3)], 1) if len(idx) else np.zeros((0, 3))


def ramp_shifts(expdir: str) -> Dict[str, float]:
    """phase advances of +-90 degrees per increment in the pulse program -> the expected move of that axis as a fraction of its spectral width
    ({"f1": -0.25}: t1loop * -90; t1 = the first indirect dimension, F1 of a 3D); 180 degrees (States-TPPI) needs nothing"""
    out = {}
    for f in ("pulseprogram", "pulseprogram.precomp"):
        p = os.path.join(expdir, f)
        if not os.path.isfile(p):
            continue
        for line in open(p, errors="replace"):
            if line.lstrip().startswith(";"):
                continue
            for t, v in re.findall(r"t([12])loop\s*\*\s*(-?\d+)", line):
                if abs(int(v)) == 90:
                    out["f" + t] = 0.25 * (1 if int(v) > 0 else -1)
        if out:
            break
    return out


def _count2d(H, X, ref, tx):
    if ref is None or not len(H):
        return 0
    return int(sum(np.any((np.abs(ref[:, 0] - h) < TOL["1H"]) & (np.abs(ref[:, 1] - x) < tx)) for h, x in zip(H, X)))


def _count1d(V, refv, tol):
    if refv is None or not len(V) or not len(refv):
        return 0
    return int(np.sum(np.min(np.abs(V[:, None] - refv[None, :]), 1) < tol))


def check(cube, n15: Optional[np.ndarray], c13: Optional[np.ndarray], expdir: Optional[str] = None, peaks: Optional[np.ndarray] = None) -> dict:
    """the decision for every indirect axis of ``cube`` (axes in data order; the last one is the detected 1H): dict(axes=[dict(axis f1 | f2, nucleus, test, counts,
    mirror, shift (fraction of SW), shift_ppm, verdict ok | fixed | poor | unknown, expected)], fixes=[...], text)"""
    labels = [a.label for a in cube.axes]
    if labels[-1] != "1H" or len(labels) != 3:
        return dict(axes=[], fixes=[], text="not a 1H-detected 3D: not checked")
    pk = cube_peaks(cube) if peaks is None else peaks
    if len(pk) < 30:
        return dict(axes=[], fixes=[], text="too few peaks in the cube: not checked")
    ramps = ramp_shifts(expdir) if expdir else {}
    done_before = set()
    if expdir:
        try:
            from . import paths
            done_before = {f.get("f") for f in json.load(open(os.path.join(paths.out_dir(expdir), FIX_FILE))).get("fixes") or []}
        except (OSError, ValueError, ImportError):
            pass
    Hd = pk[:, 2]
    amide = "15N" in labels[:2]
    root = labels.index("15N") if amide else (labels.index("13C") if "13C" in labels[:2] else None)
    if not amide and labels[:2].count("13C") == 2:              # two 13C axes: the root is the one whose (1H, 13C) pairs match the 13C-HSQC better
        root = max((0, 1), key=lambda k: _count2d(Hd, pk[:, k], c13, TOL["13C"]))
    order = [root] + [k for k in (0, 1) if k != root] if root is not None else [0, 1]
    vals = pk.copy()
    axes, fixes = [], []
    for k in order:
        weak = False                                                 # the 1D test (values against the HSQC values): weak
        nuc, (c, sw) = labels[k], _window(cube.axes[k])
        ref = n15 if nuc == "15N" else c13
        if k == root:
            test = "(1H, %s) against the %s-HSQC" % (nuc, "15N" if nuc == "15N" else "13C")
            f = lambda x: _count2d(Hd, x, ref, TOL[nuc])
        elif nuc == "1H" and root is not None and labels[root] == "13C":
            test = "(this 1H, 13C) against the 13C-HSQC"
            f = lambda x, r=root: _count2d(x, vals[:, r], c13, TOL["13C"])
        else:
            weak = True
            refv = None if c13 is None else (c13[:, 0] if nuc == "1H" else c13[:, 1] if nuc == "13C" else None)
            if nuc == "15N" and n15 is not None:
                refv = n15[:, 1]
            test = "%s values against the %s-HSQC" % (nuc, "15N" if nuc == "15N" else "13C")
            f = lambda x, rv=refv, t=TOL_1D.get(nuc, 0.15): _count1d(x, rv, t)
        if nuc == "13C" and c > 150:                             # carbonyl window (HNCO, HN(CA)CO): no protonated carbon, nothing in the 13C-HSQC to compare with
            axes.append(dict(axis="f%d" % (k + 1), nucleus=nuc, test="carbonyl", verdict="unknown", expected=ramps.get("f%d" % (k + 1)), text="carbonyl axis, not in the 13C-HSQC: not checked"))
            continue
        if ref is None and k == root:
            axes.append(dict(axis="f%d" % (k + 1), nucleus=nuc, test=test, verdict="unknown", expected=ramps.get("f%d" % (k + 1)), text="no %s-HSQC" % nuc))
            continue
        res = {}
        for m in (False, True):
            base = (2 * c - pk[:, k]) if m else pk[:, k]
            for s in SHIFTS:
                res[(m, s)] = f(_fold(base + s * sw, c, sw))
        c0 = res[(False, 0.0)]
        (bm, bs), cb = max(res.items(), key=lambda kv: (kv[1], -abs(kv[0][1]), not kv[0][0]))
        change = (bm, bs) != (False, 0.0) and cb >= max(MARGIN[0] * c0, c0 + MARGIN[1])
        if change and weak:                                      # (a lab CBCA(CO)NH: 13C moved by -16.5 ppm, 705 against 364 values; the HNCA carbons showed the original right): the 1D
            ex = ramps.get("f%d" % (k + 1))                      # test has no pairs, a dense 13C-HSQC matches any shifted axis; it moves an axis only where the pulse program says so
            pp = any(os.path.isfile(os.path.join(expdir or "", f)) for f in ("pulseprogram", "pulseprogram.precomp"))
            change = (not bm and ex is not None and abs(bs - ex) < 1e-6) if pp else cb >= max(3.0 * c0, c0 + 2 * MARGIN[1])
        a = dict(axis="f%d" % (k + 1), nucleus=nuc, test=test, counts={"%s%+.2f" % ("mirror " if m else "", s): n for (m, s), n in res.items()},
                 matched_as_processed=c0, expected=ramps.get("f%d" % (k + 1)))
        a["matched_mirrored"] = res[(True, 0.0)]
        if change:
            a.update(verdict="fixed", mirror=bool(bm), shift=float(bs), shift_ppm=round(float(bs * sw), 4), matched=cb)
            fixes.append(dict(axis=k, f=a["axis"], nucleus=nuc, mirror=bool(bm), shift_ppm=a["shift_ppm"], center=float(c)))
            base = (2 * c - pk[:, k]) if bm else pk[:, k]
            vals[:, k] = _fold(base + bs * sw, c, sw)
        else:
            a.update(verdict="ok" if c0 >= 20 else "poor", mirror=False, shift=0.0, shift_ppm=0.0, matched=c0)
        axes.append(a)
    txt = []
    for a in axes:
        e = a.get("expected")
        pp = (" (the pulse program moves it by %+.2f SW%s)" % (e, ", confirmed" if a.get("verdict") == "fixed" and abs(a.get("shift", 0) - e) < 1e-6 else "")) if e else ""
        if a["verdict"] == "fixed":
            txt.append("%s %s: %s%s, %d instead of %d matches%s" % (a["axis"], a["nucleus"], "mirrored" if a["mirror"] else "",
                                                                   (" and " if a["mirror"] and a["shift"] else "") + ("moved by %+.3f ppm (%+.2f SW)" % (a["shift_ppm"], a["shift"]) if a["shift"] else ""),
                                                                   a["matched"], a["matched_as_processed"], pp))
        elif a["verdict"] == "poor":
            txt.append("%s %s: few matches (%d) in every orientation%s" % (a["axis"], a["nucleus"], a.get("matched", 0), pp))
        elif a["verdict"] == "unknown":
            txt.append("%s %s: %s%s" % (a["axis"], a["nucleus"], a.get("text", "not checked"), pp))
        elif a["axis"] in done_before:
            txt.append("%s %s: corrected earlier (axis_fix.json), agrees with the HSQC now" % (a["axis"], a["nucleus"]))
        elif e:
            txt.append("%s %s: as processed%s" % (a["axis"], a["nucleus"], pp + " - not seen in the data"))
    return dict(axes=axes, fixes=fixes, text="; ".join(txt) or "every axis as processed")


def _apply(cube, fixes: List[dict]):
    from .core import Spectrum
    data = np.asarray(cube.data)
    axes = [a.copy() for a in cube.axes]
    for fx in fixes:
        k = int(fx["axis"])
        if fx.get("mirror"):
            data = np.flip(data, axis=k)                         # the window is symmetric about its middle: reversing the points mirrors about it
        if fx.get("shift_ppm"):                                  # SR: the axis is relabelled, the points stay (the window moves with it)
            d = float(fx["shift_ppm"])
            axes[k] = axes[k].copy(car_ppm=float(axes[k].car_ppm) + d, hi_ppm=float(axes[k].hi_ppm) + d)
    return Spectrum(np.ascontiguousarray(data), axes, dict(cube.meta))


def save_fixes(expdir: str, result: dict) -> Optional[str]:
    from . import paths
    if not result.get("fixes"):
        return None
    p = os.path.join(paths.out_dir(expdir), FIX_FILE)
    json.dump(dict(format="pheasant-axis-fix", version=1, fixes=result["fixes"], text=result["text"], axes=result["axes"]), open(p, "w"), indent=1)
    return p


def apply_saved(cube, expdir: str):
    """the fixes of PheasantNMR/axis_fix.json (if any) applied to a freshly processed cube of the job"""
    from . import paths
    p = os.path.join(paths.out_dir(expdir), FIX_FILE)
    if not os.path.isfile(p):
        return cube
    try:
        fx = json.load(open(p)).get("fixes") or []
    except (OSError, ValueError):
        return cube
    if not fx:
        return cube
    c = _apply(cube, fx)
    c.meta["axis_fix"] = fx
    return c


def apply(ucsf_path: str, expdir: str, result: dict) -> bool:
    """write the fixes of ``result`` into the saved cube and into PheasantNMR/axis_fix.json; True if the cube was changed"""
    from .ucsf import read_ucsf, write_ucsf
    if not result.get("fixes"):
        return False
    cube = read_ucsf(ucsf_path)
    if cube.meta.get("axis_fix"):
        return False
    save_fixes(expdir, result)
    c = _apply(cube, result["fixes"])
    write_ucsf(ucsf_path, c, comment="axis fix: " + result["text"][:60], order=list(range(np.asarray(c.data).ndim)))     # the axes in the order read (as autoProcess writes them)
    return True
