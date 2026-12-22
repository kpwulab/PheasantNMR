"""Offline check of pheasant_nmr.orient.detect_flip.

(1) Sensitivity: deliberately mirror each data set (negate the sine rows) and require
    that the detector then suggests a flip.
(2) Ground truth: compare Pheasant NMR's default orientation with TopSpin's own processed
    2D spectrum (pdata/1/2rr). TopSpin data are used ONLY here, never by the tool.
"""
import os, sys
import numpy as np
from scipy.ndimage import maximum_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pheasant_nmr as w
from pheasant_nmr.bruker import read_jcamp
from pheasant_nmr.orient import detect_flip, hypercomplex_magnitude

BASE = os.path.join(ROOT, "data", "dataset-A1")


def topspin_peaks(exp, k=12):
    pd = os.path.join(BASE, exp, "pdata", "1")
    p2, p1 = read_jcamp(os.path.join(pd, "procs")), read_jcamp(os.path.join(pd, "proc2s"))
    dt = "<i4" if int(p2.get("BYTORDP", 0)) == 0 else ">i4"
    raw = np.fromfile(os.path.join(pd, "2rr"), dt).astype(float)
    s1, s2, x1, x2 = int(p1["SI"]), int(p2["SI"]), int(p1["XDIM"]), int(p2["XDIM"])
    d = raw.reshape(s1 // x1, s2 // x2, x1, x2).transpose(0, 2, 1, 3).reshape(s1, s2)
    a1 = p1["OFFSET"] - np.arange(s1) * (p1["SW_p"] / p1["SF"] / s1)
    a2 = p2["OFFSET"] - np.arange(s2) * (p2["SW_p"] / p2["SF"] / s2)
    m = (d == maximum_filter(d, size=9)) & (d > 0.1 * d.max())
    idx = np.argwhere(m)
    o = np.argsort(d[m])[::-1][:k]
    return [(a1[idx[i][0]], a2[idx[i][1]]) for i in o]


def our_peaks(spec, k=60):
    mag, ax2, hi1, dppm1 = hypercomplex_magnitude(spec)
    lo, hi = 0, ax2.ppm_to_pt(5.5)
    m = mag[:, lo:hi + 1]
    pk = (m == maximum_filter(m, size=5)) & (m > 10 * np.median(m))
    idx = np.argwhere(pk)
    o = np.argsort(m[pk])[::-1][:k]
    return [(hi1 - idx[i][0] * dppm1, ax2.hi_ppm - (lo + idx[i][1]) * ax2.dppm) for i in o]


def matches(ts, ours):
    return sum(any(abs(a - x) < 0.5 and abs(b - y) < 0.06 for x, y in ours) for a, b in ts)


def main():
    exps = [e for e in ["11"] + [str(i) for i in range(21, 31)] if os.path.isdir(os.path.join(BASE, e))]
    bad = 0
    print(f"{'exp':>4} {'suggest(as is)':>16} {'score':>7} {'suggest(mirrored)':>18} {'score':>7} {'TopSpin match as-is':>20}")
    for e in exps:
        spec = w.read_bruker(os.path.join(BASE, e))
        r = detect_flip(spec)
        mir = spec.copy(); mir.data[:, 1, :] *= -1
        rm = detect_flip(mir)
        ts = topspin_peaks(e)
        ok_ts = matches(ts, our_peaks(spec)); ok_ts_m = matches(ts, our_peaks(mir))
        flag = "" if (not r["flip"] and rm["flip"] and ok_ts > ok_ts_m) else "   <-- CHECK"
        bad += bool(flag)
        print(f"{e:>4} {('FLIP' if r['flip'] else 'keep')+' '+r['confidence']:>16} {r['score']:7.1f} "
              f"{('FLIP' if rm['flip'] else 'keep')+' '+rm['confidence']:>18} {rm['score']:7.1f} "
              f"{ok_ts:>10}/12 (mirrored {ok_ts_m}/12){flag}")
    print("all consistent" if not bad else f"{bad} data set(s) need a look")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
