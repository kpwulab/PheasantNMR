"""4D analysis against a 3D NOESY.

* ``load3d(path)``: a processed 3D NOESY of any folder (its PheasantNMR UCSF): the detected 1H, its heavy atom and the indirect (partner) 1H are found by the axis labels.
* ``align(expdir, path3d)``: the offsets between the detected group of the 4D (F3 heavy atom, F4 1H) and the 3D (its diagonal peaks, or its strongest strip maxima), and between the
  partner 1H of the 4D (F2) and the indirect 1H of the 3D, by grid search of the matched count; fields and referencing may differ (a 600 MHz 4D against an 850 MHz 3D).
* ``cross_check(expdir, path3d)``: every peak of the last 4D picking looked up in the 3D strip of its detected group at its partner 1H: confirmed (a 3D signal above ``snr``
  x the noise of the strip, within the 4D 1H grid) or 4D-only; the share confirmed by S/N class. A real NOE of the 4D is normally seen in the 3D of the same detected group.
* ``strip_plane(expdir, path3d, x, h)``: for a detected group: the 1D slice and the 2D strip of the 3D and the source plane (F1 x F2) of the 4D, on the same partner 1H axis.
"""
from __future__ import annotations

import glob
import os
from typing import Dict, Optional

import numpy as np

_C3: Dict[str, tuple] = {}


def _mad(x) -> float:
    x = np.asarray(x, np.float64).ravel()
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) or 1e-12


def load3d(path: str):
    """(data, axes, roles) of the processed 3D NOESY in ``path`` (or the UCSF file itself); roles = dict(hdet, heavy, hind) axis indices"""
    path = os.path.abspath(path)
    if path in _C3:
        return _C3[path]
    f = path if path.endswith(".ucsf") else (sorted(glob.glob(os.path.join(path, "PheasantNMR", "*3D*.ucsf"))) or sorted(glob.glob(os.path.join(path, "PheasantNMR", "*.ucsf"))) or [None])[0]
    if not f or not os.path.isfile(f):
        raise ValueError("no processed 3D spectrum (PheasantNMR/*.ucsf) in %s" % path)
    from ..ucsf import read_ucsf
    s = read_ucsf(f)
    if s.data.ndim != 3:
        raise ValueError("%s is not a 3D spectrum" % f)
    labs = [a.label for a in s.axes]
    heavy = [i for i, l in enumerate(labs) if l in ("15N", "13C")]
    hs = [i for i, l in enumerate(labs) if l == "1H"]
    if len(heavy) != 1 or len(hs) != 2:
        raise ValueError("%s: a 1H / heavy atom / 1H NOESY is needed (axes %s)" % (f, labs))
    hdet = max(hs, key=lambda i: s.axes[i].n)                              # the detected 1H has the most points
    roles = dict(hdet=hdet, heavy=heavy[0], hind=[i for i in hs if i != hdet][0], file=f, labels=labs)
    _C3.clear()
    _C3[path] = (s.data, s.axes, roles)
    return _C3[path]


def _ppm(ax, i):
    return ax.hi_ppm - np.asarray(i, float) * ax.dppm if hasattr(ax, "hi_ppm") else None


def _idx(ax, p) -> int:
    return int(np.clip(round((ax.hi_ppm - p) / ax.dppm), 0, ax.n - 1))


def _strip(data, axes, roles, x: float, h: float, wx: int = 1, wh: int = 2) -> np.ndarray:
    """the 1D strip of the 3D along the partner 1H at the detected group (x, h): the largest value over +-wx heavy-atom points and +-wh detected-1H points"""
    ix, ih = _idx(axes[roles["heavy"]], x), _idx(axes[roles["hdet"]], h)
    sl = [slice(None)] * 3
    sl[roles["heavy"]] = slice(max(ix - wx, 0), ix + wx + 1)
    sl[roles["hdet"]] = slice(max(ih - wh, 0), ih + wh + 1)
    sub = np.asarray(data[tuple(sl)])
    keep = roles["hind"]
    return sub.max(axis=tuple(k for k in range(3) if k != keep))


def _diag3(data, axes, roles, max_n: int = 400):
    """(x, h) of the strongest diagonal points of the 3D: the plane where the partner 1H equals the detected 1H"""
    ad, ai, ah = axes[roles["hdet"]], axes[roles["hind"]], axes[roles["heavy"]]
    hd = _ppm(ad, np.arange(ad.n))
    ii = np.clip(np.round((ai.hi_ppm - hd) / ai.dppm).astype(int), 0, ai.n - 1)          # the indirect index of the diagonal for every detected point
    D = np.empty((ah.n, ad.n), np.float32)
    for j in range(ad.n):
        sl = [slice(None)] * 3
        sl[roles["hind"]] = ii[j]
        sl[roles["hdet"]] = j
        D[:, j] = np.asarray(data[tuple(sl)])
    from scipy.ndimage import maximum_filter
    m = (D == maximum_filter(D, size=(3, 5))) & (D > 8 * _mad(D))
    k = np.argwhere(m)
    k = k[np.argsort(-D[m])][:max_n]
    return np.c_[_ppm(ah, k[:, 0]), _ppm(ad, k[:, 1])]


def _grid_offset(P: np.ndarray, R: np.ndarray, tol, xr: float, hr: float, sx: float = 0.05, sh: float = 0.004):
    from scipy.spatial import cKDTree
    if not len(P) or not len(R):
        return 0.0, 0.0, 0
    t = cKDTree(R / tol)
    best = (-1, 0.0, 0.0)
    for dx in np.arange(-xr, xr + 1e-9, sx):
        for dh in np.arange(-hr, hr + 1e-9, sh):
            f = int((t.query((P + [dx, dh]) / tol)[0] <= 1).sum())
            if f > best[0]:
                best = (f, float(dx), float(dh))
    f, dx, dh = best
    d, k = t.query((P + [dx, dh]) / tol)
    ok = d <= 1
    if ok.sum() >= 5:
        dev = R[k[ok]] - (P[ok] + [dx, dh])
        dx += float(np.median(dev[:, 0]))
        dh += float(np.median(dev[:, 1]))
    return round(dx, 3), round(dh, 4), int(f)


def align(expdir: str, path3d: str, picks: Optional[dict] = None) -> Dict:
    """offsets to ADD to the 4D detected group (F3, F4) and partner 1H (F2) to land on the 3D"""
    from . import service as S
    data, axes, roles = load3d(path3d)
    r = picks or S._PICKS.get(os.path.abspath(expdir))
    if not r:
        raise ValueError("pick the peaks of the 4D first")
    a4 = r["axes"]
    if a4[2]["label"] != axes[roles["heavy"]].label:
        raise ValueError("the 4D detects %s-H groups, the 3D is %s-edited" % (a4[2]["label"], axes[roles["heavy"]].label))
    det = np.array([[q["F3"], q["F4"]] for q in r["peaks"]])
    det = np.unique(np.round(det, 2), axis=0)
    D3 = _diag3(data, axes, roles)
    tolx = max(0.3, 1.5 * a4[2]["dppm"]) if a4[2]["label"] == "15N" else max(0.4, 1.5 * a4[2]["dppm"])
    xr = 4.0 if a4[2]["label"] == "13C" else 1.5
    dx, dh, n = _grid_offset(det, D3, np.array([tolx, 0.03]), xr, 0.1)
    # the partner 1H: the 4D peak positions against the strip maxima of the 3D at the same detected group (the 4D indirect 1H grid is coarse)
    devs = []
    for q in r["peaks"][:600]:
        if q.get("diagonal"):
            continue
        s = _strip(data, axes, roles, q["F3"] + dx, q["F4"] + dh)
        hy = _ppm(axes[roles["hind"]], np.arange(len(s)))
        w = np.abs(hy - q["F2"]) <= max(0.08, a4[1]["dppm"])
        if w.any() and s[w].max() > 6 * _mad(s):
            devs.append(float(hy[w][np.argmax(s[w])] - q["F2"]))
    dp = round(float(np.median(devs)), 4) if len(devs) >= 10 else 0.0
    return dict(detected=dict(dX=dx, dH=dh, matched=n, of=len(det), diagonal_3d=len(D3)), partner=dict(dH=dp, n=len(devs)), file3d=roles["file"], axes3d=roles["labels"])


def cross_check(expdir: str, path3d: str, snr: float = 5.0) -> Dict:
    """every non-diagonal peak of the last 4D picking: confirmed in the 3D strip (yes / no) and the share by S/N class"""
    from . import service as S
    r = S._PICKS.get(os.path.abspath(expdir))
    if not r:
        raise ValueError("pick the peaks of the 4D first")
    al = align(expdir, path3d, r)
    data, axes, roles = load3d(path3d)
    a4 = r["axes"]
    dx, dh, dp = al["detected"]["dX"], al["detected"]["dH"], al["partner"]["dH"]
    win = max(0.04, 0.6 * a4[1]["dppm"])
    hy = None
    flags, cls = [], {}
    for q in r["peaks"]:
        if q.get("diagonal"):
            flags.append(None)
            continue
        s = _strip(data, axes, roles, q["F3"] + dx, q["F4"] + dh)
        if hy is None:
            hy = _ppm(axes[roles["hind"]], np.arange(len(s)))
        w = np.abs(hy - (q["F2"] + dp)) <= win
        ok = bool(w.any() and s[w].max() > snr * _mad(s))
        flags.append(ok)
        b = "S/N < 20" if q["snr"] < 20 else "S/N 20-50" if q["snr"] < 50 else "S/N 50-100" if q["snr"] < 100 else "S/N >= 100"
        c = cls.setdefault(b, [0, 0])
        c[0] += 1
        c[1] += ok
        q["in3d"] = ok
    n = sum(1 for f in flags if f is not None)
    k = sum(1 for f in flags if f)
    order = ["S/N < 20", "S/N 20-50", "S/N 50-100", "S/N >= 100"]
    return dict(align=al, n=n, confirmed=k, share=round(k / max(n, 1), 3), by_snr=[dict(cls=b, n=cls[b][0], confirmed=cls[b][1]) for b in order if b in cls],
                flags=flags, snr=snr, window_ppm=round(win, 3))


def strip_plane(expdir: str, path3d: str, x: float, h: float, half: int = 1) -> Dict:
    """the 3D 1D slice + 2D strip at the detected group (x, h) of the 4D and the 4D source plane (F1 x F2) at the same group, partner 1H on one axis"""
    from . import service as S
    data, axes, roles = load3d(path3d)
    r = S._PICKS.get(os.path.abspath(expdir))
    al = align(expdir, path3d, r) if r else dict(detected=dict(dX=0.0, dH=0.0), partner=dict(dH=0.0))
    dx, dh, dp = al["detected"]["dX"], al["detected"]["dH"], al["partner"]["dH"]
    s1 = _strip(data, axes, roles, x + dx, h + dh)
    ai, ad = axes[roles["hind"]], axes[roles["hdet"]]
    ih = _idx(ad, h + dh)
    w = max(3, int(round(0.05 / ad.dppm)))
    ix = _idx(axes[roles["heavy"]], x + dx)
    sl = [slice(None)] * 3
    sl[roles["heavy"]] = slice(max(ix - 1, 0), ix + 2)
    sl[roles["hdet"]] = slice(max(ih - w, 0), ih + w + 1)
    sub = np.asarray(data[tuple(sl)]).max(axis=roles["heavy"])                       # (hind, hdet) or (hdet, hind) depending on the order
    if roles["hind"] > roles["hdet"]:
        sub = sub.T
    p4 = S.plane(expdir, 0, 1, [0.0, 0.0, x, h], half)                                 # F1 (source heavy atom) x F2 (partner 1H) at the detected group
    return dict(slice=dict(h=[float(_ppm(ai, 0)), float(_ppm(ai, ai.n - 1))], v=[float(v) for v in s1], noise=_mad(s1)),
                strip=dict(h=[float(_ppm(ai, 0)), float(_ppm(ai, ai.n - 1))], hn=[float(_ppm(ad, max(ih - w, 0))), float(_ppm(ad, min(ih + w, ad.n - 1)))], ny=int(sub.shape[0]), nx=int(sub.shape[1]),
                           data=[float(v) for v in sub.ravel()], noise=_mad(sub)),
                plane=p4, align=al, x=x, h=h, partner_offset=dp)
