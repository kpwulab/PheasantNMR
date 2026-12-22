"""Folded heavy-atom axes between spectra.

A peak outside the spectral window of an axis appears inside it, moved by whole spectral widths: observed = fold(true) = hi - ((hi - true) mod sw).


* ``acq_window`` / ``proc_window``: (hi, sw) of an axis, from the acquisition (O1 / BF1 +- SW / 2) or the processed spectrum;
* ``fold``: a true shift into a window; ``same_window``;
* ``align``: the peaks of a narrow HSQC against a wider one: each narrow peak's true heavy-atom shift (folded or not);
* ``unfold``: the heavy-atom shifts of a spectrum's peaks back to the true ones, by the reference positions (heavy, 1H) of the roots (the CH groups / amides) that sit at the
  same 1H: the k that puts the peak on a reference."""
from __future__ import annotations

import os
import re
from typing import List, Optional, Tuple

import numpy as np


def acq_window(expdir: str, nuc: str, which: int = 0) -> Optional[Tuple[float, float]]:
    """(hi, sw) ppm of the ``which``-th indirect axis of nucleus ``nuc`` from acqu2s / acqu3s (carrier O1 / BF1, width SW)"""
    k = 0
    for fn in ("acqu2s", "acqu3s", "acqu4s"):
        f = os.path.join(expdir, fn)
        if not os.path.isfile(f):
            continue
        t = open(f, errors="replace").read()
        g = lambda key: (re.search(r"##\$%s=\s*<?([^>\n]*)>?" % key, t) or [None, None])[1]
        if (g("NUC1") or "").strip() != nuc:
            continue
        if k == which:
            try:
                sw, bf, o1 = float(g("SW")), float(g("BF1")), float(g("O1"))
                return o1 / bf + sw / 2.0, sw
            except (TypeError, ValueError):
                return None
        k += 1
    return None


def proc_window(expdir: str, nuc: str, which: int = 0) -> Optional[Tuple[float, float]]:
    """(hi, sw) ppm of the ``which``-th axis labelled ``nuc`` of the processed spectrum of a job"""
    try:
        from .autoassign import tocsy_pick as TP
        from .ucsf import read_ucsf
        ax = [a for a in read_ucsf(TP.find_ucsf(expdir)).axes if a.label == nuc]
        a = ax[which]
        return float(a.hi_ppm), float(a.sw_ppm)
    except Exception:
        return None


def fold(x, hi: float, sw: float):
    """a true shift (or an array) into the window (hi - sw, hi]"""
    return hi - np.mod(hi - np.asarray(x, float), sw)


def same_window(a, b, tol: float = 0.5) -> bool:
    return bool(a and b and abs(a[1] - b[1]) <= max(0.3, 0.02 * max(a[1], b[1])) and abs(a[0] - b[0]) <= tol)


def align(narrow: np.ndarray, wide: np.ndarray, nwin: Tuple[float, float], tol_h: float = 0.02, tol_x: float = 0.3) -> List[dict]:
    """``narrow`` / ``wide``: (heavy, 1H) peaks; ``nwin``: (hi, sw) of the narrow spectrum's heavy axis. For each narrow peak with a partner in the wide spectrum (same 1H
    within ``tol_h``, its heavy shift folded into the narrow window within ``tol_x``): dict(i, obs, h, true, k) - k whole widths (0: not folded)"""
    hi, sw = nwin
    out = []
    if not len(narrow) or not len(wide):
        return out
    wf = fold(wide[:, 0], hi, sw)
    for i, (x, h) in enumerate(narrow):
        m = np.flatnonzero((np.abs(wide[:, 1] - h) <= tol_h) & (np.abs(wf - x) <= tol_x))
        if not len(m):
            continue
        j = m[np.argmin(np.abs(wf[m] - x) / tol_x + np.abs(wide[m, 1] - h) / tol_h)]
        t = float(wide[j, 0])
        out.append(dict(i=int(i), obs=float(x), h=float(h), true=t, k=int(round((t - x) / sw))))
    return out


def unfold_pair(x: np.ndarray, h: np.ndarray, ref: np.ndarray, win3: Tuple[float, float], winh: Tuple[float, float], tol_h: float = 0.03, tol_x: float = 0.3,
                kmax: int = 1) -> Tuple[np.ndarray, int]:
    """a peak that is folded in the 3D (window ``win3`` = (hi, sw))
    and in the HSQC (window ``winh``) by different widths shows at different heavy shifts in the two spectra whatever their windows are (XYZ: the 15N-HSQC 18 ppm, the 3D 22 ppm,
    the same carrier; G38 true 102.6 ppm is at 120.6 in the HSQC and at 124.6 in the 3D, V40 true 127.9 at 109.9 and 105.9). The 3D shift ``x`` (with 1H ``h``) of a peak that is on
    no reference (``ref`` = HSQC (heavy, 1H) roots) is moved by k whole 3D widths and j whole HSQC widths, |k|, |j| <= ``kmax``, onto the root at the same 1H that it reaches: x + k sw3 + j swh
    (XYZ: 124.6 - 22 + 18 = 120.6). A peak that already sits on a root is not touched; the smallest distance wins, then the smallest |k| + |j|. Returns (shifts, number moved)."""
    sw3, swh = win3[1], winh[1]
    x = np.asarray(x, float).copy()
    h = np.asarray(h, float)
    R = None if ref is None else np.asarray(ref, float)
    if R is None or not len(R) or not len(x):
        return x, 0
    moved = 0
    for i in range(len(x)):
        near = np.abs(R[:, 1] - h[i]) <= tol_h
        if not near.any() or float(np.min(np.abs(R[near, 0] - x[i]))) <= tol_x:
            continue
        best = None
        for k in range(-kmax, kmax + 1):
            for j in range(-kmax, kmax + 1):
                if k == 0 and j == 0:
                    continue
                t = x[i] + k * sw3 + j * swh
                d = float(np.min(np.abs(R[near, 0] - t)))
                if d <= tol_x and (best is None or (d, abs(k) + abs(j)) < (best[0], best[1])):
                    best = (d, abs(k) + abs(j), t)
        if best is not None:
            x[i] = best[2]
            moved += 1
    return x, moved


def unfold(x: np.ndarray, h: np.ndarray, ref: np.ndarray, win: Tuple[float, float], span: Tuple[float, float], tol_h: float = 0.03, tol_x: float = 0.4,
           kmax: int = 3) -> Tuple[np.ndarray, int]:
    """the heavy shifts ``x`` (with the attached 1H ``h``) of a spectrum whose heavy window is ``win`` back to the true values: the k (x + k sw, inside ``span`` = (lo, hi) of the
    references) that puts the peak on a reference (heavy, 1H) - the nearest one; a peak with no reference at any k keeps its shift. Returns (true shifts, number moved)."""
    hi, sw = win
    x = np.asarray(x, float).copy()
    h = np.asarray(h, float)
    if ref is None or not len(ref) or not len(x):
        return x, 0
    R = np.asarray(ref, float)
    lo_s, hi_s = span
    moved = 0
    for i in range(len(x)):
        near = np.abs(R[:, 1] - h[i]) <= tol_h
        if not near.any():
            continue
        best = None
        for k in range(-kmax, kmax + 1):
            t = x[i] + k * sw
            if not (lo_s - tol_x <= t <= hi_s + tol_x):
                continue
            d = float(np.min(np.abs(R[near, 0] - t)))
            if d <= tol_x and (best is None or d < best[0] or (d == best[0] and k == 0)):
                best = (d, k, t)
        if best is not None and best[1] != 0:
            x[i] = best[2]
            moved += 1
    return x, moved
