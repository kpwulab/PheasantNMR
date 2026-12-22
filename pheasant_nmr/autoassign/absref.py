"""Absolute carbon referencing against a shift predictor (S2CS), without any assignment.

Internal calibration (calibrate.py) aligns experiments to each other but cannot know the absolute
zero.  Here a global offset per carbon frame is scanned; the criterion needs no answers:

    score(delta) = mean over spin systems of  softmin_j  E_cs(s, j; delta)      (an energy: LOWER is better)

i.e. how well the typical spin system finds *some* residue it fits.  The right offset makes real spin
systems fit residues; a wrong one makes them fit nothing in particular.
The result is a SUGGESTION to show to the user (with the score curve), not something to apply silently."""
from __future__ import annotations

import numpy as np
from typing import Dict, List, Sequence

from .model import PeakList
from .spinsys import build
from . import evidence as ev


def _softmin(E: np.ndarray) -> np.ndarray:
    m = np.where(np.isfinite(E), E, 1e9)
    mn = m.min(1, keepdims=True)
    return (mn[:, 0] - np.log(np.exp(-(m - mn)).sum(1)))


def scan(lists: Sequence[PeakList], roots: np.ndarray, seq: str, mu: np.ndarray, sig: np.ndarray, frame: str,
         deltas: Sequence[float], quality_roots: np.ndarray = None, signed_cb=None) -> List[float]:
    out = []
    for d in deltas:
        cl = [l.copy() for l in lists]
        for l in cl:
            for ax, fr in enumerate(l.frames):
                if fr == frame:
                    l.xyz[:, ax] += d
        sy = build(cl, roots, cb_sign=signed_cb)
        curv = ev.curves(sy, {l.kind for l in cl}, signed_cb is not None)
        Ecs = ev.cs_energy_mu(curv, seq, mu, sig)
        s = _softmin(Ecs)
        if quality_roots is not None:
            s = s[quality_roots]
        out.append(float(np.mean(s)))
    return out


def best_offset(lists, roots, seq, mu, sig, frame: str, lo: float, hi: float, step: float = 0.25, **kw):
    """Coarse scan then a fine scan around the optimum.  Returns (offset, grid, scores)."""
    g1 = np.arange(lo, hi + 1e-9, step)
    s1 = scan(lists, roots, seq, mu, sig, frame, g1, **kw)
    d0 = g1[int(np.argmin(s1))]
    g2 = np.arange(d0 - step, d0 + step + 1e-9, step / 5)
    s2 = scan(lists, roots, seq, mu, sig, frame, g2, **kw)
    return float(g2[int(np.argmin(s2))]), np.concatenate([g1, g2]), np.concatenate([s1, s2])


# --------------------------------------------------------------------------
# alternative estimators (compared in scripts/absref_compare.py)
# --------------------------------------------------------------------------
def scan_trimmed(lists, roots, seq, mu, sig, frame, deltas, keep_frac=0.5, signed_cb=None):
    """Like ``scan`` but averages only the best ``keep_frac`` of the spin systems, so junk roots and
    roots without enough peaks cannot flatten the curve."""
    out = []
    for d in deltas:
        cl = [l.copy() for l in lists]
        for l in cl:
            for ax, fr in enumerate(l.frames):
                if fr == frame:
                    l.xyz[:, ax] += d
        sy = build(cl, roots, cb_sign=signed_cb)
        curv = ev.curves(sy, {l.kind for l in cl}, signed_cb is not None)
        s = np.sort(_softmin(ev.cs_energy_mu(curv, seq, mu, sig)))
        out.append(float(np.mean(s[: max(5, int(keep_frac * len(s)))])))
    return out


def refine_by_anchors(lists, roots, seq, mu, sig, frame, start, signed_cb=None, n_iter=4, top_frac=0.3):
    """LACS-like iteration: place the most decisive spin systems, measure (observed - predicted) for
    the carbon values they carry, and move the offset to the centre of those residuals."""
    from .calibrate import _refine
    from . import evidence as ev2
    est = start
    hist = [start]
    P = len(seq)
    for _ in range(n_iter):
        cl = [l.copy() for l in lists]
        for l in cl:
            for ax, fr in enumerate(l.frames):
                if fr == frame:
                    l.xyz[:, ax] += est
        sy = build(cl, roots, cb_sign=signed_cb)
        curv = ev.curves(sy, {l.kind for l in cl}, signed_cb is not None)
        Ecs = ev.cs_energy_mu(curv, seq, mu, sig)
        E = np.where(np.isfinite(Ecs), Ecs, 1e9)
        order = np.argsort(E, axis=1)
        best = E[np.arange(len(E)), order[:, 0]]
        gap = E[np.arange(len(E)), order[:, 1]] - best
        pick = np.argsort(best)[: max(8, int(top_frac * len(best)))]
        pick = [s for s in pick if gap[s] > 1.0]
        res = []
        for s in pick:
            j = int(order[s, 0])
            c = sy[s].cands
            def near(vals, m):
                if m is None or np.isnan(m) or len(vals) == 0:
                    return
                k = int(np.argmin(np.abs(vals - m)))
                if abs(vals[k] - m) <= 5.0:
                    res.append(vals[k] - m)
            if frame == "CALI":
                ca = np.concatenate([c.get(k, np.zeros(0)) for k in ("HNCA", "CBCANH_CA")]) if signed_cb is not None else c.get("HNCA", np.zeros(0))
                near(ca, mu[j, 0])
                if j > 0:
                    cap = np.concatenate([c.get(k, np.zeros(0)) for k in ("HNcoCA", "CBCAcoNH_CA")]) if signed_cb is not None else c.get("HNcoCA", np.zeros(0))
                    near(cap, mu[j - 1, 0])
                    cbp = c.get("CBCAcoNH_CB", np.zeros(0)) if signed_cb is not None else np.zeros(0)
                    near(cbp, mu[j - 1, 1])
            else:
                if j > 0:
                    near(c.get("HNCO", np.zeros(0)), mu[j - 1, 2])
                near(c.get("HNcaCO", np.zeros(0)), mu[j, 2])
        if len(res) < 6:
            break
        r = np.array(res)[:, None]
        m, sg, n = _refine(r / 0.5, np.ones(len(r)), np.array([np.median(r) / 0.5]), R=8.0)
        new = est - float(m[0]) * 0.5
        hist.append(new)
        if abs(new - est) < 0.02:
            est = new
            break
        est = new
    return est, hist


def scan_roots(lists, roots, seq, mu, sig, frame, deltas, signed_cb=None):
    """Per-spin-system softmin energy at every candidate offset: array (n_roots, n_deltas)."""
    cols = []
    for d in deltas:
        cl = [l.copy() for l in lists]
        for l in cl:
            for ax, fr in enumerate(l.frames):
                if fr == frame:
                    l.xyz[:, ax] += d
        sy = build(cl, roots, cb_sign=signed_cb)
        curv = ev.curves(sy, {l.kind for l in cl}, signed_cb is not None)
        cols.append(_softmin(ev.cs_energy_mu(curv, seq, mu, sig)))
    return np.stack(cols, 1)


def offset_with_ci(lists, roots, seq, mu, sig, frame, lo=-5.0, hi=5.0, step=0.25, n_boot=300, signed_cb=None, seed=0):
    """Best global offset, bootstrap 95% interval over spin systems, and the whole curve."""
    g = np.arange(lo, hi + 1e-9, step)
    M = scan_roots(lists, roots, seq, mu, sig, frame, g, signed_cb)
    curve = M.mean(0)
    k = int(np.argmin(curve))
    rng = np.random.default_rng(seed)
    best = []
    for _ in range(n_boot):
        idx = rng.integers(0, M.shape[0], M.shape[0])
        best.append(g[int(np.argmin(M[idx].mean(0)))])
    best = np.array(best)
    # parabolic refinement of the optimum
    if 0 < k < len(g) - 1:
        a, b, c = curve[k - 1], curve[k], curve[k + 1]
        den = a - 2 * b + c
        off = g[k] + (0.5 * step * (a - c) / den if den > 1e-9 else 0.0)
    else:
        off = g[k]
    contrast = float(np.sort(curve)[len(curve) // 2] - curve[k])      # median energy minus best energy (nats)
    return float(off), (float(np.percentile(best, 2.5)), float(np.percentile(best, 97.5))), g, curve, contrast
