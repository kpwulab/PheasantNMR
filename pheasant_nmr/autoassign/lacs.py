"""13C reference check of an assignment, in the manner of LACS (linear analysis of chemical shifts; Wang, Eghbalnia, Bahrami & Markley 2005, J Biomol NMR 32, 13-22).

Added 0.7.5 (the possible baseline drift is reported even when DSS was used; whether to apply it is up to the user).
For every assigned residue with CA and CB (no Gly, no Cys): dCA = CA - random coil, dCB = CB - random coil, x = dCA - dCB (the secondary-structure axis). Helix-like residues
(x > 0) and strand-like residues (x < 0) each give a line dCA = a + b x (dCB, dCO the same); at x = 0 a correctly referenced protein has dCA = dCB = dCO = 0, so the mean of the two
intercepts is the reference offset of that atom, independent of how much helix or strand the protein has. Lines are fitted with outliers removed (3 robust SD, repeated); the 95 %
interval is from resampling the residues. ``offset`` = measured minus expected: the correction would be ``-offset``. Nothing is changed here: the result is a report.

The random-coil values are ``refdata.RC`` (not the table of the LACS paper), so an offset within about 0.2 ppm of zero is no evidence of a referencing error."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from .refdata import RC

MIN_BRANCH = 5                 # residues on one side (helix-like / strand-like) for its line
X_MAX = 8.0                    # ppm: |dCA - dCB| beyond this is not secondary structure (left out and listed)
SIGNIFICANT = 0.2              # ppm: below this (or with the interval containing 0) the report says "no evidence of an offset"


def _fit(x: np.ndarray, y: np.ndarray):
    """intercept, slope, n kept of y = a + b x: a Theil-Sen start (one wrong CB far out on x must not tilt the line), then least squares on the points within 3 robust SD,
    three rounds; None when too few points"""
    if len(x) < MIN_BRANCH:
        return None
    from scipy.stats import theilslopes
    b, a = theilslopes(y, x)[:2]
    keep = np.ones(len(x), bool)
    for _ in range(3):
        r = y - (a + b * x)
        s = 1.4826 * np.median(np.abs(r - np.median(r)))
        keep = np.abs(r) <= 3 * max(s, 0.15)
        if keep.sum() < MIN_BRANCH:
            return None
        b, a = np.polyfit(x[keep], y[keep], 1)
    return float(a), float(b), int(keep.sum())


def _offset(x: np.ndarray, y: np.ndarray):
    pos, neg = x > 0, x < 0
    fp = _fit(x[pos], y[pos]) if pos.sum() >= MIN_BRANCH else None
    fn = _fit(x[neg], y[neg]) if neg.sum() >= MIN_BRANCH else None
    got = [f for f in (fp, fn) if f is not None]
    if not got:
        return None, fp, fn
    return float(np.mean([f[0] for f in got])), fp, fn


def estimate(residues: List[dict], seq: str, first: int = 1, n_boot: int = 400, seed: int = 0) -> dict:
    """``residues``: [{residue, CA, CB, CO}] (assigned values; None when missing). Returns per atom (CA, CB, CO) dict(offset, low, high, n, n_helix, n_strand, branches) or None,
    ``aliphatic`` (CA and CB together, weighted by their intervals), and ``verdict`` (a sentence for the page)."""
    pts, far = [], []
    for r in residues:
        j = int(r["residue"]) - first
        if not (0 <= j < len(seq)) or seq[j] in "GCX" or seq[j] not in RC:
            continue
        ca, cb = r.get("CA"), r.get("CB")
        if ca is None or cb is None:
            continue
        rc = RC[seq[j]]
        dca, dcb = float(ca) - rc[0], float(cb) - rc[1]
        dco = float(r["CO"]) - rc[2] if r.get("CO") is not None else np.nan
        if abs(dca - dcb) > X_MAX:                                   # outside what secondary structure does: a CA or CB that is probably not this residue's
            far.append("%s%d (CA %.2f, CB %.2f)" % (seq[j], int(r["residue"]), float(ca), float(cb)))
            continue
        pts.append((dca - dcb, dca, dcb, dco, int(r["residue"]), seq[j]))
    out: Dict[str, Optional[dict]] = dict(CA=None, CB=None, CO=None, aliphatic=None, n=len(pts), method="LACS-like (Wang et al. 2005), random coil = refdata.RC")
    if len(pts) < 2 * MIN_BRANCH:
        out["verdict"] = "too few residues with CA and CB (%d) for the 13C reference check" % len(pts)
        return out
    P = np.array([p[:4] for p in pts], float)
    labels = ["%s%d" % (p[5], p[4]) for p in pts]
    rng = np.random.default_rng(seed)
    for k, col in (("CA", 1), ("CB", 2), ("CO", 3)):
        ok = np.isfinite(P[:, col])
        x, y = P[ok, 0], P[ok, col]
        off, fp, fn = _offset(x, y)
        if off is None:
            continue
        bs = []
        for _ in range(n_boot):
            i = rng.integers(0, len(x), len(x))
            o_, _, _ = _offset(x[i], y[i])
            if o_ is not None:
                bs.append(o_)
        lo, hi = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))) if len(bs) >= 20 else (None, None)
        out[k] = dict(offset=round(off, 3), low=None if lo is None else round(lo, 3), high=None if hi is None else round(hi, 3), n=int(len(x)),
                      n_helix=int((x > 0).sum()), n_strand=int((x < 0).sum()), branches=("both" if fp and fn else "helix-like only" if fp else "strand-like only"))
    a = [out[k] for k in ("CA", "CB") if out[k] and out[k]["low"] is not None]
    if a:
        w = [1.0 / max((x["high"] - x["low"]) / 3.92, 0.02) ** 2 for x in a]
        m = float(np.average([x["offset"] for x in a], weights=w))
        half = float(np.sqrt(1.0 / sum(w)) * 1.96)
        out["aliphatic"] = dict(offset=round(m, 3), low=round(m - half, 3), high=round(m + half, 3))
    parts = []
    for k, lab in (("aliphatic", "CA / CB"), ("CO", "CO")):
        x = out.get(k)
        if not x:
            continue
        sig = abs(x["offset"]) >= SIGNIFICANT and x.get("low") is not None and (x["low"] > 0 or x["high"] < 0)
        parts.append("%s %+.2f ppm (95 %%: %+.2f to %+.2f)%s" % (lab, x["offset"], x["low"], x["high"], ": a possible reference offset" if sig else ": no clear offset"))
    # residues far from their line (CA): worth a look, a CA / CB assignment may be wrong
    odd = []
    if out["CA"]:
        x, y = P[:, 0], P[:, 1]
        for sel in (x > 0, x < 0):
            f = _fit(x[sel], y[sel])
            if f:
                rr = y[sel] - (f[0] + f[1] * x[sel])
                s_ = 1.4826 * np.median(np.abs(rr - np.median(rr)))
                odd += [labels[i] for i, v in zip(np.where(sel)[0], rr) if abs(v) > 4 * max(s_, 0.2)]
    out["check_residues"] = far + odd
    out["verdict"] = "13C reference check (LACS-like): " + "; ".join(parts) if parts else "13C reference check: not enough data"
    if out["check_residues"]:
        out["verdict"] += "; CA / CB far from the lines (check them): " + ", ".join(out["check_residues"])
    out["suggest"] = {k: x["offset"] for k, x in (("CALI", out.get("aliphatic")), ("CO", out.get("CO"))) if x and abs(x["offset"]) >= SIGNIFICANT and x.get("low") is not None and (x["low"] > 0 or x["high"] < 0)}
    return out
