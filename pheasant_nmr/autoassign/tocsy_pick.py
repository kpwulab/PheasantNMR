"""Peaks of the 13C TOCSY spectra (HCCH-TOCSY and (H)CCH-TOCSY) read at the 13C-HSQC peaks.

Every 13C-HSQC peak is a root: the strip of the TOCSY at its carbon and proton is read along the other axis (HCCH: the other proton; CCH: the other carbon) and its local maxima
are the partners. This recovers peaks that a saved peak list may miss, since strong maxima sit at the 1H / 13C of an HSQC peak far more often than at random positions.

1. Calibration: the spectrum against the 13C-HSQC, from the spectrum itself (the diagonal at every root); the referencing differences (0; nominal vs DSS 13C 2.70 / 1H 0.035 ppm)
   are tested as explicit hypotheses and refined on a small grid. The roots are moved into the frame of the spectrum.
2. Per root: the strip (the maximum over +-1 point of the carbon and +-2 points of the attached proton), its own robust noise, maxima >= ``K`` x noise with a prominence
   >= 2 x noise; positions by a parabola through the top.

The result has the rows of the saved lists (frames of ``model.EXPERIMENTS``: HCCH (HALI, CALI, H), CCH (CALI, C2, H), + height) in the frame of the spectrum, so the calibration of
``sidechain13c.run`` treats them like a list.
"""
from __future__ import annotations

import glob
import os
from typing import Optional, Tuple

import numpy as np

REF_DC, REF_DH = 2.70, 0.035
K_SIGMA = 5.0


class _View:
    """a spectrum with two axes exchanged (a view, no copy): data[a0, a1, a2] -> data[a2, a1, a0] for swap (0, 2)"""
    def __init__(self, S, swap=(0, 2)):
        self.data = np.swapaxes(S.data, *swap)
        ax = list(S.axes)
        ax[swap[0]], ax[swap[1]] = ax[swap[1]], ax[swap[0]]
        self.axes = ax
        self.meta = getattr(S, "meta", {})


def hcch_geometry(S, roots: np.ndarray, n_test: int = 150) -> Tuple[str, dict]:
    """which proton of an HCCH-TOCSY the carbon (F2) is attached to, from the data (the four test HCCH-TOCSY have it on F1, the indirect proton; Pheasant and
    SpinWeave had read it on F3): at up to ``n_test`` 13C-HSQC peaks (the cube's calibration found first) the strong (>= 20 x strip noise) maxima at other HSQC protons are counted
    with both readings. Returns ("F1" | "F3", counts)"""
    dc, dh, _ = calibrate(S, "HCCH", roots)
    rs = roots + [dc, dh]
    A, D = S.axes, S.data
    rng = np.random.default_rng(0)
    idx = rng.choice(len(rs), min(n_test, len(rs)), replace=False)
    n = {"F1": 0, "F3": 0}
    for i in idx:
        c, h = rs[i]
        i1 = int(round(_pt(A[1], c)))
        i0, i2 = int(round(_pt(A[0], h))), int(round(_pt(A[2], h)))
        if not (1 <= i1 < A[1].n - 1 and 2 <= i2 < A[2].n - 2 and 1 <= i0 < A[0].n - 1):
            continue
        others = rs[np.abs(rs[:, 1] - h) > 0.08][:, 1]
        for key, tr, ax in (("F3", D[:, i1 - 1:i1 + 2, i2 - 2:i2 + 3].max(axis=(1, 2)), A[0]), ("F1", D[i0 - 1:i0 + 2, i1 - 1:i1 + 2, :].max(axis=(0, 1)), A[2])):
            ss = 1.4826 * np.median(np.abs(tr - np.median(tr))) or 1.0
            k = np.rint(_pt(ax, others)).astype(int)
            k = k[(k >= 0) & (k < len(tr))]
            n[key] += int((tr[k] >= 20 * ss).sum())
    return ("F1" if n["F1"] >= n["F3"] else "F3"), n


def oriented(S, kind: str, geometry: Optional[str] = None):
    """the cube as this module reads it (strips along axis 0 at a root on axes 1 / 2): an HCCH-TOCSY with the carbon on the F1 proton has F1 and F3 exchanged"""
    if kind == "HCCH" and (geometry or "F1") == "F1":
        return _View(S, (0, 2))
    return S


def find_ucsf(expdir: str) -> Optional[str]:
    """the processed spectrum of a job: only what Pheasant wrote in <job>/PheasantNMR/ (a .ucsf left at the top of the job folder, e.g. an old 2D
    plane HNCO-41-20percent.ucsf, sorted before PheasantNMR/21-3D-PheasantNMR.ucsf and was read as the HNCO: IndexError, the HNCO dropped by autoPilot)"""
    fs = sorted(glob.glob(os.path.join(expdir, "PheasantNMR", "*.ucsf")))
    return fs[0] if fs else None


def _pt(ax, ppm):
    return (ax.hi_ppm - np.asarray(ppm, float)) / ax.dppm


def _cube_sigma(D) -> float:
    rng = np.random.default_rng(0)
    s = D.reshape(-1)[rng.integers(0, D.size, min(D.size, 400000))]
    return float(1.4826 * np.median(np.abs(s - np.median(s)))) or 1.0


def calibrate(S, kind: str, roots: np.ndarray) -> Tuple[float, float, int]:
    """(dc, dh, n): the offsets to ADD to the 13C-HSQC peaks (C, H) to put them into the frame of the spectrum, from the diagonal at every root; n = roots with a diagonal >= 10 sigma"""
    D, A = S.data, S.axes
    sig = _cube_sigma(D)

    def score(dc, dh):
        c, h = roots[:, 0] + dc, roots[:, 1] + dh
        p1, p2 = np.rint(_pt(A[1], c)).astype(int), np.rint(_pt(A[2], h)).astype(int)
        p0 = np.rint(_pt(A[0], h if kind == "HCCH" else c)).astype(int)
        ok = (p0 >= 1) & (p0 < A[0].n - 1) & (p1 >= 1) & (p1 < A[1].n - 1) & (p2 >= 1) & (p2 < A[2].n - 1)
        if not ok.any():
            return -1.0, 0
        v = np.full(ok.sum(), -np.inf)
        for d0 in (-1, 0, 1):
            for d1 in (-1, 0, 1):
                for d2 in (-1, 0, 1):
                    v = np.maximum(v, D[p0[ok] + d0, p1[ok] + d1, p2[ok] + d2])
        return float(np.log1p(np.clip(v / sig, 0, None)).sum()), int((v >= 10 * sig).sum())
    best = None
    for hc, hh in ((0.0, 0.0), (REF_DC, REF_DH), (-REF_DC, -REF_DH)):
        for dc in hc + np.arange(-0.5, 0.501, 0.1):
            for dh in hh + np.arange(-0.03, 0.0301, 0.005):
                s, n = score(dc, dh)
                if best is None or s > best[0]:
                    best = (s, float(dc), float(dh), n)
    s, dc, dh, n = best
    # sub-point refinement: the 13C axis of a 3D has ~0.6 ppm per point, the grid cannot place it better than that. Every strong diagonal peak near its expected place:
    # the top in a 3 x 3 x 3 box, a parabola through the top along each axis -> its true C (axis 1) and H (axis 2); the median difference to the roots refines the offset
    for _ in range(2):
        c, h = roots[:, 0] + dc, roots[:, 1] + dh
        q1, q2 = _pt(A[1], c), _pt(A[2], h)
        q0 = _pt(A[0], h if kind == "HCCH" else c)
        dcs, dhs = [], []
        for a0, a1, a2, cc, hh in zip(q0, q1, q2, c, h):
            i0, i1, i2 = int(round(a0)), int(round(a1)), int(round(a2))
            if not (2 <= i0 < A[0].n - 2 and 2 <= i1 < A[1].n - 2 and 3 <= i2 < A[2].n - 3):
                continue
            box = D[i0 - 1:i0 + 2, i1 - 1:i1 + 2, i2 - 2:i2 + 3]
            j0, j1, j2 = np.unravel_index(int(np.argmax(box)), box.shape)
            k0, k1, k2 = i0 - 1 + j0, i1 - 1 + j1, i2 - 2 + j2
            top = D[k0, k1, k2]
            if top < 10 * sig or not (1 <= k1 < A[1].n - 1 and 1 <= k2 < A[2].n - 1):
                continue
            def par(m, z, p):
                den = m - 2 * z + p
                return float(np.clip(0.5 * (m - p) / den, -0.5, 0.5)) if den != 0 else 0.0
            f1 = k1 + par(D[k0, k1 - 1, k2], top, D[k0, k1 + 1, k2])
            f2 = k2 + par(D[k0, k1, k2 - 1], top, D[k0, k1, k2 + 1])
            dcs.append((A[1].hi_ppm - f1 * A[1].dppm) - cc)
            dhs.append((A[2].hi_ppm - f2 * A[2].dppm) - hh)
        if len(dcs) >= min(10, max(3, len(roots) // 3)):
            dc, dh = dc + float(np.median(dcs)), dh + float(np.median(dhs))
    return dc, dh, n


def pick(S, kind: str, roots_spec: np.ndarray, k_sigma: float = K_SIGMA) -> np.ndarray:
    """rows (HCCH: H other, C, H attached, height | CCH: C attached, C other, H, height) at the roots (C, H) given in the frame of the spectrum"""
    D, A = S.data, S.axes
    sig = _cube_sigma(D)
    out = []
    seen = set()
    for c, h in roots_spec:
        p1, p2 = float(_pt(A[1], c)), float(_pt(A[2], h))
        if not (1 <= p1 < A[1].n - 2 and 2 <= p2 < A[2].n - 3):
            continue
        i1, i2 = int(round(p1)), int(round(p2))
        if (i1, i2) in seen:
            continue
        seen.add((i1, i2))
        tr = D[:, max(i1 - 1, 0):i1 + 2, i2 - 2:i2 + 3].max(axis=(1, 2))
        ss = max(float(1.4826 * np.median(np.abs(tr - np.median(tr)))), sig)
        for i in range(1, len(tr) - 1):
            if tr[i] < k_sigma * ss or tr[i] < tr[i - 1] or tr[i] < tr[i + 1]:
                continue
            if tr[i] - max(tr[max(0, i - 4):i].min(), tr[i + 1:i + 5].min()) < 2 * ss:
                continue
            a, b, cc = tr[i - 1], tr[i], tr[i + 1]
            den = a - 2 * b + cc
            off = 0.5 * (a - cc) / den if den != 0 else 0.0
            x = A[0].hi_ppm - (i + float(np.clip(off, -0.5, 0.5))) * A[0].dppm
            out.append([x, c, h, float(tr[i])] if kind == "HCCH" else [c, x, h, float(tr[i])])
    return np.array(out) if out else np.zeros((0, 4))


P_KEEP = 0.7                                     # the probability from which a strip peak is used by SpinWeave (0.5 / 0.7 / 0.85 tried about equal; all are kept with their probability)
_MODEL = None


def _model():
    """logistic weights per kind (trained on four proteins with the (C, H) centre attribution and dctr, labels from the 15N side: research
    leave-one-protein-out AUC HCCH 0.81-0.95 vs 0.79-0.93 for S/N alone, CCH 0.93-0.97 vs 0.92-0.96)"""
    global _MODEL
    if _MODEL is None:
        z = np.load(os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "tocsy_pick_model.npz"))
        _MODEL = {k: dict(mu=z[k + "_mu"], sd=z[k + "_sd"], w=z[k + "_w"], keep=z[k + "_keep"]) for k in ("HCCH", "CCH")}
    return _MODEL


def probability(cand: dict, kind: str) -> np.ndarray:
    """P(real) of every candidate (``candidates``)"""
    if not len(cand["x"]):
        return np.zeros(0)
    m = _model()[kind]
    X = np.column_stack([cand[FEATURES[i]] for i in m["keep"]])
    z = np.c_[(X - m["mu"]) / m["sd"], np.ones(len(X))] @ m["w"]
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def from_spectrum(path: str, kind: str, hsqc: np.ndarray, p_keep: Optional[float] = None):
    """read a TOCSY spectrum and pick it at the 13C-HSQC peaks (C, H), calibration first: (rows (frames of the list + height + probability) with p >= p_keep or on the
    diagonal, in the frame of the spectrum; all candidates with their probability; dict(dc, dh, n_diag, n_rows, n_cand, roots, file))"""
    from ..ucsf import read_ucsf
    p_keep = P_KEEP if p_keep is None else p_keep
    S0 = read_ucsf(path)
    roots = np.asarray(hsqc, float)[:, :2]
    geo = None
    if kind == "HCCH":                                         # the carbon on the F1 or the F3 proton: from the data
        geo, _ = hcch_geometry(S0, roots)
    S = oriented(S0, kind, geo)
    dc, dh, n = calibrate(S, kind, roots)
    rs = roots + [dc, dh]
    cand, _ = candidates(S, kind, rs)
    pr = probability(cand, kind)
    diag = cand["diag"] < (0.03 if kind == "HCCH" else 0.4)
    allrows = []
    for i in range(len(pr)):
        c, h = rs[cand["root"][i]]
        x = cand["x"][i]
        allrows.append([x, c, h, cand["height"][i], 1.0 if diag[i] else pr[i]] if kind == "HCCH" else [c, x, h, cand["height"][i], 1.0 if diag[i] else pr[i]])
    A = np.array(allrows) if allrows else np.zeros((0, 5))
    use = A[A[:, 4] >= p_keep] if len(A) else A
    return use[:, :4], A, dict(dc=dc, dh=dh, n_diag=n, n_rows=int(len(use)), n_cand=int(len(A)), roots=int(len(roots)), file=os.path.basename(path), geometry=geo)


def merge(picked: np.ndarray, listed: Optional[np.ndarray], kind: str) -> np.ndarray:
    """the picked rows plus the listed rows that no picked row explains (same root place, partner within 0.02 ppm 1H / 0.2 ppm 13C)"""
    if listed is None or not len(listed):
        return picked
    if not len(picked):
        return np.asarray(listed, float)
    P, L = np.asarray(picked, float), np.asarray(listed, float)
    if kind == "HCCH":
        tol = np.array([0.02, 0.3, 0.02])
    else:
        tol = np.array([0.3, 0.2, 0.02])
    keep = []
    for r in L:
        d = np.abs(P[:, :3] - r[:3]) <= tol
        if not d.all(1).any():
            keep.append(r)
    return np.vstack([P, np.array(keep)]) if keep else P


# ---- candidates with features (with 13C TOCSY / NOESY picking; crowded CG / CD: judge, do not throw away or keep all)
FEATURES = ("log_snr", "log_prom", "width", "centred", "sym", "at_hsqc", "diag", "crowd", "rel_height", "n_in_strip", "dctr", "opp")


MULTIPLET_PPM = 0.012                           # a strip along a detected 1H axis (HCCH-TOCSY read along F3, 0.005 ppm per point) splits one peak into J-multiplet maxima:
                                               # it is smoothed over this width first (40-70 maxima per HCCH strip on four proteins, ~12 for CCH)


def _smooth(tr, w: int):
    if w < 2:
        return tr
    k = np.exp(-0.5 * (np.arange(-2 * w, 2 * w + 1) / (w / 2.0)) ** 2)
    return np.convolve(tr, k / k.sum(), mode="same")


def strips(S, kind: str, roots_spec: np.ndarray):
    """per root (C, H in the frame of the spectrum): the strip along axis 0 (max over +-1 point of C, +-2 of H), its own noise, the indices (i1, i2); None where off the cube.
    Along a fine 1H axis the strip is smoothed over MULTIPLET_PPM (one multiplet, one maximum)"""
    D, A = S.data, S.axes
    sig = _cube_sigma(D)
    w = int(round(MULTIPLET_PPM / A[0].dppm)) if (A[0].label == "1H" and A[0].dppm < 0.01) else 0
    out = []
    for c, h in roots_spec:
        p1, p2 = float(_pt(A[1], c)), float(_pt(A[2], h))
        if not (1 <= p1 < A[1].n - 2 and 2 <= p2 < A[2].n - 3):
            out.append(None)
            continue
        i1, i2 = int(round(p1)), int(round(p2))
        tr = _smooth(np.asarray(D[:, i1 - 1:i1 + 2, i2 - 2:i2 + 3], float).max(axis=(1, 2)), w)
        ss = max(float(1.4826 * np.median(np.abs(tr - np.median(tr)))), sig)
        out.append((tr, ss, i1, i2))
    return out, sig


def candidates(S, kind: str, roots_spec: np.ndarray, k_sigma: float = 3.0, partner_ref: Optional[np.ndarray] = None, attribute: bool = True, shoulders: bool = False):
    """every local maximum >= k_sigma x strip noise (prominence >= 1 x noise) of every root strip, with the features of ``FEATURES``:
    log_snr / log_prom (strip noise), width (points at half height along axis 0, / the median width of the diagonal peaks), centred (the value at the root's own C / H point / the
    maximum of the +-1 / +-2 box: a peak of a neighbouring root is off-centre), sym (S/N of the mirror peak: the strip of a root whose 1H (HCCH) / 13C (CCH) is the partner, read
    at this root's 1H / 13C), at_hsqc (distance of the partner to the nearest root 1H / 13C, / tolerance), diag (distance from the diagonal, ppm), crowd (roots within 2
    tolerances of the partner), rel_height (/ the strip's diagonal), n_in_strip (maxima >= k_sigma in the strip).
    ``partner_ref`` (NOESY): the shifts a partner may have (all known protons, in the frame of the spectrum) for at_hsqc / crowd; default the roots' own.
    Crowded places (judge, do not throw away or keep all): ``attribute`` = the (C, H) centre of a maximum (``_centre``, was the 1H only);
    when it is more than one point from this root and nearest another root, the peak is that root's (read on that root's strip) and is not listed here (``n_moved``);
    dctr = the distance of the centre from the root (points; a peak of a root not in the list stays, off-centre);
    opp = the strongest opposite-sign value within +-2 partner / +-1 heavy / +-8 detected-1H points over the peak's height (a maximum next to a stronger
    opposite-sign value is a dispersive lobe of a phase error: 3D NOESY of four proteins, 80-85 % of them template-false); ``shoulders`` = a
    concave point of the strip (second difference at a minimum, >= 5 x noise, no maximum within 2 points) is a candidate too (``shoulder`` = 1): a peak hidden on the flank of
    a bigger one.
    Returns (dict of arrays: root, x (partner ppm), height, + FEATURES), the strips."""
    D, A = S.data, S.axes
    st, sig = strips(S, kind, roots_spec)
    mir = roots_spec[:, 1] if kind == "HCCH" else roots_spec[:, 0]           # the coordinate of each root along axis 0
    tol = 0.02 if kind == "HCCH" else 0.25
    p0 = _pt(A[0], mir)
    rows = []
    dwid = []
    for r, s in enumerate(st):                                               # the width of the diagonal peaks (the reference line width along axis 0)
        if s is None:
            continue
        tr, ss, _, _ = s
        k = int(round(p0[r]))
        if 2 <= k < len(tr) - 2 and tr[k] >= 10 * ss:
            dwid.append(_width(tr, k))
    w0 = float(np.median(dwid)) if dwid else 2.0
    rH = roots_spec[:, 1]
    rC = roots_spec[:, 0]
    n_moved = 0
    for r, s in enumerate(st):
        if s is None:
            continue
        tr, ss, i1, i2 = s
        kd = int(round(p0[r]))
        hd = float(tr[kd]) if 0 <= kd < len(tr) else float(tr.max())
        mx = [i for i in range(1, len(tr) - 1) if tr[i] >= k_sigma * ss and tr[i] >= tr[i - 1] and tr[i] >= tr[i + 1]
              and tr[i] - max(tr[max(0, i - 4):i].min(), tr[i + 1:i + 5].min()) >= 1.0 * ss]
        sh = set()
        if shoulders and len(tr) > 6:
            d2 = np.diff(tr, 2)                                   # d2[i - 1] is the second difference at i
            for i in range(2, len(tr) - 2):
                if tr[i] >= 5 * ss and d2[i - 1] < d2[i - 2] and d2[i - 1] <= d2[i] and d2[i - 1] < 0 and not any(abs(i - m) <= 2 for m in mx):
                    sh.add(i)
        dc_of = {}
        for i in set(mx) | sh:                                               # the peak's own (C, H) centre: uphill from the root's point in the partner's plane
            cc_, hh_ = _centre(D, i, i1, i2)
            dc_of[i] = (cc_, hh_)
        if attribute:
            keep = []
            for i in mx:
                cc_, hh_ = dc_of[i]
                cp, hp = A[1].hi_ppm - cc_ * A[1].dppm, A[2].hi_ppm - hh_ * A[2].dppm
                dist = np.hypot((rC - cp) / A[1].dppm, (rH - hp) / A[2].dppm)  # in points of each axis
                if dist[r] > 1.0 and int(np.argmin(dist)) != r:              # its centre is another root's
                    n_moved += 1
                    continue
                keep.append(i)
            mx = keep
        for i in sorted(set(mx) | sh):
            a, b, cc = tr[i - 1], tr[i], tr[i + 1]
            den = a - 2 * b + cc
            off = float(np.clip(0.5 * (a - cc) / den, -0.5, 0.5)) if den != 0 else 0.0
            x = A[0].hi_ppm - (i + off) * A[0].dppm
            prom = tr[i] - max(tr[max(0, i - 4):i].min(), tr[i + 1:i + 5].min())
            box = D[i, i1 - 1:i1 + 2, i2 - 2:i2 + 3]
            cen = float(D[i, i1, i2] / box.max()) if box.max() > 0 else 0.0
            dd = np.abs(mir - x)
            near = np.flatnonzero((dd <= tol) & (np.arange(len(mir)) != r))
            dref = None if partner_ref is None else np.abs(np.asarray(partner_ref, float) - x)
            sym = 0.0
            for j in near:                                                   # the mirror: root j's strip at root r's coordinate
                sj = st[j]
                if sj is None:
                    continue
                trj, ssj, _, _ = sj
                kk = int(round(p0[r]))
                if 1 <= kk < len(trj) - 1:
                    sym = max(sym, float(trj[kk - 1:kk + 2].max() / ssj))
            dd[r] = np.inf
            ref_d = dd if dref is None else dref
            if dref is not None:
                ref_d = np.where(np.abs(np.asarray(partner_ref) - mir[r]) <= 1e-6, np.inf, ref_d)
            ob = np.asarray(D[max(i - 2, 0):i + 3, max(i1 - 1, 0):i1 + 2, max(i2 - 8, 0):i2 + 9], float)
            opp = min(max(-float(ob.min()), 0.0) / tr[i], 5.0) if tr[i] > 0 else 0.0     # the strongest opposite-sign value next to it / its height (> 1: a dispersive lobe)
            rows.append([r, x, float(tr[i]), np.log10(max(tr[i] / ss, 1e-3)), np.log10(max(prom / ss, 1e-3)), _width(tr, i) / w0, cen,
                         np.log10(1 + sym), float(ref_d.min() / tol) if dref is None else float(min(ref_d.min() / tol, 20.0)), abs(x - mir[r]), int((ref_d <= 2 * tol).sum()), float(tr[i] / hd) if hd > 0 else 0.0, len(mx),
                         min(float(np.hypot(dc_of[i][0] - _pt(A[1], rC[r]), dc_of[i][1] - _pt(A[2], rH[r]))), 6.0), opp, float(i in sh)])
    R = np.array(rows) if rows else np.zeros((0, 4 + len(FEATURES)))
    out = dict(root=R[:, 0].astype(int), x=R[:, 1], height=R[:, 2], shoulder=R[:, -1].astype(bool), n_moved=n_moved)
    for k, name in enumerate(FEATURES):
        out[name] = R[:, 3 + k]
    return out, st


def _centre(D, i: int, i1: int, i2: int, lim=(3, 6)):
    """(C, H) point centre of the peak at partner index i near the root's point (i1, i2): steepest ascent in the (C, H) plane (+-1 partner point) within +-lim points,
    then a parabola per axis (the HCCH 13C axis is 0.6 ppm per point, a strip box holds several spin systems; the centre says whose peak it is)"""
    n1, n2 = D.shape[1], D.shape[2]
    P = lambda u, v: float(np.max(D[max(i - 1, 0):i + 2, u, v]))
    box = [(P(u, v), u, v) for u in range(max(i1 - 1, 0), min(i1 + 2, n1)) for v in range(max(i2 - 2, 0), min(i2 + 3, n2))]
    _, a, b = max(box)                                     # start at the strip box's own maximum (the strip value came from it)
    for _ in range(sum(lim) * 2):
        best, bv = None, P(a, b)
        for du in (-1, 0, 1):
            for dv in (-1, 0, 1):
                u, v = a + du, b + dv
                if (du or dv) and 0 <= u < n1 and 0 <= v < n2 and abs(u - i1) <= lim[0] and abs(v - i2) <= lim[1]:
                    pv = P(u, v)
                    if pv > bv:
                        best, bv = (u, v), pv
        if best is None:
            break
        a, b = best
    def par(y0, y1, y2):
        den = y0 - 2 * y1 + y2
        return float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5)) if den != 0 else 0.0
    oc = par(P(a - 1, b), P(a, b), P(a + 1, b)) if 0 < a < n1 - 1 else 0.0
    oh = par(P(a, b - 1), P(a, b), P(a, b + 1)) if 0 < b < n2 - 1 else 0.0
    return a + oc, b + oh


def _width(tr, i) -> float:
    half = tr[i] / 2.0
    lo = i
    while lo > 0 and tr[lo] > half:
        lo -= 1
    hi = i
    while hi < len(tr) - 1 and tr[hi] > half:
        hi += 1
    return float(hi - lo)


def t1_ridge(C: np.ndarray, H: np.ndarray, height: np.ndarray, h_tol: float = 0.01, c_lo: float = 0.65, c_hi: float = 6.0, ratio: float = 10.0) -> np.ndarray:
    """True for a peak on the t1-noise ridge of a stronger one: the same 1H (``h_tol``), 13C ``c_lo``-``c_hi`` ppm away, the other >= ``ratio`` x higher.
    ICV68 autoPilot 13C-HSQC: ~100 of its 467 roots were such ridges and also had "TOCSY evidence" (the TOCSY cubes carry the same ridges). Six projects: 13-135 peaks removed, 5-9 of them at a SpinWeave atom; SpinWeave on copies: backbone unchanged, side chains p >= 0.9 up in 5 of 6
    (+2 to +13), ubiquitin -7 (research scratch ridge/sw_ab.py)."""
    C, H, a = np.asarray(C, float), np.asarray(H, float), np.abs(np.asarray(height, float))
    out = np.zeros(len(C), bool)
    for i in range(len(C)):
        dc = np.abs(C - C[i])
        out[i] = bool(np.any((np.abs(H - H[i]) <= h_tol) & (dc > c_lo) & (dc <= c_hi) & (a >= ratio * a[i])))
    return out


def roots_13c(hsqc_spec, cch_spec=None, hcch_spec=None, hn_pairs: Optional[np.ndarray] = None, h_max: float = 6.2, level: str = "standard"):
    """Roots (13C, 1H) of a processed 13C-HSQC spectrum, each peak judged by counted evidence:
    the CCH and HCCH diagonals (>= 40 x strip noise), a CCH and an HCCH partner (P >= 0.7, off the diagonal), the HN hint (``hn_pairs``: (C, H) of one amide strip,
    C(CO)NH carbon x H(CCO)NH / HBHA(CO)NH proton; synced here, window 3 x their measured scatter) and the satellite rule (a 10x brighter peak on the same 1H line within
    0.65 ppm 13C, or on the same 13C line within 0.05 ppm 1H; a strong TOCSY diagonal overrides it). A root is kept when it is not a satellite and has >= 3 of the 4
    TOCSY evidences, or 2 + the HN hint, or a strong diagonal (HCCH >= 200, CCH >= 100), and is not on the t1-noise ridge of a stronger peak (``t1_ridge``).
    ICV68: 873 CLIP peaks -> 467 roots (before the ridge rule), the person's 295 peaks kept 273.
    ``level`` (autoPilot picking levels): "standard" as above; "weak": CLIP contrast 6 (10) and a root needs 2 evidences of the TOCSY spectra that exist or 1 + the HN hint; "strict": as standard, without the strong-diagonal override of the satellite rule.
    Returns (roots (n, 2) in the HSQC frame, table: dict of per-CLIP-peak arrays incl. keep, calibration rows)."""
    from .. import picking
    from .sidechain13c import align_offset
    ax = hsqc_spec.axes
    iC = [a.label for a in ax].index("13C")
    E = np.asarray(hsqc_spec.data, float)
    E2 = (E if iC == 0 else E.T).copy()
    bC, bH = ax[iC], ax[1 - iC]
    E2[:, :max(int((bH.hi_ppm - h_max) / bH.dppm), 0)] = 0
    # picking both signs of a constant-time 13C-HSQC (its CH2 / Gly CA are negative) was tried and dropped: the negative 13C sidelobes of the strong peaks
    # (no decay in a constant-time dimension; the first lobe about 20 %) became roots too (R4-pH3 A-20: 1 454 roots, side chains 45 % against 63 % with positive peaks only);
    # autoPilot prefers a 13C-HSQC whose peaks have one sign as the primary instead (service._sign_mixed)
    # R4-pH3 A-20 / R4 8 M urea A-21: the negative peaks only in 13C -10..30 / 1H -2..3.5 (author's two rounds), with a
    # sidelobe test, and chosen by CLIP 3D evidence were all tested; none beat positive peaks only in the side-chain confidence, so positive only stays
    mixed = False
    navail = 2 * (cch_spec is not None) + 2 * (hcch_spec is not None)            # the TOCSY evidences that can exist with these spectra
    pk = picking.pick(E2, [bC, bH], mult=6.0, contrast=6.0 if level == "weak" else 10.0, sign=1)
    R = np.array([[q["pos"][0], q["pos"][1]] for q in pk["peaks"]]) if pk["peaks"] else np.zeros((0, 2))
    Hh = np.abs(np.array([q["height"] for q in pk["peaks"]], float))
    tab = dict(C=R[:, 0], H=R[:, 1], snr=np.array([q["snr"] for q in pk["peaks"]]), height=np.array([q["height"] for q in pk["peaks"]], float), both_signs=bool(mixed))
    cal = []
    for kind, S0 in (("CCH", cch_spec), ("HCCH", hcch_spec)):
        tab[kind + "_diag"] = np.zeros(len(R))
        tab[kind + "_partners"] = np.zeros(len(R), int)
        if S0 is None or not len(R):
            continue
        geo = hcch_geometry(S0, R)[0] if kind == "HCCH" else None
        Sx = oriented(S0, kind, geo)
        c1, h1, n1 = calibrate(Sx, kind, R)
        cal.append(dict(source=kind, dC=c1, dH=h1, n=n1, how="the cube's diagonal vs the HSQC peaks"))
        rs = R + [c1, h1]
        cand, st = candidates(Sx, kind, rs)
        p = probability(cand, kind)
        A = Sx.axes
        mir = rs[:, 1] if kind == "HCCH" else rs[:, 0]
        for r, s in enumerate(st):
            if s is None:
                continue
            tr, ss, _, _ = s
            k = int(round((A[0].hi_ppm - mir[r]) / A[0].dppm))
            if 1 <= k < len(tr) - 1:
                tab[kind + "_diag"][r] = tr[k - 1:k + 2].max() / ss
        off = cand["diag"] >= (0.03 if kind == "HCCH" else 0.4)
        tab[kind + "_partners"] = np.bincount(cand["root"][(p >= 0.7) & off], minlength=len(R))
    hint = np.zeros(len(R), bool)
    if hn_pairs is not None and len(hn_pairs) >= 10 and len(R):
        P = np.asarray(hn_pairs, float)
        dc, dh, n, _ = align_offset(P, R, tol=(0.3, 0.02), span=(3.0, 0.06), step=(0.05, 0.005))
        P = P + [dc, dh]
        d = ((P[:, None, 0] - R[None, :, 0]) / 0.3) ** 2 + ((P[:, None, 1] - R[None, :, 1]) / 0.02) ** 2
        k = d.argmin(1)
        ok = d[np.arange(len(P)), k] <= 1
        sc = 1.4826 * np.median(np.abs(P[ok, 0] - R[k[ok], 0])) if ok.any() else 0.1
        sh = 1.4826 * np.median(np.abs(P[ok, 1] - R[k[ok], 1])) if ok.any() else 0.007
        tc, th = max(3 * sc, 0.15), max(3 * sh, 0.01)
        cal.append(dict(source="HN strips (C(CO)NH C x H(CCO)NH / HBHA H)", dC=dc, dH=dh, n=n, how="grid + referencing hypotheses; hint window %.2f / %.3f ppm" % (tc, th)))
        hint = np.array([bool(((np.abs(P[:, 0] - c) <= tc) & (np.abs(P[:, 1] - h) <= th)).any()) for c, h in R])
    sat = np.zeros(len(R), bool)
    for i, (c, h) in enumerate(R):
        m = (((np.abs(R[:, 1] - h) <= 0.012) & (np.abs(R[:, 0] - c) <= 0.65)) | ((np.abs(R[:, 0] - c) <= 0.2) & (np.abs(R[:, 1] - h) <= 0.05))) & (np.arange(len(R)) != i)
        sat[i] = bool(m.any() and Hh[m].max() >= 10 * Hh[i])
    n13 = ((tab["CCH_diag"] >= 40).astype(int) + (tab["HCCH_diag"] >= 40) + (tab["CCH_partners"] >= 1) + (tab["HCCH_partners"] >= 1))
    strong = (tab["HCCH_diag"] >= 200) | (tab["CCH_diag"] >= 100)
    ridge = t1_ridge(R[:, 0], R[:, 1], Hh) if len(R) else np.zeros(0, bool)       # a strong TOCSY diagonal does not override it (the cubes have the ridge too)
    if level == "weak":
        keep = (~sat | strong) & (((n13 >= min(2, navail)) & (navail > 0)) | ((n13 >= 1) & hint) | strong) & ~ridge
    elif level == "strict":
        keep = ~sat & ((n13 >= 3) | ((n13 >= 2) & hint) | strong) & ~ridge
    else:
        keep = (~sat | strong) & ((n13 >= 3) | ((n13 >= 2) & hint) | strong) & ~ridge
    tab.update(hint=hint, satellite=sat, n13=n13, strong=strong, ridge=ridge, keep=keep, rule=level, n_evidence=navail)
    return R[keep], tab, cal


class _Negated:
    def __init__(self, S):
        self.axes, self.data = S.axes, -np.asarray(S.data)


DECOY_FDR = 0.10
P_FLOOR = 0.5


def decoy_threshold(S, kind: str, roots_spec: np.ndarray, prob=None, partner_ref: Optional[np.ndarray] = None, target: float = DECOY_FDR, floor: float = P_FLOOR,
                    diag_min: Optional[float] = None) -> dict:
    """The table threshold of THIS spectrum from its own decoys: decoys = the same strip picking on the
    NEGATED cube (``S`` as read here, e.g. ``oriented``; cross peaks have the sign of the diagonal, noise / t1 noise / truncation ripple both signs); a negative maximum with
    a stronger positive value in the same partner plane (heavy +-1, root 1H +-8 points) is that peak's dispersive lobe, not a decoy. FDR(t) = decoys / targets with P >= t,
    off the diagonal. p = max(floor, the lowest t with FDR <= target), the floor when no t reaches it; flag when the FDR is still > target at P 0.9 (negative features that
    are not lobes, or strips at noise roots: check the phase / the roots; the threshold stays at the floor: a stricter one removed real peaks that NOEmatch / CNA-NOE need). ``prob``: the model (default this module's ``probability`` for ``kind``)."""
    prob = prob or (lambda c: probability(c, kind))
    dlim = diag_min if diag_min is not None else (0.03 if kind == "HCCH" else 0.4)     # off the diagonal (NOESY 0.06)
    ct, _ = candidates(S, kind, roots_spec, partner_ref=partner_ref)
    cd, _ = candidates(_Negated(S), kind, roots_spec, partner_ref=partner_ref)
    A, D = S.axes, S.data
    lobe = np.zeros(len(cd["x"]), bool)
    for q, (r, x) in enumerate(zip(cd["root"], cd["x"])):
        i = int(round((A[0].hi_ppm - x) / A[0].dppm))
        i1 = int(round((A[1].hi_ppm - roots_spec[r, 0]) / A[1].dppm))
        i2 = int(round((A[2].hi_ppm - roots_spec[r, 1]) / A[2].dppm))
        if 0 <= i < A[0].n:
            lobe[q] = float(np.max(D[i, max(i1 - 1, 0):i1 + 2, max(i2 - 8, 0):i2 + 9])) > abs(float(cd["height"][q]))
    pt = prob(ct)[ct["diag"] >= dlim] if len(ct["x"]) else np.zeros(0)
    pd = prob(cd)[(cd["diag"] >= dlim) & ~lobe] if len(cd["x"]) else np.zeros(0)
    fdr = lambda t: float((pd >= t).sum()) / max(int((pt >= t).sum()), 1)
    ok = [t for t in np.arange(0.05, 0.995, 0.01) if fdr(t) <= target]
    p = max(floor, float(ok[0])) if ok else floor          # flagged: warn, keep the floor (a stricter threshold removed real peaks the NOE pattern assignment needed)
    curve = [dict(p=round(float(t), 2), n=int((pt >= t).sum()), fdr=round(fdr(t), 3)) for t in np.arange(0.3, 0.951, 0.05)]
    return dict(p=round(p, 2), fdr_at_p=round(fdr(p), 3), fdr={"0.5": round(fdr(0.5), 3), "0.7": round(fdr(0.7), 3), "0.9": round(fdr(0.9), 3)},
                flag=fdr(0.9) > target, n_targets=int(len(pt)), n_decoys=int(len(pd)), n_lobes=int(lobe.sum()), curve=curve)
