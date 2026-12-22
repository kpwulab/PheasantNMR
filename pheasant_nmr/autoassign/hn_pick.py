"""Automatic peak picking of the HN-based 3D spectra at the 15N-HSQC peaks, each peak with a probability (author; principles: calibration first, probabilities).

1. Roots: the peaks of the processed 15N-HSQC spectrum (Pheasant CLIP picking), not a person's list.
2. Calibration first: every 3D's (15N, HN) projection is picked and laid onto the roots (offsets; the referencing difference as a hypothesis is not needed for 15N /
   1H here: it is tested by the grid).
3. Per root: the strip along the 3D's other axis (13C, 1H or 15N) at the root (+-1 15N plane, +-2 HN points, the value of largest magnitude: CB peaks of an HNCACB /
   CBCANH are negative); maxima of |strip| >= K x the strip's own noise with a prominence; features below; a logistic model per class of experiment gives P(real).
The rows keep the sign of the height (SpinWeave uses it)."""
from __future__ import annotations

import os

import numpy as np

FEATURES = ("log_snr", "log_prom", "width", "centred", "rel_height", "rank", "n_in_strip", "negative", "crowd", "opp")
# opp: the strongest opposite-sign value next to the maximum (partner +-2, 15N +-1, HN +-8 points) / its height: > ~1 = a lobe of a phase error or a
# truncation ripple next to a much stronger peak
CLASS = {"HNCA": "C", "HNcoCA": "C", "CBCANH": "C", "CBCAcoNH": "C", "HNCACBi": "C", "CcoNH": "C", "HNCO": "CO", "HNcaCO": "CO", "HcoNH": "H", "HBHAcoNH": "H", "HBHANH": "H", "TOCSY": "H", "HNCANNH": "N"}
SIGNED = ("CBCANH", "HNCACBi", "HBHANH")                # HBHANH: HA and HB of opposite sign when the pulse program says so (autoprocess core.hbha_rule)
_MODEL = None


def _pt(ax, ppm):
    return (ax.hi_ppm - np.asarray(ppm, float)) / ax.dppm


def roots_15n(hsqc_spec, mult: float = 6.0, contrast: float = 10.0) -> np.ndarray:
    """(N, H) of the peaks of a processed 15N-HSQC (CLIP picking, positive only)"""
    from .. import picking
    ax = hsqc_spec.axes
    labs = [a.label for a in ax]
    iN = labs.index("15N")
    D = np.asarray(hsqc_spec.data, float)
    if iN != 0:
        D = D.T
        ax = ax[::-1]
    pk = picking.pick(D, [ax[0], ax[1]], mult=mult, contrast=contrast, sign=1)
    return np.array([[q["pos"][0], q["pos"][1]] for q in pk["peaks"]]) if pk["peaks"] else np.zeros((0, 2))


DIAGONAL_KINDS = ("TOCSY", "NOESY")


def calibrate(cube, roots: np.ndarray, kind: str = None, points_only: bool = False):
    """(dN, dH, n): offsets to ADD to the roots to put them on the cube, from the cube's (15N, HN) projection picked and laid onto the roots. ``kind``: the experiment;
    the HN diagonal plane is used only for a 15N-TOCSY / NOESY (ICV68 H(CCO)NH job 28 has its indirect 1H up to 8.73 ppm and was taken for one by the
    old 1H-range rule: 15N +0.29 instead of 0.00); without ``kind`` the old rule (indirect 1H reaching 9.5 ppm). ``points_only``: the picked (15N, HN) map peaks
    themselves (picking._roots_for: the TROSY / HSQC corner)"""
    from .. import picking
    from .sidechain13c import align_offset
    A = cube.axes
    diag = (kind in DIAGONAL_KINDS) if kind else (A[0].label == "1H" and A[0].hi_ppm > 9.5)
    if A[0].label == "1H" and diag:                                    # a 15N-TOCSY / NOESY: the HN diagonal plane (partner 1H = HN) is the (15N, HN) map; the projection is
        hd = A[2].hi_ppm - np.arange(A[2].n) * A[2].dppm                # ruled by water and the diagonal
        k0 = np.clip(np.rint(_pt(A[0], hd)).astype(int), 0, A[0].n - 1)
        Dd = np.asarray(cube.data)
        Pj = np.stack([np.abs(Dd[max(k - 1, 0):k + 2, :, j]).max(0) for j, k in enumerate(k0)], 1)
    else:
        Pj = np.abs(np.asarray(cube.data)).max(axis=0)                  # (15N, HN)
    pk = picking.pick(Pj, [A[1], A[2]], mult=8.0, contrast=5.0, sign=1)
    pts = np.array([[q["pos"][0], q["pos"][1]] for q in pk["peaks"]]) if pk["peaks"] else np.zeros((0, 2))
    if points_only:
        return pts
    if len(pts) < 5:
        return 0.0, 0.0, 0
    dn, dh, n, _ = align_offset(roots, pts, tol=(0.3, 0.02), span=(1.5, 0.1), step=(0.05, 0.005))
    return dn, dh, n


def _width(tr, i):
    half = abs(tr[i]) / 2.0
    lo = i
    while lo > 0 and abs(tr[lo]) > half and np.sign(tr[lo]) == np.sign(tr[i]):
        lo -= 1
    hi = i
    while hi < len(tr) - 1 and abs(tr[hi]) > half and np.sign(tr[hi]) == np.sign(tr[i]):
        hi += 1
    return float(hi - lo)


def ca_sign(cube) -> float:
    """+1 / -1: the factor that makes the CA peaks of an HNCACB-type cube positive (the strongest points at 50 - 60 ppm 13C, below the Ser / Thr CB, by their majority sign);
    a BEST or regular HNCACB saved with its sign turned is read as the others """
    A = cube.axes
    k = next((i for i, a in enumerate(A) if a.label == "13C"), None)
    if k is None:
        return 1.0
    c = A[k].hi_ppm - A[k].dppm * np.arange(A[k].n)
    idx = np.flatnonzero((c >= 50.0) & (c <= 60.0))
    if not len(idx):
        return 1.0
    v = np.take(np.asarray(cube.data), idx, axis=k).ravel()
    top = v[np.argsort(np.abs(v))[-400:]]
    return -1.0 if (top < 0).mean() > 0.6 else 1.0


def candidates(cube, kind: str, roots_spec: np.ndarray, k_sigma: float = 4.0):
    """every maximum of |strip| >= k_sigma x strip noise at every root (on the cube's frame); returns dict(root, x, height (signed), + FEATURES)"""
    A = cube.axes
    D = cube.data
    rows = []
    signed = kind in SIGNED
    flip = ca_sign(cube) if signed else 1.0                           # the analysis wants CA positive, CB negative, whatever sign the cube was saved with
    rng = np.random.default_rng(0)                                     # the cube's noise from its non-zero points (an IST / NUS cube has many exact zeros: a strip MAD can be 0)
    smp = np.asarray(D).reshape(-1)[rng.integers(0, np.asarray(D).size, 400000)]
    smp = np.abs(smp[smp != 0])
    sig = float(1.4826 * np.median(np.abs(smp - np.median(smp)))) if len(smp) else 1.0
    sig = sig or float(np.median(smp)) if len(smp) else 1.0
    for r, (n_, h_) in enumerate(roots_spec):
        p1, p2 = float(_pt(A[1], n_)), float(_pt(A[2], h_))
        if not (1 <= p1 < A[1].n - 2 and 2 <= p2 < A[2].n - 3):
            continue
        i1, i2 = int(round(p1)), int(round(p2))
        box = flip * np.asarray(D[:, i1 - 1:i1 + 2, i2 - 2:i2 + 3], float)
        flat = box.reshape(box.shape[0], -1)
        tr = flat[np.arange(len(flat)), np.abs(flat).argmax(1)]          # the value of largest magnitude in the box, signed
        if not signed:
            tr = np.where(tr > 0, tr, 0.0)
        a = np.abs(tr)
        ss = max(float(1.4826 * np.median(np.abs(a - np.median(a)))), sig)
        mx = [i for i in range(1, len(a) - 1) if a[i] >= k_sigma * ss and a[i] >= a[i - 1] and a[i] >= a[i + 1]
              and a[i] - max(a[max(0, i - 4):i].min(), a[i + 1:i + 5].min()) >= 1.0 * ss]
        if not mx:
            continue
        crowd = int(((np.abs(roots_spec[:, 0] - n_) <= 0.3) & (np.abs(roots_spec[:, 1] - h_) <= 0.02)).sum())
        top = max(a[i] for i in mx)
        order = sorted(mx, key=lambda i: -a[i])
        for i in mx:
            y0, y1, y2 = a[i - 1], a[i], a[i + 1]
            den = y0 - 2 * y1 + y2
            off = float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5)) if den != 0 else 0.0
            x = A[0].hi_ppm - (i + off) * A[0].dppm
            prom = a[i] - max(a[max(0, i - 4):i].min(), a[i + 1:i + 5].min())
            cen = float(abs(D[i, i1, i2]) / np.abs(box[i]).max()) if np.abs(box[i]).max() > 0 else 0.0
            ob = np.asarray(D[max(i - 2, 0):i + 3, max(i1 - 1, 0):i1 + 2, max(i2 - 8, 0):i2 + 9], float)
            opp = min((max(-float(ob.min()), 0.0) if tr[i] > 0 else max(float(ob.max()), 0.0)) / max(a[i], 1e-30), 5.0)
            rows.append([r, x, float(tr[i]), np.log10(max(a[i] / ss, 1e-3)), np.log10(max(prom / ss, 1e-3)), _width(tr, i), cen, a[i] / top, order.index(i), len(mx),
                         float(tr[i] < 0), crowd, opp])
    R = np.array(rows) if rows else np.zeros((0, 3 + len(FEATURES)))
    out = dict(root=R[:, 0].astype(int), x=R[:, 1], height=R[:, 2])
    for k, name in enumerate(FEATURES):
        out[name] = R[:, 3 + k]
    return out


def _model():
    global _MODEL
    if _MODEL is None:
        f = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "hn_pick_model.npz")
        z = np.load(f)
        _MODEL = {k: dict(mu=z[k + "_mu"], sd=z[k + "_sd"], w=z[k + "_w"]) for k in ("C", "CO", "H", "N") if k + "_w" in z}
    return _MODEL


def probability(cand: dict, kind: str) -> np.ndarray:
    if not len(cand["x"]):
        return np.zeros(0)
    m = _model()[CLASS[kind]]
    X = np.column_stack([cand[f] for f in FEATURES])
    z = np.c_[(X - m["mu"]) / m["sd"], np.ones(len(X))] @ m["w"]
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

