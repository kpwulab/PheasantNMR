"""Side-chain proton evidence (15N-TOCSY-HSQC, HBHA(CO)NH, H(CCO)NH) and 15N-NOESY-HSQC link evidence.

Strip of root s = peaks of a list whose (N, H) sit on s.
  own(s)  : aliphatic 1H of residue i   - TOCSY-HSQC (diagonal removed)
  prev(s) : aliphatic 1H of residue i-1 - HBHA(CO)NH  u  H(CCO)NH
Residue fingerprint: for position j, own(s) must show the expected shifts of seq[j], prev(s) those of seq[j-1] (presence
score like the carbon evidence; peaks that fit nothing are a mild penalty).
Link s -> t (t is the next residue): own(s) values reappear in prev(t)  (two-sided check, as for 13C).
NOESY: sequential contacts without any structure - HN(i)-HN(i+-1) (undirected) and Ha(i-1)-HN(i) (directed).
Expected shifts are approximate BMRB-type averages recalled from memory (NOT re-verified)."""
from __future__ import annotations

import numpy as np

from .spinsys import merge_close

# aliphatic 1H shifts per residue type (ppm): Ha first, then Hb, Hg, Hd, He ...
H_EXP = {
    "A": [4.26, 1.36], "R": [4.30, 1.79, 1.62, 3.12], "N": [4.66, 2.80], "D": [4.58, 2.68], "C": [4.69, 2.96],
    "Q": [4.27, 2.00, 2.33], "E": [4.25, 2.00, 2.28], "G": [3.97], "H": [4.62, 3.12], "I": [4.17, 1.78, 1.30, 0.82, 0.74],
    "L": [4.31, 1.62, 1.52, 0.82], "K": [4.27, 1.78, 1.40, 1.64, 2.95], "M": [4.40, 2.02, 2.50, 2.0], "F": [4.62, 3.00],
    "P": [4.40, 2.00, 1.93, 3.6], "S": [4.45, 3.84], "T": [4.45, 4.20, 1.15], "W": [4.65, 3.18], "Y": [4.58, 2.90],
    "V": [4.18, 2.03, 0.93],
}
HA_SS = {"H": -0.39, "E": 0.37, "C": 0.0}          # Ha secondary shift (helix / strand), approximate
HLO, HHI = 0.3, 6.2                                 # aliphatic window


def _merge(v, tol=0.02):
    v = np.asarray(v, float)
    return merge_close(v, tol) if v.size else v


def strips(pl, roots, ax_other, tolN=0.12, tolH=0.015, diag_tol=0.05, drop_diag=True):
    """Per root: array of values of the third axis ``ax_other`` (0) of every peak on that root's strip."""
    N, H, X = pl.xyz[:, 1], pl.xyz[:, 2], pl.xyz[:, 0]
    d = ((N[:, None] - roots[None, :, 0]) / tolN) ** 2 + ((H[:, None] - roots[None, :, 1]) / tolH) ** 2
    k = d.argmin(1)
    ok = d[np.arange(len(k)), k] <= 2.0
    out = [[] for _ in roots]
    for i in np.flatnonzero(ok):
        s = int(k[i])
        if drop_diag and abs(X[i] - roots[s, 1]) <= diag_tol:
            continue
        out[s].append(float(X[i]))
    return [np.array(v) for v in out]


def collect(cl, roots):
    """cl = calibrated side-chain lists (dict kind -> PeakList).  Returns dict of per-root candidate arrays."""
    own = strips(cl["TOCSY"], roots, 0) if "TOCSY" in cl else [np.zeros(0)] * len(roots)
    own = [_merge(v[(v >= HLO) & (v <= HHI)]) for v in own]
    prev = [[] for _ in roots]
    for k in ("HBHAcoNH", "HcoNH"):
        if k in cl:
            for s, v in enumerate(strips(cl[k], roots, 0)):
                prev[s].extend(v[(v >= HLO) & (v <= HHI)].tolist())
    prev = [_merge(np.array(v)) for v in prev]
    hbha = [_merge(v[(v >= HLO) & (v <= HHI)]) for v in strips(cl["HBHAcoNH"], roots, 0)] if "HBHAcoNH" in cl else None      # HA / HB alone (side chains v3: the anchors)
    hbn = [_merge(v[(v >= HLO) & (v <= HHI)]) for v in strips(cl["HBHANH"], roots, 0)] if "HBHANH" in cl else None      # HBHANH, HA / HB of i AND i-1 (split per residue in sidechain13c)
    noe = strips(cl["NOESY"], roots, 0, diag_tol=0.02) if "NOESY" in cl else [np.zeros(0)] * len(roots)
    return dict(own=own, prev=prev, hbha=hbha, hbn=hbn, noe=[_merge(v, 0.015) for v in noe])


def _score(cands, expected, sigma=0.22, p=0.8, lam=0.3, cap=4):
    """Log-score that the candidate set shows the expected shifts (presence) minus a mild penalty for peaks that fit nothing."""
    if len(cands) == 0:
        return -1.0 * len(expected)                 # nothing seen: expected peaks missing
    rho = len(cands) / (HHI - HLO)
    sc = 0.0
    for e in expected:
        dens = np.sum(np.exp(-0.5 * ((cands - e) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi)))
        sc += np.log((1 - p) + p * dens / rho)
    far = np.min(np.abs(cands[:, None] - np.array(expected)[None, :]), 1) > 0.35
    return sc - lam * min(int(far.sum()), cap)


def proton_energy(col, seq, ss=None, w_own=1.0, w_prev=1.0):
    """E[s, j] (energy, lower is better)."""
    S = len(col["own"]); P = len(seq)
    aas = sorted(H_EXP)
    def exp_for(a, j):
        e = list(H_EXP[a])
        if ss is not None and j is not None:
            e[0] = e[0] + HA_SS[ss[j]]
        return e
    E = np.zeros((S, P))
    for s in range(S):
        for j in range(P):
            a = seq[j]
            sc = 0.0
            if a in H_EXP and len(col["own"][s]):
                sc += w_own * _score(col["own"][s], exp_for(a, j))
            if j > 0 and seq[j - 1] in H_EXP and len(col["prev"][s]):
                sc += w_prev * _score(col["prev"][s], exp_for(seq[j - 1], j - 1))
            E[s, j] = -sc
    return E


def proton_link(col, tol=0.03, p=0.7, floor=-4.0):
    """Directed link energy matrix: A[s, t] = -LLR that own(s) reappears in prev(t) (t is residue i+1 of s)."""
    S = len(col["own"])
    allv = np.concatenate([v for v in col["prev"] if len(v)]) if any(len(v) for v in col["prev"]) else np.zeros(1)
    g = np.arange(HLO, HHI, 0.02)
    hist = np.histogram(allv, bins=np.append(g, g[-1] + 0.02))[0].astype(float)
    from scipy.ndimage import gaussian_filter1d
    f = gaussian_filter1d(hist, 0.1 / 0.02, mode="constant"); f = f / max(f.sum() * 0.02, 1e-9)
    A = np.zeros((S, S))
    for s in range(S):
        a = col["own"][s]
        if len(a) == 0:
            continue
        fa = np.interp(a, g, f)
        for t in range(S):
            if t == s:
                continue
            b = col["prev"][t]
            if len(b) == 0:
                continue
            q = np.clip(1 - np.exp(-len(b) * 2 * tol * fa), 1e-3, 0.6)
            m = np.min(np.abs(a[:, None] - b[None, :]), 1) <= tol
            l = np.where(m, np.log(p / q), np.log((1 - p) / (1 - q)))
            A[s, t] = -(np.sum(l[m]) + max(np.sum(l[~m]), floor))
    np.fill_diagonal(A, 6.0)
    return np.clip(A, -12.0, 6.0)


def noe_link(col, tocsy_own, roots, tol=0.03, p_nn=0.5, p_an=0.65):
    """Returns (E_nn symmetric, E_an directed) energies.  NN: strip s shows the amide proton of t (either way).
    AN: strip t shows a Ha-region value of s's own protons (s is residue i-1 of t)."""
    S = len(roots)
    noe = col["noe"]
    # NN
    hit = np.zeros((S, S), bool)
    for s in range(S):
        if len(noe[s]):
            hit[s] = np.min(np.abs(noe[s][:, None] - roots[None, :, 1]), 0) <= tol
        hit[s, s] = False
    sym = hit | hit.T
    q = sym[~np.eye(S, dtype=bool)].mean()
    q = float(np.clip(q, 0.01, 0.5))
    nn = np.where(sym, np.log(p_nn / q), np.log((1 - p_nn) / (1 - q)))
    nn = np.where(hit & hit.T, nn + 0.7, nn)                           # mutual observation is worth more
    np.fill_diagonal(nn, 0.0)
    # AN: s -> t means s is i-1: strip t (NOE) contains a Ha-like value of own(s)
    an = np.zeros((S, S))
    for t in range(S):
        n = noe[t][(noe[t] >= 3.3) & (noe[t] <= 5.9)]
        lam = max(len(n), 1) / 2.6
        qt = float(np.clip(1 - np.exp(-lam * 2 * tol), 0.01, 0.6))
        for s in range(S):
            a = col["own"][s]
            a = a[(a >= 3.3) & (a <= 5.9)]
            if s == t or len(a) == 0 or len(n) == 0:
                continue
            m = bool((np.abs(a[:, None] - n[None, :]).min(1) <= tol).any())
            an[s, t] = np.log(p_an / qt) if m else np.log((1 - p_an) / (1 - qt))
    return -nn, -an                                                    # energies
