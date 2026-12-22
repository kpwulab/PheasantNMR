"""(H)N(CA)NNH as undirected link evidence between HSQC roots.

Peak = (F1 origin N, F2 detected N, F3 H).  The strip of root s is the set of peaks whose (F2, F3) sit on s.
A non-diagonal F1 value that equals the 15N of another root t says "s and t are sequence neighbours" (d27 = 12.5 ms:
only i-1 / i+1; d27 = 8 ms: the diagonal is anti-phase and the i+-1 peaks are weaker).  No direction.

Link score for the unordered pair {s, t}, summed over the two strips:
    observed:   log(p / q)         missing:   log((1 - p) / (1 - q))
p = detection probability of a true neighbour peak, q = chance that a peak lands on t's 15N by accident
(strip s has m_s partner peaks drawn from the measured density f(N) of partner 15N values).
A root that has no peak at all in this spectrum gives no information (score 0)."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


def strips(pl, roots, tolN=0.15, tolH=0.02):
    """-> list over roots of (partner N values, has_diagonal).  Peaks are assigned to the nearest root."""
    N1, N2, H = pl.xyz[:, 0], pl.xyz[:, 1], pl.xyz[:, 2]
    dN = (N2[:, None] - roots[None, :, 0]) / tolN
    dH = (H[:, None] - roots[None, :, 1]) / tolH
    d = dN ** 2 + dH ** 2
    k = d.argmin(1)
    ok = d[np.arange(len(k)), k] <= 2.0
    out = [dict(par=[], diag=False, n=0) for _ in range(len(roots))]
    for i in np.flatnonzero(ok):
        s = int(k[i]); out[s]["n"] += 1
        if abs(N1[i] - roots[s, 0]) <= tolN:
            out[s]["diag"] = True
        else:
            out[s]["par"].append(float(N1[i]))
    return out


def link_llr(pl, roots, p_detect=0.8, tolN=0.15, tolH=0.02):
    """Symmetric (S, S) log-likelihood-ratio matrix + the raw observation matrix and strip presence."""
    S = len(roots)
    st = strips(pl, roots, tolN, tolH)
    allp = np.array([v for s in st for v in s["par"]])
    g = np.arange(90.0, 140.0, 0.05)
    hist = np.bincount(np.clip(((allp - g[0]) / 0.05).astype(int), 0, len(g) - 1), minlength=len(g)).astype(float)
    f = gaussian_filter1d(hist, 1.0 / 0.05, mode="constant")          # smooth over ~1 ppm
    f = f / (f.sum() * 0.05)                                           # density per ppm
    fN = np.interp(roots[:, 0], g, f)
    present = np.array([s["n"] > 0 for s in st])
    obs = np.zeros((S, S), bool)
    for s in range(S):
        for v in st[s]["par"]:
            obs[s, np.flatnonzero(np.abs(roots[:, 0] - v) <= tolN)] = True
        obs[s, s] = False
    m = np.array([len(s["par"]) for s in st], float)
    q = 1.0 - np.exp(-m[:, None] * fN[None, :] * 2 * tolN)           # q[s, t]: chance that s's strip hits t by accident
    q = np.clip(q, 1e-3, 0.5)
    d = np.where(obs, np.log(p_detect / q), np.log((1 - p_detect) / (1 - q)))
    d = np.where(present[:, None], d, 0.0)
    L = d + d.T                                                       # either strip may carry the evidence
    np.fill_diagonal(L, 0.0)
    return np.clip(L, -6.0, 10.0), obs, present


def discover_roots(hnn_lists, roots, tolN=0.15, tolH=0.02, min_partners=2):
    """Strips that sit on no HSQC root but are confirmed by reciprocity: the strip (N2, H) carries a partner N1 equal to the
    15N of root t, and t's strip carries N2 as partner.  Needs >= min_partners DIFFERENT confirmed neighbours (a residue has
    at most two).  Typical case: an amide outside the HSQC window / missing in the HSQC (here Ala46, 15N 132.9).
    Returns (array of (N, H), list of the neighbour root sets)."""
    cand = []
    for pl in hnn_lists:
        N1, N2, H = pl.xyz[:, 0], pl.xyz[:, 1], pl.xyz[:, 2]
        d = ((N2[:, None] - roots[None, :, 0]) / tolN) ** 2 + ((H[:, None] - roots[None, :, 1]) / tolH) ** 2
        bad = d.min(1) > 2.0
        for i in np.flatnonzero(bad & (np.abs(N1 - N2) > 0.3)):
            for t in np.flatnonzero(np.abs(roots[:, 0] - N1[i]) <= tolN):
                back = np.any((np.abs(N1 - N2[i]) <= tolN) & (np.abs(N2 - roots[t, 0]) <= tolN) & (np.abs(H - roots[t, 1]) <= tolH))
                if back:
                    cand.append((N2[i], H[i], int(t)))
    out, nb = [], []
    used = [False] * len(cand)
    for a in range(len(cand)):
        if used[a]: continue
        grp = [b for b in range(len(cand)) if not used[b] and abs(cand[b][0] - cand[a][0]) <= tolN and abs(cand[b][1] - cand[a][1]) <= tolH]
        for b in grp: used[b] = True
        parts = {cand[b][2] for b in grp}
        if len(parts) >= min_partners:
            out.append((float(np.mean([cand[b][0] for b in grp])), float(np.mean([cand[b][1] for b in grp]))))
            nb.append(parts)
    return np.array(out).reshape(-1, 2), nb


def diag_sign_guess(pl, roots, tolN=0.15, tolH=0.02):
    """Sign of the diagonal (N1 = N2) peaks of a d27 = 8 ms spectrum: +1 / -1 by majority, plus the vote count.
    A non-diagonal partner peak is the reference ('opposite to the partners' = diagonal)."""
    N1, N2, H = pl.xyz[:, 0], pl.xyz[:, 1], pl.xyz[:, 2]
    d = ((N2[:, None] - roots[None, :, 0]) / tolN) ** 2 + ((H[:, None] - roots[None, :, 1]) / tolH) ** 2
    k = d.argmin(1); on = d[np.arange(len(k)), k] <= 2.0
    diag = on & (np.abs(N1 - roots[k, 0]) <= tolN)
    part = on & ~diag
    nd, npart = int((pl.height[diag] < 0).sum()), int((pl.height[part] < 0).sum())
    fd, fp = nd / max(diag.sum(), 1), npart / max(part.sum(), 1)
    return (-1 if fd > fp else 1), dict(diag=int(diag.sum()), diag_neg=nd, partners=int(part.sum()), partners_neg=npart)


def estimate_fold(hnn_lists, roots, tolH=0.02, lo=15.0, hi=45.0):
    """The HSQC / 3D 15N axis can be folded while the HNN is not.  A reciprocity-confirmed strip that is no HSQC root
    (discover_roots) but has the 1H of an HSQC root and a 15N higher by 15-45 ppm is that root seen unfolded; the N
    difference is the fold width of the HSQC/3D 15N axis.  Returns (F, n_support) or (0, 0)."""
    new, _ = discover_roots(hnn_lists, roots)
    votes = []
    for n, h in new:
        for r in np.flatnonzero(np.abs(roots[:, 1] - h) <= tolH):
            if lo <= n - roots[r, 0] <= hi:
                votes.append(n - roots[r, 0])
    if not votes:
        return 0.0, 0
    return float(np.median(votes)), len(votes)


def unfold(pl, roots, F, margin=1.0):
    q = pl.copy()
    top = roots[:, 0].max() + margin
    for ax in (0, 1):
        m = q.xyz[:, ax] > top
        q.xyz[m, ax] -= F
    return q
