"""Side-chain 13C/1H assignment from 13C-HSQC + HCCH-TOCSY (FLYA-like, prototype).

CH-group catalogue = 13C-HSQC peaks plus the (C, H) pairs of diagonal peaks of HCCH-TOCSY / 13C-NOESY that the HSQC list lacks.
Atom = (residue, heavy carbon [, x/y for a methylene proton]); prior = S2CS carbon and proton values (+- uncertainty).
Score(atom, group) = Gaussian fit of (C, H) to the prior
                   + support from independent 15N-edited data of that residue (C(CO)NH carbons, TOCSY/HBHA/H(CCO)NH protons)   [optional]
                   + HCCH-TOCSY connectivity to the other groups of the same residue                                      [second pass]
Global one-to-one assignment with an 'unassigned' option; posterior from the competing groups."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

AROM_RES = ("PHE", "TYR", "TRP", "HIS")


def make_atoms(sites, s2cs, residues):
    """Expand sites to assignable atoms for the given residues.  Returns list of dict."""
    atoms = []
    for k, s in enumerate(sites):
        r, hv, rn = s["res"], s["resname"] and s["heavy"], s["resname"]
        if r not in residues or not s["heavy"].startswith("C"):
            continue
        hv = s["heavy"]
        if rn in AROM_RES and hv not in ("CA", "CB"):
            continue                                              # ring CH is outside the aliphatic HSQC window
        cv = s2cs.get((r, hv), [])
        key = "H" + hv[1:]
        hv_comp = []
        for suf in ("x", "y"):
            hv_comp += s2cs.get((r, key + suf), [])
        single = []
        for suf in ("", "%"):
            single += s2cs.get((r, key + suf), [])
        nH = len(s["members"])
        if cv:
            mc, uc = cv[0]
        else:
            mc, uc = 40.0, 12.0
        def hprior(i):
            if nH == 2 and len(hv_comp) == 2:
                return hv_comp[i]
            if single:
                return single[0]
            if hv_comp:
                return hv_comp[0]
            return (2.0, 1.0)
        if nH == 2:
            for i, tag in enumerate("xy"):
                mh, uh = hprior(i)
                atoms.append(dict(site=k, res=r, resname=rn, heavy=hv, tag=tag, muC=mc, sC=float(np.hypot(uc, 0.7)), muH=mh, sH=float(np.hypot(uh, 0.1))))
        else:
            mh, uh = hprior(0)
            atoms.append(dict(site=k, res=r, resname=rn, heavy=hv, tag="", muC=mc, sC=float(np.hypot(uc, 0.7)), muH=mh, sH=float(np.hypot(uh, 0.1))))
    return atoms


def group_catalog(hsqc, extra_lists, tolC=0.25, tolH=0.02, tols=None, min_lists=1):
    """hsqc (n,3: C,H,height); extra_lists: arrays (m,2: C,H) of diagonal peaks; ``tols`` = the 13C tolerance of each extra list (default ``tolC``: a 3D list has a lower 13C resolution than the HSQC).
    A diagonal peak that no HSQC peak explains starts a candidate group; peaks of different lists within the tolerance are the same candidate, and a candidate becomes a group when it is seen in at
    least ``min_lists`` different lists (a peak of one list alone is more likely noise). -> array (g,3: C,H,from_hsqc)."""
    G = [(c, h, 1.0) for c, h, _ in hsqc]
    base = np.array([(g[0], g[1]) for g in G]) if G else np.zeros((0, 2))
    cand = []                                              # [C, H, set of lists]
    for i, A in enumerate(extra_lists):
        tc = tols[i] if tols else tolC
        for c, h in A:
            if len(base) and bool(((np.abs(base[:, 0] - c) / tc <= 1) & (np.abs(base[:, 1] - h) / tolH <= 1)).any()):
                continue
            for k in cand:
                if abs(c - k[0]) / tc <= 1 and abs(h - k[1]) / tolH <= 1:
                    k[2].add(i)
                    break
            else:
                cand.append([c, h, {i}])
    for c, h, seen in cand:
        if len(seen) >= min_lists:
            G.append((c, h, 0.0))
    return np.array(G)


def partners(toc, G, tolC=0.25, tolH=0.02):
    """toc: array (H_other, C, H_attached, height) calibrated.  -> list over groups of np.array of partner H values."""
    out = [[] for _ in G]
    d = ((toc[:, 1][:, None] - G[None, :, 0]) / tolC) ** 2 + ((toc[:, 2][:, None] - G[None, :, 1]) / tolH) ** 2
    k = d.argmin(1); ok = d[np.arange(len(k)), k] <= 2.0
    for i in np.flatnonzero(ok):
        if abs(toc[i, 0] - toc[i, 2]) > 0.03:
            out[k[i]].append(toc[i, 0])
    return [np.unique(np.round(np.array(v), 2)) if v else np.zeros(0) for v in out]


def partners_c(cch, G, tolC=0.25, tolH=0.02, diag=0.15):
    """cch: array (C attached, C other, H attached, height) calibrated.  -> list over groups of np.array of partner carbon values (the diagonal, |C - C other| < ``diag``, is not a partner)."""
    out = [[] for _ in G]
    d = ((cch[:, 0][:, None] - G[None, :, 0]) / tolC) ** 2 + ((cch[:, 2][:, None] - G[None, :, 1]) / tolH) ** 2
    k = d.argmin(1)
    ok = d[np.arange(len(k)), k] <= 2.0
    for i in np.flatnonzero(ok):
        if abs(cch[i, 0] - cch[i, 1]) > diag:
            out[k[i]].append(cch[i, 1])
    return [np.unique(np.round(np.array(v), 1)) if v else np.zeros(0) for v in out]


def _support(vals, x, tol):
    return len(vals) > 0 and bool(np.min(np.abs(np.asarray(vals) - x)) <= tol)


def score_matrix(atoms, G, Cmeas, Hmeas, use15n, link_bonus=None, wC=3.0, wH=3.0):
    S = np.zeros((len(atoms), len(G)))
    for a, at in enumerate(atoms):
        zc = ((G[:, 0] - at["muC"]) / at["sC"]) ** 2
        zh = ((G[:, 1] - at["muH"]) / at["sH"]) ** 2
        s = -0.5 * zc - 0.5 * zh
        if use15n:
            for g in range(len(G)):
                if _support(Cmeas.get(at["res"], []), G[g, 0], 0.35):
                    s[g] += wC
                if _support(Hmeas.get(at["res"], []), G[g, 1], 0.03):
                    s[g] += wH
        if link_bonus is not None:
            s = s + link_bonus[a]
        S[a] = s
    return S


def assign_global(S, null_score=-4.5, dup_penalty=2.0):
    """Hungarian with an 'unassigned' option; each group may be used by two atoms (overlap) at a penalty."""
    A, Gn = S.shape
    cost = np.concatenate([-S, -S - 0.0 + dup_penalty, np.full((A, A), -null_score)], 1)
    r, c = linear_sum_assignment(cost)
    out = {}
    for a, b in zip(r, c):
        if b < Gn:
            out[a] = (b, False)
        elif b < 2 * Gn:
            out[a] = (b - Gn, True)
    return out


def posterior(S, a, g, null_score=-4.5):
    z = np.exp(S[a] - np.max(S[a]))
    tot = z.sum() + np.exp(null_score - np.max(S[a]))
    return float(z[g] / tot)
