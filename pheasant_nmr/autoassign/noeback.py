"""Back-calculation of the amide-proton NOE network from a structure ensemble, and its comparison with a 15N-NOESY-HSQC.

Sites = groups of protons on one heavy atom (HA, HB1+HB2, methyl HD11-13, ...); the effective distance of a strip's amide
proton to a site is r_eff = ( sum_members < r^-6 >_ensemble )^(-1/6).  A site has a shift prior: the S2CS prediction (value +- its
uncertainty; both entries of a diastereotopic pair) or, where S2CS has no entry (many methyls), a typical value; a site whose shift
was MEASURED (TOCSY / HBHA(CO)NH / H(CCO)NH) is 'resolved'.  An observed NOE peak is explained by the sites within the contact
cutoff whose shift distribution covers it; unexplained peaks and unseen expected contacts are the two failure counts."""
from __future__ import annotations

import numpy as np
from collections import defaultdict
from scipy.optimize import linear_sum_assignment

FALLBACK = {   # (residue, heavy atom) -> (mean, sd) used where S2CS has no proton entry (approximate, recalled)
    ("ILE", "CG2"): (0.85, 0.25), ("ILE", "CD1"): (0.75, 0.25), ("VAL", "CG1"): (0.9, 0.25), ("VAL", "CG2"): (0.9, 0.25),
    ("LEU", "CD1"): (0.85, 0.25), ("LEU", "CD2"): (0.85, 0.25), ("THR", "CG2"): (1.15, 0.2), ("ALA", "CB"): (1.38, 0.2),
    ("MET", "CE"): (2.0, 0.2), ("LYS", "NZ"): (7.5, 0.5),
}
AROM = (7.1, 0.7)


def load_ensemble(pdb):
    models, cur = [], []
    names = None
    for ln in open(pdb):
        if ln.startswith("ENDMDL"):
            models.append(cur); cur = []
        elif ln.startswith("ATOM"):
            cur.append((int(ln[22:26]), ln[17:20].strip(), ln[12:16].strip(), float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
    if cur: models.append(cur)
    meta = [(a, b, c) for a, b, c, *_ in models[0]]
    X = np.array([[[x, y, z] for *_, x, y, z in m] for m in models])
    return meta, X


def build_sites(meta, X):
    """-> list of dict(res, resname, heavy, members(indices), hn(bool))"""
    heavy_idx = [i for i, (_, _, n) in enumerate(meta) if not n.startswith("H")]
    h_idx = [i for i, (_, _, n) in enumerate(meta) if n.startswith("H")]
    sites = defaultdict(list)
    for h in h_idx:
        r = meta[h][0]
        cand = [i for i in heavy_idx if meta[i][0] == r or abs(meta[i][0] - r) <= 1]
        d = np.linalg.norm(X[0, cand] - X[0, h], axis=1)
        k = int(np.argmin(d))
        if d[k] > 1.35:
            continue
        sites[(r, meta[cand[k]][2])].append(h)
    out = []
    for (r, hv), mem in sorted(sites.items()):
        rn = next(m[1] for m in meta if m[0] == r)
        out.append(dict(res=r, resname=rn, heavy=hv, members=mem))
    return out


def reff_matrix(X, sites, hn_atoms):
    """R[i_strip_residue][site] effective distance (A) from the amide proton of each residue to each site."""
    out = {}
    for r, a in hn_atoms.items():
        d = np.linalg.norm(X[:, None, :, :] - X[:, a][:, None, None, :], axis=-1)[:, 0, :]     # (models, atoms)
        row = np.zeros(len(sites))
        for k, s in enumerate(sites):
            m = np.array(s["members"])
            if a in m:
                row[k] = np.inf if len(m) == 1 else np.inf   # own amide proton
                continue
            row[k] = (np.sum(np.mean(d[:, m] ** -6.0, axis=0))) ** (-1.0 / 6.0)
        out[r] = row
    return out


def read_s2cs(nef, carbons=False):
    sh = defaultdict(list)
    on = False
    for ln in open(nef):
        p = ln.split()
        if len(p) >= 7 and p[0] == "A" and p[1].isdigit() and (p[3][0] in "HN" or (carbons and p[3][0] == "C")) and p[4] != ".":
            try:
                sh[(int(p[1]), p[3])].append((float(p[4]), float(p[5])))
            except ValueError:
                pass
    return sh


def site_prior(site, s2cs):
    """list of (mean, sd) components for this site."""
    r, hv, rn = site["res"], site["heavy"], site["resname"]
    key = "H" if hv == "N" else "H" + hv[1:]
    comps = []
    for suf in ("", "x", "y", "%"):
        for v, u in s2cs.get((r, key + suf), []):
            comps.append((v, max(u, 0.12)))
    if comps:
        return comps, "S2CS"
    if (rn, hv) in FALLBACK:
        return [FALLBACK[(rn, hv)]], "typical"
    if hv.startswith("C") and rn in ("PHE", "TYR", "TRP", "HIS") and hv not in ("CA", "CB"):
        return [AROM], "aromatic"
    return [(2.0, 1.2)], "broad"


def match_measured(sites, priors, measured, tol_sd=3.0):
    """Assign measured aliphatic 1H values of a residue to its sites (one-to-one, by closeness to the prior)."""
    out = {}
    for r, vals in measured.items():
        idx = [k for k, s in enumerate(sites) if s["res"] == r and s["heavy"] != "N"
               and s["heavy"] in ("CA", "CB", "CG", "CG1", "CG2", "CD", "CD1", "CD2", "CE")]
        if not idx or len(vals) == 0:
            continue
        cost = np.full((len(vals), len(idx)), 1e3)
        for a, v in enumerate(vals):
            for b, k in enumerate(idx):
                cost[a, b] = min(abs(v - mu) / sd for mu, sd in priors[k][0])
        ri, ci = linear_sum_assignment(cost)
        for a, b in zip(ri, ci):
            if cost[a, b] <= tol_sd:
                out[idx[b]] = float(vals[a])
    return out
