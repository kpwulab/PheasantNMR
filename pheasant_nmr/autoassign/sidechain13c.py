"""Side-chain 13C / 1H assignment on top of a backbone assignment (FLYA-like).

Evidence: the 13C-HSQC (the CH groups), the HCCH-TOCSY (which CH groups share a spin system), and, per residue of the backbone assignment, the carbons of the C(CO)NH and the protons of the
15N-TOCSY-HSQC / HBHA(CO)NH / H(CCO)NH of its root.  Priors: the S2CS prediction (NEF of the S2CS tab) of every aliphatic C and H.  The method is ``cside`` (one-to-one assignment with an
'unassigned' option); this module builds its inputs without any constant found by hand: the offsets of the 13C axes of the lists are estimated from the data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import cside as CS, sidechain as SC

REF_DC, REF_DH = 2.70, 0.035                 # nominal Bruker vs DSS (water + temperature referencing, IUPAC Xi; pheasant_nmr/reference.py): 13C, 1H (ppm)
from .calibrate import calibrate
from .noeback import read_s2cs

THREE = dict(A="ALA", R="ARG", N="ASN", D="ASP", C="CYS", Q="GLN", E="GLU", G="GLY", H="HIS", I="ILE", L="LEU", K="LYS", M="MET", F="PHE", P="PRO", S="SER", T="THR", W="TRP", Y="TYR", V="VAL")
# aliphatic CH carbons of every residue type and their number of protons
CH = {
    "A": dict(CA=1, CB=3), "R": dict(CA=1, CB=2, CG=2, CD=2), "N": dict(CA=1, CB=2), "D": dict(CA=1, CB=2), "C": dict(CA=1, CB=2), "Q": dict(CA=1, CB=2, CG=2), "E": dict(CA=1, CB=2, CG=2),
    "G": dict(CA=2), "H": dict(CA=1, CB=2), "I": dict(CA=1, CB=1, CG1=2, CG2=3, CD1=3), "L": dict(CA=1, CB=2, CG=1, CD1=3, CD2=3), "K": dict(CA=1, CB=2, CG=2, CD=2, CE=2),
    "M": dict(CA=1, CB=2, CG=2, CE=3), "F": dict(CA=1, CB=2), "P": dict(CA=1, CB=2, CG=2, CD=2), "S": dict(CA=1, CB=2), "T": dict(CA=1, CB=1, CG2=3), "W": dict(CA=1, CB=2),
    "Y": dict(CA=1, CB=2), "V": dict(CA=1, CB=1, CG1=3, CG2=3),
}


def sites_for(seq: str, residues, first: int = 1) -> List[dict]:
    """The CH groups of the residues (numbers as in the assignment) in the form of ``cside.make_atoms``: ``members`` is only used for its length (2 = a methylene pair x / y)."""
    out = []
    for j, aa in enumerate(seq):
        r = j + first
        if r not in residues:
            continue
        for hv, n in CH[aa].items():
            out.append(dict(res=r, resname=THREE[aa], heavy=hv, members=list(range(n))))
    return out


def _mode(d, lo, hi, w=0.4):
    """The most populated value of ``d`` between ``lo`` and ``hi`` (window ``w``): (median of its window, count)."""
    d = np.asarray(d, float)
    d = d[(d > lo) & (d < hi)]
    if len(d) < 5:
        return 0.0, len(d)
    best = max(d, key=lambda x: int((np.abs(d - x) <= w).sum()))
    sel = d[np.abs(d - best) <= w]
    return float(np.median(sel)), len(sel)


def align_offset(points: np.ndarray, ref: np.ndarray, tol=(0.3, 0.02), span=(5.0, 0.1), step=(0.1, 0.01)) -> tuple:
    """Constant (dC, dH) to add to ``points`` (n,2: C, H) so that most of them sit on a point of ``ref`` (m,2): the grid offset with most matches within ``tol`` (the span is wide: the 13C axis of
    a spectrum that was referenced differently can be a few ppm off), refined by the median of the matched differences. Returns (dC, dH, n_matched, sd_C), ``sd_C`` = the robust spread
    (1.48 x MAD) of the carbon differences of the matched peaks.
    first by the isolated peaks (align_isolated, the way a person aligns two spectra); the grid below only when too few isolated peaks agree. In a crowded list the
    grid count can have two maxima on either side of the true offset (+-tol): ICV84 HNCACB took +0.50, one median step +0.36, true +0.27; the median step is now repeated."""
    r = align_isolated(points, ref, tol=tol, span=span)
    if r["how"]:
        return r["dc"], r["dh"], r["n"], r["sd"]
    best = (0.0, 0.0, -1)
    pc = points[:, 0][:, None] - ref[None, :, 0]                  # all differences once: points - ref
    ph = points[:, 1][:, None] - ref[None, :, 1]
    for dc in np.arange(-span[0], span[0] + 1e-9, step[0]):
        okc = np.abs(pc + dc) <= tol[0]
        for dh in np.arange(-span[1], span[1] + 1e-9, step[1]):
            n = int(((okc & (np.abs(ph + dh) <= tol[1])).any(1)).sum())
            if n > best[2] or (n == best[2] and abs(dc) + abs(dh) < abs(best[0]) + abs(best[1])):
                best = (float(dc), float(dh), n)
    # (calibration first): the known referencing differences are explicit hypotheses (0; nominal vs DSS = 13C 2.70, 1H 0.035 ppm, same sign). In a crowded list many
    # grid offsets match almost as many peaks; a hypothesis within 5 % of the best grid count is taken (it has a physical reason, the grid maximum may not)
    def count(dc_, dh_):
        return int(((np.abs(pc + dc_) <= tol[0]) & (np.abs(ph + dh_) <= tol[1])).any(1).sum())
    hyp = [(0.0, 0.0), (REF_DC, REF_DH), (-REF_DC, -REF_DH)]
    nh = [count(*h) for h in hyp]
    i = int(np.argmax(nh))
    if nh[i] >= 0.95 * best[2] and nh[i] > 0:
        best = (hyp[i][0], hyp[i][1], nh[i])
    dc, dh, _ = best
    sd, n = 0.0, 0
    for _ in range(10):                                           # the median step, repeated until it settles
        p = points + np.array([dc, dh])
        d = ((p[:, None, 0] - ref[None, :, 0]) / tol[0]) ** 2 + ((p[:, None, 1] - ref[None, :, 1]) / tol[1]) ** 2
        k = d.argmin(1)
        ok = d[np.arange(len(k)), k] <= 1.0
        n = int(ok.sum())
        if n < 3:
            break
        diff = ref[k[ok]] - p[ok]
        mc, mh = float(np.median(diff[:, 0])), float(np.median(diff[:, 1]))
        dc, dh = dc + mc, dh + mh
        sd = float(1.4826 * np.median(np.abs(diff[:, 0] - mc)))
        if abs(mc) < 1e-3 * tol[0] and abs(mh) < 1e-3 * tol[1]:
            break
    return dc, dh, n, sd


def align_isolated(points: np.ndarray, ref: np.ndarray, tol=(0.3, 0.02), span=(5.0, 0.1), iso=None, clus=None, min_agree: int = 3) -> dict:
    """The offset (dC, dH) to add to ``points`` so that they sit on ``ref``, found the way a person does it: only the isolated points (no other point within ``iso``) vote; every peak of ``ref`` within ``span`` of an isolated point is one vote
    (its offset); the offset that the most isolated points agree on (within ``clus``) is taken, then refined on all points by the median of the matched differences, repeated
    until it settles (one median step can stop half way: ICV84 HNCACB +0.36 instead of +0.27). The known referencing differences (0; nominal vs DSS 2.70 / 0.035,
    same sign) are taken when as many isolated points agree on them (95 %). ``slope_c`` / ``slope_h``: the change of the offset across the points used (ppm); a constant offset
    has none, a referencing or spectral-width error does. Returns dict(dc, dh, n (matched after refinement), sd, n_iso, n_agree, slope_c, slope_h, how); ``how`` 'isolated', or
    None when fewer than ``min_agree`` (and 20 % of the isolated points) agree - the caller falls back to align_offset."""
    P, Q = np.asarray(points, float), np.asarray(ref, float)
    iso = iso or (max(0.5, 1.5 * tol[0]), max(0.05, 2.5 * tol[1]))
    clus = clus or (tol[0] / 3.0, tol[1] / 3.0)
    out = dict(dc=0.0, dh=0.0, n=0, sd=0.0, n_iso=0, n_agree=0, slope_c=0.0, slope_h=0.0, how=None)
    if len(P) < min_agree or len(Q) < min_agree:
        return out
    near = (np.abs(P[:, None, 0] - P[None, :, 0]) < iso[0]) & (np.abs(P[:, None, 1] - P[None, :, 1]) < iso[1])
    I = np.flatnonzero(near.sum(1) == 1)                                   # only itself within iso
    out["n_iso"] = int(len(I))
    if len(I) < min_agree:
        return out
    dC = Q[None, :, 0] - P[I, None, 0]
    dH = Q[None, :, 1] - P[I, None, 1]
    vi, vj = np.nonzero((np.abs(dC) <= span[0]) & (np.abs(dH) <= span[1]))    # votes: (isolated point, ref peak)
    if not len(vi):
        return out
    V = np.c_[dC[vi, vj], dH[vi, vj]]

    def support(c):
        ok = (np.abs(V[:, 0] - c[0]) <= clus[0]) & (np.abs(V[:, 1] - c[1]) <= clus[1])
        return len(np.unique(vi[ok])), ok
    sup = np.array([support(v)[0] for v in V])
    cand = np.flatnonzero(sup == sup.max())
    b = cand[np.argmin(np.abs(V[cand, 0]) / tol[0] + np.abs(V[cand, 1]) / tol[1])]
    n_agree, ok = support(V[b])
    centre = np.median(V[ok], axis=0)
    for h in ((0.0, 0.0), (REF_DC, REF_DH), (-REF_DC, -REF_DH)):          # a known referencing difference, when (nearly) as many agree
        nh, okh = support(h)
        if nh > 0 and nh >= 0.95 * n_agree and (abs(h[0] - centre[0]) > clus[0] or abs(h[1] - centre[1]) > clus[1]):
            n_agree, ok, centre = nh, okh, np.median(V[okh], axis=0)
            break
    out["n_agree"] = int(n_agree)
    if n_agree < max(min_agree, 0.2 * len(I)):
        return out
    pv = P[I][vi[ok]]
    if len(pv) >= 3 and np.ptp(pv[:, 0]) > 0 and np.ptp(pv[:, 1]) > 0:
        out["slope_c"] = float(np.polyfit(pv[:, 0], V[ok, 0], 1)[0] * np.ptp(pv[:, 0]))
        out["slope_h"] = float(np.polyfit(pv[:, 1], V[ok, 1], 1)[0] * np.ptp(pv[:, 1]))
    dc, dh = float(centre[0]), float(centre[1])
    n, sd = 0, 0.0
    for _ in range(10):                                                    # the median step, repeated until it settles
        p = P + np.array([dc, dh])
        d = ((p[:, None, 0] - Q[None, :, 0]) / tol[0]) ** 2 + ((p[:, None, 1] - Q[None, :, 1]) / tol[1]) ** 2
        k = d.argmin(1)
        m = d[np.arange(len(k)), k] <= 1.0
        n = int(m.sum())
        if n < 3:
            break
        diff = Q[k[m]] - p[m]
        mc, mh = float(np.median(diff[:, 0])), float(np.median(diff[:, 1]))
        sd = float(1.4826 * np.median(np.abs(diff[:, 0] - mc)))
        dc, dh = dc + mc, dh + mh
        if abs(mc) < 1e-3 * tol[0] and abs(mh) < 1e-3 * tol[1]:
            break
    out.update(dc=dc, dh=dh, n=n, sd=sd, how="isolated")
    return out


def list_tolerance(sd: float) -> float:
    """The 13C tolerance for matching a peak of a 3D list to a group: 2 x the spread found against the HSQC, between 0.2 and 0.5 ppm."""
    return float(np.clip(2.0 * sd, 0.2, 0.5))


@dataclass
class SideChainResult:
    atoms: List[dict]
    groups: np.ndarray                       # [g, 3]: C, H (on the scale of the predictor), 1 = from the 13C-HSQC list
    assignment: Dict[int, tuple]             # atom -> (group, duplicate)
    posterior: Dict[int, float]              # atom -> probability of its group
    support: Dict[int, tuple]                # atom -> (C found in the residue's C(CO)NH carbons, H found in its 15N-edited protons)
    offsets: Dict[str, float]
    notes: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)                  # what the person should know: a spectrum that was not used, lists with too few peaks
    skipped: Dict[str, str] = field(default_factory=dict)              # spectrum -> why it was not used
    posterior_group: Dict[int, float] = field(default_factory=dict)   # the probability of the group itself (x and y apart)
    extra: Dict[int, dict] = field(default_factory=dict)              # v2: atom -> pf, pa, evidence, status, ambiguous_with / shared_with
    rates: Dict[str, float] = field(default_factory=dict)             # v2: detection rates (channel / class of atom)

    def rows(self) -> List[dict]:
        """One row per atom: residue, atom (heavy carbon with x / y for a methylene proton), C and H shift of its group, probability, independent support."""
        out = []
        for a, at in enumerate(self.atoms):
            row = dict(residue=at["res"], resname=at["resname"], carbon=at["heavy"], tag=at["tag"], C=None, H=None, p=None, supported=None, prior_C=at["muC"], prior_H=at["muH"])
            if a in self.assignment:
                g, dup = self.assignment[a]
                row.update(C=float(self.groups[g, 0]), H=float(self.groups[g, 1]), p=self.posterior[a], supported=self.support.get(a), dup=bool(dup))
                x = self.extra.get(a)
                if x:
                    row.update(pf=round(x["pf"], 3), pa=round(x["pa"], 3), evidence=list(x["evidence"]), status=x["status"])
                    if x.get("hn_check"):
                        row["hn_check"] = x["hn_check"]
                    if x.get("hn_support"):
                        row["hn_support"] = x["hn_support"]
                    if x.get("swap_test"):
                        row["swap_test"] = x["swap_test"]
                    if x.get("fold13"):                  # v3: folded in the 13C-HSQC, the carbon is the unfolded one (the observed one kept)
                        f = x["fold13"]
                        row.update(C_obs=round(f["C_obs"], 3), folded="13C unfolded by %+d spectral width (%.2f ppm) of the 13C-HSQC: observed %.2f, used %.2f (confirmed by the C(CO)NH)" % (
                            f["k"], f["k"] * f["sw"], f["C_obs"], row["C"]))
                    for k in ("ambiguous_with", "shared_with"):
                        if x.get(k):
                            row[k] = [list(v) for v in x[k]]
            out.append(row)
        return out

    def summary(self) -> Dict[str, float]:
        n = len(self.atoms)
        ok9 = [a for a, p in self.posterior.items() if p >= 0.9]
        ok5 = [a for a, p in self.posterior.items() if 0.5 <= p < 0.9]
        both = [a for a in self.assignment if all(self.support.get(a, (False, False)))]
        carb = {(self.atoms[a]["res"], self.atoms[a]["heavy"]) for a in ok9}
        allc = {(x["res"], x["heavy"]) for x in self.atoms}
        out = dict(atoms=n, assigned=len(self.assignment), certain=len(ok9), likely=len(ok5), both_supported=len(both), carbons=len(allc), carbons_certain=len(carb),
                   success_pct=100.0 * len(ok9) / max(n, 1), carbon_pct=100.0 * len(carb) / max(len(allc), 1))
        if self.extra:                                   # v2: the three numbers (docs/SIDECHAIN_V2.md)
            X = self.extra.values()
            out.update(method="v3" if any("stage" in x for x in X) else "v2", confident=sum(1 for x in X if x["p"] >= 0.8), probable=sum(1 for x in X if x["p"] >= 0.5),
                       assigned_pf=sum(1 for x in X if x["pf"] >= 0.5 and (x["pa"] >= 0.1 or x["status"] == "ambiguous")))
        return out


def prepare_15n(lists, sidechain_lists, roots):
    """Per residue evidence from the 15N-edited lists, with the same calibration as the backbone run: returns (cl, col, cstrips): the calibrated lists by kind, ``sidechain.collect`` of them and the
    C(CO)NH carbons per root.  The 13C axes stay on the scale of the lists (the same as the 13C-HSQC); their offset is estimated in ``run``."""
    scl = {l.kind: l for l in sidechain_lists}
    cal = calibrate(list(lists) + list(sidechain_lists))
    cl = {l.kind: l for l in cal.apply(list(sidechain_lists))}
    if "TOCSY" in cl and "HBHAcoNH" in cl:
        cl["TOCSY"].xyz[:, 0] += cal.offset("TOCSY", "H") - cal.offset("HBHAcoNH", "H")
    if "HBHANH" in cl and "HBHAcoNH" in cl:                              # the HBHANH protons on the scale of the HBHA(CO)NH (as the TOCSY)
        cl["HBHANH"].xyz[:, 0] += cal.offset("HBHANH", "H") - cal.offset("HBHAcoNH", "H")
    if "NOESY" in cl:
        cl["NOESY"].xyz[:, 0] += cal.offset("NOESY", "H")
    col = SC.collect(cl, roots)
    col["kinds"] = set(cl)
    cstrip = SC.strips(cl["CcoNH"], roots, 0, drop_diag=False) if "CcoNH" in cl else [np.zeros(0)] * len(roots)
    return cl, col, cstrip


HBN_TOL = 0.025                                                       # ppm: the same HA / HB on the strips of r and r + 1 (HBHANH)


def hbhanh_own(col: dict, res_root: Dict[int, int], tol: float = HBN_TOL) -> Dict[int, np.ndarray]:
    """HBHANH: the strip of residue i holds the HA / HB of i and of i - 1, so the HA / HB of residue r are on the strip of r (as i) and on the strip
    of r + 1 (as i - 1): the values of the strip of r with a partner within ``tol`` on the strip of r + 1. Residues without both strips (the last one, one before a proline or
    an unassigned amide, a proline itself) get none."""
    hb = col.get("hbn")
    out: Dict[int, np.ndarray] = {}
    if hb is None:
        return out
    for r, s in res_root.items():
        t = res_root.get(r + 1)
        if s is None or t is None:
            continue
        a, b = np.asarray(hb[s], float), np.asarray(hb[t], float)
        if len(a) and len(b):
            k = a[np.min(np.abs(a[:, None] - b[None, :]), axis=1) <= tol]
            if len(k):
                out[r] = k
    return out


def match_cconh(carbs: Dict[str, list], vals: np.ndarray) -> tuple:
    """The carbons of the C(CO)NH strip of residue i+1 matched to the carbons of residue i (``carbs``: heavy atom -> its atoms, with muC / sC); a matched carbon is fixed
    (muC = the value, sC = 0.3). (logic fixes): (1) a strip value that is a carbon fixed already (CA / CB from the backbone) is not matched again, (2) a value may stay
    unmatched (no forced pair pushes the others onto wrong carbons: Ile CD1 took the CG2 value, Lys CD the CB value), (3) a value that two carbons fit about equally while only one
    of them can have it is not fixed (the C(CO)NH channel still counts it for both). Returns (fixed, left free)."""
    from scipy.optimize import linear_sum_assignment
    nfix = nskip = 0
    fixed = [carbs[hv][0]["muC"] for hv in carbs if carbs[hv][0]["sC"] <= 0.3 + 1e-9]
    if len(vals) and fixed:
        vals = vals[np.min(np.abs(vals[:, None] - np.array(fixed)[None, :]), 1) > 0.3]
    free = [hv for hv, ats in carbs.items() if ats[0]["sC"] > 0.3 + 1e-9]
    if not len(vals) or not free:
        return 0, 0
    cost = np.array([[abs(v - carbs[hv][0]["muC"]) / carbs[hv][0]["sC"] for hv in free] for v in vals])
    ri, ci = linear_sum_assignment(np.concatenate([cost, np.full((len(vals), len(vals)), 2.5)], 1))
    for i, j in zip(ri, ci):
        if j >= len(free) or cost[i, j] > 2.5:
            continue
        rival = [k for k in range(len(free)) if k != j and cost[i, k] - cost[i, j] < 1.0]
        if rival and not all(any(ci[q] == k and ri[q] != i and cost[ri[q], k] <= 2.5 for q in range(len(ri))) for k in rival):
            nskip += 1
            continue
        for at in carbs[free[j]]:
            at["muC"], at["sC"] = float(vals[i]), 0.3
        nfix += 1
    return nfix, nskip


def run(seq: str, res_root: Dict[int, int], col, cstrip, hsqc: np.ndarray, s2cs, toc: Optional[np.ndarray] = None, noe13: Optional[np.ndarray] = None, cch: Optional[np.ndarray] = None, *, backbone: Optional[Dict[int, dict]] = None, first: int = 1,
        use_15n: bool = True, hsqc_window=(5.0, 79.0), c_tol: float = 0.35, h_tol: float = 0.03, max_dc: float = 1.0, max_dh: float = 0.08, min_match: float = 0.25, method: str = "v2", noe: Optional[dict] = None,
        sw13_hsqc: Optional[float] = None, soft: Optional[dict] = None, hn_check: Optional[str] = None, hn_h_tol: float = 0.03, link_tol: Optional[tuple] = None, ridge: bool = True,
        cosy: Optional[np.ndarray] = None) -> SideChainResult:
    """Assign the aliphatic CH groups of the residues of ``res_root`` ({residue number: root index}).

    hsqc   [n, 2+]: (C, H) of the 13C-HSQC peaks;  toc [m, 4]: (H other, C, H attached, height) of the HCCH-TOCSY;  noe13 the same for the 13C-NOESY (only its diagonal is used, for CH groups the HSQC lacks); cch [k, 4]: (C attached, C other, H, height) of the CCH-TOCSY (partners are carbons);
    backbone {residue number: {CA, CB}} = the carbons measured by the backbone assignment (the scale of the predictor): they replace the S2CS prior of CA and CB (sigma 0.3 ppm instead of the error of the prediction);
    s2cs   {(residue, atom): [(value, uncertainty)]} from ``noeback.read_s2cs(nef, carbons=True)``;  col / cstrip from ``prepare_15n``;
    method v2 (``sidechain_v2.py``) or v3 (``sidechain_v3.py``: HN pairs first, then TOCSY, then v2; the HBHA(CO)NH protons of ``col["hbha"]`` anchor HA / HB);
    sw13_hsqc  (v3) the 13C spectral width of the 13C-HSQC (ppm): a HSQC peak whose carbon one width up or down is a C(CO)NH carbon of a residue whose HN-edited protons have its 1H
           is that CH group folded in the HSQC (two spectra agree); it is used unfolded and the row keeps the observed carbon (``C_obs``);
    noe    (v2) dict(sites, R, noe15, amides): a structure (``template.build_sites``, ``r_eff``), the 15N-NOESY (partner H, N, H) and the certain amides {residue: (N, H)}: the NOE evidence of
           ``sidechain_noe.py`` (with the 13C-NOESY given as ``noe13``)."""
    notes: List[str] = []
    hs = np.asarray(hsqc, float)[:, :3] if np.asarray(hsqc).shape[1] >= 3 else np.c_[np.asarray(hsqc, float), np.ones(len(hsqc))]
    hs = hs[(hs[:, 0] > hsqc_window[0]) & (hs[:, 0] < hsqc_window[1])]
    ref = hs[:, :2]
    offs: Dict[str, float] = {}
    tolc: Dict[str, float] = {}
    skipped: Dict[str, str] = {}
    warnings: List[str] = []

    # the diagonal of every 13C-edited 3D list (the points that must sit on a CH group of the HSQC)
    diags: Dict[str, np.ndarray] = {}
    arrays: Dict[str, np.ndarray] = {}
    for name, arr, cols, pick, tol_d in (("HCCH-TOCSY", toc, (0, 2), [1, 2], 0.03), ("13C-NOESY", noe13, (0, 2), [1, 2], 0.03), ("CCH-TOCSY", cch, (0, 1), [0, 2], 0.15)):
        if arr is None or not len(arr):
            continue
        a = np.array(arr, float)
        d = a[np.abs(a[:, cols[0]] - a[:, cols[1]]) < tol_d]
        if len(d):
            arrays[name], diags[name] = a, d[:, pick]
    meas = {n: align_offset(p, ref) for n, p in diags.items()}                     # (dC, dH, matched, sd) of every list against the HSQC

    def far(name):
        dc, dh, n, sd = meas[name]
        return (abs(dc) > max_dc or abs(dh) > max_dh) and n / max(len(diags[name]), 1) >= min_match

    hsqc_moved = None
    big = [n for n in meas if far(n)]
    if len(big) >= 2 and not [n for n in meas if n not in big and meas[n][2] / len(diags[n]) >= min_match] \
            and max(meas[n][0] for n in big) - min(meas[n][0] for n in big) < 0.5 and max(meas[n][1] for n in big) - min(meas[n][1] for n in big) < 0.04:
        # several spectra agree with each other, and none agrees with the HSQC: the HSQC is the one that is off (its 13C axis is referenced differently). It is the list of the CH groups and cannot be
        # skipped: it is moved onto the others, and the person is told.
        mdc, mdh = float(np.median([meas[n][0] for n in big])), float(np.median([meas[n][1] for n in big]))
        hs = hs.copy()
        hs[:, 0] -= mdc
        hs[:, 1] -= mdh
        ref = hs[:, :2]
        offs["13C-HSQC C"], offs["13C-HSQC H"] = -mdc, -mdh
        hsqc_moved = (mdc, mdh)
        notes.append("13C-HSQC moved by %+.2f ppm (13C) %+.3f ppm (1H) onto %s" % (-mdc, -mdh, ", ".join(big)))
        meas = {n: align_offset(p, ref) for n, p in diags.items()}

    #: t1 ridges of the 13C-HSQC list. A peak in the 1H column
    # (+-0.006 ppm) of a peak at least 8x stronger is a ridge of that peak unless an HCCH- / CCH-TOCSY diagonal shows a CH group there (the stair-walking reference of ICV68 / ICV84:
    # ridges of strong methyl / HA peaks passed every check, since their 1H is a real proton of the residue: 48 / 79 such peaks).
    if ridge and hs.shape[1] >= 3 and np.any(hs[:, 2] != 1.0):
        dpts = []
        for name in ("HCCH-TOCSY", "CCH-TOCSY"):
            if name in diags:
                dc_, dh_ = meas[name][0], meas[name][1]
                dpts.append(diags[name] + [dc_, dh_])
        D_ = np.vstack(dpts) if dpts else np.zeros((0, 2))
        rid = np.zeros(len(hs), bool)
        for k in range(len(hs)):
            col_ = (np.abs(hs[:, 1] - hs[k, 1]) <= 0.006) & (np.abs(hs[:, 2]) >= 8 * max(abs(hs[k, 2]), 1e-30))      # |height|: a constant-time HSQC has both signs
            if col_.any() and not (len(D_) and np.any((np.abs(D_[:, 0] - hs[k, 0]) <= 0.9) & (np.abs(D_[:, 1] - hs[k, 1]) <= 0.012))):
                rid[k] = True
        if rid.any():
            notes.append("13C-HSQC: %d of %d peaks left out as t1 ridges of a peak at least 8x stronger in the same 1H column (no HCCH / CCH diagonal there)" % (int(rid.sum()), len(hs)))
            hs = hs[~rid]
            ref = hs[:, :2]
    def accept(name):
        """True when the spectrum is used; its diagonal is moved onto the HSQC.  A spectrum whose 13C axis is more than ``max_dc`` ppm (or 1H ``max_dh``) from the HSQC, or with too few diagonal peaks on a
        HSQC peak, is skipped and reported: its carbon axis is its own (referencing, processing)."""
        dc, dh, n, sd = meas[name]
        frac = n / max(len(diags[name]), 1)
        offs[name + " C"], offs[name + " H"] = dc, dh
        why = None
        # (calibration first): an offset equal to the water / temperature referencing (13C 2.70, 1H 0.035 ppm, same sign; nominal vs DSS) is a known referencing
        # difference, not another sample: corrected and used (ICV68: HCCH- and CCH-TOCSY on DSS, 13C-HSQC and 13C-NOESY nominal; both TOCSYs were skipped before)
        refd = abs(abs(dc) - REF_DC) <= 0.35 and abs(abs(dh) - REF_DH) <= 0.02 and np.sign(dc) == np.sign(dh)
        if (abs(dc) > max_dc or abs(dh) > max_dh) and not refd:
            why = "its 13C axis is %+.2f ppm and its 1H axis %+.3f ppm from the 13C-HSQC (limit %.1f / %.2f ppm)" % (dc, dh, max_dc, max_dh)
        elif refd and frac >= min_match:
            warnings.append("%s is %+.2f ppm (13C) and %+.3f ppm (1H) from the 13C-HSQC: the size of the water / temperature referencing (2.70 / 0.035 ppm), so one of the two was processed without it. It was moved onto the 13C-HSQC and used; tick the referencing in the processing and process again." % (name, dc, dh))
        elif frac < min_match:
            why = "only %d of %d diagonal peaks (%.0f %%) sit on a 13C-HSQC peak (at least %.0f %% needed)" % (n, len(diags[name]), 100 * frac, 100 * min_match)
        if why:
            skipped[name] = why
            warnings.append("%s was NOT used: %s. Check the referencing (13C offset) of that spectrum, or that it belongs to the same sample as the 13C-HSQC." % (name, why))
            notes.append("%s skipped: %s" % (name, why))
            return False
        tolc[name] = list_tolerance(sd)
        notes.append("%s: diagonal peaks moved by %+.3f ppm (13C) and %+.4f ppm (1H) onto the 13C-HSQC (%d of %d peaks match; 13C spread %.2f ppm, tolerance %.2f)" % (name, dc, dh, n, len(diags[name]), sd, tolc[name]))
        return True

    shifted = {}
    for name in diags:
        if accept(name):
            a, (dc, dh, _, _) = arrays[name].copy(), meas[name]
            if name == "CCH-TOCSY":
                a[:, [0, 1]] += dc
                a[:, 2] += dh
            else:
                a[:, 1] += dc
                a[:, [0, 2]] += dh
            shifted[name] = a
    toc_s, noe_s, cch_s = shifted.get("HCCH-TOCSY"), shifted.get("13C-NOESY"), shifted.get("CCH-TOCSY")
    cosy_s = None                                          # the HCCH-COSY peaks (already on the HCCH-TOCSY, service.py), moved by the TOCSY's calibration
    if cosy is not None and len(cosy) and toc_s is not None and "HCCH-TOCSY" in meas:
        cosy_s = np.array(cosy, float)[:, :4].copy()
        cosy_s[:, 1] += meas["HCCH-TOCSY"][0]
        cosy_s[:, [0, 2]] += meas["HCCH-TOCSY"][1]
    soft_s = {}                                            # v3 stairs: every strip candidate with its probability (tocsy_pick), moved by the same calibration as its list
    for key, name in (("HCCH", "HCCH-TOCSY"), ("CCH", "CCH-TOCSY")):
        if soft and soft.get(key) is not None and len(soft[key]) and name in shifted:
            a = np.array(soft[key], float).copy()
            dc_, dh_ = meas[name][0], meas[name][1]
            if key == "CCH":
                a[:, [0, 1]] += dc_
                a[:, 2] += dh_
            else:
                a[:, 1] += dc_
                a[:, [0, 2]] += dh_
            soft_s[key] = a
    extra, etol = [], []
    for name, a in (("HCCH-TOCSY", toc_s), ("13C-NOESY", noe_s)):
        if a is not None:
            d = a[np.abs(a[:, 0] - a[:, 2]) < 0.03]
            extra.append(d[:, [1, 2]] if name == "HCCH-TOCSY" else d[:, [1, 0]])
            etol.append(tolc.get(name, 0.25))
    if cch_s is not None:
        d = cch_s[np.abs(cch_s[:, 0] - cch_s[:, 1]) < 0.15]
        extra.append(d[:, [0, 2]])
        etol.append(tolc.get("CCH-TOCSY", 0.25))
    G = CS.group_catalog(hs, extra, tols=etol, min_lists=2 if len(extra) >= 2 else 1)
    P = CS.partners(toc_s, G, tolC=tolc.get("HCCH-TOCSY", 0.25)) if toc_s is not None else [np.zeros(0)] * len(G)
    PC = CS.partners_c(cch_s, G, tolC=tolc.get("CCH-TOCSY", 0.25)) if cch_s is not None else [np.zeros(0)] * len(G)
    PK = CS.partners(cosy_s, G, tolC=tolc.get("HCCH-TOCSY", 0.25)) if cosy_s is not None else None      # the COSY strips: one-bond neighbours only
    notes.append("CH groups: %d from the 13C-HSQC list + %d added from diagonal peaks of the HCCH-TOCSY / CCH-TOCSY / 13C-NOESY" % (int(G[:, 2].sum()), int((G[:, 2] == 0).sum())))

    Cmeas: Dict[int, np.ndarray] = {}
    Hmeas: Dict[int, np.ndarray] = {}
    todo = {r: s for r, s in res_root.items() if seq[r - first] != "P"}
    for j, aa in enumerate(seq):                                    # a proline has no root of its own: its carbons and protons are on the strip of the next residue (i-1 peaks)
        if aa == "P" and (j + first + 1) in res_root:
            todo[j + first] = None
    hbn = hbhanh_own(col, res_root)                                  # HBHANH: the HA / HB of each residue from the strips of r and r + 1
    if col.get("hbn") is not None:
        notes.append("HBHANH: HA / HB of %d residues seen on both their own strip and the next one" % len(hbn))
    for r, s in todo.items():
        Hv = (list(col["own"][s]) if s is not None else []) + list(hbn.get(r, []))
        Cv: list = []
        if (r + 1) in res_root:
            t = res_root[r + 1]
            Hv += list(col["prev"][t])
            Cv += list(cstrip[t])
        Cmeas[r] = SC._merge(np.array(Cv), 0.2) if Cv else np.zeros(0)
        Hmeas[r] = SC._merge(np.array(Hv), 0.03) if Hv else np.zeros(0)
    atoms = CS.make_atoms(sites_for(seq, set(Cmeas), first), s2cs, set(Cmeas))
    if atoms:
        if len(hs) < 0.6 * len(atoms):
            warnings.append("The 13C-HSQC has %d peaks, the %d residues have about %d CH groups (a CH2 with two different protons gives two peaks): the list looks incomplete (peaks not picked, or overlapped), so many atoms cannot be assigned; pick more peaks." % (len(hs), len(res_root), len(atoms)))
        for name, a_, cols in (("HCCH-TOCSY", toc, (0, 2)), ("13C-NOESY", noe13, (0, 2)), ("CCH-TOCSY", cch, (0, 1))):
            if a_ is not None and len(a_) and name not in skipped:
                nd = int((np.abs(np.asarray(a_)[:, cols[0]] - np.asarray(a_)[:, cols[1]]) < (0.15 if name == "CCH-TOCSY" else 0.03)).sum())
                if nd < 0.5 * len(atoms):
                    warnings.append("%s has only %d diagonal peaks for about %d CH groups: its connectivity is incomplete (few peaks picked)." % (name, nd, len(atoms)))
    nbb = 0
    if backbone:
        for at in atoms:
            v = (backbone.get(at["res"]) or {}).get(at["heavy"])
            if v is not None and at["heavy"] in ("CA", "CB"):
                at["muC"], at["sC"] = float(v), 0.3
                at["bb"] = True
                nbb += 1
    notes.append("residues with a root of the backbone assignment: %d; with C(CO)NH side-chain carbons: %d; aliphatic CH atoms to assign: %d (%d CA / CB carbons fixed by the backbone assignment)" % (len(Cmeas), sum(len(v) > 0 for v in Cmeas.values()), len(atoms), nbb))

    hit = lambda v, x, t: len(v) > 0 and bool(np.min(np.abs(np.asarray(v) - x)) <= t)       # noqa: E731
    # calibration FIRST (author's rule, no measurement or matching between spectra that are not synced): (1) HSQC vs C(CO)NH 13C, (2) HSQC vs HN-strip 1H,
    # then (3) the HSQC against the S2CS prior with the synced protons; only then any pairing.
    d2 = []
    for r, cm in Cmeas.items():
        hm = Hmeas.get(r, [])
        if not len(cm) or not len(hm):
            continue
        for g in range(len(G)):
            if hit(hm, G[g, 1], 0.08):                    # loose: the 1H axes are not synced yet
                d2 += list(G[g, 0] - cm[np.abs(cm - G[g, 0]) < 4])
    d3, n2 = _mode(d2, -4, 4)
    # the 1H axis of the 15N-edited strips against the 13C-HSQC (ICV68: the 13C-HSQC without the water / temperature referencing sat 0.035 ppm low, about the pairing tolerance,
    # so which C-H groups paired with a residue was chance). The H of the groups whose carbon is a C(CO)NH carbon of the residue, minus the residue's strip protons near it: the mode.
    d4 = []
    for r, cm in Cmeas.items():
        hm = Hmeas.get(r, [])
        if not len(cm) or not len(hm):
            continue
        for g in range(len(G)):
            if hit(cm + d3, G[g, 0], c_tol):
                dd = G[g, 1] - np.asarray(hm)
                d4 += list(dd[np.abs(dd) <= 0.08])
    dH, n3 = _mode(d4, -0.08, 0.08, w=0.012)
    if n3 < 10 or abs(dH) < 0.004:
        dH = 0.0
    offs["HSQC vs HN-strip 1H"] = dH
    if abs(dH) >= 0.02:
        warnings.append("The 1H axis of the 13C-HSQC is %+.3f ppm from the 15N-edited side-chain spectra (H(CCO)NH / HBHA(CO)NH / 15N-TOCSY; %d pairs): one of them was probably processed without the water / temperature referencing (it moves 1H by about 0.035 ppm). The assignment corrects for it before any matching." % (dH, n3))
    if dH:
        Hmeas = {r: v + dH for r, v in Hmeas.items()}
    d1, d1b = [], []
    for at in atoms:
        hm = Hmeas.get(at["res"], [])
        if not len(hm):
            continue
        for g in range(len(G)):
            if hit(hm, G[g, 1], h_tol) and abs(G[g, 1] - at["muH"]) < 2.5 * at["sH"]:
                (d1b if at.get("bb") else d1).append(G[g, 0] - at["muC"])
    dP, n1 = _mode(d1, -8, 8)                             # the HSQC against the predictions (side-chain carbons)
    dB, nB = _mode(d1b, -8, 8, w=0.3)                     # the HSQC against the CA / CB the backbone measured (the data)
    # (one 13C baseline per run): the 13C-HSQC goes onto the CA / CB of the backbone assignment (measured, the triple-resonance spectra), not onto the
    # prediction; before, the side-chain table had its own prediction-based scale, ~0.1 ppm from the backbone table in one run (ICV68 CA). The predictions of the other carbons are
    # moved onto the data by the difference (they only score). Without enough backbone CA / CB pairs: the prediction, as before.
    if nB >= 8:
        dG = dB
        for at in atoms:
            if not at.get("bb"):
                at["muC"] = float(at["muC"]) + (dP - dB)
        notes.append("13C baseline: the 13C-HSQC onto the CA / CB of the backbone assignment %+.2f ppm (%d pairs); the predictions of the side-chain carbons moved by %+.2f ppm onto the data (score only)" % (dB, nB, dP - dB))
    else:
        dG = dP
        notes.append("13C baseline: too few backbone CA / CB pairs (%d): the 13C-HSQC placed against the predictions %+.2f ppm" % (nB, dP))
    offs["HSQC vs S2CS 13C"], offs["HSQC vs C(CO)NH 13C"] = dP, d3
    offs["HSQC vs backbone CA/CB 13C"] = dB if nB >= 8 else None
    offs["HSQC 13C moved"] = dG
    if hsqc_moved:
        mdc, mdh = hsqc_moved
        g0 = dP + mdc                                      # the HSQC as it was given, minus the prediction
        names = ", ".join(n for n in big)
        if abs(g0) < 1.0:
            warnings.append("The 13C-HSQC list sits on the scale of the S2CS prediction (%+.2f ppm), but %s, the C(CO)NH and the triple-resonance spectra are about %.1f ppm lower in 13C (and %.3f ppm in 1H): those spectra were probably processed without the water / temperature referencing (tick it in the processing and process again; it moves 13C by about %+.1f ppm and 1H by %+.3f ppm). The assignment corrects for it." % (g0, names, -dP, mdh, -dP, mdh))
        else:
            warnings.append("The 13C-HSQC list is %+.2f ppm (13C) and %+.3f ppm (1H) from %s, which agree with each other: its 13C axis is probably referenced differently (check its calibration). The assignment corrects for it." % (mdc, mdh, names))
    notes.append("13C axes: HSQC carbons minus the S2CS priors %+.2f ppm (%d H-supported pairs); HSQC minus C(CO)NH carbons %+.2f ppm (%d pairs); 1H: HSQC minus the HN-strip protons %+.3f ppm (%d pairs%s)" % (
        dP, n1, d3, n2, dH, n3, ", strips moved onto the HSQC" if dH else ", not moved"))
    def _why(dc, dh=None):
        if abs(abs(dc) - REF_DC) <= 0.35 and (dh is None or abs(abs(dh) - REF_DH) <= 0.02):
            return "the water / temperature referencing"
        return "measured" if abs(dc) > 0.05 or (dh is not None and abs(dh) > 0.004) else "in sync"
    cal = []
    if hsqc_moved:
        cal.append("13C-HSQC moved %+.2f / %+.3f (onto %s)" % (-hsqc_moved[0], -hsqc_moved[1], ", ".join(big)))
    for name in diags:
        if name in skipped:
            cal.append("%s NOT used (%s)" % (name, skipped[name]))
        else:
            cal.append("%s %+.2f / %+.3f (%s)" % (name, offs[name + " C"], offs[name + " H"], _why(offs[name + " C"], offs[name + " H"])))
    cal.append("C(CO)NH 13C %+.2f (%s)" % (d3, _why(d3)))
    cal.append("HN strips (H(CCO)NH / HBHA(CO)NH / 15N-TOCSY) 1H %+.3f (%s)" % (dH, "the water / temperature referencing" if abs(abs(dH) - REF_DH) <= 0.015 else "measured" if dH else "in sync"))
    notes.insert(0, "CALIBRATION (the first step, done before any matching; every spectrum onto the 13C-HSQC, ppm 13C / 1H): " + "; ".join(cal) + "; then the HSQC onto %s %+.2f ppm" % ("the backbone CA / CB" if nB >= 8 else "the S2CS prior", dG))
    G = G.copy()
    G[:, 0] -= dG
    Cm = {r: v + (d3 - dG) for r, v in Cmeas.items()}

    nfix = 0
    if use_15n:                                          # the carbons of the C(CO)NH are measured values: matched one-to-one to the carbons of the residue by the closeness to their prior
        from scipy.optimize import linear_sum_assignment
        by_r: Dict[int, Dict[str, list]] = {}
        for at in atoms:
            by_r.setdefault(at["res"], {}).setdefault(at["heavy"], []).append(at)
        nskip = 0
        for r, carbs in by_r.items():
            f_, k_ = match_cconh(carbs, np.asarray(Cm.get(r, []), float))
            nfix += f_
            nskip += k_
        notes.append("%d side-chain carbons fixed by the C(CO)NH carbons of their residue (%d left free: two carbons fit the value about equally)" % (nfix, nskip))
    from . import sidechain_v3 as _V3
    _V3.TOL_LC, _V3.TOL_LH = 0.25, 0.03                  # the defaults (a module constant: reset for every run)
    if link_tol:                                         # the TOCSY link tolerances from the points of the spectra (1.5 points of the coarser axis) instead of 0.25 / 0.03 ppm
        _V3.TOL_LC, _V3.TOL_LH = float(link_tol[0]), float(link_tol[1])
        notes.append("TOCSY links: partner carbon within %.2f ppm, partner proton within %.3f ppm (1.5 points of the coarser axis)" % (_V3.TOL_LC, _V3.TOL_LH))
    if method in ("v2", "v3") and use_15n:               # HN first, Pf / Pa (sidechain_v2.py, docs/SIDECHAIN_V2.md; v3: sidechain_v3.py, docs/SIDECHAIN_V3.md)
        from . import sidechain_v2 as V2
        Hown, Hprev = {}, {}
        for r, s_ in todo.items():
            Hown[r] = SC._merge(np.array(list(col["own"][s_])), 0.03) + dH if s_ is not None and len(col["own"][s_]) else np.zeros(0)
            hv = (list(col["prev"][res_root[r + 1]]) if (r + 1) in res_root else []) + list(hbn.get(r, []))      # HBHANH's HA / HB of r join the HN-strip protons of r
            Hprev[r] = SC._merge(np.array(hv), 0.03) + dH if hv else np.zeros(0)
        PCs = [np.asarray(v) - dG for v in PC]          # the CCH partners on the scale of the groups (v1 compared them unshifted)
        diag = {}
        for k, a_, cols_ in (("diag_hcch", toc_s, (1, 2)), ("diag_noe", noe_s, (1, 2)), ("diag_cch", cch_s, (0, 2))):
            if a_ is not None and len(a_):
                dd = a_[np.abs(a_[:, 0] - a_[:, 2]) < 0.03] if k != "diag_cch" else a_[np.abs(a_[:, 0] - a_[:, 1]) < 0.15]
                diag[k] = np.c_[dd[:, cols_[0]] - dG, dd[:, cols_[1]]]
        fold13: Dict[int, tuple] = {}
        n_hsqc = int(G[:, 2].sum())
        if method == "v3" and sw13_hsqc:                   # CH groups folded in the 13C-HSQC, confirmed by the C(CO)NH of a residue (with the 1H in its HN-edited protons)
            hq = G[:, 2] > 0
            lo, hi = float(G[hq, 0].min()), float(G[hq, 0].max())
            add = []
            for g in np.flatnonzero(hq):
                for k in (1, -1):
                    c1 = float(G[g, 0] + k * sw13_hsqc)
                    if lo - 0.5 < c1 < hi + 0.5 or not (5.0 < c1 < 79.0):
                        continue
                    if any(hit(Cm.get(r, []), c1, c_tol) and hit(Hmeas.get(r, []), G[g, 1], h_tol) for r in Cm):
                        fold13[len(G) + len(add)] = (int(g), k, float(sw13_hsqc))
                        add.append([c1, G[g, 1], 1.0])
            if add:
                G = np.vstack([G, np.array(add)])
                P = list(P) + [P[fold13[j][0]] for j in sorted(fold13)]
                if PK is not None:
                    PK = list(PK) + [PK[fold13[j][0]] for j in sorted(fold13)]
                PCs = list(PCs) + [PCs[fold13[j][0]] for j in sorted(fold13)]
            notes.append("13C-HSQC spectral width %.2f ppm: %d CH group(s) folded in the HSQC and confirmed by the C(CO)NH carbon of a residue (used unfolded: %s)" % (
                sw13_hsqc, len(add), ", ".join("%.2f -> %.2f / %.3f" % (G[fold13[j][0], 0], G[j, 0], G[j, 1]) for j in sorted(fold13)) or "none"))
        ne = None
        if noe and noe.get("sites"):
            from . import sidechain_noe as SN
            n13 = None
            if noe_s is not None:
                n13 = noe_s.copy()
                n13[:, 1] -= dG                           # 13C on the scale of the groups
            ne = SN.NoeEvidence(atoms, G, noe["sites"], noe["R"], n13, SN.align_noe15(noe.get("noe15"), noe.get("amides") or {}), noe.get("amides") or {}, noe4d=noe.get("noe4d"))
        if method == "v3":
            from . import sidechain_v3 as V3
            hb = None
            if col.get("hbha") is not None:              # the HBHA(CO)NH protons of residue r are on the strip of r + 1
                hb = {r: np.asarray(col["hbha"][res_root[r + 1]]) + dH for r in todo if (r + 1) in res_root}
            if hbn:                                      # HBHANH: its HA / HB of r as anchors too (with or without an HBHA(CO)NH)
                hb = dict(hb or {})
                for r, v in hbn.items():
                    if r in todo:
                        hb[r] = SC._merge(np.r_[np.asarray(hb.get(r, np.zeros(0)), float), np.asarray(v, float) + dH], 0.03)
            Ps = PCs_soft = None
            if soft_s:                                     # per group: the partners of its strips with their probabilities (HCCH: 1H; CCH: 13C on the scale of the groups)
                def _soft(a, ccol, hcol, pcol, shift):
                    out = []
                    for g in range(len(G)):
                        m = (np.abs(a[:, ccol] - (G[g, 0] + dG)) <= 0.3) & (np.abs(a[:, hcol] - G[g, 1]) <= 0.02)
                        out.append((a[m, pcol] - shift, a[m, 4]))
                    return out
                if "HCCH" in soft_s:
                    Ps = _soft(soft_s["HCCH"], 1, 2, 0, 0.0)
                if "CCH" in soft_s:
                    PCs_soft = _soft(soft_s["CCH"], 0, 2, 1, dG)
            asg, ext, rates = V3.run(atoms, G, Cm, Hown, Hprev, "HcoNH" in col.get("kinds", ()), P, PCs, diag, n_hsqc, notes, noe=ne, hbha=hb, soft=(Ps, PCs_soft), hn_check=hn_check, hn_h_tol=hn_h_tol, cosy=PK)
            for a, (g, _) in asg.items():
                if g in fold13:
                    g0, k, w = fold13[g]
                    ext[a]["fold13"] = dict(C_obs=float(G[g0, 0]), k=k, sw=w)
        else:
            asg, ext, rates = V2.run(atoms, G, Cm, Hown, Hprev, "HcoNH" in col.get("kinds", ()), P, PCs, diag, n_hsqc, notes, noe=ne)
        post = {a: x["p"] for a, x in ext.items()}
        sup = {}
        for a, (g, d) in asg.items():
            r = atoms[a]["res"]
            sup[a] = (hit(Cm.get(r, []), G[g, 0], c_tol), hit(Hmeas.get(r, []), G[g, 1], h_tol))
        return SideChainResult(atoms=atoms, groups=G, assignment=asg, posterior=post, support=sup, offsets=offs, notes=notes, posterior_group=dict(post), warnings=warnings,
                               skipped=skipped, extra=ext, rates={"%s/%s" % k: v for k, v in rates.items()})
    S = CS.score_matrix(atoms, G, Cm, Hmeas, use_15n)
    asg = CS.assign_global(S)
    bonus = np.zeros_like(S)
    by_res: Dict[int, list] = {}
    for a, (g, _) in asg.items():
        by_res.setdefault(atoms[a]["res"], []).append((a, g))
    for a, at in enumerate(atoms):
        others = [g for (b, g) in by_res.get(at["res"], []) if b != a]
        for g in range(len(G)):
            n = sum(1 for g2 in others if len(P[g]) and np.min(np.abs(P[g] - G[g2, 1])) <= 0.03)
            n += sum(1 for g2 in others if len(P[g2]) and np.min(np.abs(P[g2] - G[g, 1])) <= 0.03)
            n += sum(1 for g2 in others if len(PC[g]) and np.min(np.abs(PC[g] - G[g2, 0])) <= 0.25)
            n += sum(1 for g2 in others if len(PC[g2]) and np.min(np.abs(PC[g2] - G[g, 0])) <= 0.25)
            bonus[a, g] = 1.2 * min(n, 3)
    S = CS.score_matrix(atoms, G, Cm, Hmeas, use_15n, bonus)
    asg = CS.assign_global(S)
    post_group = {a: CS.posterior(S, a, g) for a, (g, d) in asg.items()}
    post = dict(post_group)
    site: Dict[tuple, list] = {}
    for a in asg:
        site.setdefault((atoms[a]["res"], atoms[a]["heavy"]), []).append(a)
    for members in site.values():                                    # the two protons of a CH2 are not told apart (x / y): the probability is that the atom sits on one of the two groups of the pair
        if len(members) == 2:
            a, b = members
            ga, gb = asg[a][0], asg[b][0]
            if ga != gb:
                post[a] = min(1.0, post_group[a] + CS.posterior(S, a, gb))
                post[b] = min(1.0, post_group[b] + CS.posterior(S, b, ga))
    sup = {}
    for a, (g, d) in asg.items():
        r = atoms[a]["res"]
        sup[a] = (hit(Cm.get(r, []), G[g, 0], c_tol), hit(Hmeas.get(r, []), G[g, 1], h_tol))
    return SideChainResult(atoms=atoms, groups=G, assignment=asg, posterior=post, support=sup, offsets=offs, notes=notes, posterior_group=post_group, warnings=warnings, skipped=skipped)


def load_prior(nef_path: str):
    """The S2CS prior of the side chains: ``{(residue, atom): [(value, uncertainty)]}`` of a NEF chemical shift list with the carbons."""
    return read_s2cs(nef_path, carbons=True)


def atom_counts(seq: str) -> List[int]:
    """The number of aliphatic CH atoms of every residue of ``seq`` as the assignment counts them (a CH2 is two atoms x / y, a CH or a methyl one)."""
    return [sum(2 if n == 2 else 1 for n in CH[aa].values()) for aa in seq]


_CELL_C = {"CB": "CB", "CG": "CG", "CG1": "CG", "CG2": "CG", "CD": "CD", "CD1": "CD", "CD2": "CD", "CE": "CE"}
SIDE_ROWS = ("HA", "CB", "HB", "CG", "HG", "CD", "HD", "CE", "HE")          # the rows of the overview plot for the side chains (CA is a backbone row)


def cells(seq: str, rows: List[dict], first: int = 1) -> List[dict]:
    """Per residue the probability of every side-chain row of the overview: ``{row: p or None}`` (None = the atom exists but has no assignment). A carbon takes the best probability of its protons
    (the carbon is found when a group is), a proton row the mean of its atoms."""
    got: Dict[tuple, list] = {}
    for r in rows:
        if r["p"] is not None:
            got.setdefault((r["residue"], r["carbon"]), []).append(r["p"])
    out = []
    for j, aa in enumerate(seq):
        res = j + first
        carb: Dict[str, list] = {}
        prot: Dict[str, list] = {}
        for hv, n in CH[aa].items():
            ok = got.get((res, hv), [])
            padded = ok + [0.0] * ((2 if n == 2 else 1) - len(ok))        # an atom without an assignment counts 0
            if hv == "CA":
                prot.setdefault("HA", []).append((ok, padded))
            else:
                c = _CELL_C[hv]
                carb.setdefault(c, []).append(ok)
                prot.setdefault("H" + c[1:], []).append((ok, padded))
        d = {}
        for c, lists in carb.items():
            allp = [p for ok in lists for p in ok]
            d[c] = max(allp) if allp else None
        for h, lists in prot.items():
            if any(ok for ok, _ in lists):
                pp = [p for _, padded in lists for p in padded]
                d[h] = float(np.mean(pp))
            else:
                d[h] = None
        out.append(d)
    return out
