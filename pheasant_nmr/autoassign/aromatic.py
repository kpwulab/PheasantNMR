"""Aromatic ring protons and carbons.

* (HB)CB(CGCD)HD and (HB)CB(CGCDCE)HE (Yamazaki et al. 1993, J. Am. Chem. Soc. 115, 11054): 2D, the CB of an aromatic residue against its ring HD (Phe / Tyr HD, Trp HD1,
  His HD2) or HE (Phe / Tyr HE, Trp HE3). The CB is known from the backbone assignment, so each peak's 13C is matched to the CB of the aromatic residues (one common offset
  between the two frames measured first) and its 1H is that residue's HD / HE; the typical ring 1H of the residue type (BMRB) breaks ties between residues of close CB.
* an aromatic 13C-HSQC / TROSY then gives the ring carbon at that 1H (the peak nearest the typical carbon of that position).

Output: side-chain rows (``carbon`` CD1 / CD2 / CE1 / CE2 for Phe and Tyr - the two ring halves flip and share one shift -, CD1 / CE3 for Trp, CD2 for His), each with
the probability of its residue among the competing ones; the carbon is the typical one when no aromatic HSQC gives it (``C_source``)."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

KINDS = ("AROHD", "AROHE", "HSQCARO", "NOESY13CARO")     # NOESY13CARO: the aromatic 13C-NOESY, kept apart (not read here yet)
# position -> residue type -> (carbons, typical 1H, sd, typical 13C, sd) (BMRB statistics, rounded)
TYPICAL = {
    "AROHD": {"F": (("CD1", "CD2"), 7.07, 0.30, 131.6, 1.2), "Y": (("CD1", "CD2"), 6.93, 0.25, 132.8, 1.2), "W": (("CD1",), 7.13, 0.33, 126.5, 1.8),
              "H": (("CD2",), 6.95, 0.40, 119.9, 2.5)},
    "AROHE": {"F": (("CE1", "CE2"), 7.08, 0.30, 130.7, 1.2), "Y": (("CE1", "CE2"), 6.69, 0.20, 118.1, 1.0), "W": (("CE3",), 7.31, 0.38, 120.5, 1.6)},
}
CB_TOL = 1.0                     # ppm: a peak's 13C at most this far from a residue's CB (after the common offset); the CB axis of these 2D is coarse (~0.6 ppm per point)
SIG_CB = 0.4
H_TOL_ARO = 0.03                 # ppm: the same ring 1H in the aromatic HSQC


def _peaks(table: dict) -> np.ndarray:
    """(H, C, |height|) of a 2D table"""
    dims = [d.get("axis") for d in table.get("dims") or []]
    ih, ic = dims.index("1H"), dims.index("13C")
    out = []
    for p in table.get("peaks") or []:
        pos = p.get("pos") or []
        if len(pos) == len(dims) and pos[ih].get("ppm") is not None and pos[ic].get("ppm") is not None:
            out.append((float(pos[ih]["ppm"]), float(pos[ic]["ppm"]), abs(float(p.get("height") or 1.0))))
    return np.array(out) if out else np.zeros((0, 3))


def _offset(P: np.ndarray, cbs: np.ndarray) -> Tuple[float, int]:
    """the common 13C offset (peak - CB) that matches the most peaks to a CB within 0.4 ppm (grid -3 .. 3 ppm)"""
    if not len(P) or not len(cbs):
        return 0.0, 0
    best = (0, 0.0)
    for d in np.arange(-3.0, 3.0001, 0.05):
        n = int((np.min(np.abs(P[:, 1, None] - d - cbs[None, :]), axis=1) <= 0.4).sum())
        if n > best[0] or (n == best[0] and abs(d) < abs(best[1])):
            best = (n, float(d))
    d = best[1]
    res_ = P[:, 1, None] - d - cbs[None, :]
    k = np.argmin(np.abs(res_), axis=1)
    r = res_[np.arange(len(P)), k]
    ok = np.abs(r) <= 0.4
    if ok.any():                                                         # refined: the median residual of the matched peaks
        d += float(np.median(r[ok]))
    return d, best[0]


def _assign_position(kind: str, P: np.ndarray, res: List[tuple], dC: float) -> Dict[int, dict]:
    """each residue (number, type, CB) gets at most one peak: cost = CB distance + 1H distance to the residue type, solved jointly (Hungarian); the probability of a residue's
    peak = its weight among the peaks that residue could take and the residues that peak could belong to"""
    from scipy.optimize import linear_sum_assignment
    typ = TYPICAL[kind]
    cand = [(r, aa, cb) for r, aa, cb in res if aa in typ]
    if not len(P) or not cand:
        return {}
    big = 1e6
    C = np.full((len(cand), len(P)), big)
    for i, (r, aa, cb) in enumerate(cand):
        _, hm, hs, _, _ = typ[aa]
        dcb = P[:, 1] - dC - cb
        ok = (np.abs(dcb) <= CB_TOL) & (np.abs(P[:, 0] - hm) <= 3 * hs)
        C[i, ok] = (dcb[ok] / SIG_CB) ** 2 + ((P[ok, 0] - hm) / hs) ** 2
    W = np.where(C < big, np.exp(-0.5 * C), 0.0)
    ri, ci = linear_sum_assignment(np.where(C < big, C, big))
    out = {}
    for i, j in zip(ri, ci):
        if C[i, j] >= big:
            continue
        r, aa, cb = cand[i]
        p = W[i, j] / max(1e-12, W[i, :].sum() + W[:, j].sum() - W[i, j])
        out[r] = dict(H=float(P[j, 0]), C_cb=float(P[j, 1] - dC), cb=float(cb), p=round(float(p), 3), peak=int(j), competitors=int((W[:, j] > 0).sum() - 1))
    return out


def assign(rows: List[dict], tables: Dict[str, dict], seq: str, first: int, min_p_cb: float = 0.5) -> dict:
    """``rows``: the backbone rows of SpinWeave (residue, aa, CB, pa); ``tables``: kind (AROHD / AROHE / HSQCARO) -> peak table. Returns dict(rows (side-chain rows), report)."""
    res = [(r["residue"], r.get("aa") or seq[r["residue"] - first], float(r["CB"])) for r in rows
           if (r.get("aa") or seq[r["residue"] - first]) in "FYWH" and r.get("CB") is not None and ((r.get("pa") or {}).get("CB") or 0) >= min_p_cb]
    report = dict(residues=["%s%d" % (aa, r) for r, aa, _ in res], positions={})
    aro = _peaks(tables["HSQCARO"]) if "HSQCARO" in tables else None
    out_rows = []
    cbs = np.array([cb for _, _, cb in res])
    for kind in ("AROHD", "AROHE"):
        if kind not in tables:
            continue
        P = _peaks(tables[kind])
        P = P[(P[:, 0] > 5.8) & (P[:, 0] < 9.0)] if len(P) else P              # ring protons only
        dC, nmatch = _offset(P, cbs)
        got = _assign_position(kind, P, res, dC)
        rep = dict(peaks=len(P), cb_offset=round(dC, 2), matched_at_offset=nmatch, assigned={})
        for r, x in sorted(got.items()):
            aa = seq[r - first]
            carbons, hm, hs, cm, cs = TYPICAL[kind][aa]
            C, csrc = cm, "typical"
            if aro is not None and len(aro):
                m = np.flatnonzero((np.abs(aro[:, 0] - x["H"]) <= H_TOL_ARO) & (np.abs(aro[:, 1] - cm) <= 3 * cs))
                if len(m):
                    k = m[np.argmin(np.abs(aro[m, 1] - cm))]
                    C, csrc = float(aro[k, 1]), "aromatic HSQC" + ("" if len(m) == 1 else " (nearest of %d)" % len(m))
            rep["assigned"]["%s%d" % (aa, r)] = dict(H=round(x["H"], 3), C=round(C, 2), C_source=csrc, cb=round(x["cb"], 2), cb_peak=round(x["C_cb"], 2), p=x["p"])
            for c in carbons:
                out_rows.append(dict(residue=r, resname={"F": "PHE", "Y": "TYR", "W": "TRP", "H": "HIS"}[aa], carbon=c, tag="", C=C, H=x["H"], p=x["p"], supported=[csrc != "typical", True],
                                     prior_C=cm, prior_H=hm, status="aromatic", evidence=[kind] + (["HSQCARO"] if csrc != "typical" else []), C_source=csrc, pf=x["p"], pa=x["p"]))
        report["positions"][kind] = rep
    return dict(rows=out_rows, report=report)


def text(report: dict) -> str:
    parts = []
    for kind, rep in (report.get("positions") or {}).items():
        a = rep.get("assigned") or {}
        parts.append("%s: %d peaks, CB offset %+.2f ppm, %d residues (%s)" % ({"AROHD": "(HB)CB(CGCD)HD", "AROHE": "(HB)CB(CGCDCE)HE"}[kind], rep["peaks"], rep["cb_offset"], len(a),
                                                                       ", ".join("%s %.2f%s" % (k, v["H"], "" if v["p"] >= 0.9 else " p %.2f" % v["p"]) for k, v in a.items())))
    return "aromatic rings: " + "; ".join(parts) if parts else ""
