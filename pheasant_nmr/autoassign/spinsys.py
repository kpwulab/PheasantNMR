"""Spin systems from calibrated peak lists, by cross-experiment consensus.

A real carbon value shows up in several experiments at the same root; an artifact does not.
Support = number of different experiments that contain a peak within ``ctol`` of the value."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .model import PeakList

CA_EXPS = ("HNCA", "HNcoCA", "CBCANH", "CBCAcoNH")


@dataclass
class SpinSystem:
    idx: int
    N: float
    H: float
    mult: int = 1                       # how many HSQC entries sit on this position
    CA: Optional[float] = None          # residue i
    CB: Optional[float] = None
    CO: Optional[float] = None
    CAp: Optional[float] = None         # residue i-1
    CBp: Optional[float] = None
    COp: Optional[float] = None
    support: Dict[str, int] = field(default_factory=dict)
    npeaks: Dict[str, int] = field(default_factory=dict)
    cands: Dict[str, np.ndarray] = field(default_factory=dict)   # kind -> carbon values at this root
    alts: Dict[str, list] = field(default_factory=dict)          # CA / CAp / CB / CBp -> every candidate that met the same support as the chosen one (recheck.py)
    per: Dict[tuple, np.ndarray] = field(default_factory=dict)   # (kind or kind_CA / kind_CB, list name) -> carbon values of ONE list at this root (several lists of a kind)

    def values(self):
        return {k: getattr(self, k) for k in ("CA", "CB", "CO", "CAp", "CBp", "COp")}

    def n_values(self) -> int:
        return sum(v is not None for v in self.values().values())


def merge_close(v: np.ndarray, tol: float) -> np.ndarray:
    """Replace values closer than ``tol`` (chains of neighbours) by their mean: one real peak that was picked
    several times (shoulders, duplicates) must count once, otherwise its evidence is inflated."""
    if tol <= 0 or len(v) < 2:
        return v
    v = np.sort(v)
    groups, cur = [], [v[0]]
    for x in v[1:]:
        if x - cur[-1] <= tol:
            cur.append(x)
        else:
            groups.append(cur); cur = [x]
    groups.append(cur)
    return np.array([np.mean(g) for g in groups])


def dedupe_roots(NH: np.ndarray, tolN=0.15, tolH=0.006):
    """Merge HSQC entries that sit on the same position; return (positions, multiplicity)."""
    keep, mult = [], []
    for p in NH:
        for k, q in enumerate(keep):
            if abs(p[0] - q[0]) <= tolN and abs(p[1] - q[1]) <= tolH:
                mult[k] += 1
                break
        else:
            keep.append(p.copy())
            mult.append(1)
    return np.array(keep), np.array(mult)


_NEAREST: dict = {}        # id(peak list) -> normalised distance of every peak to its nearest root (set by ``build``; strips are then exclusive)


def _members(pl: PeakList, N0: float, H0: float, tolN: float, tolH: float, frame: str) -> np.ndarray:
    nh = pl.nh()
    d = ((nh[:, 0] - N0) / tolN) ** 2 + ((nh[:, 1] - H0) / tolH) ** 2
    return pl.xyz[_keep(pl, d), pl.axis(frame)]


def _keep(pl: PeakList, d: np.ndarray) -> np.ndarray:
    """inside the tolerance and, when the strips of two roots overlap, not clearly farther from this root than from the nearest root"""
    near = _NEAREST.get(id(pl))
    if near is None:
        return d <= 1.0
    return (d <= 1.0) & (np.sqrt(d) <= np.sqrt(near) + 0.35)


def _members_h(pl: PeakList, N0: float, H0: float, tolN: float, tolH: float, frame: str):
    nh = pl.nh()
    d = ((nh[:, 0] - N0) / tolN) ** 2 + ((nh[:, 1] - H0) / tolH) ** 2
    sel = _keep(pl, d)
    return pl.xyz[sel, pl.axis(frame)], (None if pl.height is None else pl.height[sel])


def _supported(cands: List[float], sets: Dict[str, np.ndarray], ctol: float):
    """Best candidate by number of experiments in ``sets`` that contain a peak near it."""
    best = None
    for c in cands:
        hit, dev = 0, 0.0
        vals = []
        for kind, arr in sets.items():
            if arr.size:
                j = int(np.argmin(np.abs(arr - c)))
                if abs(arr[j] - c) <= ctol:
                    hit += 1
                    dev += abs(arr[j] - c)
                    vals.append(arr[j])
        key = (hit, -dev)
        if best is None or key > best[0]:
            best = (key, float(np.mean(vals)) if vals else c, hit)
    return (None, 0) if best is None else (best[1], best[2])


def _alternatives(cands: List[float], sets: Dict[str, np.ndarray], ctol: float, min_hit: int) -> List[float]:
    """the candidates (each the mean of its matching peaks, as ``_supported``) with at least ``min_hit`` experiments, close ones (``ctol``) once"""
    out = []
    for c in cands:
        vals = [arr[int(np.argmin(np.abs(arr - c)))] for arr in sets.values() if arr.size and np.min(np.abs(arr - c)) <= ctol]
        if len(vals) >= min_hit:
            v = float(np.mean(vals))
            if all(abs(v - u) > ctol for u in out):
                out.append(v)
    return out


def _cb_sign_of(pl: PeakList, default: int) -> int:
    """the sign of the CB peaks of one HNCACB-type list: the opposite of its CA peaks (13C 50 - 60 ppm, below the Ser / Thr CB), by the majority of their heights; the
    default when the list has few peaks there or no signs (ICV68 the BEST HNCACB B-21 was processed with its CA negative, the regular A-24 with its CB negative)"""
    h = pl.height
    if h is None:
        return default
    c = pl.xyz[:, pl.axis("CALI")]
    m = (c >= 50.0) & (c <= 60.0) & np.isfinite(h) & (h != 0)
    if m.sum() < 10:
        return default
    ca = np.sign(h[m]).sum()
    return default if ca == 0 else (-1 if ca > 0 else 1)


def _same_sign(pl: PeakList) -> bool:
    """a list whose CA peaks (13C 50 - 60 ppm) and CB peaks (25 - 45 ppm) have the SAME sign, by at least 70 % of ten or more peaks each: the sign cannot tell CA from CB there. Bruker's
    the CBCA(CO)NH of a lab data set is such a list (234 of 245 peaks positive, CA and CB alike): the sign split put every peak into the CA group, left the CB group empty, and the CB of the
    residue before was lost (its CB then rested on the HNCACB alone and stayed at p ~ 0.6)"""
    h = pl.height
    if h is None:
        return False
    c = pl.xyz[:, pl.axis("CALI")]
    ok = np.isfinite(h) & (h != 0)

    def lean(lo, hi):
        m = ok & (c >= lo) & (c <= hi)
        return (None if m.sum() < 10 else float(np.sign(h[m]).sum()) / int(m.sum()))
    a, b = lean(50.0, 60.0), lean(25.0, 45.0)
    return a is not None and b is not None and abs(a) >= 0.7 and abs(b) >= 0.7 and a * b > 0


def _lean(h, ok_mask) -> Optional[float]:
    """(positive - negative) / n of the heights under the mask; None under ten peaks"""
    m = ok_mask & np.isfinite(h) & (h != 0)
    return None if m.sum() < 10 else float(np.sign(h[m]).sum()) / int(m.sum())


def _signs_by_reference(pl: PeakList, refs: Sequence[PeakList], roots: np.ndarray, tolN: float, tolH: float, ctol: float):
    """(sign of CB, CA and CB have the same sign) of one HNCACB-type list, found by comparing it with the HNCA / HN(CO)CA lists: in each strip a peak at a CA of those
    lists is a CA peak, any other peak (13C 13 - 75 ppm) is a CB peak; the sign of each group is the majority of its heights (at least 70 % of ten or more peaks each).
    None when there is no such list, no heights or no clear majority."""
    if pl.height is None or not len(refs):
        return None
    ca_h, cb_h = [], []
    for N0, H0 in roots:
        v, h = _members_h(pl, N0, H0, tolN, tolH, "CALI")
        ref = np.concatenate([_members(r, N0, H0, tolN, tolH, "CALI") for r in refs])
        if not len(v) or not ref.size:
            continue
        near = np.array([np.min(np.abs(ref - x)) <= ctol for x in v])
        ca_h.append(h[near])
        cb_h.append(h[~near & (v >= 13.0) & (v <= 75.0)])
    if not ca_h:
        return None
    ca, cb = np.concatenate(ca_h), np.concatenate(cb_h)
    a, b = _lean(ca, np.ones(len(ca), bool)), _lean(cb, np.ones(len(cb), bool))
    if a is None or b is None or abs(a) < 0.7 or abs(b) < 0.7:
        return None
    return (1 if b > 0 else -1), a * b > 0


def _signs_by_alanine(pl: PeakList):
    """(sign of CB, same sign) from the CB of alanine (13C 13 - 22 ppm, 15 - 21 for nearly all alanines; no other CB or CA lies there): the sign of those peaks, at least 70 % of five or more; CA from the
    13C 50 - 60 ppm peaks decides whether it is the same sign (unknown: opposite)"""
    h = pl.height
    if h is None:
        return None
    c = pl.xyz[:, pl.axis("CALI")]
    ok = np.isfinite(h) & (h != 0)
    m = ok & (c >= 13.0) & (c <= 22.0)
    if m.sum() < 5:
        return None
    b = float(np.sign(h[m]).sum()) / int(m.sum())
    if abs(b) < 0.7:
        return None
    a = _lean(h, (c >= 50.0) & (c <= 60.0))
    return (1 if b > 0 else -1), (a is not None and abs(a) >= 0.7 and a * b > 0)


def build(lists: Sequence[PeakList], roots: np.ndarray, mult: Optional[np.ndarray] = None,
          tolN: float = 0.6, tolH: float = 0.02, ctol: float = 0.35, min_support: int = 2,
          cb_sign: Optional[int] = None, merge_tol: float = 0.0, exclusive: bool = True) -> List[SpinSystem]:
    """cb_sign: +1/-1 = sign of Cbeta peaks in HNCACB and CBCA(CO)NH (Calpha has the opposite sign);
    when given and heights exist, candidates are also stored split as CBCANH_CA/_CB, CBCAcoNH_CA/_CB. ``exclusive``: a peak that lies in the strips of two roots goes
    only to the root(s) not clearly farther than its nearest root (two amides 0.01-0.02 ppm apart in 1H would otherwise share all their carbons)."""
    by: Dict[str, List[PeakList]] = {}                               # several lists of one kind (an HNCACB and a BEST HNCACB): their peaks together, each list also kept apart
    for pl in lists:
        by.setdefault(pl.kind, []).append(pl)
    out = []
    _NEAREST.clear()
    if exclusive and len(roots):
        for pl in lists:
            nh = pl.nh()
            if len(nh):
                _NEAREST[id(pl)] = np.min(((nh[:, 0][:, None] - roots[:, 0][None]) / tolN) ** 2 + ((nh[:, 1][:, None] - roots[:, 1][None]) / tolH) ** 2, axis=1)
    list_sign = {id(pl): _cb_sign_of(pl, cb_sign) for k in ("CBCANH", "CBCAcoNH", "HNCACBi") for pl in by.get(k, [])} if cb_sign is not None else {}
    list_same = {}                                                   # id(list) -> CA and CB of the list have the same sign
    if cb_sign is not None:
        refs = list(by.get("HNCA", [])) + list(by.get("HNcoCA", []))
        for k in ("CBCANH", "CBCAcoNH", "HNCACBi"):
            for pl in by.get(k, []):
                found = _signs_by_reference(pl, refs, roots, tolN, tolH, ctol) or _signs_by_alanine(pl)          # 1. compared with HNCA / HN(CO)CA, 2. the CB of alanine
                if found:
                    list_sign[id(pl)], list_same[id(pl)] = found
                else:                                                # 3. the rule on the CA region of the list
                    list_same[id(pl)] = _same_sign(pl)
    for i, (N0, H0) in enumerate(roots):
        ss = SpinSystem(i, float(N0), float(H0), 1 if mult is None else int(mult[i]))
        S = {}
        per = {}
        for kind in ("HNCA", "HNcoCA", "CBCANH", "CBCAcoNH", "CcoNH", "HNCACBi"):
            for pl in by.get(kind, []):
                per[(kind, pl.name)] = merge_close(_members(pl, N0, H0, tolN, tolH, "CALI"), merge_tol)
            S[kind] = np.concatenate([_members(pl, N0, H0, tolN, tolH, "CALI") for pl in by[kind]]) if kind in by else np.zeros(0)
        C = {}
        for kind in ("HNCO", "HNcaCO"):
            for pl in by.get(kind, []):
                per[(kind, pl.name)] = merge_close(_members(pl, N0, H0, tolN, tolH, "CO"), merge_tol)
            C[kind] = np.concatenate([_members(pl, N0, H0, tolN, tolH, "CO") for pl in by[kind]]) if kind in by else np.zeros(0)
        ss.npeaks = {k: int(v.size) for k, v in {**S, **C}.items()}
        ss.cands = {k: merge_close(v, merge_tol) for k, v in {**S, **C}.items()}
        if cb_sign is not None:
            for kind in ("CBCANH", "CBCAcoNH", "HNCACBi"):
                cbs, cas = [], []
                for pl in by.get(kind, []):
                    hh = pl.height
                    if hh is None:
                        continue
                    same = list_same.get(id(pl), False)
                    ref_ca = np.concatenate([S.get("HNCA", np.zeros(0)), S.get("HNcoCA", np.zeros(0))])
                    if same and ref_ca.size:                          # CA and CB of one sign: the sign cannot tell them apart, the CA of HNCA / HN(CO)CA in this strip can
                        v, h = _members_h(pl, N0, H0, tolN, tolH, "CALI")
                        isb = np.array([np.min(np.abs(ref_ca - x)) > ctol for x in v], bool)
                        per[(kind + "_CB", pl.name)], per[(kind + "_CA", pl.name)] = merge_close(v[isb], merge_tol), merge_close(v[~isb], merge_tol)
                        cbs.append(v[isb])
                        cas.append(v[~isb])
                    elif np.nanmin(hh) < 0 < np.nanmax(hh) and not same:      # only lists that really carry both signs, CA and CB of opposite sign
                        v, h = _members_h(pl, N0, H0, tolN, tolH, "CALI")
                        isb = np.sign(h) == list_sign.get(id(pl), cb_sign)      # the CB sign of THIS list (a BEST HNCACB processed with its CA negative)
                        per[(kind + "_CB", pl.name)], per[(kind + "_CA", pl.name)] = merge_close(v[isb], merge_tol), merge_close(v[~isb], merge_tol)
                        cbs.append(v[isb])
                        cas.append(v[~isb])
                if cbs:
                    ss.cands[kind + "_CB"] = merge_close(np.concatenate(cbs), merge_tol)
                    ss.cands[kind + "_CA"] = merge_close(np.concatenate(cas), merge_tol)
        ss.per = per

        def far(c, used):
            return all(abs(c - u) > ctol for u in used if u is not None)

        # CA(i-1): seen by HNcoCA / CBCAcoNH (i-1 only) and again in HNCA / CBCANH
        cand = list(S["HNcoCA"]) + list(S["CBCAcoNH"])
        v, hit = _supported(cand, S, ctol)
        if v is not None and hit >= max(min_support, 2):
            ss.CAp = v
            ss.alts["CAp"] = _alternatives(cand, S, ctol, max(min_support, 2))
        ss.support["CAp"] = hit
        # CB(i-1): in CBCAcoNH and CBCANH, not the CA(i-1)
        cand = [c for c in S["CBCAcoNH"] if far(c, [ss.CAp])]
        v, hit = _supported(cand, {k: S[k] for k in ("CBCAcoNH", "CBCANH")}, ctol)
        if v is not None and hit >= 2:
            ss.CBp = v
            ss.alts["CBp"] = _alternatives(cand, {k: S[k] for k in ("CBCAcoNH", "CBCANH")}, ctol, 2)
        ss.support["CBp"] = hit
        # CA(i): in HNCA and CBCANH (and an intra-HNCACB), not an i-1 value
        cand = [c for c in S["HNCA"] if far(c, [ss.CAp, ss.CBp])] + list(ss.cands.get("HNCACBi_CA", []))
        v, hit = _supported(cand, {k: S[k] for k in ("HNCA", "CBCANH", "HNCACBi")}, ctol)
        if v is not None and hit >= 2:
            ss.CA = v
            ss.alts["CA"] = _alternatives(cand, {k: S[k] for k in ("HNCA", "CBCANH")}, ctol, 2)
        ss.support["CA"] = hit
        # CB(i): an intra-HNCACB sees the residue's own CB only (its CB-sign peak, when unique); else HNCACB -> accept only if the choice is (almost) unique
        intra = sorted(set(round(c, 1) for c in ss.cands.get("HNCACBi_CB", []) if 10.0 <= c <= 75.0))
        cand = [c for c in S["CBCANH"] if far(c, [ss.CAp, ss.CBp, ss.CA]) and 10.0 <= c <= 75.0]
        cand = sorted(set(round(c, 1) for c in cand))
        if len(intra) == 1:
            ss.CB = float(intra[0])
        elif len(cand) == 1:
            ss.CB = float(cand[0])
        ss.support["CB"] = len(intra) if len(intra) == 1 else len(cand)
        # CO(i-1): HNCO (i-1) confirmed by HNcaCO
        v, hit = _supported(list(C["HNCO"]), C, ctol)
        if v is not None and hit >= 2:
            ss.COp = v
        elif C["HNCO"].size == 1:
            ss.COp = float(C["HNCO"][0])
        ss.support["COp"] = hit
        # CO(i): HNcaCO peak that is not CO(i-1), if unique
        cand = [c for c in C["HNcaCO"] if far(c, [ss.COp])]
        if len(set(round(c, 1) for c in cand)) == 1:
            ss.CO = float(cand[0])
        out.append(ss)
    _NEAREST.clear()
    return out



AMIDE_EXPS = ("HNCA", "HNcoCA", "CBCANH", "CBCAcoNH", "HNCO", "HNcaCO")


def discover_roots(lists: Sequence[PeakList], roots: np.ndarray, tolN: float = 0.25, tolH: float = 0.012, cN: float = 0.15, cH: float = 0.008, min_exps: int = 3) -> np.ndarray:
    """Amides that the triple-resonance spectra show and the HSQC does not: the HN positions of the peaks of the amide-detected 3D lists are
    grouped (``cN`` / ``cH``); a group with peaks of at least ``min_exps`` different experiments and no root within ``tolN`` / ``tolH`` is a new root (the median
    position). Typical case: two amides 0.01-0.02 ppm apart in 1H that the 2D HSQC picked as one peak (ubiquitin G10 / T22) but the 3D spectra resolve."""
    pts = []
    for pl in lists:
        if pl.kind in AMIDE_EXPS:
            for n, h in pl.nh():
                pts.append((float(n), float(h), pl.kind))
    if not pts:
        return np.zeros((0, 2))
    P = np.array([(n, h) for n, h, _ in pts]); kinds = [k for _, _, k in pts]
    used = np.zeros(len(P), bool); new = []
    order = np.argsort(P[:, 1])
    for i in order:
        if used[i]:
            continue
        m = (np.abs(P[:, 0] - P[i, 0]) <= cN) & (np.abs(P[:, 1] - P[i, 1]) <= cH) & ~used
        idx = np.where(m)[0]
        c = np.median(P[idx], axis=0)
        idx = np.where((np.abs(P[:, 0] - c[0]) <= cN) & (np.abs(P[:, 1] - c[1]) <= cH) & ~used)[0]
        used[idx] = True
        if len({kinds[j] for j in idx}) < min_exps:
            continue
        c = np.median(P[idx], axis=0)
        near = np.any((np.abs(roots[:, 0] - c[0]) <= tolN) & (np.abs(roots[:, 1] - c[1]) <= tolH)) if len(roots) else False
        near = near or any(abs(q[0] - c[0]) <= tolN and abs(q[1] - c[1]) <= tolH for q in new)
        if not near:
            new.append(c)
    return np.array(new) if new else np.zeros((0, 2))


def _confirmed(a: np.ndarray, others: Sequence[np.ndarray], tol: float) -> List[float]:
    """clusters of ``a`` that another spectrum confirms (a peak within ``tol``)"""
    return [float(x) for x in merge_close(np.asarray(a, float), tol) if any(len(o) and np.min(np.abs(np.asarray(o, float) - x)) <= tol for o in others)]


def channel_values(ss: SpinSystem, t: float = 0.3, tc: float = 0.15) -> Dict[str, List[float]]:
    """every value of each channel at a root, as clusters (a root of two residues has two of them): CAp = HN(CO)CA confirmed by HNCA / CBCA(CO)NH; CA = HNCA confirmed by HNCACB, not
    an i-1 value; COp = HNCO confirmed by HN(CA)CO (all HNCO values when nothing confirms); CO = HN(CA)CO, not an i-1 value; CBp / CB = Cbeta of CBCA(CO)NH / HNCACB (sign split)."""
    c = ss.cands
    g = lambda k: c.get(k, np.zeros(0))
    far = lambda v, used, tol: [x for x in v if all(abs(x - u) > tol for u in used)]
    cap = _confirmed(g("HNcoCA"), [g("HNCA"), g("CBCAcoNH_CA"), g("CBCAcoNH")], t)
    cop = _confirmed(g("HNCO"), [g("HNcaCO")], tc) or [float(x) for x in merge_close(g("HNCO"), tc)]
    cbp = [float(x) for x in merge_close(g("CBCAcoNH_CB"), t)] if "CBCAcoNH_CB" in c else []
    ca = far(_confirmed(g("HNCA"), [g("CBCANH_CA"), g("CBCANH")], t), cap, t)
    co = far([float(x) for x in merge_close(g("HNcaCO"), tc)], cop, tc)
    cb = far([float(x) for x in merge_close(g("CBCANH_CB"), t)], cbp, t) if "CBCANH_CB" in c else []
    return dict(CA=ca, CB=cb, CO=co, CAp=cap, CBp=cbp, COp=cop, all_CA=_confirmed(g("HNCA"), [g("CBCANH_CA"), g("CBCANH")], t),
                all_CB=[float(x) for x in merge_close(g("CBCANH_CB"), t)] if "CBCANH_CB" in c else [], all_CO=[float(x) for x in merge_close(g("HNcaCO"), tc)])


def two_residue_roots(sy: Sequence[SpinSystem], t: float = 0.3, tc: float = 0.15) -> List[int]:
    """roots whose strips hold two residues that sit exactly on one amide position: two values of CA(i-1), each confirmed by a second spectrum, and at least two values
    among CO(i-1) and CA(i) together (a junk root with two CA(i-1) and nothing else is not split), and at least three CA values in the HNCA (an HN(CO)CA
    with a weak CA(i) peak of a single residue gives two CA(i-1) but only two HNCA values; found on an older ubiquitin set, K11). On ubiquitin no root of a residue has two confirmed CA(i-1); twelve simulated coincident pairs all have."""
    out = []
    for i, ss in enumerate(sy):
        v = channel_values(ss, t, tc)
        nca = len(merge_close(np.asarray(ss.cands.get("HNCA", np.zeros(0)), float), t))      # two residues: two CA(i) and one or two CA(i-1) in the HNCA; an HN(CO)CA that also shows
        if len(v["CAp"]) >= 2 and len(v["COp"]) + len(v["CA"]) >= 2 and nca >= 3:            # the CA(i) of one residue has only two
            out.append(i)
    return out
