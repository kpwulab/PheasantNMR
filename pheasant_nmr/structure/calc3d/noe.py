"""NOE restraints of the 3D structure calculation (numpy only): effective distance, restraints from the assigned peaks, tiers, calibration of the intensities and the four classes, shape scores."""
from __future__ import annotations

import collections
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

CLASSES = (("strong", 3.0), ("medium", 4.0), ("weak", 5.5), ("very weak", 6.0))      # upper bound (A) of the intensity classes, on the r^-6 sum distance (lower bound 1.8 A)
CLASS_CUT = (2.7, 3.5, 5.0, 6.0)      # the class of a peak: its calibrated distance r = (K / I)^(1/6) <= these (the bounds above are wider: the intensities give the distance only roughly)


@dataclass
class Restraint:
    id: str
    a: list
    b: list
    upper: float
    lower: float = 1.8
    tag: str = ""


def effective_distance(xyz: np.ndarray, a, b, power: int = 6) -> float:
    """``xyz`` [models, atoms, 3]: (mean over the models of the sum over the proton pairs of r^-6)^(-1/6); an atom is not a partner of itself."""
    a, b = np.asarray(a), np.asarray(b)
    d = np.linalg.norm(xyz[:, a, None, :] - xyz[:, None, b, :], axis=-1)
    same = a[:, None] == b[None, :]
    s = np.where(same[None], 0.0, np.where(same[None], 1.0, d) ** -float(power)).sum(axis=(1, 2)).mean()
    return float(s ** (-1.0 / power))


def klass(r: float) -> Tuple[str, float]:
    for (name, up), cut in zip(CLASSES, CLASS_CUT):
        if r <= cut:
            return name, up
    return CLASSES[-1]


# ---- tiers (the order in which the assigned NOEs are added): T1 clear contacts ... T5 many candidates
def _clear(seq, first, res, site):
    a = seq[res - first] if 0 <= res - first < len(seq) else "X"
    return site in ("H", "HA") or (a == "A" and site == "HB") or (a == "T" and site == "HG2") or (a == "G" and site.startswith("HA"))


def neff(r: dict) -> int:
    return sum(1 for c in r["candidates"] if c["p"] >= 0.05 and c["p"] >= 0.1 * r["candidates"][0]["p"])


def tier(r: dict, seq: str, first: int) -> int:
    n = neff(r)
    c = r["candidates"][0]
    s, p = (r["strip"][0], r["strip"][1]), (c["res"], c["site"])
    aa = lambda res: seq[res - first] if 0 <= res - first < len(seq) else "X"
    if n >= 5:
        return 5
    if n >= 3:
        return 4
    if _clear(seq, first, *s) and _clear(seq, first, *p):
        return 1
    if r["kind"] in ("NOESY", "NOESY4D_CN", "NOESY4D_NN") or (s[1] in ("HA", "HB") and p[1] in ("HA", "HB", "H")):
        return 2
    if aa(p[0]) in "IVLAM" or aa(s[0]) in "IVLAM":
        return 3
    return 4


def site_type(resname: Dict[int, str], res: int, site: str, n: int) -> str:
    if site == "H" and n == 1:
        return "NH"
    if resname.get(res) in ("PHE", "TYR", "TRP", "HIS", "HID", "HIE", "HIP") and site[:2] in ("HD", "HE", "HZ", "HH"):
        return "aromatic"
    return {3: "methyl", 2: "CH2"}.get(n, "CH")


def peak_info(S: dict, resname: dict, P: List[dict], Xtmpl: np.ndarray, Xref: np.ndarray, allpeaks: List[dict]) -> Dict[str, dict]:
    """per assigned peak: the proton groups, their types, I_rel = height / height of the diagonal peak of the strip, the distances in the template ensemble ``Xtmpl`` and in the reference ``Xref``."""
    diag = collections.defaultdict(float)
    for p in allpeaks:
        if p["state"] == "diagonal" and p.get("height"):
            k = (p["job"], tuple(p["strip"]))
            diag[k] = max(diag[k], abs(p["height"]))
    out = {}
    for p in P:
        if p["state"] != "assigned" or not p.get("candidates"):
            continue
        c = p["candidates"][0]
        ga, gb = S.get((p["strip"][0], p["strip"][1])), S.get((c["res"], c["site"]))
        if not ga or not gb or set(ga) == set(gb):
            continue
        dg = diag.get((p["job"], tuple(p["strip"])))
        out["%s:%s" % (p["job"], p["id"])] = dict(p=p, ga=ga, gb=gb, job=p["job"], kind={"NOESY": "15N", "NOESY13C": "13C"}.get(p["kind"], p["kind"].replace("NOESY4D_", "4D-")), irel=abs(p["height"]) / dg if dg and p.get("height") else None,
                                                  stype=site_type(resname, p["strip"][0], p["strip"][1], len(ga)), ptype=site_type(resname, c["res"], c["site"], len(gb)),
                                                  r_tmpl=effective_distance(Xtmpl, ga, gb), r_ref=effective_distance(Xref, ga, gb), overlap=bool(p.get("overlap")))
    return out


def _keys(d):
    """the calibration groups of a peak, the narrowest first: its own spectrum (two lists of one kind - a 15N-NOESY at 850 MHz and the 15N part of an SM-NOESY at
    600 MHz - have different intensity scales), then the experiment type"""
    j, k = "job " + str(d.get("job")), d["kind"]                    # strings: the keys are written joined by "|" (FINAL/K.json)
    return ((j, d["stype"], d["ptype"]), (j, d["stype"]), (j,), (k, d["stype"], d["ptype"]), (k, d["stype"]), (k,))


def calibrate(info: Dict[str, dict], min_p: float = 0.8):
    """K = I_rel * r^6 (r: sum distance in the template ensemble); median per (spectrum, strip type, partner type), then (spectrum, strip type), the spectrum, and the same by
    experiment type when a spectrum has too few peaks. Returns (medians, getter)."""
    v = collections.defaultdict(list)
    for d in info.values():
        if d["irel"] and d["p"]["p"] >= min_p and not d.get("overlap") and not d.get("tentative"):
            k = d["irel"] * d["r_tmpl"] ** 6
            for key in _keys(d):
                v[key].append(k)
    med = {k: float(np.median(x)) for k, x in v.items() if len(x) >= 20}

    def get(d):
        for key in _keys(d):
            if key in med:
                return med[key]
        return None
    return med, get


def class_bounds(info: Dict[str, dict], get) -> Dict[str, list]:
    """``{id: [lower, upper, class name]}`` from the intensities (a peak without an intensity is 'very weak'). A peak whose strip overlaps another assigned strip (two amides,
    or two CH groups, within the strip tolerance at the peak) has a volume that belongs to more than one strip: its intensity says nothing about one distance, so it is 1.8 - 6.0 A
    ('overlap'), in every step."""
    out = {}
    for rid, d in info.items():
        if d.get("overlap"):
            out[rid] = [1.8, CLASSES[-1][1], "overlap"]
            continue
        if d.get("tentative"):                                          # an amide placed by the NOESY rescue, not confirmed yet
            out[rid] = [1.8, CLASSES[-1][1], "tentative"]
            continue
        K = get(d)
        name, up = klass((K / d["irel"]) ** (1 / 6)) if (d["irel"] and K) else CLASSES[-1]
        out[rid] = [1.8, up, name]
    return out


def _combined_upper(ups: List[float]) -> float:
    """the upper bound of one proton pair seen in several peaks (several spectra, or both NOE directions; author
    ): one peak -> its bound; two -> the tighter when they are at most one class apart, else the looser (they
    disagree: an overlapped or mis-calibrated peak must not make it tight); three or more -> the median (the upper one of the middle two)"""
    u = sorted(ups)
    if len(u) == 1:
        return u[0]
    if len(u) == 2:
        ci = [min(range(len(CLASSES)), key=lambda i: abs(CLASSES[i][1] - x)) for x in u]
        return u[0] if abs(ci[0] - ci[1]) <= 1 else u[1]
    return u[len(u) // 2]


def build_restraints(S: dict, peaks: List[dict], bounds: Optional[Dict[str, list]] = None, flat: float = 6.0) -> Tuple[List[Restraint], dict]:
    """One restraint for every pair of proton groups, its bound from all the peaks that give it (``_combined_upper``; the label says how many peaks and spectra); ``bounds``
    by id or ``flat`` (1.8 - 6.0 A)."""
    best, skipped = {}, dict(no_group=0, same=0)
    allrec = collections.defaultdict(list)
    for r in peaks:
        if r["state"] != "assigned" or not r.get("candidates"):
            continue
        c = r["candidates"][0]
        ga, gb = S.get((r["strip"][0], r["strip"][1])), S.get((c["res"], c["site"]))
        alt = r.get("alt")
        if ga and gb and alt:                                          # a peak on two overlapping strips that is not decided: either strip with its partner (r^-6 sum over the union)
            ga2, gb2 = S.get((alt["strip"][0], alt["strip"][1])), S.get((alt["res"], alt["site"]))
            if ga2 and gb2:
                ga, gb = sorted(set(ga) | set(ga2)), sorted((set(gb) | set(gb2)) - (set(ga) | set(ga2)))
        if ga and gb and r.get("alts"):                                # a given restraint with several member pairs (OR): the union of all members (r^-6 sum)
            A_, B_ = set(ga), set(gb)
            for al in r["alts"]:
                a2, b2 = S.get((al["strip"][0], al["strip"][1])), S.get((al["res"], al["site"]))
                if a2 and b2:
                    A_ |= set(a2); B_ |= set(b2)
            ga, gb = sorted(A_), sorted(B_ - A_)
        if not ga or not gb:
            skipped["no_group"] += 1
            continue
        if set(ga) == set(gb):
            skipped["same"] += 1
            continue
        rid = "%s:%s" % (r["job"], r["id"])
        lo, up = (bounds[rid][0], bounds[rid][1]) if bounds and rid in bounds else (1.8, flat)
        key = (tuple(sorted(ga)), tuple(sorted(gb))) if tuple(ga) <= tuple(gb) else (tuple(sorted(gb)), tuple(sorted(ga)))
        rec = Restraint(rid, list(ga), list(gb), up, lo, "%s%s|%s%s|%d|%s|p%.2f" % (r["strip"][0], r["strip"][1], c["res"], c["site"], abs(c["res"] - r["strip"][0]), r["kind"], r["p"]))
        allrec[key].append((rec, r["job"]))
        if key not in best or up < best[key].upper:
            best[key] = rec
    multi = 0
    for key, recs in allrec.items():
        if len(recs) > 1:
            multi += 1
            u = _combined_upper([x.upper for x, _ in recs])
            pick = min((x for x, _ in recs if x.upper >= u - 1e-9), key=lambda x: x.upper)     # the peak whose bound is the combined one
            best[key] = Restraint(pick.id, pick.a, pick.b, u, pick.lower, pick.tag + "|n%d/%d" % (len(recs), len({j for _, j in recs})))
    R = list(best.values())
    return R, dict(peaks=len(peaks), restraints=len(R), skipped=skipped, multi=multi)


# ---- shape scores against the template (CA of the well-defined residues)
def _wkabsch(P, Q, w):
    w = w / w.sum()
    pc, qc = (P * w[:, None]).sum(0), (Q * w[:, None]).sum(0)
    u, s, vt = np.linalg.svd(((P - pc) * w[:, None]).T @ (Q - qc))
    d = np.sign(np.linalg.det(u @ vt))
    return (P - pc) @ (u @ np.diag([1, 1, d]) @ vt) + qc


def tm_score(X, Y):
    L = len(X)
    d0 = max(1.24 * max(L - 15, 1) ** (1 / 3) - 1.8, 0.5)
    best = 0.0
    for L0 in (L, L // 2, L // 4):
        if L0 < 3:
            continue
        for st in range(0, L - L0 + 1, max(L0 // 2, 1)):
            w = np.zeros(L)
            w[st:st + L0] = 1
            for _ in range(15):
                A = _wkabsch(X, Y, w + 1e-9)
                d = np.linalg.norm(A - Y, axis=1)
                best = max(best, float(np.mean(1 / (1 + (d / d0) ** 2))))
                w = (d < d0 + 1.5).astype(float)
                if w.sum() < 3:
                    break
    return best


def rmsd(x, y):
    a, b = x - x.mean(0), y - y.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    s[-1] *= np.sign(np.linalg.det(u @ vt))
    return float(np.sqrt(max((a ** 2).sum() + (b ** 2).sum() - 2 * s.sum(), 0) / len(a)))


def contact_f1(X, Y, sep=6, cut=8.0):
    iu = np.triu_indices(len(X), sep)
    a = np.linalg.norm(X[:, None] - X[None], axis=-1)[iu] < cut
    b = np.linalg.norm(Y[:, None] - Y[None], axis=-1)[iu] < cut
    return float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))
