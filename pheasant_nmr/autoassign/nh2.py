"""Side-chain NH2 groups of Asn and Gln from the 15N-HSQC and the 15N-edited spectra.

1. Pairs: two HSQC peaks with the same 15N (within 0.25 ppm) and 1H 0.25-1.3 ppm apart (15N 100-118, 1H 6.2-8.0 ppm) that are not roots of an assigned residue are an NH2
   candidate. A pair is confirmed by the geminal cross peak: in the 15N-TOCSY and 15N-NOESY the strip of one proton has a peak at the 1H of the other (0.03 ppm) and back.
   Each HSQC peak goes to one pair, or to two when the second pair is confirmed from both protons. Without a TOCSY or NOESY only pairs within 0.05 ppm in 15N are taken.
2. Residue: what the NH2 strips see is compared with the assigned side chains and the backbone CA / CB. Asn ND2 sees HB2 / HB3, HA, CB and CA; Gln NE2 sees HG2 / HG3,
   HB2 / HB3, CG and CB. Each expected value scores log(s / q) when an observed value lies within 0.04 ppm (1H) / 0.5 ppm (13C) and log((1 - s) / (1 - q)) when not
   (q = chance of a random value there, s = chance to see it: 0.6 for 1H, 0.4 for 13C). The pairs are put on residues one-to-one, step by step (``stepwise_p``): the clearest
   pair with p >= 0.8 (softmax over the open residues and 'no residue') takes its residue, which is then closed to the others.
3. The NH2 can sit 0.2-0.5 ppm off in 15N in the triple-resonance spectra while the backbone amides agree; ``nh2_offsets`` measures this per spectrum on the pairs and applies it
   to the NH2 strips. The side-chain C' of the HNCO separates Asn (175.5-178.3 ppm) from Gln (178.3-181.5 ppm).
The two protons are named by their shift (downfield H?21, upfield H?22); no stereo-specific assignment is made.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

TOL_H, TOL_C = 0.04, 0.5
MIN_P = 0.8                            # only confident NH2 are given to a residue; the others are listed with their candidates
P_SEEN_H, P_SEEN_C = 0.6, 0.4          # the chance that an expected value is seen in the NH2 strips (their carbons are often not picked)
EXPECT = {"N": dict(H=(("CB", "HB2"), ("CB", "HB3"), ("CA", "HA")), C=("CB", "CA"), names=("ND2", "HD21", "HD22")),
          "Q": dict(H=(("CG", "HG2"), ("CG", "HG3"), ("CB", "HB2"), ("CB", "HB3")), C=("CG", "CB"), names=("NE2", "HE21", "HE22"))}
TYPE_C = {"N": (38.5, 1.5), "Q": (33.8, 1.0)}          # CB of Asn / CG of Gln: the carbon next to the side-chain C' (when it is not assigned)


def _strip(pl, n: float, h: float, frame: str, tn: float = 0.3, th: float = 0.02) -> np.ndarray:
    if pl is None or not len(pl.xyz):
        return np.zeros(0)
    nh = pl.nh()
    d = ((nh[:, 0] - n) / tn) ** 2 + ((nh[:, 1] - h) / th) ** 2
    return pl.xyz[d <= 1.0, pl.axis(frame)]


def find_pairs(hsqc: np.ndarray, used: np.ndarray, lists: Dict[str, object]) -> List[dict]:
    """``hsqc``: (n, 2) N, H of the HSQC peaks; ``used``: bool (n) the peaks that are roots of assigned residues; ``lists``: kind -> calibrated PeakList (TOCSY, NOESY used here)."""
    conf_lists = [lists[k] for k in ("TOCSY", "NOESY") if k in lists]
    frame = {"TOCSY": "HALI", "NOESY": "HNOE"}
    cand = []
    for i in range(len(hsqc)):
        for j in range(i + 1, len(hsqc)):
            if used[i] or used[j]:
                continue
            (n1, h1), (n2, h2) = hsqc[i], hsqc[j]
            dn, dh = abs(n1 - n2), abs(h1 - h2)
            if dn > 0.25 or not (0.25 <= dh <= 1.3) or not (100 <= min(n1, n2) and max(n1, n2) <= 118) or not (6.2 <= min(h1, h2) and max(h1, h2) <= 8.0):
                continue
            c = fw = bw = 0
            for k in ("TOCSY", "NOESY"):
                if k in lists:
                    f_ = int(np.any(np.abs(_strip(lists[k], n1, h1, frame[k]) - h2) <= 0.03))
                    b_ = int(np.any(np.abs(_strip(lists[k], n2, h2, frame[k]) - h1) <= 0.03))
                    c += f_ + b_
                    fw, bw = fw | f_, bw | b_
            if conf_lists and c == 0:
                continue
            if not conf_lists and dn > 0.05:
                continue
            cand.append((-c, dn, i, j, bool(fw and bw)))
    out, taken = [], {}
    for negc, dn, i, j, both in sorted(cand):
        # a peak is in one pair; a second pair only when the cross peak is seen from both protons (two NH2 groups that share one proton position: one HSQC peak, two protons)
        if taken.get(i, 0) + (0 if both else 1) > 1 or taken.get(j, 0) + (0 if both else 1) > 1 or taken.get(i, 0) >= 2 or taken.get(j, 0) >= 2:
            continue
        taken[i], taken[j] = taken.get(i, 0) + 1, taken.get(j, 0) + 1
        hi, lo = (i, j) if hsqc[i, 1] >= hsqc[j, 1] else (j, i)
        out.append(dict(peaks=[int(hi), int(lo)], N=float(np.mean(hsqc[[i, j], 0])), H1=float(hsqc[hi, 1]), H2=float(hsqc[lo, 1]), confirmed=int(-negc)))
    for p in out:
        p["shared"] = [k for k in p["peaks"] if taken.get(k, 0) > 1]
    return out


H_SOURCES = (("HBHAcoNH", "HALI"), ("TOCSY", "HALI"), ("NOESY", "HNOE"), ("HcoNH", "HALI"))
C_SOURCES = ("CBCAcoNH", "CcoNH", "HNcoCA", "HNCA", "CBCANH")          # the CB of Asn / CG of Gln by the two-bond N-C coupling (as CA(i-1) of a backbone NH), CA / CB through the C'
CO_SOURCES = ("HNCO", "HNcaCO")                                          # the side-chain C' itself: Asn CG ~ 177, Gln CD ~ 180
SC_CO = {"N": (175.5, 178.3), "Q": (178.3, 181.5)}


def nh2_offsets(pairs: List[dict], lists: Dict[str, object], backbone_xy: Optional[np.ndarray] = None, wn: float = 0.9, wh: float = 0.06) -> Dict[str, dict]:
    """Where the NH2 protons appear in every 15N-edited spectrum, against the HSQC (ICV84). Spectra that agree with the HSQC on the backbone amides can show the NH2 protons
    0.3-0.8 ppm upfield in 15N (HNCO, HNCA, HN(CO)CA, CBCA(CO)NH, CBCANH, HBHA(CO)NH; not the TOCSY / NOESY): NH-selective transfers (sensitivity-enhanced / TROSY-type) suppress the NH2
    and show the NHD isotopomer of the 90/10 H2O/D2O sample, whose 15N carries the one-bond deuterium isotope shift; the two protons (E / Z) differ, so the downfield (H1) and the upfield (H2)
    proton are measured apart. For every spectrum: the median shift (dN, dH) of the nearest peak to each kind of NH2 proton (within ``wn`` / ``wh``), and the same for the backbone amides
    (``backbone_xy``: their N, H) as the check: only the NH2 off (applied to the NH2 strips) or the whole spectrum (a calibration problem: applied too, with a warning)."""
    out = {}

    def near(pl, pts):
        nh = pl.nh()
        d = []
        for n, h in pts:
            s = np.flatnonzero((np.abs(nh[:, 0] - n) <= wn) & (np.abs(nh[:, 1] - h) <= wh) & (nh[:, 0] <= n + 0.15))     # the isotope shift is upfield in 15N
            if len(s):
                k = s[np.argmin(((nh[s, 0] - n + 0.5) / 0.4) ** 2 + ((nh[s, 1] - h) / 0.01) ** 2)]
                d.append(nh[k] - [n, h])
        return np.array(d).reshape(-1, 2)
    for name, pl in lists.items():
        if name not in dict(H_SOURCES) and name not in C_SOURCES and name not in CO_SOURCES:
            continue
        if pl is None or not len(pl.xyz):
            continue
        rec = dict(n=0, dN=0.0, dH=0.0, applied=False)
        allf = []
        for tag, key in (("1", "H1"), ("2", "H2")):
            d = near(pl, [(p["N"], p[key]) for p in pairs])
            rec["n"] += len(d)
            if len(d) >= 2:
                rec["dN" + tag], rec["dH" + tag] = round(float(np.median(d[:, 0])), 3), round(float(np.median(d[:, 1])), 4)
                allf.append(d)
        if allf:
            a = np.concatenate(allf)
            rec.update(dN=round(float(np.median(a[:, 0])), 3), dH=round(float(np.median(a[:, 1])), 4))
        # a spectrum with a self-peak at the HSQC place for most NH2 protons (the TOCSY / NOESY): not shifted
        nh = pl.nh()
        at0 = sum(1 for p in pairs for h in (p["H1"], p["H2"]) if np.any((np.abs(nh[:, 0] - p["N"]) <= 0.1) & (np.abs(nh[:, 1] - h) <= 0.01)))
        if backbone_xy is not None and len(backbone_xy):
            b = np.array([nh[np.argmin(np.hypot((nh[:, 0] - n) / 0.4, (nh[:, 1] - h) / 0.03))] - [n, h] for n, h in backbone_xy
                          if np.any((np.abs(nh[:, 0] - n) <= wn) & (np.abs(nh[:, 1] - h) <= wh))]).reshape(-1, 2)
            if len(b):
                rec.update(bb_dN=round(float(np.median(b[:, 0])), 3), bb_dH=round(float(np.median(b[:, 1])), 4))
        big = abs(rec["dN"]) > 0.1 or abs(rec["dH"]) > 0.008
        bbig = abs(rec.get("bb_dN", 0.0)) > 0.1 or abs(rec.get("bb_dH", 0.0)) > 0.008
        if rec["n"] >= 3 and big and at0 < 0.5 * 2 * len(pairs):
            rec["applied"] = True
            rec["note"] = ("the whole spectrum is off against the HSQC (backbone amides too): check its calibration" if bbig else
                           "only the NH2 are off (the backbone amides agree; NHD isotopomer of an NH-selective transfer): applied to the NH2 strips")
        out[name] = rec
    return out


def _shift(offsets, k, which: str = ""):
    """the NH2 offset (dN, dH) of spectrum ``k`` for the downfield ('1') or upfield ('2') proton, else the common one"""
    o = (offsets or {}).get(k) or {}
    if not o.get("applied"):
        return (0.0, 0.0)
    return (o.get("dN" + which, o.get("dN", 0.0)), o.get("dH" + which, o.get("dH", 0.0)))


def _rivals(pairs: List[dict], lists: Dict[str, object], offsets: Optional[Dict[str, dict]]) -> Dict[str, np.ndarray]:
    """for every spectrum the positions (N, H) that a strip peak may belong to: every HSQC peak at its place, the NH2 protons moved by the spectrum's NH2 offset"""
    hs = lists["HSQC"].nh() if "HSQC" in lists and lists["HSQC"] is not None and len(lists["HSQC"].xyz) else np.zeros((0, 2))
    prot = np.array([(p["N"], h) for p in pairs for h in (p["H1"], p["H2"])]).reshape(-1, 2)
    which = np.array([w for p in pairs for w in ("1", "2")])
    if len(hs) and len(prot):                                              # the HSQC peaks of the NH2 protons are replaced by the moved protons
        keep = [np.min(np.hypot((prot[:, 0] - n) / 0.3, (prot[:, 1] - h) / 0.005)) > 1.0 for n, h in hs]
        hs = hs[np.array(keep, bool)]
    out = {}
    for k in lists:
        mv = prot.copy()
        for w in ("1", "2"):
            mv[which == w] += np.array(_shift(offsets, k, w))
        out[k] = np.concatenate([hs, mv])
    return out


def _observed(pair: dict, lists: Dict[str, object], offsets: Optional[Dict[str, dict]] = None, rivals: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, np.ndarray]:
    """the values the two strips of the pair show: aliphatic protons, aliphatic carbons, side-chain C' (each as the union and per strip); every spectrum's NH2 offset applied; with
    ``rivals`` a strip peak counts only when no other HSQC peak / NH2 proton is nearer (two NH2 groups 0.02 ppm 15N / 0.03 ppm 1H apart see each other's peaks: ICV84 112.74 / 112.76)"""
    H, C, CO, per = [], [], [], [set(), set()]
    for k_, h in enumerate((pair["H1"], pair["H2"])):
        def strip(k, fr):
            dn, dh = _shift(offsets, k, str(k_ + 1))
            n0, h0 = pair["N"] + dn, h + dh
            pl = lists[k]
            if pl is None or not len(pl.xyz):
                return np.zeros(0)
            nh = pl.nh()
            dist = lambda n, hh: ((nh[:, 0] - n) / 0.35) ** 2 + ((nh[:, 1] - hh) / 0.025) ** 2
            d = dist(n0, h0)
            ok = d <= 1.0
            R = (rivals or {}).get(k)
            if R is not None and len(R) and ok.any():
                for n1, h1 in R:
                    if abs(n1 - n0) < 1e-6 and abs(h1 - h0) < 1e-6:
                        continue                                           # this proton itself (or a shared position)
                    ok &= ~(dist(n1, h1) < d)
            return pl.xyz[ok, pl.axis(fr)]
        for k, fr in H_SOURCES:
            if k in lists:
                v = [x for x in strip(k, fr) if 0.5 <= x <= 5.5]
                H += v
                per[k_] |= {("H", round(x, 2)) for x in v}
        for k in C_SOURCES:
            if k in lists:
                v = [x for x in strip(k, "CALI") if 10.0 <= x <= 75.0]
                C += v
                per[k_] |= {("C", round(x, 1)) for x in v}
        for k in CO_SOURCES:
            if k in lists:
                CO += [x for x in strip(k, "CO") if 170.0 <= x <= 185.0]
    return dict(H=np.array(H), C=np.array(C), CO=np.array(CO), H1=per[0], H2=per[1])


def _both(obs, kind, value, tol) -> bool:
    """the value is seen in the strips of both protons"""
    f = lambda S: any(k == kind and abs(v - value) <= tol for k, v in S)
    return f(obs["H1"]) and f(obs["H2"])


def stepwise_p(S: np.ndarray, min_p: float = MIN_P, swap_p: float = 0.7):
    """The pairs are given their residues one at a time: p of a pair = the softmax of its scores over the residues still open and 'no residue' (score 0); the most probable pair with
    p >= ``min_p`` takes its residue, which is then closed to the others; again until none reaches ``min_p`` (a residue a clear pair has taken does not dilute the others).
    A pair a is not given residue b when another free pair o takes b with p >= 0.5 and the swap test fails: the two placements (a on b, o on its best other open residue or none) and
    (o on b, a on its best other) differ by d in score, and 1 / (1 + exp(-d)) < ``swap_p``.
    Returns (choice per pair: residue column or -1, p per pair and residue (the last values seen), shape (pairs, residues + 1), {pair: (residue column, rival pairs)})."""
    P, R = S.shape
    open_ = np.ones(R, bool)
    choice = -np.ones(P, int)
    contested: Dict[int, tuple] = {}
    M = np.zeros((P, R + 1))
    while True:
        for a in range(P):
            if choice[a] >= 0:
                continue
            z = np.concatenate([np.where(open_, S[a], -np.inf), [0.0]])
            e = np.exp(z - z.max())
            M[a] = e / e.sum()
        free = [a for a in range(P) if choice[a] < 0]
        cand = sorted(((M[a, :R].max(), a, int(M[a, :R].argmax())) for a in free if R and open_.any() and a not in contested), reverse=True)
        pick = None
        for pa, a, b in cand:
            if pa < min_p:
                break
            def alt(x):
                v = [S[x, c] for c in range(R) if open_[c] and c != b]
                return max(v + [0.0])
            rival = [o for o in free if o != a and M[o, b] >= 0.5 and 1.0 / (1.0 + np.exp(-((S[a, b] + alt(o)) - (S[o, b] + alt(a))))) < swap_p]
            if rival:                                                    # another pair fits this residue nearly as well: neither is given it
                contested[a] = (b, rival)
                continue
            pick = (a, b)
            break
        if pick is None:
            return choice, M, contested
        choice[pick[0]] = pick[1]
        open_[pick[1]] = False


def _score_values(expected: Sequence, obs: np.ndarray, tol: float, width: float, seen: float, both=None) -> float:
    """log-likelihood of the expected values against the observed ones; an expected value may be (value, w): w = the chance that the assigned shift is right (its p), the rest is a random
    value (an uncertain side-chain shift that is not seen costs little); ``both(value)`` True adds 0.5 w (seen from both protons of the NH2)"""
    if not len(expected):
        return 0.0
    q = max(min(0.5, len(obs) * 2 * tol / width), 1e-3)
    ex: Dict[float, float] = {}
    for x in expected:                                                   # two protons of a CH2 with one shift count once
        v, w = (x if isinstance(x, tuple) else (x, 1.0))
        ex[round(v, 2)] = max(ex.get(round(v, 2), 0.0), min(max(w, 0.0), 1.0))
    s = 0.0
    for e, w in sorted(ex.items()):
        hit = len(obs) and np.min(np.abs(obs - e)) <= tol
        s += np.log((w * seen + (1 - w) * q) / q) if hit else np.log((w * (1 - seen) + (1 - w) * (1 - q)) / (1 - q))
        if hit and both is not None and both(e):
            s += 0.5 * w
    return float(s)


def assign(pairs: List[dict], seq: str, first: int, side_rows: Sequence[dict], bb_rows: Sequence[dict], lists: Dict[str, object], offsets: Optional[Dict[str, dict]] = None) -> List[dict]:
    """Put the pairs on the Asn / Gln residues (see the module text). Returns the pairs with residue, aa, atom names, p and the evidence."""
    sh: Dict[int, Dict[str, tuple]] = {}                                  # residue -> atom -> (shift, p)
    for r in bb_rows:
        for k in ("CA", "CB"):
            pk = (r.get("pa") or {}).get(k, 0)
            if r.get(k) is not None and pk >= 0.5:
                sh.setdefault(r["residue"], {})[k] = (float(r[k]), float(min(pk, r.get("p") or pk)))
    for x in side_rows:
        if x.get("p") is None or x["p"] < 0.3 or x.get("C") is None:
            continue
        d = sh.setdefault(x["residue"], {})
        d.setdefault(x["carbon"], (float(x["C"]), float(x["p"])))
        if x.get("H") is not None:
            hn = "H" + x["carbon"][1:] + ({"x": "2", "y": "3"}.get(x.get("tag"), "") if x["carbon"] not in ("CA",) else "")
            d.setdefault(hn, (float(x["H"]), float(x["p"])))
    res = [first + j for j, a in enumerate(seq) if a in "NQ"]
    if not pairs or not res:
        return []
    rv = _rivals(pairs, lists, offsets)
    obs = [_observed(p, lists, offsets, rv) for p in pairs]
    S = np.zeros((len(pairs), len(res)))
    for a, p in enumerate(pairs):
        for b, r in enumerate(res):
            aa = seq[r - first]
            e, d = EXPECT[aa], sh.get(r, {})
            eh = [d[h] for c, h in e["H"] if h in d]
            ec = [d[c] for c in e["C"] if c in d]
            s = _score_values(eh, obs[a]["H"], TOL_H, 5.0, P_SEEN_H, lambda v, o=obs[a]: _both(o, "H", v, TOL_H)) + \
                _score_values(ec, obs[a]["C"], TOL_C, 40.0, P_SEEN_C, lambda v, o=obs[a]: _both(o, "C", v, TOL_C))
            if e["C"][0] not in d and len(obs[a]["C"]):                  # the carbon next to C' is not assigned: its type range
                m, w = TYPE_C[aa]
                s += 1.0 if np.any(np.abs(obs[a]["C"] - m) <= w) else 0.0
            co = obs[a]["CO"]
            if len(co):                                                  # the side-chain C' of the HNCO: Asn ~ 177, Gln ~ 180
                lo, hi = SC_CO[aa]
                s += 1.0 if np.any((co >= lo) & (co <= hi)) else (-1.0 if np.any((co >= SC_CO["Q" if aa == "N" else "N"][0]) & (co <= SC_CO["Q" if aa == "N" else "N"][1])) else 0.0)
            S[a, b] = s
    choice, Mg, contested = stepwise_p(S)                                            # one residue per pair and one pair per residue: clear pairs first, their residues closed to the others
    out = []
    for a in range(len(pairs)):
        p = dict(pairs[a])
        pr = Mg[a]
        c = choice[a] if choice[a] >= 0 else len(res)
        best = sorted(range(len(res)), key=lambda b: -S[a, b])[:3]
        p["candidates"] = [dict(residue=res[b], aa=seq[res[b] - first], score=round(float(S[a, b]), 2), p=round(float(pr[b]), 3)) for b in best]
        p["observed"] = dict(H=sorted(round(float(x), 2) for x in set(np.round(obs[a]["H"], 2))), C=sorted(round(float(x), 2) for x in set(np.round(obs[a]["C"], 2))),
                             CO=sorted(round(float(x), 2) for x in set(np.round(obs[a]["CO"], 2))))
        if c < len(res) and pr[c] >= MIN_P:
            r = res[c]
            aa = seq[r - first]
            p.update(residue=r, aa=aa, atoms=list(EXPECT[aa]["names"]), p=round(float(pr[c]), 3), score=round(float(S[a, c]), 2))
        else:
            note = "not assigned: no residue reaches p %.1f (the best is in the candidates)" % MIN_P
            if a in contested:
                b_, riv = contested[a]
                note = "not assigned: %s%d fits another NH2 pair nearly as well (%s)" % (seq[res[b_] - first], res[b_], ", ".join("%.2f / %.2f, %.2f ppm" % (pairs[o]["N"], pairs[o]["H1"], pairs[o]["H2"]) for o in riv))
            p.update(residue=None, aa=None, atoms=None, p=None, score=0.0, note=note)
        out.append(p)
    return sorted(out, key=lambda x: (x["residue"] is None, x["residue"] or 0))
