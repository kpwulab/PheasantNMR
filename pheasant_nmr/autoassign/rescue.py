"""NOESY rescue for SpinWeave: uses the NOESY spectra and a structure to check the backbone assignment and to place amides that the triple-resonance spectra could not.

Input: the rows of the backbone (and side-chain) assignment, the free HSQC peaks (not taken by any residue with p >= ``P_SURE``), the 15N-NOESY (and the 13C-NOESY when
present) and a structure (template or an ensemble from a structure calculation).

* Evidence for placing amide peak k on residue j: NOE-like distances in the structure (r_eff of the proton groups up to 5.5 A) are compared with the strips, forward
  (the 15N-NOESY strip of k shows the shift of the contacting group, 0.03 ppm) and reverse (the strip of the group shows the 1H of k). A contact scores log(r / q) when
  seen and log((1 - r) / (1 - q)) when not; q is the chance of a random match (from the number of peaks of the strip) and r is the detection rate of the distance class
  (< 3, < 4, < 5, < 5.5 A), measured on the assigned residues themselves, so the score follows the quality of the spectra.
* Check: every residue placed with p >= ``P_SURE`` is scored on its own peak; a negative score releases it when another placement scores at least ``MARGIN`` more.
  Residues without an amide proton in the structure are not checked.
* Placement: free peaks x free residues, one-to-one (Hungarian algorithm, with "no residue" at score 0), p = softmax over the residues and "no residue"; p >= ``P_RESCUE``
  is placed, in up to three rounds (placed residues become known atoms of the next round).

Returns the changes; the caller applies them to the rows (``apply``).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

P_SURE, P_RESCUE = 0.9, 0.8
TOL_H, R_MAX = 0.03, 5.5
TERMINI = 2                        # the first and last residues of the structure are neither checked nor placed (G76 of ubiquitin was moved to a wrong peak)
MARGIN = 3.0                       # the check releases a placement when another one scores this much more
BINS = (3.0, 4.0, 5.0, 5.5)


def _bin(d: float) -> int:
    for i, e in enumerate(BINS):
        if d < e:
            return i
    return len(BINS) - 1


def _offsets(pts: np.ndarray, ref: np.ndarray, span) -> Tuple[float, float]:
    from .sidechain13c import align_offset
    if not len(pts) or not len(ref):
        return 0.0, 0.0
    dc, dh, n, _ = align_offset(pts, ref, tol=(0.3, 0.02), span=span, step=(0.05, 0.005))
    return float(dc), float(dh)


class Rescue:
    """``noe15``: (n, 3) HNOE, N, H of the 15N-NOESY; ``noe13``: (n, 3) HNOE, C, H of the 13C-NOESY or None; ``sites``, ``r6``: the structure (``template.build_sites`` / ``r6_matrix``)."""

    def __init__(self, seq: str, first: int, sites, r6, noe15: np.ndarray, noe13: Optional[np.ndarray]):
        from . import template as T
        self.seq, self.first, self.sites, self.r6 = seq, first, sites, r6
        self.R = T.r_eff(r6)
        self.noe15, self.noe13 = noe15, noe13
        self.rates = None

    # ---- the known atoms of a state of the assignment
    def _state(self, rows: List[dict], side: Sequence[dict]):
        from . import writeback as wb, noesy as NS
        A = wb.Assigned(dict(rows=rows, sidechain=dict(rows=list(side))), self.seq, self.first, 0.5)
        M = NS.Model(self.sites, self.r6, A, {})
        P = self.noe15.copy()
        if A.roots:
            dn, dh = _offsets(P[:, [1, 2]], np.array([[n, h] for _, n, h, _ in A.roots]), (2.0, 0.1))
            P[:, 1] += dn; P[:, 2] += dh
        P13 = None
        if self.noe13 is not None and len(self.noe13) and A.groups:
            P13 = self.noe13.copy()
            dc, dh = _offsets(P13[:, [1, 2]], np.array([[c, h] for c, h, *_ in A.groups]), (5.0, 0.1))
            P13[:, 1] += dc; P13[:, 2] += dh
        known = [(k, M.comps[k][0][0]) for k in range(len(self.sites)) if M.comps[k] and M.comps[k][0][2]]
        kk = np.array([k for k, _ in known], int)
        kv = np.array([v for _, v in known], float)
        rev = {}
        for k, v in known:
            s = self.sites[k]
            if s.name == "H":
                n = A.N.get(s.res, (None,))[0]
                if n is not None:
                    rev[k] = P[(((P[:, 1] - n) / 0.3) ** 2 + ((P[:, 2] - v) / 0.02) ** 2) <= 1, 0]
            elif P13 is not None:
                c = A.carbon.get((s.res, s.carbon), (None,))[0]
                if c is not None:
                    rev[k] = P13[(((P13[:, 1] - c) / 0.3) ** 2 + ((P13[:, 2] - v) / 0.02) ** 2) <= 1, 0]
        return M, P, kk, kv, rev

    @staticmethod
    def _strip(P, n, h):
        v = P[(((P[:, 1] - n) / 0.3) ** 2 + ((P[:, 2] - h) / 0.02) ** 2) <= 1, 0]
        return v[np.abs(v - h) > 0.05]                                            # not the diagonal

    def _measure_rates(self, rows, st):
        M, P, kk, kv, rev = st
        hits, tot = np.ones((2, len(BINS))), 2 * np.ones((2, len(BINS)))
        for x in rows:
            hj = M.index.get((x["residue"], "H"))
            if hj is None or not len(kk):
                continue
            O = self._strip(P, x["N"], x["H"])
            d = self.R[hj, kk]
            for k, dist, v in zip(kk[d <= R_MAX], d[d <= R_MAX], kv[d <= R_MAX]):
                b = _bin(dist)
                tot[0, b] += 1
                hits[0, b] += bool(len(O) and np.min(np.abs(O - v)) <= TOL_H)
                if k in rev:
                    tot[1, b] += 1
                    hits[1, b] += bool(len(rev[k]) and np.min(np.abs(rev[k] - x["H"])) <= TOL_H)
        return np.clip(hits / tot, 0.05, 0.95)

    def score(self, st, rates, n: float, h: float, j: int) -> float:
        M, P, kk, kv, rev = st
        hj = M.index.get((j, "H"))
        if hj is None or not len(kk):
            return -50.0
        O = self._strip(P, n, h)
        q = min(0.5, len(O) * 2 * TOL_H / 9.0)
        d = self.R[hj, kk]
        s = 0.0
        for k, dist, v in zip(kk[d <= R_MAX], d[d <= R_MAX], kv[d <= R_MAX]):
            if self.sites[k].res == j and self.sites[k].name == "H":
                continue
            b = _bin(dist)
            r = rates[0, b]
            s += np.log(r / max(q, 1e-3)) if (len(O) and np.min(np.abs(O - v)) <= TOL_H) else np.log((1 - r) / (1 - q))
            if k in rev:
                x = rev[k]
                q2, r2 = min(0.5, len(x) * 2 * TOL_H / 9.0), rates[1, b]
                s += np.log(r2 / max(q2, 1e-3)) if (len(x) and np.min(np.abs(x - h)) <= TOL_H) else np.log((1 - r2) / (1 - q2))
        return float(s)

    def run(self, rows: List[dict], side: Sequence[dict], free_peaks: List[Tuple[int, float, float]], rounds: int = 3, banned=()) -> dict:
        """``rows``: the residues placed with p >= P_SURE: dict(residue, N, H, root); ``free_peaks``: [(root, N, H)]; ``banned``: (residue, root) pairs a structure calculation rejected
        (``confirm``). Returns dict(released, placed, rates)."""
        banned = set(banned)
        from scipy.optimize import linear_sum_assignment
        rows = [dict(x, p=1.0, aa=self.seq[x["residue"] - self.first]) for x in rows]
        have = sorted({st_.res for st_ in self.sites})
        ends = set(have[:TERMINI]) | set(have[-TERMINI:]) if have else set()       # flexible ends of the chain: their NOEs do not follow the structure
        sure = {x["residue"] for x in rows}
        side = [x for x in side if x["residue"] in sure or self.seq[x["residue"] - self.first] == "P"]
        st = self._state(rows, side)
        rates = self._measure_rates(rows, st)
        self.rates = rates
        released = []
        M = st[0]
        U0 = [self.first + j for j, a in enumerate(self.seq) if a != "P" and (self.first + j) not in sure and (self.first + j) not in ends and (self.first + j) in set(have)]
        for x in list(rows):                                                     # the check of SpinWeave's own placements
            if M.index.get((x["residue"], "H")) is None or x["residue"] in ends:  # no amide proton in the structure (e.g. the first residue) or a chain end: not checked
                continue
            sc = self.score(st, rates, x["N"], x["H"], x["residue"])
            if sc >= 0:
                continue
            # released only when the NOESY prefers another placement: this residue on a free peak, or this peak for a free residue (a terminal residue with few NOEs stays)
            alt = max([self.score(st, rates, n, h, x["residue"]) for _, n, h in free_peaks] + [self.score(st, rates, x["N"], x["H"], j) for j in U0] + [-1e9])
            if alt > sc + MARGIN:
                released.append(dict(residue=x["residue"], root=x.get("root"), N=x["N"], H=x["H"], score=round(sc, 2), better=round(alt, 2)))
                rows.remove(x)
        rel = {x["residue"] for x in released}
        side = [x for x in side if x["residue"] not in rel]
        free = list(free_peaks)
        for x in released:                                                       # the peak of a released residue is free again
            if x["root"] is not None and all(f[0] != x["root"] for f in free):
                free.append((x["root"], x["N"], x["H"]))
        U = [self.first + j for j, a in enumerate(self.seq) if a != "P" and (self.first + j) not in {y["residue"] for y in rows} and (self.first + j) not in ends and (self.first + j) in set(have)]
        placed = []
        for rnd in range(1, rounds + 1):
            if not free or not U:
                break
            st = self._state(rows, side)
            S = np.array([[(-50.0 if (j, rt) in banned else self.score(st, rates, n, h, j)) for j in U] for rt, n, h in free])
            cost = np.full((len(free), len(U) + len(free)), 1e6)
            cost[:, :len(U)] = -S
            cost[np.arange(len(free)), len(U) + np.arange(len(free))] = 0.0
            ri, ci = linear_sum_assignment(cost)
            new = []
            for a, b in zip(ri, ci):
                if b >= len(U):
                    continue
                z = np.concatenate([S[a], [0.0]])
                pr = np.exp(z - z.max()); pr /= pr.sum()
                if pr[b] >= P_RESCUE:
                    new.append((a, b, float(pr[b]), float(S[a, b])))
            if not new:
                break
            for a, b, p, sc in new:
                root, n, h = free[a]
                placed.append(dict(residue=U[b], root=root, N=n, H=h, p=round(p, 3), score=round(sc, 2), round=rnd))
                rows.append(dict(residue=U[b], aa=self.seq[U[b] - self.first], p=1.0, N=n, H=h, root=root))
            gone_f = {free[a][0] for a, *_ in new}
            gone_u = {U[b] for _, b, *_ in new}
            free = [f for f in free if f[0] not in gone_f]
            U = [u for u in U if u not in gone_u]
        return dict(released=released, placed=placed, rates=rates.round(3).tolist())


def confirm(seq: str, first: int, rows: List[dict], side: Sequence[dict], ensemble_text: str, noe15: np.ndarray, noe13: Optional[np.ndarray], tentative: Sequence[int],
            holdout: Optional[Dict[int, float]] = None, chain: Optional[str] = None) -> List[dict]:
    """The structure check of the residues placed by the NOESY rescue (tentative): with the ensemble of a structure calculation instead of the template, each tentative residue j is
    scored on its own peak (``Rescue.score``) and against the alternatives: an exchange of peaks with any other placed residue (j on its peak plus it on j's peak, minus its own
    score: a peak keeps its owner's claim; neighbours in a sheet see similar protons), and any unplaced residue on j's peak. ``holdout``: residue ->
    share of its NOEs within their bound (+0.5 A) in the hold-out fold that left them all out (the structure without them). Verdict: **confirmed** = own score > 0, at least ``MARGIN``
    above every alternative and (when known) >= 60 % of its NOEs kept without them; **rejected** = own score < 0 and an alternative at least ``MARGIN`` above it, or < 30 % kept; else
    **undecided**. ``rows``: every placed residue (residue, N, H); the tentative ones are not used as known atoms."""
    from . import template as T
    sites, _ = T.build_sites(ensemble_text, chain, seq, first)
    r6 = T.r6_matrix(sites)
    R = Rescue(seq, first, sites, r6, noe15, noe13)
    tent = set(tentative)
    known = [dict(x, p=1.0, aa=seq[x["residue"] - first]) for x in rows if x["residue"] not in tent and x.get("N") is not None]
    side_k = [x for x in side if x["residue"] not in tent]
    st = R._state(known, side_k)
    rates = R._measure_rates(known, st)
    M = st[0]
    have = sorted({x.res for x in sites})
    cand_res = [r for r in have if seq[r - first] != "P" and M.index.get((r, "H")) is not None]
    placed = [x for x in rows if x.get("N") is not None]
    out = []
    for x in placed:
        j = x["residue"]
        if j not in tent:
            continue
        if M.index.get((j, "H")) is None:
            out.append(dict(residue=j, aa=seq[j - first], N=x["N"], H=x["H"], verdict="undecided", note="no amide proton of this residue in the structure"))
            continue
        own = R.score(st, rates, x["N"], x["H"], j)
        # the alternatives as exchanges, so that a peak keeps its owner's claim: j and a placed residue y swap their peaks (the gain of the swap), or an unplaced residue r takes j's peak
        # (r's score there against j's); an alternative is "better" by its gain over the present placement
        on = {y["residue"]: y for y in placed}
        alts = [(-1e9, "")]
        for y in placed:
            if y["residue"] == j or M.index.get((y["residue"], "H")) is None:
                continue
            g = R.score(st, rates, y["N"], y["H"], j) + R.score(st, rates, x["N"], x["H"], y["residue"]) - R.score(st, rates, y["N"], y["H"], y["residue"])
            alts.append((g, "swap with %s%d" % (seq[y["residue"] - first], y["residue"])))
        for r in cand_res:
            if r != j and r not in on:
                alts.append((R.score(st, rates, x["N"], x["H"], r), "%s%d (unplaced) on this peak" % (seq[r - first], r)))
        alt = max(alts)
        h = (holdout or {}).get(j)
        if own > 0 and own >= alt[0] + MARGIN and (h is None or h >= 0.6):
            v = "confirmed"
        elif (own < 0 and alt[0] >= own + MARGIN) or (h is not None and h < 0.3):
            v = "rejected"
        else:
            v = "undecided"
        out.append(dict(residue=j, aa=seq[j - first], N=round(float(x["N"]), 3), H=round(float(x["H"]), 4), verdict=v, score=round(own, 2), best_alternative=round(float(alt[0]), 2),
                        alternative=alt[1], holdout_kept=None if h is None else round(float(h), 3)))
    return out
