"""NOE evidence for the side chains (SpinWeave v2, option ``sidechain_noe``; docs/SIDECHAIN_V2.md): with a structure, the NOESY tells where a CH group of the 13C-HSQC is in the protein.
For an atom (residue, carbon) and a group g (C, H) of the 13C-HSQC:
  forward  the 13C-NOESY strip of g shows the 1H of the known protons near the atom in the structure (the amide H of the backbone assignment, the confident side-chain groups);
  reverse  the strips of those known protons (15N-NOESY for an amide, 13C-NOESY for a CH group) show the 1H of g.
Each expected NOE counts by its distance class (3, 4, 5, 5.5 A), with detection rates measured on the confident atoms of the same spectra (as the backbone rescue, ``rescue.py``) and the
chance of a match from the density of the strip. An empty strip (not picked) gives no information. The result is a log-likelihood ratio per atom and group, added to the score of v2."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

BINS = (3.0, 4.0, 5.0, 5.5)
R_MAX = 5.5
TOL_H, TOL_C, TOL_N = 0.03, 0.3, 0.3            # 1H of a partner; 13C / 15N of a strip
TOL4_C, TOL4_H, TOL4_N = 0.9, 0.09, 0.4           # a 4D source / detected group: the indirect grids of a NUS 4D are coarse (13C ~0.6, 1H ~0.12, 15N ~0.3 ppm)
H_SPAN = 9.0                                     # 1H range of NOESY partners (chance of a match)
DIAG = 0.05                                      # a partner this close to the strip's own 1H is the diagonal: no information
MIN_RATE, MAX_RATE = 0.05, 0.95


def _bin(d: np.ndarray) -> np.ndarray:
    return np.minimum(np.searchsorted(np.array(BINS), d, side="right"), len(BINS) - 1)


def _strip(P: Optional[np.ndarray], x: float, h: float, tol_x: float) -> np.ndarray:
    """partner 1H of the NOESY peaks at (x, h): P (n, 3) = (partner H, heavy, H attached)"""
    if P is None or not len(P):
        return np.zeros(0)
    v = P[(np.abs(P[:, 1] - x) <= tol_x) & (np.abs(P[:, 2] - h) <= TOL_H), 0]
    return v[np.abs(v - h) > DIAG]


def _q(n: int) -> float:
    return float(min(0.5, n * 2 * TOL_H / H_SPAN))


def _off4(P: np.ndarray, R: np.ndarray, span, tol=(0.6, 0.06)) -> Tuple[float, float]:
    """(dX, dH) that puts the most points of a 4D group list P on the reference groups R: a coarse grid over ``span`` (4D grids are coarse), then a fine one around the best"""
    from scipy.spatial import cKDTree
    if not len(P) or not len(R):
        return 0.0, 0.0
    tol = np.array(tol, float)
    t = cKDTree(R / tol)

    def best(xs, hs):
        b = (-1, 0.0, 0.0)
        for dx in xs:
            for dh in hs:
                f = int((t.query((P + [dx, dh]) / tol, distance_upper_bound=1.0)[0] <= 1).sum())
                if f > b[0]:
                    b = (f, float(dx), float(dh))
        return b
    sx, sh = tol[0] / 3, tol[1] / 3
    _, x0, h0 = best(np.arange(-span[0], span[0] + 1e-9, sx), np.arange(-span[1], span[1] + 1e-9, sh))
    _, x1, h1 = best(np.arange(x0 - sx, x0 + sx + 1e-9, sx / 4), np.arange(h0 - sh, h0 + sh + 1e-9, sh / 4))
    return x1, h1


class NoeEvidence:
    """``atoms`` / ``G`` as in sidechain_v2 (G on the scale of the groups); ``sites``, ``R``: the structure (``template.build_sites``, ``r_eff(r6_matrix)``); ``noe13`` (n, 3) the
    13C-NOESY (partner H, C, H attached) with its 13C on the scale of G; ``noe15`` (n, 3) the 15N-NOESY (partner H, N, H) on the scale of the amides; ``amides`` {residue: (N, H)} the
    amides of the backbone assignment that are certain."""

    def __init__(self, atoms, G, sites, R, noe13: Optional[np.ndarray], noe15: Optional[np.ndarray], amides: Dict[int, Tuple[float, float]], noe4d: Optional[dict] = None):
        self.atoms, self.G, self.R = atoms, np.asarray(G, float), np.asarray(R, float)
        by: Dict[tuple, list] = {}
        hsite = {}
        for i, s in enumerate(sites):
            by.setdefault((s.res, s.carbon), []).append(i)
            if s.name == "H":
                hsite[s.res] = i
        self.ia = [by.get((at["res"], at["heavy"]), []) for at in atoms]
        self.S13_raw = [_strip(noe13, self.G[g, 0], self.G[g, 1], TOL_C) for g in range(len(self.G))]
        self.am_raw = [(r, nh, hsite[r], _strip(noe15, nh[0], nh[1], TOL_N)) for r, nh in sorted(amides.items()) if r in hsite]
        self.qf = np.array([_q(len(x)) for x in self.S13_raw])
        self.rates = None
        self.n_known = 0
        self.axes = dict(noe13=0.0, noe15=0.0, amide=0.0)
        self._apply()
        self.d4 = None
        if noe4d:
            self._setup_4d(noe4d)

    # ---- 4D NOESY: CN (source C-H, detected amide) and CC (source C-H, detected C-H); both heavy atoms of every NOE are measured
    def _setup_4d(self, noe4d: dict):
        """noe4d: dict(cn=(n, 4) [C, H source; N, H detected], cc=(n, 4) [C, H source; C, H detected]) of a picked 4D (non-diagonal peaks), any referencing: the offsets to the
        groups G and to the amides are measured here (grid search of the matched count)"""
        _offsets = _off4
        G = self.G
        am = np.array([nh for _, nh, _, _ in self.am_raw]) if self.am_raw else np.zeros((0, 2))
        res_of = [r for r, _, _, _ in self.am_raw]
        d4 = dict(off={}, cn=None, cc=None)
        tol_src = (TOL4_C, TOL4_H)
        if noe4d.get("cn") is not None and len(noe4d["cn"]) and len(am):
            P = np.array(noe4d["cn"], float)
            sc, sh = _offsets(P[:, [0, 1]], G[:, :2], (4.0, 0.15))
            dn, dh = _offsets(P[:, [2, 3]], am, (2.0, 0.1), tol=(0.3, 0.02))
            d4["off"]["cn"] = (round(sc, 3), round(sh, 4), round(dn, 3), round(dh, 4))
            P[:, 0] += sc; P[:, 1] += sh; P[:, 2] += dn; P[:, 3] += dh
            hit = np.zeros((len(G), len(am)), bool)
            has = np.zeros(len(G), bool)
            for c, h, n, hn in P:
                gs = np.where((np.abs(G[:, 0] - c) <= tol_src[0]) & (np.abs(G[:, 1] - h) <= tol_src[1]))[0]
                ks = np.where((np.abs(am[:, 0] - n) <= TOL4_N) & (np.abs(am[:, 1] - hn) <= TOL_H))[0]
                if len(gs):
                    has[gs] = True
                    for g in gs:
                        hit[g, ks] = True
            d4["cn"] = dict(hit=hit, has=has, res=res_of, q=np.clip(hit.sum(1) / max(len(am), 1), 1e-3, 0.5))
        if noe4d.get("cc") is not None and len(noe4d["cc"]):
            P = np.array(noe4d["cc"], float)
            sc, sh = _offsets(P[:, [0, 1]], G[:, :2], (4.0, 0.15))
            dc, dh = _offsets(P[:, [2, 3]], G[:, :2], (4.0, 0.15))
            d4["off"]["cc"] = (round(sc, 3), round(sh, 4), round(dc, 3), round(dh, 4))
            P[:, 0] += sc; P[:, 1] += sh; P[:, 2] += dc; P[:, 3] += dh
            hit = np.zeros((len(G), len(G)), bool)
            for c, h, c2, h2 in P:
                gs = np.where((np.abs(G[:, 0] - c) <= tol_src[0]) & (np.abs(G[:, 1] - h) <= tol_src[1]))[0]
                gd = np.where((np.abs(G[:, 0] - c2) <= TOL4_C) & (np.abs(G[:, 1] - h2) <= TOL_H * 2))[0]
                for g in gs:
                    hit[g, gd] = True
            hit = hit | hit.T                                                   # either way
            np.fill_diagonal(hit, False)
            d4["cc"] = dict(hit=hit, has=hit.any(1), q=np.clip(hit.sum(1) / max(len(G), 1), 1e-3, 0.5))
        self.d4 = d4
        self.rates4 = None

    def _apply(self):
        """the partner 1H axes of the NOESY and the amide 1H on the 1H scale of the 13C-HSQC groups (``self.axes``: the offsets added)"""
        o = self.axes
        self.S13 = [v + o["noe13"] for v in self.S13_raw]
        self.amides = [(r, (nh[0], nh[1] + o["amide"]), s, st + o["noe15"]) for r, nh, s, st in self.am_raw]

    def calibrate_axes(self, res: Dict[int, dict], p_min: float = 0.8, d_max: float = 4.0, win: float = 0.08):
        """offsets of the partner 1H axes (13C-NOESY, 15N-NOESY) and of the amide 1H against the 1H of the 13C-HSQC groups: the median deviation of the nearest strip value for the
        close pairs (< ``d_max`` A) of the confident atoms (within +-``win``); the indirect 1H of a NOESY is often a few 0.01 ppm off, as large as the tolerance"""
        self.axes = dict(noe13=0.0, noe15=0.0, amide=0.0)
        self._apply()
        for step in ("noe13", "noe15", "amide"):
            K = self.known({a: x["g"] for a, x in res.items() if x["p"] >= p_min})
            dev = []
            for a, x in res.items():
                if x["p"] < p_min:
                    continue
                g = x["g"]
                js, ds = self._neighbours(a, K)
                for j, d in zip(js, ds):
                    if d >= d_max:
                        continue
                    k = K[j]
                    amide = k["atom"] is None
                    if step == "noe13" and not amide and len(k["strip"]):                    # strip of a CH group shows g
                        v = k["strip"]; dev.append(v[np.argmin(np.abs(v - self.G[g, 1]))] - self.G[g, 1])
                    elif step == "noe15" and amide and len(k["strip"]):                      # strip of an amide shows g
                        v = k["strip"]; dev.append(v[np.argmin(np.abs(v - self.G[g, 1]))] - self.G[g, 1])
                    elif step == "amide" and amide and len(self.S13[g]):                     # strip of g shows the amide H
                        v = self.S13[g]; dev.append(k["h"] - v[np.argmin(np.abs(v - k["h"]))])
            dev = np.array(dev)
            dev = dev[np.abs(dev) <= win]
            if len(dev) >= 10:
                self.axes[step] = round(float(-np.median(dev)), 4)
                self._apply()
        return self.axes

    def available(self) -> bool:
        return any(len(x) for x in self.S13) or any(len(x[3]) for x in self.amides)

    def known(self, placed: Dict[int, int]):
        """the protons whose 1H is known: the amides and the groups of ``placed`` (atom -> group, the confident atoms); one entry per (residue, carbon, group)"""
        K = [dict(sites=[s], h=nh[1], strip=st, key=("H", r), atom=None, am=i) for i, (r, nh, s, st) in enumerate(self.amides)]
        seen = set()
        for a, g in placed.items():
            at = self.atoms[a]
            key = (at["res"], at["heavy"], g)
            if key in seen or not self.ia[a]:
                continue
            seen.add(key)
            K.append(dict(sites=self.ia[a], h=float(self.G[g, 1]), strip=self.S13[g], key=(at["res"], at["heavy"]), atom=a, g=g))
        self.n_known = len(K)
        return K

    def _tables(self, K):
        """per known proton: its 1H, its strip, the forward / reverse hit tables against every group"""
        G = self.G
        hk = np.array([k["h"] for k in K])
        F = np.zeros((len(G), len(K)), bool)                            # strip of g shows known k
        for g, v in enumerate(self.S13):
            if len(v):
                F[g] = np.min(np.abs(v[:, None] - hk[None, :]), 0) <= TOL_H
        V = np.zeros((len(K), len(G)), bool)                            # strip of k shows g
        for j, k in enumerate(K):
            if len(k["strip"]):
                V[j] = np.min(np.abs(k["strip"][:, None] - G[None, :, 1]), 0) <= TOL_H
        valid = np.abs(G[:, 1][:, None] - hk[None, :]) > DIAG             # same 1H as the group: the diagonal, no information
        has_f = np.array([len(v) > 0 for v in self.S13])
        has_r = np.array([len(k["strip"]) > 0 for k in K])
        qr = np.array([_q(len(k["strip"])) for k in K])
        return hk, F, V, valid, has_f, has_r, qr

    def _neighbours(self, a: int, K) -> Tuple[np.ndarray, np.ndarray]:
        ia = self.ia[a]
        if not ia:
            return np.zeros(0, int), np.zeros(0)
        own = set(ia)
        js, ds = [], []
        for j, k in enumerate(K):
            if own & set(k["sites"]):
                continue                                                # the atom itself (or its CH2 partner)
            d = float(np.min(self.R[np.ix_(ia, k["sites"])]))
            if d <= R_MAX:
                js.append(j); ds.append(d)
        return np.array(js, int), np.array(ds)

    def measure(self, res: Dict[int, dict], K, p_min: float = 0.8) -> np.ndarray:
        """detection rates (2, bins): forward / reverse, from the atoms with p >= ``p_min`` on their groups ((hits + 1) / (n + 2))"""
        hk, F, V, valid, has_f, has_r, qr = self._tables(K)
        hits, tot = np.ones((2, len(BINS))), 2 * np.ones((2, len(BINS)))
        for a, x in res.items():
            if x["p"] < p_min:
                continue
            g = x["g"]
            js, ds = self._neighbours(a, K)
            if not len(js):
                continue
            b = _bin(ds)
            ok = valid[g, js]
            if has_f[g]:
                np.add.at(tot[0], b[ok], 1); np.add.at(hits[0], b[ok], F[g, js][ok])
            r_ok = ok & has_r[js]
            np.add.at(tot[1], b[r_ok], 1); np.add.at(hits[1], b[r_ok], V[js, g][r_ok])
        self.rates = np.clip(hits / tot, MIN_RATE, MAX_RATE)
        self.counts = tot - 2
        if self.d4:
            h4, t4 = np.ones((2, len(BINS))), 2 * np.ones((2, len(BINS)))     # CN, CC
            for a, x in res.items():
                if x["p"] < p_min:
                    continue
                g = x["g"]
                js, ds = self._neighbours(a, K)
                for j, d in zip(js, ds):
                    b, k = int(_bin(np.array([d]))[0]), K[j]
                    if k["atom"] is None and self.d4["cn"] is not None and self.d4["cn"]["has"][g]:
                        t4[0, b] += 1; h4[0, b] += self.d4["cn"]["hit"][g, k["am"]]
                    elif k["atom"] is not None and self.d4["cc"] is not None and self.d4["cc"]["has"][g] and k["g"] != g:
                        t4[1, b] += 1; h4[1, b] += self.d4["cc"]["hit"][g, k["g"]]
            self.rates4 = np.clip(h4 / t4, MIN_RATE, MAX_RATE)
        return self.rates

    def scores(self, K, rates: Optional[np.ndarray] = None) -> np.ndarray:
        """S[a, g]: the log-likelihood ratio of the NOE pattern for atom a on group g"""
        rates = self.rates if rates is None else rates
        hk, F, V, valid, has_f, has_r, qr = self._tables(K)
        qf = np.clip(self.qf, 1e-3, 0.5)
        qr = np.clip(qr, 1e-3, 0.5)
        S = np.zeros((len(self.atoms), len(self.G)))
        for a in range(len(self.atoms)):
            js, ds = self._neighbours(a, K)
            if not len(js):
                continue
            b = _bin(ds)
            rf, rr = rates[0, b], rates[1, b]                           # (n)
            ok = valid[:, js]                                           # (G, n)
            fw = np.where(F[:, js], np.log(rf[None, :] / qf[:, None]), np.log((1 - rf[None, :]) / (1 - qf[:, None])))
            fw = np.where(ok & has_f[:, None], fw, 0.0)
            rv = np.where(V[js].T, np.log(rr / qr[js])[None, :], np.log((1 - rr) / (1 - qr[js]))[None, :])
            rv = np.where(ok & has_r[js][None, :], rv, 0.0)
            S[a] = fw.sum(1) + rv.sum(1)
            if self.d4 and self.rates4 is not None:                         # 4D terms, vectorised over the neighbours of one kind
                for kind, col, key in (("cn", 0, "am"), ("cc", 1, "g")):
                    D = self.d4[kind]
                    if D is None:
                        continue
                    sel = [(j, b_) for j, b_ in zip(js, b) if (K[j]["atom"] is None) == (kind == "cn") and (kind == "cn" or K[j]["g"] is not None)]
                    if not sel:
                        continue
                    cols = np.array([K[j][key] for j, _ in sel]); r4 = self.rates4[col, np.array([b_ for _, b_ in sel])]
                    H4 = D["hit"][:, cols]                                    # (G, n)
                    q = D["q"][:, None]
                    t = np.where(H4, np.log(r4[None, :] / q), np.log((1 - r4[None, :]) / (1 - q))).sum(1)
                    S[a] += np.where(D["has"], t, 0.0)
        return S


def amide_table(rows: Sequence[dict], p_min: float = 0.9) -> Dict[int, Tuple[float, float]]:
    """{residue: (N, H)} of the backbone rows with p >= ``p_min``"""
    return {int(r["residue"]): (float(r["N"]), float(r["H"])) for r in rows if r.get("N") is not None and r.get("H") is not None and (r.get("p") or 0) >= p_min}


def align_noe15(noe15: np.ndarray, amides: Dict[int, Tuple[float, float]]) -> np.ndarray:
    """the 15N-NOESY moved onto the amides (diagonal / strip positions against the HSQC roots)"""
    from .rescue import _offsets
    if noe15 is None or not len(noe15) or not amides:
        return noe15
    P = np.array(noe15, float)
    dn, dh = _offsets(P[:, [1, 2]], np.array(list(amides.values())), (2.0, 0.1))
    P[:, 1] += dn
    P[:, 2] += dh
    return P
