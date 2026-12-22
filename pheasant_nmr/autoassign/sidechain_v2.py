"""Side-chain assignment v2 (docs/SIDECHAIN_V2.md): HN-based evidence first (C(CO)NH, H(CCO)NH / HBHA(CO)NH, 15N-TOCSY on the residue's own strips), confirmed by the
CCH / HCCH-TOCSY at the places of the residue's other groups, then the TOCSY walk for the atoms without HN evidence (passes); two probabilities per atom: Pf (the shift is real) and
Pa (it is this atom's), p = min(Pf, Pa). The preparation (offsets, the CH-group catalogue, the TOCSY partners) is that of ``sidechain13c.run``."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from . import cside as CS

TOL_C, TOL_H, TOL_CL = 0.35, 0.03, 0.25        # 13C against the C(CO)NH, 1H against a strip, 13C against a CCH-TOCSY partner
H_RANGE, C_RANGE = 5.0, 70.0                     # aliphatic ranges for the chance of a match
NULL = -4.5                                      # score of 'no group' (as v1)
NOE_STRONG, NOE_EV = 3.0, 2.0                    # NOE log-likelihood ratio that counts as residue-specific / as evidence; its share of Pf is clipped to NOE_PF
NOE_PF = (-3.0, 6.0)
PRIOR_CAP = 0.5                                  # p of an atom placed by the expected shift alone (status 'prior')
D0 = dict(cconh=0.7, hprev=0.7, hown=0.6, hcch=0.5, cch=0.5, diag_hcch=0.7, diag_cch=0.7, diag_noe=0.6)
LABEL = dict(cconh="C(CO)NH", hprev="H(CCO)NH / HBHA(CO)NH", hown="15N-TOCSY", hcch="HCCH-TOCSY link", cch="CCH-TOCSY link", diag_hcch="HCCH-TOCSY diagonal",
             diag_cch="CCH-TOCSY diagonal", diag_noe="13C-NOESY diagonal", noe="NOE pattern (structure)")
HN = ("cconh", "hprev", "hown")


def _cls(at) -> str:
    return "CA" if at["heavy"] == "CA" else "CB" if at["heavy"] == "CB" else "SC"


def _q(n: int, tol: float, rng: float) -> float:
    """the chance that one of ``n`` values falls within +-tol of a given place by accident"""
    return float(min(0.5, max(n, 0) * 2 * tol / rng))


def _lr(hit: bool, d: float, q: float) -> float:
    q = min(max(q, 1e-3), 0.5)
    return float(np.log(d / q) if hit else np.log((1 - d) / (1 - q)))


class Data:
    """What every atom can be checked against: per residue the strips, per group its TOCSY partners and diagonals (all on the scale of the groups ``G``)."""

    def __init__(self, atoms, G, Cm, Hown, Hprev, hcoNH: bool, P, PC, diag):
        self.atoms, self.G, self.Cm, self.Hown, self.Hprev, self.hcoNH, self.P, self.PC, self.diag = atoms, G, Cm, Hown, Hprev, hcoNH, P, PC, diag
        self.owner: Dict[tuple, int] = {}                # (residue, channel, value index) -> the atom that explains that strip value (set after a pass)
        self.noe_S: Optional[np.ndarray] = None          # the NOE evidence (sidechain_noe.py): log-likelihood ratio per atom and group

    def raw(self, r: int, k: str):
        v = (self.Cm if k == "cconh" else self.Hown if k == "hown" else self.Hprev).get(r)
        return v if v is not None and len(v) else None

    def channels(self, a: int) -> Dict[str, Optional[np.ndarray]]:
        """the residue-specific values the atom can be seen in (None: the channel does not apply to this atom); a strip value that another atom of the residue explains is left out
        (one strip value, one proton / carbon; the two protons of a CH2 share)"""
        at = self.atoms[a]
        r = at["res"]
        out = {}
        for k in ("cconh", "hown", "hprev"):
            v = self.raw(r, k)
            if v is None or (k == "hprev" and not (self.hcoNH or at["heavy"] in ("CA", "CB"))):
                out[k] = None
                continue
            if self.owner:
                keep = []
                for i in range(len(v)):
                    o = self.owner.get((r, k, i))
                    keep.append(o is None or o == a or self.atoms[o]["heavy"] == at["heavy"])
                v = v[np.array(keep, bool)]
            out[k] = v
        return out

    def set_owners(self, placed: Dict[int, int]):
        """every strip value of a residue goes to the placed atom of that residue whose group sits on it and whose prediction fits it best"""
        self.owner = {}
        byres: Dict[int, list] = {}
        for a, g in placed.items():
            byres.setdefault(self.atoms[a]["res"], []).append((a, g))
        for r, lst in byres.items():
            for k in ("cconh", "hown", "hprev"):
                v = self.raw(r, k)
                if v is None:
                    continue
                col, tol, mu, sg = (0, TOL_C, "muC", "sC") if k == "cconh" else (1, TOL_H, "muH", "sH")
                for i, x in enumerate(v):
                    cand = [(abs(x - self.atoms[a][mu]) / self.atoms[a][sg], a) for a, g in lst if abs(self.G[g, col] - x) <= tol]
                    if cand:
                        self.owner[(r, k, i)] = min(cand)[1]


def _hits(vals, x, tol) -> bool:
    return vals is not None and len(vals) > 0 and bool(np.min(np.abs(vals - x)) <= tol)


def score(D: Data, d: Dict[tuple, float], links: Optional[Dict[int, Dict[str, np.ndarray]]] = None):
    """S[a, g] = S2CS prior (as v1) + the likelihood ratios of the hits (HN channels, TOCSY links, the NOE pattern ``D.noe_S`` when set); also the HN hit counts (for shared groups)"""
    atoms, G = D.atoms, D.G
    S = np.zeros((len(atoms), len(G)))
    strong = np.zeros((len(atoms), len(G)), int)
    for a, at in enumerate(atoms):
        s = -0.5 * ((G[:, 0] - at["muC"]) / at["sC"]) ** 2 - 0.5 * ((G[:, 1] - at["muH"]) / at["sH"]) ** 2
        ch = D.channels(a)
        cl = _cls(at)
        for k, vals in ch.items():
            if vals is None or not len(vals):
                continue
            col, tol, rng = (0, TOL_C, C_RANGE) if k == "cconh" else (1, TOL_H, H_RANGE)
            hit = np.min(np.abs(G[:, col][:, None] - vals[None, :]), 1) <= tol
            q = _q(len(vals), tol, rng)
            s = s + np.where(hit, _lr(True, d.get((k, cl), D0[k]), q), 0.0)
            strong[a] += hit
        if links is not None and a in links:
            for k in ("hcch", "cch"):
                n = links[a].get(k)
                if n is None:
                    continue
                if k == "hcch":
                    q = np.array([_q(len(x), TOL_H, H_RANGE) for x in D.P])
                else:
                    q = np.array([_q(len(x), TOL_CL, C_RANGE) for x in D.PC])
                dk = d.get((k, cl), D0[k])
                s = s + np.where(n > 0, np.log(dk / np.clip(q, 1e-3, 0.5)), 0.0)        # a link says "this group belongs to the residue", once per spectrum; the atom is named by the prior
                strong[a] += n > 0                               # residue-specific evidence too (an overlapped Lys CE is linked to its own CD)
        if D.noe_S is not None:
            s = s + D.noe_S[a]
            strong[a] += D.noe_S[a] >= NOE_STRONG                   # a clear NOE pattern places the group in the structure: residue-specific
        S[a] = s
    return S, strong


def _link_matrix(G, partners, col: int, tol: float) -> np.ndarray:
    """L[g, g2] = 1 when the TOCSY strip of group g has a partner at the 1H (col 1) / 13C (col 0) of group g2, or the other way round"""
    nG = len(G)
    L = np.zeros((nG, nG), bool)
    for g, v in enumerate(partners):
        if len(v):
            L[g] = np.min(np.abs(G[:, col][:, None] - np.asarray(v)[None, :]), 1) <= tol
    np.fill_diagonal(L, False)
    return L | L.T


def link_counts(D: Data, placed: Dict[int, int]) -> Dict[int, Dict[str, np.ndarray]]:
    """for every atom: per group, the number of TOCSY links (HCCH: a partner 1H at the 1H of a placed group of the same residue, either way; CCH: the same with the carbons) to the
    groups placed with p >= 0.5 for the other atoms of its residue (``placed``: atom -> group)"""
    if not hasattr(D, "Lh"):
        D.Lh = _link_matrix(D.G, D.P, 1, TOL_H) if any(len(x) for x in D.P) else None
        D.Lc = _link_matrix(D.G, D.PC, 0, TOL_CL) if any(len(x) for x in D.PC) else None
    byres: Dict[int, List[tuple]] = {}
    for a, g in placed.items():
        byres.setdefault(D.atoms[a]["res"], []).append((a, g))
    out = {}
    for a, at in enumerate(D.atoms):
        gs = [g2 for b, g2 in byres.get(at["res"], []) if b != a and D.atoms[b]["heavy"] != at["heavy"]]
        if not gs:
            continue
        out[a] = dict(hcch=D.Lh[:, gs].sum(1).astype(float) if D.Lh is not None else None, cch=D.Lc[:, gs].sum(1).astype(float) if D.Lc is not None else None)
    return out


def balance(S: np.ndarray, atoms, strong: np.ndarray, n_iter: int = 60) -> np.ndarray:
    """Sinkhorn-like balancing: rows (atoms, with 'no group') sum to 1, a group carries at most 1. The two protons of a CH2 count once on a group (one peak); atoms that both have
    two or more residue-specific hits on a group (HN strips, TOCSY links to their own residue) do not compete for it (an overlap: shared). Returns M (atoms, groups + 1), the last column 'no group'."""
    A, nG = S.shape
    if A == 0 or nG == 0:                                   # no atom (no residue with a root) or no group: nothing to balance
        return np.ones((A, nG + 1)) * np.r_[np.zeros(nG), 1.0]
    m = np.maximum(S.max(1), NULL)
    K = np.exp(np.clip(S - m[:, None], -50, 0))
    k0 = np.exp(NULL - m)
    site = {}
    for a, at in enumerate(atoms):
        site.setdefault((at["res"], at["heavy"]), []).append(a)
    sites = list(site.values())
    big = strong >= 2
    cs = np.ones(nG)
    for _ in range(n_iter):
        R = K * cs[None, :]
        tot = R.sum(1) + k0
        M = R / tot[:, None]
        load = np.zeros(nG)
        for mem in sites:
            sub = M[mem]
            if len(mem) > 1:
                sub = sub.max(0, keepdims=True)
            load += sub[0]
        # the strong rows of a group: one counts (the max), the others are taken back out of the load
        sb = np.where(big, M, 0.0)
        load -= sb.sum(0) - sb.max(0)
        cs = cs / np.maximum(load, 1.0)
        cs = np.minimum(cs, 1.0)
    R = K * cs[None, :]
    tot = R.sum(1) + k0
    return np.concatenate([R / tot[:, None], (k0 / tot)[:, None]], 1)


def pf_of(D: Data, a: int, g: int, d: Dict[tuple, float], pi0: float, links=None) -> tuple:
    """Pf of atom a on group g and the evidence (the spectra that show it)"""
    at = D.atoms[a]
    cl = _cls(at)
    G = D.G
    z = np.log(pi0 / (1 - pi0))
    ev = []
    for k, vals in D.channels(a).items():
        if vals is None:
            continue
        x, tol, rng = (G[g, 0], TOL_C, C_RANGE) if k == "cconh" else (G[g, 1], TOL_H, H_RANGE)
        h = _hits(vals, x, tol)
        z += _lr(h, d.get((k, cl), D0[k]), _q(len(vals), tol, rng))
        if h:
            ev.append(k)
    for k in ("diag_hcch", "diag_cch", "diag_noe"):
        dg = D.diag.get(k)
        if dg is None or not len(dg):
            continue
        tc = 0.25 if k != "diag_noe" else 0.25
        h = bool(np.any((np.abs(dg[:, 0] - G[g, 0]) <= tc) & (np.abs(dg[:, 1] - G[g, 1]) <= 0.02)))
        q = min(0.5, len(dg) * (2 * tc / C_RANGE) * (2 * 0.02 / H_RANGE) * 10)          # a diagonal point near this place by chance (x10: the groups are not spread evenly)
        z += _lr(h, d.get((k, "all"), D0[k]), q)
        if h:
            ev.append(k)
    if links is not None and a in links:
        for k in ("hcch", "cch"):
            n = links[a].get(k)
            if n is None or n[g] <= 0:
                continue
            q = _q(len(D.P[g]), TOL_H, H_RANGE) if k == "hcch" else _q(len(D.PC[g]), TOL_CL, C_RANGE)
            z += np.log(d.get((k, cl), D0[k]) / max(q, 1e-3))
            ev.append(k)
    if D.noe_S is not None:
        z += float(np.clip(D.noe_S[a, g], *NOE_PF))
        if D.noe_S[a, g] >= NOE_EV:
            ev.append("noe")
    return float(1 / (1 + np.exp(-np.clip(z, -30, 30)))), ev


def calibrate(D: Data, res: Dict[int, dict], links) -> Dict[tuple, float]:
    """detection rates from the confident atoms (p >= 0.8): per channel and class of atom, (hits + 1) / (n + 2) within 0.05-0.95; an atom counts for channel k only when at least
    two other channels show it (leave one channel out: an atom is not confident because of k and then counted as a hit of k)"""
    cnt: Dict[tuple, list] = {}
    for a, x in res.items():
        if x["p"] < 0.8:
            continue
        at = D.atoms[a]
        cl = _cls(at)
        g = x["g"]
        obs: Dict[tuple, bool] = {}
        for k, vals in D.channels(a).items():
            if vals is None:
                continue
            xv, tol = (D.G[g, 0], TOL_C) if k == "cconh" else (D.G[g, 1], TOL_H)
            obs[(k, cl)] = _hits(vals, xv, tol)
        for k in ("diag_hcch", "diag_cch", "diag_noe"):
            dg = D.diag.get(k)
            if dg is not None and len(dg):
                obs[(k, "all")] = bool(np.any((np.abs(dg[:, 0] - D.G[g, 0]) <= 0.25) & (np.abs(dg[:, 1] - D.G[g, 1]) <= 0.02)))
        if links is not None and a in links:
            for k in ("hcch", "cch"):
                n = links[a].get(k)
                if n is not None:
                    obs[(k, cl)] = bool(n[g] > 0)
        tot = sum(obs.values())
        for key, h in obs.items():
            if tot - h >= 2:
                cnt.setdefault(key, []).append(h)
    return {k: float(np.clip((sum(v) + 1) / (len(v) + 2), 0.05, 0.95)) for k, v in cnt.items() if len(v) >= 5}


def evaluate(D: Data, S, strong, d, pi0, links):
    """one pass: the one-to-one choice (v1's Hungarian with overlaps), the balanced matrix, Pf / Pa / p per atom"""
    asg = CS.assign_global(S)
    site: Dict[tuple, list] = {}
    for a in asg:
        site.setdefault((D.atoms[a]["res"], D.atoms[a]["heavy"]), []).append(a)
    G = D.G
    for mem in site.values():                                               # the two protons of a CH2 sit on one carbon: groups within 0.3 ppm 13C, else the better consistent pair
        if len(mem) != 2:
            continue
        x, y = mem
        gx, gy = asg[x][0], asg[y][0]
        if abs(G[gx, 0] - G[gy, 0]) <= 0.3:
            continue
        best = None
        for keep, move in ((x, y), (y, x)):
            gk = asg[keep][0]
            ok = np.flatnonzero(np.abs(G[:, 0] - G[gk, 0]) <= 0.3)
            gm = int(ok[np.argmax(S[move, ok])])
            tot = S[keep, gk] + S[move, gm]
            if best is None or tot > best[0]:
                best = (tot, move, gm)
        _, move, gm = best
        asg[move] = (gm, any(asg[b][0] == gm for b in asg if b != move))
        # the moved proton may only take groups on its partner's carbon
        keep = x if move == y else y
        ok = np.abs(G[:, 0] - G[asg[keep][0], 0]) <= 0.3
        S[move] = np.where(ok, S[move], S[move] - 50.0)
    used = {}
    for b_, (g_, _) in asg.items():
        used.setdefault(g_, []).append(b_)
    for mem in site.values():                                               # both protons on one group while the same carbon has another free peak in range: two peaks, two protons
        if len(mem) != 2 or mem[0] not in asg or mem[1] not in asg or asg[mem[0]][0] != asg[mem[1]][0]:
            continue
        g0 = asg[mem[0]][0]
        best = None
        for move in mem:
            at = D.atoms[move]
            ok = np.flatnonzero((np.abs(G[:, 0] - G[g0, 0]) <= 0.3) & (np.abs(G[:, 1] - G[g0, 1]) > TOL_H) & (np.abs(G[:, 1] - at["muH"]) <= 3 * at["sH"]) & (G[:, 2] > 0))      # peaks of the HSQC itself (a group added from a TOCSY / NOESY diagonal is not a second peak of the CH2)
            for g in ok:
                holders = used.get(g, [])
                if any(D.atoms[h]["res"] == at["res"] for h in holders):
                    continue                                                # a peak held by the residue itself stays
                weak = bool(holders) and all(strong[h, g] == 0 for h in holders)            # held only by prior-only guesses (no residue-specific evidence)
                if not weak and (any(S[h, g] >= S[move, g] for h in holders) or S[move, g] < S[move, g0] - 3.0):
                    continue                                                # held more strongly, with evidence, by another atom (or far below the shared peak): stays
                if best is None or S[move, g] > best[0]:                    # a second HSQC peak on the carbon of a collapsed CH2 (the second proton counted the first's strip values
                    best = (S[move, g], move, int(g), holders)              # twice) is taken unless an atom with evidence holds it
        if best:
            _, move, g, holders = best
            used[g0].remove(move)
            asg[move] = (g, False)
            used.setdefault(g, []).append(move)
            for h in holders:                                               # the atom that loses the peak takes its best free group, or none
                used[g].remove(h)
                ph = [m for m in site[(D.atoms[h]["res"], D.atoms[h]["heavy"])] if m != h and m in asg]
                free = [x for x in np.argsort(-S[h]) if x not in used and (not ph or abs(G[x, 0] - G[asg[ph[0]][0], 0]) <= 0.3)][:1]
                if free and S[h, free[0]] > NULL:
                    asg[h] = (int(free[0]), False)
                    used.setdefault(int(free[0]), []).append(h)
                else:
                    del asg[h]
    M = balance(S, D.atoms, strong)
    res = {}
    for a, (g, dup) in asg.items():
        pa = float(M[a, g])
        mem = site[(D.atoms[a]["res"], D.atoms[a]["heavy"])]
        if len(mem) == 2:                                                   # x / y not told apart: on either group of the pair
            b = mem[0] if mem[1] == a else mem[1]
            gb = asg[b][0] if b in asg else g
            if gb != g:
                pa = min(1.0, pa + float(M[a, gb]))
        pf, ev = pf_of(D, a, g, d, pi0, links)
        res[a] = dict(g=g, dup=dup, pa=pa, pf=pf, p=min(pa, pf), evidence=ev, strong=int(strong[a, g]))
    return asg, M, res


def run(atoms, G, Cm, Hown, Hprev, hcoNH: bool, P, PC, diag, n_groups_hsqc: int, notes: List[str], noe=None):
    """Returns (assignment {atom: (group, dup)}, per-atom dict(pf, pa, p, evidence, status, ambiguous_with), the detection rates). ``noe``: a ``sidechain_noe.NoeEvidence`` (a structure and
    the NOESY): after the spectra passes, the NOE pattern is added in two rounds (rates measured on the atoms confident without it; the known protons updated after the first round)."""
    D = Data(atoms, G, Cm, Hown, Hprev, hcoNH, P, PC, diag)
    pi0 = float(np.clip(len(atoms) / max(len(G), 1), 0.05, 0.95))
    d: Dict[tuple, float] = {}
    links = None
    asg, M, res = None, None, None
    for it in range(3):                                                     # pass 1: HN evidence; passes 2-3: + TOCSY links to the groups placed before, calibrated rates
        S, strong = score(D, d, links)
        asg, M, res = evaluate(D, S, strong, d, pi0, links)
        d = calibrate(D, res, links) or d
        placed = {a: x["g"] for a, x in res.items() if x["p"] >= 0.5}
        links = link_counts(D, placed)
        D.set_owners(placed)
    S, strong = score(D, d, links)
    asg, M, res = evaluate(D, S, strong, d, pi0, links)
    if noe is not None and noe.available():
        noe.calibrate_axes(res)
        conf0 = {a: x["g"] for a, x in res.items() if x["p"] >= 0.8}
        K = noe.known(conf0)
        noe.measure(res, K)
        for rnd in range(2):
            D.noe_S = noe.scores(noe.known({a: x["g"] for a, x in res.items() if x["p"] >= 0.8}) if rnd else K)
            S, strong = score(D, d, links)
            asg, M, res = evaluate(D, S, strong, d, pi0, links)
        if getattr(noe, "d4", None) and getattr(noe, "rates4", None) is not None:
            notes.append("side-chain 4D NOE evidence: offsets (source C, H; detected X, H) %s; detection rates CN %s / CC %s for <3/<4/<5/<5.5 A; groups with CN peaks %d, with CC peaks %d" % (
                noe.d4["off"], "/".join("%.2f" % v for v in noe.rates4[0]), "/".join("%.2f" % v for v in noe.rates4[1]),
                int(noe.d4["cn"]["has"].sum()) if noe.d4["cn"] is not None else 0, int(noe.d4["cc"]["has"].sum()) if noe.d4["cc"] is not None else 0))
        notes.append("side-chain NOE evidence (structure + NOESY; sidechain_noe.py): %d known protons (amides + confident groups); partner 1H offsets 13C-NOESY %+.3f, 15N-NOESY %+.3f, amide 1H %+.3f ppm; detection rates forward %s / reverse %s for %s A" % (
            noe.n_known, noe.axes["noe13"], noe.axes["noe15"], noe.axes["amide"], "/".join("%.2f" % v for v in noe.rates[0]), "/".join("%.2f" % v for v in noe.rates[1]), "/".join("<%g" % b for b in (3.0, 4.0, 5.0, 5.5))))
    # status and ambiguity sets
    by_g: Dict[int, list] = {}
    for a, x in res.items():
        by_g.setdefault(x["g"], []).append(a)
    for a, x in res.items():
        at = atoms[a]
        others_strong = [b for b in by_g[x["g"]] if b != a and atoms[b]["res"] != at["res"] and res[b]["strong"] >= 2]
        if x["strong"] >= 2 and others_strong:
            x["status"] = "shared"
            x["shared_with"] = [(atoms[b]["res"], atoms[b]["heavy"], atoms[b]["tag"]) for b in others_strong]
        elif any(k in HN for k in x["evidence"]):
            x["status"] = "hn"
        elif any(k in ("hcch", "cch") for k in x["evidence"]):
            x["status"] = "tocsy"
        elif "noe" in x["evidence"]:
            x["status"] = "noe"
        else:
            x["status"] = "prior"
            if x["p"] > PRIOR_CAP:                                          # no residue-specific evidence (a guess from the expected shift): at most probable, never confident
                x["p_uncapped"] = x["p"]
                x["p"] = PRIOR_CAP
        if x["pa"] < 0.8 and x["pf"] >= 0.5:
            g = x["g"]
            mates = [b for b in range(len(atoms)) if b != a and M[b, g] >= 0.1 and not (atoms[b]["res"] == at["res"] and atoms[b]["heavy"] == at["heavy"])]
            if mates and M[a, g] + sum(M[b, g] for b in mates) >= 0.8:
                x["status"] = "ambiguous"
                x["ambiguous_with"] = [(atoms[b]["res"], atoms[b]["heavy"], atoms[b]["tag"], round(float(M[b, g]), 2)) for b in mates]
    n = len(res)
    conf = sum(1 for x in res.values() if x["p"] >= 0.8)
    prob = sum(1 for x in res.values() if x["p"] >= 0.5)
    asd = sum(1 for x in res.values() if x["pf"] >= 0.5 and (x["pa"] >= 0.1 or x["status"] == "ambiguous"))
    notes.append("side chains v2 (HN first, Pf / Pa; docs/SIDECHAIN_V2.md): %d atoms: confident %d, probable %d, assigned %d; prior that a 13C-HSQC group is a CH position %.2f; detection rates %s" % (
        n, conf, prob, asd, pi0, ", ".join("%s/%s %.2f" % (LABEL.get(k, k), c, v) for (k, c), v in sorted(d.items()))))
    return asg, res, d
