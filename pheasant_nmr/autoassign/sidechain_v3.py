"""Side-chain assignment, staged and starting from the HN strips.

A. HN pairs. For every residue i its own HN-based side-chain data give the carbons (C(CO)NH on the strip of i+1) and the protons (H(CCO)NH and HBHA(CO)NH on the strip of
   i+1, 15N-TOCSY on its own strip). A 13C-HSQC group whose carbon is one of those carbons and whose proton is one of those protons is a C-H group of residue i. The atoms of
   the residue are put on its paired groups by their expected shifts (one-to-one inside the residue; the two protons of a CH2 on one carbon; HBHA(CO)NH protons only for HA / HB).
   Residues are independent: two residues with the same shifts (KKK, EEDA) may take the same group (degenerate, shared); the shifts of each come from its own strips and the
   HSQC peak only pairs C with H.
B. TOCSY. Atoms the HN strips did not show are looked for among the groups linked by the CCH / HCCH-TOCSY to the residue's paired groups (a carbon / proton of one strip at the
   place of the other, either way), by their expected shifts; a group paired by another residue may be taken only as shared.
C. The rest (residues without usable HN strips, atoms without links): the prior-based assignment of ``sidechain_v2`` (prior + all channels + balance).

Pf (the shift is real) comes from what should be seen and what is seen (``sidechain_v2.pf_of``: every channel that applies, hit or miss, with detection rates measured on the
confident atoms and the chance of a match); Pa (the group is this atom's) from the competition inside the residue (stage A / B) or the balance of ``sidechain_v2`` (stage C); a
group shared by residues that each pair it keeps its Pa (status ``shared``). p = min(Pf, Pa); an atom placed by the expected shift alone stays at most probable.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import sidechain_v2 as V2

TOL_C, TOL_H = V2.TOL_C, V2.TOL_H
TOL_LC, TOL_LH = 0.25, 0.03                       # TOCSY link: a partner carbon / proton at a group (set by sidechain13c.run from the points of the spectra)
TOL_SAMEC = 0.25                                  # two 13C-HSQC peaks on one carbon (a CH2): 13C-HSQC against 13C-HSQC
ZMAX = 3.0                                        # an atom is placed only within ZMAX sd of its expected carbon and proton
UNASSIGNED = 6.0                                  # cost of leaving an atom out in the residue's own matching (in units of 0.5 z^2)
SHARED_COST = 1.0                                 # stage B: taking a group that another residue paired
STAGE_B_PAIRS = False                             # stage B by TOCSY pairs (C on an anchor's CCH strip AND H on its HCCH strip) instead of links: tried not adopted
TOCSY_W = 0.75                                    # stage B (pairs): per TOCSY evidence (forward / reverse, HCCH / CCH; +1 for a full TOCSY pair)
COLLAPSE_COST = 2.5                               # the two protons of a CH2 on ONE group: only when no second group of the residue fits (degenerate CH2)
HBHA_HEAVY = ("CA", "CB")
HN_FIRST_MODE = "report"                          # "report" = the HN check is listed per atom (hn_check) but changes nothing; "apply" = taken back / doubtful.
                                                  # "apply" with a fixed 0.3 ppm carbon limit was wrong; kept as report
                                                  # until the evidence rule is agreed with the author
HN_C_TOL = 0.3                                    # HN check: a CA / CB C-H group this far from the backbone's measured carbon is listed
HN_CONFLICT_P = 0.5                               # HN first: a CA / CB proton the HBHA(CO)NH / H(CCO)NH strips (with peaks) do not show: at most probable
HBHA_COST = 2.0                                   # stage A: a CA / CB atom on a proton the HBHA(CO)NH lacks, or a later atom on an HBHA(CO)NH proton
PRIOR_W_A = 1.0                                   # stage A: weight of the expected shifts (0.5 tried fewer CH2 on one peak, but not adopted until checked)


def _prior_cost(at, g, G):
    zc, zh = (G[g, 0] - at["muC"]) / at["sC"], (G[g, 1] - at["muH"]) / at["sH"]
    return 0.5 * (zc * zc + zh * zh), abs(zc) <= ZMAX and abs(zh) <= ZMAX


SWAP_STEREO = {("LEU", "CD1", "CD2"), ("VAL", "CG1", "CG2")}       # stereo pairs: the prior cannot tell them, not tested


def _swap_test(atoms, G, placed, byres) -> Dict[int, dict]:
    """for every two carbons of one residue with the same number of protons, placed on different
    C-H groups, the cost of the names as placed vs swapped (sum of _prior_cost: the S2CS prior, and for CA / CB the backbone's measured carbon). p_swap = the share of the
    swapped names; same_carbon = the two groups sit on one 13C line (two different carbons there: one is suspect; ICV68 auto Ile CG2 / CD1). The data that tell names apart
    (HCCH-COSY neighbours, NOE pattern) are not in it. Report only: {atom: dict(with, p_swap, cost_now, cost_swapped, same_carbon)}"""
    out: Dict[int, dict] = {}
    for r, mem in byres.items():
        slots: Dict[str, list] = {}
        for a in mem:
            if a in placed:
                slots.setdefault(atoms[a]["heavy"], []).append(a)
        names = sorted(slots)
        for i, h1 in enumerate(names):
            for h2 in names[i + 1:]:
                A1 = sorted(slots[h1], key=lambda a: atoms[a]["tag"])
                A2 = sorted(slots[h2], key=lambda a: atoms[a]["tag"])
                rn = atoms[A1[0]]["resname"]
                if len(A1) != len(A2) or (rn, h1, h2) in SWAP_STEREO or {placed[a] for a in A1} & {placed[a] for a in A2}:
                    continue
                if any(atoms[a]["tag"] for a in A1) != any(atoms[a]["tag"] for a in A2):
                    continue
                now = sum(_prior_cost(atoms[a], placed[a], G)[0] for a in A1 + A2)
                sw = sum(_prior_cost(atoms[a], placed[b], G)[0] for a, b in zip(A1 + A2, A2 + A1))
                ps = float(1.0 / (1.0 + np.exp(np.clip(sw - now, -50, 50))))
                same_c = bool(abs(np.mean([G[placed[a], 0] for a in A1]) - np.mean([G[placed[a], 0] for a in A2])) <= 0.2)      # two carbons on one 13C line: one of them is suspect
                for a in A1:
                    if a not in out or abs(out[a]["p_swap"] - 0.5) < abs(ps - 0.5) or ps > out[a]["p_swap"]:
                        out[a] = dict(**{"with": h2}, p_swap=round(ps, 3), cost_now=round(float(now), 2), cost_swapped=round(float(sw), 2), same_carbon=same_c)
                for a in A2:
                    if a not in out or ps > out[a]["p_swap"]:
                        out[a] = dict(**{"with": h1}, p_swap=round(ps, 3), cost_now=round(float(now), 2), cost_swapped=round(float(sw), 2), same_carbon=same_c)
    return out


def _hits(vals, x, tol):
    return vals is not None and len(vals) > 0 and bool(np.min(np.abs(np.asarray(vals) - x)) <= tol)


def _match_residue(atoms, idx_atoms, groups, G, cost_fn):
    """one-to-one inside a residue: atoms x groups (a group may take the two protons of one CH2); returns {atom: group} and the softmax share of the chosen group per atom"""
    if not idx_atoms or not len(groups):
        return {}, {}
    cols = []                                          # each group twice: the second copy only for the CH2 partner of the first
    for g in groups:
        cols += [(g, 0), (g, 1)]
    C = np.full((len(idx_atoms), len(cols) + len(idx_atoms)), 1e6)
    for i, a in enumerate(idx_atoms):
        for j, (g, copy) in enumerate(cols):
            c, ok = cost_fn(a, g)
            if not ok:
                continue
            if copy == 1 and not atoms[a].get("tag"):
                continue                               # only a CH2 proton may share a group with its partner
            C[i, j] = c + (COLLAPSE_COST if copy == 1 else 0.0)
        C[i, len(cols) + i] = UNASSIGNED
    r, c = linear_sum_assignment(C)
    out = {}
    for i, j in zip(r, c):
        if j < len(cols) and C[i, j] < 1e5:
            out[idx_atoms[i]] = cols[j][0]
    # the second copy of a group may only hold the CH2 partner of the atom on the first copy
    by_g: Dict[int, list] = {}
    for a, g in out.items():
        by_g.setdefault(g, []).append(a)
    for g, mem in by_g.items():
        if len(mem) == 2 and not (atoms[mem[0]]["heavy"] == atoms[mem[1]]["heavy"] and atoms[mem[0]].get("tag") and atoms[mem[1]].get("tag")):
            worse = max(mem, key=lambda a: cost_fn(a, g)[0])
            del out[worse]
    share = {}
    for a, g in out.items():                           # Pa inside the residue: the chosen group against the atom's other admissible groups and "unassigned"; the group of
        mate = [out[b] for b in out if b != a and atoms[b]["heavy"] == atoms[a]["heavy"] and atoms[a].get("tag")]       # the CH2 partner is no rival (x / y are not told apart)
        cs = [cost_fn(a, h)[0] for h in groups if cost_fn(a, h)[1] and (h == g or h not in mate)] + [UNASSIGNED]
        z = np.exp(-(np.array(cs) - min(cs)))
        share[a] = float(np.exp(-(cost_fn(a, g)[0] - min(cs))) / z.sum())
    return out, share


# ---- stage B by walking the side chain stair by stair (author
# )
PARENT = {"CB": "CA", "CG": "CB", "CG1": "CB", "CG2": "CB", "CD": "CG", "CD2": "CG", "CE": "CD"}
STAIRS = True                                     # stage B walks the stairs (False: the links)
D1, D2 = 0.75, 0.5                                # detection of a partner one / two bonds away on a strip (TOCSY transfer falls with distance)
NONE_SCORE = -2.0                                 # a carbon left to stage C


SOFT_POW = 2.0                                    # soft evidence: the strip peak's probability to this power
COSY_W = 2.0                                      # the HCCH-COSY step on top of the TOCSY term (one bond apart only)
EV_W = 0.5                                        # the four views of one step (CCH / HCCH, both ways) are not independent: each counts half


def _bonds(rn: str, u: str, v: str) -> int:
    """bonds between two carbons of a residue (through the parents; 99 when not connected, e.g. Met CE)"""
    def up(x):
        chain = [x]
        while _parent(rn, chain[-1]) is not None:
            chain.append(_parent(rn, chain[-1]))
        return chain
    cu, cv = up(u), up(v)
    for i, x in enumerate(cu):
        if x in cv:
            return i + cv.index(x)
    return 99


def _parent(resname: str, heavy: str):
    if heavy == "CD1":
        return "CG1" if resname == "ILE" else "CG"
    if resname == "MET" and heavy == "CE":
        return None                               # beyond the sulphur: no TOCSY transfer
    return PARENT.get(heavy)


def _q(n: int, tol: float, rng: float) -> float:
    return float(np.clip(n * 2 * tol / rng, 0.02, 0.6))


def _stairs(atoms, G, P, PC, placed, stage, pa, paired_by, byres, soft=None, cosy=None) -> int:
    """for every residue with anchors (stage A): its free carbons, nearest to the anchors first, each a group (or none) chosen by a beam search over the whole side chain; a step is
    scored with the anchors and placed carbons within two bonds: the carbon on their CCH strips and theirs on its strip, the proton on their HCCH strips and theirs on its strip
    (log-likelihood ratios with the strip's chance of a match), plus the expected shifts.
    ``cosy``: the HCCH-COSY strips (proton partners per group). A COSY peak shows a one-bond neighbour only, so it is a stair step
    in itself: for two carbons one bond apart, the partner's proton on the other's COSY strip adds ``COSY_W`` x log(detection / chance) (a miss on a COSY strip with peaks
    costs the same way); two or more bonds apart the COSY is not expected to show anything and gives no evidence. This comes on top of the TOCSY term, in which the COSY
    peaks are counted as well (they are merged into the HCCH-TOCSY list), so a step that the COSY confirms scores higher than one the TOCSY alone shows."""
    sH, sC = soft if soft else (None, None)
    hasH, hasC = any(len(x) for x in P) or sH is not None, any(len(x) for x in PC) or sC is not None
    if not (hasH or hasC):
        return 0
    # the chance of a match, measured per strip and dimension: the share of all groups whose shift sits on one of the strip's partners (crowded strips and regions score low)
    qs = {}
    for L, col, tol, key in ((PC, 0, TOL_LC, "C"), (P, 1, TOL_LH, "H")):
        q = np.zeros(len(G))
        for g in range(len(G)):
            if len(L[g]):
                q[g] = float((np.min(np.abs(G[:, col][:, None] - np.asarray(L[g])[None, :]), 1) <= tol).mean())
        qs[key] = np.clip(q, 0.02, 0.8)
    # the detection, measured on the anchors (stage A) of the residues: pairs one / two bonds apart, the partner's shift on the strip
    det = {}
    for key, L, col, tol in (("C", PC, 0, TOL_LC), ("H", P, 1, TOL_LH)):
        for d_ in (1, 2):
            hit = tot = 0
            for r, mem in byres.items():
                rn = atoms[mem[0]]["resname"]
                anc = {}
                for a in mem:
                    if stage.get(a) == "A":
                        anc.setdefault(atoms[a]["heavy"], placed[a])
                for u, gu in anc.items():
                    for v, gv in anc.items():
                        if u != v and gu != gv and _bonds(rn, u, v) == d_ and len(L[gu]):
                            tot += 1
                            hit += _hits(L[gu], G[gv, col], tol)
            det[(key, d_)] = float(np.clip((hit + 1) / (tot + 2), 0.2, 0.95)) if tot >= 5 else (D1 if d_ == 1 else D2)
    if cosy is not None:                               # the COSY: chance per strip, one-bond detection measured on the anchors like the TOCSY's
        qk = np.zeros(len(G))
        for g in range(len(G)):
            if len(cosy[g]):
                qk[g] = float((np.min(np.abs(G[:, 1][:, None] - np.asarray(cosy[g])[None, :]), 1) <= TOL_LH).mean())
        qs["K"] = np.clip(qk, 0.02, 0.8)
        hit = tot = 0
        for r, mem in byres.items():
            rn = atoms[mem[0]]["resname"]
            anc = {}
            for a in mem:
                if stage.get(a) == "A":
                    anc.setdefault(atoms[a]["heavy"], placed[a])
            for u, gu in anc.items():
                for v, gv in anc.items():
                    if u != v and gu != gv and _bonds(rn, u, v) == 1 and len(cosy[gu]):
                        tot += 1
                        hit += _hits(cosy[gu], G[gv, 1], TOL_LH)
        det[("K", 1)] = float(np.clip((hit + 1) / (tot + 2), 0.2, 0.95)) if tot >= 5 else D1
    n_done = 0
    for r, mem in byres.items():
        rn = atoms[mem[0]]["resname"]
        nodes: Dict[str, list] = {}
        for a in mem:
            nodes.setdefault(atoms[a]["heavy"], []).append(a)
        fixed = {hv: placed[ats[0]] for hv, ats in nodes.items() if any(stage.get(b) == "A" for b in ats) and ats[0] in placed}
        free = [hv for hv, ats in nodes.items() if hv not in fixed and not any(b in placed for b in ats)]
        if not fixed or not free:
            continue

        def dist(u, v, rn=rn):
            return _bonds(rn, u, v)
        order = sorted(free, key=lambda hv: min(dist(hv, f) for f in fixed))
        cands = {}
        for hv in order:
            lst = []
            for g in range(len(G)):
                if g in fixed.values() or (g in paired_by and r not in paired_by[g]):
                    continue
                best = min((_prior_cost(atoms[a], g, G) for a in nodes[hv]), key=lambda t: t[0])
                if best[1]:
                    lst.append((g, -best[0]))
            cands[hv] = lst

        def step(hv, g, asg):
            sc = 0.0
            n_hit = 0
            for u, gu in asg.items():
                if gu is None:
                    continue
                d = dist(hv, u)
                if d > 2:
                    continue
                for L, col, tol, key, have, Ls in ((PC, 0, TOL_LC, "C", hasC, sC), (P, 1, TOL_LH, "H", hasH, sH)):
                    if not have:
                        continue
                    dt = det[(key, d)]
                    for a_, b_ in ((gu, g), (g, gu)):              # b's shift on a's strip
                        if len(L[a_]) == 0 and (Ls is None or len(Ls[a_][0]) == 0):
                            continue
                        q = qs[key][a_]
                        if Ls is not None:                         # soft: the probability of the strip peak at b's shift (every candidate keeps its probability)
                            v, pr = Ls[a_]
                            near = np.abs(v - G[b_, col]) <= tol
                            ph = float(pr[near].max()) if near.any() else 0.0
                            ph = ph ** SOFT_POW                    # a low-probability peak is more often there by chance than the chance measured on the kept peaks
                            ph = max(ph, 1.0 if _hits(L[a_], G[b_, col], tol) else 0.0) if len(L[a_]) else ph
                        else:
                            ph = 1.0 if _hits(L[a_], G[b_, col], tol) else 0.0
                        sc += EV_W * ph * np.log(dt / q)
                        if d == 1:
                            sc += EV_W * (1 - ph) * np.log((1 - dt) / (1 - q))
                        n_hit += ph >= 0.5
                if cosy is not None and d == 1:            # the COSY step: one bond apart only
                    dt = det[("K", 1)]
                    for a_, b_ in ((gu, g), (g, gu)):
                        if len(cosy[a_]) == 0:
                            continue
                        q = qs["K"][a_]
                        ph = 1.0 if _hits(cosy[a_], G[b_, 1], TOL_LH) else 0.0
                        sc += COSY_W * EV_W * (ph * np.log(dt / q) + (1 - ph) * np.log((1 - dt) / (1 - q)))
                        n_hit += ph >= 0.5
            return sc, n_hit
        beam = [(0.0, dict(fixed), {})]
        for hv in order:
            nb = []
            for sc, asg, ev in beam:
                nb.append((sc + NONE_SCORE, dict(asg, **{hv: None}), dict(ev, **{hv: 0})))
                used = {x for x in asg.values() if x is not None}
                for g, pri in cands[hv]:
                    if g in used:
                        continue
                    s_, nh = step(hv, g, asg)
                    if nh == 0:
                        continue                                  # not on any stair: no TOCSY support
                    nb.append((sc + pri + s_, dict(asg, **{hv: g}), dict(ev, **{hv: nh})))
            nb.sort(key=lambda t: -t[0])
            beam = nb[:24]
        sc0, best, ev = beam[0]
        for hv in order:
            g = best[hv]
            if g is None:
                continue
            alts = []                                             # Pa: this carbon's group against its alternatives, the rest of the chain as chosen
            rest = {u: x for u, x in best.items() if u != hv}
            used = {x for x in rest.values() if x is not None}
            for g2, pri in cands[hv]:
                if g2 in used:
                    continue
                s_, nh = step(hv, g2, rest)
                if nh:
                    alts.append(pri + s_)
            alts.append(NONE_SCORE)
            mine = [pri for g2, pri in cands[hv] if g2 == g][0] + step(hv, g, rest)[0]
            z = np.exp(np.array(alts) - max(alts + [mine]))
            share = float(np.exp(mine - max(alts + [mine])) / z.sum()) if z.sum() > 0 else 1.0
            for a in nodes[hv]:
                placed[a], stage[a], pa[a] = g, "B", min(1.0, share)
                n_done += 1
    return n_done


def _split_ch2(atoms, G, P, placed, stage, pa, paired_by, byres) -> int:
    """Both protons of a CH2 on one peak g1, while another peak g2 on the same carbon (13C within TOL_LC, 1H within ZMAX sd of the proton's expected shift, not taken by another
    atom of the residue nor paired by another residue's HN strips) is confirmed by the HCCH-TOCSY: the two protons on each other's strips (geminal), or the proton of g2 on the
    strip of another placed group of the residue (e.g. its CA). The proton that fits g2 better moves there; the pair keeps its Pa. Returns the number of CH2 split."""
    if not any(len(x) for x in P):
        return 0
    n = 0
    for r, mem in byres.items():
        site: Dict[str, list] = {}
        for a in mem:
            if atoms[a].get("tag") and a in placed:
                site.setdefault(atoms[a]["heavy"], []).append(a)
        for hv, two in site.items():
            if len(two) != 2 or placed[two[0]] != placed[two[1]]:
                continue
            g1 = placed[two[0]]
            used = {placed[b] for b in mem if b in placed}
            other = [placed[b] for b in mem if b in placed and atoms[b]["heavy"] != hv]
            best = None
            for g2 in range(len(G)):
                if g2 in used or abs(G[g2, 0] - G[g1, 0]) > TOL_SAMEC or abs(G[g2, 1] - G[g1, 1]) <= TOL_H:
                    continue
                if g2 in paired_by and r not in paired_by[g2]:
                    continue
                gem = _hits(P[g1], G[g2, 1], TOL_LH) or _hits(P[g2], G[g1, 1], TOL_LH)
                via = sum(1 for g in other if _hits(P[g], G[g2, 1], TOL_LH))
                if not (gem or via):
                    continue
                for a in two:
                    c, ok = _prior_cost(atoms[a], g2, G)
                    if ok and (best is None or c < best[0]):
                        best = (c, a, g2)
            if best is not None:
                _, a, g2 = best
                placed[a] = g2
                stage[a] = stage[a] if stage[a] in ("A", "B") else "B"
                n += 1
    return n


def run(atoms, G, Cm, Hown, Hprev, hcoNH: bool, P, PC, diag, n_groups_hsqc: int, notes: List[str], noe=None, hbha: Optional[Dict[int, np.ndarray]] = None, soft=None, hn_check: Optional[str] = None, hn_h_tol: float = TOL_H,
        cosy=None):
    """Returns (assignment {atom: (group, dup)}, per-atom dict(pf, pa, p, evidence, status, stage, ...), the detection rates), as ``sidechain_v2.run``."""
    # the v2 run: the detection rates, the links, and the answer for stage C
    v2notes: List[str] = []
    asg2, res2, d = V2.run(atoms, G, Cm, Hown, Hprev, hcoNH, P, PC, diag, n_groups_hsqc, v2notes, noe=noe)
    D = V2.Data(atoms, G, Cm, Hown, Hprev, hcoNH, P, PC, diag)
    pi0 = float(np.clip(len(atoms) / max(len(G), 1), 0.05, 0.95))
    byres: Dict[int, List[int]] = {}
    for a, at in enumerate(atoms):
        byres.setdefault(at["res"], []).append(a)
    # ---- A. HN pairs
    placed: Dict[int, int] = {}
    stage: Dict[int, str] = {}
    pa: Dict[int, float] = {}
    paired_by: Dict[int, set] = {}
    for r, mem in byres.items():
        cv = np.asarray(Cm.get(r, []), float)
        hb = np.asarray((hbha or {}).get(r, []), float) if hbha else np.zeros(0)
        hv = np.concatenate([np.asarray(Hprev.get(r, []), float), np.asarray(Hown.get(r, []), float), hb]) if (Hprev.get(r) is not None or Hown.get(r) is not None) else np.zeros(0)
        if not len(cv) or not len(hv):
            continue
        groups = [g for g in range(len(G)) if _hits(cv, G[g, 0], TOL_C) and _hits(hv, G[g, 1], TOL_H)]
        if not groups:
            continue

        def cost_a(a, g, hb=hb):
            c, ok = _prior_cost(atoms[a], g, G)
            c *= PRIOR_W_A
            if len(hb):                                # HBHA(CO)NH shows HA / HB only: a proton on it is HA / HB, one not on it is beyond CB (soft: shifts can coincide)
                on_hb = _hits(hb, G[g, 1], TOL_H)
                if on_hb != (atoms[a]["heavy"] in HBHA_HEAVY):
                    c += HBHA_COST
            return c, ok
        m, sh = _match_residue(atoms, mem, groups, G, cost_a)
        for a, g in m.items():
            placed[a], stage[a], pa[a] = g, "A", sh[a]
            paired_by.setdefault(g, set()).add(r)
    nA = len(placed)
    # ---- B. TOCSY pairs (the 13C TOCSY give near-full side-chain strips): the residue's paired groups (stage A) are its anchors; the HCCH-TOCSY strips
    # of the anchors give the protons of the spin system, the CCH-TOCSY strips its carbons. A group whose proton is on an anchor's HCCH strip AND whose carbon is on an anchor's CCH
    # strip is a TOCSY pair of the residue (both dimensions, as the HN pair); the anchors' shifts on the group's own strips (the reverse) add evidence.
    hasH, hasC = any(len(x) for x in P), any(len(x) for x in PC)
    if STAIRS:
        _stairs(atoms, G, P, PC, placed, stage, pa, paired_by, byres, soft, cosy=cosy)
    Lh = V2._link_matrix(G, P, 1, TOL_LH) if hasH else None
    Lc = V2._link_matrix(G, PC, 0, TOL_LC) if hasC else None
    for r, mem in byres.items():
        if not STAGE_B_PAIRS:                          # the links (default; the TOCSY pairs below made more atoms confident without more of them right)
            own = [placed[a] for a in mem if a in placed]
            left = [a for a in mem if a not in placed]
            if not own or not left or (Lh is None and Lc is None):
                continue
            link = np.zeros(len(G))
            for L in (Lh, Lc):
                if L is not None:
                    link += L[:, own].sum(1)
            cand = [g for g in np.flatnonzero(link > 0) if g not in own]

            def cost_l(a, g, link=link, r=r):
                c, ok = _prior_cost(atoms[a], g, G)
                c -= 1.5 * min(link[g], 3)
                if g in paired_by and r not in paired_by[g]:
                    c += SHARED_COST
                return c, ok
            m, sh = _match_residue(atoms, left, cand, G, cost_l)
            for a, g in m.items():
                placed[a], stage[a], pa[a] = g, "B", sh[a]
            continue
        own = [placed[a] for a in mem if a in placed]
        left = [a for a in mem if a not in placed]
        if not own or not left or not (hasH or hasC):
            continue
        Hs = np.concatenate([np.asarray(P[g], float) for g in own]) if hasH else np.zeros(0)
        Cs = np.concatenate([np.asarray(PC[g], float) for g in own]) if hasC else np.zeros(0)
        ownH, ownC = G[own, 1], G[own, 0]
        ev = np.zeros(len(G))
        for g in range(len(G)):
            if g in own:
                continue
            hF = hasH and _hits(Hs, G[g, 1], TOL_LH)
            cF = hasC and _hits(Cs, G[g, 0], TOL_LC)
            hR = hasH and len(P[g]) > 0 and bool(np.any(np.min(np.abs(np.asarray(P[g])[:, None] - ownH[None, :]), 0) <= TOL_LH))
            cR = hasC and len(PC[g]) > 0 and bool(np.any(np.min(np.abs(np.asarray(PC[g])[:, None] - ownC[None, :]), 0) <= TOL_LC))
            pair = (hF or not hasH) and (cF or not hasC) and (hF or cF)       # both dimensions on the anchors' strips (the one spectrum given: its dimension)
            n_ev = int(hF) + int(cF) + int(hR) + int(cR)
            if pair or (n_ev >= 2 and (hF or hR) and (cF or cR or not hasC)):
                ev[g] = n_ev + (1.0 if pair else 0.0)
        cand = [g for g in np.flatnonzero(ev > 0)]

        def cost_b(a, g, ev=ev, r=r):
            c, ok = _prior_cost(atoms[a], g, G)
            c -= TOCSY_W * ev[g]
            if g in paired_by and r not in paired_by[g]:
                c += SHARED_COST
            return c, ok
        m, sh = _match_residue(atoms, left, cand, G, cost_b)
        for a, g in m.items():
            placed[a], stage[a], pa[a] = g, "B", sh[a]
    nB = sum(1 for s in stage.values() if s == "B")
    # ---- C. the rest from v2 (a group paired by another residue only as shared)
    for a, (g, dup) in asg2.items():
        if a in placed:
            continue
        r = atoms[a]["res"]
        if any(placed.get(b) == g for b in byres[r] if b != a and not (atoms[b]["heavy"] == atoms[a]["heavy"])):
            continue                                   # the group went to another atom of the residue in A / B
        placed[a], stage[a], pa[a] = g, "C", float(res2[a]["pa"])
    nC = sum(1 for s in stage.values() if s == "C")
    # ---- HN first: a CA / CB placed by the TOCSY (B) or by v2 (C) must
    # agree with the backbone's measured carbon (0.3 ppm), else it is taken back; its proton must be on the residue's HN strips when the HBHA(CO)NH strip has peaks, else it
    # is kept only as a doubtful placement (p <= 0.5, status hn-conflict)
    global HN_FIRST_MODE
    mode_saved = HN_FIRST_MODE
    if hn_check in ("report", "apply"):
        HN_FIRST_MODE = hn_check
    hn_out, hn_conf, hn_flags, hn_moved = 0, set(), {}, 0
    # the precision between the 13C-HSQC carbon and the backbone's CA / CB, measured on the HN pairs (stage A) of this protein 
    # (P1): the systematic difference per atom (ICV68 auto picks: HSQC CA - HNCA CA = -0.07 to -0.10 ppm, CB 0) is measured and removed before the limit
    med_c, dd = {}, []
    for hv in HBHA_HEAVY:
        d_ = [G[placed[a], 0] - atoms[a]["muC"] for a in placed if stage.get(a) == "A" and atoms[a]["heavy"] == hv and atoms[a]["sC"] <= 0.3 + 1e-9]
        med_c[hv] = float(np.median(d_)) if len(d_) >= 10 else 0.0
        dd += [x - med_c[hv] for x in d_]
    sig_c = float(1.4826 * np.median(np.abs(np.asarray(dd) - np.median(dd)))) if len(dd) >= 10 else 0.15
    c_tol = max(HN_C_TOL, 3.0 * sig_c) if HN_FIRST_MODE == "apply" else HN_C_TOL
    used_by: Dict[int, set] = {}
    for b, gb in placed.items():
        used_by.setdefault(gb, set()).add(atoms[b]["res"])
    for a in list(placed):
        at = atoms[a]
        if stage.get(a) == "A" or at["heavy"] not in HBHA_HEAVY:
            continue
        g = placed[a]
        r = at["res"]
        hb_r = np.asarray((hbha or {}).get(r, []), float) if hbha else np.zeros(0)
        strip = np.concatenate([hb_r, np.asarray(Hprev.get(r, []), float), np.asarray(Hown.get(r, []), float)])
        c_bad = at["sC"] <= 0.3 + 1e-9 and abs(G[g, 0] - at["muC"] - med_c.get(at["heavy"], 0.0)) > c_tol
        hb_here = hb_r[np.abs(hb_r - at["muH"]) <= 3 * at["sH"]] if len(hb_r) else hb_r      # HBHA(CO)NH shows a proton where this atom is expected
        h_bad = len(hb_here) > 0 and not _hits(hb_here, G[g, 1], hn_h_tol) and not _hits(strip, G[g, 1], TOL_H)
        if not (c_bad or h_bad):
            continue
        hn_flags[a] = ("carbon %.2f is %+.2f ppm from the backbone value %.2f (systematic %+.2f removed; limit %.2f)" % (G[g, 0], G[g, 0] - at["muC"], at["muC"], med_c.get(at["heavy"], 0.0), c_tol) if c_bad else "") + \
                      ("; " if c_bad and h_bad else "") + ("proton %.3f is not on the HN strips, HBHA(CO)NH shows %s" % (G[g, 1], np.round(hb_here, 3).tolist()) if h_bad else "")
        if HN_FIRST_MODE != "apply":
            continue
        # HN first: a C-H group that agrees with the HN data (carbon within c_tol of the backbone value, proton on the HN strips), not used by another residue
        mates = [b for b in byres[r] if b != a and atoms[b]["heavy"] == at["heavy"]]
        cand = [h for h in range(len(G)) if (at["sC"] > 0.3 + 1e-9 or abs(G[h, 0] - at["muC"] - med_c.get(at["heavy"], 0.0)) <= c_tol) and _hits(hb_here, G[h, 1], hn_h_tol)
                and not (used_by.get(h, set()) - {r}) and not any(placed.get(b) == h for b in byres[r] if b != a and b not in mates)]
        if cand:
            best = min(cand, key=lambda h: _prior_cost(at, h, G)[0])
            used_by.get(g, set()).discard(r)
            placed[a], stage[a] = best, "A"
            used_by.setdefault(best, set()).add(r)
            pa[a] = 1.0 / len(cand)
            hn_flags[a] += " -> moved to %.2f / %.3f (agrees with the HN data)" % (G[best, 0], G[best, 1])
            hn_moved += 1
        else:                                              # (P3): no C-H group agrees -> a conflict, kept and shown (p <= 0.5), never deleted (was "taken back" when the
                                                           # carbon disagreed: ICV68 auto picks lost 10 CA / CB whose 3D peak, 0.3-0.6 ppm per point, was the less precise one)
            hn_conf.add(a)
            hn_flags[a] += " -> doubtful (no C-H group agrees with the HN data)"
    # ---- CH2 on one peak: a second peak on the same carbon confirmed by the TOCSY takes one proton
    nsplit = _split_ch2(atoms, G, P, placed, stage, pa, paired_by, byres)
    # ---- HN support of EVERY placed atom:
    # the residue's C(CO)NH carbons / H(CCO)NH protons inside the atom's expected region are the HN observations of that atom; the placed group agrees (yes), disagrees (no:
    # the HN strip shows a peak there, the group is not on it) or there is no HN observation (-); "alternatives" = the C-H groups that agree with both. Reported, changes nothing
    # (P8: report first). Precision (P4): the C(CO)NH carbon and the strip protons vs the stage-A groups, measured here; after the CH2 split (the final groups)
    ddc = []
    for a, g in placed.items():
        if stage.get(a) == "A" and len(Cm.get(atoms[a]["res"], [])):
            v = np.asarray(Cm[atoms[a]["res"]], float)
            ddc.append(float(v[np.argmin(np.abs(v - G[g, 0]))] - G[g, 0]))
    ddc = np.asarray(ddc)
    sig_cc = float(1.4826 * np.median(np.abs(ddc - np.median(ddc)))) if len(ddc) >= 10 else 0.1
    sc_tol = max(0.2, 3.0 * sig_cc)
    ddh = []                                               # the HN-strip proton (H(CCO)NH / HBHA) vs the stage-A group's proton
    for a, g in placed.items():
        r = atoms[a]["res"]
        v = np.concatenate([np.asarray(Hprev.get(r, []), float), np.asarray((hbha or {}).get(r, []), float) if hbha else np.zeros(0)])
        if stage.get(a) == "A" and len(v):
            ddh.append(float(v[np.argmin(np.abs(v - G[g, 1]))] - G[g, 1]))
    ddh = np.asarray(ddh)
    sig_hh = float(1.4826 * np.median(np.abs(ddh - np.median(ddh)))) if len(ddh) >= 10 else 0.01
    sh_tol = max(0.015, 3.0 * sig_hh)
    hn_support = {}
    for a, g in placed.items():
        at = atoms[a]
        r = at["res"]
        cv = np.asarray(Cm.get(r, []), float)
        hv = np.concatenate([np.asarray(Hprev.get(r, []), float), np.asarray((hbha or {}).get(r, []), float) if hbha else np.zeros(0)])
        cv = cv[np.abs(cv - at["muC"]) <= 3 * at["sC"] + sc_tol] if len(cv) else cv
        hv = hv[np.abs(hv - at["muH"]) <= 3 * at["sH"] + sh_tol] if len(hv) else hv
        c_ok = None if not len(cv) else _hits(cv, G[g, 0], sc_tol)
        h_ok = None if not len(hv) else _hits(hv, G[g, 1], sh_tol)
        alt = [h for h in range(len(G)) if (c_ok is None or _hits(cv, G[h, 0], sc_tol)) and (h_ok is None or _hits(hv, G[h, 1], sh_tol))] if (c_ok is not None or h_ok is not None) else []
        hn_support[a] = dict(C=c_ok, H=h_ok, alternatives=len(alt), C_hn=np.round(cv, 2).tolist(), H_hn=np.round(hv, 3).tolist())
    swap_test = _swap_test(atoms, G, placed, byres)
    # ---- Pf from all channels (hit / miss, rates of the data), status, p
    if noe is not None and noe.available() and getattr(noe, "rates", None) is not None:      # the NOE pattern (measured by the v2 step) with the protons known now
        D.noe_S = noe.scores(noe.known({a: x["g"] for a, x in res2.items() if x["p"] >= 0.8}))
    links = V2.link_counts(D, {a: g for a, g in placed.items()})
    D.set_owners({a: g for a, g in placed.items() if stage[a] in ("A", "B")})
    out_res: Dict[int, dict] = {}
    by_g: Dict[int, list] = {}
    for a, g in placed.items():
        by_g.setdefault(g, []).append(a)
    for a, g in placed.items():
        pf, ev = V2.pf_of(D, a, g, d, pi0, links)
        at = atoms[a]
        others = [b for b in by_g[g] if atoms[b]["res"] != at["res"]]
        x = dict(g=g, dup=bool(others), pf=pf, pa=float(pa[a]), evidence=ev, stage=stage[a], strong=int(stage[a] == "A") * 2)
        if stage[a] == "A":
            x["status"] = "shared" if others and all(stage.get(b) == "A" for b in others) else "hn"
            if x["status"] == "shared":
                x["shared_with"] = [(atoms[b]["res"], atoms[b]["heavy"], atoms[b]["tag"]) for b in others]
        elif stage[a] == "B":
            x["status"] = "tocsy"
        else:
            x["status"] = res2[a].get("status", "prior")
            if res2[a].get("ambiguous_with"):
                x["ambiguous_with"] = res2[a]["ambiguous_with"]
        x["p"] = min(x["pf"], x["pa"])
        if a in hn_flags:
            x["hn_check"] = hn_flags[a]                    # reported (the decision rule is to be agreed first; HN_FIRST_MODE = "report")
        if a in hn_support:
            x["hn_support"] = hn_support[a]
        if a in swap_test:
            x["swap_test"] = swap_test[a]
        if a in hn_conf:
            x["status"] = "hn-conflict"
            x["p"] = min(x["p"], HN_CONFLICT_P)
        if x["status"] == "prior" and x["p"] > V2.PRIOR_CAP:
            x["p_uncapped"], x["p"] = x["p"], V2.PRIOR_CAP
        out_res[a] = x
    mode_used = HN_FIRST_MODE
    HN_FIRST_MODE = mode_saved
    asg = {a: (x["g"], x["dup"]) for a, x in out_res.items()}
    n = len(out_res)
    notes.append("side chains v3 (HN pairs first, then TOCSY, then v2; docs/SIDECHAIN_V3.md): %d atoms placed: %d by HN pairs, %d by TOCSY links, %d by v2; HN check (%s; carbon limit %.2f ppm = 3 x the measured HSQC-vs-backbone spread after the systematic CA %+.2f / CB %+.2f; HBHA proton limit %.3f ppm = 1.5 points of its axis): %d CA / CB disagree with the HN data (field hn_check): %d moved to an HN-consistent group, %d taken back, %d doubtful; %d CH2 split onto a second peak confirmed by the HCCH-TOCSY; confident %d, probable %d" % (
        n, nA, nB, nC, mode_used, c_tol, med_c.get("CA", 0.0), med_c.get("CB", 0.0), hn_h_tol, len(hn_flags), hn_moved, hn_out, len(hn_conf), nsplit, sum(1 for x in out_res.values() if x["p"] >= 0.8), sum(1 for x in out_res.values() if x["p"] >= 0.5)))
    hs_ = [v for v in hn_support.values()]
    notes.append("HN support of every atom (C(CO)NH carbon within %.2f ppm, H(CCO)NH / HBHA proton within %.3f ppm = 3 x their measured spread; report only): carbon yes %d / no %d / no HN data %d; proton yes %d / no %d / no HN data %d; atoms with >1 HN-consistent group %d" % (
        sc_tol, sh_tol, sum(v["C"] is True for v in hs_), sum(v["C"] is False for v in hs_), sum(v["C"] is None for v in hs_), sum(v["H"] is True for v in hs_), sum(v["H"] is False for v in hs_),
        sum(v["H"] is None for v in hs_), sum(v["alternatives"] > 1 for v in hs_)))
    sw_, samec = {}, set()
    for a, v in swap_test.items():
        k_ = (atoms[a]["res"],) + tuple(sorted((atoms[a]["heavy"], v["with"])))
        sw_[k_] = v["p_swap"]
        if v.get("same_carbon"):
            samec.add(k_)
    notes.append("swap test of the names inside a residue (report only; S2CS prior + the backbone CA / CB; stereo pairs left out): %d pairs tested, swap better (p_swap > 0.5) %d%s, undecided (0.2-0.8) %d" % (
        len(sw_), sum(v > 0.5 for v in sw_.values()), (": " + ", ".join("%s%d %s/%s %.2f" % (atoms[next(a for a in byres[k[0]])]["resname"][0] + atoms[next(a for a in byres[k[0]])]["resname"][1:].lower(), k[0], k[1], k[2], v)
                                                                for k, v in sorted(sw_.items()) if v > 0.5)) if any(v > 0.5 for v in sw_.values()) else "", sum(0.2 <= v <= 0.8 for v in sw_.values())) + ("; two carbons of one residue on one 13C line (one is suspect): " + ", ".join("%d %s/%s" % k for k in sorted(samec)) if samec else ""))
    if hn_flags:                                           # every HN-check decision with its data
        notes.append("HN check, every atom: " + "; ".join("%s%d %s%s: %s" % (atoms[a]["resname"][0] + atoms[a]["resname"][1:].lower(), atoms[a]["res"], atoms[a]["heavy"], atoms[a]["tag"], t)
                                                          for a, t in sorted(hn_flags.items(), key=lambda kv: (atoms[kv[0]]["res"], atoms[kv[0]]["heavy"], atoms[kv[0]]["tag"]))))
    notes.extend("v2 step: " + t for t in v2notes)
    return asg, out_res, d
