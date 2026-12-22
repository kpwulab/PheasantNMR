"""Return the SpinWeave assignment to the peak tables of the experiments (the 2D and 3D peaks of ``<job>/PheasantNMR/peaks.json``).

Every peak of a table that sits on an assigned atom gets an assignment: the residue and atom of each of its dimensions, as the Poky label (``V5N-V5H``, ``V4CA-V5N-V5H`` for the HNCA: the CA of the
residue before; w1 first, the dimensions the other way round to the order of the table, which has the direct dimension first). The assignment of such a peak says ``source = "spinweave"`` and keeps the
probability (the lowest of the atoms it uses) and the assignment of every dimension (``dims``: residue, residue name, atom or None).

Existing assignments (typed in Poky, imported, made by hand) are a choice: **preserve** leaves every peak that already has an assignment of another source as it is, **ignore** replaces it. A
peak that an earlier SpinWeave run labelled and that no longer sits on an assigned atom loses that label (its own output is never kept).

The peaks are compared with the assigned shifts after the offsets that the run found for each spectrum have been added (``result.spectra``): the same frame the assignment was made in.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from .. import peaktable as pt

SOURCE = "spinweave"
OWN = ("spinweave", "autonoe")                    # the sources of labels that a run of ours made: they are replaced by the next run, never kept as "your" assignments
AA1 = pt.AA1

# kind -> what each dimension of the experiment can be: frame -> list of (residue offset from the strip residue, class of atoms)
#   class: "N", "H" (the amide), "CA" "CB" "CO" (backbone carbons), "C*" (every aliphatic carbon), "H*" (every aliphatic proton), "HAB" (HA and HB)
EXPECT = {
    "HSQC":     dict(N=[(0, "N")], H=[(0, "H")]),
    "HNCA":     dict(CALI=[(0, "CA"), (-1, "CA")], N=[(0, "N")], H=[(0, "H")]),
    "HNcoCA":   dict(CALI=[(-1, "CA")], N=[(0, "N")], H=[(0, "H")]),
    "CBCANH":   dict(CALI=[(0, "CA"), (0, "CB"), (-1, "CA"), (-1, "CB")], N=[(0, "N")], H=[(0, "H")]),
    "CBCAcoNH": dict(CALI=[(-1, "CA"), (-1, "CB")], N=[(0, "N")], H=[(0, "H")]),
    "HNCO":     dict(CO=[(-1, "CO")], N=[(0, "N")], H=[(0, "H")]),
    "HNcaCO":   dict(CO=[(0, "CO"), (-1, "CO")], N=[(0, "N")], H=[(0, "H")]),
    "CcoNH":    dict(CALI=[(-1, "C*")], N=[(0, "N")], H=[(0, "H")]),
    "HcoNH":    dict(HALI=[(-1, "H*")], N=[(0, "N")], H=[(0, "H")]),
    "HBHAcoNH": dict(HALI=[(-1, "HAB")], N=[(0, "N")], H=[(0, "H")]),
    "HBHANH":   dict(HALI=[(0, "HAB"), (-1, "HAB")], N=[(0, "N")], H=[(0, "H")]),
    "TOCSY":    dict(HALI=[(0, "H*")], N=[(0, "N")], H=[(0, "H")]),
    "HNCANNH":  dict(N1=[(-1, "N"), (0, "N"), (1, "N")], N=[(0, "N")], H=[(0, "H")]),
}
HCCH_ON = "F1"                       # the proton of an HCCH-TOCSY the carbon is attached to: F1 (indirect) in the standard experiment (tocsy_pick.hcch_geometry checks a cube)

TOL = dict(root_N=0.3, root_H=0.03, C=0.4, CO=0.3, H=0.04, N1=0.3, group_C=0.4, group_H=0.04)


def h_name(carbon: str, tag: str) -> str:
    """The name of the proton of a CH group: ``HB2`` / ``HB3`` for the two protons of a CH2 (x / y: not told apart), ``HB`` for a CH and a methyl, ``HA2`` / ``HA3`` for a Gly."""
    return "H" + carbon[1:] + {"x": "2", "y": "3"}.get(tag, "")


class Assigned:
    """The assigned atoms of a result, with the probability of each, for the matching of the peaks."""

    def __init__(self, result: dict, seq: str, first: int, min_p: float):
        self.seq, self.first, self.min_p = seq, first, min_p
        self.roots: List[Tuple[int, float, float, float]] = []                  # (residue, N, H, p)
        self.N: Dict[int, Tuple[float, float]] = {}
        self.bb: Dict[Tuple[int, str], Tuple[float, float]] = {}               # (residue, CA / CB / CO) -> (shift, p)
        self.carbon: Dict[Tuple[int, str], Tuple[float, float]] = {}           # (residue, carbon) -> (C shift, p)
        self.protons: Dict[int, List[Tuple[str, str, str, float, float]]] = {}  # residue -> [(proton name, carbon, tag, H shift, p)]
        self.groups: List[Tuple[float, float, int, str, str, float]] = []      # (C, H, residue, carbon, tag, p) of every assigned CH atom
        for r in result["rows"]:
            res = r["residue"]
            if r["p"] is not None and r["p"] >= min_p and r["N"] is not None and r["aa"] != "P":
                self.roots.append((res, r["N"], r["H"], r["p"]))
                self.N[res] = (r["N"], r["p"])
            for k in ("CA", "CB", "CO"):
                pa = (r.get("pa") or {}).get(k)
                if r.get(k) is not None and pa is not None and pa >= min_p:
                    self.bb[(res, k)] = (r[k], pa)
                    self.carbon[(res, "C" + k[1] if k != "CO" else "CO")] = (r[k], pa)
        for x in (result.get("sidechain") or {}).get("rows", []):
            if x["C"] is None or x["p"] is None or x["p"] < min_p:
                continue
            res, c, tag = x["residue"], x["carbon"], x["tag"]
            self.groups.append((x["C"], x["H"], res, c, tag, x["p"]))
            self.carbon.setdefault((res, c), (x["C"], x["p"]))
            self.protons.setdefault(res, []).append((h_name(c, tag), c, tag, x["H"], x["p"]))

    def aa(self, res: int) -> str:
        j = res - self.first
        return self.seq[j] if 0 <= j < len(self.seq) else "?"

    def token(self, res: int, atom: str) -> str:
        return "%s%d%s" % (self.aa(res), res, atom)

    def root_near(self, n: float, h: float) -> Optional[Tuple[int, float]]:
        best = None
        for res, rn, rh, p in self.roots:
            d = ((n - rn) / TOL["root_N"]) ** 2 + ((h - rh) / TOL["root_H"]) ** 2
            if d <= 1.5 and (best is None or d < best[0]):
                best = (d, res, p)
        return (best[1], best[2]) if best else None

    def roots_within(self, n: float, h: float) -> List[int]:
        """every assigned root within the acceptance radius of ``root_near`` (more than one: the amides overlap at this position)"""
        return [res for res, rn, rh, p in self.roots if ((n - rn) / TOL["root_N"]) ** 2 + ((h - rh) / TOL["root_H"]) ** 2 <= 1.5]

    def groups_within(self, c: float, h: float) -> List[tuple]:
        """every assigned CH group within the acceptance radius of ``group_near``: [(residue, carbon, tag)]"""
        return [(res, car, tag) for gc, gh, res, car, tag, p in self.groups if ((c - gc) / TOL["group_C"]) ** 2 + ((h - gh) / TOL["group_H"]) ** 2 <= 2.0]

    def group_near(self, c: float, h: float):
        best = None
        for gc, gh, res, car, tag, p in self.groups:
            d = ((c - gc) / TOL["group_C"]) ** 2 + ((h - gh) / TOL["group_H"]) ** 2
            if d <= 2.0 and (best is None or d < best[0]):
                best = (d, res, car, tag, p, gc, gh)
        return best


def frame_columns(axes: List[str], kind: str, frames: Tuple[str, ...], axis_of: Dict[str, str]) -> Dict[str, int]:
    """Which dimension of a table is which frame of ``kind`` (the same rule as ``service.table_to_peaklist``): the amide H first, the detected N next, then the others in the order of the frames."""
    used: Dict[int, bool] = {}
    col: Dict[str, int] = {}
    for fr in sorted(frames, key=lambda f: {"H": 0, "N": 1}.get(f, 2)):
        k = next((i for i, a in enumerate(axes) if a == axis_of[fr] and i not in used), None)
        if k is None:
            raise ValueError("%s needs a %s dimension" % (kind, axis_of[fr]))
        used[k] = True
        col[fr] = k
    return col


def _off(off: dict, frame: str) -> float:
    if frame in off:
        return float(off[frame] or 0.0)
    if frame in ("HALI", "HNOE"):
        return float(off.get("H", 0.0) or 0.0)
    if frame == "C2":
        return float(off.get("CALI", 0.0) or 0.0)
    return 0.0


def _candidates(A: Assigned, res: int, cls: str):
    """[(atom name, shift, p)] of the class of atoms of a residue."""
    out = []
    if cls == "N":
        if res in A.N:
            out.append(("N", A.N[res][0], A.N[res][1]))
    elif cls in ("CA", "CB", "CO"):
        if (res, cls) in A.bb:
            out.append((cls, *A.bb[(res, cls)]))
    elif cls == "C*":
        out += [(c, v, p) for (r, c), (v, p) in A.carbon.items() if r == res and c != "CO"]
    elif cls in ("H*", "HAB"):
        for name, car, tag, h, p in A.protons.get(res, []):
            if cls == "H*" or car in ("CA", "CB"):
                out.append((name, h, p))
    return out


def _match(vals: List[Tuple[int, str, float, float]], x: float, tol: float):
    """The candidate (residue, atom, p) closest to ``x`` within ``tol``."""
    best = None
    for res, atom, v, p in vals:
        d = abs(x - v)
        if d <= tol and (best is None or d < best[0]):
            best = (d, res, atom, p)
    return best[1:] if best else None


def _assignment(A: Assigned, tokens: List[Optional[Tuple[int, str]]], axes: List[str], p: float, strip: Optional[int]) -> dict:
    """The assignment record of a peak: ``tokens`` = (residue, atom) or None for every dimension of the table (direct first)."""
    parts = ["%s" % (A.token(*t) if t else "?") for t in tokens]
    a = pt.empty_assignment()
    first = next((t for t in tokens if t), None)
    res = strip if strip is not None else (first[0] if first else None)
    a.update(resn=res, resname=pt.AA3.get(A.aa(res)) if res is not None else None, label="-".join(parts[::-1]), tentative=False, source=SOURCE, p=round(float(p), 3),
             dims=[dict(resn=t[0], resname=pt.AA3.get(A.aa(t[0])), atom=t[1]) if t else None for t in tokens])
    for t, ax in zip(tokens, axes):
        if t and t[0] == res and ax not in a["atoms"]:
            a["atoms"][ax] = t[1]
    return a


def label_peak(A: Assigned, kind: str, vals: Dict[str, float], axes: List[str], col: Dict[str, int]) -> Optional[dict]:
    """The assignment of one peak, or None when it sits on no assigned atom. ``vals``: the position of the peak by frame, the offsets of its spectrum already added."""
    nd = len(axes)
    if kind in EXPECT:
        e = EXPECT[kind]
        root = A.root_near(vals["N"], vals["H"])
        if root is None:
            return None
        pr = {res: pp for res, rn, rh, pp in A.roots}
        near = [root[0]] + [x for x in A.roots_within(vals["N"], vals["H"]) if x != root[0]]      # the nearest first; more than one: amides that overlap here

        def one(j, p):
            tokens: List[Optional[Tuple[int, str]]] = [None] * nd
            tokens[col["N"]], tokens[col["H"]] = (j, "N"), (j, "H")
            hit = 0
            for fr, spec in e.items():
                if fr in ("N", "H"):
                    continue
                cand = []
                for dres, cls in spec:
                    cand += [(j + dres, a, v, pp) for a, v, pp in _candidates(A, j + dres, cls)]
                tol = TOL["N1"] if fr == "N1" else TOL["CO"] if fr == "CO" else TOL["H"] if fr in ("HALI", "HNOE") else TOL["C"]
                m = _match(cand, vals[fr], tol)
                if m:
                    tokens[col[fr]] = (m[0], m[1])
                    p = min(p, m[2])
                    hit += 1
            return hit, tokens, p
        tried = [(one(j, pr.get(j, root[1])), j) for j in near]
        best = max(range(len(tried)), key=lambda k: (tried[k][0][0], -k))          # the residue whose other shifts the peak matches; a tie: the nearest root
        (hit, tokens, p), j = tried[best]
        a = _assignment(A, tokens, axes, p, j)
        others = [tried[k][1] for k in range(len(tried)) if k != best and tried[k][0][0] == hit]
        if others:                                                            # the peak does not tell the residues apart (the HSQC, or no other shift matches): it holds them all
            a["also"] = [dict(resn=x, resname=pt.AA3.get(A.aa(x))) for x in others]
        return a
    # the 13C-edited experiments: the attached CH group first
    if kind == "HSQC13C":
        g = A.group_near(vals["CALI"], vals["H"])
        if not g:
            return None
        _, res, car, tag, p, _, _ = g
        tokens = [None] * nd
        tokens[col["CALI"]], tokens[col["H"]] = (res, car), (res, h_name(car, tag))
        return _assignment(A, tokens, axes, p, res)
    if kind in ("HCCHTOCSY", "NOESY13C"):
        on, oth = ("HALI", "H") if (kind == "HCCHTOCSY" and HCCH_ON == "F1") else ("H", "HALI")   # HCCH-TOCSY: the carbon is on the indirect proton
        g = A.group_near(vals["CALI"], vals[on])
        if not g:
            return None
        _, res, car, tag, p, gc, gh = g
        tokens = [None] * nd
        tokens[col["CALI"]], tokens[col[on]] = (res, car), (res, h_name(car, tag))
        if kind == "HCCHTOCSY":
            other = [(res, n, h, pp) for n, c_, t_, h, pp in A.protons.get(res, [])]
            m = _match(other, vals[oth], TOL["H"])
            if m:
                tokens[col[oth]] = (m[0], m[1])
                p = min(p, m[2])
        return _assignment(A, tokens, axes, p, res)
    if kind == "CCHTOCSY":
        g = A.group_near(vals["CALI"], vals["H"])
        if not g:
            return None
        _, res, car, tag, p, gc, gh = g
        tokens = [None] * nd
        tokens[col["CALI"]], tokens[col["H"]] = (res, car), (res, h_name(car, tag))
        other = [(res, c, v, pp) for (r, c), (v, pp) in A.carbon.items() if r == res]
        m = _match(other, vals["C2"], TOL["C"])
        if m:
            tokens[col["C2"]] = (m[0], m[1])
            p = min(p, m[2])
        return _assignment(A, tokens, axes, p, res)
    return None


def label_table(table: dict, kind: str, A: Assigned, offsets: dict, mode: str, frames: Tuple[str, ...], axis_of: Dict[str, str]) -> dict:
    """Give the peaks of ``table`` their assignment (see the module text); ``mode`` = ``preserve`` or ``ignore``. Returns the counts."""
    axes = [d.get("axis") for d in table.get("dims", [])]
    col = frame_columns(axes, kind, frames, axis_of)
    n = dict(peaks=len(table["peaks"]), labelled=0, preserved=0, replaced=0, cleared=0)
    for q in table["peaks"]:
        old = q.get("assignment") or {}
        foreign = pt.is_assigned(old) and old.get("source") not in OWN
        if foreign and mode == "preserve":
            n["preserved"] += 1
            continue
        pos = q.get("pos") or []
        if len(pos) != len(axes) or any(x.get("ppm") is None for x in pos):
            continue
        vals = {fr: float(pos[col[fr]]["ppm"]) + _off(offsets, fr) for fr in frames}
        a = label_peak(A, kind, vals, axes, col)
        if a is None:
            if old.get("source") == SOURCE:                    # its own earlier label: gone
                q["assignment"] = pt.parse_assignment("?")
                n["cleared"] += 1
            continue
        if foreign:
            n["replaced"] += 1
        q["assignment"] = a
        n["labelled"] += 1
    return n


def label_noe_table(table: dict, kind: str, A: Assigned, offsets: dict, mode: str, frames, axis_of: dict, noe: dict, min_p: float = 0.5) -> dict:
    """Label the peaks of a NOESY table with the result of autoNOE: the atoms of the strip (the amide N, H or the CH group) and the **partner proton** of the best candidate (the label of the
    atom: ``H``, ``HA``, ``HB*`` for a group of protons), ``source = "autonoe"``, the probability, the distance in the template and the next candidates (``alternatives``). ``noe``: peak id -> the
    record of the peak in the result of the assignment. ``mode`` as in ``label_table``."""
    axes = [d.get("axis") for d in table.get("dims", [])]
    col = frame_columns(axes, kind, frames, axis_of)
    n = dict(peaks=len(table["peaks"]), labelled=0, preserved=0, replaced=0, cleared=0)
    for q in table["peaks"]:
        old = q.get("assignment") or {}
        foreign = pt.is_assigned(old) and old.get("source") not in OWN
        if foreign and mode == "preserve":
            n["preserved"] += 1
            continue
        rec = noe.get(q.get("id"))
        pos = q.get("pos") or []
        a = None
        if rec and rec.get("state") == "assigned" and rec.get("p", 0) >= min_p and len(pos) == len(axes) and all(x.get("ppm") is not None for x in pos):
            vals = {fr: float(pos[col[fr]]["ppm"]) + _off(offsets, fr) for fr in frames}
            vals["HALI"] = vals["HNOE"]
            base = label_peak(A, kind if kind == "NOESY13C" else "HSQC", dict(vals, **({"CALI": vals["CALI"]} if "CALI" in vals else {})), axes, col) if kind == "NOESY13C" else None
            tokens: List[Optional[Tuple[int, str]]] = [None] * len(axes)
            if kind == "NOESY":
                r_ = rec["strip"][0]
                tokens[col["N"]], tokens[col["H"]] = (r_, "N"), (r_, "H")
            elif base and base.get("dims"):
                for i, t_ in enumerate(base["dims"]):
                    if t_:
                        tokens[i] = (t_["resn"], t_["atom"])
            c0 = rec["candidates"][0]
            tokens[col["HNOE"]] = (c0["res"], c0["label"])
            if any(t is None for i, t in enumerate(tokens) if i != col["HNOE"]):
                a = None
            else:
                a = _assignment(A, tokens, axes, rec["p"], rec["strip"][0])
                a["source"] = "autonoe"
                a["alternatives"] = rec["candidates"][1:]
                a["distance"] = c0["r"]
                if rec.get("strip_p") is not None:                              # a peak on overlapping strips: the share of the strip it was given to, and the other choice when undecided
                    a["strip_p"] = rec["strip_p"]
                if rec.get("alt"):
                    a["alt_strip"] = rec["alt"]
        if a is None:
            if old.get("source") == "autonoe":
                q["assignment"] = pt.parse_assignment("?")
                n["cleared"] += 1
            continue
        if foreign:
            n["replaced"] += 1
        q["assignment"] = a
        n["labelled"] += 1
    return n


def label_nh2(table: dict, nh2_rows: List[dict], A: Assigned, offsets: dict, mode: str, frames: Tuple[str, ...], axis_of: Dict[str, str], min_p: float = 0.5) -> dict:
    """The side-chain NH2 of Asn / Gln (``nh2.py``) on the peaks of the 15N-HSQC: each proton of a pair labels the peak nearest to its position (0.3 ppm 15N, 0.02 ppm 1H) as ``N25ND2-HD21``;
    a peak that holds the protons of two NH2 groups gets the first and ``also`` = the other. Peaks of another source are left in ``preserve``. Returns the counts."""
    axes = [d.get("axis") for d in table.get("dims", [])]
    col = frame_columns(axes, "HSQC", frames, axis_of)
    P = []
    for k, q in enumerate(table.get("peaks", [])):
        pos = q.get("pos") or []
        if len(pos) == len(axes) and all(x.get("ppm") is not None for x in pos):
            P.append((k, float(pos[col["N"]]["ppm"]) + _off(offsets, "N"), float(pos[col["H"]]["ppm"]) + _off(offsets, "H")))
    n = dict(labelled=0, preserved=0, shared=0)
    done: Dict[int, dict] = {}
    for r in nh2_rows:
        if r.get("residue") is None or (r.get("p") or 0) < min_p or not P:
            continue
        nat, h1, h2 = r["atoms"]
        for h, hname in ((r["H1"], h1), (r["H2"], h2)):
            d = [((pn - r["N"]) / 0.3) ** 2 + ((ph - h) / 0.02) ** 2 for _, pn, ph in P]
            i = int(np.argmin(d))
            if d[i] > 1.0:
                continue
            k = P[i][0]
            q = table["peaks"][k]
            if k in done:                                                    # the second NH2 group on this peak
                done[k].setdefault("also", []).append(dict(resn=r["residue"], resname=pt.AA3.get(r["aa"]), atom=hname))
                n["shared"] += 1
                continue
            old = q.get("assignment") or {}
            if pt.is_assigned(old) and old.get("source") not in OWN and mode == "preserve":
                n["preserved"] += 1
                continue
            tokens: List[Optional[Tuple[int, str]]] = [None] * len(axes)
            tokens[col["N"]], tokens[col["H"]] = (r["residue"], nat), (r["residue"], hname)
            a = _assignment(A, tokens, axes, r["p"], r["residue"])
            q["assignment"] = a
            done[k] = a
            n["labelled"] += 1
    return n
