"""The four RMSDs (numpy only): after superposition on the backbone N, CA, C, O of the secondary-structure residues (loops and tails are dynamic: not aligned),
  all_atoms_ssr  every atom (backbone, side chains and ALL protons) of the secondary-structure residues     heavy_ssr   heavy atoms of the secondary-structure residues
  bb_core        backbone N, CA, C, O of the well-defined residues                                         bb_ssr      backbone N, CA, C, O of the secondary-structure residues
Atoms are given as dicts {(residue, atom name): xyz}; equivalent atoms (methylene protons, methyl rotation, Leu / Val methyls, Phe / Tyr ring flips, Asp / Glu oxygens) are swapped where that lowers the
distance to the reference."""
from __future__ import annotations

import itertools
from typing import Dict, Iterable

import numpy as np

BB = ("N", "CA", "C", "O")
KINDS = ("all_atoms_ssr", "heavy_ssr", "bb_core", "bb_ssr")


def _blocks(names):
    B = []
    has = lambda *n: all(x in names for x in n)
    if has("CD1", "CD2", "HD11", "HD21") and "CE1" not in names:
        B.append([("CD1", "CD2"), ("HD11", "HD21"), ("HD12", "HD22"), ("HD13", "HD23")])
    if has("CG1", "CG2", "HG11", "HG21") and "CD1" not in names:
        B.append([("CG1", "CG2"), ("HG11", "HG21"), ("HG12", "HG22"), ("HG13", "HG23")])
    if has("CD1", "CD2", "CE1", "CE2", "CZ"):
        B.append([("CD1", "CD2"), ("CE1", "CE2"), ("HD1", "HD2"), ("HE1", "HE2")])
    if has("OD1", "OD2"):
        B.append([("OD1", "OD2")])
    if has("OE1", "OE2"):
        B.append([("OE1", "OE2")])
    for n in sorted(names):
        if n.startswith("H") and n.endswith("2") and n[:-1] + "3" in names and n[:-1] + "1" not in names:
            B.append([(n, n[:-1] + "3")])
    return B


def resolve(X: dict, Y: dict) -> dict:
    out = dict(X)
    res: Dict[int, set] = {}
    for (r, a) in X.keys() & Y.keys():
        res.setdefault(r, set()).add(a)
    for r, names in res.items():
        for blk in _blocks(names):
            pairs = [(a, b) for a, b in blk if (r, a) in X and (r, b) in X and (r, a) in Y and (r, b) in Y]
            if not pairs:
                continue
            d0 = sum(np.sum((X[(r, a)] - Y[(r, a)]) ** 2) + np.sum((X[(r, b)] - Y[(r, b)]) ** 2) for a, b in pairs)
            d1 = sum(np.sum((X[(r, b)] - Y[(r, a)]) ** 2) + np.sum((X[(r, a)] - Y[(r, b)]) ** 2) for a, b in pairs)
            if d1 < d0:
                for a, b in pairs:
                    out[(r, a)], out[(r, b)] = X[(r, b)], X[(r, a)]
        for n in names:
            if n.startswith("H") and n.endswith("1") and all((r, n[:-1] + d) in out and (r, n[:-1] + d) in Y for d in "123"):
                ks = [(r, n[:-1] + d) for d in "123"]
                P = [out[k] for k in ks]
                best = min(itertools.permutations(range(3)), key=lambda p: sum(np.sum((P[p[i]] - Y[ks[i]]) ** 2) for i in range(3)))
                for i in range(3):
                    out[ks[i]] = P[best[i]]
    return out


def _fit(P, Q):
    pc, qc = P.mean(0), Q.mean(0)
    u, s, vt = np.linalg.svd((P - pc).T @ (Q - qc))
    return u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt, pc, qc


def suite(X: dict, Y: dict, ssr: Iterable[int], core: Iterable[int]) -> dict:
    """``X`` superposed on ``Y``; the four RMSDs and the atom counts used."""
    com = X.keys() & Y.keys()
    ssr, core = sorted(ssr), sorted(core)
    al = [(r, a) for r in ssr for a in BB if (r, a) in com]
    R, pc, qc = _fit(np.array([X[k] for k in al]), np.array([Y[k] for k in al]))
    Xt = resolve({k: (v - pc) @ R + qc for k, v in X.items()}, Y)
    S = set(ssr)
    sel = {"all_atoms_ssr": [k for k in com if k[0] in S], "heavy_ssr": [k for k in com if k[0] in S and not k[1].startswith("H")],
           "bb_core": [(r, a) for r in core for a in BB if (r, a) in com], "bb_ssr": al}
    out = {}
    for name, ks in sel.items():
        d = np.array([Xt[k] - Y[k] for k in ks])
        out[name] = float(np.sqrt((d ** 2).sum(1).mean())) if len(ks) else float("nan")
        out["n_" + name] = len(ks)
    return out


def summarize(rows):
    return {**{k: [float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))] for k in KINDS}, "n_atoms": {k: rows[0]["n_" + k] for k in KINDS}, "n_structures": len(rows)}
