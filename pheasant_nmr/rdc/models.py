"""Structures for the RDC code: the atoms of every model of a PDB text and the vectors of the bonds of an RDC table (numpy only)."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from . import tensor as T

ALIAS = {"HN": "H", "H1": "H", "OO": "O"}
RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "H": 1.10, "P": 1.80}


class Models:
    """``X`` [models, atoms, 3], ``names``, ``resnum``, ``resname``, ``elem`` of the first chain of a PDB text (all MODELs with the same atoms)."""

    def __init__(self, text: str, chain: Optional[str] = None):
        models, cur = [], []
        for ln in text.splitlines():
            if ln.startswith("ENDMDL"):
                if cur:
                    models.append(cur)
                cur = []
            elif ln.startswith(("ATOM", "HETATM")):
                if chain and ln[21] != chain:
                    continue
                if ln[17:20].strip() in ("HOH", "WAT", "NA", "CL"):
                    continue
                cur.append(ln)
        if cur:
            models.append(cur)
        if not models:
            raise ValueError("no atoms")
        n = len(models[0])
        models = [m for m in models if len(m) == n]
        f = models[0]
        self.names = [l[12:16].strip() for l in f]
        self.resnum = np.array([int(l[22:26]) for l in f])
        self.resname = [l[17:20].strip() for l in f]
        self.elem = [(l[76:78].strip() or l[12:16].strip().lstrip("0123456789")[:1]).upper() for l in f]
        self.X = np.array([[[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in m] for m in models])
        self.index: Dict[Tuple[int, str], int] = {}
        for i, (r, a) in enumerate(zip(self.resnum, self.names)):
            self.index.setdefault((int(r), a), i)

    def find(self, res: int, name: str) -> Optional[int]:
        return self.index.get((res, name)) if (res, name) in self.index else self.index.get((res, ALIAS.get(name, name)))

    def heavy(self) -> np.ndarray:
        return np.array([e != "H" for e in self.elem])

    def radii(self) -> np.ndarray:
        return np.array([RADII.get(e, 1.7) for e in self.elem])


def vectors(M: Models, rows: List[dict]):
    """For the RDCs ``rows`` (r1, a1, r2, a2, D, err): the design rows averaged over the models [n, 5] (the models are taken as an ensemble with one tensor), the Dmax [n], D [n], err [n] and the rows that were used.
    An atom that the structure lacks (no hydrogens, a residue that is not there) drops the RDC."""
    A, dm, D, E, used = [], [], [], [], []
    for r in rows:
        i, j = M.find(r["r1"], r["a1"]), M.find(r["r2"], r["a2"])
        if i is None or j is None or r["D"] is None:
            continue
        v = M.X[:, j] - M.X[:, i]
        n = np.linalg.norm(v, axis=1)
        if np.any(n < 0.5):
            continue
        v = v / n[:, None]
        A.append(np.mean([T.design_row(x) for x in v], axis=0))
        dm.append(T.pair_dmax(r["a1"], r["a2"], r.get("length")))
        D.append(r["D"])
        E.append(r["err"] if r.get("err") else np.nan)
        used.append(r)
    return np.array(A), np.array(dm), np.array(D, float), np.array(E, float), used


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def add_hydrogens(M: "Models") -> Tuple["Models", dict]:
    """The amide hydrogen (H) and the alpha hydrogens (HA, or HA2 and HA3 of glycine) that the structure lacks, from the heavy atoms (numpy, per model): N-H along the bisector of the two bonds at the nitrogen (C(i-1)-N and CA-N)
    pointing away from them, 1.02 A; HA opposite to the sum of the three bond directions at CA (N, C, CB), 1.09 A; the two HA of glycine at the tetrahedral angle about the bisector of N and C. Proline has no amide hydrogen, the first
    residue is left alone (its NH3 group). The directions of N-H and CA-HA built this way agree with those of the structures that have hydrogens to a few degrees (docs/RDC.md); other hydrogens are not built (the RDCs of methyl and
    methylene groups need the heavy atoms only, or a structure that has them). Returns (a new Models, ``{'H': n, 'HA': n}`` the numbers of the hydrogens that were added)."""
    new_names, new_res, new_resname, new_elem, new_xyz = [], [], [], [], []
    added = dict(H=0, HA=0)
    res = sorted({int(r) for r in M.resnum})
    name_of = {int(r): n for r, n in zip(M.resnum, M.resname)}
    for r in res:
        rn = name_of[r]
        n, ca, c, cb, cp = M.find(r, "N"), M.find(r, "CA"), M.find(r, "C"), M.find(r, "CB"), M.find(r - 1, "C")
        if n is not None and rn != "PRO" and M.find(r, "H") is None and cp is not None and ca is not None:
            b = _unit(_unit(M.X[:, n] - M.X[:, cp]) + _unit(M.X[:, n] - M.X[:, ca]))
            new_names.append("H"); new_res.append(r); new_resname.append(rn); new_elem.append("H"); new_xyz.append(M.X[:, n] + 1.02 * b); added["H"] += 1
        if ca is not None and n is not None and c is not None:
            uN, uC = _unit(M.X[:, n] - M.X[:, ca]), _unit(M.X[:, c] - M.X[:, ca])
            if rn == "GLY":
                if M.find(r, "HA2") is None and M.find(r, "HA3") is None and M.find(r, "HA1") is None:
                    b = -_unit(uN + uC)
                    pn = _unit(np.cross(uN, uC))
                    a = np.radians(54.75)
                    for nm, sg in (("HA2", 1.0), ("HA3", -1.0)):
                        new_names.append(nm); new_res.append(r); new_resname.append(rn); new_elem.append("H"); new_xyz.append(M.X[:, ca] + 1.09 * (np.cos(a) * b + sg * np.sin(a) * pn)); added["HA"] += 1
            elif cb is not None and M.find(r, "HA") is None:
                uB = _unit(M.X[:, cb] - M.X[:, ca])
                new_names.append("HA"); new_res.append(r); new_resname.append(rn); new_elem.append("H"); new_xyz.append(M.X[:, ca] - 1.09 * _unit(uN + uC + uB)); added["HA"] += 1
    if not new_names:
        return M, added
    N2 = Models.__new__(Models)
    N2.names = list(M.names) + new_names
    N2.resnum = np.concatenate([M.resnum, np.array(new_res)])
    N2.resname = list(M.resname) + new_resname
    N2.elem = list(M.elem) + new_elem
    N2.X = np.concatenate([M.X, np.stack(new_xyz, axis=1)], axis=1)
    N2.index = dict(M.index)
    for i in range(len(M.names), len(N2.names)):
        N2.index.setdefault((int(N2.resnum[i]), N2.names[i]), i)
    return N2, added


def hydrogen_state(M: "Models") -> dict:
    """how many of the residues have an amide hydrogen (proline excepted) and an alpha hydrogen."""
    res = sorted({int(r) for r in M.resnum})
    nm = {int(r): n for r, n in zip(M.resnum, M.resname)}
    nh = [r for r in res if nm[r] != "PRO" and M.find(r, "N") is not None]
    ha = [r for r in res if M.find(r, "CA") is not None]
    return dict(residues=len(res), amide_with_H=sum(M.find(r, "H") is not None for r in nh), amide_total=len(nh), alpha_with_H=sum(any(M.find(r, a) is not None for a in ("HA", "HA2", "HA3", "HA1")) for r in ha), alpha_total=len(ha))
