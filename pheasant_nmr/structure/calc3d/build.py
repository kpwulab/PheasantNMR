"""A chain without the structure of a template (numpy only): the backbone phi / psi are set to the extended region and the side chains get generic staggered rotamers.

Used by the option ``start = extended`` of the structure calculation: the template then only proposes the NOE assignments (candidates within a distance), and every conformer starts from
a stretched chain. What is taken from the template file is the list of atoms with the ideal bond lengths and angles of the force field's residues (the minimisation sets them) and the trans peptide
bonds; no phi / psi, no side-chain chi, no contact. The rotamers are NOT from a library (three staggered positions with fixed weights, ring planes and terminal groups at random); the molecular dynamics
at high temperature moves them anyway."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

# the 4th atom of chi1 ... chi4 (chi1 = N CA CB X1, chi2 = CA CB X1 X2, chi3 = CB X1 X2 X3, chi4 = X1 X2 X3 X4); proline has a ring and is left alone
CHI: Dict[str, List[str]] = {
    "ARG": ["CG", "CD", "NE", "CZ"], "ASN": ["CG", "OD1"], "ASP": ["CG", "OD1"], "CYS": ["SG"], "CYX": ["SG"], "GLN": ["CG", "CD", "OE1"], "GLU": ["CG", "CD", "OE1"],
    "HIS": ["CG", "ND1"], "HID": ["CG", "ND1"], "HIE": ["CG", "ND1"], "HIP": ["CG", "ND1"], "ILE": ["CG1", "CD1"], "LEU": ["CG", "CD1"], "LYS": ["CG", "CD", "CE", "NZ"],
    "MET": ["CG", "SD", "CE"], "PHE": ["CG", "CD1"], "SER": ["OG"], "THR": ["OG1"], "TRP": ["CG", "CD1"], "TYR": ["CG", "CD1"], "VAL": ["CG1"], "ASH": ["CG", "OD1"], "GLH": ["CG", "CD", "OE1"], "LYN": ["CG", "CD", "CE", "NZ"]}
STAGGERED = ((-65.0, 0.55), (180.0, 0.35), (65.0, 0.10))                  # generic: gauche-minus, trans, gauche-plus
RING2 = {"PHE", "TYR", "TRP", "HIS", "HID", "HIE", "HIP"}                  # chi2 of an aromatic ring: about +-90
FREE = {("ASN", 2), ("ASP", 2), ("ASH", 2), ("GLN", 3), ("GLU", 3), ("GLH", 3)}   # a planar terminal group: any angle


def dihedral(p) -> float:
    b0, b1, b2 = p[0] - p[1], p[2] - p[1], p[3] - p[2]
    b1 = b1 / np.linalg.norm(b1)
    v, w = b0 - (b0 @ b1) * b1, b2 - (b2 @ b1) * b1
    return float(np.degrees(np.arctan2(np.cross(b1, v) @ w, v @ w)))


def _moving(adj: dict, start: int, block: int) -> np.ndarray:
    """the atoms on the ``start`` side of the bond (block, start)."""
    seen, st = {start, block}, [start]
    while st:
        for j in adj.get(st.pop(), []):
            if j not in seen:
                seen.add(j)
                st.append(j)
    seen.discard(block)
    return np.array(sorted(seen))


def _set_dihedral(x: np.ndarray, adj: dict, ix: List[int], target: float) -> bool:
    """rotate everything beyond the bond ix[1]-ix[2] so that the torsion of ix is ``target`` (degrees); False when the bond is in a ring."""
    mv = _moving(adj, ix[2], ix[1])
    if ix[1] in mv:
        return False
    if ix[0] in mv:                                                         # a ring: the first atom would move as well
        return False
    cur = dihedral(x[ix])
    axis = x[ix[2]] - x[ix[1]]
    axis = axis / np.linalg.norm(axis)
    for sign in (1, -1):
        a = math.radians(sign * (target - cur))
        c, s = math.cos(a), math.sin(a)
        p = x[mv] - x[ix[2]]
        y = x.copy()
        y[mv] = x[ix[2]] + p * c + np.cross(axis, p) * s + axis * (p @ axis)[:, None] * (1 - c)
        if abs((dihedral(y[ix]) - target + 180.0) % 360.0 - 180.0) < 1.0:
            x[:] = y
            return True
    return False


def _pick(rng, table) -> float:
    w = np.array([t[1] for t in table])
    return float(table[int(rng.choice(len(table), p=w / w.sum()))][0])


def extended_chain(adj: dict, names: Dict[Tuple[int, str], int], resname: Dict[int, str], x: np.ndarray, rng, phi: float = -120.0, psi: float = 130.0, jitter: float = 25.0, rotamers: bool = True) -> np.ndarray:
    """``x`` [atoms, 3] -> a copy with all backbone phi / psi in the extended region (+- ``jitter`` degrees at random; proline phi unchanged) and, with ``rotamers``, a generic rotamer for every side chain."""
    x = np.array(x, float)
    for r in sorted({k[0] for k in names}):
        for kind in ("phi", "psi"):
            q = [(r - 1, "C"), (r, "N"), (r, "CA"), (r, "C")] if kind == "phi" else [(r, "N"), (r, "CA"), (r, "C"), (r + 1, "N")]
            if not all(k in names for k in q) or (kind == "phi" and resname.get(r) == "PRO"):
                continue
            if not _set_dihedral(x, adj, [names[k] for k in q], (phi if kind == "phi" else psi) + rng.uniform(-jitter, jitter)):
                raise RuntimeError("the %s of residue %d could not be set" % (kind, r))
    if rotamers:
        for r in sorted({k[0] for k in names}):
            rn = resname.get(r)
            if rn not in CHI or (r, "CB") not in names:
                continue
            chain = [(r, "N"), (r, "CA"), (r, "CB")] + [(r, a) for a in CHI[rn]]
            for i in range(1, len(CHI[rn]) + 1):
                q = chain[i - 1:i + 3]
                if not all(k in names for k in q):
                    break
                if (rn, i) in FREE:
                    v = rng.uniform(-180, 180)
                elif i == 2 and rn in RING2:
                    v = float(rng.choice([90.0, -90.0])) + rng.uniform(-20, 20)
                else:
                    v = _pick(rng, STAGGERED) + rng.uniform(-15, 15)
                _set_dihedral(x, adj, [names[k] for k in q], v)
    return x
