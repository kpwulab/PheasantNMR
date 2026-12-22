"""Typical shifts of the aliphatic carbons and protons of the 20 amino acids: the prior of the side-chain assignment when there is **no S2CS prediction** (no structure).

The numbers are average shifts of folded proteins as they are in the BMRB statistics, **written from memory and NOT checked against the BMRB tables** (like ``sidechain.H_EXP``); they are rounded to
0.1 ppm (C) and 0.01 ppm (H). The widths are generous (a prediction from a structure is better than these, but the assignment rests on the measured values: the CA and CB of the backbone
assignment, the carbons of the C(CO)NH, the spin systems of the TOCSY experiments). Reduced cysteine (CB 28 ppm; an oxidised one is at 41 ppm: a width that covers both).

``prior(seq, first)`` returns ``{(residue number, atom): [(value, sigma)]}`` with the atom names of the NEF written by the S2CS tab (``HBx`` / ``HBy`` for the two protons of a CH2, ``HB%`` / ``HG2%`` for
a methyl), the form that ``cside.make_atoms`` reads.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

# residue -> {carbon: (C shift, C sigma, H shift, H sigma)}; the protons are those on that carbon
TYPICAL = {
    "A": {"CA": (53.2, 2.0, 4.25, 0.4), "CB": (19.0, 1.8, 1.38, 0.25)},
    "R": {"CA": (56.8, 2.2, 4.30, 0.4), "CB": (30.6, 1.8, 1.79, 0.3), "CG": (27.2, 1.5, 1.62, 0.3), "CD": (43.2, 1.2, 3.12, 0.2)},
    "N": {"CA": (53.5, 2.0, 4.66, 0.4), "CB": (38.7, 1.8, 2.80, 0.3)},
    "D": {"CA": (54.7, 2.0, 4.58, 0.4), "CB": (40.9, 1.8, 2.70, 0.3)},
    "C": {"CA": (58.0, 3.0, 4.67, 0.5), "CB": (30.0, 6.0, 2.95, 0.4)},
    "Q": {"CA": (56.2, 2.2, 4.27, 0.4), "CB": (29.1, 1.8, 2.05, 0.3), "CG": (33.7, 1.5, 2.34, 0.25)},
    "E": {"CA": (56.8, 2.2, 4.24, 0.4), "CB": (30.0, 1.8, 2.03, 0.3), "CG": (36.0, 1.5, 2.30, 0.25)},
    "G": {"CA": (45.4, 1.5, 3.96, 0.4)},
    "H": {"CA": (56.2, 2.3, 4.60, 0.4), "CB": (30.2, 2.0, 3.14, 0.3)},
    "I": {"CA": (61.6, 2.5, 4.17, 0.4), "CB": (38.7, 2.0, 1.78, 0.3), "CG1": (27.6, 1.5, 1.30, 0.35), "CG2": (17.5, 1.5, 0.80, 0.25), "CD1": (13.5, 1.5, 0.75, 0.25)},
    "L": {"CA": (55.7, 2.0, 4.31, 0.4), "CB": (42.2, 1.8, 1.62, 0.3), "CG": (26.9, 1.3, 1.50, 0.3), "CD1": (24.8, 1.8, 0.80, 0.25), "CD2": (24.0, 1.8, 0.78, 0.25)},
    "K": {"CA": (56.8, 2.2, 4.27, 0.4), "CB": (33.0, 1.8, 1.77, 0.3), "CG": (24.8, 1.5, 1.40, 0.25), "CD": (28.9, 1.3, 1.65, 0.25), "CE": (41.9, 1.0, 2.95, 0.2)},
    "M": {"CA": (56.0, 2.2, 4.40, 0.4), "CB": (33.0, 2.0, 2.02, 0.3), "CG": (32.0, 1.5, 2.50, 0.3), "CE": (17.2, 1.5, 1.98, 0.2)},
    "F": {"CA": (58.0, 2.5, 4.62, 0.4), "CB": (39.9, 2.0, 3.00, 0.3)},
    "P": {"CA": (63.3, 1.8, 4.40, 0.4), "CB": (32.0, 1.5, 2.05, 0.3), "CG": (27.2, 1.5, 1.95, 0.3), "CD": (49.9, 1.5, 3.65, 0.3)},
    "S": {"CA": (58.7, 2.0, 4.47, 0.4), "CB": (63.8, 1.5, 3.87, 0.25)},
    "T": {"CA": (62.1, 2.2, 4.45, 0.4), "CB": (69.8, 1.5, 4.20, 0.3), "CG2": (21.6, 1.2, 1.14, 0.2)},
    "W": {"CA": (57.6, 2.5, 4.66, 0.4), "CB": (29.9, 2.0, 3.20, 0.3)},
    "Y": {"CA": (58.1, 2.5, 4.60, 0.4), "CB": (39.0, 2.0, 2.95, 0.3)},
    "V": {"CA": (62.5, 2.2, 4.18, 0.4), "CB": (32.7, 1.8, 2.03, 0.3), "CG1": (21.5, 1.2, 0.94, 0.2), "CG2": (21.3, 1.2, 0.93, 0.2)},
}
# the number of protons on the carbons (as in ``sidechain13c.CH``); a CH2 has two names x / y, a methyl one name with %
_METHYL = {("A", "CB"), ("I", "CG2"), ("I", "CD1"), ("L", "CD1"), ("L", "CD2"), ("M", "CE"), ("T", "CG2"), ("V", "CG1"), ("V", "CG2")}
_CH2 = {("R", "CB"), ("R", "CG"), ("R", "CD"), ("N", "CB"), ("D", "CB"), ("C", "CB"), ("Q", "CB"), ("Q", "CG"), ("E", "CB"), ("E", "CG"), ("G", "CA"), ("H", "CB"), ("I", "CG1"), ("L", "CB"),
        ("K", "CB"), ("K", "CG"), ("K", "CD"), ("K", "CE"), ("M", "CB"), ("M", "CG"), ("F", "CB"), ("P", "CB"), ("P", "CG"), ("P", "CD"), ("S", "CB"), ("W", "CB"), ("Y", "CB")}


def prior(seq: str, first: int = 1) -> Dict[Tuple[int, str], List[Tuple[float, float]]]:
    """The typical-shift prior of every aliphatic C and H of the sequence (see the module text)."""
    out: Dict[Tuple[int, str], List[Tuple[float, float]]] = {}
    for j, aa in enumerate(seq):
        r = j + first
        for c, (vc, sc, vh, sh) in TYPICAL[aa].items():
            out[(r, c)] = [(vc, sc)]
            h = "H" + c[1:]
            if (aa, c) in _METHYL:
                out[(r, h + "%")] = [(vh, sh)]
            elif (aa, c) in _CH2:
                out[(r, h + "x")] = [(vh, sh)]
                out[(r, h + "y")] = [(vh, sh)]
            else:
                out[(r, h)] = [(vh, sh)]
    return out
