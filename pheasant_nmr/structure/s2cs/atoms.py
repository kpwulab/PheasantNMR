"""Residue types and the 14-atom layout (the layout of AlphaFold's atom14: backbone N, CA, C, O, then the side-chain heavy atoms up to 14 slots)."""
import numpy as np

AA20 = "ACDEFGHIKLMNPQRSTVWY"                  # the encoding of the CNNShift data: 0-19 in this order, 20 = other / unknown
AA_INDEX = {c: i for i, c in enumerate(AA20)}
ATOM14 = {
    "A": ("N", "CA", "C", "O", "CB"),
    "R": ("N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"),
    "N": ("N", "CA", "C", "O", "CB", "CG", "OD1", "ND2"),
    "D": ("N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"),
    "C": ("N", "CA", "C", "O", "CB", "SG"),
    "Q": ("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2"),
    "E": ("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"),
    "G": ("N", "CA", "C", "O"),
    "H": ("N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2"),
    "I": ("N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1"),
    "L": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"),
    "K": ("N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"),
    "M": ("N", "CA", "C", "O", "CB", "CG", "SD", "CE"),
    "F": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    "P": ("N", "CA", "C", "O", "CB", "CG", "CD"),
    "S": ("N", "CA", "C", "O", "CB", "OG"),
    "T": ("N", "CA", "C", "O", "CB", "OG1", "CG2"),
    "W": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"),
    "Y": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"),
    "V": ("N", "CA", "C", "O", "CB", "CG1", "CG2"),
}
SLOT = {c: {n: j for j, n in enumerate(a)} for c, a in ATOM14.items()}       # atom name -> slot, for each residue letter
N, CA, C, O, CB = 0, 1, 2, 3, 4                                           # the slots every residue has (CB: not Gly)
SHIFT_ATOMS = ("H", "HA", "N", "C", "CA", "CB")                           # the six targets, in the order of the CNNShift files
RENAME = {"SE": "SD", "OXT": None}                                         # selenomethionine -> methionine; the terminal oxygen is not used


# The atoms that exist (and have shifts in the data) for each residue type, in the names of UCBShift 2.0 / BMRB: the all-atom model gives a number for every one of the 47 atoms of every residue, only these are
# meaningful. Derived from the labels of data/s2cs_fullshifts.npz (the atoms with at least 30 values and 0.2 % of the residues of the type; scripts/67_residue_atoms.py). Methyl groups appear with the names
# of the data set (Ala HB2 / HB3, Leu HD21 / HD22 (CD2), Met HE1 / HE2 / HE3, Val HG12 / HG13 (CG1), Lys HZ2 / HZ3): the coverage of the side-chain protons is that of the 47-atom set.
_BB = "H HA N C CA CB"
PREDICTED_ATOMS = {
    "A": (_BB + " HB2 HB3").split(), "C": (_BB + " HB2 HB3 HG").split(), "D": (_BB + " CG HB2 HB3").split(), "E": (_BB + " CD CG HB2 HB3 HG2 HG3").split(),
    "F": (_BB + " CD1 CD2 CE1 CE2 CG CZ HB2 HB3 HD1 HD2 HE1 HE2 HZ").split(), "G": "H HA N C CA".split(), "H": (_BB + " CD2 CE1 CG HB2 HB3 HD1 HD2 HE1 HE2 NE2").split(),
    "I": (_BB + " CD1 CG1 CG2 HB HG12 HG13").split(), "K": (_BB + " CD CE CG HB2 HB3 HD2 HD3 HE2 HE3 HG2 HG3 HZ2 HZ3").split(), "L": (_BB + " CD1 CD2 CG HB2 HB3 HD21 HD22 HG").split(),
    "M": (_BB + " CE CG HB2 HB3 HE1 HE2 HE3 HG2 HG3").split(), "N": (_BB + " CG HB2 HB3 HD21 HD22 ND2").split(), "P": "HA N C CA CB CD CG HB2 HB3 HD2 HD3 HG2 HG3".split(),
    "Q": (_BB + " CD CG HB2 HB3 HE21 HE22 HG2 HG3 NE2").split(), "R": (_BB + " CD CG CZ HB2 HB3 HD2 HD3 HE HG2 HG3").split(), "S": (_BB + " HB2 HB3 HG").split(),
    "T": (_BB + " CG2 HB HG1").split(), "V": (_BB + " CG1 CG2 HB HG12 HG13").split(), "W": (_BB + " CD1 CE3 CE2 CH2 CZ2 CZ3 HB2 HB3 HD1 HE1 HE3 HH2 HZ2 HZ3 NE1").split(),
    "Y": (_BB + " CD1 CD2 CE1 CE2 CG HB2 HB3 HD1 HD2 HE1 HE2").split(),
}
