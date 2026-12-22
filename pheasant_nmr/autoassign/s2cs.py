"""Reader for S2CS / Pheasant NMR NEF chemical-shift predictions (value + value_uncertainty)."""
from __future__ import annotations

import numpy as np
from typing import Dict, Tuple

THREE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H",
         "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T",
         "TRP": "W", "TYR": "Y", "VAL": "V"}
ATOMS = {"CA": "CA", "CB": "CB", "C": "CO", "N": "N", "H": "H"}


def read_nef(path: str):
    """Returns (seq, shifts, unc) with arrays of length n (NaN = not present, e.g. Gly CB, Pro H)."""
    res, rows = {}, []
    in_seq = in_cs = False
    for line in open(path):
        t = line.split()
        if not t:
            continue
        if t[0] == "_nef_sequence.index":
            in_seq = True; in_cs = False; continue
        if t[0] == "_nef_chemical_shift.chain_code":
            in_cs = True; in_seq = False; continue
        if t[0] in ("stop_", "save_", "loop_") or t[0].startswith("_"):
            if t[0] == "stop_":
                in_seq = in_cs = False
            continue
        if in_seq and len(t) >= 4:
            res[int(t[2])] = THREE[t[3]]
        elif in_cs and len(t) >= 8 and t[3] in ATOMS:
            rows.append((int(t[1]), ATOMS[t[3]], float(t[4]), float(t[5])))
    first = min(res)                                         # the numbers need not start at 1 (a structure without its tag starts at 6)
    n = max(res) - first + 1
    missing = [i for i in range(first, first + n) if i not in res]
    if missing:
        raise ValueError("the NEF shift list lacks residue %d (the numbers must be consecutive)" % missing[0])
    seq = "".join(res[i] for i in range(first, first + n))
    shifts = {k: np.full(n, np.nan) for k in ("CA", "CB", "CO", "N", "H")}
    unc = {k: np.full(n, np.nan) for k in shifts}
    for num, atom, v, u in rows:
        if 0 <= num - first < n:
            shifts[atom][num - first] = v
            unc[atom][num - first] = u
    return seq, shifts, unc
