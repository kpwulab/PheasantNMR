"""Disulfide bonds of a structure in the 14-atom layout, with the definition of UCBShift 2.0 (spartap_features.check_disulfide): the SG of a Cys has another SG within 2.5 A in a residue at least 4 positions away."""
import numpy as np

from .atoms import AA20, SLOT

CYS = AA20.index("C")
SG = SLOT["C"]["SG"]


def cys_ss_flags(aa, xyz, amask, cutoff=2.5, min_sep=4):
    """bool [L]: the residue is a Cys whose SG is bonded to the SG of another Cys"""
    n = len(aa)
    out = np.zeros(n, bool)
    idx = np.where((aa == CYS) & amask[:, SG])[0]
    if len(idx) < 2:
        return out
    P = xyz[idx, SG]
    d = np.linalg.norm(P[:, None] - P[None], axis=-1)
    sep = np.abs(idx[:, None] - idx[None])
    ok = (d < cutoff) & (sep >= min_sep)
    out[idx[ok.any(1)]] = True
    return out
