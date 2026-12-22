"""The shift predictors that the assignment uses: ``(seq, mu, sigma)`` with ``mu[j] = (CA, CB, CO)`` of residue j and ``sigma[j]`` their width (ppm); nan where a residue has no such atom (Gly CB).

* ``random_coil`` (in ``backbone``): the statistics of the residue type; no structure needed, the weakest evidence.
* ``from_nef``: the NEF chemical shift list of the S2CS tab of Pheasant NMR (value and value uncertainty of every atom).
* ``from_structure``: the S2CS model of Pheasant NMR run on a PDB / mmCIF file (needs the model file of the S2CS tab; the numpy code only).
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .backbone import random_coil_predictor
from .s2cs import read_nef

__all__ = ["random_coil_predictor", "from_nef", "from_structure", "check_sequence", "place", "fit_to_reference"]


def from_nef(path: str) -> Tuple[str, np.ndarray, np.ndarray]:
    """``(seq, mu, sigma)`` from a NEF chemical shift list written by the S2CS tab (CA, CB, C = the CO of this module)."""
    seq, sh, unc = read_nef(path)
    mu = np.stack([sh["CA"], sh["CB"], sh["CO"]], 1)
    sg = np.stack([unc["CA"], unc["CB"], unc["CO"]], 1)
    return seq, mu, sg


def from_structure(text: str, chain: Optional[str] = None, source: str = "crystal", model: Optional[str] = None, ph: Optional[float] = None, temp: Optional[float] = None):
    """``(seq, mu, sigma)`` by the S2CS model of Pheasant NMR (``structure.s2cs_service``) for one chain of a structure: ``text`` is the PDB / mmCIF text or the path of a file."""
    from ..structure import s2cs_service as sv
    res = sv.predict(text, source=source, chain=chain, ph=ph, temp=temp, model=model, atoms_mode="backbone")
    seq = "".join(r["one"] for r in res["residues"])
    mu = np.full((len(seq), 3), np.nan)
    sg = np.full((len(seq), 3), np.nan)
    for j, r in enumerate(res["residues"]):
        for k, at in enumerate(("CA", "CB", "C")):
            if at in r["shifts"]:
                mu[j, k], sg[j, k] = r["shifts"][at]
    return seq, mu, sg


def check_sequence(seq: str, predicted_seq: str) -> None:
    """The predictor and the sequence of the assignment must be the same residues in the same order (a structure with a tag or a missing loop does not fit)."""
    if len(seq) != len(predicted_seq):
        raise ValueError("the predictor has %d residues, the sequence %d" % (len(predicted_seq), len(seq)))
    bad = [i + 1 for i, (a, b) in enumerate(zip(seq, predicted_seq)) if a != b]
    if bad:
        raise ValueError("the predictor and the sequence differ at %d position(s), the first at residue %d (%s against %s)" % (len(bad), bad[0], predicted_seq[bad[0] - 1], seq[bad[0] - 1]))


def place(seq: str, pseq: str, min_overlap: int = 10):
    """Where the sequence of a structure (or of a shift list) sits in the sequence of the assignment, which is the reference: the offset ``d`` with ``pseq[k] == seq[k + d]`` over the whole
    overlap, so that the structure may be shorter (or longer: a tag the reference does not have) at the N-terminal and / or C-terminal end and everything else must be identical (no gap and no
    mismatch inside). The longest such overlap (at least ``min_overlap`` residues) wins. Returns ``(d, overlap)``; raises ValueError, naming the first differences, when there is none."""
    best = None
    for d in range(-(len(pseq) - 1), len(seq)):
        lo, hi = max(0, -d), min(len(pseq), len(seq) - d)
        n = hi - lo
        if n >= min_overlap and pseq[lo:hi] == seq[lo + d:hi + d] and (best is None or n > best[1] or (n == best[1] and abs(d) < abs(best[0]))):
            best = (d, n)
    if best is None:
        d0 = max(range(-(len(pseq) - 1), len(seq)), key=lambda d: sum(1 for k in range(max(0, -d), min(len(pseq), len(seq) - d)) if pseq[k] == seq[k + d]))       # the most similar placement, for the message
        bad = [(k + 1, pseq[k], seq[k + d0]) for k in range(max(0, -d0), min(len(pseq), len(seq) - d0)) if pseq[k] != seq[k + d0]]
        raise ValueError("the structure / shift list does not fit the sequence: after the best alignment %d position(s) differ (the first: structure residue %d is %s, the sequence has %s); only the N- or C-terminal "
                         "ends may differ in length, everything else must be identical" % (len(bad), bad[0][0], bad[0][1], bad[0][2]) if bad else
                         "the structure / shift list does not fit the sequence: the overlap is shorter than %d residues" % min_overlap)
    return best


def fit_to_reference(seq: str, pseq: str, mu, sg):
    """The predicted ``mu`` / ``sg`` of a structure whose sequence ``pseq`` is the same as ``seq`` over the overlap (see ``place``), as arrays for every residue of ``seq``: the residues that the structure
    lacks get the random coil statistics. Returns ``(mu, sg, note)``; ``note`` is "" when the sequences are the same."""
    d, n = place(seq, pseq)
    if len(seq) == len(pseq) and d == 0:
        return mu, sg, ""
    mu0, sg0 = random_coil_predictor(seq)
    mu0, sg0 = np.array(mu0, float), np.array(sg0, float)
    for k in range(max(0, -d), min(len(pseq), len(seq) - d)):
        mu0[k + d], sg0[k + d] = mu[k], sg[k]
    miss = [i + 1 for i in range(len(seq)) if not (max(0, -d) + d <= i < min(len(pseq), len(seq) - d) + d)]
    extra = len(pseq) - n
    parts = []
    if miss:
        parts.append("%d of %d residues are in the structure (residues %d-%d); the other %d (%s) have random coil statistics" % (n, len(seq), max(0, d) + 1, max(0, d) + n, len(miss), _runs(miss)))
    if extra:
        parts.append("the structure has %d more residue%s at the end%s than the sequence: ignored" % (extra, "s" if extra > 1 else "", "s" if (len(pseq) - n) and d != 0 and (d + len(pseq) > len(seq)) else ""))
    note = "; ".join(parts)
    return mu0, sg0, note


def _runs(nums) -> str:
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(str(nums[i]) if i == j else "%d-%d" % (nums[i], nums[j]))
        i = j + 1
    return ", ".join(out)
