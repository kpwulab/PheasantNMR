"""Controlled synthetic backbone peak lists (ubiquitin-like), every defect switchable.

Defects (all off by default = 'clean'):  position jitter, dropout of real peaks, artifact peaks (f x the
per-root counts measured on the ARTINA lists), per-list calibration offsets, per-residue sample
differences (csp), junk roots (side-chain NH / noise roots).
Peaks carry a height; Cbeta peaks of HNCACB and CBCA(CO)NH are negative (cb_sign), artifacts get a random sign
and a low height.
"""
from __future__ import annotations

import numpy as np
from typing import Dict, Optional

from .model import PeakList
from .refdata import RC, GSGGS_UBQ as SEQ

EXTRA = {"HNCA": 6, "HNcoCA": 16, "CBCANH": 14, "CBCAcoNH": 8, "HNCO": 2, "HNcaCO": 8}
FRAMES = {"HNCA": ("CALI", "N", "H"), "HNcoCA": ("CALI", "N", "H"), "CBCANH": ("CALI", "N", "H"),
          "CBCAcoNH": ("CALI", "N", "H"), "HNCO": ("CO", "N", "H"), "HNcaCO": ("CO", "N", "H")}


def default_shifts(seed: int = 0, seq: str = SEQ):
    """Stand-in for a real shift table: random coil + secondary-structure-like scatter."""
    rng = np.random.default_rng(1000 + seed)
    n = len(seq)
    sh = {
        "CA": np.array([RC[a][0] for a in seq]) + rng.normal(0, 1.8, n),
        "CB": np.array([RC[a][1] if RC[a][1] is not None else np.nan for a in seq]) + rng.normal(0, 1.6, n),
        "CO": np.array([RC[a][2] for a in seq]) + rng.normal(0, 1.3, n),
        "N": rng.uniform(105, 130, n), "H": rng.uniform(6.9, 9.5, n),
    }
    return sh


def make2(seed: int = 0, shifts: Optional[dict] = None, seq: str = SEQ, jit=(0.004, 0.04, 0.03),
          drop: float = 0.0, f: float = 0.0, offsets: Optional[Dict[str, Dict[str, float]]] = None,
          csp=(0.0, 0.0, 0.0), n_junk: int = 0, cb_sign: int = -1, heights: bool = True,
          unc: Optional[dict] = None, perturb: float = 0.0, shoulder: float = 0.0):
    """shifts = the PREDICTED shifts (e.g. S2CS); the 'true' shifts used for the peaks are shifts + perturb*N(0, unc)."""
    rng = np.random.default_rng(seed)
    sh = shifts or default_shifts(seed, seq)
    n = len(seq)
    if perturb > 0 and unc is not None:
        sh = {k: sh[k] + perturb * rng.normal(0, 1.0, n) * np.nan_to_num(unc[k]) for k in sh}
    real = [j for j in range(n) if seq[j] != "P"]
    roots = [(sh["N"][j], sh["H"][j]) for j in real]
    roots += [(rng.uniform(103, 131), rng.uniform(6.6, 9.6)) for _ in range(n_junk)]
    truth = {i: j for i, j in enumerate(real)}
    offsets = offsets or {}
    CA, CB, CO = sh["CA"], sh["CB"], sh["CO"]

    def peaks(kind, j):
        pv = []                                     # (value, sign)
        prev = j - 1 if j > 0 else None
        has_cb = lambda k: not np.isnan(CB[k])
        if kind == "HNCA":
            pv = [(CA[j], 1)] + ([(CA[prev], 1)] if prev is not None else [])
        elif kind == "HNcoCA":
            pv = [(CA[prev], 1)] if prev is not None else []
        elif kind == "CBCANH":
            pv = [(CA[j], 1)] + ([(CB[j], cb_sign)] if has_cb(j) else [])
            if prev is not None:
                pv += [(CA[prev], 1)] + ([(CB[prev], cb_sign)] if has_cb(prev) else [])
        elif kind == "CBCAcoNH":
            if prev is not None:
                pv = [(CA[prev], 1)] + ([(CB[prev], cb_sign)] if has_cb(prev) else [])
        elif kind == "HNCO":
            pv = [(CO[prev], 1)] if prev is not None else []
        elif kind == "HNcaCO":
            pv = [(CO[j], 1)] + ([(CO[prev], 1)] if prev is not None else [])
        return pv

    lists = []
    for kind, fr in FRAMES.items():
        lo, hi = ((168, 182) if fr[0] == "CO" else (10, 72))
        off = offsets.get(kind, {})
        sdev = {fx: rng.normal(0, 1.0, n) * c for fx, c in zip(("H", "N", fr[0]), (csp[0], csp[1], csp[2]))}
        rows, hs = [], []
        for i, (n0, h0) in enumerate(roots):
            pk = []
            if i < len(real):
                jj = real[i]
                pk = [(v, sg, 1.0 * np.exp(rng.normal(0, 0.25))) for v, sg in peaks(kind, jj) if rng.random() >= drop]
            if shoulder > 0:                              # duplicates / shoulders next to REAL peaks
                for v0, sg0, ht0 in list(pk):
                    for _ in range(rng.poisson(shoulder)):
                        pk.append((v0 + rng.uniform(-0.4, 0.4), sg0, ht0 * rng.uniform(0.2, 0.6)))
            for _ in range(rng.poisson(f * EXTRA[kind] if i < len(real) else max(f, 0.3) * EXTRA[kind])):
                pk.append((rng.uniform(lo, hi), rng.choice([-1, 1]), 0.35 * rng.random()))
            for v, sg, ht in pk:
                jn = real[i] if i < len(real) else 0
                dC = sdev[fr[0]][jn] if i < len(real) else 0.0
                dN = sdev["N"][jn] if i < len(real) else 0.0
                dH = sdev["H"][jn] if i < len(real) else 0.0
                rows.append([v + dC + rng.normal(0, jit[2]) + off.get(fr[0], 0.0),
                             n0 + dN + rng.normal(0, jit[1]) + off.get("N", 0.0),
                             h0 + dH + rng.normal(0, jit[0]) + off.get("H", 0.0)])
                hs.append(sg * ht)
        lists.append(PeakList(kind, kind, np.array(rows), np.array(hs) if heights else None))
    lists.append(PeakList("HSQC", "HSQC", np.array(roots).copy()))
    return lists, np.array(roots), truth, sh
