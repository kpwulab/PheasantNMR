"""Peaks of a 3D NOESY-HSQC (15N- or 13C-edited) read at the HSQC peaks, each with a probability (author; crowded regions: judge, do not throw away or keep all).

The NOESY-HSQC has the geometry of the HCCH-TOCSY (partner 1H, heavy atom, detected 1H), so the calibration and the candidates are those of ``tocsy_pick``: calibration first
from the spectrum's own diagonal at every HSQC peak, then every strip maximum >= 3 x the strip's noise with its features; the partner's distance to a known proton is measured
against all protons the person has (both HSQC lists, ``partner_ref``). The probability is a logistic model per kind (``assets/noesy_pick_model.npz``; trained on four
proteins, labels from the template structure and the assigned shifts: real = a proton within 5 A fits the partner, false = none within 7 A fits; retrained with
the (C, H) centre attribution and dctr of tocsy_pick: leave-one-protein-out AUC 13C-NOESY 0.85-0.88 vs 0.73-0.79 for S/N alone, 15N-NOESY 0.73-0.84 vs 0.75-0.79)."""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

from . import tocsy_pick as TP

_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        z = np.load(os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "noesy_pick_model.npz"))
        _MODEL = {k: dict(mu=z[k + "_mu"], sd=z[k + "_sd"], w=z[k + "_w"], keep=z[k + "_keep"]) for k in ("N15", "N13")}
    return _MODEL


def probability(cand: dict, kind: str) -> np.ndarray:
    if not len(cand["x"]):
        return np.zeros(0)
    m = _model()[kind]
    X = np.column_stack([cand[TP.FEATURES[i]] for i in m["keep"]])
    z = np.c_[(X - m["mu"]) / m["sd"], np.ones(len(X))] @ m["w"]
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def from_spectrum(path: str, kind: str, hsqc: np.ndarray, partner_ref: Optional[np.ndarray] = None):
    """``kind`` N15 / N13; ``hsqc`` (N or C, H) of its HSQC; ``partner_ref`` the known protons in the HSQC's 1H frame. Returns (rows (partner H, N / C, H, height, probability) in
    the frame of the spectrum, the diagonal left out; dict(dx, dh, n_diag, n_cand, roots, file))"""
    from ..ucsf import read_ucsf
    S = read_ucsf(path)
    roots = np.asarray(hsqc, float)[:, :2]
    dx, dh, n = TP.calibrate(S, "HCCH", roots)
    rs = roots + [dx, dh]
    pref = None if partner_ref is None else np.asarray(partner_ref, float) + dh
    cand, _ = TP.candidates(S, "HCCH", rs, partner_ref=pref)
    pr = probability(cand, kind)
    off = cand["diag"] >= 0.06
    rows = np.column_stack([cand["x"], rs[cand["root"], 0], rs[cand["root"], 1], cand["height"], pr])[off] if len(pr) else np.zeros((0, 5))
    return rows, dict(dx=dx, dh=dh, n_diag=n, n_cand=int(len(rows)), roots=int(len(roots)), file=os.path.basename(path))


DECOY_FDR = 0.10                                     # the table threshold: the lowest P whose decoy FDR is <= this
P_FLOOR = 0.5                                        # never below: decoys count noise and artefacts only, not real peaks a structure cannot explain (15N-NOESY)


def decoy_threshold(S, roots_spec: np.ndarray, kind: str, partner_ref: Optional[np.ndarray] = None, target: float = DECOY_FDR, floor: float = P_FLOOR) -> dict:
    """The table threshold of THIS NOESY from the spectrum itself: ``tocsy_pick.decoy_threshold`` with this module's model. Four proteins (research noesy_learn/decoy_fdr_20261122.py): 13C-NOESY p 0.58-0.63, template
    precision 82-83 % (ICV68, Ub) as clean as the person's lists with 2-2.5x their real peaks; 15N-NOESY decoys nearly all score low (p = the floor); a flag also follows
    noisy roots (strips at noise roots). ``roots_spec``: the roots on the cube's frame (calibrated)."""
    return TP.decoy_threshold(S, "HCCH", roots_spec, lambda c: probability(c, kind), partner_ref=partner_ref, target=target, floor=floor, diag_min=0.06)
