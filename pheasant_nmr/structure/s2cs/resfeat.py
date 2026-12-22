"""Residue-state features computed from the structure (used in training and in prediction):
    cys_ss     1  the Cys has a disulfide bond (SG - SG < 2.5 A, >= 4 residues apart: the definition of UCBShift's code)
    omega      3  sin, cos of the peptide-bond dihedral CA(i-1) C(i-1) N(i) CA(i) (cis peptide bonds, cis-Pro) and whether it is defined
    ends       4  first residue, last residue, min(i, 8) / 8, min(n - 1 - i, 8) / 8  (the chain ends carry the charged amino / carboxyl groups)
    efield     3  the electric field of the charged groups of other residues (|i - j| >= 2; Asp, Glu carboxylate -0.5 each O, Lys NZ +1, Arg NE, NH1, NH2 +1/3, the N terminus +1 at its N, the C terminus -1 at its O)
                  projected on the N-H bond (at the amide H) and on the CA-HA bond (at the HA), and the potential at CA; 20 A cut-off, in e/A^2 x 20 and e/A x 5
(his protonation, bound metals and the pH are not here: see --cond for the pH and temperature)
N_FEATURES = 11. ``compute(aa, xyz, amask)`` -> [L, 11] float32. The oxidation state of a Cys given by the user is a separate input (2 more columns, see the trainer).
"""
import numpy as np

from .atoms import AA20, SLOT
from .disulfide import cys_ss_flags

N_FEATURES = 11
CHARGE = {"D": {"OD1": -0.5, "OD2": -0.5}, "E": {"OE1": -0.5, "OE2": -0.5}, "K": {"NZ": 1.0}, "R": {"NE": 1 / 3, "NH1": 1 / 3, "NH2": 1 / 3}}
CHARGE_SLOTS = {AA20.index(c): [(SLOT[c][n], q) for n, q in d.items()] for c, d in CHARGE.items()}


def _unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def _dihedral(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = _unit(b1)
    v = b0 - (b0 * b1n).sum(-1, keepdims=True) * b1n
    w = b2 - (b2 * b1n).sum(-1, keepdims=True) * b1n
    return np.arctan2((np.cross(b1n, v) * w).sum(-1), (v * w).sum(-1))


def compute(aa, xyz, amask):
    n = len(aa)
    out = np.zeros((n, N_FEATURES), np.float32)
    xyz = np.asarray(xyz, np.float64)
    am = np.asarray(amask, bool)
    out[:, 0] = cys_ss_flags(aa, xyz, am)
    N, CA, C = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    have = am[:, 0] & am[:, 1] & am[:, 2]
    link = np.zeros(n, bool)
    link[1:] = have[1:] & have[:-1] & (np.linalg.norm(C[:-1] - N[1:], axis=-1) < 2.0)
    idx = np.where(link)[0]
    if len(idx):
        w = _dihedral(CA[idx - 1], C[idx - 1], N[idx], CA[idx])
        out[idx, 1], out[idx, 2], out[idx, 3] = np.sin(w), np.cos(w), 1.0
    pos = np.arange(n)
    out[:, 4], out[:, 5] = pos == 0, pos == n - 1
    out[:, 6], out[:, 7] = np.minimum(pos, 8) / 8.0, np.minimum(n - 1 - pos, 8) / 8.0
    # charges: (position, charge, residue)
    Q, q, qi = [], [], []
    for i in range(n):
        for slot, c in CHARGE_SLOTS.get(int(aa[i]), []):
            if am[i, slot]:
                Q.append(xyz[i, slot]), q.append(c), qi.append(i)
    if n > 0 and am[0, 0]:
        Q.append(xyz[0, 0]), q.append(1.0), qi.append(0)
    if n > 1 and am[n - 1, 3]:
        Q.append(xyz[n - 1, 3]), q.append(-1.0), qi.append(n - 1)
    if Q:
        Q, q, qi = np.array(Q), np.array(q), np.array(qi)
        Hn = np.full((n, 3), np.nan)
        Hn[idx] = N[idx] + 1.01 * _unit(_unit(N[idx] - C[idx - 1]) + _unit(N[idx] - CA[idx])) if len(idx) else Hn[idx]
        CB = np.where(am[:, 4:5], xyz[:, 4], CA)
        HA = CA - 1.09 * _unit(_unit(N - CA) + _unit(C - CA) + _unit(CB - CA))
        for k, (P, u0) in enumerate(((Hn, N), (HA, CA))):
            ok = have & ~np.isnan(P[:, 0])
            if not ok.any():
                continue
            ii = np.where(ok)[0]
            v = P[ii][:, None] - Q[None]                                                       # [t, m, 3]
            r = np.linalg.norm(v, axis=-1)
            use = (np.abs(ii[:, None] - qi[None]) >= 2) & (r < 20.0) & (r > 1.0)
            E = (q[None, :, None] * v / np.maximum(r, 1e-6)[..., None] ** 3 * use[..., None]).sum(1)
            out[ii, 8 + k] = (E * _unit(P[ii] - u0[ii])).sum(-1) * 20.0
            if k == 1:
                out[ii, 10] = (q[None] / np.maximum(r, 1e-6) * use).sum(1) * 5.0
    return np.clip(np.nan_to_num(out), -10, 10).astype(np.float32)
