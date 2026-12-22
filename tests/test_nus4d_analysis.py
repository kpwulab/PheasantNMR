"""4D against a 3D NOESY (nus4d/analysis.py): the strip of a detected group, the diagonal of the 3D, the grid offset."""
import numpy as np
from types import SimpleNamespace as NS
from pheasant_nmr.nus4d import analysis as A


def _ax(label, n, hi, dppm):
    return NS(label=label, n=n, hi_ppm=hi, dppm=dppm)


def test_strip_and_diagonal_of_a_synthetic_3d():
    axes = [_ax("1H", 100, 10.0, 0.1), _ax("15N", 40, 130.0, 0.5), _ax("1H", 200, 10.0, 0.02)]      # (Hnoe, N, HN)
    roles = dict(hind=0, heavy=1, hdet=2)
    d = np.random.default_rng(0).normal(0, 1, (100, 40, 200)).astype(np.float32)
    iN, iH, iD, iP = 20, 50, A._idx(axes[0], 9.0), A._idx(axes[0], 4.0)                              # amide N 120, HN 9.0: diagonal and an NOE at 4.0
    d[iD, iN, iH] = 100.0
    d[iP, iN, iH] = 60.0
    s = A._strip(d, axes, roles, 120.0, 9.0)
    assert s[iP] >= 60.0 and s[iD] >= 100.0
    D = A._diag3(d, axes, roles)
    assert np.min(np.hypot(D[:, 0] - 120.0, (D[:, 1] - 9.0) * 10)) < 0.6


def test_grid_offset_recovers_a_shift():
    R = np.random.default_rng(1).uniform([105, 7], [130, 10], (60, 2))
    P = R - [0.6, 0.03]
    dx, dh, n = A._grid_offset(P, R, np.array([0.3, 0.02]), 1.5, 0.1)
    assert abs(dx - 0.6) < 0.05 and abs(dh - 0.03) < 0.005 and n >= 55
