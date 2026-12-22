"""The alignment tensor and the RDCs of a structure (numpy only).

D(ij) = Dmax(ij) * v^T S v   with v the unit vector of the bond in the frame of the molecule and S the traceless symmetric Saupe order matrix of the molecule (5 numbers). The RDCs of a data set determine S
by a linear least-squares fit (SVD): Da = Dmax(NH) * Szz / 2 ... in the frame of the principal axes with |Szz| >= |Syy| >= |Sxx|: ``Da`` the axial component, ``R`` the rhombicity; the quality of the fit is the Q factor
Q = rms(D_exp - D_calc) / rms(D_exp) (Cornilescu et al. 1998) and the Pearson correlation. Dmax is taken from the physical constants for the bond length of the pair and expressed in Hz; all values of a table that are not N-H
are used as they are measured (``scale to NH`` is optional)."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

# gyromagnetic ratios (rad s-1 T-1), mu0 / (4 pi) h / (2 pi)  -> D in Hz when r is in meters
GAMMA = dict(H=2.675222e8, C=0.6728284e8, N=-0.2712621e8, S=0.2054e8)
MU0_4PI, HBAR = 1.0e-7, 1.054571817e-34
# effective bond lengths (A): the dynamically averaged ones that are used with RDCs
LENGTH = {("N", "H"): 1.04, ("CA", "HA"): 1.117, ("C", "N"): 1.329, ("C", "CA"): 1.525, ("CA", "CB"): 1.53, ("C", "H"): None, ("CB", "HB"): 1.117}


def element(name: str) -> str:
    n = name.lstrip("0123456789")
    return "H" if n[:1] in ("H", "Q") or n.startswith(("1H", "2H")) else n[:1] if n[:1] in "CNOS" else "C"


def pair_dmax(a1: str, a2: str, length: Optional[float] = None, physical_sign: bool = False) -> float:
    """Dmax (Hz) of a dipolar pair, ``(mu0 / 4 pi) gamma1 gamma2 hbar / (pi r^3)`` (N-H: -21.65 kHz at 1.04 A); D = Dmax * v^T S v with S normalised as <(3 n n^T - I) / 2>, so Da(NH) = Dmax(NH) * Szz / 2.
    By default every pair gets a NEGATIVE Dmax, the sign of N-H: the published RDC tables of 1D3Z and 2K39 give the couplings of every bond type in that convention (with the physical signs of C-H and C-C, which are
    positive, those couplings correlate negatively with the structure; checked on both); ``physical_sign`` gives the sign of gamma1 gamma2. The bond length is the effective one of the pair (N-H 1.04, CA-HA 1.117, C'-N 1.329,
    C'-CA 1.525, CA-CB 1.53 A) or ``length``; other pairs: 1.10 A for X-H, 1.52 A for X-C."""
    e1, e2 = element(a1), element(a2)
    k = (a1.replace("HN", "H"), a2.replace("HN", "H"))
    r = length or LENGTH.get(k) or LENGTH.get(k[::-1])
    if r is None:
        r = 1.10 if "H" in (e1, e2) else 1.52
    d = MU0_4PI * GAMMA[e1] * GAMMA[e2] * HBAR / (np.pi * (r * 1e-10) ** 3)             # the sign of gamma1 gamma2: N-H negative, C-H and C-C positive
    return float(d if physical_sign else -abs(d))


def design_row(v: np.ndarray) -> np.ndarray:
    """the 5 coefficients of D / Dmax for the unit vector v: S = [[Sxx, Sxy, Sxz], [., Syy, Syz], [., ., Szz = -Sxx - Syy]]."""
    x, y, z = v
    return np.array([x * x - z * z, y * y - z * z, 2 * x * y, 2 * x * z, 2 * y * z])


def saupe_from_params(p) -> np.ndarray:
    sxx, syy, sxy, sxz, syz = p
    return np.array([[sxx, sxy, sxz], [sxy, syy, syz], [sxz, syz, -sxx - syy]])


def principal(S: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """eigenvalues (|Szz| >= |Syy| >= |Sxx|) and the matrix of the principal axes (columns x, y, z)."""
    w, V = np.linalg.eigh(S)
    o = np.argsort(np.abs(w))
    return w[o], V[:, o]


def da_r(S: np.ndarray, dmax_nh: float) -> Tuple[float, float]:
    """axial component Da (Hz, for N-H) and rhombicity R = Dr / Da of the Saupe matrix: Da = Dmax(NH) * Szz / 2, Dr = Dmax(NH) * (Sxx - Syy) / 3 ... (Da = Dmax Szz / 2, R = (Sxx - Syy) / Szz * 2/3)."""
    w, _ = principal(S)
    szz, syy, sxx = w[2], w[1], w[0]
    da = dmax_nh * szz / 2.0
    r = (2.0 / 3.0) * (sxx - syy) / szz if szz else 0.0
    return float(da), float(r)


def fit(rows_v: np.ndarray, D: np.ndarray, dmax: np.ndarray, err: Optional[np.ndarray] = None) -> dict:
    """Best Saupe matrix for the vectors ``rows_v`` [n, 5] (the design rows, already averaged over the models), measured D [n] and Dmax [n] (Hz). Weighted by 1/err when given (the errors are floored at 10 % of their median)."""
    A = rows_v * dmax[:, None]
    w = np.ones(len(D))
    if err is not None and np.all(np.isfinite(err)) and np.all(err > 0):
        w = 1.0 / np.maximum(err, 0.1 * np.median(err))
    p, *_ = np.linalg.lstsq(A * w[:, None], D * w, rcond=None)
    calc = A @ p
    res = D - calc
    q = float(np.sqrt(np.mean(res ** 2)) / np.sqrt(np.mean(D ** 2)))
    r = float(np.corrcoef(D, calc)[0, 1]) if len(D) > 2 and np.std(calc) > 0 else float("nan")
    return dict(params=p, S=saupe_from_params(p), calc=calc, Q=q, R=r, rmsd=float(np.sqrt(np.mean(res ** 2))))


def gdo(S: np.ndarray) -> float:
    """generalised degree of order of the Saupe matrix: sqrt(2/3 sum_ij S_ij^2), the size of the alignment without its orientation (0 isotropic, 1 fully ordered)."""
    return float(np.sqrt(2.0 / 3.0 * np.sum(S * S)))


def euler_zyz(V: np.ndarray) -> Tuple[float, float, float]:
    """ZYZ Euler angles (degrees) of the principal frame ``V`` (columns x, y, z of the alignment tensor in the frame of the coordinates): V = Rz(alpha) Ry(beta) Rz(gamma). The sign of the axes is fixed so that the
    frame is right-handed; the result is one of the equivalent descriptions of the tensor (the axes have no sign)."""
    V = np.array(V, float)
    if np.linalg.det(V) < 0:
        V[:, 0] = -V[:, 0]
    beta = np.arccos(np.clip(V[2, 2], -1.0, 1.0))
    if abs(np.sin(beta)) < 1e-8:
        return float(np.degrees(np.arctan2(V[1, 0], V[0, 0]))), float(np.degrees(beta)), 0.0
    alpha = np.arctan2(V[1, 2], V[0, 2])
    gamma = np.arctan2(V[2, 1], -V[2, 0])
    return float(np.degrees(alpha)), float(np.degrees(beta)), float(np.degrees(gamma))


def leave_one_out_q(A: np.ndarray, D: np.ndarray, dmax: np.ndarray) -> float:
    """Q of the leave-one-out prediction (each RDC is predicted by the tensor fitted to all the others; the hat-matrix shortcut): a measure of how well the tensor is determined, not only how well it fits."""
    M = A * dmax[:, None]
    H = M @ np.linalg.pinv(M)
    res = D - H @ D
    h = np.clip(np.diag(H), 0, 0.999)
    loo = res / (1.0 - h)
    return float(np.sqrt(np.mean(loo ** 2)) / np.sqrt(np.mean(D ** 2)))


def bootstrap(A: np.ndarray, D: np.ndarray, dmax: np.ndarray, dmax_nh: float, n: int = 300, seed: int = 0) -> dict:
    """The uncertainty of Da and R: the RDCs are resampled with replacement and the tensor is fitted again (``n`` times); the standard deviations of Da (Hz), R and of the angle between the main axis and the main axis of the full fit."""
    rng = np.random.default_rng(seed)
    f0 = fit(A, D, dmax)
    _, V0 = principal(f0["S"])
    das, rs, angs = [], [], []
    for _ in range(n):
        i = rng.integers(0, len(D), len(D))
        try:
            f = fit(A[i], D[i], dmax[i])
        except np.linalg.LinAlgError:
            continue
        da, r = da_r(f["S"], dmax_nh)
        _, V = principal(f["S"])
        das.append(da)
        rs.append(r)
        angs.append(np.degrees(np.arccos(min(1.0, abs(float(V[:, 2] @ V0[:, 2]))))))
    return dict(Da_sd=float(np.std(das)), R_sd=float(np.std(rs)), axis_sd=float(np.std(angs)), n=len(das))
