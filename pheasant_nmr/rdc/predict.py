"""Prediction of the alignment tensor of a structure from its shape (a steric model; numpy only).

The molecule is a set of hard spheres (heavy atoms with their van der Waals radii, plus ``probe``). The alignment medium only restricts which orientations (and positions) are free:
* ``planes``: a bicelle / stack of parallel walls with a gap ``gap`` (A). A molecule of extent w(n) along the wall normal n fits with the free fraction max(0, 1 - w / gap); the order
  matrix in the molecular frame is S_n = < (3 n n^T - I) / 2 > over the normal orientations, weighted by that fraction; with B0 perpendicular to the normal (bicelles) S = -S_n / 2.
* ``rods``: parallel rods (a filamentous phage such as Pf1) of radius ``rod_radius`` on a hexagonal lattice of centre distance ``spacing`` (A), parallel to B0. For each rod axis
  direction a in the molecular frame the free fraction is found by placing the molecule at random positions (and rotations about a) and counting placements without overlap;
  S = < (3 a a^T - I) / 2 > weighted by the free fraction.
The order matrix is normalised (the strength of alignment, Da, depends on concentration and is not predicted by shape alone): predicted RDCs are D = Dmax v^T S v scaled by
``scale``, which is fitted to the measured RDCs when they are given. Electrostatics are not modelled (a charged protein in a charged medium such as Pf1 may deviate).
The tensor of an ensemble is the mean of the tensors of its models.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from . import tensor as T


def sphere(n: int) -> np.ndarray:
    """``n`` points on the unit sphere (Fibonacci lattice)."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], axis=1)


def _order(dirs: np.ndarray, w: np.ndarray) -> np.ndarray:
    S = np.einsum("n,ni,nj->ij", w, dirs, dirs) / w.sum()
    return 1.5 * S - 0.5 * np.eye(3)


def planes(X: np.ndarray, r: np.ndarray, gap: float, n_dir: int = 3000, normal_perp_b0: bool = True) -> np.ndarray:
    """order matrix of a molecule between parallel walls (``X`` [atoms, 3], radii ``r``)."""
    n = sphere(n_dir)
    P = X @ n.T                                            # atoms x directions
    width = (P + r[:, None]).max(0) - (P - r[:, None]).min(0)
    w = np.clip(1.0 - width / gap, 0.0, None)
    if w.sum() <= 0:
        raise ValueError("the molecule does not fit between the walls (gap %.0f A, extent %.0f A): choose a larger gap" % (gap, width.min()))
    S = _order(n, w)
    return -0.5 * S if normal_perp_b0 else S


def rods(X: np.ndarray, r: np.ndarray, rod_radius: float = 30.0, spacing: float = 130.0, n_dir: int = 600, n_rot: int = 4, n_pos: int = 40, seed: int = 0) -> np.ndarray:
    """order matrix of a molecule between parallel rods on a hexagonal lattice (Monte Carlo placement)."""
    rng = np.random.default_rng(seed)
    X = X - X.mean(0)
    a = sphere(n_dir)
    B = np.array([[spacing, spacing / 2.0], [0.0, spacing * np.sqrt(3) / 2.0]])        # lattice vectors as columns
    Bi = np.linalg.inv(B)
    free = np.zeros(n_dir)
    need = rod_radius + r                                  # distance of an atom centre from a rod axis
    for k, ax in enumerate(a):
        e1 = np.cross(ax, [1.0, 0.0, 0.0] if abs(ax[0]) < 0.9 else [0.0, 1.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(ax, e1)
        p = np.stack([X @ e1, X @ e2], axis=1)           # projection on the plane perpendicular to the rods
        ok = 0
        for _ in range(n_rot):
            ph = rng.uniform(0, 2 * np.pi)
            c, s = np.cos(ph), np.sin(ph)
            q0 = p @ np.array([[c, s], [-s, c]])
            t = rng.uniform(0, 1, (n_pos, 2)) @ B.T
            q = q0[None] + t[:, None, :]                   # positions x atoms x 2
            f = np.einsum("ij,pnj->pni", Bi, q)
            fl = np.floor(f)
            best = np.full(q.shape[:2], np.inf)
            for du in (0, 1):
                for dv in (0, 1):
                    L = np.einsum("ij,pnj->pni", B, fl + np.array([du, dv]))
                    best = np.minimum(best, np.linalg.norm(q - L, axis=-1))
            ok += int(np.sum((best >= need[None]).all(axis=1)))
        free[k] = ok / float(n_rot * n_pos)
    if free.sum() <= 0:
        raise ValueError("the molecule does not fit between the rods: choose a larger spacing")
    return _order(a, free)


def tube(X: np.ndarray, r: np.ndarray, radius: float = 35.0, n_dir: int = 3000) -> np.ndarray:
    """order matrix of a molecule in cylindrical pores whose axis is parallel to B0 (a **stretched gel**: the pores of a polyacrylamide gel are elongated along the stretch axis). For the pore axis a (in the frame of the molecule)
    the molecule needs the radius rho(a) = the largest distance of an atom (plus its radius) from the axis through the centre of its projection; the free fraction of the cross-section is max(0, 1 - (rho / radius)^2);
    S = <(3 a a^T - I) / 2> with these weights."""
    a = sphere(n_dir)
    X = X - X.mean(0)
    w = np.zeros(n_dir)
    for k, ax in enumerate(a):
        q = X - np.outer(X @ ax, ax)
        c = q.mean(0)
        w[k] = max(0.0, 1.0 - ((np.linalg.norm(q - c, axis=1) + r).max() / radius) ** 2)
    if w.sum() <= 0:
        raise ValueError("the molecule does not fit into the pore: choose a larger pore radius")
    return _order(a, w)


def predict_S(coords: np.ndarray, radii: np.ndarray, medium: str = "planes", **kw) -> np.ndarray:
    """order matrix for ``coords`` [models, atoms, 3] (the mean over the models) in the medium ``planes`` or ``rods``."""
    f = {"planes": planes, "rods": rods, "tube": tube}[medium]
    Ss = [f(x, radii, **kw) for x in (coords if coords.ndim == 3 else coords[None])]
    return np.mean(Ss, axis=0)


def to_params(S: np.ndarray) -> np.ndarray:
    """the five parameters (Sxx, Syy, Sxy, Sxz, Syz) of the traceless matrix S."""
    return np.array([S[0, 0], S[1, 1], S[0, 1], S[0, 2], S[1, 2]])


def rdcs(S: np.ndarray, design: np.ndarray, dmax: np.ndarray, scale: float = 1.0) -> np.ndarray:
    return scale * (design * dmax[:, None]) @ to_params(S)


def best_scale(calc: np.ndarray, D: np.ndarray) -> float:
    """the scale that fits the predicted RDCs to the measured ones (least squares through zero)."""
    d = float(np.dot(calc, calc))
    return float(np.dot(calc, D) / d) if d > 0 else 0.0
