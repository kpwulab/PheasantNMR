"""NUS schedules: reading a Bruker ``nuslist``, a Poisson-gap-like generator for synthetic data, a hash that identifies a schedule.

The generator is an OWN implementation (radius-weighted Poisson gaps along the fastest axis, bisection on the mean gap to hit the requested fraction). The schedules of
Bruker (``nusPGS_setup.out`` in the job folders) and of hmsIST differ in detail; real schedules come from the real ``nuslist``. A synthetic schedule is recorded by its
seed, its fraction and its hash.
"""
from __future__ import annotations

import hashlib
from typing import Tuple

import numpy as np


def read_nuslist(path: str, ndim: int = 3) -> np.ndarray:
    """(n, ndim) int array from a text file with ``ndim`` integers per line. NOT KNOWN: whether the entries of a real 4D ``nuslist`` are complex-point or real-point indices (question 5 of
    the design); the 3D files of this suite have complex-point indices (grid = NusTD / 2). This reader does not decide, it only reads."""
    rows = []
    with open(path) as fh:
        for ln in fh:
            t = ln.split()
            if not t:
                continue
            if len(t) < ndim:
                raise ValueError("a line of %s has %d integers, %d expected: %r" % (path, len(t), ndim, ln.strip()))
            rows.append([int(v) for v in t[:ndim]])
    if not rows:
        raise ValueError("%s has no sampled points" % path)
    return np.array(rows, dtype=int)


def schedule_hash(index: np.ndarray, grid: Tuple[int, ...] = ()) -> str:
    """A short hash of the schedule (the points in the given order and the grid): the same schedule gives the same text, any change gives another."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(np.asarray(index, dtype=np.int64)).tobytes())
    h.update(repr(tuple(int(g) for g in grid)).encode())
    return h.hexdigest()[:16]


def _gaps_once(grid: Tuple[int, int, int], lam: float, seed: int) -> np.ndarray:
    """one schedule for the mean-gap scale ``lam``: along the fastest axis (index 0) of every line, the next point is 1 + Poisson(lam * sin(pi / 2 * r)) points on, r the
    radius (0 at the origin, 1 at the far corner) of the point in the grid; the first point of a line starts after a gap of the same kind; the point (0, 0, 0) is always in."""
    g2, g3, g4 = grid
    rng = np.random.default_rng(seed)
    out = []
    b = np.arange(g3)
    c = np.arange(g4)
    for cc in c:
        for bb in b:
            r0 = np.sqrt((0.5 / g2) ** 2 + ((bb + 0.5) / g3) ** 2 + ((cc + 0.5) / g4) ** 2) / np.sqrt(3.0)
            a = int(rng.poisson(lam * np.sin(0.5 * np.pi * min(r0, 1.0))))             # the first point of a line: also a gap from the edge, so that a sparse schedule has empty lines
            while a < g2:
                r = np.sqrt(((a + 0.5) / g2) ** 2 + ((bb + 0.5) / g3) ** 2 + ((cc + 0.5) / g4) ** 2) / np.sqrt(3.0)
                out.append((a, bb, cc))
                a += 1 + int(rng.poisson(lam * np.sin(0.5 * np.pi * min(r, 1.0))))
    out = np.array(out, dtype=int)
    if not ((out[:, 0] == 0) & (out[:, 1] == 0) & (out[:, 2] == 0)).any():                # the point (0, 0, 0) is always in
        out = np.vstack([[[0, 0, 0]], out])
    return out


def poisson_gap(grid: Tuple[int, int, int], fraction: float, seed: int = 0, tol: float = 0.01) -> np.ndarray:
    """(n, 3) int array of complex-point indices (dimension 0 = acqu2s, 1 = acqu3s, 2 = acqu4s), sorted with dimension 2 slowest and dimension 0 fastest (the order of ``ser``
    rows), n within ``tol`` (relative) of ``fraction`` x the grid. (0, 0, 0) is always in."""
    if not 0 < fraction <= 1:
        raise ValueError("the fraction must be in (0, 1]")
    total = int(np.prod(grid))
    if fraction >= 1:
        return np.array([(a, b, c) for c in range(grid[2]) for b in range(grid[1]) for a in range(grid[0])], dtype=int)
    target = fraction * total
    lo, hi = 0.0, 4.0 / fraction
    best = None
    for _ in range(40):
        lam = 0.5 * (lo + hi)
        s = _gaps_once(grid, lam, seed)
        best = s
        n = len(s)
        if abs(n - target) <= tol * target:
            break
        if n > target:
            lo = lam
        else:
            hi = lam
    return best
