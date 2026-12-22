"""Hypercomplex data of three indirect dimensions: from the 8 real rows per sampled point to the 4 complex tensors used by the IST reconstruction.

Dimension 0 is the first indirect dimension (acqu2s, the one that changes fastest in ``ser``), dimension 1 is acqu3s, dimension 2 is acqu4s. For every sampled point the
experiment records 8 FIDs A[qa, qb, qc] with q = 0 (cos) or 1 (sin) per dimension.
  1. ``rows_to_components``: the rows of ``ser`` -> C[qa, qb, qc, ...]. Per dimension: States as recorded; States-TPPI: all rows of every complex point with an odd
     index are negated; echo-antiecho: cos = E + A, sin = i (E - A).
  2. ``to_complex_tensors``: the direct dimension must be real here, so the 8 reals of a point become 4 complex numbers
        U[b, c] = C[0, b, c] + i C[1, b, c];  Z[s3, s4] = sum_{b, c} (s3 i)^b (s4 i)^c U[b, c],  s3, s4 = +1 / -1.
     For the signal exp(i w2 t2) [cos or sin](w3 t3) [cos or sin](w4 t4) this gives Z[s3, s4] = exp(i (w2 t2 + s3 w3 t3 + s4 w4 t4)), the model of the IST:
     Z[s3, s4](t) = sum_f X(f) exp(i (f2 t2 + s3 f3 t3 + s4 f4 t4)).
``QUAD_ORDER`` (which dimension's cos / sin changes fastest among the 8 rows of a point) is a parameter; its default, the TPPI sign rule and the echo-antiecho convention in
dimensions 1 and 2 are not verified against a real 4D NUS ``ser`` (echo-antiecho is accepted only in dimension 0 unless ``ea_dims`` says otherwise).
Every step is covered by tests/test_nus4d_stage2.py.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

STATES, STATES_TPPI, ECHO_ANTIECHO = 4, 5, 6                 # FnMODE of the Bruker parameter files (the values the 3D code uses)
QUAD_ORDER: Tuple[int, int, int] = (0, 1, 2)                  # fastest -> slowest among the 8 rows of a point: dimension 0, then 1, then 2.  UNVERIFIED for a real 4D NUS ser
SUPPORTED_MODES = (STATES, STATES_TPPI, ECHO_ANTIECHO)


def _check(modes: Sequence[int], ea_dims: Sequence[int]) -> None:
    if len(modes) != 3:
        raise ValueError("three FnMODE values are needed (acqu2s, acqu3s, acqu4s)")
    for d, m in enumerate(modes):
        if m not in SUPPORTED_MODES:
            raise NotImplementedError("FnMODE %d in dimension %d: only States (4), States-TPPI (5) and echo-antiecho (6) are supported" % (m, d))
        if m == ECHO_ANTIECHO and d not in ea_dims:
            raise NotImplementedError("echo-antiecho in dimension %d is not accepted (ea_dims = %s): its convention is not verified for that dimension" % (d, tuple(ea_dims)))


def _check_order(quad_order: Sequence[int]) -> Tuple[int, int, int]:
    q = tuple(int(x) for x in quad_order)
    if sorted(q) != [0, 1, 2]:
        raise ValueError("quad_order must be a permutation of (0, 1, 2): the dimensions from the fastest to the slowest quadrature row")
    return q  # type: ignore[return-value]


def tppi_sign(index: np.ndarray, modes: Sequence[int]) -> np.ndarray:
    """(n) float: the product over the dimensions of -1 for an odd complex-point index in a States-TPPI dimension. ``index`` (n, 3) int."""
    index = np.asarray(index)
    s = np.ones(len(index))
    for d, m in enumerate(modes):
        if m == STATES_TPPI:
            s = s * np.where(index[:, d] % 2 == 1, -1.0, 1.0)
    return s


def rows_to_components(rows: np.ndarray, index: np.ndarray, modes: Sequence[int], quad_order: Sequence[int] = QUAD_ORDER,
                       ea_dims: Sequence[int] = (0,)) -> np.ndarray:
    """``rows`` (8 n, nx) of ``ser`` in the order of the schedule (8 consecutive rows per sampled point), ``index`` (n, 3) the complex-point indices of the schedule
    -> ``C`` (n, 2, 2, 2, nx): ``C[s, qa, qb, qc]`` the cos (0) / sin (1) component of the dimensions 0, 1, 2 (States-TPPI signs and echo-antiecho already applied)."""
    modes = tuple(int(m) for m in modes)
    _check(modes, ea_dims)
    q = _check_order(quad_order)
    rows = np.asarray(rows)
    index = np.asarray(index)
    n = len(index)
    if rows.shape[0] != 8 * n:
        raise ValueError("%d rows for %d sampled points: 8 rows per point are expected" % (rows.shape[0], n))
    # the 8 rows of a point are a 2 x 2 x 2 block whose LAST axis is the fastest quadrature: axes (slowest, middle, fastest) = dimensions (q[2], q[1], q[0])
    blk = rows.reshape((n, 2, 2, 2) + rows.shape[1:])
    perm = [0] + [1 + [q[2], q[1], q[0]].index(d) for d in range(3)] + list(range(4, blk.ndim))
    c = np.transpose(blk, perm).astype(complex)                           # (n, qa, qb, qc, nx): axis 1 + d belongs to dimension d
    c = c * tppi_sign(index, modes).reshape((n,) + (1,) * (c.ndim - 1))
    for d, m in enumerate(modes):
        if m == ECHO_ANTIECHO:                                             # rows (echo, antiecho) of the dimension d -> (cos, sin)
            ax = 1 + d
            e, a = np.take(c, 0, axis=ax), np.take(c, 1, axis=ax)
            c = np.stack([e + a, 1j * (e - a)], axis=ax)
    return c


def components_to_rows(c: np.ndarray, index: np.ndarray, modes: Sequence[int], quad_order: Sequence[int] = QUAD_ORDER, ea_dims: Sequence[int] = (0,)) -> np.ndarray:
    """The inverse of ``rows_to_components`` (for the synthetic data and the tests): ``C`` (n, 2, 2, 2, nx) -> ``rows`` (8 n, nx)."""
    modes = tuple(int(m) for m in modes)
    _check(modes, ea_dims)
    q = _check_order(quad_order)
    index = np.asarray(index)
    n = len(index)
    c = np.asarray(c).astype(complex)
    for d, m in enumerate(modes):
        if m == ECHO_ANTIECHO:                                             # (cos, sin) -> (echo, antiecho): E = (cos - i sin) / 2, A = (cos + i sin) / 2
            ax = 1 + d
            cs, sn = np.take(c, 0, axis=ax), np.take(c, 1, axis=ax)
            c = np.stack([(cs - 1j * sn) / 2, (cs + 1j * sn) / 2], axis=ax)
    c = c * tppi_sign(index, modes).reshape((n,) + (1,) * (c.ndim - 1))      # the sign is its own inverse
    perm = [0] + [1 + d for d in (q[2], q[1], q[0])] + list(range(4, c.ndim))
    return np.transpose(c, perm).reshape((8 * n,) + c.shape[4:])


def to_complex_tensors(c: np.ndarray) -> np.ndarray:
    """``C`` (n, 2, 2, 2, ...) REAL (the direct dimension already transformed, phased, imaginary part deleted) -> ``Z`` (n, 2, 2, ...): ``Z[s, i3, i4]`` with i3, i4 = 0 for +1 and 1 for -1."""
    c = np.asarray(c)
    if np.iscomplexobj(c):
        raise ValueError("the components must be real: transform the direct dimension, phase it and delete the imaginary part first (8 real numbers make 4 complex ones)")
    u = c[:, 0] + 1j * c[:, 1]                                              # (n, qb, qc, ...)
    z = np.empty((c.shape[0], 2, 2) + c.shape[4:], complex)
    for i3, s3 in enumerate((1, -1)):
        for i4, s4 in enumerate((1, -1)):
            acc = u[:, 0, 0].copy()
            acc = acc + (s3 * 1j) * u[:, 1, 0] + (s4 * 1j) * u[:, 0, 1] + (s3 * 1j) * (s4 * 1j) * u[:, 1, 1]
            z[:, i3, i4] = acc
    return z


def from_complex_tensors(z: np.ndarray) -> np.ndarray:
    """The inverse of ``to_complex_tensors`` (tests): ``Z`` (n, 2, 2, ...) -> ``C`` real (n, 2, 2, 2, ...) -- exact when ``Z`` came from real components."""
    z = np.asarray(z)
    s = np.array([1.0, -1.0])
    u00 = z.sum(axis=(1, 2)) / 4
    u10 = np.einsum("i,nij...->n...", s, z) / (4j)
    u01 = np.einsum("j,nij...->n...", s, z) / (4j)
    u11 = -np.einsum("i,j,nij...->n...", s, s, z) / 4
    u = np.stack([np.stack([u00, u01], axis=1), np.stack([u10, u11], axis=1)], axis=1)     # u[:, b, c]
    c = np.stack([u.real, u.imag], axis=1)
    return c


def scatter_to_grid(z: np.ndarray, index: np.ndarray, grid: Tuple[int, int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """``Z`` (n, 2, 2, ...) for the sampled points -> the grid ``G`` (2, 2, g2, g3, g4, ...) (zero where nothing was measured) and the mask ``M`` (g2, g3, g4) bool.
    Raises when an index is outside the grid or a point is listed twice (schedule alignment)."""
    index = np.asarray(index)
    g2, g3, g4 = grid
    if index.ndim != 2 or index.shape[1] != 3:
        raise ValueError("the schedule must have 3 indices per sampled point")
    if (index < 0).any() or (index[:, 0] >= g2).any() or (index[:, 1] >= g3).any() or (index[:, 2] >= g4).any():
        raise ValueError("the schedule has points outside the grid %s" % (grid,))
    flat = np.ravel_multi_index(tuple(index.T), grid)
    if len(np.unique(flat)) != len(flat):
        raise ValueError("a point of the schedule is listed twice")
    g = np.zeros((2, 2) + tuple(grid) + z.shape[3:], z.dtype)
    g[:, :, index[:, 0], index[:, 1], index[:, 2]] = np.moveaxis(z, 0, 2)
    m = np.zeros(grid, bool)
    m[index[:, 0], index[:, 1], index[:, 2]] = True
    return g, m
