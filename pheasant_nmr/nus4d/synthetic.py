"""Synthetic 4D data with a known peak list, in the declared quadrature convention.

Peaks: a direct dimension (1H, dimension 'd') and three indirect dimensions. Frequencies are in radians per point (the spectrum width is 2 pi), decay rates per point.
The time domain of the 8 components of a sampled point (a, b, c) is
    A[qa, qb, qc](t1) = amp * exp(i phi1) * exp((i w1 - r1) t1) * exp(-(r2 ta + r3 tb + r4 tc)) * f_qa(w2 ta + phi2) * f_qb(w3 tb + phi3) * f_qc(w4 tc + phi4)
with f_0 = cos, f_1 = sin, ta = a + off0, tb = b + off1, tc = c + off2 (``offsets`` = 0 or 0.5: the time of the first point, UNVERIFIED for real data).
The rows of ``ser`` are made from these components with ``hypercomplex.components_to_rows`` (States-TPPI signs, echo-antiecho, the quadrature order), so the
reading side is tested against an independent description of the signal, but ONE convention is behind both; only a real experiment can confirm the convention itself.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

import numpy as np

from . import hypercomplex as H


@dataclass
class Peak4D:
    freq: Tuple[float, float, float, float]                                  # w1 (direct), w2, w3, w4: radians per point
    decay: Tuple[float, float, float, float] = (0.05, 0.05, 0.05, 0.05)      # r1 ... r4 per point
    amp: float = 1.0
    phase: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)         # phi1 ... phi4, radians


def random_peaks(k: int, seed: int = 0, dynamic_range: float = 1000.0, decay: Tuple[float, float] = (0.03, 0.08), wmax: float = 2.8) -> List[Peak4D]:
    """k peaks, log-uniform amplitudes from 1 to ``dynamic_range`` (a weak peak and a strong one are always among them), frequencies away from the edge of the spectrum."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(k):
        amp = dynamic_range ** rng.uniform(0, 1)
        if i == 0:
            amp = 1.0
        if i == 1:
            amp = dynamic_range
        out.append(Peak4D(tuple(rng.uniform(-wmax, wmax, 4)), tuple(rng.uniform(*decay, 4)), float(amp), (0.0, 0.0, 0.0, 0.0)))
    return out


def weak_next_to_strong(base: Peak4D, offset_points: Sequence[float], grid_n: Sequence[int], ratio: float = 1 / 300.0) -> Peak4D:
    """A peak ``ratio`` times as strong as ``base`` whose frequencies are ``offset_points`` (in points of the frequency grid ``grid_n``, 4 values) away from it."""
    w = tuple(base.freq[i] + 2 * np.pi * offset_points[i] / grid_n[i] for i in range(4))
    return Peak4D(w, base.decay, base.amp * ratio, base.phase)


def components(peaks: Sequence[Peak4D], index: np.ndarray, nx: int, offsets: Sequence[float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    """The 8 components of the sampled points ``index`` (n, 3): (n, 2, 2, 2, nx) complex direct FIDs."""
    index = np.asarray(index)
    n = len(index)
    t1 = np.arange(nx)
    out = np.zeros((n, 2, 2, 2, nx), complex)
    ta = index[:, 0] + offsets[0]
    tb = index[:, 1] + offsets[1]
    tc = index[:, 2] + offsets[2]
    for p in peaks:
        w1, w2, w3, w4 = p.freq
        r1, r2, r3, r4 = p.decay
        p1, p2, p3, p4 = p.phase
        direct = p.amp * np.exp(1j * p1) * np.exp((1j * w1 - r1) * t1)                        # (nx)
        env = np.exp(-(r2 * ta + r3 * tb + r4 * tc))
        fa = np.stack([np.cos(w2 * ta + p2), np.sin(w2 * ta + p2)], axis=1)                   # (n, 2)
        fb = np.stack([np.cos(w3 * tb + p3), np.sin(w3 * tb + p3)], axis=1)
        fc = np.stack([np.cos(w4 * tc + p4), np.sin(w4 * tc + p4)], axis=1)
        mod = env[:, None, None, None] * fa[:, :, None, None] * fb[:, None, :, None] * fc[:, None, None, :]
        out += mod[..., None] * direct
    return out


def make_rows(peaks: Sequence[Peak4D], index: np.ndarray, nx: int, modes: Sequence[int], quad_order: Sequence[int] = H.QUAD_ORDER,
              offsets: Sequence[float] = (0.0, 0.0, 0.0), noise: float = 0.0, seed: int = 0) -> np.ndarray:
    """(8 n, nx) complex rows of ``ser`` for the schedule ``index``, in the declared convention (optionally with complex Gaussian noise of standard deviation ``noise`` per row point)."""
    c = components(peaks, index, nx, offsets)
    rows = H.components_to_rows(c, index, modes, quad_order)
    if noise:
        rng = np.random.default_rng(seed)
        rows = rows + noise * (rng.normal(size=rows.shape) + 1j * rng.normal(size=rows.shape)) / np.sqrt(2)
    return rows


def full_grid_index(grid: Tuple[int, int, int]) -> np.ndarray:
    """all points of the grid in the order of ``ser`` (dimension 2 slowest, dimension 0 fastest)."""
    return np.array([(a, b, c) for c in range(grid[2]) for b in range(grid[1]) for a in range(grid[0])], dtype=int)


def direct_real(rows_components: np.ndarray, zf: int = 1) -> np.ndarray:
    """The direct dimension of components (..., nx) complex: FT (zero filled by ``zf``), the imaginary part deleted (phase 0): (..., nx * zf) real."""
    nx = rows_components.shape[-1]
    return np.fft.fft(rows_components, n=nx * zf, axis=-1).real


def reference_spectrum(peaks: Sequence[Peak4D], grid: Tuple[int, int, int], nx: int, zf: Tuple[int, int, int, int] = (1, 2, 2, 2), modes: Sequence[int] = (H.STATES,) * 3,
                       quad_order: Sequence[int] = H.QUAD_ORDER, offsets: Sequence[float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    """The spectrum of the FULLY sampled data by plain FFT, the 'ground truth' path: REAL (phase 0, absorption mode), shape (nx zf0, g2 zf1, g3 zf2, g4 zf3), direct dimension first.

    The standard sequential processing of hypercomplex data (as NMRPipe does it): rows -> components -> the direct dimension (FT, imaginary part deleted); then, dimension by dimension,
    the (cos, sin) pair makes a complex FID, FT, the imaginary part is deleted. It does not use the four-tensor model of the IST, so it is an independent check of it:
    ``back_projection(...).real`` of the full grid equals this spectrum (a test)."""
    idx = full_grid_index(grid)
    rows = make_rows(peaks, idx, nx, modes, quad_order, offsets)
    r = direct_real(H.rows_to_components(rows, idx, modes, quad_order), zf[0])                    # (n, 2, 2, 2, nx')
    c = np.zeros(tuple(grid) + (2, 2, 2, r.shape[-1]))
    c[idx[:, 0], idx[:, 1], idx[:, 2]] = r
    n2, n3, n4 = grid[0] * zf[1], grid[1] * zf[2], grid[2] * zf[3]
    a = np.fft.fft(c[..., 0, :, :, :] + 1j * c[..., 1, :, :, :], n=n2, axis=0).real                # dimension 0 (acqu2s): (N2, g3, g4, qb, qc, nx')
    a = np.fft.fft(a[..., 0, :, :] + 1j * a[..., 1, :, :], n=n3, axis=1).real                      # dimension 1: (N2, N3, g4, qc, nx')
    a = np.fft.fft(a[..., 0, :] + 1j * a[..., 1, :], n=n4, axis=2).real                            # dimension 2: (N2, N3, N4, nx')
    return np.moveaxis(a, 3, 0)


def peak_positions(peaks: Sequence[Peak4D], shape: Tuple[int, int, int, int]) -> np.ndarray:
    """(K, 4) positions of the peaks in points of a spectrum of ``shape`` (direct first), fractional, wrapped into [0, shape)."""
    w = np.array([p.freq for p in peaks])
    return np.mod(w * np.array(shape) / (2 * np.pi), np.array(shape))


def back_projection(z_sampled: np.ndarray, index: np.ndarray, grid: Tuple[int, int, int], zf: Tuple[int, int, int] = (2, 2, 2)) -> np.ndarray:
    """The first back-projection of the IST (no reconstruction, the measured points on a zero grid), COMPLEX, shape (nx', g2 zf0, g3 zf1, g4 zf2), the direct dimension first.

    X = 1/4 sum_{s3, s4} A^H Z[s3, s4]: the FFT of every tensor puts its line at (f2, s3 f3, s4 f4); the indices of the dimensions with s = -1 are reversed, so that the four agree.
    For the FULLY sampled grid its real part is exactly the plain FFT of ``reference_spectrum`` (a test, to 1e-16)."""
    from . import hypercomplex as _H
    g, _ = _H.scatter_to_grid(z_sampled, index, grid)                                       # (2, 2, g2, g3, g4, nx')
    shape = (grid[0] * zf[0], grid[1] * zf[1], grid[2] * zf[2])
    acc = 0
    for i3, s3 in enumerate((1, -1)):
        for i4, s4 in enumerate((1, -1)):
            x = np.fft.fftn(g[i3, i4], s=shape, axes=(0, 1, 2))
            if s3 == -1:
                x = np.roll(x[:, ::-1], 1, axis=1)
            if s4 == -1:
                x = np.roll(x[:, :, ::-1], 1, axis=2)
            acc = acc + x
    return np.moveaxis(acc / 4, 3, 0)


def zero_filled_spectrum(z_sampled: np.ndarray, index: np.ndarray, grid: Tuple[int, int, int], zf: Tuple[int, int, int] = (2, 2, 2), rescale: bool = True) -> np.ndarray:
    """``back_projection(...).real``: the zero-filled NUS spectrum in the same (real, absorption) form as ``reference_spectrum``. A back-projection of a schedule that holds a
    fraction f of the grid has peaks about f times as high as the full grid: ``rescale`` multiplies by (grid points / sampled points) so that heights can be compared
    (the IST does not need this, its iterations restore the height)."""
    out = back_projection(z_sampled, index, grid, zf).real
    return out * (np.prod(grid) / len(index)) if rescale else out
