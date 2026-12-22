"""The 3D cube for the browser: a reduced copy of the processed cube (and of a part of it) for the isosurface view.

The spectrum itself is never changed: the browser gets a *preview* with fewer points along each axis. A block of points is replaced by its value of largest
magnitude (sign kept), so that a narrow peak does not disappear and its height stays (an average would lower it). The precise peak positions, the strips and
the 2D planes use the processed cube as it is.
"""
from __future__ import annotations

import numpy as np


def choose_factors(shape, max_voxels):
    """Reduction factor (1, 2, ...) along each axis so that the reduced volume has at most ``max_voxels`` points; the longest axis is reduced first."""
    f = [1, 1, 1]
    n = [int(s) for s in shape]
    size = lambda: int(np.prod([-(-n[i] // f[i]) for i in range(3)]))
    while size() > max(1, int(max_voxels)):
        i = int(np.argmax([-(-n[k] // f[k]) for k in range(3)]))
        f[i] += 1
    return f


def reduce_extreme(a: np.ndarray, f: int, axis: int) -> np.ndarray:
    """``a`` with every block of ``f`` points along ``axis`` replaced by its value of largest magnitude (the last, shorter block is padded with zeros)."""
    if f <= 1:
        return a
    n = a.shape[axis]
    m = -(-n // f)
    if m * f != n:
        pad = [(0, 0)] * a.ndim
        pad[axis] = (0, m * f - n)
        a = np.pad(a, pad)
    b = a.reshape(a.shape[:axis] + (m, f) + a.shape[axis + 1:])
    idx = np.argmax(np.abs(b), axis=axis + 1)
    return np.take_along_axis(b, np.expand_dims(idx, axis + 1), axis=axis + 1).squeeze(axis + 1)


def ppm_range_to_index(axis, hi_ppm, lo_ppm, n):
    """Index range (start, stop) of the points of ``axis`` between two shifts (either order); None for a side means the edge of the axis."""
    top, dppm = float(axis.hi_ppm), float(axis.dppm)
    i = []
    for p in (hi_ppm, lo_ppm):
        i.append(None if p is None else (top - float(p)) / dppm)
    if i[0] is not None and i[1] is not None:
        lo_i, hi_i = sorted(i)
        a, b = int(np.ceil(lo_i - 1e-9)), int(np.floor(hi_i + 1e-9)) + 1
    elif i[0] is not None:
        a, b = int(np.ceil(i[0] - 1e-9)), n
    elif i[1] is not None:
        a, b = 0, int(np.floor(i[1] + 1e-9)) + 1
    else:
        a, b = 0, n
    a, b = max(0, min(n - 1, a)), max(1, min(n, b))
    if b <= a:
        b = min(n, a + 1)
    return a, b


def reduced_volume(cube, regions=(None, None, None), max_voxels=2_000_000):
    """The preview of ``cube`` (a ``Spectrum`` with three axes): ``regions`` = per axis ``(hi_ppm, lo_ppm)`` or None for all of it.
    Returns (array float32 C order, meta dict): ``meta`` has the shape, the factors, the first original index and the number of original points of every axis,
    and for every axis the shift of the first reduced point (``hi``) and the shift step between two reduced points (``dppm``)."""
    n = cube.data.shape
    rng = []
    for k in range(3):
        r = regions[k] if regions and regions[k] else (None, None)
        rng.append(ppm_range_to_index(cube.axes[k], r[0], r[1], n[k]))
    sel = tuple(slice(a, b) for a, b in rng)
    sub = cube.data[sel]
    f = choose_factors(sub.shape, max_voxels)
    out = sub
    order = sorted(range(3), key=lambda k: -sub.shape[k])
    for k in order:                       # the longest axis first: the biggest temporary is the first one
        out = reduce_extreme(out, f[k], k)
    out = np.ascontiguousarray(out, dtype=np.float32)
    axes = []
    for k in range(3):
        ax = cube.axes[k]
        start = rng[k][0]
        centre = start + (f[k] - 1) / 2.0
        axes.append(dict(label=ax.label, obs=float(ax.obs_mhz), n_full=int(n[k]), start=int(start), count=int(rng[k][1] - rng[k][0]), factor=int(f[k]),
                         hi=float(ax.hi_ppm) - centre * float(ax.dppm), dppm=float(ax.dppm) * f[k], full_hi=float(ax.hi_ppm), full_dppm=float(ax.dppm)))
    meta = dict(shape=[int(s) for s in out.shape], factors=[int(x) for x in f], axes=axes, reduced=any(x > 1 for x in f), voxels=int(out.size),
                max=float(out.max()) if out.size else 0.0, min=float(out.min()) if out.size else 0.0)
    return out, meta
