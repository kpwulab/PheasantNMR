"""CLIP (Contrast and Local-Intensity Picking): automatic peak picking of a processed 2D / 3D spectrum: noise from the quietest regions, local maxima above a threshold in times the noise, parabola-refined
positions, merging of maxima that are one peak, and a contrast test that throws out the ridges of t1 noise and the wiggles of strong peaks.

The ideas follow iPick (Lee group, University of Colorado Denver, BSD 2-Clause; github.com/pokynmr/ipick: median noise, local maxima in a window, a minimum
distance and a drop factor for merging, S/N and a reliability of every peak); the code is Pheasant NMR's own. Positions are in ppm in the order of the axes of the data.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter, median_filter

MAD = 0.6745                      # median absolute deviation of a Gaussian: sigma = MAD / 0.6745


def noise_estimate(data: np.ndarray, block=None, quantile=0.25) -> dict:
    """Thermal noise of the spectrum from its quietest regions: the spectrum is cut into blocks, the noise of each block is its median absolute deviation / 0.6745,
    and the noise of the spectrum is a low quantile of those (a block that holds a peak, a ridge or the water has a larger value and is not counted). Also the
    plain median absolute deviation of the whole spectrum, which is larger when there is much signal."""
    d = np.asarray(data)
    if not np.issubdtype(d.dtype, np.floating):
        d = d.astype(np.float32)
    if block is None:
        block = tuple(max(8, n // 24) for n in d.shape)
    sig = []
    for corner in np.ndindex(*[max(1, n // b) for n, b in zip(d.shape, block)]):
        sl = tuple(slice(c * b, (c + 1) * b) for c, b in zip(corner, block))
        x = d[sl].ravel().astype(np.float64)
        if x.size > 8:
            sig.append(np.median(np.abs(x - np.median(x))) / MAD)
    step = max(1, int(round((d.size / 4e6) ** (1.0 / d.ndim))))                 # a big cube: the plain MAD from a thinned copy
    t = d[(slice(None, None, step),) * d.ndim].astype(np.float64)
    glob = float(np.median(np.abs(t - np.median(t))) / MAD)
    sig = np.array([s for s in sig if s > 0]) if sig else np.array([glob])
    quiet = float(np.quantile(sig, quantile))
    return dict(sigma=quiet, sigma_global=glob, blocks=int(len(sig)), quantile=quantile)


def _parabola(a, b, c):
    """Offset (-0.5 ... 0.5 points) and height of the maximum of the parabola through three equidistant values."""
    den = a - 2 * b + c
    if den == 0:
        return 0.0, b
    off = 0.5 * (a - c) / den
    if abs(off) > 0.5:
        return 0.0, b
    return float(off), float(b - 0.25 * (a - c) * off)


def pick(data: np.ndarray, axes=None, mult=6.0, sign=0, window=1, min_sep=1, drop=0.8, contrast=10.0, noise=None, max_peaks=5000) -> dict:
    """Peaks of an N-D array (``axes``: the Axis of every dimension, for the ppm of the positions; else the positions are in points).

    ``mult`` threshold in times the noise; ``sign`` 1 / -1 / 0 (both); ``window`` half width (points) of the neighbourhood a maximum must be the largest of;
    ``min_sep`` maxima closer than this (points, in every dimension) are one peak; ``drop`` two maxima whose valley is higher than ``drop`` x the lower of the two
    are one peak; ``contrast``: the peak must stand this many times above the median of its own rows and columns (0 = no test): a t1-noise ridge or the
    foot of a strong peak raises the whole line and fails it. Returns dict(peaks=[...], noise=...) with peaks sorted by height."""
    d = np.asarray(data)
    if not np.issubdtype(d.dtype, np.floating):
        d = d.astype(np.float32)
    if d.ndim >= 3:                                                      # a cube: the absolute values, the maximum filter and the masks are copies of it
        from .memguard import check
        check(int(3.6 * d.nbytes), "Picking the peaks of this cube (%.0f MB)" % (d.nbytes / 2 ** 20))
    ns = noise or noise_estimate(d)
    sigma = ns["sigma"]
    a = np.abs(d)
    ok = a >= mult * sigma
    if sign == 1:
        ok &= d > 0
    elif sign == -1:
        ok &= d < 0
    mx = maximum_filter(a, size=2 * window + 1, mode="nearest")
    cand = np.argwhere(ok & (a >= mx))
    order = np.argsort(-a[tuple(cand.T)]) if len(cand) else []
    cand = cand[order][: max_peaks * 4]
    # line backgrounds for the contrast test: the median |value| of the row / column of every dimension through the point
    if d.ndim <= 2:
        lines = [np.median(a, axis=tuple(j for j in range(d.ndim) if j != i)) if d.ndim > 1 else None for i in range(d.ndim)]
    else:                                                                # a cube: the median of every plane (a median over two axes of the whole cube would copy it)
        lines = [np.array([np.median(np.take(a, k, axis=i)) for k in range(d.shape[i])]) for i in range(d.ndim)]
    kept, grid = [], {}
    reach = 3 * min_sep + window + 2                                  # farther than this two maxima are never one peak
    for c in cand:
        h = a[tuple(c)]
        cell = tuple(int(x) // reach for x in c)
        merged = False
        for off in np.ndindex(*(3,) * d.ndim):
            for k in grid.get(tuple(cx + o - 1 for cx, o in zip(cell, off)), ()):
                dist = np.abs(c - k["idx"])
                if np.all(dist <= min_sep):
                    merged = True
                    break
                if np.all(dist <= reach):                                # a valley that does not drop far enough: the same peak
                    n = int(dist.max()) + 1
                    pts = np.round(np.linspace(c, k["idx"], n + 1)).astype(int)
                    if min(a[tuple(q)] for q in pts) >= drop * min(h, k["h"]):
                        merged = True
                        break
            if merged:
                break
        if merged:
            continue
        k = dict(idx=c, h=float(h))
        kept.append(k)
        grid.setdefault(cell, []).append(k)
        if len(kept) >= max_peaks:
            break
    peaks = []
    for k in kept:
        c = k["idx"]
        pos, val = [], float(d[tuple(c)])
        for i in range(d.ndim):
            lo, hi = list(c), list(c)
            lo[i] = max(c[i] - 1, 0)
            hi[i] = min(c[i] + 1, d.shape[i] - 1)
            off, v = _parabola(a[tuple(lo)], a[tuple(c)], a[tuple(hi)])
            pos.append(float(c[i]) + off)
            if i == 0:
                height = v
        height = float(np.sign(val) * (height if d.ndim else 1))
        # contrast: the height over the median |value| of the lines through the peak (at least the noise)
        base = max([float(lines[i][c[i]]) for i in range(d.ndim)] + [sigma]) if d.ndim > 1 else sigma
        if d.ndim > 2:                                                   # a cube: also the median along each line through the peak (a t1-noise ridge is a line, the median of a plane does not see it)
            for i in range(d.ndim):
                sl = list(c)
                sl[i] = slice(None)
                base = max(base, float(np.median(a[tuple(sl)])))
        local = abs(height) / base
        if contrast and local < contrast:
            continue
        # widths at half height along every dimension (points), for the reliability and the sanity of the shape
        wid = []
        for i in range(d.ndim):
            half = 0.5 * abs(val)
            n = 0
            for step in (-1, 1):
                p = list(c)
                while True:
                    p[i] += step
                    if p[i] < 0 or p[i] >= d.shape[i] or a[tuple(p)] < half:
                        break
                    n += 1
            wid.append(n + 1)
        ppm = pos if axes is None else [float(ax.hi_ppm - p * ax.dppm) for ax, p in zip(axes, pos)]
        peaks.append(dict(pos=ppm, index=[float(p) for p in pos], height=height, snr=abs(height) / sigma, contrast=local, width_pts=wid))
    peaks.sort(key=lambda q: -abs(q["height"]))
    return dict(peaks=peaks, noise=ns, mult=mult)
