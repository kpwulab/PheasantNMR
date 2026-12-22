"""Strips of processed 3D cubes: a narrow window of one dimension and a long range of another, cut at one position of the third.

A strip is a 2D plane ``cube[fixed = at]`` restricted to ``x`` (the narrow dimension, e.g. 1H of an amide) and ``y`` (the long one, e.g. 13C). The position
``at`` is a ppm value of the processed (calibrated) axis; the plane nearest to it is cut and its real ppm is returned next to the asked one, so nothing is
moved to make a strip look aligned. Which axis is which is chosen by the caller (see ``default_roles`` for a start taken from the nuclei of the cube).
"""
from __future__ import annotations

import os
import struct
import threading

import numpy as np

from . import paths
from .ucsf import read_ucsf

_LOCK = threading.Lock()
_CACHE = []                  # [(key, cube, stats)], the newest last
_KEEP = 3                    # at most this many cubes (100-350 MB each) stay in memory, and not more than memguard.cache_bytes() together


def header(path):
    """Axes of a UCSF file without reading the data: dict(label, n, hi, dppm, obs) per axis (file order)."""
    with open(path, "rb") as fh:
        raw = fh.read(180 + 128 * 4)
    if raw[:8] != b"UCSF NMR":
        raise ValueError("not a UCSF file")
    nd = raw[10]
    out = []
    for i in range(nd):
        nuc, _, n, size, bsize, obs, sw, center = struct.unpack(">6s h 3I 3f", raw[180 + 128 * i:180 + 128 * i + 32])
        dppm = sw / obs / n
        out.append(dict(label=nuc.rstrip(b"\0").decode(), n=int(n), hi=center + dppm * n / 2.0, dppm=dppm, obs=float(obs)))
    return out


def default_roles(axes):
    """Roles from the nuclei, never from the experiment name: ``x`` = the direct (last) axis, ``fix`` = the first other axis that is not 1H, if
    there is one with 15N it comes first; ``y`` = what remains. Returns indices in file order (F1, F2, F3 = 0, 1, 2)."""
    n = len(axes)
    x = n - 1
    others = [i for i in range(n) if i != x]
    cand = [i for i in others if axes[i]["label"] == "15N"] or [i for i in others if axes[i]["label"] != "1H"] or others
    fix = cand[0] if axes[cand[0]]["label"] == "13C" else cand[-1]        # usually F2; the 13C of an HCCH-TOCSY (13C, 13C) is sliced at F1. The user can always choose
    y = next(i for i in others if i != fix)
    return dict(x=x, fix=fix, y=y)


def _stats(cube):
    d = cube.data
    return dict(noise=float(np.median(np.abs(d[:, :, ::4])) / 0.6745), max=float(d.max()), min=float(d.min()))


def get_cube(key, loader):
    """The cube for ``key`` (path, mtime) from the cache or ``loader()``; returns (cube, stats)."""
    with _LOCK:
        for k, c, s in _CACHE:
            if k == key:
                return c, s
        cube = loader()
        st = _stats(cube)
        _CACHE.append((key, cube, st))
        del _CACHE[:-_KEEP]
        from .memguard import cache_bytes
        while len(_CACHE) > 1 and sum(c.data.nbytes for _, c, _ in _CACHE) > cache_bytes():          # a small computer keeps one cube
            del _CACHE[0]
        return cube, st


def load_saved(path):
    st = os.stat(path)
    return get_cube((path, st.st_mtime_ns, st.st_size), lambda: read_ucsf(path))


def forget():
    with _LOCK:
        del _CACHE[:]


def index_of(ax, ppm):
    return int(round((ax.hi_ppm - ppm) / ax.dppm))


def strip(cube, fix, at, x, xr, y, yr):
    """dict(data (ny, nx) float32, x/y: start ppm, step, n, ...). ``xr`` and ``yr`` are (ppm, ppm) or None for the whole axis."""
    if len({fix, x, y}) != 3:
        raise ValueError("the three roles need three different axes")
    A = cube.axes

    def window(i, r):
        ax = A[i]
        n = cube.data.shape[i]
        if r is None:
            a, b = 0, n - 1
        else:
            a, b = sorted((index_of(ax, r[0]), index_of(ax, r[1])))
            a, b = max(0, a), min(n - 1, b)
        if b < a:
            raise ValueError(f"{ax.label} range is outside the spectrum")
        return a, b
    k = index_of(A[fix], at)
    outside = not 0 <= k < cube.data.shape[fix]
    k = min(max(k, 0), cube.data.shape[fix] - 1)
    x0, x1 = window(x, xr)
    y0, y1 = window(y, yr)
    sl = [slice(None)] * 3
    sl[fix], sl[x], sl[y] = k, slice(x0, x1 + 1), slice(y0, y1 + 1)
    plane = cube.data[tuple(sl)]                        # axes of the plane in file order of the two left over
    if x < y:
        plane = plane.T                                  # (ny, nx)
    plane = np.ascontiguousarray(plane, dtype=np.float32)
    ax = lambda i, a: dict(label=A[i].label, ppm0=float(A[i].hi_ppm - a * A[i].dppm), dppm=float(A[i].dppm), n=int(plane.shape[1 if i == x else 0]), index0=int(a))
    return dict(data=plane, fix=dict(label=A[fix].label, asked=float(at), actual=float(A[fix].hi_ppm - k * A[fix].dppm), index=int(k), dppm=float(A[fix].dppm), outside=bool(outside)),
                x=ax(x, x0), y=ax(y, y0))
