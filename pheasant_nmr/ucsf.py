"""UCSF (Sparky) writer so spectra open in Sparky / POKY / NMRFAM-Sparky.

Layout: 180-byte file header, one 128-byte header per axis, then big-endian
float32 data in tiles (row-major tiles, row-major inside each tile).
"""
from __future__ import annotations

import os
import struct
import numpy as np

from .core import Spectrum


def _tile_sizes(shape, target_bytes=32768):
    nd = len(shape)
    side = max(int((target_bytes / 4) ** (1.0 / nd)), 1)
    return [min(side, n) if n < side else side for n in shape]


def _best_tile(shape):
    # Sparky default style: tiles of ~32 KB; cap at axis length
    nd = len(shape)
    if nd == 1:
        return [min(shape[0], 8192)]
    if nd == 2:
        return [min(shape[0], 128), min(shape[1], 128)] if shape[0] > 64 and shape[1] > 64 else _tile_sizes(shape)
    return _tile_sizes(shape)


def write_ucsf(path: str, spec: Spectrum, owner: str = "pheasant", comment: str = "",
               order=None):
    """Write a real-valued spectrum as UCSF.

    ``order`` lists the Spectrum dimensions in the order they should appear in
    the file (w1, w2, ...).  Default: reversed, so the last-processed dimension
    comes first and the directly-acquired (e.g. 1H) dimension is last, the
    convention used by Sparky/Poky and ``pipe2ucsf``.
    """
    data = np.asarray(spec.data)
    if np.iscomplexobj(data):
        raise ValueError("write_ucsf needs real data; call di() first")
    nd = data.ndim
    if nd not in (1, 2, 3, 4):
        raise ValueError("UCSF supports 1-4 dimensions here")
    order = list(range(nd))[::-1] if order is None else list(order)
    data = np.ascontiguousarray(np.transpose(data, order))
    axes = [spec.axes[i] for i in order]
    shape = data.shape
    tile = _best_tile(shape)

    axhdrs = b""
    for ax, n, t in zip(axes, shape, tile):
        nuc = (ax.label or "").encode()[:6]
        center_ppm = ax.hi_ppm - ax.dppm * n / 2.0
        sw_hz = ax.dppm * ax.obs_mhz * n
        axhdrs += struct.pack(">6s h 3I 6f 84s", nuc, 0, n, n, t,
                              ax.obs_mhz, sw_hz, center_ppm, 0.0, 0.0, 0.0, b"")
    ntiles = [-(-n // t) for n, t in zip(shape, tile)]
    padded = np.zeros([nt * t for nt, t in zip(ntiles, tile)], dtype=">f4")
    padded[tuple(slice(0, n) for n in shape)] = data.astype(">f4")
    # row-major tiles, row-major inside each tile, for any number of dimensions (the 2D / 3D layouts as before; 4D)
    tiles = padded.reshape([v for nt, t in zip(ntiles, tile) for v in (nt, t)]).transpose(list(range(0, 2 * nd, 2)) + list(range(1, 2 * nd, 2)))
    body = np.ascontiguousarray(tiles).astype(">f4").tobytes()
    total = 180 + len(axhdrs) + len(body)
    if total > 2 ** 31 - 1:                         # the file-size field of the header is a signed 32-bit integer (not read by Sparky / POKY or here): 0 for files over 2 GB (a 4D)
        total = 0
    hdr = struct.pack(">10s 4c 9s 26s 80s 3x l 40s 4x",
                      b"UCSF NMR", bytes([nd]), bytes([1]), bytes([0]), bytes([2]),
                      owner.encode()[:9], b"", comment.encode()[:80], total, b"")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(hdr + axhdrs + body)


def read_ucsf(path: str) -> Spectrum:
    """Read a UCSF file (1-4D) into a real Spectrum; axes and data are in file
    order (w1 slowest ... last = direct)."""
    from .core import Axis
    raw = open(path, "rb").read()
    if raw[:8] != b"UCSF NMR":
        raise ValueError("not a UCSF file")
    nd = raw[10]
    axes, shape, tile = [], [], []
    for i in range(nd):
        o = 180 + 128 * i
        nuc, _, n, size, bsize, obs, sw, center = struct.unpack(">6s h 3I 3f", raw[o:o + 32])
        n = int(n)
        dppm = sw / obs / n
        axes.append(Axis(label=nuc.rstrip(b"\0").decode(), n=n, sw_hz=sw, obs_mhz=obs,
                         car_ppm=center, td=n, domain="freq", hi_ppm=center + dppm * n / 2.0,
                         dppm=dppm))
        shape.append(n)
        tile.append(int(bsize))
    ntiles = [-(-n // t) for n, t in zip(shape, tile)]
    body = np.frombuffer(raw, dtype=">f4", offset=180 + 128 * nd).astype(np.float32)
    padded = [nt * t for nt, t in zip(ntiles, tile)]
    if nd == 1:
        data = body[: shape[0]]
    else:                                                   # tiles back to the array, any number of dimensions (2D / 3D as before)
        inter = [v for k in range(nd) for v in (k, nd + k)]
        data = body[: np.prod(padded)].reshape(ntiles + tile).transpose(inter).reshape(padded)[tuple(slice(0, n) for n in shape)]
    return Spectrum(np.ascontiguousarray(data), axes)
