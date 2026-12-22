"""The Ramachandran reference of the Structure page: contour lines of the favored (98 %) and allowed (99.95 %) regions of the six residue classes, from ifacekit's own reference
(``pheasant_nmr/assets/rama_ifacekit.npz``, see its README: PDB entries, X-ray, <= 1.8 A, R-free <= 0.23, kernel density on a 2 degree grid; not the MolProbity tables).

The contours are found by marching squares on the periodic grid (padded by 10 cells on every side, so a line that crosses +-180 degrees continues on the other side) and returned as
short segments ``[phi1, psi1, phi2, psi2]``; the page draws them clipped to the plot.
"""
from __future__ import annotations

import os

import numpy as np

CLASSES = ("general", "glycine", "cispro", "transpro", "prepro", "ileval")
LABEL = {"general": "General", "glycine": "Glycine", "cispro": "cis-Pro", "transpro": "trans-Pro", "prepro": "Pre-Pro", "ileval": "Ile / Val"}
PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "rama_ifacekit.npz")
STEP = 2.0                      # degrees per grid cell; cell i is centred at -179 + 2 i
PAD = 10
_cache = {}


def segments(grid, level, pad=PAD):
    """Marching squares of a periodic 2D ``grid`` (indexed [phi, psi]) at ``level``: a list of [phi1, psi1, phi2, psi2] in degrees (the padded area is included)."""
    g = np.pad(np.asarray(grid, float), pad, mode="wrap")
    n0, n1 = g.shape
    a, b, c, d = g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:]          # corners (i, j), (i+1, j), (i+1, j+1), (i, j+1)
    case = (a >= level).astype(int) | ((b >= level) << 1) | ((c >= level) << 2) | ((d >= level) << 3)
    out = []
    px = lambda i: -179.0 + STEP * (i - pad)

    def cut(v0, v1):                                                      # where the level lies between two corners (0 .. 1)
        return (level - v0) / (v1 - v0) if v1 != v0 else 0.5
    for i, j in zip(*np.nonzero((case > 0) & (case < 15))):
        va, vb, vc, vd = a[i, j], b[i, j], c[i, j], d[i, j]
        x0, y0 = px(i), px(j)
        e = {"B": (x0 + STEP * cut(va, vb), y0), "R": (x0 + STEP, y0 + STEP * cut(vb, vc)), "T": (x0 + STEP * cut(vd, vc), y0 + STEP), "L": (x0, y0 + STEP * cut(va, vd))}
        k = int(case[i, j])
        pairs = {1: ["LB"], 2: ["BR"], 3: ["LR"], 4: ["RT"], 6: ["BT"], 7: ["LT"], 8: ["TL"], 9: ["TB"], 11: ["TR"], 12: ["RL"], 13: ["RB"], 14: ["BL"]}.get(k)
        if pairs is None:                                                  # the two saddles (5, 10): decided by the value at the centre of the cell
            centre = (va + vb + vc + vd) / 4.0
            if k == 5:
                pairs = ["LT", "BR"] if centre >= level else ["LB", "RT"]
            else:
                pairs = ["LB", "TR"] if centre >= level else ["LT", "BR"]
        for p in pairs:
            (x1, y1), (x2, y2) = e[p[0]], e[p[1]]
            out.append([round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)])
    return out


def reference():
    """dict(source, classes={name: dict(label, n, fav=[segments], alw=[segments])}); computed once."""
    if "ref" not in _cache:
        z = np.load(PATH)
        cl = {}
        for k in CLASSES:
            g = z[k].astype(float)
            cl[k] = dict(label=LABEL[k], n=int(z[k + "_n"]), fav=segments(g, float(z[k + "_fav"])), alw=segments(g, float(z[k + "_alw"])))
        _cache["ref"] = dict(source="ifacekit reference: %d PDB entries (X-ray, <= 1.8 A, R-free <= %g), kernel density sigma %g degrees; favored = 98 %%, allowed = 99.95 %% of the reference residues of the class" % (
            int(z["n_entries"]), float(z["rfree"]), float(z["sigma"])), classes=cl)
    return _cache["ref"]


def density(cls, phi, psi):
    """The reference density (peak = 1) of a class at (phi, psi) by bilinear interpolation on the periodic grid, with its favored and allowed levels: (density, fav, alw)."""
    z = np.load(PATH)
    g = z[cls].astype(float)
    u, v = ((phi + 179.0) / STEP) % 180, ((psi + 179.0) / STEP) % 180
    i0, j0 = int(u) % 180, int(v) % 180
    i1, j1 = (i0 + 1) % 180, (j0 + 1) % 180
    fu, fv = u - int(u), v - int(v)
    d = g[i0, j0] * (1 - fu) * (1 - fv) + g[i1, j0] * fu * (1 - fv) + g[i0, j1] * (1 - fu) * fv + g[i1, j1] * fu * fv
    return float(d), float(z[cls + "_fav"]), float(z[cls + "_alw"])
