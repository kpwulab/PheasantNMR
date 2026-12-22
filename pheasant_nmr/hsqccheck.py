"""Check whether a processed 3D cube agrees with the 2D HSQC of its project.

The H-X plane of the cube (largest value along its third axis; X = 15N when the cube has a 15N axis, else its 13C axis that is not the indirect 1H) is picked and compared with the
saved peak table of a 2D HSQC of the same kind, twice: as the cube is, and with X mirrored about the middle of its window (what a wrong REV / quadrature sign gives; the mirror
centre of a Bruker indirect axis is the carrier). A small offset is allowed (grid +-1.5 ppm X, +-0.05 ppm 1H, then the median of the matches); 13C peaks of the HSQC are folded into
the window of the cube. The share of HSQC peaks with a cube peak within 0.035 ppm 1H and 0.3 ppm 15N / 0.4 ppm 13C decides: ``ok`` (as is, clearly better than mirrored),
``mirrored`` (mirrored clearly better), ``poor`` (neither matches: referencing, another sample, or the wrong HSQC), ``unknown`` (no HSQC peak table, or too few peaks).
Nothing here changes the cube: ``flip_axis`` returns the mirrored cube (the same as REV after the transform) for a caller that decides to use it.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

TOL_H, TOL_N, TOL_C = 0.035, 0.3, 0.4


def _axes(cube):
    """(index of the hetero axis X, label) of a cube whose last axis is the directly detected 1H; None if there is no 15N / 13C axis."""
    labels = [a.label for a in cube.axes]
    if "15N" in labels[:-1]:
        return labels.index("15N"), "15N"
    for i, l in enumerate(labels[:-1]):
        if l == "13C":
            return i, "13C"
    return None


def find_reference(project: str, nucleus: str, exclude: str = "") -> Optional[tuple]:
    """The 2D HSQC peak table of the project for ``nucleus`` (15N or 13C) with the most peaks: (job, ppm array [n, 2] as (1H, X)); None if there is none."""
    from . import peaktable
    best = None
    if not project or not os.path.isdir(project):
        return None
    for job in sorted(os.listdir(project)):
        d = os.path.join(project, job)
        if job == exclude or not os.path.isdir(d) or not os.path.exists(os.path.join(d, "acqus")):
            continue
        try:
            t = peaktable.load(d)
        except Exception:
            continue
        if not t or len(t.get("dims", [])) != 2 or not t.get("peaks"):
            continue
        ax = [x.get("axis") for x in t["dims"]]
        if ax != ["1H", nucleus]:
            continue
        P = np.array([[q["pos"][0]["ppm"], q["pos"][1]["ppm"]] for q in t["peaks"]], float)
        if best is None or len(P) > len(best[1]):
            best = (job, P)
    return best


def plane_peaks(cube, xi: int, top: int = 400):
    """Local maxima of the H-X plane (|value| largest along the third axis): array [n, 2] of (1H ppm, X ppm), strongest first."""
    from scipy.ndimage import maximum_filter
    c = np.abs(np.asarray(cube.data, np.float32))
    other = [i for i in range(3) if i not in (xi, 2)][0]
    plane = c.max(axis=other)                                         # axes (X, 1H): X comes before the direct 1H in every cube
    noise = 1.4826 * float(np.median(np.abs(plane - np.median(plane))))
    loc = (plane == maximum_filter(plane, size=3)) & (plane > max(8 * noise, 1e-30))
    ii, jj = np.nonzero(loc)
    if not len(ii):
        return np.zeros((0, 2))
    o = np.argsort(plane[ii, jj])[::-1][:top]
    ax_x, ax_h = cube.axes[xi], cube.axes[2]
    return np.c_[ax_h.hi_ppm - jj[o] * ax_h.dppm, ax_x.hi_ppm - ii[o] * ax_x.dppm]


def _count(ref, pk, tx):
    from scipy.spatial import cKDTree
    if not len(pk) or not len(ref):
        return 0, np.zeros((0, 2))
    t = cKDTree(np.c_[pk[:, 0] / TOL_H, pk[:, 1] / tx]); d, k = t.query(np.c_[ref[:, 0] / TOL_H, ref[:, 1] / tx]); ok = d <= 1
    return int(ok.sum()), (pk[k[ok]] - ref[ok])


def _best(ref, pk, tx):
    """largest number of matched HSQC peaks over a grid of offsets (1H, X), refined by the median of the matches; returns (n, dH, dX)"""
    best = (-1, 0.0, 0.0)
    for dx in np.arange(-1.5, 1.5001, 0.1):
        for dh in np.arange(-0.05, 0.0501, 0.01):
            n, _ = _count(ref + [dh, dx], pk, tx)
            if n > best[0]:
                best = (n, dh, dx)
    n, dh, dx = best
    for _ in range(2):
        n, dev = _count(ref + [dh, dx], pk, tx)
        if len(dev) >= 5:
            dh += float(np.median(dev[:, 0])); dx += float(np.median(dev[:, 1]))
    n, _ = _count(ref + [dh, dx], pk, tx)
    return n, dh, dx


def check(cube, project: str, job: str = "") -> dict:
    """Compare the cube with the HSQC of its project (see the module text). Returns dict(level, nucleus, reference job, matched as is / mirrored, offsets, text)."""
    a = _axes(cube)
    if a is None:
        return dict(level="unknown", text="the cube has no 15N or 13C axis next to the detected 1H: no HSQC to compare with")
    xi, nuc = a
    ref = find_reference(project, nuc, exclude=job)
    if ref is None:
        return dict(level="unknown", nucleus=nuc, text="no saved %s-HSQC peak table in this project: the orientation of the %s axis was not checked against an HSQC" % (nuc, nuc))
    rjob, R = ref
    ax = cube.axes[xi]; lo = ax.hi_ppm - (ax.n - 1) * ax.dppm; hi = ax.hi_ppm; sw = ax.n * ax.dppm
    Rf = R.copy()
    if nuc == "13C":                                                  # HSQC 13C peaks folded into the window of the cube
        Rf[:, 1] = lo + np.mod(Rf[:, 1] - lo, sw)
    inwin = (Rf[:, 1] >= lo - 0.5) & (Rf[:, 1] <= hi + 0.5)
    Rf = Rf[inwin]
    pk = plane_peaks(cube, xi, top=max(150, 3 * len(Rf)))
    if len(Rf) < 8 or len(pk) < 8:
        return dict(level="unknown", nucleus=nuc, reference=rjob, text="too few peaks to compare with the %s-HSQC (job %s): %d HSQC peaks in the window, %d peaks in the cube plane" % (nuc, rjob, len(Rf), len(pk)))
    tx = TOL_N if nuc == "15N" else TOL_C
    n0, dh0, dx0 = _best(Rf, pk, tx)
    pm = pk.copy(); pm[:, 1] = hi + lo - pm[:, 1]                     # the cube mirrored in X
    n1, dh1, dx1 = _best(Rf, pm, tx)
    f0, f1 = n0 / len(Rf), n1 / len(Rf)
    if f0 >= 0.4 and f0 >= 1.5 * f1:
        level = "ok"; text = "the %s axis agrees with the %s-HSQC (job %s): %d of %d HSQC peaks found in the cube plane (mirrored: %d)" % (nuc, nuc, rjob, n0, len(Rf), n1)
    elif f1 >= 0.3 and f1 >= 1.5 * f0:
        level = "mirrored"; text = "the %s axis is MIRRORED against the %s-HSQC (job %s): %d of %d HSQC peaks match when the axis is reversed, %d as it is" % (nuc, nuc, rjob, n1, len(Rf), n0)
    else:
        level = "poor"; text = "the cube plane does not match the %s-HSQC (job %s) in either orientation (%d / %d of %d HSQC peaks): check the referencing, the sample, or the HSQC" % (nuc, rjob, n0, n1, len(Rf))
    return dict(level=level, nucleus=nuc, axis=xi, reference=rjob, n_ref=int(len(Rf)), matched_as_is=n0, matched_mirrored=n1, offset_as_is=[round(dh0, 4), round(dx0, 3)],
                offset_mirrored=[round(dh1, 4), round(dx1, 3)], text=text)


def flip_axis(cube, axis: int):
    """The cube with ``axis`` reversed (the same as REV after the transform: the points are reversed, the ppm axis is kept)."""
    from .core import Spectrum
    return Spectrum(np.ascontiguousarray(np.flip(np.asarray(cube.data), axis=axis)), [a.copy() for a in cube.axes], dict(cube.meta))
