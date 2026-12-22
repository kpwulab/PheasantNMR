"""Metrics of a reconstruction against a known peak list: recovery, false peaks, position error, intensity error, linearity (weak versus strong)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
from scipy.ndimage import maximum_filter


def _wrap_dist(a: np.ndarray, b: np.ndarray, shape) -> np.ndarray:
    d = np.abs(a - b)
    s = np.array(shape)
    return np.minimum(d, s - d)


def noise_sigma(s: np.ndarray) -> float:
    """robust noise of a spectrum: 1.4826 x the median absolute deviation (a spectrum with many peaks: this is the noise floor, not the peak level)."""
    flat = np.asarray(s, np.float64).ravel()
    return float(1.4826 * np.median(np.abs(flat - np.median(flat))))


@dataclass
class Report:
    n_true: int
    recovered: int
    recovery_rate: float
    false_peaks: int
    position_error_points: np.ndarray               # per recovered peak, in points (max over the dimensions of the wrapped distance, after the nearest-maximum search)
    ratio: np.ndarray                               # recovered height / reference height, per true peak (0 when not found)
    found: np.ndarray                               # bool per true peak
    weak_slope: float = float("nan")
    strong_slope: float = float("nan")
    weak_ratio_median: float = float("nan")
    strong_ratio_median: float = float("nan")
    extra: Dict[str, float] = field(default_factory=dict)

    def summary(self) -> str:
        return ("recovered %d of %d (%.0f %%), false peaks %d, position error median %.2f points, height ratio median %.2f (weak third %.2f, strong third %.2f), "
                "slope weak %.2f strong %.2f" % (self.recovered, self.n_true, 100 * self.recovery_rate, self.false_peaks,
                                                 float(np.median(self.position_error_points)) if len(self.position_error_points) else float("nan"),
                                                 float(np.median(self.ratio[self.found])) if self.found.any() else float("nan"),
                                                 self.weak_ratio_median, self.strong_ratio_median, self.weak_slope, self.strong_slope))


def evaluate(spec: np.ndarray, positions: np.ndarray, true_heights: np.ndarray, tol: float = 1.5, frac: float = 0.5, thr_mult: float = 8.0,
             noise: float | None = None, threshold: float | None = None, ref_spec: np.ndarray | None = None) -> Report:
    """``spec`` a REAL, non-negative spectrum (the magnitude), ``positions`` (K, ndim) the true positions in points (fractional), ``true_heights`` (K) the height each
    peak has in the REFERENCE spectrum (the plain FFT of the fully sampled data, same window and zero fill), ``tol`` the search radius in points,
    ``frac`` the share of the true height that counts as recovered, ``thr_mult`` the false-peak threshold in times the noise (``noise``, by default measured on ``spec``), or ``threshold``, an absolute value that replaces it
    (use it for noise-free synthetic data, where the measured noise is meaningless).

    A true peak is *found* when the largest value within ``tol`` points (wrapped, per dimension) of its position is at least ``frac`` x its true height. A *false peak* is a local
    maximum (3 points in every dimension) above ``thr_mult`` x noise that is farther than ``tol`` + 1 points from every true peak -- and, when ``ref_spec`` (the reference spectrum,
    the plain FFT of the fully sampled data) is given, from every local maximum of the reference above the same threshold: the artifacts that the reconstruction ADDS, not the
    side lobes and tails that the reference has as well."""
    spec = np.asarray(spec, np.float64)
    positions = np.asarray(positions, np.float64)
    true_heights = np.asarray(true_heights, np.float64)
    nd = spec.ndim
    shape = spec.shape
    if positions.shape[1] != nd:
        raise ValueError("the positions have %d dimensions, the spectrum %d" % (positions.shape[1], nd))
    sig = noise_sigma(spec) if noise is None else float(noise)
    K = len(positions)
    ratio = np.zeros(K)
    found = np.zeros(K, bool)
    perr: List[float] = []
    r = int(np.ceil(tol))
    offs = np.stack(np.meshgrid(*[np.arange(-r, r + 1)] * nd, indexing="ij"), axis=-1).reshape(-1, nd)
    for k in range(K):
        c = np.rint(positions[k]).astype(int)
        pts = (c[None, :] + offs)
        inside = (np.abs(pts - positions[k][None, :]) <= tol).all(axis=1)
        pts = np.mod(pts[inside], np.array(shape))
        vals = spec[tuple(pts.T)]
        j = int(np.argmax(vals))
        ratio[k] = vals[j] / true_heights[k]
        if ratio[k] >= frac:
            found[k] = True
            perr.append(float(_wrap_dist(pts[j].astype(float), positions[k], shape).max()))
    # false peaks
    thr = thr_mult * sig if threshold is None else float(threshold)
    mx = maximum_filter(spec, size=3, mode="wrap")
    cand = np.argwhere((spec == mx) & (spec > thr))
    known = positions
    if ref_spec is not None:
        rs = np.asarray(ref_spec, np.float64)
        rmax = np.argwhere((rs == maximum_filter(rs, size=3, mode="wrap")) & (rs > thr))
        known = np.vstack([positions, rmax.astype(float)]) if len(rmax) else positions
    false = 0
    for p in cand:
        d = _wrap_dist(p.astype(float)[None, :], known, shape).max(axis=1)
        if d.min() > tol + 1.0:
            false += 1
    rep = Report(K, int(found.sum()), float(found.mean()) if K else float("nan"), false, np.array(perr), ratio, found)
    # weak / strong thirds of the TRUE heights
    order = np.argsort(true_heights)
    third = max(1, K // 3)
    weak, strong = order[:third], order[-third:]
    for name, sel in (("weak", weak), ("strong", strong)):
        ok = sel[found[sel]]
        if len(ok):
            x, y = true_heights[ok], ratio[ok] * true_heights[ok]
            setattr(rep, name + "_slope", float((x @ y) / (x @ x)))                      # least-squares slope through the origin of recovered versus true height
            setattr(rep, name + "_ratio_median", float(np.median(ratio[ok])))
    rep.extra["noise"] = sig
    return rep
