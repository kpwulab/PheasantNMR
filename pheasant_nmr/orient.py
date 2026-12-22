"""Flip check for the indirect dimension of echo-antiecho / States data.

Swapping the sign of the sine rows mirrors the indirect dimension about its
carrier. Both versions look like a valid spectrum, so the choice cannot be read
from the data alone with certainty; this module only *suggests* an orientation
from protein statistics (backbone amide 15N shifts cluster around 120 ppm,
with Asn/Gln NH2 near 112.5 and Trp indole NH near 129.5) and reports the
evidence so the user can check it and re-process. It never reads TopSpin's
processed data or flags.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter

from . import funcs as f
from .pipeline import merged

# (weight, mean, sd) of the 15N shift prior, ppm
_PRIOR_15N = [(0.80, 120.0, 6.0), (0.08, 112.5, 1.5), (0.03, 129.5, 1.5), (0.09, 120.0, 25.0)]


def _logp_15n(ppm: np.ndarray) -> np.ndarray:
    p = sum(w * np.exp(-0.5 * ((ppm - m) / s) ** 2) / (s * np.sqrt(2 * np.pi)) for w, m, s in _PRIOR_15N)
    return np.log(p + 1e-300)


def hypercomplex_magnitude(spec, params=None):
    """Phase-independent 2D magnitude; rows = indirect (high ppm first)."""
    p = merged(params)
    s = f.ft(f.zf(f.apod(spec, **p["sp"])))
    c, sn = s.data[:, 0, :], s.data[:, 1, :]
    ax1 = spec.axes[0]
    m1 = c.shape[0]
    from .pipeline import ind_window
    w1 = f.window_values(ind_window(p).get("type", "sp"), m1, ax1.sw_hz, **{k: v for k, v in ind_window(p).items() if k != "type"})
    n1 = f.next_pow2(2 * m1)

    def ft1(z):
        z = z * w1[:, None]
        z = np.concatenate([z, np.zeros((n1 - m1, z.shape[1]), z.dtype)], axis=0)
        return np.roll(np.fft.fftshift(np.fft.fft(z, axis=0), axes=0)[::-1], 1, axis=0)

    x1, x2 = ft1(c.real + 1j * sn.real), ft1(c.imag + 1j * sn.imag)
    mag = np.sqrt(np.abs(x1) ** 2 + np.abs(x2) ** 2)
    dppm = ax1.sw_hz / ax1.obs_mhz / n1
    hi = ax1.car_ppm + ax1.sw_hz / ax1.obs_mhz / 2.0
    return mag, s.x, hi, dppm


def detect_flip(spec, params=None, max_peaks: int = 200) -> dict:
    """Suggest whether the indirect (15N) dimension should be mirrored."""
    from .reference import apply_ref
    p = merged(params)
    spec = apply_ref(spec, p)
    mag, ax2, hi1, dppm1 = hypercomplex_magnitude(spec, p)
    lo, hi = 0, mag.shape[1] - 1
    region = p["ext"] or [12.0, 5.5]           # skip the water region: look at the amide NH range unless told otherwise
    lo = max(0, ax2.ppm_to_pt(region[0])); hi = min(hi, ax2.ppm_to_pt(region[1]))
    m = mag[:, lo:hi + 1]
    thr = 10.0 * np.median(m)
    pk = (m == maximum_filter(m, size=5)) & (m > thr)
    idx = np.argwhere(pk)
    vals = m[pk]
    order = np.argsort(vals)[::-1][:max_peaks]
    idx, vals = idx[order], vals[order]
    car = spec.axes[0].car_ppm
    ppm = hi1 - idx[:, 0] * dppm1
    mirrored = 2 * car - ppm
    out = dict(n_peaks=int(len(ppm)), carrier_ppm=float(car), nucleus=spec.axes[0].label)
    if len(ppm) < 10 or spec.axes[0].label != "15N":
        out.update(flip=False, confidence="none", score=0.0,
                   note="Too few peaks, or the indirect nucleus is not 15N: no suggestion; check the spectrum by eye.")
        return out
    s_norm, s_mirr = float(_logp_15n(ppm).sum()), float(_logp_15n(mirrored).sum())
    d = s_norm - s_mirr
    conf = "clear" if abs(d) >= 15 else "probable" if abs(d) >= 5 else "inconclusive"
    flip = bool(d < 0 and conf != "inconclusive")
    out.update(
        flip=flip, confidence=conf, score=float(d),
        mean_15n_as_is=float(np.mean(ppm)), mean_15n_mirrored=float(np.mean(mirrored)),
        range_as_is=[float(ppm.min()), float(ppm.max())],
        range_mirrored=[float(mirrored.min()), float(mirrored.max())],
        note=(f"As processed, the {len(ppm)} strongest peaks have mean 15N {np.mean(ppm):.1f} ppm "
              f"(range {ppm.min():.0f}-{ppm.max():.0f}); mirrored they would have mean {np.mean(mirrored):.1f} "
              f"(range {mirrored.min():.0f}-{mirrored.max():.0f}). Backbone amides normally sit near 120 ppm. "
              + ("Suggestion: keep as is." if not flip else "Suggestion: flip.")
              + (" Evidence is weak; confirm by eye." if conf != "clear" else "")))
    return out
