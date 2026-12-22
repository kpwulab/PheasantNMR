"""NMRPipe-style processing functions.  Each takes and returns a Spectrum and
acts on the current direct (last) dimension, like the pipe commands they mirror.
"""
from __future__ import annotations

import math

import numpy as np

from .core import Spectrum


def _is_pow2(n):
    return n & (n - 1) == 0


def next_pow2(n: int) -> int:
    return 1 << (int(n) - 1).bit_length()


def sp(s: Spectrum, off=0.5, end=1.0, pow=1.0, c=1.0) -> Spectrum:
    """Sine-bell family window: sin(pi*off + pi*(end-off)*t/(N-1))**pow.
    ``c`` scales the first point. Acts on the valid ``td`` points only."""
    out = s.copy()
    n = out.x.td or out.data.shape[-1]
    t = np.arange(n)
    w = np.sin(np.pi * off + np.pi * (end - off) * t / max(n - 1, 1)) ** pow
    w[0] *= c
    out.data[..., :n] = out.data[..., :n] * w
    return out


def em(s: Spectrum, lb=1.0, c=1.0) -> Spectrum:
    """Exponential line broadening ``lb`` (Hz)."""
    out = s.copy()
    n = out.x.td or out.data.shape[-1]
    t = np.arange(n) / out.x.sw_hz
    w = np.exp(-np.pi * lb * t)
    w[0] *= c
    out.data[..., :n] *= w
    return out


_LN2_K = 1.0 / (2.0 * np.sqrt(np.log(2.0)))      # NMRPipe's Gaussian constant (the Gaussian width g2 is a full width at half height)


def _apply_window(s: Spectrum, w: np.ndarray) -> Spectrum:
    out = s.copy()
    n = len(w)
    out.data[..., :n] = out.data[..., :n] * w
    return out


def _times(s: Spectrum):
    n = s.x.td or s.data.shape[-1]
    return n, np.arange(n) / s.x.sw_hz, n / s.x.sw_hz


def gm(s: Spectrum, g1=0.0, g2=0.0, g3=0.0, c=1.0) -> Spectrum:
    """Lorentz-to-Gauss (NMRPipe GM): exp(pi g1 t - (K pi g2 (g3 aq - t))**2), K = 1/(2 sqrt(ln 2)); g1 = inverse exponential width (Hz),
    g2 = Gaussian width (Hz), g3 = centre of the Gaussian as a fraction of the acquisition time (0 ... 1); ``c`` scales the first point."""
    n, t, aq = _times(s)
    w = np.exp(np.pi * g1 * t - (_LN2_K * np.pi * g2 * (g3 * aq - t)) ** 2)
    w[0] *= c
    return _apply_window(s, w)


def gmb(s: Spectrum, lb=0.0, gb=0.0, c=1.0) -> Spectrum:
    """Gauss-Lorentz (NMRPipe GMB): exp(-a t - b t**2) with a = pi lb (Hz) and b = -a / (2 gb aq) (gb = 0 ... 1, the position of the maximum
    as a fraction of the acquisition time; lb is negative for resolution enhancement). gb = 0: a plain exponential."""
    n, t, aq = _times(s)
    a = np.pi * lb
    b = -a / (2.0 * gb * aq) if gb else 0.0
    w = np.exp(-a * t - b * t * t)
    w[0] *= c
    return _apply_window(s, w)


def tm(s: Spectrum, t1=0, t2=0, c=1.0) -> Spectrum:
    """Trapezoid (NMRPipe TM): rises linearly over the first ``t1`` points, flat, falls linearly over the last ``t2`` points."""
    n = s.x.td or s.data.shape[-1]
    k = np.arange(n, dtype=float)
    w = np.ones(n)
    t1, t2 = int(t1), int(t2)
    if t1 > 1:
        w = np.minimum(w, np.where(k < t1, k / (t1 - 1), 1.0))
    if t2 > 1:
        j = n - 1 - k
        w = np.minimum(w, np.where(j < t2, j / (t2 - 1), 1.0))
    w[0] *= c
    return _apply_window(s, w)


def tri(s: Spectrum, loc=None, lhi=0.0, rhi=0.0, c=1.0) -> Spectrum:
    """Triangle (NMRPipe TRI): from the height ``lhi`` at the first point up to 1 at the point ``loc`` (default: the middle), down to ``rhi`` at the last point."""
    n = s.x.td or s.data.shape[-1]
    k = np.arange(n, dtype=float)
    apex = (n / 2.0 if loc is None else float(loc)) - 1.0
    apex = min(max(apex, 0.0), n - 1.0)
    left = lhi + (1.0 - lhi) * (k / apex if apex > 0 else 1.0)
    right = rhi + (1.0 - rhi) * ((n - 1 - k) / (n - 1 - apex) if apex < n - 1 else 1.0)
    w = np.where(k <= apex, left, right)
    w[0] *= c
    return _apply_window(s, w)


WINDOWS = {            # type -> (function, the parameters it takes); the names are those of NMRPipe
    "sp": (sp, ("off", "end", "pow", "c")), "em": (em, ("lb", "c")), "gm": (gm, ("g1", "g2", "g3", "c")), "gmb": (gmb, ("lb", "gb", "c")),
    "tm": (tm, ("t1", "t2", "c")), "tri": (tri, ("loc", "lhi", "rhi", "c")),
}


def window_values(type, n, sw_hz, **kw):
    """The window itself (a vector of ``n`` points) for a dimension of ``n`` points and the sweep width ``sw_hz``: the window applied to a spectrum of ones
    (for the preview on the page and for the weights of the orientation test)."""
    from .core import Axis
    ax = Axis(label="", n=int(n), td=int(n), sw_hz=float(sw_hz), obs_mhz=1.0, car_ppm=0.0, domain="time")
    return apod(Spectrum(np.ones(int(n)), [ax]), type=type, **kw).data.real.copy()


def apod(s: Spectrum, type="sp", **kw) -> Spectrum:
    """The window function ``type`` (sp, em, gm, gmb, tm, tri, or none) with its parameters from ``kw`` (others in ``kw`` are ignored, so a parameter
    dict that also holds the values of another window can be passed whole). Old parameter files have no type: a sine bell."""
    if type in (None, "", "none", "off"):
        return s.copy()
    if type not in WINDOWS:
        raise ValueError(f"unknown window function {type!r}: " + ", ".join(sorted(WINDOWS)))
    fn, names = WINDOWS[type]
    return fn(s, **{k: kw[k] for k in names if k in kw and kw[k] is not None})


def sol(s: Spectrum, fl=16, shape=2) -> Spectrum:
    """Time-domain solvent suppression: subtract a smoothed copy of each FID (the slowly varying part, i.e.
    signals near the carrier such as water). ``fl`` is the half-width of the smoother in points;
    ``shape`` 1 = boxcar, 2 = sine, 3 = sine squared (smoother, gentler on nearby signals)."""
    from scipy.ndimage import convolve1d
    out = s.copy()
    n = out.x.td or out.data.shape[-1]
    fl = max(1, int(fl))
    k = np.arange(-fl, fl + 1)
    w = {1: np.ones(2 * fl + 1), 2: np.cos(np.pi * k / (2 * fl + 2)), 3: np.cos(np.pi * k / (2 * fl + 2)) ** 2}[int(shape)]
    w = w / w.sum()
    d = out.data[..., :n]
    low = convolve1d(d.real, w, axis=-1, mode="nearest") + 1j * convolve1d(d.imag, w, axis=-1, mode="nearest")
    out.data[..., :n] = d - low
    return out


def zf(s: Spectrum, auto=True, size=None, zf=None, factor=2) -> Spectrum:
    """Zero-fill. ``auto``: ``factor`` (default 2) times the valid size, rounded up to a power of 2."""
    out = s.copy()
    n = out.x.td or out.data.shape[-1]
    if size is None:
        size = next_pow2(math.ceil(factor * n)) if auto else n * (2 ** (zf or 1))
    size = max(size, n)
    cur = out.data.shape[-1]
    d = out.data[..., :n]
    pad = np.zeros(d.shape[:-1] + (size - n,), dtype=d.dtype)
    out.data = np.concatenate([d, pad], axis=-1)
    out.x.n = size
    return out


def ft(s: Spectrum, alt=False, neg=False) -> Spectrum:
    """Complex FT of the direct dimension; the result has ppm falling with
    index (point 0 = highest ppm)."""
    out = s.copy()
    d = out.data
    if alt:
        d = d * (-1.0) ** np.arange(d.shape[-1])
    if neg:
        d = np.conj(d)
    spec = np.roll(np.fft.fftshift(np.fft.fft(d, axis=-1), axes=-1)[..., ::-1], 1, axis=-1)
    out.data = spec
    a = out.x
    a.domain = "freq"
    a.n = spec.shape[-1]
    a.dppm = a.sw_ppm / a.n
    a.hi_ppm = a.car_ppm + a.sw_ppm / 2.0
    return out


def ps(s: Spectrum, p0=0.0, p1=0.0, di=False) -> Spectrum:
    """Phase correction: exp(i*(p0 + p1*k/N)) with k = 0..N-1 (degrees)."""
    out = s.copy()
    n = out.data.shape[-1]
    k = np.arange(n) / n
    out.data = out.data * np.exp(1j * np.deg2rad(p0 + p1 * k))
    return di_(out) if di else out


def di_(s: Spectrum) -> Spectrum:
    out = s.copy()
    out.data = out.data.real.copy()
    return out


def di(s: Spectrum) -> Spectrum:
    return di_(s)


def ext(s: Spectrum, x1=None, xn=None, units="ppm") -> Spectrum:
    """Extract a region of the direct dimension (inclusive), updating the axis.
    ``units`` is 'ppm' or 'pts' (1-based, as in NMRPipe)."""
    out = s.copy()
    a = out.x
    if units == "ppm":
        i1 = 0 if x1 is None else max(0, a.ppm_to_pt(x1))
        in_ = a.n - 1 if xn is None else min(a.n - 1, a.ppm_to_pt(xn))
    else:
        i1 = 0 if x1 is None else int(x1) - 1
        in_ = a.n - 1 if xn is None else int(xn) - 1
    out.data = out.data[..., i1:in_ + 1]
    a.hi_ppm = a.hi_ppm - i1 * a.dppm
    a.n = out.data.shape[-1]
    return out


def rev(s: Spectrum) -> Spectrum:
    """Reverse the point order of the direct dimension (NMRPipe ``REV``). The axis calibration is kept: REV corrects a dimension that came
    out mirrored from the FT (the sign of the sine component sets the direction), so after it the data match the axis again."""
    out = s.copy()
    out.data = out.data[..., ::-1].copy()
    return out


def tp(s: Spectrum) -> Spectrum:
    """Transpose: after ``di`` on a (n_t1, 2, n_x) real array this builds the
    complex indirect dimension (cos + i*sin) and makes it the new X axis."""
    out = s.copy()
    d = out.data
    if d.ndim == 3 and d.shape[1] == 2:
        c = d[:, 0, :] + 1j * d[:, 1, :]
        out.data = c.T.copy()
        out.axes = [out.axes[-1], out.axes[0]]
        return out
    out.data = d.swapaxes(-1, -2).copy()
    out.axes = list(reversed(out.axes))
    return out


def _lp_extend(y: np.ndarray, order: int, npred: int, fb: bool) -> np.ndarray:
    """Predict ``npred`` points after the complex FID ``y`` with a linear-prediction
    (autoregressive) model of ``order``; coefficients by least squares, forward only or
    forward-backward, then roots outside the unit circle are reflected inside so the
    extrapolated signal cannot grow."""
    from numpy.lib.stride_tricks import sliding_window_view
    n = len(y)
    w = sliding_window_view(y, order + 1)               # rows [y[i] .. y[i+order]]
    a, t = w[:, order - 1::-1], w[:, order]             # y[i+M] = sum_k c_k y[i+M-k]
    if fb:                                              # conj(y[i]) = sum_k c_k conj(y[i+k])
        a = np.vstack([a, np.conj(w[:, 1:])])
        t = np.concatenate([t, np.conj(w[:, 0])])
    c = np.linalg.lstsq(a, t, rcond=1e-8)[0]
    z = np.roots(np.concatenate([[1.0], -c]))
    out = np.abs(z) > 1.0
    z[out] = 1.0 / np.conj(z[out])
    c = -np.poly(z)[1:]
    buf = np.concatenate([y[n - order:], np.zeros(npred, dtype=y.dtype)])
    cr = c[::-1]
    for i in range(npred):
        buf[order + i] = cr @ buf[i:i + order]
    return buf[order:]


def lp(s: Spectrum, pred=0, order=8, fb=True, progress=None) -> Spectrum:
    """Linear prediction of the current direct (time-domain, complex) dimension:
    extend each FID by ``pred`` points (0 = double it). ``order`` is the number of
    coefficients (about twice the number of signals per FID); ``fb`` uses forward-
    backward least squares, which is more stable for noisy data."""
    if not np.iscomplexobj(s.data):
        raise ValueError("lp needs complex time-domain data")
    out = s.copy()
    n = out.x.td or out.data.shape[-1]
    pred = int(pred) or n
    order = int(order)
    if n < 2 * order + 2:                                              # the largest order the points allow,
        order = (n - 2) // 2                                           # no prediction when even order 2 does not fit
        out.meta = dict(out.meta or {}, lp_note="LP order lowered to %d (%d points)" % (order, n) if order >= 2 else "LP skipped (%d points)" % n)
        if order < 2:
            return out
    d = out.data[..., :n]
    flat = d.reshape(-1, n)
    ext_ = np.empty((flat.shape[0], pred), dtype=flat.dtype)
    step = max(1, flat.shape[0] // 100)
    for r in range(flat.shape[0]):
        if progress and r % step == 0:
            progress(r / flat.shape[0])
        row = flat[r]
        ext_[r] = _lp_extend(row, order, pred, fb) if np.any(row) else 0
    out.data = np.concatenate([d, ext_.reshape(d.shape[:-1] + (pred,))], axis=-1)
    out.x.n = out.x.td = n + pred
    return out


def _legendre_basis(n: int, order: int) -> np.ndarray:
    """Legendre polynomials 0..order on x in [-1, 1], one row per point: [n, order + 1]."""
    return np.polynomial.legendre.legvander(np.linspace(-1.0, 1.0, n), order)


def poly_rows(rows: np.ndarray, order: int = 4, window: int = 8, frac: float = 0.33, t0: float = 3.0, rounds: int = 3, chunk: int = 2048, progress=None):
    """Automatic baseline correction of every row of ``rows`` (R x n, real) with a polynomial. Returns (corrected rows, share of the points used as baseline per row).

    Baseline points: the roughness of a row is the absolute second difference (it is blind to a smooth baseline and to a linear tilt, a peak makes it large).
    A point is baseline when the roughness is below ``t`` times its robust scale (1.4826 x median) in all of the ``window`` points around it; ``t`` starts at ``t0``
    and grows by 25 % until at least ``frac`` of the row is baseline (so a crowded row still gets a fit). The Legendre polynomial of ``order`` is fitted to the baseline
    points by weighted least squares (all rows of a chunk in one batched solve), ``rounds`` times, dropping the points that are more than 3 robust sigma from the fit;
    the baseline is then kept inside the range it has on the baseline points (widened a little), so that the polynomial cannot run away where a signal sits at the edge.
    Same idea as the automatic mode of NMRPipe POLY (windows, a minimum fraction of baseline); the rules are written here, not copied.
    """
    from scipy.ndimage import maximum_filter1d
    Y = np.asarray(rows, np.float64)
    R, n = Y.shape
    order = int(max(0, min(order, n // 8 - 1)))
    A = _legendre_basis(n, order)
    out = np.empty_like(Y)
    used = np.empty(R)
    w = int(min(max(3, window), max(3, n // 4)))
    eye = 1e-12 * np.eye(order + 1)[None]
    for a in range(0, R, chunk):
        if progress:
            progress(a / R)
        y = Y[a:a + chunk]
        r = y.shape[0]
        scale = np.abs(y).max(axis=1)
        d2 = np.zeros_like(y)
        d2[:, 1:-1] = np.abs(y[:, :-2] - 2.0 * y[:, 1:-1] + y[:, 2:])
        sg = np.maximum(1.4826 * np.median(d2[:, 1:-1], axis=1), 1e-9 * scale + 1e-300)
        wm = maximum_filter1d(d2, size=w, axis=1, mode="nearest")
        mask = np.zeros(y.shape, bool)
        tt = np.full(r, float(t0))
        todo = np.ones(r, bool)
        for _ in range(40):
            m = wm <= (tt * sg)[:, None]
            take = todo & (m.mean(axis=1) >= frac)
            mask[take] = m[take]
            todo &= ~take
            if not todo.any():
                break
            tt = np.where(todo, tt * 1.25, tt)
        if todo.any():
            mask[todo] = True
        m = mask.copy()
        for _ in range(rounds):
            wt = m.astype(np.float64)
            c = np.linalg.solve(np.einsum("rn,nk,nl->rkl", wt, A, A) + eye, np.einsum("rn,nk,rn->rk", wt, A, y)[..., None])[..., 0]
            res = y - c @ A.T
            rm = np.where(m, res, np.nan)
            med = np.nanmedian(rm, axis=1)
            sd = np.maximum(1.4826 * np.nanmedian(np.abs(rm - med[:, None]), axis=1), 1e-9 * scale + 1e-300)
            new = mask & (np.abs(res - med[:, None]) <= 3.0 * sd[:, None])
            m = np.where((new.sum(axis=1) >= max(2 * (order + 1), 8))[:, None], new, m)
        bl = c @ A.T
        # a polynomial runs away where it is not held by baseline points (a strong signal at the edge of the row): keep the baseline inside the range it has
        # on the baseline points, widened by a quarter of that range and 3 sigma of the residuals
        lo = np.where(m, bl, np.inf).min(axis=1)
        hi = np.where(m, bl, -np.inf).max(axis=1)
        ok = np.isfinite(lo) & np.isfinite(hi)
        marg = 0.25 * (hi - lo) + 3.0 * sd
        bl = np.where(ok[:, None], np.clip(bl, (lo - marg)[:, None], (hi + marg)[:, None]), bl)
        out[a:a + chunk] = y - bl
        used[a:a + chunk] = m.mean(axis=1)
    if progress:
        progress(1.0)
    out[~np.isfinite(out)] = 0.0
    return out, used


def poly(s: Spectrum, order: int = 4, window: int = 8, frac: float = 0.33, progress=None) -> Spectrum:
    """Automatic polynomial baseline correction of the (real) last dimension, row by row (see ``poly_rows``).

    ``order``: 1 (a straight line), 2 or 4 are the usual choices; a baseline of a short indirect dimension (64-256 points) needs a low order.
    """
    out = s.copy()
    if np.iscomplexobj(out.data):
        raise ValueError("poly needs real data; apply di first")
    d = out.data.astype(np.float64)
    flat, _ = poly_rows(d.reshape(-1, d.shape[-1]), order, window, frac, progress=progress)
    out.data = flat.reshape(d.shape).astype(out.data.dtype)
    return out


def autophase_acme(row, gamma=5.0, p1=True):
    """Automatic phase of a complex 1D spectrum by minimising the entropy of the first derivative of the real part
    plus a penalty for negative points (ACME; Chen et al., J. Magn. Reson. 158, 164 (2002)). Returns (p0, p1) in degrees,
    NMRPipe convention (phase = p0 + p1 * k / N). Starts from the zero-order phase with the least negative signal."""
    from scipy.optimize import minimize
    S = np.asarray(row, complex)
    n = len(S)
    k = np.arange(n) / n

    def cost(x):
        R = (S * np.exp(1j * np.deg2rad(x[0] + x[1] * k))).real
        d = np.abs(np.diff(R))
        t = d.sum()
        if t <= 0:
            return 1e30
        h = d[d > 0] / t
        neg = R[R < 0] / (np.abs(R).max() or 1.0)
        return float(-(h * np.log(h)).sum() + gamma * (neg ** 2).sum() + 0.05 * abs(x[1]) / 360.0)     # a small preference for a small first-order phase
    # coarse grid over p0 and p1 (the cost has several minima), then refine the best few
    grid = [(a0, a1) for a0 in np.arange(-180.0, 180.0, 12.0) for a1 in (np.arange(-360.0, 361.0, 90.0) if p1 else [0.0])]
    costs = sorted((cost(g), g) for g in grid)[:6]
    best = None
    for _, g in costs:
        res = minimize(cost, list(g), method="Nelder-Mead", bounds=[(None, None), (-400.0, 400.0)] if p1 else None,
                       options=dict(xatol=0.05, fatol=1e-9, maxiter=500)) if p1 else \
            minimize(lambda v: cost([v[0], 0.0]), [g[0]], method="Nelder-Mead", options=dict(xatol=0.05, fatol=1e-9, maxiter=300))
        if not p1:
            res.x = np.array([res.x[0], 0.0])
        if best is None or res.fun < best.fun:
            best = res
    p0, p1v = float(best.x[0]), float(best.x[1])
    p0 = (p0 + 180.0) % 360.0 - 180.0
    return (p0, p1v if p1 else 0.0)


def autophase0(s: Spectrum, region=None) -> float:
    """Zero-order phase (degrees) that minimises negative signal in the
    strongest row. Intended for rows where all peaks share one phase (e.g. the
    first t1 increment); seeds the interactive phasing tool."""
    d = s.data.reshape(-1, s.data.shape[-1])
    row = d[np.argmax(np.abs(d).max(axis=1))]
    ph = np.arange(-180.0, 180.0, 0.5)
    r = (row[None, :] * np.exp(1j * np.deg2rad(ph))[:, None]).real
    cost = (np.minimum(r, 0) ** 2).sum(axis=1) / ((r ** 2).sum(axis=1) + 1e-30)
    return float(ph[np.argmin(cost)])
