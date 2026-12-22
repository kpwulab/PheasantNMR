"""Numerical parts of the Analysis tab: chemical shift perturbation, Kd from a titration, relaxation rates.

All fits are least squares with scipy; errors come from the covariance of the fit (absolute when the
measurement uncertainty ``sigma`` is given, otherwise scaled by the residual variance). Relaxation fits: scaled by sqrt(chi2/dof) when above 1, and
Monte Carlo errors (500 data sets) on request: suggested when more than half the peaks of a rate have sd >= 20 % of R (fit_relax, mc_suggestion;).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .core import Spectrum

ALPHA_15N = 0.14       # weight of 15N against 1H (Williamson 2013 consensus value for amide 1H-15N)
# The weight of the heteronucleus against 1H in the combined shift change. 15N: 0.14, the consensus value (Williamson 2013; some proteins fit better with 0.2-0.21).
# 13C: about 0.2 for methyl 13C and 1H-alpha / 13C-alpha peaks (CCPN manual, Titrations: "you might expect an alpha value of around 0.2"); no value for other 13C
# (aromatic, carbonyl) or for other nuclei: the user sets it. There is no theoretically justified value.
ALPHA = {"15N": 0.14, "13C": 0.2}


def default_alpha(nucleus):
    """The default weight of the indirect nucleus (``"15N"``, ``"13C"``) against 1H, None for a nucleus without a source."""
    return ALPHA.get(nucleus)


def csp(dh, dn, alpha=ALPHA_15N, half=False):
    """Combined shift change: the distance the peak moved with the shift of the heteronucleus (15N or 13C) weighted by ``alpha``,
    sqrt(dH^2 + (alpha*dX)^2) (``half``: with the 1/N prefactor of the CCPN form, N = 2: sqrt(0.5*(dH^2 + (alpha*dX)^2)))."""
    d = np.asarray(dh, float) ** 2 + (alpha * np.asarray(dn, float)) ** 2
    return np.sqrt(0.5 * d) if half else np.sqrt(d)


def bound_fraction(P, L, kd):
    """[PL]/[P]total for a 1:1 complex with total concentrations ``P``, ``L`` (same units as ``kd``)."""
    P, L = np.asarray(P, float), np.asarray(L, float)
    b = P + L + kd
    pl = (b - np.sqrt(np.maximum(b * b - 4.0 * P * L, 0.0))) / 2.0
    return pl / np.where(P > 0, P, np.nan)


def _errors(res, n_data, sigma_given):
    """Parameter standard errors from the Jacobian of a least-squares result (nan when not defined)."""
    J = res.jac
    dof = n_data - len(res.x)
    if dof <= 0:
        return np.full(len(res.x), np.nan)
    try:
        cov = np.linalg.inv(J.T @ J)
    except np.linalg.LinAlgError:
        return np.full(len(res.x), np.nan)
    if not sigma_given:
        cov = cov * (2.0 * res.cost / dof)
    return np.sqrt(np.diag(cov))


def _num(v):
    v = float(v)
    return v if np.isfinite(v) else None


def fit_kd(P, L, y, sigma=None):
    """Fast-exchange 1:1 binding: y = dmax * [PL]/[P]. y is a (positive) shift change such as the CSP.
    Returns dict(kd, kd_err, dmax, dmax_err, rmse, pred)."""
    P, L, y = (np.asarray(a, float) for a in (P, L, y))
    sg = np.ones_like(y) if sigma is None else np.broadcast_to(np.asarray(sigma, float), y.shape)
    ok = np.isfinite(y) & np.isfinite(L) & np.isfinite(P)
    if ok.sum() < 3:
        raise ValueError("at least 3 points are needed to fit Kd")
    kd0 = float(np.median(L[ok][L[ok] > 0])) if (L[ok] > 0).any() else 1.0

    def resid(p):
        return (p[1] * bound_fraction(P[ok], L[ok], p[0]) - y[ok]) / sg[ok]
    best = None
    for k0 in (kd0, kd0 / 10, kd0 * 10):                      # a few starts: the curve can be flat in Kd
        r = least_squares(resid, [k0, max(float(np.nanmax(y[ok])) * 1.5, 1e-9)], bounds=([1e-12, 0], [np.inf, np.inf]))
        if best is None or r.cost < best.cost:
            best = r
    e = _errors(best, int(ok.sum()), sigma is not None)
    pred = best.x[1] * bound_fraction(P, L, best.x[0])
    return dict(kd=_num(best.x[0]), kd_err=_num(e[0]), dmax=_num(best.x[1]), dmax_err=_num(e[1]),
                rmse=_num(np.sqrt(np.mean((pred[ok] - y[ok]) ** 2))), pred=[_num(v) for v in pred])


def fit_kd_global(P, L, ys, sigma=None):
    """One shared Kd for several peaks (``ys`` = list of shift-change series), a dmax per peak."""
    P, L = np.asarray(P, float), np.asarray(L, float)
    Y = np.array([np.asarray(y, float) for y in ys])
    ok = np.isfinite(Y) & np.isfinite(L)[None, :]
    if ok.sum() < len(Y) + 2:
        raise ValueError("too few points for a global fit")
    kd0 = float(np.median(L[L > 0])) if (L > 0).any() else 1.0
    sg = 1.0 if sigma is None else np.asarray(sigma, float)

    def resid(p):
        f = bound_fraction(P, L, p[0])[None, :] * p[1:, None]
        return ((f - Y) / sg)[ok]
    best = None
    for k0 in (kd0, kd0 / 10, kd0 * 10):
        x0 = [k0] + [max(float(np.nanmax(y)) * 1.5, 1e-9) for y in Y]
        r = least_squares(resid, x0, bounds=([1e-12] + [0] * len(Y), [np.inf] * (len(Y) + 1)))
        if best is None or r.cost < best.cost:
            best = r
    e = _errors(best, int(ok.sum()), sigma is not None)
    return dict(kd=_num(best.x[0]), kd_err=_num(e[0]), dmax=[_num(v) for v in best.x[1:]], dmax_err=[_num(v) for v in e[1:]],
                rmse=_num(np.sqrt(np.mean(resid(best.x) ** 2))))


def fit_kd_shifts(P, L, series, weights=None):
    """One shared Kd for many shift series (the **signed shift changes of 1H and of 15N / 13C of every peak**, relative to the first spectrum, ppm), each series with
    its own dmax (of either sign): y_s = dmax_s * [PL]/[P]. Fitting all the nuclei of all the peaks together to one Kd is what Hobbs, Drant and Williamson (J Biomol NMR
    76, 153 (2022)) found to give the smallest error. ``weights``: one factor per series, multiplied with its residuals (for example 1 for 1H and alpha for 15N, so that both
    nuclei weigh alike; None: ppm as measured). ``nan`` marks a point that is not available. Returns dict(kd, kd_err, dmax, dmax_err, rmse (weighted), rmse_series (ppm),
    n_points, n_series). The error of Kd is from the Jacobian, scaled by the residual variance (no per-point uncertainty is known)."""
    P, L = np.asarray(P, float), np.asarray(L, float)
    Y = np.array([np.asarray(y, float) for y in series])
    w = np.ones(len(Y)) if weights is None else np.asarray(weights, float)
    ok = np.isfinite(Y) & np.isfinite(L)[None, :] & np.isfinite(P)[None, :]
    if len(Y) < 2 or ok.sum() < len(Y) + 2:
        raise ValueError("too few points for a global fit")
    kd0 = float(np.median(L[(L > 0) & np.isfinite(L)])) if ((L > 0) & np.isfinite(L)).any() else 1.0

    def resid(p):
        f = bound_fraction(P, L, p[0])[None, :] * p[1:, None]
        return ((f - Y) * w[:, None])[ok]
    best = None
    for k0 in (kd0, kd0 / 10, kd0 * 10):                      # a few starts: the curve can be flat in Kd
        x0 = [k0]
        for y in Y:
            yy = y[np.isfinite(y)]
            x0.append(float(yy[np.argmax(np.abs(yy))]) * 1.5 if yy.size and np.abs(yy).max() > 0 else 1e-6)       # the sign of the largest change
        r = least_squares(resid, x0, bounds=([1e-12] + [-np.inf] * len(Y), [np.inf] * (len(Y) + 1)))
        if best is None or r.cost < best.cost:
            best = r
    e = _errors(best, int(ok.sum()), False)
    f = bound_fraction(P, L, best.x[0])[None, :] * best.x[1:, None]
    rs = [float(np.sqrt(np.mean((f[i][ok[i]] - Y[i][ok[i]]) ** 2))) if ok[i].any() else None for i in range(len(Y))]
    return dict(kd=_num(best.x[0]), kd_err=_num(e[0]), dmax=[_num(v) for v in best.x[1:]], dmax_err=[_num(v) for v in e[1:]],
                rmse=_num(np.sqrt(np.mean(resid(best.x) ** 2))), rmse_series=rs, n_points=int(ok.sum()), n_series=int(len(Y)))


RELAX_MODELS = {
    "exp": "I = a * exp(b * t)                (b < 0: decay, b > 0: growth)",
    "exp_off": "I = a * exp(-R * t) + c           (decay to an offset)",
    "sat": "I = a * (1 - exp(-R * t))          (saturation recovery, R1)",
    "inv": "I = a * (1 - k * exp(-R * t))      (inversion recovery, R1; k about 2)",
}


def _relax_fun(model, t, p):
    if model == "exp":
        return p[0] * np.exp(p[1] * t)
    if model == "exp_off":
        return p[0] * np.exp(-p[1] * t) + p[2]
    if model == "sat":
        return p[0] * (1 - np.exp(-p[1] * t))
    return p[0] * (1 - p[2] * np.exp(-p[1] * t))


MC_TRIALS = 500          # Monte Carlo data sets per peak (fixed seed: the same data give the same errors every time)
MC_SEED = 20261210
# ("20%, each rate
# separately, add the note flag"): covariance errors by default; a peak whose sd is >= MC_FLAG of its R is flagged in its note; when more than MC_FRAC of
# the peaks of one rate (R1 or R2, each on its own) are flagged, Monte Carlo errors are suggested and run only when the user asks for them
MC_FLAG = 0.20
MC_FRAC = 0.50


def mc_suggestion(rates, errs, flag=MC_FLAG, frac=MC_FRAC):
    """Whether Monte Carlo errors are suggested for one rate: ``rates`` and ``errs`` of its peaks (same unit). Returns dict(n = peaks with a rate and an
    error, flagged = peaks with sd >= flag x |R|, suggest = flagged > frac x n)."""
    n = k = 0
    for r, e in zip(rates, errs):
        if r is None or e is None or not np.isfinite(r) or not np.isfinite(e) or r == 0:
            continue
        n += 1
        k += abs(e) >= flag * abs(r)
    return dict(n=n, flagged=int(k), suggest=bool(n and k > frac * n))


def _relax_fun_b(model, t, P):
    """_relax_fun for many parameter sets at once: P (N, k) -> (N, len(t))"""
    a, R = P[:, 0:1], P[:, 1:2]
    if model == "exp":
        return a * np.exp(R * t)
    if model == "exp_off":
        return a * np.exp(-R * t) + P[:, 2:3]
    if model == "sat":
        return a * (1 - np.exp(-R * t))
    return a * (1 - P[:, 2:3] * np.exp(-R * t))


def _mc_relax(model, t, p, sg, n=MC_TRIALS, seed=MC_SEED, iters=60):
    """Monte Carlo errors of a relaxation fit: ``n`` data sets = the fitted curve + Gaussian noise of each point's own sd ``sg``, each fitted
    again (Levenberg-Marquardt on all data sets at once, from the best fit). Returns (parameter sets of the fits that converged (N, k), number failed)."""
    rng = np.random.default_rng(seed)
    t = np.asarray(t, float)
    sg = np.asarray(sg, float)
    p = np.asarray(p, float)
    sc = np.where(np.abs(p) > 0, np.abs(p), 1.0)                    # parameters scaled to about 1 (a ~ 1e10, R ~ 1e-3)
    Y = _relax_fun_b(model, t, p[None, :]) + rng.normal(0.0, 1.0, (n, t.size)) * sg
    Q = np.tile(p / sc, (n, 1))
    lam = np.full(n, 1e-3)
    nonneg = model != "exp"                                        # a rate is not negative (as the fit itself)

    def res(Qx):
        return (_relax_fun_b(model, t, Qx * sc) - Y) / sg

    r = res(Q)
    cost = np.sum(r * r, axis=1)
    k = p.size
    for _ in range(iters):
        J = np.empty((n, t.size, k))
        for j in range(k):
            h = 1e-6 * np.maximum(np.abs(Q[:, j]), 1.0)
            Qh = Q.copy()
            Qh[:, j] += h
            J[:, :, j] = (res(Qh) - r) / h[:, None]
        A = np.einsum("nij,nik->njk", J, J)
        g = np.einsum("nij,ni->nj", J, r)
        D = np.einsum("njj->nj", A)
        A2 = A + (lam[:, None] * np.maximum(D, 1e-30))[:, :, None] * np.eye(k)[None]
        try:
            dq = -np.linalg.solve(A2, g[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            break
        Qn = Q + dq
        if nonneg:
            Qn[:, 1] = np.maximum(Qn[:, 1], 0.0)
        rn = res(Qn)
        cn = np.sum(rn * rn, axis=1)
        ok = np.isfinite(cn) & (cn < cost)
        Q[ok], r[ok], lam[ok] = Qn[ok], rn[ok], lam[ok] / 3.0
        dc = np.where(ok, (cost - cn) / np.maximum(cost, 1e-300), 0.0)
        cost[ok] = cn[ok]
        lam[~ok] = np.minimum(lam[~ok] * 4.0, 1e12)
        if np.all((~ok & (lam > 1e8)) | (ok & (dc < 1e-12))):
            break
    P = Q * sc
    # a fit has failed when it did not get near its data: chi2 far above what the noise gives (expected about the number of points)
    good = np.all(np.isfinite(P), axis=1) & np.isfinite(cost) & (cost < 10.0 * t.size + 100.0)
    if model != "exp":
        good &= P[:, 1] > 0
    return P[good], int(n - good.sum())


def fit_relax(t, y, sigma=None, model="exp", errors="covariance"):
    """Fit a relaxation model (see ``RELAX_MODELS``) to all points, the delay 0 included. Returns dict(model, a, a_err, rate, rate_err,
    T = 1/rate, c or k (offset / inversion factor), b = -rate for 'exp', rmse, n, t_used, pred, curve): R in the inverse unit of ``t``.
    ``errors``: 'covariance' (default) or 'monte_carlo' (MC_TRIALS data sets, asked for by the user; err_method says which was used)."""
    if model not in RELAX_MODELS:
        raise ValueError(f"unknown model {model!r}")
    if errors not in ("covariance", "monte_carlo"):
        raise ValueError(f"unknown errors {errors!r}")
    t, y = np.asarray(t, float), np.asarray(y, float)
    sg = np.ones_like(y) if sigma is None else np.broadcast_to(np.asarray(sigma, float), y.shape)
    ok = np.isfinite(y) & np.isfinite(t)
    if ok.sum() < (4 if model in ("exp_off", "inv") else 3):
        raise ValueError(f"at least {4 if model in ('exp_off', 'inv') else 3} delays are needed")
    span = float(np.ptp(t[ok]) or 1.0)
    ymax, ymin = float(np.nanmax(y[ok])), float(np.nanmin(y[ok]))
    if model == "exp":
        pos = ok & (y > 0)          # start values from a log-linear fit on the positive points
        if pos.sum() >= 2 and np.ptp(t[pos]) > 0:
            b0, c0 = np.polyfit(t[pos], np.log(y[pos]), 1)
            p0 = [float(np.exp(c0)), b0]
        else:
            p0 = [ymax, -1.0 / span]
    elif model == "exp_off":
        p0 = [ymax - ymin, 3.0 / span, ymin]
    elif model == "sat":
        p0 = [ymax, 3.0 / span]
    else:
        p0 = [ymax, 3.0 / span, 2.0]
    xs_ = [abs(v) or 1.0 for v in p0]

    def resid(p):
        return (_relax_fun(model, t[ok], p) - y[ok]) / sg[ok]
    lo = [-np.inf] * len(p0)
    hi = [np.inf] * len(p0)
    if model != "exp":
        lo[1] = 0.0                  # a rate is not negative
    r = least_squares(resid, p0, x_scale=xs_, bounds=(lo, hi))
    e = _errors(r, int(ok.sum()), sigma is not None)
    # with given point errors the covariance is not scaled by the misfit, so a curve that misses
    # its points by more than their errors (ICV84 R2 L25: chi2/dof 4.6) got too small an error; now sd x sqrt(chi2/dof) when chi2/dof > 1, else unchanged
    dof = int(ok.sum()) - len(r.x)
    chi2_dof = float(2.0 * r.cost / dof) if sigma is not None and dof > 0 else None
    err_scale = float(np.sqrt(chi2_dof)) if chi2_dof is not None and chi2_dof > 1 else 1.0
    e = e * err_scale
    p = r.x
    # Monte Carlo errors, only when asked (errors='monte_carlo'): data sets = the fitted curve + Gaussian noise of each point's own sd (x the same misfit
    # scale), each fitted again; the sd of each parameter = half its 16-84 % range (1 sd for a normal distribution; a few runaway fits of weak data do not
    # dominate it). Fewer than 20 converged fits: the covariance errors are kept and err_note says so
    mc = dict(err_method="covariance")
    if errors == "monte_carlo":
        pt_sd = sg[ok] * err_scale if sigma is not None else np.full(int(ok.sum()), np.sqrt(2.0 * r.cost / dof) if dof > 0 else np.nan)
        cov_rate_err = float(e[1])
        if dof > 0 and np.all(np.isfinite(pt_sd)) and np.all(pt_sd > 0):
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):      # a runaway trial overflows; it is counted as failed or lands in the tails
                Pm, nfail = _mc_relax(model, t[ok], p, pt_sd)
        else:
            Pm, nfail = np.empty((0, len(p))), MC_TRIALS
        if len(Pm) >= 20:
            q16, q84 = np.percentile(Pm, [16, 84], axis=0)
            mc_sd = (q84 - q16) / 2.0
            rates = -Pm[:, 1] if model == "exp" else Pm[:, 1]
            lo, hi = np.percentile(rates, [16, 84])
            mc.update(err_method="monte_carlo", rate_err_cov=_num(cov_rate_err), rate_mc_lo=_num(lo), rate_mc_hi=_num(hi), mc_n=int(len(Pm)), mc_failed=nfail)
            e = np.where(np.isfinite(mc_sd), mc_sd, e)
        else:
            mc.update(err_note="Monte Carlo not possible (%d of %d fits failed); covariance error kept" % (nfail, MC_TRIALS))
    rate, rate_err = (-p[1], e[1]) if model == "exp" else (p[1], e[1])
    pred = _relax_fun(model, t, p)
    tt = np.linspace(min(0.0, float(np.nanmin(t[ok]))), float(np.nanmax(t[ok])) * 1.05, 80)
    out = dict(model=model, a=_num(p[0]), a_err=_num(e[0]), i0=_num(p[0]), i0_err=_num(e[0]),
               rate=_num(rate), rate_err=_num(rate_err),
               T=_num(1.0 / rate) if rate > 0 else None,
               T_err=_num(rate_err / rate ** 2) if rate > 0 and np.isfinite(rate_err) else None,
               rmse=_num(np.sqrt(np.mean((pred[ok] - y[ok]) ** 2))), n=int(ok.sum()),
               chi2_dof=_num(chi2_dof) if chi2_dof is not None else None, err_scale=_num(err_scale),
               **mc,
               t_used=[_num(v) for v in t[ok]], pred=[_num(v) for v in pred],
               curve=dict(x=[float(v) for v in tt], y=[float(v) for v in _relax_fun(model, tt, p)]))
    if model == "exp":
        out.update(b=_num(p[1]), b_err=_num(e[1]))
    elif model == "exp_off":
        out.update(c=_num(p[2]), c_err=_num(e[2]))
    elif model == "inv":
        out.update(k=_num(p[2]), k_err=_num(e[2]))
    return out


def fit_batch(kind, b):
    """Fit many peaks at once. ``kind`` 'kd' (b: P, L, series) or 'relax' (b: t, series, sigma); returns one dict per series
    (``error`` instead of the fit when it fails), without the predicted curves."""
    nan = lambda v: [np.nan if t is None else float(t) for t in v]
    out = []
    for y in b["series"]:
        try:
            if kind == "kd":
                r = fit_kd(nan(b["P"]), nan(b["L"]), nan(y), b.get("sigma"))
            else:
                sg = b["sigmas"][len(out)] if b.get("sigmas") else b.get("sigma")          # an uncertainty for every point of every peak (the line shape fit), else one per spectrum
                r = fit_relax(nan(b["t"]), nan(y), nan(sg) if (b.get("sigmas") and sg is not None) else sg, b.get("model", "exp"), b.get("errors") or "covariance")
            r.pop("pred", None)
            r.pop("curve", None)
        except Exception as e:      # a bad peak must not stop the others
            r = dict(error=f"{type(e).__name__}: {e}")
        out.append(r)
    return out


def _peak_height(spec, w1, w2, r1, r2, centre=None):
    """Height of the strongest point within ``r1`` (indirect) / ``r2`` (direct) ppm of (w1, w2), or at ``centre`` = (i, j) when given.
    Returns (height, i, j); height is the data value (real) at that point."""
    d = np.real(spec.data)
    a1, a2 = spec.axes[0], spec.axes[1]
    if centre is None:
        i0, j0 = a1.ppm_to_pt(w1), a2.ppm_to_pt(w2)
        di, dj = max(1, int(round(r1 / a1.dppm))), max(1, int(round(r2 / a2.dppm)))
        i_lo, i_hi, j_lo, j_hi = max(0, i0 - di), min(d.shape[0], i0 + di + 1), max(0, j0 - dj), min(d.shape[1], j0 + dj + 1)
        if i_lo >= i_hi or j_lo >= j_hi:
            return None, None, None
        blk = d[i_lo:i_hi, j_lo:j_hi]
        k = np.unravel_index(np.argmax(blk), blk.shape)
        i, j = i_lo + int(k[0]), j_lo + int(k[1])
    else:
        i, j = centre
    return float(d[i, j]), i, j


def _name_tag(name: str):
    """'ref' or 'sat' when a file name carries a clear tag (Pheasant NMR writes <n>-REF-... and <n>-NOE-...), else None."""
    import os, re
    base = os.path.basename(name or "")
    ref = re.search(r"(?i)(^|[^a-z])(ref|reference)([^a-z]|$)", base) is not None
    sat = re.search(r"(?i)(^|[^a-z])(noe|sat|satur[a-z]*)([^a-z]|$)", base) is not None
    return "ref" if ref and not sat else "sat" if sat and not ref else None


def guess_noe_roles(a, b, name_a: str = "", name_b: str = ""):
    """Which of two spectra is the reference and which the saturated (NOE) one?

    1. file names with a clear tag (``-REF-`` / ``-NOE-``, ``reference`` / ``sat``);
    2. the peak heights: the 1H-15N NOE of backbone amides is below 1, so the spectrum whose strong peaks are lower for most peaks is
       the saturated one (assumes equal scans and receiver gain; picks peaks on the higher of the two);
    3. otherwise the first is taken as the reference.
    Returns dict(ref='a'|'b', basis, detail, conflict, frac, ratio, peaks, confidence)."""
    from scipy.ndimage import maximum_filter
    ta, tb = _name_tag(name_a), _name_tag(name_b)
    by_name = ("a" if (ta == "ref" and tb != "ref") or (tb == "sat" and ta != "sat") else
               "b" if (tb == "ref" and ta != "ref") or (ta == "sat" and tb != "sat") else None)
    data, frac, ratio, n, conf = None, None, None, 0, "none"
    da, db = np.abs(np.real(a.data)), np.abs(np.real(b.data))
    if da.shape == db.shape:
        top = np.maximum(da, db)
        noise = float(np.median(top) / 0.6745) or 1e-30
        pk = (top == maximum_filter(top, size=5)) & (top > 30 * noise)
        n = int(pk.sum())
        if n >= 8:
            frac = float(np.mean(da[pk] > db[pk]))                 # share of peaks higher in a
            ratio = float(np.median(da[pk] / np.maximum(db[pk], 1e-30)))
            margin = abs(frac - 0.5) * 2
            conf = "clear" if margin >= 0.6 else "probable" if margin >= 0.3 else "uncertain"
            if conf != "uncertain":
                data = "a" if frac > 0.5 else "b"
    out = dict(frac=frac, ratio=ratio, peaks=n, confidence=conf, conflict=False)
    dtxt = (f"{100 * max(frac, 1 - frac):.0f}% of {n} strong peaks are higher in the {'first' if frac > 0.5 else 'second'} spectrum"
            if frac is not None else "too few strong peaks to compare")
    if by_name:
        out.update(ref=by_name, basis="file names")
        out["conflict"] = bool(data and data != by_name)
        out["detail"] = "the file names say which is which" + (f"; but {dtxt} (the saturated one is usually the lower)" if out["conflict"] else "")
    elif data:
        out.update(ref=data, basis="peak heights", detail=dtxt + f" ({conf}); the saturated spectrum is the lower one")
    else:
        out.update(ref="a", basis="list order", detail="no clear evidence (" + dtxt + "): the first spectrum is taken as the reference")
    return out


def estimate_list_shift(spec, peaks, max_h=0.15, max_n=2.0, tol_h=0.02, tol_n=0.2, thr=None, seed=0):
    """Same as ``_estimate_list_shift``; ``thr`` (maxima above thr x noise) is tried at 10, 30, 100 and 300 when not given, because a low threshold
    admits noise maxima that match a list by chance and hide a real shift, while a high one loses weak peaks. The result with a significant shift
    and the largest margin over chance wins; if none is significant the lowest threshold is reported."""
    if thr is not None:
        return _estimate_list_shift(spec, peaks, max_h, max_n, tol_h, tol_n, float(thr), seed)
    best = None
    for t in (10.0, 30.0, 100.0, 300.0):
        r = _estimate_list_shift(spec, peaks, max_h, max_n, tol_h, tol_n, t, seed)
        key = (r["significant"], r["matched"] - r["chance"] if r["significant"] else 0)
        if best is None or key > best[0]:
            best = (key, r)
    return best[1]


def _estimate_list_shift(spec, peaks, max_h=0.15, max_n=2.0, tol_h=0.02, tol_n=0.2, thr=10.0, seed=0):
    """Is a peak list (from another spectrum) systematically shifted against this spectrum, and by how much?

    The local maxima of the spectrum (5 x 5 window, above ``thr`` x noise, parabola-refined) are paired with every list peak within
    +-``max_h`` ppm (1H) / +-``max_n`` ppm (15N); each pair is a vote for the displacement maximum - list peak. The displacement that the
    largest number of *different* list peaks agree on (within ``tol_h`` / ``tol_n``) is the candidate; it is refined as the median
    displacement of the list peaks that find a maximum within the tolerance (nearest one). To tell a real shift from chance, the number of
    matched peaks is compared with the number at zero shift and with random shifts in the same window.

    Returns dict(dh, dn (ppm to ADD to the list positions: 1H, 15N), n, matched, matched_zero, chance (95th percentile of random shifts),
    spread_h, spread_n (robust sd of the residuals, ppm), significant, note). Nothing is changed in the list."""
    from scipy.ndimage import maximum_filter
    from scipy.spatial import cKDTree
    d = np.real(spec.data)
    a1, a2 = spec.axes[0], spec.axes[1]
    noise = float(np.median(np.abs(d)) / 0.6745) or 1e-30
    mx = (d == maximum_filter(d, size=5)) & (d > thr * noise)
    mx[:2, :] = mx[-2:, :] = False
    mx[:, :2] = mx[:, -2:] = False
    ii, jj = np.nonzero(mx)
    out = dict(dh=0.0, dn=0.0, n=len(peaks), matched=0, matched_zero=0, chance=0, spread_h=None, spread_n=None, significant=False,
               maxima=int(len(ii)), tol_h=tol_h, tol_n=tol_n, max_h=max_h, max_n=max_n)
    if len(peaks) < 6 or len(ii) < 6:
        out["note"] = "too few list peaks or spectrum maxima to look for a shift"
        return out
    di = np.array([_parabola(d[i - 1, j], d[i, j], d[i + 1, j]) for i, j in zip(ii, jj)])
    dj = np.array([_parabola(d[i, j - 1], d[i, j], d[i, j + 1]) for i, j in zip(ii, jj)])
    mn = a1.hi_ppm - (ii + di) * a1.dppm                                  # 15N of the maxima
    mh = a2.hi_ppm - (jj + dj) * a2.dppm                                  # 1H
    pn = np.array([float(p["w1"]) for p in peaks])
    ph = np.array([float(p["w2"]) for p in peaks])
    scale = np.array([tol_h, tol_n])
    mxy = np.c_[mh, mn] / scale
    tree = cKDTree(mxy)

    def matched_at(sh, sn):
        dist, _ = tree.query(np.c_[ph + sh, pn + sn] / scale, p=np.inf)
        return int((dist <= 1.0).sum())

    # votes: displacements (maximum - peak) inside the search window, one vector per pair
    vec, who = [], []
    for k in range(len(peaks)):
        idx = np.nonzero((np.abs(mh - ph[k]) <= max_h) & (np.abs(mn - pn[k]) <= max_n))[0]
        for m in idx:
            vec.append((mh[m] - ph[k], mn[m] - pn[k]))
            who.append(k)
    out["matched_zero"] = matched_at(0.0, 0.0)
    if not vec:
        out["note"] = "no spectrum maximum within the search window of any list peak"
        return out
    vec, who = np.array(vec), np.array(who)
    vt = cKDTree(vec / scale)
    best, bc = -1, None
    for v in vec:                                                          # candidate = a displacement that occurs
        nb = vt.query_ball_point(v / scale, r=1.0, p=np.inf)
        c = len(set(who[nb]))
        if c > best or (c == best and np.hypot(*(v / scale)) < np.hypot(*(bc / scale))):
            best, bc = c, v
    # refine: the nearest maximum of every list peak at the candidate shift, median displacement
    dist, near = tree.query(np.c_[ph + bc[0], pn + bc[1]] / scale, p=np.inf)
    ok = dist <= 1.0
    rh, rn = mh[near[ok]] - ph[ok], mn[near[ok]] - pn[ok]
    dh, dn = float(np.median(rh)), float(np.median(rn))
    out.update(dh=dh, dn=dn, matched=matched_at(dh, dn),
               spread_h=float(1.4826 * np.median(np.abs(rh - dh))) if rh.size else None,
               spread_n=float(1.4826 * np.median(np.abs(rn - dn))) if rn.size else None)
    rng = np.random.default_rng(seed)
    rand = [matched_at(rng.uniform(-max_h, max_h), rng.uniform(-max_n, max_n)) for _ in range(300)]
    out["chance"] = float(np.percentile(rand, 95))
    n = len(peaks)
    gain = out["matched"] - out["matched_zero"]
    small = abs(dh) < 0.5 * tol_h and abs(dn) < 0.5 * tol_n
    out["significant"] = bool(out["matched"] >= max(5, 0.25 * n) and out["matched"] > out["chance"] + 3 and gain >= max(3, 0.1 * n) and not small)
    if small or (out["matched_zero"] >= max(5, 0.25 * n) and gain < max(3, 0.1 * n)):
        out["note"] = "the list already fits the spectrum: no systematic shift"
    elif out["significant"]:
        out["note"] = (f"{out['matched']} of {n} list peaks have a maximum within {tol_h:g} ppm (1H) / {tol_n:g} ppm (15N) after the shift, "
                       f"{out['matched_zero']} before; random shifts in the same window give at most {out['chance']:.0f}")
    else:
        out["note"] = ("no clear systematic shift: the best displacement matches only "
                       f"{out['matched']} of {n} peaks (random shifts: up to {out['chance']:.0f}); the list may belong to a different state, or too few peaks agree")
    return out


def noe_ratio(ref, noe, peaks, r1=0.3, r2=0.03):
    """Heteronuclear NOE per peak: I(NOE) / I(reference). ``ref`` and ``noe`` are 2D Spectrum objects (same grid), ``peaks`` dicts
    with w1 (15N ppm) and w2 (1H ppm) and optionally assign / res (a Poky or CSV list). The position is searched in the reference
    spectrum within +-r1 / r2 ppm and the same point is read in the NOE spectrum (so that both heights belong to the same signal). The
    uncertainty is propagated from the noise of the two spectra (median |x| / 0.6745), as in the browser. Returns (rows, summary)."""
    nr = float(np.median(np.abs(ref.data)) / 0.6745)
    nn = float(np.median(np.abs(noe.data)) / 0.6745)
    rows = []
    for p in peaks:
        hr, i, j = _peak_height(ref, p["w1"], p["w2"], r1, r2)
        if hr is None:
            rows.append(dict(p, ratio=None, err=None, note="outside the spectrum"))
            continue
        hn = _peak_height(noe, 0, 0, 0, 0, centre=(i, j))[0]
        a1, a2 = ref.axes[0], ref.axes[1]
        w1, w2 = float(a1.hi_ppm - a1.dppm * i), float(a2.hi_ppm - a2.dppm * j)
        ok = hr > 0 and hr > 3 * nr
        ratio = hn / hr if ok else None
        err = abs(ratio) * float(np.hypot(nn / (hn or 1e-30), nr / hr)) if ok and hn else (nn / hr if ok else None)
        rows.append(dict(p, h1=w1, h2=w2, ref=hr, noe=hn, ratio=ratio, err=err, note="" if ok else "weak in the reference spectrum"))
    good = [r["ratio"] for r in rows if r.get("ratio") is not None]
    summary = dict(n=len(rows), used=len(good), median=float(np.median(good)) if good else None,
                   mean=float(np.mean(good)) if good else None, std=float(np.std(good, ddof=1)) if len(good) > 1 else None,
                   noise_ref=nr, noise_noe=nn)
    if summary["median"] is not None and summary["median"] > 1.0:
        summary["warn"] = ("median ratio > 1: for a heteronuclear NOE (backbone amides have 0 < NOE < 1) this means the reference and the experimental "
                           f"(saturated) spectrum are probably swapped (the ratio would be {1 / summary['median']:.2f})")
    return rows, summary


def _parabola(y0, y1, y2):
    d = y0 - 2 * y1 + y2
    if d >= 0:                       # not a maximum (flat or a valley): no refinement
        return 0.0
    return float(np.clip(0.5 * (y0 - y2) / d, -0.5, 0.5))


def _noise_of(spec):
    """Noise of a spectrum, as the viewer does it: median of |x| over the 0.6745 (robust, the signals are few)."""
    return float(np.median(np.abs(np.real(spec.data))) / 0.6745)


def _parabola_sd(y0, y1, y2, sigma):
    """Standard deviation, in points, of the vertex offset of ``_parabola`` when each of the three points has independent noise ``sigma``
    (error propagation of d = 0.5 (y0 - y2) / (y0 - 2 y1 + y2)); None where ``_parabola`` does not refine (not a maximum)."""
    D = y0 - 2 * y1 + y2
    if D >= 0 or not sigma:
        return None
    N = 0.5 * (y0 - y2)
    g = ((0.5 * D - N) / D ** 2, 2 * N / D ** 2, (-0.5 * D - N) / D ** 2)
    return float(sigma * np.sqrt(sum(x * x for x in g)))


def _position_sd_hz(spec, i, j, sigma, sf):
    """Uncertainty (Hz) of the position of the maximum at row ``i``, column ``j`` along the direct (last) axis from the noise of the spectrum
    (``sigma``, same units as the data): the three-point vertex used for the position is propagated. None at an edge or at a non-maximum."""
    d = np.real(spec.data)
    if not 0 < j < d.shape[1] - 1:
        return None
    sd = _parabola_sd(d[i, j - 1], d[i, j], d[i, j + 1], sigma)
    return None if sd is None else float(sd * abs(spec.axes[1].dppm) * sf)


def _refined(spec, i, j):
    """(ppm1, ppm2) of the point (i, j) with parabolic interpolation along both axes."""
    d = np.real(spec.data)
    a1, a2 = spec.axes[0], spec.axes[1]
    s1 = _parabola(d[i - 1, j], d[i, j], d[i + 1, j]) if 0 < i < d.shape[0] - 1 else 0.0
    s2 = _parabola(d[i, j - 1], d[i, j], d[i, j + 1]) if 0 < j < d.shape[1] - 1 else 0.0
    return float(a1.hi_ppm - a1.dppm * (i + s1)), float(a2.hi_ppm - a2.dppm * (j + s2))


_HEIGHT_WIN_PPM = {"1H": 0.03, "15N": 0.4, "13C": 0.4}


def _fwhm_points(prof, k, half, limit):
    """Full width at half height, in points, of the profile around the maximum at ``k`` (linear interpolation on both flanks, at most ``limit`` points away);
    when only one flank falls below the half height its width is doubled; None when neither does."""
    n = len(prof)

    def flank(step):
        for m in range(1, limit + 1):
            j = k + step * m
            if j < 0 or j >= n:
                return None
            if prof[j] < half:
                y0, y1 = prof[j - step], prof[j]
                return (m - 1) + (y0 - half) / (y0 - y1) if y0 != y1 else float(m)
        return None
    lo, hi = flank(-1), flank(1)
    if lo is None and hi is None:
        return None
    if lo is None or hi is None:
        return 2.0 * (lo if hi is None else hi)
    return lo + hi


def read_peak_heights(spec, peaks, axes, win_ppm=None, with_lw=True, with_volume=False):
    """Height (and an estimate of the line widths) of peaks of a 2D spectrum, read at their positions.

    ``peaks``: list of positions, one ppm value per entry of ``axes`` (the axis labels, for example ``["1H", "15N"]``; the spectrum axes are found by label).
    The highest point (the largest absolute value, sign kept) inside a window around the position is the height; the positions are not moved. The
    window is +-0.03 ppm in 1H and +-0.4 ppm in 15N / 13C unless ``win_ppm`` (dict label -> ppm) says otherwise. ``height_err`` is the noise of the spectrum
    (median absolute value / 0.6745), the convention of the other noise-limited errors. The line width is the full width at half height along each axis
    through that point in Hz (an estimate: sampled on the points of the spectrum, no lineshape fit), None when the half height is not reached.
    ``with_volume``: the volume is the sum of the points in a box around the maximum that is 3 x the full width at half height wide along each axis (the window
    when a width is not found), signed like the peak, in the units of the spectrum x points, no baseline subtracted: an estimate that the tails outside the
    box (a Lorentzian keeps about 80 % of its volume inside) and a close neighbour change.
    Each result: dict(height, height_err, sn, offset (ppm per axis: maximum minus listed position), edge (the maximum is at the edge of the window), lw_hz (per axis) or None, volume or None)."""
    d = np.real(spec.data)
    if d.ndim != 2:
        raise ValueError("heights are read from 2D spectra (this one has %d dimensions)" % d.ndim)
    idx = []
    for lab in axes:
        k = next((i for i, a in enumerate(spec.axes) if a.label == lab), None)
        if k is None:
            raise ValueError(f"the spectrum has no {lab} axis (it has {', '.join(a.label for a in spec.axes)})")
        idx.append(k)
    if len(set(idx)) != 2 or len(idx) != 2:
        raise ValueError("a 2D table is needed")
    noise = float(np.median(np.abs(d)) / 0.6745) or 1e-30
    wp = dict(_HEIGHT_WIN_PPM)
    wp.update(win_ppm or {})
    out = []
    for pos in peaks:
        pt = [spec.axes[k].ppm_to_pt(p) for k, p in zip(idx, pos)]
        half = [max(1, int(round(wp.get(lab, 0.1) / spec.axes[k].dppm))) for lab, k in zip(axes, idx)]
        sl = [slice(max(0, c - h), min(spec.axes[k].n, c + h + 1)) for c, h, k in zip(pt, half, idx)]
        if any(s.start >= s.stop for s in sl):
            out.append(dict(height=None, height_err=None, sn=None, offset=None, edge=False, lw_hz=None, volume=None))
            continue
        sub = d[sl[0], sl[1]] if idx == [0, 1] else d[sl[1], sl[0]].T          # sub[i, j]: i along axes[0] of the table, j along axes[1]
        flat = int(np.argmax(np.abs(sub)))
        i, j = np.unravel_index(flat, sub.shape)
        h = float(sub[i, j])
        gi, gj = sl[0].start + i, sl[1].start + j                              # point of the maximum, in the order of ``axes``
        g = [gi, gj]
        off = [float(spec.axes[k].hi_ppm - spec.axes[k].dppm * gg - p) for k, gg, p in zip(idx, g, pos)]
        edge = i in (0, sub.shape[0] - 1) or j in (0, sub.shape[1] - 1)
        lw = None
        fw = [None, None]
        if (with_lw or with_volume) and h != 0:
            lw = []
            for n, k in enumerate(idx):
                fixed = g[1 - n]                                                    # the profile along spectrum axis k, the other index fixed at the maximum
                prof = (d[fixed, :] if k == 1 else d[:, fixed]) * (1.0 if h > 0 else -1.0)
                w = _fwhm_points(prof, g[n], abs(h) / 2.0, max(3, 3 * half[n]))
                fw[n] = w
                lw.append(None if w is None else float(w * spec.axes[k].dppm * spec.axes[k].obs_mhz))
        vol = None
        if with_volume and h != 0:
            sl2 = []
            for n, k in enumerate(idx):
                r = int(np.ceil(1.5 * fw[n])) if fw[n] else half[n]
                sl2.append(slice(max(0, g[n] - r), min(spec.axes[k].n, g[n] + r + 1)))
            vol = float(np.sum(d[sl2[0], sl2[1]] if idx == [0, 1] else d[sl2[1], sl2[0]]))
        out.append(dict(height=h, height_err=noise, sn=abs(h) / noise, offset=off, edge=bool(edge), lw_hz=lw if with_lw else None, volume=vol))
    return out


def refine_peak_positions(spec, peaks, axes, win_ppm=None):
    """Optimized centre of each peak of a 2D spectrum, from a lineshape fit around its maximum.

    Start: the highest point near the listed position (``read_peak_heights``). Fit: a product of two Lorentzians plus a constant to the points around that
    maximum (+-1.5 full widths, at least 3 points), amplitude, centre and half width of each axis free (least squares); the centre may move at most 2 points from the
    maximum, the amplitude within 0.5 ... 8 x the height and each width within 0.2 ... 3 x the
    width estimated from the half height. A line of only two or three points in a dimension gives its centre well but its width and amplitude poorly. Only the position is the result that matters here: the centre falls between the points of the
    spectrum, so it is not limited by the digital resolution. A fit that ends at a bound, fails, or whose residual is above half the amplitude is reported
    with ``ok`` False and the listed position is kept. A close neighbour inside the fitted points pulls the centre towards it.

    Each result: dict(why (None, else the reason it was not moved), pos (ppm per axis: the optimized centre, else the listed one), moved (ppm per axis, optimized minus listed), ok, rmse_rel (rms residual / amplitude),
    height (fitted amplitude), lw_hz (per axis, from the fitted widths))."""
    from scipy.optimize import least_squares
    base = read_peak_heights(spec, peaks, axes, win_ppm=win_ppm, with_lw=True)
    idx = [next(i for i, a in enumerate(spec.axes) if a.label == lab) for lab in axes]
    d = np.real(spec.data)
    D = d if idx == [0, 1] else d.T
    ax = [spec.axes[k] for k in idx]
    out = []
    for pos, b in zip(peaks, base):
        keep = dict(pos=[float(p) for p in pos], moved=[0.0, 0.0], ok=False, rmse_rel=None, height=None, lw_hz=None, why="outside the spectrum")
        if b["height"] is None or b["height"] == 0:
            out.append(keep)
            continue
        g = [ax[n].ppm_to_pt(pos[n]) + int(round(-b["offset"][n] / ax[n].dppm)) * 0 for n in range(2)]
        g = [int(round((ax[n].hi_ppm - (pos[n] + b["offset"][n])) / ax[n].dppm)) for n in range(2)]          # point of the maximum
        fw = [(b["lw_hz"][n] / (ax[n].dppm * ax[n].obs_mhz)) if b["lw_hz"] and b["lw_hz"][n] else 2.0 for n in range(2)]
        r = [max(3, int(np.ceil(1.5 * fw[n]))) for n in range(2)]
        lo = [max(0, g[n] - r[n]) for n in range(2)]
        hi = [min(ax[n].n, g[n] + r[n] + 1) for n in range(2)]
        sgn = 1.0 if b["height"] > 0 else -1.0
        P = sgn * D[lo[0]:hi[0], lo[1]:hi[1]]
        if P.shape[0] < 5 or P.shape[1] < 5:
            keep["why"] = "too close to the edge of the spectrum"
            out.append(keep)
            continue
        ii, jj = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]), indexing="ij")
        A0 = abs(b["height"])

        def model(p):
            A, ci, cj, wi, wj, off = p
            return A / (1 + ((ii - ci) / wi) ** 2) / (1 + ((jj - cj) / wj) ** 2) + off

        p0 = [A0, float(g[0]), float(g[1]), max(0.5, fw[0] / 2), max(0.5, fw[1] / 2), 0.0]
        w0 = [max(0.5, fw[0] / 2), max(0.5, fw[1] / 2)]                       # half widths from the width at half height: the fit may vary them by a factor of 2
        lb = [0.5 * A0, g[0] - 2.0, g[1] - 2.0, 0.2 * w0[0], 0.2 * w0[1], -0.3 * A0]
        ub = [8.0 * A0, g[0] + 2.0, g[1] + 2.0, 3.0 * w0[0], 3.0 * w0[1], 0.3 * A0]
        try:
            f = least_squares(lambda p: (model(p) - P).ravel(), p0, bounds=(lb, ub), x_scale=[A0, 1, 1, 1, 1, A0])
        except Exception:
            keep["why"] = "the fit failed"
            out.append(keep)
            continue
        A, ci, cj, wi, wj, off = f.x
        rmse = float(np.sqrt(np.mean((model(f.x) - P) ** 2)) / A) if A else None
        at_bound = abs(ci - g[0]) > 1.98 or abs(cj - g[1]) > 1.98 or A <= lb[0] * 1.001 or A >= ub[0] * 0.999
        new = [float(ax[0].hi_ppm - ax[0].dppm * ci), float(ax[1].hi_ppm - ax[1].dppm * cj)]
        ok = bool(f.success and not at_bound and rmse is not None and rmse < 0.5)
        why = None if ok else ("the fit failed" if not f.success else "the centre or the amplitude ran into its limit (a close neighbour)" if at_bound else "the fit does not describe the peak (residual above half the amplitude)")
        out.append(dict(pos=new if ok else keep["pos"], moved=[new[n] - float(pos[n]) for n in range(2)] if ok else [0.0, 0.0], ok=ok, rmse_rel=rmse,
                        height=float(sgn * A), lw_hz=[float(2 * w * ax[n].dppm * ax[n].obs_mhz) for n, w in enumerate((wi, wj))], why=why, fit=[float(v) for v in f.x]))
    return out
