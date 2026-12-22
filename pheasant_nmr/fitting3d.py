"""Line shape fitting of the peaks of a 3D cube: the method of ``fitting.py`` (PINT's: peaks that overlap are fitted together, Gaussian, Lorentzian or pseudo-Voigt
shapes, positions and widths free or fixed) with three dimensions. A peak is ``h * S(z; wz) * S(y; wy) * S(x; wx)`` in points; the volume is
``h * wz * wy * wx * I^3`` (``I`` the integral of the unit line of full width 1), in (units of the cube) x points^3.

The cube is never copied as a whole: every group of overlapping peaks is fitted on a box of the cube around it. The columns of the Jacobian of a peak are
filled only within +-8 widths of the peak (a sparse matrix; a dense one for a small group), the residual stays exact.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.optimize import least_squares

from .memguard import budget
from .fitting import _shape, _shape_d, _integral, groups_of, MODELS      # noqa: F401  (MODELS is re-exported)

REACH = 8.0                 # the Jacobian of a peak is filled within this many widths (Gaussian: 4, the line is 1e-12 of its height there)
DENSE_UP_TO = 12            # a group of more peaks than this uses the sparse Jacobian itself (smaller ones are made dense)
MAX_NONLINEAR = 20          # a group of more peaks than this (a crowded cube: hundreds in one chain) is not fitted with free positions and widths but linearly: only the heights are fitted
BIG_BOX = 1_000_000         # boxes of more voxels than this get their baseline from the median
MAX_WINDOW = 24.0           # a peak is computed within at most this many points of its centre in each dimension (a very wide signal would otherwise fill millions of entries)
MAX_ENTRIES = 40_000_000    # most entries of a sparse Jacobian that is built (about 1 GB); a bigger one is refused rather than allowed to fill the memory


def _fwhm(a, centre, axis, half, limit=40):
    """Full width at half height (points, interpolated) of the line through ``centre`` along ``axis`` of |cube|; None if the half height is not reached."""
    c = [min(max(int(round(v)), 0), n - 1) for v, n in zip(centre, a.shape)]
    idx = list(c)
    idx[axis] = slice(None)
    prof = np.asarray(a[tuple(idx)], float)
    i = c[axis]
    out = []
    for step in (-1, 1):
        k = i
        while 0 <= k + step < len(prof) and abs(k - i) < limit and prof[k + step] >= half:
            k += step
        if not 0 <= k + step < len(prof):
            return None
        y0, y1 = prof[k], prof[k + step]
        out.append(abs(k - i) + (y0 - half) / (y0 - y1 if y0 != y1 else 1.0))
    return float(out[0] + out[1])


def fit(cube, pos, noise, model="gaussian", lw="group", shift_max=1.5, pad=2.0, sign=None, baseline=True, group_factor=2.5, max_group=MAX_NONLINEAR, progress=None):
    """Fit the peaks at ``pos`` (points, one triple per peak) of the 3D array ``cube``. ``lw``: ``group`` (one set of widths for the peaks of a group), ``free`` (every peak
    its own; groups of more than 30 peaks share), ``fixed`` (the first estimate of the widths is kept). A group of more than ``max_group`` peaks is fitted linearly (positions
    and widths as picked and measured, only the heights are fitted; ``fit_kind`` of its peaks is ``heights``): a nonlinear fit of hundreds of peaks needs gigabytes. Returns one dict per peak, the order of ``pos``, like
    ``fitting.fit``: height, pos (points), widths (points), volume, errors (None when not found), group, group_size, rms (the residual in units of the noise), misfit
    (as a fraction of the highest point of the box), ok, box."""
    if model not in MODELS or lw not in ("free", "group", "fixed"):
        raise ValueError("model gaussian | lorentzian | pvoigt; lw free | group | fixed")
    a = np.abs(cube)
    pos = [tuple(map(float, p)) for p in pos]
    n = len(pos)
    w0 = []
    for p in pos:
        h = float(a[tuple(min(max(int(round(v)), 0), s - 1) for v, s in zip(p, a.shape))])
        w = []
        for d in range(3):
            v = _fwhm(a, p, d, h / 2.0)
            w.append(min(max(v or 3.0, 1.5), 30.0))
        w0.append(tuple(w))
    res = [None] * n
    groups = groups_of(pos, w0, group_factor)
    for gi, idx in enumerate(groups):
        mode = "group" if (lw == "free" and len(idx) > 30) else lw
        big = len(idx) > max_group
        try:
            out = (_heights_group if big else _fit_group)(cube, [pos[i] for i in idx], [w0[i] for i in idx], noise, model, mode, shift_max, pad, None if sign is None else [sign[i] for i in idx], baseline)
        except MemoryError as e:                       # one group that is too large must not stop the others
            out = [dict(ok=False, why=str(e)) for _ in idx]
        for i, r in zip(idx, out):
            r["group"], r["group_size"] = gi, len(idx)
            r["fit_kind"] = "heights" if big else "shape"
            res[i] = r
        if progress:
            progress(gi + 1, len(groups))
    return res


def _fit_group(cube, pos, w0, noise, model, lw, shift_max, pad, sign, baseline):
    m = len(pos)
    P, W = np.array(pos), np.array(w0)
    lo = np.maximum(np.floor(P.min(axis=0) - pad * W.max(axis=0) - 1).astype(int), 0)
    hi = np.minimum(np.ceil(P.max(axis=0) + pad * W.max(axis=0) + 2).astype(int), cube.shape)
    sub = np.asarray(cube[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], dtype=np.float64)
    bl0 = 0.0
    if baseline and sub.size > BIG_BOX:                     # a big box: the constant is the median of the box (peaks are few), not a dense column of the matrix
        bl0 = float(np.median(sub))
        sub = sub - bl0
        baseline = False
    ax = [np.arange(lo[d], hi[d], dtype=float) for d in range(3)]
    shp = sub.shape
    h0 = np.array([sub[tuple(min(max(int(round(p[d])) - lo[d], 0), shp[d] - 1) for d in range(3))] for p in pos])
    sg = np.sign(h0) if sign is None else np.array(sign, float)
    sg[sg == 0] = 1.0
    hmax = max(float(np.abs(sub).max()), noise)
    share, fit_w, use_eta = lw == "group", lw != "fixed", model == "pvoigt"
    names, p0, lb, ub = [], [], [], []

    def add(nm, v, lo_, hi_):
        names.append(nm)
        p0.append(v)
        lb.append(lo_)
        ub.append(hi_)
    for k in range(m):
        add(("h", k, 0), abs(h0[k]), 0.0, 3.0 * hmax)
        for d in range(3):
            add(("p", k, d), P[k, d], P[k, d] - shift_max, P[k, d] + shift_max)
        if fit_w and not share:
            for d in range(3):
                add(("w", k, d), W[k, d], max(0.8, 0.4 * W[k, d]), 4.0 * W[k, d])
    if fit_w and share:
        for d in range(3):
            add(("w", None, d), float(np.median(W[:, d])), max(0.8, 0.4 * W[:, d].min()), 4.0 * W[:, d].max())
    if use_eta:
        add(("eta", None, 0), 0.5, 0.0, 1.0)
    if baseline:
        add(("c", None, 0), 0.0, -3 * noise - 0.1 * hmax, 3 * noise + 0.1 * hmax)
    ix = {nm: i for i, nm in enumerate(names)}
    p0, lb, ub = np.array(p0, float), np.array(lb, float), np.array(ub, float)
    span = np.where(ub > lb, ub - lb, 1.0)
    p0 = np.minimum(np.maximum(p0, lb + 1e-9 * span), np.where(ub > lb, ub - 1e-9 * span, lb))
    if len(p0) == 0 or sub.size <= len(p0):
        return [dict(ok=False, why="the region is too small") for _ in range(m)]

    reach = 4.0 if model == "gaussian" else REACH

    def width(p, k, d):
        if not fit_w:
            return W[k, d]
        return p[ix[("w", None, d)]] if share else p[ix[("w", k, d)]]

    def window(p, k):
        """The slices of the box in which peak k is computed (+-REACH widths) and the three 1D lines there."""
        sl = []
        for d in range(3):
            c, w = p[ix[("p", k, d)]] - lo[d], width(p, k, d)
            rr = min(reach * w, MAX_WINDOW)
            sl.append((max(int(np.floor(c - rr)), 0), min(int(np.ceil(c + rr)) + 1, shp[d])))
        return sl

    def image(p):
        eta = p[ix[("eta", None, 0)]] if use_eta else 0.0
        img = np.full(shp, p[ix[("c", None, 0)]] if baseline else 0.0)
        for k in range(m):
            sl = window(p, k)
            if any(b <= a_ for a_, b in sl):
                continue
            s = [_shape(ax[d][sl[d][0]:sl[d][1]] - p[ix[("p", k, d)]], width(p, k, d), model, eta) for d in range(3)]
            img[sl[0][0]:sl[0][1], sl[1][0]:sl[1][1], sl[2][0]:sl[2][1]] += sg[k] * p[ix[("h", k, 0)]] * s[0][:, None, None] * s[1][None, :, None] * s[2][None, None, :]
        return img

    mode_cache = {}

    def jacobian(p):
        eta = p[ix[("eta", None, 0)]] if use_eta else 0.0
        wins = [window(p, k) for k in range(m)]
        vol = [0 if any(b <= a_ for a_, b in sl) else int(np.prod([b - a_ for a_, b in sl])) for sl in wins]
        est = sum(vol) * (4 + (3 if fit_w else 0) + (3 if use_eta else 0)) + (sub.size if baseline else 0)         # entries of the sparse matrix
        if "dense" not in mode_cache:                                                                           # decided once for the group (least_squares wants the same kind every time)
            dmax = min(6e8, 0.15 * (budget(1.0) or 6e9))
            mode_cache["dense"] = sub.size * len(p) * 8 <= dmax or (est > 0.3 * sub.size * len(p) and sub.size * len(p) * 8 <= 2.5 * dmax)      # a dense matrix of up to 600 MB: the sparse solver (lsmr) is slower and used more memory in the tests
        dense = mode_cache["dense"]
        if not dense and est > MAX_ENTRIES * 1.5:
            raise MemoryError("a group of %d peaks is too large to fit (the matrix would need %.0f GB): raise the threshold or the contrast so that fewer peaks overlap" % (m, 24.0 * est / 2 ** 30))
        rows, cols, vals = [], [], []
        flat = None if dense else np.arange(sub.size).reshape(shp)
        D = np.zeros(shp + (len(p),)) if dense else None

        def put(col, sl, M):
            if dense:
                D[sl[0][0]:sl[0][1], sl[1][0]:sl[1][1], sl[2][0]:sl[2][1], col] += M
                return
            r = flat[sl[0][0]:sl[0][1], sl[1][0]:sl[1][1], sl[2][0]:sl[2][1]].ravel()
            rows.append(r)
            cols.append(np.full(r.size, col))
            vals.append(M.ravel())
        for k in range(m):
            sl = wins[k]
            if not vol[k]:
                continue
            h = sg[k] * p[ix[("h", k, 0)]]
            S = [_shape_d(ax[d][sl[d][0]:sl[d][1]] - p[ix[("p", k, d)]], width(p, k, d), model, eta) for d in range(3)]     # (shape, d/du, d/dw, d/deta) per dimension

            def prod(parts):
                return parts[0][:, None, None] * parts[1][None, :, None] * parts[2][None, None, :]
            base = [S[d][0] for d in range(3)]
            put(ix[("h", k, 0)], sl, sg[k] * prod(base))
            for d in range(3):
                t = list(base)
                t[d] = S[d][1]
                put(ix[("p", k, d)], sl, -h * prod(t))                       # d/dcentre = - d/du
                if fit_w:
                    t = list(base)
                    t[d] = S[d][2]
                    col = ix[("w", None, d)] if share else ix[("w", k, d)]
                    put(col, sl, h * prod(t))
                if use_eta:
                    t = list(base)
                    t[d] = S[d][3]
                    put(ix[("eta", None, 0)], sl, h * prod(t))
        if dense:
            if baseline:
                D[..., ix[("c", None, 0)]] = 1.0
            return D.reshape(sub.size, len(p)) / noise
        if baseline:
            rows.append(np.arange(sub.size))
            cols.append(np.full(sub.size, ix[("c", None, 0)]))
            vals.append(np.ones(sub.size))
        J = sparse.coo_matrix((np.concatenate(vals) / noise, (np.concatenate(rows), np.concatenate(cols))), shape=(sub.size, len(p))).tocsc()
        return J if m > DENSE_UP_TO else J.toarray()

    free = np.where(ub > lb)[0]

    def f(q):
        p = p0.copy()
        p[free] = q
        return ((image(p) - sub) / noise).ravel()

    def jac(q):
        p = p0.copy()
        p[free] = q
        return jacobian(p)[:, free]
    sol = least_squares(f, p0[free], jac=jac, bounds=(lb[free], ub[free]), x_scale=np.maximum(span[free], 1e-9) / 10.0, max_nfev=100 * len(free))
    p = p0.copy()
    p[free] = sol.x
    chi2 = float(np.sum(sol.fun ** 2))
    dof = max(sub.size - len(free), 1)
    rms = float(np.sqrt(chi2 / sub.size))
    J = sol.jac
    if sparse.issparse(J):
        J = sparse.csc_matrix(J)
        cn = np.sqrt(np.asarray(J.multiply(J).sum(axis=0)).ravel())
    else:
        cn = np.sqrt((J ** 2).sum(axis=0))
    cn[cn == 0] = 1.0                                          # the columns differ by many orders (a height of 1e10, a position of 1 point): scale before the inverse
    try:
        if sparse.issparse(J):
            Jn = J @ sparse.diags(1.0 / cn)
            A = (Jn.T @ Jn).toarray()
        else:
            A = (J / cn).T @ (J / cn)
        cov = np.linalg.pinv(A) * max(chi2 / dof, 1.0) / np.outer(cn, cn)
    except np.linalg.LinAlgError:
        cov = np.full((len(free), len(free)), np.nan)
    fpos = {int(i): k for k, i in enumerate(free)}
    eta = p[ix[("eta", None, 0)]] if use_eta else 0.0

    def vol(pp):
        e = pp[ix[("eta", None, 0)]] if use_eta else 0.0
        return np.array([pp[ix[("h", k, 0)]] * np.prod([width(pp, k, d) for d in range(3)]) * _integral(model, e) ** 3 for k in range(m)])
    v = vol(p)
    verr = np.full(m, np.nan)
    if np.all(np.isfinite(cov)):
        G = np.zeros((m, len(free)))
        for c, i in enumerate(free):
            q = p.copy()
            dq = 1e-6 * max(abs(p[i]), 1.0)
            q[i] += dq
            G[:, c] = (vol(q) - v) / dq
        verr = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", G, cov, G), 0.0))

    def err(nm):
        i = ix.get(nm)
        return float(np.sqrt(max(cov[fpos[i], fpos[i]], 0.0))) if i in fpos and np.all(np.isfinite(cov)) else None
    out = []
    for k in range(m):
        edge = any(abs(p[ix[("p", k, d)]] - P[k, d]) >= shift_max - 1e-6 for d in range(3))
        out.append(dict(ok=bool(sol.success), height=float(sg[k] * p[ix[("h", k, 0)]]), height_err=err(("h", k, 0)), pos=tuple(float(p[ix[("p", k, d)]]) for d in range(3)),
                        pos_err=tuple(err(("p", k, d)) for d in range(3)), widths=tuple(float(width(p, k, d)) for d in range(3)), volume=float(sg[k] * v[k]),
                        volume_err=(None if not np.isfinite(verr[k]) else float(verr[k])), rms=rms, misfit=float(rms * noise / max(hmax, 1e-30)), eta=float(eta) if use_eta else None,
                        at_bound=bool(edge), baseline=(float(p[ix[("c", None, 0)]]) if baseline else bl0), box=(lo.tolist(), hi.tolist())))
    return out


def _heights_group(cube, pos, w0, noise, model, lw, shift_max, pad, sign, baseline):
    """A crowded group (hundreds of peaks in one chain of overlaps): positions and widths are kept as picked and measured, only the heights (and a constant) are fitted, by
    linear least squares with a sparse matrix (each peak within +-4 widths, +-8 for a Lorentzian tail). The heights and their errors are meaningful, the volume is
    height x widths, the positions are not refined."""
    from scipy import sparse
    m = len(pos)
    P, W = np.array(pos), np.array(w0)
    reach = 4.0 if model == "gaussian" else REACH
    lo = np.maximum(np.floor(P.min(axis=0) - pad * W.max(axis=0) - 1).astype(int), 0)
    hi = np.minimum(np.ceil(P.max(axis=0) + pad * W.max(axis=0) + 2).astype(int), cube.shape)
    sub = np.asarray(cube[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], dtype=np.float64)
    bl0 = 0.0
    if baseline and sub.size > BIG_BOX:                     # a big box: the constant is the median of the box (peaks are few), not a dense column of the matrix
        bl0 = float(np.median(sub))
        sub = sub - bl0
        baseline = False
    shp = sub.shape
    flat = np.arange(sub.size).reshape(shp)
    eta = 0.5 if model == "pvoigt" else 0.0
    rows, cols, vals, n_ent = [], [], [], 0
    for k in range(m):
        sl, lines = [], []
        for d in range(3):
            c = P[k, d] - lo[d]
            rr = min(reach * W[k, d], MAX_WINDOW)
            a_, b_ = max(int(np.floor(c - rr)), 0), min(int(np.ceil(c + rr)) + 1, shp[d])
            sl.append((a_, b_))
            lines.append(_shape(np.arange(a_, b_, dtype=float) - c, W[k, d], model, eta) if b_ > a_ else np.zeros(0))
        if any(b <= a_ for a_, b in sl):
            continue
        M = lines[0][:, None, None] * lines[1][None, :, None] * lines[2][None, None, :]
        n_ent += M.size
        if n_ent > MAX_ENTRIES:
            raise MemoryError("a group of %d peaks is too large to fit: raise the threshold or the contrast so that fewer peaks overlap" % m)
        r = flat[sl[0][0]:sl[0][1], sl[1][0]:sl[1][1], sl[2][0]:sl[2][1]].ravel()
        rows.append(r)
        cols.append(np.full(r.size, k))
        vals.append(M.ravel())
    ncol = m + (1 if baseline else 0)
    if baseline:
        rows.append(np.arange(sub.size))
        cols.append(np.full(sub.size, m))
        vals.append(np.ones(sub.size))
    X = sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(sub.size, ncol)).tocsc()
    y = sub.ravel()
    A = (X.T @ X).toarray()
    b = X.T @ y
    sol = np.linalg.lstsq(A, b, rcond=None)[0]
    res = y - X @ sol
    chi2 = float(np.sum((res / noise) ** 2))
    dof = max(sub.size - ncol, 1)
    cov = np.linalg.pinv(A) * noise ** 2 * max(chi2 / dof, 1.0)
    hmax = max(float(np.abs(sub).max()), noise)
    rms = float(np.sqrt(chi2 / sub.size))
    out = []
    for k in range(m):
        h = float(sol[k])
        he = float(np.sqrt(max(cov[k, k], 0.0)))
        f = np.prod(W[k]) * _integral(model, eta) ** 3
        out.append(dict(ok=True, height=h, height_err=he, pos=tuple(float(v) for v in P[k]), pos_err=(None, None, None), widths=tuple(float(v) for v in W[k]), volume=h * f,
                        volume_err=he * f, rms=rms, misfit=float(rms * noise / hmax), eta=eta if model == "pvoigt" else None, at_bound=False,
                        baseline=(float(sol[m]) if baseline else bl0), box=(lo.tolist(), hi.tolist())))
    return out
