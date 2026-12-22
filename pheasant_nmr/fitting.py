"""Line shape fitting of the peaks of a 2D spectrum: peaks that overlap are fitted together (one group, one fit), which gives each peak its height, position, line
widths and **volume with an uncertainty**, also in crowded places where the box sum of ``analysis.read_peak_heights`` counts the neighbour twice.

The approach follows PINT (Niklasson, Lundstrom et al., J Biomol NMR 2017; peaks that overlap are grouped and fitted jointly with Gaussian, Lorentzian or Voigt
line shapes, with fixed or fitted positions and widths); the code is Pheasant NMR's own. A 2D peak is ``h * S(y; wy) * S(x; wx)`` with the 1D shape ``S`` Gaussian,
Lorentzian or pseudo-Voigt (a mix ``eta`` of Lorentzian and Gaussian of equal width), in points; the volume is in (units of the spectrum) x points x points.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

_G_INT = np.sqrt(np.pi / (4.0 * np.log(2.0)))        # integral of a unit-height Gaussian of full width 1
_L_INT = np.pi / 2.0                                  # ... of a Lorentzian of full width 1
MODELS = ("gaussian", "lorentzian", "pvoigt")


def _shape(u, w, model, eta):
    """Unit-height line of the full width at half height ``w`` at the distance ``u`` from the centre."""
    r = u / w
    g = np.exp(-4.0 * np.log(2.0) * r * r)
    if model == "gaussian":
        return g
    l = 1.0 / (1.0 + 4.0 * r * r)
    return l if model == "lorentzian" else eta * l + (1.0 - eta) * g


def _shape_d(u, w, model, eta):
    """The line shape and its derivatives with respect to the distance ``u`` (so minus the one to the centre), the width ``w`` and the mix ``eta``."""
    a = 4.0 * np.log(2.0)
    r = u / w
    g = np.exp(-a * r * r)
    dg_du = g * (-2.0 * a * r / w)
    dg_dw = g * (2.0 * a * r * r / w)
    if model == "gaussian":
        return g, dg_du, dg_dw, np.zeros_like(g)
    l = 1.0 / (1.0 + 4.0 * r * r)
    dl_dr = -8.0 * r * l * l
    dl_du, dl_dw = dl_dr / w, dl_dr * (-r / w)
    if model == "lorentzian":
        return l, dl_du, dl_dw, np.zeros_like(l)
    return eta * l + (1.0 - eta) * g, eta * dl_du + (1.0 - eta) * dg_du, eta * dl_dw + (1.0 - eta) * dg_dw, l - g


def _integral(model, eta):
    return {"gaussian": _G_INT, "lorentzian": _L_INT}.get(model, eta * _L_INT + (1.0 - eta) * _G_INT)


def fwhm_points(a: np.ndarray, centre, axis: int, half: float, limit=40):
    """Full width at half height (points, linear interpolation) of the line through ``centre`` along ``axis`` of ``a`` (|values|), None if not reached."""
    c = [int(round(x)) for x in centre]
    c = [min(max(v, 0), n - 1) for v, n in zip(c, a.shape)]
    prof = a[:, c[1]] if axis == 0 else a[c[0], :]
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


def groups_of(pos, widths, factor=2.5):
    """Indices of the peaks that overlap, as a list of lists: two peaks are in one group when they are closer than ``factor`` x the larger width in both dimensions
    (a chain of such pairs makes one group)."""
    n = len(pos)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    P = np.asarray(pos, float)
    W = np.asarray(widths, float)
    scale = np.maximum(W.max(axis=0), 1.0) * factor
    tree = cKDTree(P / scale)
    for i, j in tree.query_pairs(1.0, p=np.inf):
        if all(abs(P[i, k] - P[j, k]) <= factor * max(W[i, k], W[j, k]) for k in range(P.shape[1])):
            parent[find(i)] = find(j)
    out = {}
    for i in range(n):
        out.setdefault(find(i), []).append(i)
    return list(out.values())


SPARSE_FROM = 25         # a group of more peaks than this is fitted with a sparse Jacobian


def fit(data, pos, noise=None, model="gaussian", widths=None, lw="free", shift_max=1.5, pad=2.0, sign=None, baseline=True, errors="cov", seed=0, nmc=0, fixed_pos=False, group_factor=2.5, max_group=40,
        max_free=100):
    """Fit the peaks at ``pos`` (points, one pair (row, column) per peak) of the 2D array ``data``.

    ``widths``: first estimate of the full widths at half height (points) per peak, else measured; ``lw``: ``free`` (every peak its own widths), ``group`` (one pair of widths
    for the peaks of a group), ``fixed`` (the first estimate is kept); ``shift_max``: how far (points) a position may move; ``fixed_pos``: the positions are kept;
    ``pad``: the fit region is the box of the group plus ``pad`` x the width; ``sign``: +1 / -1 / None (from the data) per peak; ``baseline``: a constant per group.
    ``max_group``: a group of more peaks than this is fitted with shared widths whatever ``lw`` says; ``max_free``: a group of more peaks than this is fitted for the heights only, positions and widths kept (as the 3D fit does above 20; the joint fit of all positions took more than
    ten minutes, the heights 26 s;), ``heights_only`` is then True; ``errors``: ``cov`` (from the Jacobian, the noise or the residual, whichever is larger) or ``mc`` with ``nmc`` fits of data with noise added.
    Returns a list (one dict per peak, the order of ``pos``): height, pos (points), widths (points), volume, errors of these (None when not found), group, rms (of the group's residual in
    units of the noise; ``misfit``: the same as a fraction of the highest point of the region), ok."""
    d = np.asarray(data, float)
    a = np.abs(d)
    pos = [tuple(map(float, p)) for p in pos]
    n = len(pos)
    if noise is None:
        noise = float(np.median(np.abs(d - np.median(d))) / 0.6745)
    w0 = []
    for k, p in enumerate(pos):
        h = a[min(max(int(round(p[0])), 0), d.shape[0] - 1), min(max(int(round(p[1])), 0), d.shape[1] - 1)]
        if widths is not None and widths[k] is not None:
            w0.append(tuple(float(v) for v in widths[k]))
        else:
            wy, wx = fwhm_points(a, p, 0, h / 2), fwhm_points(a, p, 1, h / 2)
            w0.append((min(max(wy or 3.0, 1.5), 30.0), min(max(wx or 3.0, 1.5), 30.0)))
    res = [None] * n
    for gi, idx in enumerate(groups_of(pos, w0, group_factor)):
        ho = len(idx) > max_free
        out = _fit_group(d, [pos[i] for i in idx], [w0[i] for i in idx], noise, model, "fixed" if ho else ("group" if (lw == "free" and len(idx) > max_group) else lw), shift_max, pad,
                         None if sign is None else [sign[i] for i in idx], baseline, errors, seed, nmc, True if ho else fixed_pos)
        for i, r in zip(idx, out):
            r["group"] = gi
            r["group_size"] = len(idx)
            r["heights_only"] = ho
            res[i] = r
    return res


def _fit_group(d, pos, w0, noise, model, lw, shift_max, pad, sign, baseline, errors, seed, nmc, fixed_pos, start=None):
    m = len(pos)
    if start is None and lw == "free" and m >= 4:                                   # a big group: first one pair of widths for all (fast), then every peak its own, starting there
        first = _fit_group(d, pos, w0, noise, model, "group", shift_max, pad, sign, baseline, "cov", seed, 0, fixed_pos)
        if all(q.get("ok") for q in first):
            start = dict(pos=[q["pos"] for q in first], widths=[q["widths"] for q in first])         # start there, the bounds stay around the first positions
    P = np.array(pos)
    W = np.array(w0)
    lo = np.maximum(np.floor(P.min(axis=0) - pad * W.max(axis=0) - 1).astype(int), 0)
    hi = np.minimum(np.ceil(P.max(axis=0) + pad * W.max(axis=0) + 2).astype(int), d.shape)
    y = np.arange(lo[0], hi[0], dtype=float)[:, None]
    x = np.arange(lo[1], hi[1], dtype=float)[None, :]
    sub = d[lo[0]:hi[0], lo[1]:hi[1]]
    h0 = np.array([sub[min(max(int(round(p[0])) - lo[0], 0), sub.shape[0] - 1), min(max(int(round(p[1])) - lo[1], 0), sub.shape[1] - 1)] for p in pos])
    sg = np.sign(h0) if sign is None else np.array(sign, float)
    sg[sg == 0] = 1.0
    hmax = max(float(np.abs(sub).max()), noise)
    share = lw == "group"
    fit_w = lw != "fixed"
    use_eta = model == "pvoigt"
    # parameter vector: per peak [h, y, x] (+ [wy, wx] when each peak has its own widths); then [wy, wx] once for a shared pair; [eta]; [baseline]
    names, p0, lb, ub = [], [], [], []

    def add(name, v, lo_, hi_):
        names.append(name)
        p0.append(v)
        lb.append(lo_)
        ub.append(hi_)
    for k in range(m):
        add(("h", k), abs(h0[k]), 0.0, 3.0 * hmax)
        sy, sx = (start["pos"][k] if start else (P[k, 0], P[k, 1]))
        add(("y", k), sy, P[k, 0] - (0.0 if fixed_pos else shift_max), P[k, 0] + (0.0 if fixed_pos else shift_max))
        add(("x", k), sx, P[k, 1] - (0.0 if fixed_pos else shift_max), P[k, 1] + (0.0 if fixed_pos else shift_max))
        if fit_w and not share:
            swy, swx = (start["widths"][k] if start else (W[k, 0], W[k, 1]))
            add(("wy", k), swy, max(0.8, 0.4 * W[k, 0]), 4.0 * W[k, 0])
            add(("wx", k), swx, max(0.8, 0.4 * W[k, 1]), 4.0 * W[k, 1])
    if fit_w and share:
        add(("wy", None), float(np.median(W[:, 0])), max(0.8, 0.4 * W[:, 0].min()), 4.0 * W[:, 0].max())
        add(("wx", None), float(np.median(W[:, 1])), max(0.8, 0.4 * W[:, 1].min()), 4.0 * W[:, 1].max())
    if use_eta:
        add(("eta", None), 0.5, 0.0, 1.0)
    if baseline:
        add(("c", None), 0.0, -3 * noise - 0.1 * hmax, 3 * noise + 0.1 * hmax)
    ix = {nm: i for i, nm in enumerate(names)}
    # the bounds must hold the start: a position that sits at a bound is nudged inside
    p0 = np.array(p0, float)
    lb, ub = np.array(lb, float), np.array(ub, float)
    span = np.where(ub > lb, ub - lb, 1.0)
    p0 = np.minimum(np.maximum(p0, lb + 1e-9 * span), np.where(ub > lb, ub - 1e-9 * span, lb))

    def widths_of(p, k):
        if not fit_w:
            return W[k, 0], W[k, 1]
        if share:
            return p[ix[("wy", None)]], p[ix[("wx", None)]]
        return p[ix[("wy", k)]], p[ix[("wx", k)]]

    def model_img(p):
        img = np.full(sub.shape, p[ix[("c", None)]] if baseline else 0.0)
        eta = p[ix[("eta", None)]] if use_eta else 0.0
        for k in range(m):
            wy, wx = widths_of(p, k)
            img += sg[k] * p[ix[("h", k)]] * _shape(y - p[ix[("y", k)]], wy, model, eta) * _shape(x - p[ix[("x", k)]], wx, model, eta)
        return img

    def resid(p, target=sub):
        return ((model_img(p) - target) / noise).ravel()

    def jacobian_sparse(p):
        """The same for a big group, as a sparse matrix: the columns of a peak are only filled in a window of +-6 widths around it (the Jacobian is an approximation
        there, the residual and so the solution stay exact); a dense matrix of thousands of points x hundreds of parameters would take minutes."""
        from scipy import sparse
        nr, nc = sub.shape
        rows, cols, vals = [], [], []
        eta = p[ix[("eta", None)]] if use_eta else 0.0
        yv, xv = y[:, 0], x[0, :]

        def put(col, r0, r1, c0, c1, M):
            ii, jj = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
            rows.append((ii * nc + jj).ravel())
            cols.append(np.full(ii.size, col))
            vals.append(M.ravel())
        for k in range(m):
            wy, wx = widths_of(p, k)
            h = sg[k] * p[ix[("h", k)]]
            cy_, cx_ = p[ix[("y", k)]] - lo[0], p[ix[("x", k)]] - lo[1]
            r0, r1 = max(int(np.floor(cy_ - 6 * wy)), 0), min(int(np.ceil(cy_ + 6 * wy)) + 1, nr)
            c0, c1 = max(int(np.floor(cx_ - 6 * wx)), 0), min(int(np.ceil(cx_ + 6 * wx)) + 1, nc)
            if r1 <= r0 or c1 <= c0:
                continue
            sy, dsy_du, dsy_dw, dsy_de = _shape_d(yv[r0:r1] - p[ix[("y", k)]], wy, model, eta)
            sx, dsx_du, dsx_dw, dsx_de = _shape_d(xv[c0:c1] - p[ix[("x", k)]], wx, model, eta)
            put(ix[("h", k)], r0, r1, c0, c1, sg[k] * np.outer(sy, sx))
            put(ix[("y", k)], r0, r1, c0, c1, -h * np.outer(dsy_du, sx))
            put(ix[("x", k)], r0, r1, c0, c1, -h * np.outer(sy, dsx_du))
            if fit_w:
                cy = ix[("wy", None)] if share else ix[("wy", k)]
                cx = ix[("wx", None)] if share else ix[("wx", k)]
                put(cy, r0, r1, c0, c1, h * np.outer(dsy_dw, sx))
                put(cx, r0, r1, c0, c1, h * np.outer(sy, dsx_dw))
            if use_eta:
                put(ix[("eta", None)], r0, r1, c0, c1, h * (np.outer(dsy_de, sx) + np.outer(sy, dsx_de)))
        if baseline:
            rows.append(np.arange(sub.size))
            cols.append(np.full(sub.size, ix[("c", None)]))
            vals.append(np.ones(sub.size))
        J = sparse.coo_matrix((np.concatenate(vals) / noise, (np.concatenate(rows), np.concatenate(cols))), shape=(sub.size, len(p))).tocsc()
        return J

    use_sparse = m > SPARSE_FROM

    def jacobian(p):
        """d(residual)/d(parameter) for all the parameters (the model is a sum of products of two 1D lines, so every column is an outer product)."""
        if use_sparse:
            return jacobian_sparse(p)
        J = np.zeros((sub.size, len(p)))
        eta = p[ix[("eta", None)]] if use_eta else 0.0
        yv, xv = y[:, 0], x[0, :]
        for k in range(m):
            wy, wx = widths_of(p, k)
            h = sg[k] * p[ix[("h", k)]]
            sy, dsy_du, dsy_dw, dsy_de = _shape_d(yv - p[ix[("y", k)]], wy, model, eta)
            sx, dsx_du, dsx_dw, dsx_de = _shape_d(xv - p[ix[("x", k)]], wx, model, eta)
            J[:, ix[("h", k)]] = (sg[k] * np.outer(sy, sx)).ravel()
            J[:, ix[("y", k)]] = (-h * np.outer(dsy_du, sx)).ravel()
            J[:, ix[("x", k)]] = (-h * np.outer(sy, dsx_du)).ravel()
            if fit_w:
                cy = ix[("wy", None)] if share else ix[("wy", k)]
                cx = ix[("wx", None)] if share else ix[("wx", k)]
                J[:, cy] += (h * np.outer(dsy_dw, sx)).ravel()
                J[:, cx] += (h * np.outer(sy, dsx_dw)).ravel()
            if use_eta:
                J[:, ix[("eta", None)]] += (h * (np.outer(dsy_de, sx) + np.outer(sy, dsx_de))).ravel()
        if baseline:
            J[:, ix[("c", None)]] = 1.0
        return J / noise
    if len(p0) == 0 or sub.size <= len(p0):
        return [dict(ok=False, why="the region is too small") for _ in range(m)]
    # free parameters only (a fixed one has lb == ub)
    free = np.where(ub > lb)[0]

    def run(target):
        def f(q):
            p = p0.copy()
            p[free] = q
            return resid(p, target)
        def jac(q):
            pp = p0.copy()
            pp[free] = q
            return jacobian(pp)[:, free]
        sol = least_squares(f, p0[free], jac=jac, bounds=(lb[free], ub[free]), x_scale=np.maximum(span[free], 1e-9) / 10.0, max_nfev=200 * len(free))
        p = p0.copy()
        p[free] = sol.x
        return p, sol
    p, sol = run(sub)
    chi2 = float(np.sum(sol.fun ** 2))
    dof = max(sub.size - len(free), 1)
    rms = float(np.sqrt(chi2 / sub.size))
    # covariance from the Jacobian; the scale is the larger of the noise and the residual (a shape that does not fit makes the errors larger)
    J = sol.jac
    from scipy import sparse
    if sparse.issparse(J):
        J = sparse.csc_matrix(J)
        cn = np.sqrt(np.asarray(J.multiply(J).sum(axis=0)).ravel())
    else:
        cn = np.sqrt((J ** 2).sum(axis=0))
    cn[cn == 0] = 1.0                                          # the columns of J differ by many orders (a height of 1e10, a position of 1 point): scale them before the inverse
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
    eta = p[ix[("eta", None)]] if use_eta else 0.0

    def vol(pp):
        out = []
        for k in range(m):
            wy, wx = widths_of(pp, k)
            e = pp[ix[("eta", None)]] if use_eta else 0.0
            out.append(pp[ix[("h", k)]] * wy * wx * _integral(model, e) ** 2)
        return np.array(out)
    v = vol(p)
    # errors of the volumes by propagation (gradient by finite differences on the free parameters)
    verr = np.full(m, np.nan)
    if np.all(np.isfinite(cov)):
        G = np.zeros((m, len(free)))
        for c, i in enumerate(free):
            q = p.copy()
            dq = 1e-6 * max(abs(p[i]), 1.0)
            q[i] += dq
            G[:, c] = (vol(q) - v) / dq
        verr = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", G, cov, G), 0.0))
    if errors == "mc" and nmc > 0:
        rng = np.random.default_rng(seed)
        base = model_img(p)
        vs = []
        for _ in range(nmc):
            q, _s = run(base + rng.normal(0, noise, base.shape))
            vs.append(vol(q))
        verr = np.std(np.array(vs), axis=0, ddof=1)
    out = []
    for k in range(m):
        wy, wx = widths_of(p, k)

        def err(name):
            i = ix.get(name)
            return float(np.sqrt(max(cov[fpos[i], fpos[i]], 0.0))) if i in fpos and np.all(np.isfinite(cov)) else None
        edge = abs(p[ix[("y", k)]] - P[k, 0]) >= shift_max - 1e-6 and not fixed_pos or abs(p[ix[("x", k)]] - P[k, 1]) >= shift_max - 1e-6 and not fixed_pos
        out.append(dict(ok=bool(sol.success), height=float(sg[k] * p[ix[("h", k)]]), height_err=err(("h", k)), pos=(float(p[ix[("y", k)]]), float(p[ix[("x", k)]])),
                        pos_err=(err(("y", k)), err(("x", k))), widths=(float(wy), float(wx)), volume=float(sg[k] * v[k]), volume_err=(None if not np.isfinite(verr[k]) else float(verr[k])),
                        rms=rms, misfit=float(rms * noise / max(hmax, 1e-30)), eta=float(eta) if use_eta else None, at_bound=bool(edge), baseline=float(p[ix[("c", None)]]) if baseline else 0.0, box=(lo.tolist(), hi.tolist())))
    return out


def residual(data, results, model="gaussian"):
    """The spectrum minus the fitted peaks (all the results of one ``fit`` call), for a residual map; the baselines of the groups are not removed."""
    d = np.asarray(data, float)
    r = d.copy()
    yy = np.arange(d.shape[0], dtype=float)[:, None]
    xx = np.arange(d.shape[1], dtype=float)[None, :]
    for q in results:
        if not q.get("ok"):
            continue
        eta = q.get("eta") or 0.0
        wy, wx = q["widths"]
        (y0, x0), (y1, x1) = q["box"]
        ys, xs = slice(y0, y1), slice(x0, x1)
        r[ys, xs] -= q["height"] * _shape(yy[ys] - q["pos"][0], wy, model, eta) * _shape(xx[:, xs] - q["pos"][1], wx, model, eta)
    return r


def amplitudes(data, ref, noise, model="gaussian"):
    """The heights of the peaks of another spectrum, with the positions, the widths (and the mix) kept from ``ref`` (the fit of the reference spectrum, the list that ``fit``
    returned): a **linear** least squares per overlap group, so nothing is searched and nothing can jump to a neighbour. A peak whose signal is gone (a long relaxation delay)
    comes out as about zero (also slightly negative) with its error: the number is unbiased, where the highest point near the peak is always positive. The error is the noise of the
    spectrum scaled by how well the shapes fit, and is larger for peaks that overlap. Returns the list in the order of ``ref``, like ``fit`` (plus ``snr``)."""
    d = np.asarray(data, float)
    groups = {}
    for i, q in enumerate(ref):
        groups.setdefault(q["group"], []).append(i)
    out = [None] * len(ref)
    for gid, idx in groups.items():
        (lo, hi) = ref[idx[0]]["box"]
        y = np.arange(lo[0], hi[0], dtype=float)[:, None]
        x = np.arange(lo[1], hi[1], dtype=float)[None, :]
        sub = d[lo[0]:hi[0], lo[1]:hi[1]]
        cols = []
        for i in idx:
            q = ref[i]
            eta = q.get("eta") or 0.0
            cols.append((_shape(y - q["pos"][0], q["widths"][0], model, eta) * _shape(x - q["pos"][1], q["widths"][1], model, eta)).ravel())
        cols.append(np.ones(sub.size))                                        # the baseline of the group
        A = np.stack(cols, axis=1) / noise
        b = sub.ravel() / noise
        coef = np.linalg.lstsq(A, b, rcond=None)[0]
        chi2 = float(np.sum((A @ coef - b) ** 2))
        dof = max(sub.size - A.shape[1], 1)
        cov = np.linalg.pinv(A.T @ A) * max(chi2 / dof, 1.0)
        err = np.sqrt(np.maximum(np.diag(cov), 0.0))
        rms = float(np.sqrt(chi2 / sub.size))
        for c, i in enumerate(idx):
            q = ref[i]
            eta = q.get("eta") or 0.0
            integ = q["widths"][0] * q["widths"][1] * _integral(model, eta) ** 2
            out[i] = dict(ok=True, height=float(coef[c]), height_err=float(err[c]), pos=q["pos"], pos_err=q.get("pos_err"), widths=q["widths"], volume=float(coef[c] * integ),
                          volume_err=float(err[c] * integ), group=gid, group_size=len(idx), rms=rms, misfit=float(rms * noise / max(float(np.abs(sub).max()), 1e-30)), eta=q.get("eta"),
                          at_bound=False, baseline=float(coef[-1]), box=q["box"], snr=(float(coef[c] / err[c]) if err[c] > 0 else None))
    return out


def fit_series(datas, pos, noises, ref=0, model="gaussian", mode="fixed", shift_max=1.0, **kw):
    """The peaks at ``pos`` (points) in a series of spectra of the same size. The reference spectrum (``ref``: the one with the strongest peaks) is fitted freely (``fit``);
    ``mode`` ``fixed`` (relaxation, a peak does not move): the other spectra only get their heights (``amplitudes``); ``shift`` (titration): the positions may move by up to ``shift_max``
    points from one spectrum to the next, the widths stay those of the reference. Returns one list per spectrum (the order of ``datas``)."""
    ref_res = fit(datas[ref], pos, noise=noises[ref], model=model, **kw)
    out = [None] * len(datas)
    out[ref] = ref_res
    if mode == "fixed":
        for k, d in enumerate(datas):
            out[k] = amplitudes(d, ref_res, noises[k], model)           # the reference too: its height then has the same kind of error (the shape is given) as the heights of the others
        return out
    widths = [q["widths"] for q in ref_res]
    for order in (range(ref + 1, len(datas)), range(ref - 1, -1, -1)):         # outwards from the reference, each spectrum starts where the one before ended
        prev = ref_res
        for k in order:
            r = fit(datas[k], [q["pos"] for q in prev], noise=noises[k], model=model, widths=widths, lw="fixed", shift_max=shift_max)
            for q, rr in zip(r, prev):
                q["snr"] = q["height"] / q["height_err"] if q.get("height_err") else None
            out[k] = r
            prev = r
    return out
