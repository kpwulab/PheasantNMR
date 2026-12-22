"""Shared parts of autoProcess: the phase of one peak at its line centre, the sign-free fit of p0 / p1, the choice of the peaks, the rules of the overall sign.

The phase of a peak along one dimension comes from two real spectra: R0 (the current phases) and R90 (that dimension's p0 + 90): z = R0 - i R90 through the peak along
that axis. The line is upsampled x16 (FFT zero padding of +-32 points) and the phase is read where the magnitude is largest (the line centre, not the grid point:
half a line width off the centre reads tens of degrees wrong). A phase correction is fitted to the peaks sign-free (2 phi: a positive and a negative absorptive peak are
both right), weighted by the height, with the peaks whose residual stays above DROP after the first fit left out (a person ignores the odd one)."""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

HW, UP = 32, 16
DROP = 15.0                       # deg: a peak further than this from the first fit is left out
MAX_ROUNDS, TOL_P0, TOL_P1 = 5, 1.0, 2.0
TOL_STRICT, TOL_LOOSE = 1.5, 3.0     # deg: the largest phase change at the chosen peaks that counts as settled (|dp0 + dp1 k|), strict / loose
STRICT_ROUNDS = 3                 # author 3 rounds at 1.5 deg; if not settled, 2 more at 3 deg; if still not, process anyway with a warning
MIN_PEAKS, MAX_PEAKS, NBIN = 5, 20, 10
PICK_SNR = (20.0, 12.0, 8.0)      # x noise: the peak threshold, lowered for a weak spectrum until ENOUGH_ISOLATED isolated peaks are found
ENOUGH_ISOLATED = 8
GIVE_UP_PEAKS, GIVE_UP_RESID = 3, 15.0
CASES = ((0.0, 0.0), (-90.0, 180.0))      # an indirect dimension of Bruker data: 0 / 0, or -90 / 180 with a half-dwell first increment
CASE_MARGIN, CASE_MIN = 0.30, 0.5


def wrap(x: float) -> float:
    return (x + 180.0) % 360.0 - 180.0


def centre_phase(z: np.ndarray, c: int) -> Tuple[float, float, float]:
    """(phase rad, magnitude, fractional index) at the line centre of the complex line ``z`` near index ``c``"""
    n = len(z)
    a, b = max(0, c - HW), min(n, c + HW + 1)
    seg = z[a:b]
    m = len(seg)
    t = np.fft.ifft(seg)
    pad = np.zeros(m * UP, complex)
    h = (m + 1) // 2
    pad[:h], pad[len(pad) - (m - h):] = t[:h], t[h:]
    fine = np.fft.fft(pad) * UP
    lo, hi = max(0, (c - a - 2) * UP), min(len(fine), (c - a + 2) * UP + 1)
    q = lo + int(np.argmax(np.abs(fine[lo:hi])))
    return float(np.angle(fine[q])), float(np.abs(fine[q])), (a * UP + q) / UP


def fit_line(ph: np.ndarray, w: np.ndarray, k: np.ndarray, p1grid: np.ndarray):
    """sign-free fit: maximise sum w cos 2(ph + p0 + p1 k); returns (p0 deg, p1 deg, residuals deg)"""
    best = (-np.inf, 0.0, 0.0)
    for p1 in p1grid:
        C = (w * np.exp(2j * (ph + np.deg2rad(p1 * k)))).sum()
        if abs(C) > best[0]:
            best = (abs(C), float(np.degrees(-np.angle(C) / 2.0)), float(p1))
    _, p0, p1 = best
    res = np.degrees(np.angle(np.exp(2j * (ph + np.deg2rad(p0 + p1 * k))))) / 2.0
    return p0, p1, res


def robust(ph, w, k, p1grid):
    """fit, leave out the peaks beyond DROP, fit again; (p0 correction folded to -90..90, p1, residuals, number left out)"""
    p0, p1, res = fit_line(ph, w, k, p1grid)
    keep = np.abs(res) <= DROP
    if keep.sum() >= 3 and (~keep).any():
        p0, p1, _ = fit_line(ph[keep], w[keep], k[keep], p1grid)
        res = np.degrees(np.angle(np.exp(2j * (ph + np.deg2rad(p0 + p1 * k))))) / 2.0
    return (p0 + 90.0) % 180.0 - 90.0, p1, res, int((np.abs(res) > DROP).sum())


def tolerance(rnd: int) -> float:
    """the convergence tolerance of round ``rnd`` (0-based): 1.5 deg in the first three, 3 deg in rounds four and five"""
    return TOL_STRICT if rnd < STRICT_ROUNDS else TOL_LOOSE


def peak_change(c0: float, c1: float, k: np.ndarray) -> float:
    """the largest phase change (deg) that a correction (c0, c1) makes at the peaks (positions k as fractions of the width)"""
    k = np.asarray(k, float)
    return float(np.abs(c0 + c1 * k).max()) if len(k) else abs(c0)


def choose_case(ph, w, k, npk: int):
    """the indirect case (0 / 0 or -90 / 180) the peaks agree with; None when they agree with neither (or too few peaks)"""
    sc = [float((w * np.cos(2 * (ph + np.deg2rad(c0 + c1 * k)))).sum() / max(w.sum(), 1e-30)) for c0, c1 in CASES]
    if max(sc) < CASE_MIN or npk < MIN_PEAKS:
        return None, sc
    return (CASES[1] if sc[1] - sc[0] > CASE_MARGIN else CASES[0]), sc


SPREAD_FRAC = 0.5                 # p1 is fitted when the chosen peaks cover at least this share of the range with signal (a lower share was tried on a weak HSQC
                                  # and made ICV68 worse: back to 1/2)


def spread_ok(pos: np.ndarray, span: float) -> bool:
    """p1 only from peaks that cover at least SPREAD_FRAC of the range with signal"""
    return len(pos) >= MIN_PEAKS and float(np.ptp(pos)) >= SPREAD_FRAC * span


def bins_pick(cand: List[int], h: np.ndarray, edges: np.ndarray) -> List[int]:
    """the two strongest candidates of every bin (candidates in order of height), then up to MIN_PEAKS"""
    out = []
    for b in range(len(edges) - 1):
        out += [t for t in cand if edges[b] <= h[t] < edges[b + 1]][:2]
    for t in cand:
        if len(out) >= MIN_PEAKS:
            break
        if t not in out:
            out.append(t)
    return out[:MAX_PEAKS]


# ---- the overall sign: HNCACB: CA positive, CB negative; HN(CA)NNH (HNN): the diagonal (own 15N) negative; every other: the major peaks positive
def sign_rule(name: Optional[str]) -> str:
    n = (name or "").upper()
    if n.startswith("HNCACB") or n in ("CBCANH", "HN(CO)CACB", "INTRA-HNCACB"):     # also the BEST versions (b_ programs, the same names;): CA / CB always of opposite sign
        return "hncacb"
    if n.startswith("HNCANNH") or n in ("HNN", "(H)N(CA)NNH"):
        return "hnn"
    return "positive"


def hbha_rule(expdir: str) -> str:
    """HA / HB 3D (HBHANH, HBHA(CO)NH;): from the delays of the pulse program. Ca -> N directly
    (a J(NCa) delay, no J(NCO) / J(CaCO) step: the CBCANH type) -> "hahb", HA and HB of opposite sign; through the carbonyl (CBCA(CO)NH type, hbhaconhgp3d: one sign, minority share 0.08) -> "positive"."""
    import os
    import re
    t = None
    for fn in ("pulseprogram", "pulseprogram.precomp", "format.ased"):          # some experiments have no "pulseprogram", only the precompiled copy
        try:
            t = open(os.path.join(expdir, fn), errors="replace").read()
            break
        except OSError:
            continue
    if t is None:
        return "unknown"
    nca = bool(re.search(r"J'?\(NCa\)", t))
    via_co = bool(re.search(r"J'?\(NCO\)|J'?\(CaCO\)", t))
    return "hahb" if nca and not via_co and "J(CaCb)" in t else "positive"


HA_MIN, HB_MAX = 3.7, 3.0          # ppm (indirect 1H): HA (and Ser / Thr HB) above, the other HB below; the gap is left out of the sign test


# ---- the overall sign of an experiment without a rule
ASK_SHARE = float(__import__("os").environ.get("PHEASANT_AUTOPROCESS_ASK_SHARE", "0.30"))   # the minority sign holds at least this share of the summed height of
                                  # the chosen peaks: ask (A = the major peaks positive, B = flipped); the variable only for tests of the page (0 = always ask)


GIVE_UP_RESID_CT = 20.0          # a constant-time 13C-HSQC, phased on its CA / methyl references only
QUARTER_SHARE = 0.40             # a minority sign of at least this share: try the detected phase +-90 deg first (dispersive lines give both signs equally)
QUARTER_FIXED = 0.10             # ... and keep the turn when the minority share falls below this


HNN_MIXED = 0.30                  # author an HN(CA)NNH whose F3-F2 projection has positive and negative peaks mixed -> the diagonal negative; else the
                                  # major peaks positive (ICV68: the custom HNN 0.48, the standard hncannhgpwg3d 0.07, whose peaks are all of one sign)


def projection_share(C: np.ndarray, n: int = 60) -> float:
    """the share of the weaker sign in the F3-F2 projection of a cube (F1, F2, F3): the n strongest maxima of the positive projection (max over F1) against those of
    the negative one (min over F1)"""
    C = np.asarray(C, float)
    sp = float(major_values(C.clip(min=0).max(axis=0), n).sum())
    sn = float(major_values((-C).clip(min=0).max(axis=0), n).sum())
    return min(sp, sn) / (sp + sn) if sp + sn > 0 else 0.0


def minority_share(values) -> float:
    v = np.asarray(values, float)
    pos, neg = float(v[v > 0].sum()), float(-v[v < 0].sum())
    tot = pos + neg
    return min(pos, neg) / tot if tot > 0 else 0.0


def major_values(R: np.ndarray, n: int = 60, exclude=None) -> np.ndarray:
    """the signed values of the n strongest local maxima of |R| (2D or 3D): the sign balance of the whole spectrum, not only of the peaks chosen for the phase
    (a constant-time 13C HSQC: the isolated peaks can all be methyls of one sign). ``exclude``: a boolean mask over the last axis (the water) left out"""
    A = np.abs(np.asarray(R, float))
    if exclude is not None:
        A = A * (~np.asarray(exclude))[(None,) * (A.ndim - 1)]
    c = A[(slice(1, -1),) * A.ndim]
    loc = np.ones(c.shape, bool)
    for ax in range(A.ndim):
        for sh in (-1, 1):
            loc &= c >= np.roll(A, sh, axis=ax)[(slice(1, -1),) * A.ndim]
    idx = np.argwhere(loc) + 1
    if not len(idx):
        return np.zeros(0)
    v = A[tuple(idx.T)]
    o = np.argsort(-v)[:n]
    return np.asarray(R, float)[tuple(idx[o].T)]


def preview_map(R: np.ndarray, hx: np.ndarray, hy: np.ndarray, nmax: int = 220) -> dict:
    """a small signed map for the A / B choice in the page: blocks of the spectrum, each the value of largest magnitude (the sign kept); B is the same map negated"""
    R = np.asarray(R, float)
    bx, by = max(1, int(np.ceil(R.shape[0] / nmax))), max(1, int(np.ceil(R.shape[1] / nmax)))
    nx, ny = R.shape[0] // bx, R.shape[1] // by
    blk = R[:nx * bx, :ny * by].reshape(nx, bx, ny, by).transpose(0, 2, 1, 3).reshape(nx, ny, bx * by)
    pick = np.take_along_axis(blk, np.abs(blk).argmax(axis=2)[..., None], axis=2)[..., 0]
    noise = float(np.median(np.abs(R)) / 0.6745) or 1.0
    return dict(data=np.round(pick / noise, 2).tolist(), x=[float(hx[0]), float(hx[nx * bx - 1])], y=[float(hy[0]), float(hy[ny * by - 1])], unit="x noise")


# ---- the L1 score (test cases ICV68
# A-33 15N-NOESY and A-36 13C-NOESY). An absorptive line is the most compact one: the sum of |real| over the signal is smallest when every line along a dimension is in
# absorption, positive or negative alike (sign-free). The real cube at any p0 / p1 of one dimension is exact from two cubes, R (the current phases) and X (that
# dimension + 90): R cos t + X sin t, t = p0 + p1 k. The signal: the points where sqrt(R^2 + X^2) (the same for every phase of that dimension) is above L1_SNR x noise.
# On the cubes of the line-centre method's answer for A-36 (13C 23.6 / -36.5) the score went back to 1.6 / -1.5 (the author's 0 / 0) from either start.
L1_SNR, L1_MAX_POINTS = 5.0, 400000
PLATEAU_GAIN, PLATEAU_MAX_CHANGE = 0.003, 5.0     # author ("when reaching plateau, we can stop"): a correction that improves the L1 score by less than 0.3 % and moves
                                                  # the signal by less than 5 deg is noise of the reconstruction (ICV68 HNN job 32: p1 +6 deg per round at a 0.25 % gain): settled
L1_D1, L1_D0 = np.arange(-60.0, 60.1, 5.0), np.arange(-90.0, 90.0, 2.0)          # coarse grid (deg): p1 step 5, p0 step 2 (|real| is the same at p0 + 180)


L1_WIDEN = 8                      # points: the signal mask widened along the phased dimension, so the tails of every line count (on the line cores alone a
                                  # dispersive line scores lower than an absorptive one)


def l1_points(R: np.ndarray, X: np.ndarray, keep_last=None, seed: int = 0, axis: int = -1):
    """indices (N, ndim) of the signal points of R / X, widened by L1_WIDEN points along ``axis`` (at most L1_MAX_POINTS, a fixed random draw); ``keep_last``: a
    boolean mask over the last axis (False = left out, the water)"""
    M = np.hypot(R, X)
    if keep_last is not None:
        M = M * np.asarray(keep_last)[(None,) * (M.ndim - 1)]
    noise = 1.4826 * float(np.median(np.abs(M - np.median(M))))
    m = M > L1_SNR * max(noise, 1e-30)
    w = m.copy()
    for sh in range(1, L1_WIDEN + 1):
        for sgn in (-1, 1):
            r = np.roll(m, sgn * sh, axis=axis)
            sl = [slice(None)] * m.ndim
            sl[axis] = slice(0, sh) if sgn > 0 else slice(m.shape[axis] - sh, None)
            r[tuple(sl)] = False                                                    # no wrap-around
            w |= r
    if keep_last is not None:
        w &= np.asarray(keep_last, bool)[(None,) * (M.ndim - 1)]
    idx = np.argwhere(w)
    if len(idx) > L1_MAX_POINTS:
        idx = idx[np.sort(np.random.default_rng(seed).choice(len(idx), L1_MAX_POINTS, replace=False))]
    return idx


def l1_score(a: np.ndarray, b: np.ndarray, k: np.ndarray, d0, d1: float) -> np.ndarray:
    """sum |a cos t + b sin t|, t = d0 + d1 k (deg), for every d0 of the array ``d0``"""
    t1 = np.deg2rad(d1 * k)
    c, s = np.cos(t1), np.sin(t1)
    u, v = (a * c + b * s).astype(np.float32), (b * c - a * s).astype(np.float32)
    d0 = np.deg2rad(np.atleast_1d(np.asarray(d0, float)))
    out = np.empty(len(d0))
    for i0 in range(0, len(d0), 16):
        cs, sn = np.cos(d0[i0:i0 + 16]).astype(np.float32), np.sin(d0[i0:i0 + 16]).astype(np.float32)
        out[i0:i0 + 16] = np.abs(np.outer(cs, u) + np.outer(sn, v)).sum(axis=1)
    return out


def l1_best(a: np.ndarray, b: np.ndarray, k: np.ndarray, d1_grid=None, d0_grid=None):
    """(d0, d1, score, score at 0 / 0): the rotation of smallest L1, coarse grid then fine (p1 step 1, p0 step 0.5)"""
    d1_grid = L1_D1 if d1_grid is None else np.asarray(d1_grid, float)
    d0_grid = L1_D0 if d0_grid is None else np.asarray(d0_grid, float)
    best = (np.inf, 0.0, 0.0)
    for d1 in d1_grid:
        sc = l1_score(a, b, k, d0_grid, d1)
        i = int(np.argmin(sc))
        if sc[i] < best[0]:
            best = (float(sc[i]), float(d0_grid[i]), float(d1))
    step1 = float(np.diff(d1_grid).min()) if len(d1_grid) > 1 else 0.0
    _, c0, c1 = best
    for d1 in (np.arange(c1 - step1, c1 + step1 + 0.01, 1.0) if step1 else [c1]):
        g = np.arange(c0 - 6.0, c0 + 6.01, 0.5)
        sc = l1_score(a, b, k, g, d1)
        i = int(np.argmin(sc))
        if sc[i] < best[0]:
            best = (float(sc[i]), float(g[i]), float(d1))
    base = float(l1_score(a, b, k, [0.0], 0.0)[0])
    return best[1], best[2], best[0], base


# ---- the 1H p1 of a 2D: p0 first; p1 only as far as the peaks need it (if p0 already gives good agreement for most peaks, p1 is not changed much; if a few odd peaks or two groups cannot be synced by p0, p1 is tried). A peak is in sync when its phase (line centre) is within SYNC_DEG of the common phase
# (25 deg: at the person's own phases 96-100 % of the peaks of a good 15N-HSQC are within it, sweep). Good agreement = SYNC_GOOD of the peaks (15N 95 %,
# 13C 85 %; the 13C-HSQC needs more p1, author): then the total p1 stays within P1_SMALL; else the whole range, but the p1 closest to 0 among those that sync as
# many peaks (within one peak) is taken - the p1 of a narrow 1H range (an amide region is 7-30 % of the width) is poorly determined and must not drift.
SYNC_DEG = 25.0
SYNC_GOOD = {"15N": 0.95, "13C": 0.85}
P1_SMALL = {"15N": 10.0, "13C": 20.0}
P1_RANGE = {"15N": 60.0, "13C": 150.0}     # deg: the search range of the total p1 (13C-HSQC: wide 1H range, the person used -99 on ICV68 job 10)


P1_TIE = 0.004                    # weighted score (mean w cos 2 residual): candidates within this of the best of the small window are equal -> the smallest |p1|
P1_WIDE_GAIN = 0.02               # a p1 outside the small window must raise the weighted score by this much
P1_WIDE_SYNC = 0.05               # ... and bring at least this share more of the peaks into sync


def sync_share(ph: np.ndarray, w: np.ndarray, k: np.ndarray, c1: float):
    """(best p0 change for the p1 change c1 (deg), share of the peaks in sync, weighted score = sum w cos 2 residual / sum w)"""
    r = np.degrees(ph) + c1 * k
    C = np.sum(w * np.exp(2j * np.deg2rad(r)))
    c0 = -np.degrees(np.angle(C)) / 2.0
    res = np.abs((r + c0 + 90.0) % 180.0 - 90.0)
    return float(c0), float(np.mean(res <= SYNC_DEG)), float(abs(C) / max(np.sum(w), 1e-30))


def choose_p1(ph: np.ndarray, w: np.ndarray, k: np.ndarray, p1_now: float, nucleus: str = "15N"):
    """(p0 change, p1 change, info) for the 1H dimension of a 2D (the rule above): in the small window (total |p1| <= P1_SMALL) the smallest |p1| whose weighted
    score is within P1_TIE of the best; when fewer than SYNC_GOOD of the peaks are then in sync, a larger p1 if it raises the weighted score by P1_WIDE_GAIN"""
    good, small, rng = SYNC_GOOD.get(nucleus, 0.95), P1_SMALL.get(nucleus, 10.0), P1_RANGE.get(nucleus, 60.0)
    cand = np.arange(-rng, rng + 0.1, 1.0) - p1_now
    st = np.array([sync_share(ph, w, k, c)[1:] for c in cand])            # (share, score)
    tot = cand + p1_now
    si = np.flatnonzero(np.abs(tot) <= small)
    top = st[si, 1].max()
    tie = si[st[si, 1] >= top - P1_TIE]
    best_s = int(tie[np.argmin(np.abs(tot[tie]))])
    pick, why = best_s, "small"
    if st[best_s, 0] < good:
        best_w = int(np.argmax(st[:, 1]))
        inside = abs(tot[best_w]) < rng - 1.0                           # a best p1 at the end of the range only slides: not taken
        if inside and st[best_w, 1] >= st[best_s, 1] + P1_WIDE_GAIN and st[best_w, 0] >= st[best_s, 0] + P1_WIDE_SYNC:
            pick, why = best_w, "wide"
    c1 = float(cand[pick])
    c0, s, sc = sync_share(ph, w, k, c1)
    return c0, c1, dict(share_small=round(float(st[best_s, 0]), 3), score_small=round(float(st[best_s, 1]), 3), share=round(s, 3), score=round(sc, 3), window=why,
                        p1=round(c1 + p1_now, 1), n=int(len(ph)))
