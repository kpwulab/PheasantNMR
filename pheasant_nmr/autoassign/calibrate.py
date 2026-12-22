"""Internal calibration of peak lists collected on different samples / machines.

Goal: find, for every (peak list, frame), a constant offset so that the same
nucleus lines up across experiments - using nothing but the peak lists.

Design (see docs/CALIBRATION.md):

1.  *Voting*.  For two sets of points, take all pairwise differences inside a
    window and build a (smoothed) histogram.  The true offset is where real
    peaks coincide, artifacts and wrong pairs spread out.  Global, so it does
    not need a good starting guess (unlike ICP).  Robust refinement with a
    Tukey biweight; ``contrast`` (peak / next-best peak) says whether the mode
    is believable.
2.  *Roots first.*  N,H roots of 3D peaks are clustered, then voted pairwise
    (HSQC vs 3D and 3D vs 3D).  Carbon frames are voted inside matched roots.
3.  *Synchronisation.*  Pairwise offsets are edges of a graph; a weighted
    least-squares gives one consistent offset per list; disagreement around
    loops is reported (loop residual) instead of being hidden.

Sign convention: ``calibrated = raw + offset``.  A pair estimate d = a - b means
``offset_b - offset_a = d``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .model import PeakList

# Matching tolerances (ppm).  Same order of magnitude as the ones ARTINA / FLYA
# quote (0.03 for 1H, 0.4 for 13C and 15N); the voting scale is tolerance / 2.
TOL = {"H": 0.03, "N": 0.4, "CALI": 0.4, "CO": 0.4, "HALI": 0.03, "N1": 0.4}
# Search window for the offset itself (half width, ppm).
WINDOW = {"H": 0.25, "N": 3.0, "CALI": 4.0, "CO": 3.0, "HALI": 0.25, "N1": 3.0}
FORMAT = "pheasant-assign-calibration"
VERSION = "0.1"


# --------------------------------------------------------------------------
# voting
# --------------------------------------------------------------------------
@dataclass
class Vote:
    value: np.ndarray        # a - b at the mode, ppm, shape (d)
    sigma: np.ndarray        # core spread from the mixture fit, ppm
    n_in: float              # (weighted) number of differences in the core
    contrast: float          # mode height / highest decoy height
    z: float = 0.0           # (mode height - mean decoy) / std decoy
    ok: bool = True

    def as_dict(self):
        return {"value": [round(float(x), 5) for x in self.value],
                "sigma": [round(float(x), 5) for x in self.sigma],
                "n_in": round(float(self.n_in), 2), "contrast": round(float(self.contrast), 2),
                "z": round(float(self.z), 1)}


N_DECOY = 14


def _smooth_peak(diffs: np.ndarray, wts: np.ndarray, w: np.ndarray, bin_size: float, kernel: float):
    """Smoothed vote histogram -> (peak height, mode position)."""
    d = diffs.shape[1]
    edges = [np.arange(-wi, wi + bin_size, bin_size) for wi in w]
    if len(diffs) == 0:
        return 0.0, np.zeros(d)
    hist, _ = np.histogramdd(diffs, bins=edges, weights=wts)
    sm = gaussian_filter(hist, sigma=kernel / bin_size, mode="constant")
    idx = np.unravel_index(np.argmax(sm), sm.shape)
    centers = [0.5 * (e[:-1] + e[1:]) for e in edges]
    return float(sm[idx]), np.array([centers[k][idx[k]] for k in range(d)])


def _decoy_stats(real_peak: float, decoy_peaks: Sequence[float]):
    dp = np.asarray(decoy_peaks, float)
    if len(dp) == 0:
        return 0.0, 0.0
    contrast = real_peak / max(dp.max(), 1e-9)
    z = (real_peak - dp.mean()) / max(dp.std(), 0.05 * dp.mean(), 1e-6)
    return float(contrast), float(z)


def vote(A: np.ndarray, B: np.ndarray, scale, window, weights=None, kernel: float = 1.0,
         bin_size: float = 0.5, min_pairs: int = 5, seed: int = 0) -> Optional[Vote]:
    """Robust offset (a - b) between two point sets.

    Histogram voting finds the mode; an EM fit of  Gaussian + uniform  refines it;
    significance is judged against *decoys* - the same statistic computed after
    shifting B far outside the search window, which keeps the real density and
    artifact structure of the lists but destroys true coincidences."""
    A = np.atleast_2d(np.asarray(A, float))
    B = np.atleast_2d(np.asarray(B, float))
    if A.shape[0] == 0 or B.shape[0] == 0:
        return None
    d = A.shape[1]
    scale = np.broadcast_to(np.asarray(scale, float), (d,))
    window = np.broadcast_to(np.asarray(window, float), (d,))
    As, Bs = A / scale, B / scale
    w = window / scale
    tree = cKDTree(Bs)
    wa = np.ones(len(As)) if weights is None else np.asarray(weights, float)

    def pair_diffs(shift):
        near = tree.query_ball_point(As - shift, r=float(w.max()), p=np.inf)
        dd, ww = [], []
        for i, js in enumerate(near):
            if not js:
                continue
            x = As[i] - shift - Bs[js]
            keep = np.all(np.abs(x) <= w, axis=1)
            if keep.any():
                dd.append(x[keep])
                ww.append(np.full(keep.sum(), wa[i]))
        if not dd:
            return np.zeros((0, d)), np.zeros(0)
        return np.vstack(dd), np.concatenate(ww)

    diffs, wts = pair_diffs(np.zeros(d))
    if len(diffs) < min_pairs:
        return None
    peak, mode = _smooth_peak(diffs, wts, w, bin_size, kernel)
    rng = np.random.default_rng(seed)
    decoys = []
    for _ in range(N_DECOY):
        sh = rng.uniform(2.2, 3.5, d) * w * rng.choice([-1.0, 1.0], d)
        dd, ww = pair_diffs(sh)
        decoys.append(_smooth_peak(dd, ww, w, bin_size, kernel)[0] if len(dd) else 0.0)
    contrast, z = _decoy_stats(peak, decoys)
    mode, sg, n_in = _refine(diffs, wts, mode, R=float(min(4.0, w.min())))
    return Vote(mode * scale, np.maximum(sg, 1e-3) * scale, n_in, contrast, z)


def vote_strips(strips_a: Sequence[np.ndarray], strips_b: Sequence[np.ndarray], scale: float,
                window: float, kernel: float = 1.0, bin_size: float = 0.5,
                min_pairs: int = 5) -> Optional[Vote]:
    """1-D offset from matched strips.  strips_a[k] / strips_b[k] are the values (e.g. carbon
    shifts) of the two spectra at the k-th matched root.  Decoys pair strip k of A with the
    strip k+r of B (r = 1, 2, ...): same peak counts per strip, wrong residues."""
    m = len(strips_a)
    if m < 5:
        return None
    w = np.array([window / scale])

    def collect(shift_r):
        dd, ww = [], []
        for k in range(m):
            a = strips_a[k] / scale
            b = strips_b[(k + shift_r) % m] / scale
            if len(a) == 0 or len(b) == 0:
                continue
            x = np.subtract.outer(a, b).ravel()
            keep = np.abs(x) <= w[0]
            if keep.any():
                dd.append(x[keep])
                ww.append(np.full(keep.sum(), 1.0 / max(len(a), len(b))))
        if not dd:
            return np.zeros((0, 1)), np.zeros(0)
        return np.concatenate(dd)[:, None], np.concatenate(ww)

    diffs, wts = collect(0)
    if len(diffs) < min_pairs:
        return None
    peak, mode = _smooth_peak(diffs, wts, w, bin_size, kernel)
    decoys = []
    for r in range(1, min(N_DECOY, m - 1) + 1):
        dd, ww = collect(r)
        decoys.append(_smooth_peak(dd, ww, w, bin_size, kernel)[0] if len(dd) else 0.0)
    contrast, z = _decoy_stats(peak, decoys)
    mode, sg, n_in = _refine(diffs, wts, mode, R=float(min(4.0, w[0])))
    return Vote(mode * scale, np.maximum(sg, 1e-3) * scale, n_in, contrast, z)


def _refine(diffs: np.ndarray, wts: np.ndarray, mode: np.ndarray, R: float = 4.0, iters: int = 60):
    """Refine the mode with EM on  Gaussian(core) + uniform(background)  inside a box.

    A plain (even robust) mean is biased toward the middle of the search window
    whenever wrong pairs are as numerous as true ones - which they are with
    artifact-heavy peak lists.  The mixture model estimates the background
    explicitly, so the core centre stays unbiased.  Returns (mode, core sigma,
    weighted number of core differences) in voting units."""
    d = diffs.shape[1]
    sel = np.all(np.abs(diffs - mode) <= R, axis=1)
    if sel.sum() < 3:
        return mode, np.ones(d), 0.0
    x, w = diffs[sel], wts[sel]
    vol = (2 * R) ** d
    mu = mode.astype(float).copy()
    sig = np.full(d, 0.5)
    pi = 0.5
    rw = w
    for _ in range(iters):
        z = ((x - mu) / sig) ** 2
        g = np.exp(-0.5 * z.sum(1)) / (np.prod(sig) * (2 * np.pi) ** (d / 2))
        num = pi * g
        r = num / (num + (1 - pi) / vol + 1e-300)
        rw = r * w
        if rw.sum() <= 1e-9:
            break
        mu_new = (rw[:, None] * x).sum(0) / rw.sum()
        sig_new = np.sqrt((rw[:, None] * (x - mu_new) ** 2).sum(0) / rw.sum())
        sig_new = np.clip(sig_new, 0.08, 1.5)
        pi_new = float(np.clip(rw.sum() / w.sum(), 1e-3, 0.999))
        done = np.allclose(mu_new, mu, atol=1e-5) and np.allclose(sig_new, sig, atol=1e-4)
        mu, sig, pi = mu_new, sig_new, pi_new
        if done:
            break
    return mu, sig, float(rw.sum())


# --------------------------------------------------------------------------
# roots (N,H clusters)
# --------------------------------------------------------------------------
@dataclass
class Roots:
    centers: np.ndarray            # (k, 2)  [N, H]
    members: List[np.ndarray]      # peak indices per root
    counts: np.ndarray


def cluster_roots(NH: np.ndarray, scale=(TOL["N"] / 2, TOL["H"] / 2), radius: float = 1.0) -> Roots:
    """Group peaks that share an (N,H) root (single linkage in scaled space)."""
    n = len(NH)
    if n == 0:
        return Roots(np.zeros((0, 2)), [], np.zeros(0, int))
    P = NH / np.asarray(scale)
    pairs = cKDTree(P).query_pairs(radius, output_type="ndarray")
    if len(pairs):
        g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
        _, lab = connected_components(g, directed=False)
    else:
        lab = np.arange(n)
    order = np.argsort(lab, kind="stable")
    bounds = np.flatnonzero(np.diff(lab[order])) + 1
    groups = np.split(order, bounds)
    centers = np.array([np.median(NH[g], axis=0) for g in groups])
    return Roots(centers, groups, np.array([len(g) for g in groups]))


def match_roots(RA: np.ndarray, RB: np.ndarray, scale, max_dist: float = 2.0):
    """Mutual nearest neighbours between two root sets (scaled distance)."""
    if len(RA) == 0 or len(RB) == 0:
        return []
    sa, sb = RA / scale, RB / scale
    da, ia = cKDTree(sb).query(sa)
    db, ib = cKDTree(sa).query(sb)
    return [(i, int(ia[i])) for i in range(len(RA))
            if ib[ia[i]] == i and da[i] <= max_dist]


# --------------------------------------------------------------------------
# graph synchronisation
# --------------------------------------------------------------------------
@dataclass
class Edge:
    a: str
    b: str
    frame: str
    vote: Vote
    used: bool = True
    residual: float = 0.0       # after synchronisation, ppm (per dimension, vector for NH)


def _accept(v: Vote, min_contrast: float, min_z: float) -> bool:
    """Trusted when the mode beats the best decoy by min_contrast AND is min_z decoy-sigmas
    above the decoy mean."""
    return v.contrast >= min_contrast and v.z >= min_z


def _solve(nodes: List[str], edges: List[Edge], ref: str, dim: int, robust: bool = True, k_sigma: float = 4.0):
    """Weighted LS; with ``robust`` edges whose residual exceeds k_sigma of their own uncertainty are dropped
    (one at a time, worst first) and the system is re-solved, so a loosely accepted wrong vote cannot drag the result."""
    sol, tied = _solve_once(nodes, edges, ref, dim)
    if not robust:
        return sol, tied
    for _ in range(len(edges)):
        worst, wval = None, 0.0
        for e in edges:
            if not e.used or e.a not in tied or e.b not in tied:
                continue
            r = np.atleast_1d(e.vote.value - (sol[e.b] - sol[e.a]))
            unc = np.maximum(e.vote.sigma / np.sqrt(max(e.vote.n_in, 1.0)), 0.01) * 3.0   # allow some slack
            z = float(np.max(np.abs(r) / unc))
            if z > wval:
                worst, wval = e, z
        if worst is None or wval < k_sigma:
            break
        worst.used = False
        sol, tied = _solve_once(nodes, edges, ref, dim)
    return sol, tied


def _solve_once(nodes: List[str], edges: List[Edge], ref: str, dim: int):
    """Weighted LS for o_b - o_a = d_e. Returns {node: offset (dim)} and the
    set of nodes tied to ref (others stay at 0 and are flagged)."""
    idx = {n: i for i, n in enumerate(nodes)}
    usable = [e for e in edges if e.used]
    # connected component of ref
    g = coo_matrix(([1] * len(usable), ([idx[e.a] for e in usable], [idx[e.b] for e in usable])),
                   shape=(len(nodes), len(nodes)))
    _, lab = connected_components(g, directed=False)
    tied = {n for n in nodes if lab[idx[n]] == lab[idx[ref]]}
    rows, rhs, wts = [], [], []
    free = [n for n in nodes if n in tied and n != ref]
    fi = {n: i for i, n in enumerate(free)}
    out = {n: np.zeros(dim) for n in nodes}
    if not free:
        return out, tied
    M = np.zeros((len(usable), len(free)))
    D = np.zeros((len(usable), dim))
    W = np.zeros(len(usable))
    for r, e in enumerate(usable):
        if e.a not in tied or e.b not in tied:
            continue
        if e.b in fi:
            M[r, fi[e.b]] += 1.0
        if e.a in fi:
            M[r, fi[e.a]] -= 1.0
        D[r] = e.vote.value
        W[r] = e.vote.n_in / np.mean(np.maximum(e.vote.sigma, 1e-3)) ** 2
    sw = np.sqrt(W)[:, None]
    sol, *_ = np.linalg.lstsq(M * sw, D * sw, rcond=None)
    for n in free:
        out[n] = sol[fi[n]]
    return out, tied


@dataclass
class Calibration:
    offsets: Dict[Tuple[str, str], float]          # (list name, frame) -> ppm
    edges: List[Edge]
    flags: List[str]
    sigma: Dict[str, float]                        # frame -> typical edge sigma (ppm)

    def offset(self, name: str, frame: str) -> float:
        return self.offsets.get((name, frame), 0.0)

    def apply(self, lists: Sequence[PeakList]) -> List[PeakList]:
        out = []
        for pl in lists:
            q = pl.copy()
            for ax, fr in enumerate(pl.frames):
                q.xyz[:, ax] += self.offset(pl.name, fr)
            out.append(q)
        return out

    def to_json(self) -> str:
        return json.dumps({
            "format": FORMAT, "version": VERSION,
            "offsets": [{"list": k[0], "frame": k[1], "offset_ppm": round(float(v), 5)}
                        for k, v in sorted(self.offsets.items())],
            "edges": [{"a": e.a, "b": e.b, "frame": e.frame, "used": e.used,
                       "residual": [round(float(x), 5) for x in np.atleast_1d(e.residual)],
                       **e.vote.as_dict()} for e in self.edges],
            "flags": self.flags, "sigma": {k: round(float(v), 5) for k, v in self.sigma.items()},
        }, indent=1)

    def report(self) -> str:
        lines = ["Calibration (calibrated = raw + offset)"]
        names = sorted({k[0] for k in self.offsets})
        frames = sorted({k[1] for k in self.offsets})
        lines.append("  %-30s" % "list" + "".join("%10s" % f for f in frames))
        for n in names:
            lines.append("  %-30s" % n[:30] + "".join(
                "%10s" % (("%+.3f" % self.offsets[(n, f)]) if (n, f) in self.offsets else "-")
                for f in frames))
        if self.sigma:
            lines.append("  edge sigma (ppm): " + ", ".join(f"{k}={v:.3f}" for k, v in self.sigma.items()))
        for f in self.flags:
            lines.append("  ! " + f)
        return "\n".join(lines)


# --------------------------------------------------------------------------
# pipeline
# --------------------------------------------------------------------------
def calibrate(lists: Sequence[PeakList], ref: Optional[str] = None, min_contrast: float = 1.0, min_z: float = 3.0,
              tol: Optional[dict] = None, window: Optional[dict] = None,
              min_count_root: int = 1, verbose: bool = False) -> Calibration:
    """Estimate per-list, per-frame offsets.

    ref: name of the reference list for N/H (default: the HSQC, else the list
    with most peaks).  Carbon frames are tied to the list with most edges."""
    tol = {**TOL, **(tol or {})}
    window = {**WINDOW, **(window or {})}
    names = [pl.name for pl in lists]
    by = {pl.name: pl for pl in lists}
    flags: List[str] = []
    edges: List[Edge] = []
    if ref is None:
        hs = [pl for pl in lists if pl.kind == "HSQC"]
        ref = (hs[0] if hs else max(lists, key=len)).name

    # ---- N,H frames: pairwise votes between root sets -----------------------
    nh_scale = np.array([tol["N"], tol["H"]]) / 2
    nh_window = np.array([window["N"], window["H"]])
    roots = {}
    for pl in lists:
        r = cluster_roots(pl.nh(), nh_scale)
        keep = r.counts >= (1 if pl.kind == "HSQC" else min_count_root)
        roots[pl.name] = Roots(r.centers[keep], [m for m, k in zip(r.members, keep) if k], r.counts[keep])
        if verbose:
            print(f"  roots {pl.name}: {len(pl)} peaks -> {keep.sum()} roots")
    nh_edges = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ra, rb = roots[a], roots[b]
            if len(ra.centers) < 5 or len(rb.centers) < 5:
                continue
            wa = np.sqrt(ra.counts.astype(float))
            v = vote(ra.centers, rb.centers, nh_scale, nh_window, weights=wa)
            if v is None:
                continue
            e = Edge(a, b, "NH", v, used=_accept(v, min_contrast, min_z))
            nh_edges.append(e)
            if not e.used:
                flags.append(f"weak N/H vote {a} vs {b} (contrast {v.contrast:.2f}, z {v.z:.1f}) - not used")
    edges += nh_edges
    sol, tied = _solve(names, nh_edges, ref, 2)
    for n in names:
        if n not in tied:
            flags.append(f"{n}: no reliable N/H link to reference {ref}; N/H offsets left at 0")
    offsets: Dict[Tuple[str, str], float] = {}
    for n in names:
        offsets[(n, "N")] = float(sol[n][0])
        offsets[(n, "H")] = float(sol[n][1])
    for e in nh_edges:
        if e.used and e.a in tied and e.b in tied:
            e.residual = (e.vote.value - (sol[e.b] - sol[e.a]))

    # ---- other frames: votes inside matched roots ---------------------------
    corrected_centers = {n: roots[n].centers + np.array([offsets[(n, "N")], offsets[(n, "H")]])
                         for n in names}
    frames = sorted({f for pl in lists for f in pl.frames} - {"N", "H"})
    for fr in frames:
        holders = [pl for pl in lists if pl.has(fr)]
        fedges: List[Edge] = []
        for i, A in enumerate(holders):
            for B in holders[i + 1:]:
                pairs = match_roots(corrected_centers[A.name], corrected_centers[B.name], nh_scale)
                if len(pairs) < 5:
                    continue
                ca = A.xyz[:, A.axis(fr)]
                cb = B.xyz[:, B.axis(fr)]
                sa = [ca[roots[A.name].members[ia]] for ia, _ in pairs]
                sb = [cb[roots[B.name].members[ib]] for _, ib in pairs]
                v = vote_strips(sa, sb, tol[fr] / 2, window[fr])
                if v is None:
                    continue
                e = Edge(A.name, B.name, fr, v, used=_accept(v, min_contrast, min_z))
                fedges.append(e)
                if not e.used:
                    flags.append(f"weak {fr} vote {A.name} vs {B.name} (contrast {v.contrast:.2f}, z {v.z:.1f}) - not used")
        edges += fedges
        if not fedges:
            continue
        deg = {}
        for e in fedges:
            if e.used:
                deg[e.a] = deg.get(e.a, 0) + 1
                deg[e.b] = deg.get(e.b, 0) + 1
        if not deg:
            continue
        fref = max(deg, key=deg.get)
        fnodes = [pl.name for pl in holders]
        fsol, ftied = _solve(fnodes, fedges, fref, 1)
        for n in fnodes:
            offsets[(n, fr)] = float(fsol[n][0])
            if n not in ftied:
                flags.append(f"{n}: frame {fr} not linked to {fref}; offset left at 0")
        for e in fedges:
            if e.used and e.a in ftied and e.b in ftied:
                e.residual = e.vote.value[0] - (fsol[e.b][0] - fsol[e.a][0])

    sig = {}
    for f in ["NH"] + frames:
        used = [e for e in edges if e.frame == f and e.used]
        if not used:
            continue
        if f == "NH":
            sN = float(np.median([e.vote.sigma[0] for e in used]))
            sH = float(np.median([e.vote.sigma[1] for e in used]))
            sig["N"], sig["H"] = sN, sH
            for fx, sv in (("N", sN), ("H", sH)):
                if sv > tol[fx] / 2:
                    flags.append(f"{fx}: spread of matched roots {sv:.3f} ppm exceeds half the matching tolerance "
                                 f"({tol[fx] / 2:.3f}); samples differ by more than a constant offset - "
                                 f"offsets are less reliable, widen tolerances / use residue-wise matching")
        else:
            sv = float(np.median([e.vote.sigma[0] for e in used]))
            sig[f] = sv
            if sv > tol[f] / 2:
                flags.append(f"{f}: spread of matched peaks {sv:.3f} ppm exceeds half the matching tolerance "
                             f"({tol[f] / 2:.3f}); offsets are less reliable")
    return Calibration(offsets, edges, flags, sig)
