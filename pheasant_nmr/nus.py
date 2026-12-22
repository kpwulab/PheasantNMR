"""Non-uniformly sampled 3D (HN-detected, two indirect dimensions): reconstruction by iterative soft thresholding (IST), then the usual 3D processing.

A NUS experiment records only some points of the (15N, 13C) grid: ``nuslist`` has one line per sampled complex point (15N index, 13C index) and ``ser``
four rows per line (15N cos / sin for 13C cos, then for 13C sin, as in a uniform 3D with the 15N rows innermost). The recipe:

1. the direct (1H) dimension of the sampled rows is processed as for a uniform 3D (``threed._stage1``): a few hundred rows only;
2. every 1H point is reconstructed on its own (they are independent, so blocks of 1H points go to the worker processes, see ``parallel``): the
   two complex combinations of the four components, Zp = Zc + i Zs and Zm = Zc - i Zs (Zc / Zs: the 13C cos / sin parts, complex in 15N), are the
   data of one complex spectrum X(F15N, F13C): Zp = sum X exp(+i(w2 a + w3 b)), Zm = sum X exp(+i(w2 a - w3 b)). IST finds the sparse X that fits the
   sampled points: X <- soft(X + adjoint(residual), T), residual = data - sampling mask * model, and the threshold T falls by a constant factor
   (``gamma``) from the height of the tallest peak of the zero-filled spectrum at every iteration (Hyberts et al., J Biomol NMR 52, 315 (2012));
3. the reconstructed Zc and Zs on the full (15N, 13C) time grid go through the same 15N and 13C stages as a uniform 3D (window, zero fill, FT, ...).

Reconstructions were checked against a uniformly sampled spectrum of the same sample; they correlate far better with it than zero filling does.
"""
from __future__ import annotations

import os

import numpy as np

from . import userdirs
from . import funcs as f
from .bruker import read_jcamp, read_ser
from .core import Spectrum
from .parallel import get, slabs
from . import threed

# Planes (1H points) one worker reconstructs at a time. The iterations stream through about ten arrays of (planes x N2 x N3) complex values; with a few planes they stay in
# the processor cache, with many (it was 32) every worker goes to the main memory in every iteration and the cores wait for it: on a 16-core machine 16 workers were only
# 2 times faster than one (job 43, HCCH-TOCSY, grid 128 x 256). A change of this number does not change the result (the planes are independent). PHEASANT_IST_BATCH overrides it.
IST_BATCH = max(1, int(userdirs.env("PHEASANT_IST_BATCH", "2") or 2))
IST_DEFAULTS = dict(itr=500, gamma=0.99, grid=None, extend=1.0)     # grid: (N15N, N13C) of the frequency grid of the reconstruction; None: next power of 2 >= 2.5 x time grid; extend: how many times the acquired grid the time domain of the result is cut at (1 = the acquired grid; 2 = twice as long: the time domain of the sparse spectrum goes on beyond the data, an extension that needs no linear prediction)
RECON_STEP = ("reconstruction (IST)", 6.0)


def _next_pow2(n: int) -> int:
    k = 1
    while k < n:
        k *= 2
    return k


def read_nus(expdir: str) -> dict:
    """The sampled points and rows of a NUS 3D: dict(nl (n_s, 2) int: 15N index, 13C index; ser (4 n_s, nx) complex; acqus, acqu2s, acqu3s; grid (g2, g3):
    complex points of the full grid; modes (FnMODE of 15N and 13C))."""
    ser, a1, a2 = read_ser(expdir)
    a3 = read_jcamp(os.path.join(expdir, "acqu3s"))
    nl_file = os.path.join(expdir, "nuslist")
    if not os.path.isfile(nl_file):
        raise ValueError("this experiment has no nuslist: it is not a NUS experiment")
    nl = np.array([[int(v) for v in ln.split()[:2]] for ln in open(nl_file) if ln.strip()], dtype=int)
    g2, g3 = int(a2.get("NusTD", 0) or 0) // 2, int(a3.get("NusTD", 0) or 0) // 2
    if len(nl) == 0 or g2 < 2 or g3 < 2:
        raise ValueError("the nuslist or the NusTD of the experiment are not usable")
    if ser.shape[0] != 4 * len(nl):
        raise ValueError(f"{ser.shape[0]} rows in ser, expected 4 x {len(nl)} (four per line of the nuslist)")
    if nl[:, 0].max() >= g2 or nl[:, 1].max() >= g3:
        raise ValueError("the nuslist has points outside the grid given by NusTD")
    m2, m3 = int(a2.get("FnMODE", 5)), int(a3.get("FnMODE", 5))
    if m2 not in (4, 5, 6) or m3 not in (4, 5):
        raise NotImplementedError(f"FnMODE {m2} / {m3}: NUS supports States/States-TPPI in both dimensions, or echo-antiecho in acqu2s with States/States-TPPI in acqu3s")
    return dict(nl=nl, ser=ser, acqus=a1, acqu2s=a2, acqu3s=a3, grid=(g2, g3), modes=(m2, m3), aqseq=int(a1.get("AQSEQ", 0) or 0))


def sparse_raw(nus: dict) -> np.ndarray:
    """The rows of ``ser`` in the layout of ``threed._stage1``: (n_s, 2 [13C cos, sin], 1, 2 [15N cos, sin], nx) complex. States-TPPI: every second complex
    point (odd index) of each indirect dimension is negated. Echo-antiecho in acqu2s is converted
    before the direct transform, using the same convention as the uniform 3D reader."""
    nl, ser = nus["nl"], nus["ser"]
    ns = len(nl)
    raw = np.zeros((ns, 2, 1, 2, ser.shape[1]), complex)
    for s, (a, b) in enumerate(nl):
        sign = 1.0
        if nus["modes"][0] == 5 and a % 2:
            sign = -sign
        if nus["modes"][1] == 5 and b % 2:
            sign = -sign
        r = ser[4 * s:4 * s + 4] * sign
        if nus.get("aqseq") == 1:                                       # acquisition order 312 - the acqu3s component varies fastest: [2-cos 3-cos, 2-cos 3-sin, ...]
            r = r.reshape(2, 2, ser.shape[1]).transpose(1, 0, 2).reshape(4, ser.shape[1])
        if nus["modes"][0] == 6:
            # Four rows per sampled point: E/A for each outer cos/sin component.
            # Preserve the uniform reader's amplitude and sign convention.
            r = r.reshape(2, 2, ser.shape[1])
            echo, anti = r[:, 0], r[:, 1]
            raw[s, :, 0, 0] = echo + anti
            raw[s, :, 0, 1] = 1j * (echo - anti)
        else:
            raw[s, 0, 0, 0], raw[s, 0, 0, 1], raw[s, 1, 0, 0], raw[s, 1, 0, 1] = r[0], r[1], r[2], r[3]
    return raw


def ist_batch_full(Zc: np.ndarray, Zs: np.ndarray, mask: np.ndarray, N=(64, 128), itr: int = 500, gamma: float = 0.99, single: bool = True, cancel=None):
    """The first, plain version of ``ist_batch`` (every transform on the whole padded grid): kept as the reference for the test. IST of a batch of planes: ``Zc``, ``Zs`` (nb, g2, g3) complex (zero at the points that were not sampled), ``mask`` (g2, g3) bool. Returns the
    reconstructed (Zc, Zs) of the same shape (all points of the grid). ``single``: the iterations run in 32 bit (twice as fast; the result differs
    by about 1e-6)."""
    from scipy import fft as sfft
    cdt = np.complex64 if single else np.complex128
    nb, g2, g3 = Zc.shape
    Zp = np.zeros((nb,) + tuple(N), cdt)
    Zm = np.zeros_like(Zp)
    Zp[:, :g2, :g3] = Zc + 1j * Zs
    Zm[:, :g2, :g3] = Zc - 1j * Zs
    m = np.zeros(tuple(N), bool)
    m[:g2, :g3] = mask
    # Zp = sum X exp(+i(w2 a + w3 b)), Zm = sum X exp(+i(w2 a - w3 b)): the 13C transform has the other direction for Zm (no flipping of X needed)
    fp = lambda X: sfft.ifft2(X, norm="ortho")                                          # X -> Zp
    fm = lambda X: sfft.fft(sfft.ifft(X, axis=-2, norm="ortho"), axis=-1, norm="ortho")  # X -> Zm
    ap = lambda R: sfft.fft2(R, norm="ortho")                                           # adjoint of fp
    am = lambda R: sfft.ifft(sfft.fft(R, axis=-2, norm="ortho"), axis=-1, norm="ortho")  # adjoint of fm
    X = np.zeros_like(Zp)
    Rp, Rm = np.where(m, Zp, 0), np.where(m, Zm, 0)
    T = np.abs(0.5 * (ap(Rp) + am(Rm))).max(axis=(1, 2), keepdims=True)                  # the tallest peak of the zero-filled spectrum, per plane
    T = np.where(T > 0, T, 1.0).astype(np.float32 if single else np.float64)
    for _ in range(int(itr)):
        if cancel is not None and cancel.is_set():
            from .parallel import ProcessingCancelled
            raise ProcessingCancelled("Stopped by user")
        Y = X + 0.5 * (ap(Rp) + am(Rm))
        mag = np.abs(Y)
        X = Y * np.maximum(0.0, 1.0 - T / np.maximum(mag, 1e-30))
        Rp = np.where(m, Zp - fp(X), 0)
        Rm = np.where(m, Zm - fm(X), 0)
        T = T * gamma
    P, M = fp(X)[:, :g2, :g3], fm(X)[:, :g2, :g3]
    return 0.5 * (P + M), (P - M) / 2j


def ist_batch(Zc: np.ndarray, Zs: np.ndarray, mask: np.ndarray, N=(64, 128), itr: int = 500, gamma: float = 0.99, single: bool = True, cancel=None, crop=None):
    """IST of a batch of planes: ``Zc``, ``Zs`` (nb, g2, g3) complex (zero at the points that were not sampled), ``mask`` (g2, g3) bool. Returns the
    reconstructed (Zc, Zs) of the same shape (all points of the grid), or, with ``crop`` = (c2, c3) larger than the grid, the time domain of the reconstructed
    spectrum up to c2 x c3 points (the points beyond the data are the model's, see ``IST_DEFAULTS['extend']``). ``single``: the iterations run in 32 bit (twice as
    fast; the result differs by about 1e-6).

    The same algorithm as ``ist_batch_full`` with the work that cannot matter left out: the data and the residual live on the g2 x g3 block of the time grid
    only (the rest of the padded N2 x N3 grid is zero), so a transform of the residual starts from that block (zero padding with ``n=``), the transform of the
    spectrum is cut to that block, the transform along the 15N axis is done once for both combinations (Zp, Zm) and once for the sum of the two adjoints
    (the transforms along the two axes commute). About 2.5 times fewer FFT operations per iteration, and small residual arrays; the result is the same
    to rounding."""
    from scipy import fft as sfft
    cdt = np.complex64 if single else np.complex128
    rdt = np.float32 if single else np.float64
    nb, g2, g3 = Zc.shape
    N2, N3 = int(N[0]), int(N[1])
    c2, c3 = (g2, g3) if crop is None else (min(N2, int(crop[0])), min(N3, int(crop[1])))
    msk = np.asarray(mask, bool)
    Zp = (np.asarray(Zc, cdt) + 1j * np.asarray(Zs, cdt)).astype(cdt) * msk
    Zm = (np.asarray(Zc, cdt) - 1j * np.asarray(Zs, cdt)).astype(cdt) * msk

    def adjoint(Rp, Rm):          # ap(Rp) + am(Rm) on the whole N2 x N3 grid: fft2 of Rp + (ifft along 13C, fft along 15N) of Rm
        S = sfft.fft(Rp, n=N3, axis=-1, norm="ortho") + sfft.ifft(Rm, n=N3, axis=-1, norm="ortho")      # (nb, g2, N3)
        return sfft.fft(S, n=N2, axis=-2, norm="ortho")

    def forward(X, k2=g2, k3=g3):               # fp(X) and fm(X) on the k2 x k3 block (the g2 x g3 block of the data in the iterations)
        U = sfft.ifft(X, axis=-2, norm="ortho")[:, :k2, :]
        return sfft.ifft(U, axis=-1, norm="ortho")[:, :, :k3], sfft.fft(U, axis=-1, norm="ortho")[:, :, :k3]

    X = np.zeros((nb, N2, N3), cdt)
    Rp, Rm = Zp, Zm
    T = np.abs(0.5 * adjoint(Rp, Rm)).max(axis=(1, 2), keepdims=True)                    # the tallest peak of the zero-filled spectrum, per plane
    T = np.where(T > 0, T, 1.0).astype(rdt)
    with np.errstate(divide="ignore", invalid="ignore"):
        for _ in range(int(itr)):
            if cancel is not None and cancel.is_set():
                from .parallel import ProcessingCancelled
                raise ProcessingCancelled("Stopped by user")
            Y = adjoint(Rp, Rm)
            Y *= 0.5
            Y += X
            f = np.abs(Y)
            np.divide(T, f, out=f)                 # soft threshold: Y * max(0, 1 - T / |Y|)  (|Y| = 0 gives inf -> 0)
            np.subtract(1, f, out=f)
            np.maximum(f, 0, out=f)
            X = Y * f
            P, M = forward(X)
            Rp = (Zp - P) * msk
            Rm = (Zm - M) * msk
            T = T * gamma
    P, M = forward(X, c2, c3)
    return 0.5 * (P + M), (P - M) / 2j


def ist_1d_batch(Zc: np.ndarray, Zs: np.ndarray, mask: np.ndarray, N: int, itr: int = 500, gamma: float = 0.99, single: bool = True, cancel=None):
    """IST of a batch of indirect-dimension traces (a 2D): ``Zc``, ``Zs`` (nb, g) complex, the cos / sin parts of one t1 trace per row, zero at the increments
    that were not sampled; ``mask`` (g) bool. Same algorithm and conventions as ``ist_batch`` with one dimension (Zp = sum X exp(+i w t), Zm = sum X exp(-i w t));
    returns the reconstructed (Zc, Zs) of the same shape (all increments of the grid). The traces are independent, and a phase that depends only on
    the position along the direct dimension multiplies a whole trace, which the thresholding (on magnitudes) does not see: reconstruct before or after phasing."""
    from scipy import fft as sfft
    cdt = np.complex64 if single else np.complex128
    nb, g = Zc.shape
    Zp = np.zeros((nb, N), cdt)
    Zm = np.zeros_like(Zp)
    Zp[:, :g] = Zc + 1j * Zs
    Zm[:, :g] = Zc - 1j * Zs
    m = np.zeros(N, bool)
    m[:g] = mask
    fp = lambda X: sfft.ifft(X, axis=-1, norm="ortho")
    fm = lambda X: sfft.fft(X, axis=-1, norm="ortho")
    ap = lambda R: sfft.fft(R, axis=-1, norm="ortho")
    am = lambda R: sfft.ifft(R, axis=-1, norm="ortho")
    X = np.zeros_like(Zp)
    Rp, Rm = np.where(m, Zp, 0), np.where(m, Zm, 0)
    T = np.abs(0.5 * (ap(Rp) + am(Rm))).max(axis=-1, keepdims=True)
    T = np.where(T > 0, T, 1.0).astype(np.float32 if single else np.float64)
    for _ in range(int(itr)):
        if cancel is not None and cancel.is_set():
            from .parallel import ProcessingCancelled
            raise ProcessingCancelled("Stopped by user")
        Y = X + 0.5 * (ap(Rp) + am(Rm))
        mag = np.abs(Y)
        X = Y * np.maximum(0.0, 1.0 - T / np.maximum(mag, 1e-30))
        Rp = np.where(m, Zp - fp(X), 0)
        Rm = np.where(m, Zm - fm(X), 0)
        T = T * gamma
    P, M = fp(X)[:, :g], fm(X)[:, :g]
    return 0.5 * (P + M), (P - M) / 2j


def reconstruct_2d(spec_f2: Spectrum, ist=None, cancel=None, block: int = 256) -> Spectrum:
    """Fill in the t1 increments that a non-uniformly sampled 2D did not record. ``spec_f2``: the complex data after the direct-dimension FT, shape
    (grid, 2 [cos, sin], nx), zero at the increments that were not sampled (``meta["nus2d"]`` lists the sampled ones, see ``bruker.read_bruker``). Every
    point of the direct dimension is a t1 trace; ``ist``: dict with ``itr``, ``gamma`` (``IST_DEFAULTS``). The sampled increments are kept as recorded by the
    iteration (it only has to explain them), the others come from the sparse spectrum it finds. Tested on a fully sampled 2D with the schedule of a real NUS
    2D: the peak heights come back to 98 % of the fully sampled ones (zero-filling gives 64 %)."""
    info = spec_f2.meta.get("nus2d")
    if not info:
        return spec_f2
    opts = dict(IST_DEFAULTS, **(ist or {}))
    g = int(info["grid"])
    mask = np.zeros(g, bool)
    mask[np.asarray(info["index"], dtype=int)] = True
    N = _next_pow2(int(2.5 * g))
    out = spec_f2.copy()
    d = out.data
    itr, gamma = int(opts["itr"]), float(opts["gamma"])

    def one(a):                                 # the traces are independent: blocks of them run in threads (the FFTs and array operations release the GIL)
        Zc = np.ascontiguousarray(d[:, 0, a:a + block].T)
        Zs = np.ascontiguousarray(d[:, 1, a:a + block].T)
        rc, rs = ist_1d_batch(Zc, Zs, mask, N, itr, gamma, cancel=cancel)
        d[:, 0, a:a + block] = rc.T
        d[:, 1, a:a + block] = rs.T
    starts = list(range(0, d.shape[-1], block))
    from .parallel import default_workers
    nthr = max(1, min(len(starts), default_workers()))
    if nthr == 1:
        for a in starts:
            one(a)
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(nthr) as ex:
            list(ex.map(one, starts))
    out.meta["nus2d"] = dict(info, reconstructed=True, ist=dict(itr=int(opts["itr"]), gamma=float(opts["gamma"])))
    return out


def _ist_block(As, A, x0, x1, nl, grid, N, itr, gamma, cancel=None, crop=None):
    """Reconstruct the 1H points x0:x1: read the sparse data (n_s, 2, nx'), write the full grid into A (13C, cos / sin, 1H, 15N)."""
    S = get(As)
    g2, g3 = grid
    nb = x1 - x0
    Zc = np.zeros((nb, g2, g3), complex)
    Zs = np.zeros((nb, g2, g3), complex)
    mask = np.zeros((g2, g3), bool)
    for s, (a, b) in enumerate(nl):
        Zc[:, a, b] = S[s, 0, x0:x1]
        Zs[:, a, b] = S[s, 1, x0:x1]
        mask[a, b] = True
    rc, rs = ist_batch(Zc, Zs, mask, N, itr, gamma, cancel=cancel, crop=crop)
    out = get(A)
    out[:, 0, x0:x1, :] = np.transpose(rc, (2, 0, 1))       # (g3, nb, g2)
    out[:, 1, x0:x1, :] = np.transpose(rs, (2, 0, 1))
    return None


def sampling_check(cube, n_sampled: int, top: int = 150, frac: float = 0.05) -> dict:
    """Are there enough sampled points for the peaks that the cube holds?  ``cube`` (indirect 1, indirect 2, 1H) real, ``n_sampled`` the points of the schedule.

    The measure is the number of sampled points per peak of a plane of the two indirect dimensions: the planes at the ``top`` strongest 1H points are cut,
    the peaks of a plane are its local maxima above ``frac`` of the plane maximum (and 8 times the noise), K is the 75th percentile of those counts.
    Tested on synthetic planes with known peaks (32 x 48 grid, 5-50 % sampled, 4-64 peaks, IST): with 6 or more points per counted peak every true peak was
    found (error of the spectrum against the fully sampled one 0.04-0.19); 4-6: 91 % of the peaks, 3-4: 77 %, below 3: 20-70 % and an error of 0.3-0.7."""
    from scipy.ndimage import maximum_filter
    c = np.asarray(cube)
    if c.ndim != 3 or n_sampled <= 0:
        return dict(level="unknown")
    sub = c[::3, ::2, ::5]
    noise = 1.4826 * float(np.median(np.abs(sub - np.median(sub))))
    colmax = np.maximum(c.max(axis=(0, 1)), -c.min(axis=(0, 1)))
    cols = [int(j) for j in np.argsort(colmax)[::-1][:top] if colmax[j] > 20 * noise]
    if len(cols) < 10:
        return dict(level="unknown", note="too few strong lines to count the peaks")
    ks = []
    for j in cols:
        a = np.abs(c[:, :, j])
        ks.append(int(((a == maximum_filter(a, size=3)) & (a > max(frac * a.max(), 8 * noise))).sum()))
    k = max(1, int(round(float(np.percentile(ks, 75)))))
    ratio = n_sampled / k
    level = "poor" if ratio < 3 else ("marginal" if ratio < 6 else "ok")
    text = ""
    if level != "ok":
        text = ("%d sampled points for about %d peaks per plane of the indirect dimensions (%.1f per peak; positive and negative maxima are counted, so a wrong phase or "
                "ringing raises the count). %s Sharper or cleaner peaks after LP or the time-domain extension "
                "do not add information: compare with the zero-filled cube and acquire more points if the weak peaks matter." %
                (n_sampled, k, ratio, "Many of the weaker peaks are probably lost (tests with synthetic data: below 3 points per peak)." if level == "poor"
                 else "Some of the weaker peaks may be lost (tests with synthetic data: 3-6 points per peak)."))
    return dict(level=level, n_sampled=int(n_sampled), peaks_per_plane=k, points_per_peak=round(float(ratio), 2), text=text)


def process_nus_3d(expdir: str, params=None, progress=None, stop=None, workers=None, precision="single", ist=None, cancel=None) -> Spectrum:
    """Reconstruct and process a NUS 3D; the result is the same kind of ``Spectrum`` (13C, 15N, 1H) as ``threed.process_3d`` returns. ``ist``: dict with
    ``itr``, ``gamma``, ``grid`` (see ``IST_DEFAULTS``)."""
    opts = dict(IST_DEFAULTS, **(ist or {}))
    nus = read_nus(expdir)
    g2, g3 = nus["grid"]
    N = tuple(opts["grid"]) if opts["grid"] else (max(_next_pow2(int(2.5 * g2)), g2), max(_next_pow2(int(2.5 * g3)), g3))
    a1 = nus["acqus"]
    grp = threed.digital_filter_delay(a1)
    sfo = float(a1["SFO1"])
    from .core import Axis
    ax_x = Axis(label=threed._label(a1.get("NUC1", "1H")), n=nus["ser"].shape[1], td=nus["ser"].shape[1], sw_hz=float(a1["SW_h"]), obs_mhz=sfo,
                car_ppm=float(a1["O1"]) / sfo, domain="time", grpdly=grp)
    ext = float(opts.get("extend") or 1.0)                                                       # the time domain of the result: ext x the acquired grid (at most the frequency grid)
    if not 1.0 <= ext <= 4.0:
        raise ValueError("IST: the extension must be between 1 and 4 times the acquired grid")
    g2e, g3e = min(N[0], int(round(ext * g2))), min(N[1], int(round(ext * g3)))
    ax3 = threed._indirect_axis(nus["acqu3s"], g3e)
    ax2 = threed._indirect_axis(nus["acqu2s"], g2e)
    from .calibration import shifted, normalize, DIMS
    from .reference import apply_ref_dict
    offsets = normalize(dict(offsets=(params or {}).get("calibration")))["offsets"]
    meta_te = float(a1["TE"]) if a1.get("TE") else None
    ref_spec = apply_ref_dict(Spectrum(None, [ax3, ax2, ax_x], dict(te=meta_te)), (params or {}).get("ref"))      # water + temperature referencing, as in the uniform 3D and the 2D
    ax3, ax2, ax_x = shifted(ref_spec, [offsets[d] for d in DIMS]).axes
    meta = dict(pulprog=str(a1.get("PULPROG", "")), grpdly=grp, td2=2 * g2, td3=2 * g3, mode2=nus["modes"][0], mode3=nus["modes"][1],
                solvent=str(a1.get("SOLVENT", "")), nus=dict(sampled=len(nus["nl"]), grid=(g2, g3), ist=dict(opts, grid=N)))

    def build(ar, say, stage_progress, cdt, p):
        say("direct dimension (1H)")
        raw = sparse_raw(nus)
        c, axx_out = threed._stage1(("mem", raw), None, 0, raw.shape[0], p, ax_x)         # (n_s, 2, nx', 1)
        As = ar.put(np.ascontiguousarray(c[..., 0]).astype(cdt))                          # (n_s, 2, nx')
        nx = c.shape[2]
        A = ar.empty((g3e, 2, nx, g2e), cdt)
        blocks = slabs(nx, ar.workers, per_worker=2)
        # a block of 1H points is a batch for the FFTs: a few dozen planes at a time keeps the arrays small
        blocks = [(a, min(nx, a + IST_BATCH)) for x0, x1 in blocks for a in range(x0, x1, IST_BATCH)]
        ar.map(_ist_block, [(As, A, x0, x1, nus["nl"], (g2, g3), N, opts["itr"], opts["gamma"], cancel if ar.workers == 1 else None, (g2e, g3e)) for x0, x1 in blocks],
               on_done=stage_progress(RECON_STEP[0]))
        ar.free(As)
        return A, axx_out, ax3, ax2
    res = threed._run_3d(meta, build, params, progress, stop, workers, precision, extra_steps=[RECON_STEP], cancel=cancel)
    if stop is None:
        res.meta["nus_check"] = sampling_check(res.data, len(nus["nl"]))
    return res


def is_nus_3d(expdir: str) -> bool:
    """A NUS 3D that ``process_nus_3d`` can reconstruct: ``read_nus`` accepts it."""
    if not os.path.isfile(os.path.join(expdir, "nuslist")) or threed.nus_info(expdir) is None:
        return False
    try:
        read_nus(expdir)
    except (ValueError, NotImplementedError, OSError):
        return False
    return True


def read_nus_summary(expdir: str) -> dict:
    """What the page shows about a NUS experiment: sampled points, grid, percent."""
    info = threed.nus_info(expdir)
    return dict(sampled=info["sampled"], grid=list(info["grid"]), amount=info["amount"])


def read_sparse_cube(expdir: str) -> Spectrum:
    """The sampled rows placed on the full (13C, 15N) grid, zero where nothing was measured: ``(n3, 2, n2, 2, nx)`` as ``threed.read_bruker_3d``
    returns it. Only for phasing the 1H dimension (and a first look at the others) with the 2D tools; the reconstruction does not use it."""
    nus = read_nus(expdir)
    g2, g3 = nus["grid"]
    raw = sparse_raw(nus)                                   # (n_s, 2 [13C], 1, 2 [15N], nx)
    d = np.zeros((g3, 2, g2, 2, raw.shape[-1]), complex)
    for s, (a, b) in enumerate(nus["nl"]):
        d[b, :, a, :, :] = raw[s, :, 0]
    a1 = nus["acqus"]
    grp = threed.digital_filter_delay(a1)
    sfo = float(a1["SFO1"])
    from .core import Axis
    ax_x = Axis(label=threed._label(a1.get("NUC1", "1H")), n=raw.shape[-1], td=raw.shape[-1], sw_hz=float(a1["SW_h"]), obs_mhz=sfo,
                car_ppm=float(a1["O1"]) / sfo, domain="time", grpdly=grp)
    meta = dict(pulprog=str(a1.get("PULPROG", "")), grpdly=grp, td2=2 * g2, td3=2 * g3, mode2=nus["modes"][0], mode3=nus["modes"][1],
                solvent=str(a1.get("SOLVENT", "")), nus=dict(sampled=len(nus["nl"]), grid=(g2, g3)),
                te=float(a1["TE"]) if a1.get("TE") else None)                    # the temperature for the water referencing (was missing: the planes used 298 K)
    return Spectrum(d, [threed._indirect_axis(nus["acqu3s"], g3), threed._indirect_axis(nus["acqu2s"], g2), ax_x], meta)
